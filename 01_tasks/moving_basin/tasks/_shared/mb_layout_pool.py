"""MB fast path (12-12): moving basin layouts built in parallel worker PROCESSES.

The 64-env first reset of the moving basin v2 training env built 64 layouts one after another on the main thread
(journal_layouts_v2.build_layout: a rejection loop whose candidate check runs ~100 grid geodesics), so the smoke's first
reset ran for most of an hour. ``build_layout`` is a pure function of its arguments and of the numpy Generator it is
handed, so the layouts of a reset (and the next episode of every env) can be built in other processes.

* Workers are fresh interpreters started with ``subprocess`` (``sys.executable -I -B`` this file): never a fork of a
  process that holds CUDA / Isaac, and the trainer's ``__main__`` is not re-imported (multiprocessing's spawn would).
  A worker loads only this file and journal_layouts_v2.py (plus the pure modules that file loads by path: numpy,
  journal_cfg_v2, the geometry, moving_basin_v2) under the module names the parent uses, so the layout it returns
  unpickles to the parent's own classes.
* The parent creates the scenario-protocol Generator of the key itself and sends it (pickled state) to the worker:
  the worker draws exactly the stream the serial path draws.
* The layout comes back pickled with two extra reducers: numpy arrays keep their write flag and MappingProxyType
  fields stay mapping proxies, so the object equals the serially built one in every value, dtype, shape, flag and type
  (tests/test_mb_fastpath.py compares them field by field, bit for bit).
* Any worker failure (an exception in build_layout, e.g. JournalAdmissionError, or a dead worker) is NOT translated:
  the caller gets ``None`` and builds the key serially in its own process, raising the genuine exception.

Worker count: $USVB_MB_LAYOUT_WORKERS if set (0 or 1 = no pool, serial as before), else the CPUs this process may use
minus RESERVED_CPUS (the trainer, its prefetch thread and the simulator), clamped to [1, MAX_WORKERS].
"""
from __future__ import annotations

import copyreg
import importlib.abc
import importlib.util
import io
import json
import os
import pickle
import queue
import struct
import subprocess
import sys
import threading
import types

SYSPATH_ENV = "USVB_MB_WORKER_SYSPATH"
WORKER_BLOCKED = ("isaacsim", "omni", "carb", "pxr", "isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl",
                  "torch")


class _WorkerImportGuard(importlib.abc.MetaPathFinder):
    """A layout worker needs numpy and the pure layout modules only: an import of the simulator stack (or torch)
    ends the worker at once with exit code 97 (the parent then builds that key itself). Installed in the worker
    BEFORE its first non-standard-library import (numpy, below); it writes to stderr only (stdout is the frame
    stream)."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in WORKER_BLOCKED:
            sys.stderr.write("MB LAYOUT WORKER GUARD: import of %r refused -> exit 97\n" % name)
            sys.stderr.flush()
            os._exit(97)
        return None


if __name__ == "__main__" and sys.argv[1:2] == ["--worker"]:
    sys.meta_path.insert(0, _WorkerImportGuard())
    if os.environ.get(SYSPATH_ENV):
        # Fable 12-12 item 2: the worker runs with -I (PYTHONPATH ignored); it takes the parent's sys.path instead,
        # so it imports the parent's numpy (checked by the start handshake below)
        sys.path[:] = json.loads(os.environ[SYSPATH_ENV])

import numpy as np  # noqa: E402

WORKERS_ENV = "USVB_MB_LAYOUT_WORKERS"
RESERVED_CPUS = 4
MAX_WORKERS = 32
HELLO_TIMEOUT_S = 120.0        # a worker must report its numpy within this time, else the pool refuses to start
RULE = ("mb_layout_pool_v2 (subprocess workers with a numpy handshake, parent-drawn Generator, flag-preserving "
        "pickle; every failure reported as LayoutFailure)")


class LayoutPoolError(RuntimeError):
    """The layout pool cannot be used safely (handshake mismatch, a worker that never starts)."""


class LayoutFailure:
    """Result of a job the pool could not build. ``fatal``: the pool itself is unusable (raise, never fall back);
    ``worker_error``: build_layout itself raised in the worker (the caller rebuilds serially and gets the genuine
    exception); otherwise an infrastructure failure (dead worker, broken frame, cancelled job)."""

    __slots__ = ("reason", "fatal", "worker_error")

    def __init__(self, reason, *, fatal=False, worker_error=False):
        self.reason, self.fatal, self.worker_error = str(reason), bool(fatal), bool(worker_error)

    def __repr__(self):
        return "LayoutFailure(%r, fatal=%r, worker_error=%r)" % (self.reason, self.fatal, self.worker_error)


def numpy_identity():
    """What the handshake compares: the numpy version and file, and the Python version."""
    return {"numpy_version": str(np.__version__), "numpy_file": os.path.realpath(np.__file__),
            "python": list(sys.version_info[:3])}


# ---------------------------------------------------------------- pickling that keeps flags and mapping proxies
def _rebuild_array(reduced, writeable):
    func, args, state = reduced
    arr = func(*args)
    arr.__setstate__(state)
    if not writeable:
        arr.setflags(write=False)
    return arr


def _reduce_array(arr):
    r = arr.__reduce__()
    return _rebuild_array, ((r[0], r[1], r[2]), bool(arr.flags.writeable))


def _mapping_proxy(d):
    return types.MappingProxyType(d)


def _reduce_proxy(m):
    return _mapping_proxy, (dict(m),)


def dumps(obj):
    buf = io.BytesIO()
    p = pickle.Pickler(buf, protocol=pickle.HIGHEST_PROTOCOL)
    table = dict(copyreg.dispatch_table)
    table[np.ndarray] = _reduce_array
    table[types.MappingProxyType] = _reduce_proxy
    p.dispatch_table = table
    p.dump(obj)
    return buf.getvalue()


def _send(stream, payload):
    stream.write(struct.pack("<Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _read_exact(stream, n):
    """Read exactly n bytes (an unbuffered pipe returns short reads for large messages: loop, Fable item 4)."""
    chunks, got = [], 0
    while got < n:
        part = stream.read(n - got)
        if not part:
            break
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def _recv(stream):
    head = _read_exact(stream, 8)
    if len(head) != 8:
        raise EOFError("layout worker closed its pipe")
    n = struct.unpack("<Q", head)[0]
    data = _read_exact(stream, n)
    if len(data) != n:
        raise EOFError("layout worker closed its pipe mid-message (%d of %d bytes)" % (len(data), n))
    return data


# ---------------------------------------------------------------- worker count
def available_cpus():
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:                       # Windows / macOS
        n = os.cpu_count() or 1
    try:                                         # cgroup v2 quota (containers report the host's cores)
        with open("/sys/fs/cgroup/cpu.max", encoding="ascii") as f:
            quota, period = f.read().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(int(quota) // int(period))))
    except (OSError, ValueError):
        pass
    return max(1, n)


def worker_count():
    raw = os.environ.get(WORKERS_ENV)
    if raw is not None and raw.strip() != "":
        n = int(raw)
        if n < 0:
            raise ValueError("%s must be >= 0, got %r" % (WORKERS_ENV, raw))
        return min(n, MAX_WORKERS)
    return max(1, min(MAX_WORKERS, available_cpus() - RESERVED_CPUS))


# ---------------------------------------------------------------- parent side
class LayoutPool:
    """N worker processes; ``submit(job)`` returns a Future of the layout, or of a LayoutFailure.

    All N workers are started and handshaken in the constructor (Fable 12-12 item 2): each reports its numpy version
    and file and its Python version; any difference from this process, or a worker that does not report within
    HELLO_TIMEOUT_S, kills every worker and raises LayoutPoolError (the trainer stops; nothing falls back). A worker
    that later dies is replaced on demand by a new one that must pass the same handshake; if it does not, the pool
    is marked broken and every further job returns a fatal LayoutFailure."""

    def __init__(self, workers, layouts_module, *, identity=None):
        from concurrent.futures import ThreadPoolExecutor
        if workers < 2:
            raise ValueError("a layout pool needs >= 2 workers")
        self.workers = int(workers)
        self._layouts_name = layouts_module.__name__
        self._layouts_path = os.path.abspath(layouts_module.__file__)
        self.identity = dict(numpy_identity() if identity is None else identity)     # tests inject a mismatch
        self._idle = queue.Queue()
        self._procs = []
        self._lock = threading.Lock()
        self._started = 0
        self.broken = None
        self.hello = []
        self.stats = {"submitted": 0, "ok": 0, "failed": 0, "worker_error": 0}
        started = []
        try:
            for _ in range(self.workers):
                started.append(self._spawn())
            for proc in started:
                self._handshake(proc)
        except BaseException:
            self._kill_all()
            raise
        for proc in started:
            self._idle.put(proc)
        self._started = len(started)
        self._exec = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="mb-layout")

    def _spawn(self):
        cmd = [sys.executable, "-I", "-B", os.path.abspath(__file__), "--worker", __name__,
               self._layouts_name, self._layouts_path]
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   NUMEXPR_NUM_THREADS="1")
        env[SYSPATH_ENV] = json.dumps([p for p in sys.path if isinstance(p, str)])
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, bufsize=0, env=env)
        self._procs.append(proc)
        return proc

    def _handshake(self, proc):
        box = []
        reader = threading.Thread(target=lambda: box.append(self._read_hello(proc)), daemon=True)
        reader.start()
        reader.join(HELLO_TIMEOUT_S)
        if not box:
            raise LayoutPoolError("MB layout worker pid %s did not report its numpy within %.0f s"
                                  % (proc.pid, HELLO_TIMEOUT_S))
        got = box[0]
        if isinstance(got, BaseException):
            raise LayoutPoolError("MB layout worker pid %s failed its start handshake: %r" % (proc.pid, got))
        if got != self.identity:
            raise LayoutPoolError("MB layout worker pid %s runs a different numpy / Python than the trainer: worker %r, "
                                  "trainer %r" % (proc.pid, got, self.identity))
        self.hello.append(dict(got, pid=proc.pid))

    @staticmethod
    def _read_hello(proc):
        try:
            kind, info = pickle.loads(_recv(proc.stdout))
            if kind != "hello":
                return EOFError("first frame %r is not a hello" % (kind,))
            return info
        except BaseException as exc:             # noqa: BLE001
            return exc

    def _take(self):
        try:
            return self._idle.get_nowait()
        except queue.Empty:
            pass
        with self._lock:
            replace = self._started < self.workers
            if replace:
                self._started += 1
        if replace:
            proc = self._spawn()
            try:
                self._handshake(proc)
            except LayoutPoolError as exc:
                self.broken = str(exc)
                try:
                    proc.kill()
                except Exception:                # noqa: BLE001
                    pass
                raise
            return proc
        return self._idle.get()

    def _run(self, job):
        if self.broken:
            return LayoutFailure(self.broken, fatal=True)
        try:
            proc = self._take()
        except LayoutPoolError as exc:
            return LayoutFailure(exc, fatal=True)
        try:
            _send(proc.stdin, pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL))
            status, payload = pickle.loads(_recv(proc.stdout))
            result = pickle.loads(payload) if status == "ok" else None
        except Exception as exc:                 # noqa: BLE001 - a dead or broken worker (Fable item 4: unpickle too)
            with self._lock:
                self.stats["failed"] += 1
                self._started -= 1               # a fresh (handshaken) worker replaces it on demand
            try:
                proc.kill()
            except Exception:                    # noqa: BLE001
                pass
            return LayoutFailure("worker pid %s: %r" % (proc.pid, exc))
        self._idle.put(proc)
        with self._lock:
            self.stats["ok" if status == "ok" else "worker_error"] += 1
        if status != "ok":
            return LayoutFailure(payload.decode("utf-8", "replace"), worker_error=True)
        return result

    def submit(self, job):
        with self._lock:
            self.stats["submitted"] += 1
        return self._exec.submit(self._run, job)

    def _kill_all(self):
        for proc in self._procs:
            try:
                proc.kill()
            except Exception:                    # noqa: BLE001
                pass
        for proc in self._procs:
            try:
                proc.wait(timeout=5)
            except Exception:                    # noqa: BLE001
                pass
            for stream in (proc.stdin, proc.stdout):
                try:
                    stream.close()
                except Exception:                # noqa: BLE001
                    pass

    def close(self):
        """Cancel the queued jobs and kill the workers at once (box run 12-12: a graceful close let the interpreter
        wait for the queued next-episode builds at exit; a killed worker's job returns None)."""
        self._exec.shutdown(wait=False, cancel_futures=True)
        self._kill_all()


_POOL = [None, False]          # [pool, closed]
_POOL_LOCK = threading.Lock()


def shared_pool(layouts_module):
    """The process's pool (created on first use), or None when the worker count is < 2."""
    with _POOL_LOCK:
        if _POOL[0] is None and not _POOL[1]:
            n = worker_count()
            if n < 2:
                _POOL[1] = True
                return None
            _POOL[0] = LayoutPool(n, layouts_module)
            # close BEFORE concurrent.futures joins its worker threads at interpreter exit (threading's exit hooks
            # run in reverse registration order and before atexit), so queued builds are cancelled, not awaited
            register = getattr(threading, "_register_atexit", None)
            if register is not None:
                register(_close_shared)
            else:                                # pragma: no cover - Python < 3.9
                import atexit
                atexit.register(_close_shared)
        return _POOL[0]


def _close_shared():
    with _POOL_LOCK:
        pool, _POOL[0], _POOL[1] = _POOL[0], None, True
    if pool is not None:
        pool.close()


# ---------------------------------------------------------------- worker side
def _load_as(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _stub_parents(name):
    parts = name.split(".")
    for i in range(1, len(parts)):
        pkg = ".".join(parts[:i])
        if pkg not in sys.modules:
            sys.modules[pkg] = types.ModuleType(pkg)        # empty placeholder: nothing of the package runs here


def _worker_main(self_name, layouts_name, layouts_path):
    if not any(isinstance(f, _WorkerImportGuard) for f in sys.meta_path):   # installed at the top of this file
        sys.meta_path.insert(0, _WorkerImportGuard())
    out = sys.stdout.buffer
    sys.stdout = sys.stderr                               # stray prints must not corrupt the frame stream
    inp = sys.stdin.buffer
    _stub_parents(self_name)
    me = _load_as(self_name, os.path.abspath(__file__))
    _stub_parents(layouts_name)
    layouts = _load_as(layouts_name, layouts_path)
    _send(out, pickle.dumps(("hello", numpy_identity()), protocol=pickle.HIGHEST_PROTOCOL))
    while True:
        try:
            job = pickle.loads(_recv(inp))
        except EOFError:
            return
        task, tier, vessel, rng, max_attempts, wall, mb_version = job
        try:
            lay = layouts.build_layout(task, int(tier), vessel, rng, max_attempts=max_attempts, wall_version=wall,
                                       moving_basin_version=mb_version)
            reply = ("ok", me.dumps(lay))
        except BaseException as exc:                      # noqa: BLE001 - the parent rebuilds serially
            reply = ("err", repr(exc).encode("utf-8", "replace"))
        _send(out, pickle.dumps(reply, protocol=pickle.HIGHEST_PROTOCOL))


if __name__ == "__main__" and len(sys.argv) == 5 and sys.argv[1] == "--worker":
    _worker_main(sys.argv[2], sys.argv[3], sys.argv[4])
