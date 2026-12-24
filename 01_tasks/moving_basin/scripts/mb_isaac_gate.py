"""MB fast-path launch gate in the REAL Isaac process (Fable 12-12 item 5(c); 总管 12-12: a run-flow gate of the
re-signed RUN20261211-15 and -23, after --precheck and before the smoke).

What it checks, in the trainer's own interpreter and environment, after Isaac Sim is up (AppLauncher, headless):
  1. USVBENCH_MOVING_BASIN_VERSION resolves to 2, and the layout pool would be on (worker count >= 2).
  2. Start handshake: a 2-worker LayoutPool is started from THIS interpreter (sys.executable, -I, the parent's sys.path);
     every worker must report the same numpy version + file and Python version (mb_layout_pool.LayoutPool).
  3. One key bit for bit: moving_basin / blueboat_v2 / tier 2, key (seed 42, env 0, episode 0), built once by a
     worker and once serially in this process: a canonical content digest (every array's dtype / shape / flag /
     bytes, every float's bits; canonical_digest) must be equal, a deep field-by-field compare must pass, and both
     scenarios must have the same geometry id. (Raw pickle bytes are not comparable: they encode object sharing.)
Writes into --out-dir: gate.log, gate.json, and exactly one marker:
  GATE-ISAAC-OK    every check passed in a real Isaac process
  GATE-ISAAC-FAIL  any check failed / raised / timed out; a STOP file is written next to it (the run flow stops:
                   no smoke, no training)
  GATE-CPU-DRYRUN-OK  only with --no-isaac (5070 test of the script; never accepted by the run flow)
Test switches (never in the run flow): --no-isaac (skip AppLauncher; CPU stubs not needed, the gate imports the
layout modules by path), --fake-mismatch (inject a wrong numpy version into the handshake: must give FAIL).
Usage on the box (same python + env as the trainer, from the tree root):
  <trainer python> -B scripts/mb_isaac_gate.py --headless --out-dir <run dir>/gate_isaac
Exit code: 0 = OK, 2 = FAIL, 3 = watchdog timeout (also FAIL + STOP).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import threading
import time
import traceback
import types

ROOT = Path(__file__).resolve().parents[1]
KEY = {"task": "moving_basin", "vessel": "blueboat_v2", "tier": 2, "seed": 42, "env": 0, "episode": 0}
GATE_SCHEMA = "usvb.mb_isaac_gate/1"


class GateFail(Exception):
    pass


def same(a, b, path="x"):
    """Deep bitwise compare (as tasks/hazard_nav/test_mb_fastpath.same)."""
    import numpy as np
    if type(a) is not type(b):
        raise GateFail("%s: type %r != %r" % (path, type(a), type(b)))
    if isinstance(a, np.ndarray):
        if (a.dtype, a.shape, a.flags.writeable) != (b.dtype, b.shape, b.flags.writeable):
            raise GateFail("%s: array meta differs" % path)
        if a.dtype == object:
            for i, (x, y) in enumerate(zip(a.ravel(), b.ravel())):
                same(x, y, "%s[%d]" % (path, i))
        elif a.tobytes() != b.tobytes():
            raise GateFail("%s: array bytes differ" % path)
    elif isinstance(a, float):
        if struct.pack("<d", a) != struct.pack("<d", b):
            raise GateFail("%s: float %r != %r" % (path, a, b))
    elif isinstance(a, np.generic):
        if a.tobytes() != b.tobytes() or a.dtype != b.dtype:
            raise GateFail("%s: scalar %r != %r" % (path, a, b))
    elif isinstance(a, (dict, types.MappingProxyType)):
        if list(a.keys()) != list(b.keys()):
            raise GateFail("%s: keys differ" % path)
        for k in a:
            same(a[k], b[k], "%s[%r]" % (path, k))
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise GateFail("%s: len %d != %d" % (path, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, "%s[%d]" % (path, i))
    elif dataclasses.is_dataclass(a) and not isinstance(a, type):
        for f in dataclasses.fields(a):
            same(getattr(a, f.name), getattr(b, f.name), "%s.%s" % (path, f.name))
    elif hasattr(a, "__dict__") and not isinstance(a, (type, types.ModuleType, types.FunctionType)):
        same(vars(a), vars(b), path + ".__dict__")
    elif a != b:
        raise GateFail("%s: %r != %r" % (path, a, b))


def canonical_digest(obj):
    """sha256 over a canonical walk of the object: every array's dtype, shape, write flag and raw bytes, every float's
    IEEE bits, every type name, key and value, in field order. Pickle bytes are NOT usable for this: they encode
    which sub-objects are shared (a serially built layout shares one dtype object between its numpy scalars, an
    unpickled one does not), so even a layout and its own pickle round trip pickle to different bytes."""
    import numpy as np
    h = hashlib.sha256()

    def put(tag, data=b""):
        h.update(tag.encode("utf-8") + b"\x00" + struct.pack("<Q", len(data)) + data)

    def walk(a):
        put("T", type(a).__qualname__.encode("utf-8"))
        if isinstance(a, np.ndarray):
            put("A", ("%s|%r|%d" % (a.dtype.str, a.shape, a.flags.writeable)).encode())
            if a.dtype == object:
                for x in a.ravel():
                    walk(x)
            else:
                put("B", np.ascontiguousarray(a).tobytes())
        elif isinstance(a, float):
            put("F", struct.pack("<d", a))
        elif isinstance(a, np.generic):
            put("S", a.dtype.str.encode() + b"|" + a.tobytes())
        elif isinstance(a, (dict, types.MappingProxyType)):
            put("D", str(len(a)).encode())
            for k in a:
                walk(k)
                walk(a[k])
        elif isinstance(a, (list, tuple)):
            put("L", str(len(a)).encode())
            for x in a:
                walk(x)
        elif dataclasses.is_dataclass(a) and not isinstance(a, type):
            for f in dataclasses.fields(a):
                put("N", f.name.encode())
                walk(getattr(a, f.name))
        elif hasattr(a, "__dict__") and not isinstance(a, (type, types.ModuleType, types.FunctionType)):
            walk(vars(a))
        else:
            put("R", repr(a).encode("utf-8"))
    walk(obj)
    return h.hexdigest()


class Gate:
    def __init__(self, out_dir, mode):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        for name in ("GATE-ISAAC-OK", "GATE-ISAAC-FAIL", "GATE-CPU-DRYRUN-OK", "STOP"):
            if (self.out / name).exists():
                raise SystemExit("gate: %s already exists in %s; use a fresh --out-dir" % (name, self.out))
        self.mode = mode
        self.record = {"schema": GATE_SCHEMA, "mode": mode, "key": KEY, "checks": [], "started_utc": _utc()}
        self._log = open(self.out / "gate.log", "a", encoding="utf-8")
        self._done = threading.Lock()

    def log(self, msg):
        line = "%s %s" % (_utc(), msg)
        self._log.write(line + "\n")
        self._log.flush()
        print("MB-GATE " + line, flush=True)

    def check(self, name, ok, detail):
        self.record["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        self.log("%s %s: %s" % ("PASS" if ok else "FAIL", name, detail))
        if not ok:
            raise GateFail("%s: %s" % (name, detail))

    def finish(self, ok, reason=""):
        if not self._done.acquire(blocking=False):
            return
        self.record.update(finished_utc=_utc(), ok=bool(ok), reason=reason)
        (self.out / "gate.json").write_text(json.dumps(self.record, indent=1, default=str), encoding="utf-8")
        if ok:
            marker = "GATE-ISAAC-OK" if self.mode == "isaac" else "GATE-CPU-DRYRUN-OK"
            (self.out / marker).write_text(_utc() + "\n", encoding="ascii")
        else:
            (self.out / "GATE-ISAAC-FAIL").write_text("%s %s\n" % (_utc(), reason), encoding="utf-8")
            (self.out / "STOP").write_text("MB Isaac gate failed: %s\nno smoke, no training\n" % reason,
                                           encoding="utf-8")
        self.log("RESULT %s %s" % ("OK" if ok else "FAIL", reason))
        self._log.close()


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_checks(gate, args):
    if gate.mode == "isaac":
        from isaaclab.app import AppLauncher
        launcher = AppLauncher(headless=True, device=args.device)
        gate.simulation_app = launcher.app
        import isaacsim                                   # noqa: F401  (proves the real stack is loaded)
        gate.check("isaac_process", "isaacsim" in sys.modules and "omni" in sys.modules,
                   "isaacsim %s, python %s" % (getattr(sys.modules.get("isaacsim"), "__file__", "?"), sys.executable))
        sys.path.insert(0, str(ROOT))
        from tasks.hazard_nav import journal_hazard_nav as J
        from tasks._shared import mb_layout_pool as P
        layouts = J.layouts
    else:
        for pkg in ("tasks", "tasks._shared"):            # placeholders so pickle can resolve the dotted names
            sys.modules.setdefault(pkg, types.ModuleType(pkg))
        layouts = _load("tasks._shared.journal_layouts_v2", ROOT / "tasks" / "_shared" / "journal_layouts_v2.py")
        P = _load("tasks._shared.mb_layout_pool", ROOT / "tasks" / "_shared" / "mb_layout_pool.py")
        J = None
    import numpy as np
    mb = layouts._moving_basin_v2()
    version = mb.resolve_version(None)
    gate.check("mb_version", version == 2, "USVBENCH_MOVING_BASIN_VERSION resolves to %r" % (version,))
    n = P.worker_count()
    gate.check("pool_on", n >= 2, "worker_count() = %d (%s=%r)" % (n, P.WORKERS_ENV, os.environ.get(P.WORKERS_ENV)))
    identity = P.numpy_identity()
    if args.fake_mismatch:
        identity = dict(identity, numpy_version=identity["numpy_version"] + "-FAKE")
        gate.log("TEST SWITCH --fake-mismatch: the handshake expects numpy_version %r" % identity["numpy_version"])
    try:
        pool = P.LayoutPool(2, layouts, identity=identity)
    except P.LayoutPoolError as exc:
        gate.check("handshake", False, str(exc))
    gate.check("handshake", len(pool.hello) == 2 and all(
        {k: h[k] for k in identity} == identity for h in pool.hello), "workers %r, trainer %r" % (pool.hello, identity))
    try:
        if J is not None:
            wall = J.plans.check_wall_version(KEY["task"], 1)
            gen = lambda: J.scenario_generator(KEY["seed"], KEY["env"], KEY["episode"], J.LAYOUT_GROUP + KEY["task"])
            attempts = J.LAYOUT_MAX_ATTEMPTS
        else:
            rng_mod = _load("tasks._shared.scenario_rng", ROOT / "tasks" / "_shared" / "scenario_rng.py")
            wall, attempts = 1, 200
            gen = lambda: rng_mod.numpy_generator(rng_mod.SCENARIO_PROTOCOL_VERSION, KEY["seed"], KEY["env"],
                                                  KEY["episode"], "journal_v2_layout." + KEY["task"])
        t0 = time.perf_counter()
        got = pool.submit((KEY["task"], KEY["tier"], KEY["vessel"], gen(), attempts, wall, version)).result(
            timeout=args.timeout_s)
        t_pool = time.perf_counter() - t0
        gate.check("pool_build", not isinstance(got, P.LayoutFailure), "%r in %.1f s" % (
            got if isinstance(got, P.LayoutFailure) else "layout", t_pool))
        t0 = time.perf_counter()
        ser = layouts.build_layout(KEY["task"], KEY["tier"], KEY["vessel"], gen(), max_attempts=attempts,
                                   wall_version=wall, moving_basin_version=version)
        t_ser = time.perf_counter() - t0
        d_pool, d_ser = canonical_digest(got), canonical_digest(ser)
        gate.check("content_digest_equal", d_pool == d_ser, "canonical content sha256 pool %s serial %s (serial %.1f s)"
                   % (d_pool, d_ser, t_ser))
        try:
            same(got, ser, "layout")
            gate.check("deep_equal", True, "field by field, bit for bit")
        except GateFail as exc:
            gate.check("deep_equal", False, str(exc))
        info = {"geometry_hash": ser.geometry_hash, "content_sha256": d_ser, "attempts": int(ser.attempts),
                "rejections": dict(ser.rejections), "numpy": identity if not args.fake_mismatch else None}
        if J is not None:
            sp = J._build_scenario(KEY["task"], KEY["vessel"], KEY["tier"], KEY["seed"], KEY["env"], KEY["episode"],
                                   attempts, wall, lay=got)
            ss = J._build_scenario(KEY["task"], KEY["vessel"], KEY["tier"], KEY["seed"], KEY["env"], KEY["episode"],
                                   attempts, wall, lay=ser)
            gate.check("scenario_id", sp.geometry_id == ss.geometry_id, "geometry_id %s" % ss.geometry_id)
            info["geometry_id"] = ss.geometry_id
        gate.record["key_result"] = info
        gate.log("INFO key result (for comparison with the CPU tests; not a gate condition): %s" % json.dumps(info))
    finally:
        pool.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--no-isaac", action="store_true", help="TEST ONLY: no AppLauncher (writes GATE-CPU-DRYRUN-OK)")
    ap.add_argument("--fake-mismatch", action="store_true", help="TEST ONLY: wrong numpy version in the handshake")
    args = ap.parse_args()
    gate = Gate(args.out_dir, "cpu-dryrun" if args.no_isaac else "isaac")
    gate.record["argv"] = sys.argv
    gate.record["test_switches"] = {"no_isaac": args.no_isaac, "fake_mismatch": args.fake_mismatch}
    if args.fake_mismatch:
        gate.log("TEST SWITCH --fake-mismatch is set: this run must FAIL")

    def watchdog():
        time.sleep(args.timeout_s + 300.0)
        gate.finish(False, "watchdog: the gate did not finish within %.0f s" % (args.timeout_s + 300.0))
        os._exit(3)
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        run_checks(gate, args)
        ok, reason = True, ""
    except GateFail as exc:
        ok, reason = False, str(exc)
    except BaseException as exc:                          # noqa: BLE001
        ok, reason = False, "exception %r" % (exc,)
        gate.log(traceback.format_exc())
    gate.finish(ok, reason)
    sys.stdout.flush()
    os._exit(0 if ok else 2)                              # no Kit shutdown wait: the markers are written


if __name__ == "__main__":
    main()
