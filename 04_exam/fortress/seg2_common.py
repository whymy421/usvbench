"""Shared parts of the diagnosis FOSEG2DIAG, from seg1_door_4080\\pack\\seg1_common.py. Standard library only. Everything is in this file's
folder, the code tree too (its own zip, unpacked once). Every run is scripts/a11_relay_exam.py of the training's own tree, calm."""
import ctypes
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ZIP = "tree_relay_88a1e60.zip"
CODE = "b92a5cf1882e1d46608ba9a6ad2ce51b35bc8c687631218e3c440e3586af49c2"
FILES = 7                                                 # in MANIFEST.txt
LIMIT_S = 2400                                            # diag2.py sets it for each step
START_GPU_MIB, START_COMMIT_GB, STOP_COMMIT_GB = 7000, 14.0, 6.0      # free: before a run / while it runs (commit = memory promised to programs)
BOAT = "fbd0e78a2617c569bdf88006a914680124768ddea4c8f2da9214236ba86b2965"      # assets_v2/blueboat_v2.usda


class Stop(Exception):
    def __init__(self, text, code=2):
        super().__init__(text)
        self.code = code


def need(ok, text):
    if not ok:
        raise Stop(text)


def rj(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_new(p, doc):
    with open(p, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


def say(log, text):
    if sys.stdout is not None:                               # none when started detached; its code page may lack Chinese
        print(text.encode("ascii", "backslashreplace").decode(), flush=True)
    with open(HERE / log, "a", encoding="utf-8", newline="\n") as f:
        f.write("%s %s\n" % (utc(), text))


# ---------------------------------------------------------------- what must be right before anything runs
def verify_pack():
    rows = [x.split("  ", 1) for x in (HERE / "MANIFEST.txt").read_text(encoding="utf-8").splitlines() if x]
    need(len(rows) == FILES, "MANIFEST lists %d files, not %d" % (len(rows), FILES))
    for want, name in rows:
        need((HERE / name).is_file() and sha(HERE / name) == want, "MANIFEST: %s" % name)
    return sha(HERE / "MANIFEST.txt")


def verify_tree():                                                       # the tree lies beside this file
    tree = HERE / "tree"
    if not tree.exists():
        with zipfile.ZipFile(HERE / ZIP) as z:
            z.extractall(tree)
    need((tree / "scripts" / "code_tree.py").is_file(), "no code tree at %s" % tree)
    sys.path.insert(0, str(tree / "scripts"))
    import code_tree
    got = code_tree.manifest_from_tree(tree)[2]
    need(got == CODE, "code fingerprint %s, not the training's %s" % (got, CODE))
    need(sha(tree / "assets_v2" / "blueboat_v2.usda") == BOAT, "boat model blueboat_v2.usda")
    return tree


class Info(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32)] + [(n, ctypes.c_size_t) for n in ("CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
                "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")] + [(n, ctypes.c_uint32) for n in ("Handles", "Processes", "Threads")]


def free_commit_gb():
    """What Windows can still promise to programs on this machine, GB; 0 when it cannot be read."""
    x = Info()
    x.cb = ctypes.sizeof(x)
    ok = ctypes.windll.kernel32.K32GetPerformanceInfo(ctypes.byref(x), x.cb)
    return (x.CommitLimit - x.CommitTotal) * x.PageSize / 1024.0 ** 3 if ok else 0.0


def smi(*what):
    p = subprocess.run(["nvidia-smi", "--format=csv,noheader,nounits"] + list(what), capture_output=True, text=True, timeout=120,
                       stdin=subprocess.DEVNULL, creationflags=0x08000000)
    need(p.returncode == 0, "nvidia-smi failed")
    return p.stdout


def busy():
    free = shutil.disk_usage(HERE).free / 1e9
    if free < 20:
        return "disk: %.1f GB free, 20 needed" % free
    if free_commit_gb() < START_COMMIT_GB:
        return "memory: %.1f GB can still be promised, %.0f needed" % (free_commit_gb(), START_COMMIT_GB)
    hit = [x for x in smi("--query-compute-apps=process_name").splitlines() if "python" in x.lower() or "kit.exe" in x.lower()]
    mib = int(smi("--query-gpu=memory.free").split()[0])
    return "the GPU is not free: %d MiB free, %s" % (mib, hit) if hit or mib < START_GPU_MIB else None


def machine_problem():
    """Looks only; ends nothing. None = free. Three looks, 20 s apart: the evaluation before may still be closing."""
    for n in range(3):
        if n:
            time.sleep(20)
        got = busy()
        if got is None:
            return None
    return got


# ---------------------------------------------------------------- one evaluation
def environment():
    e = {k: v for k, v in os.environ.items() if not k.startswith(("USVBENCH_", "USVB_", "PYTHON"))}
    e.update(OMNI_KIT_ACCEPT_EULA="YES", PYTHONDONTWRITEBYTECODE="1", USVBENCH_REFEREE="vnext", USVBENCH_SA_RULE="state_anchored_v4")
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        e[v] = "3"
    warp = Path(sys.executable).parents[1] / r"Lib\site-packages\isaacsim\extscache\omni.warp.core-1.8.2+wx64"
    need(warp.is_dir(), "missing %s" % warp)
    hydra = importlib.metadata.version("hydra-core")                      # the environment's own; no overlay
    need(hydra == "1.3.4", "hydra-core %s, not 1.3.4" % hydra)
    e["PYTHONPATH"] = str(warp)
    return e


def exam_command(tree, kinds, checkpoint, checkpoint_sha, norm, label, seed, out, most):
    """lane_run.py KINDS PROGRAM RECORD-PREFIX DECISIONS + the exam program's own arguments. --smoke: the only way it takes a seed of our own."""
    return [sys.executable, "-B", str(HERE / "lane_run.py"), ",".join(kinds), str(Path(tree) / "scripts" / "a11_relay_exam.py"), str(out), str(most),
            "--checkpoint", str(checkpoint), "--checkpoint-sha256", checkpoint_sha, "--segment", "lane", "--phases", ",".join(kinds),
            "--scene-seed", str(seed), "--obs-speed-norm", norm, "--label", label, "--out", str(out), "--phase-wall-s", "1500", "--host-class", "4080",
            "--smoke"]


def run_exam(cmd, tree, log):
    """(exit code, seconds); 124 = over LIMIT_S, 125 = the machine is running out of memory: then only our own child is ended. Every 10 s one line
    in <log>.mem.csv: UTC, commit memory still free on the machine (GB), GPU memory in use (MiB, everybody's)."""
    log, t0, least, most, why = Path(log), time.time(), free_commit_gb(), 0, None
    with open(log, "xb") as f, open(str(log) + ".mem.csv", "x", encoding="ascii", buffering=1) as m:
        m.write("utc,free_commit_gb,gpu_used_mib\n")
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=environment(), cwd=str(tree),
                             creationflags=0x08000000 | 0x00004000)       # no window, below normal
        while True:
            try:
                rc = p.wait(10)
                break
            except subprocess.TimeoutExpired:
                pass
            free = free_commit_gb()
            try:
                used = int(smi("--query-gpu=memory.used").split()[0])
            except Exception:                                              # noted as 0; never a reason to end the run
                used = 0
            m.write("%s,%.1f,%d\n" % (utc(), free, used))
            least, most = min(least, free), max(most, used)
            why = 125 if free < STOP_COMMIT_GB else 124 if time.time() - t0 > LIMIT_S else None
            if why:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, creationflags=0x08000000)
                p.wait(60)
                rc = why
                break
    say("watch.log", "%s: exit %s, least free commit %.1f GB, most GPU in use %d MiB" % (log.name, rc, least, most))
    return rc, time.time() - t0


def main(work, log):
    if os.name == "nt":                                                   # below normal, cores 16-31 as the other packs there; inherited
        me = ctypes.c_void_p(-1)
        ctypes.windll.kernel32.SetPriorityClass(me, 0x4000)
        if (os.cpu_count() or 0) >= 32:
            ctypes.windll.kernel32.SetProcessAffinityMask(me, ctypes.c_size_t(0xFFFF0000))
    try:
        work()
        return 0
    except Stop as exc:
        say(log, "%s: %s" % ("STOP" if exc.code != 2 else "REFUSED", exc))
        return exc.code
    except Exception as exc:                                              # started detached: nobody would see the traceback
        say(log, "FAIL %s: %s" % (type(exc).__name__, exc))
        return 9
