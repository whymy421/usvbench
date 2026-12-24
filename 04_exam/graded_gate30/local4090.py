"""The limits on the 4080 (<HOST>), for the docking exam of DK43S: the file of chain 42's harbour pack, only this line changed. It keeps its old name.
Below-normal priority and threads 16-31 as the running packs there, torch capped at 0.25 of the GPU (cap_run.py); every 10 s a look at the
started process tree and this launcher: above 4096 MB dedicated GPU memory or 10240 MB committed memory, or past the guard time, the started
tree only is ended.  Nothing starts beside another program of ours (python from <LOCAL>), or with too little free memory."""
import ctypes
import os
import re
import subprocess
import sys
import time
from pathlib import Path

FRACTION, THREADS = "0.25", list(range(16, 32))
MAX_GPU_MB, MAX_COMMIT_MB, ROOM_MB, FREE_GPU_MIB, SAMPLE_S = 4096, 10240, 300, 5000, 10
FREE_COMMIT_MB, FREE_RAM_MB = 12288, 12288
USV = re.compile(r"train_journal_ppo|a11_eval|a11_relay|eval_v6_frozen|eval_mppi|cap_run|usvbexec|run_cell|run_relay|run_DK43S|run_dock|"
                 r"run_trial|record_obs|run_harbour|run_train|train_notes")
OURS = re.compile(r"C:[\\/]+usvb[\\/]", re.I)                         # any python started from our folder there, its interpreter included
PEAKS = []                              # one dict per started program
MEMORY = []                             # the reasons of programs ended for memory


def python_path(root):
    """hydra 1.3.4 first (the bundle's own copy, as on the 4090; the environment here has the same version), then warp."""
    over = Path(root) / "overlay_hydra134"
    warp = Path(sys.executable).parents[1] / "Lib/site-packages/isaacsim/extscache/omni.warp.core-1.8.2+wx64"
    if not (over / "hydra").is_dir() or not warp.is_dir():
        raise SystemExit("REFUSE missing %s or %s" % (over, warp))
    return os.pathsep.join((str(over), str(warp)))


def lower():
    """This process, and with it everything it starts: below-normal priority, threads 16-31."""
    import psutil
    me = psutil.Process()
    me.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    me.cpu_affinity(THREADS)
    if sorted(me.cpu_affinity()) != THREADS:
        raise SystemExit("REFUSE not bound to threads 16-31")


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (n, ctypes.c_uint64) for n in ("phys", "phys_free", "commit", "commit_free", "virt", "virt_free", "ext_free")]


def short_of_memory():
    """A reason not to start: too little free memory of the whole machine; None = enough."""
    m = MemoryStatus()
    m.length = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        return "the free memory cannot be read"
    ram, commit = m.phys_free // 1048576, m.commit_free // 1048576
    return "only %d MB of memory and %d MB of commit free, %d and %d needed" % (ram, commit, FREE_RAM_MB, FREE_COMMIT_MB) \
        if ram < FREE_RAM_MB or commit < FREE_COMMIT_MB else None


def busy():
    """A reason not to start: another training / exam program of ours, or too little free memory. Other programs are left alone."""
    import psutil
    mine = {os.getpid()} | {p.pid for p in psutil.Process().parents()}
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        name, line = (p.info["name"] or "").lower(), " ".join(p.info["cmdline"] or [])
        if p.info["pid"] not in mine and (name.startswith(("python", "powershell")) and USV.search(line) or name.startswith("python") and OURS.search(line)):
            return "another program of ours runs: pid %d %s" % (p.info["pid"], line[:160])
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                       timeout=120, creationflags=0x08000000)
    if r.returncode != 0:
        return "nvidia-smi failed"
    free = int(r.stdout.splitlines()[0])
    return "only %d MiB of GPU memory free, %d needed" % (free, FREE_GPU_MIB) if free < FREE_GPU_MIB else short_of_memory()


def gpu_mb(pids):
    """Dedicated GPU memory of these processes in MB (Windows' own counter; nvidia-smi gives none per process), None = not readable."""
    try:
        import pywintypes  # noqa: F401  (loads the DLL win32pdh needs)
        import win32pdh
        q = win32pdh.OpenQuery()
        try:
            c = win32pdh.AddEnglishCounter(q, r"\GPU Process Memory(*)\Dedicated Usage")
            win32pdh.CollectQueryData(q)
            got = dict(win32pdh.GetFormattedCounterArray(c, win32pdh.PDH_FMT_LARGE))
        finally:
            win32pdh.CloseQuery(q)
    except Exception:                                                 # the same counter through WMI
        try:
            r = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                                "Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | "
                                "ForEach-Object { $_.Name + ' ' + $_.DedicatedUsage }"],
                               capture_output=True, text=True, timeout=60, creationflags=0x08000000)
            got = {x.split()[0]: int(x.split()[1]) for x in r.stdout.splitlines() if len(x.split()) == 2}
        except Exception:
            return None
    if not got:
        return None
    return sum(v for name, v in got.items() if name.startswith("pid_") and int(name.split("_")[1]) in pids) / 1048576.0


def family(proc):
    import psutil
    try:
        return [proc] + proc.children(recursive=True)
    except psutil.Error:
        return []


def watch(name, cmd, log, env, cwd, limit, say):
    """Run one program; its exit code, or None when it was ended for a limit. Every sample goes to <log>.use.csv."""
    import psutil
    if gpu_mb({os.getpid()}) is None:
        raise SystemExit("STOP the GPU memory per process cannot be read: nothing started")
    with open(log, "xb") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=str(cwd),
                             creationflags=0x00004000 | 0x08000000)              # below normal, no window
    proc, me, t0 = psutil.Process(p.pid), psutil.Process(), time.time()
    last, used, blind, gpu_top, commit_top, why = t0, 0.0, 0, 0.0, 0.0, None
    say("START", name, "pid", p.pid, "guard %d s, limits %d MB GPU and %d MB committed" % (limit, MAX_GPU_MB, MAX_COMMIT_MB))
    while True:
        try:
            p.wait(SAMPLE_S)
            break
        except subprocess.TimeoutExpired:
            pass
        now, procs, commit, stopped = time.time(), family(proc), 0.0, False
        for q in procs + [me]:
            try:
                commit += q.memory_info().private / 1048576.0
                stopped = stopped or (q.pid == p.pid and q.status() == psutil.STATUS_STOPPED)
            except psutil.Error:
                pass
        used += 0.0 if stopped else min(now - last, 60.0)
        last, gpu = now, gpu_mb({q.pid for q in procs})
        blind = blind + 1 if gpu is None else 0
        gpu_top, commit_top = max(gpu_top, gpu or 0.0), max(commit_top, commit)
        with open(str(log) + ".use.csv", "a", encoding="ascii") as f:
            f.write("%s,%s,%.0f,%d%s\n" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "?" if gpu is None else "%.0f" % gpu,
                                          commit, len(procs), ",suspended" if stopped else ""))
        if gpu is not None and gpu > MAX_GPU_MB:
            why = "%.0f MB of GPU memory" % gpu
            MEMORY.append(why)
        elif commit > MAX_COMMIT_MB:
            why = "%.0f MB of committed memory" % commit
            MEMORY.append(why)
        elif used > limit:
            why = "guard time %d s" % limit
        elif blind >= 30:
            why = "GPU memory not readable for 5 minutes"
        if why:
            say("OVER LIMIT", name, why, "- ending pid %d and its children only" % p.pid)
            for q in reversed(family(proc)):
                try:
                    q.kill()
                except psutil.Error:
                    pass
            p.wait(60)
            break
    s = time.time() - t0
    PEAKS.append({"name": name, "gpu_mb": round(gpu_top), "commit_mb": round(commit_top), "seconds": round(s)})
    say("PEAK", name, "GPU %.0f MB, committed %.0f MB, %.0f s, exit %s" % (gpu_top, commit_top, s, p.returncode))
    return None if why else p.returncode


def capped(log):
    return "CAP-RUN torch memory fraction 0.250" in Path(log).read_text(encoding="utf-8", errors="replace")
