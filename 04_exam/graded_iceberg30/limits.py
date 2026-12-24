"""The limits of the run machine (= harbour_wamv_formal_20261224/run/limits.py; every number and name comes from MACHINE.json beside this file).
New here: quiet() for steps that may run beside others, run_quiet() so that the CPU programs are watched too, SHORT (stops caused by the whole machine).
Below-normal priority, bound threads, torch capped (cap_run.py). Every 2 s a look at the free commit memory of the whole machine: below the line
the program WE started, and only that, is ended, and the six largest programs are written down. Every 10 s a look at our own process tree.
Nothing starts beside another program of ours or with too little free memory. Programs of others are only read, never touched."""
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PACK = Path(__file__).resolve().parent
M = json.loads((PACK / "MACHINE.json").read_text(encoding="utf-8"))
span = lambda x: list(range(x[0], x[1] + 1))  # noqa: E731
FRACTION, THREADS, QUIET_THREADS = M["torch_gpu_fraction"], span(M["threads"]), span(M["quiet_threads"])
MAX_GPU_MB, MAX_COMMIT_MB, ROOM_MB, FREE_GPU_MIB = M["max_gpu_mb"], M["max_commit_mb"], M["commit_room_mb"], M["free_gpu_mib"]
FREE_COMMIT_MB, FREE_RAM_MB, STOP_FREE_COMMIT_MB = M["free_commit_mb"], M["free_ram_mb"], M["stop_free_commit_mb"]
SAMPLE_S, COMMIT_SAMPLE_S = 10, 2
USV = re.compile(r"train_journal_ppo|a11_eval|a11_relay|eval_v6_frozen|eval_mppi|cap_run|usvbexec|run_cell|run_relay|run_DK43S|run_dock|"
                 r"run_trial|record_obs|run_harbour|run_train|train_notes")
OURS = re.compile(re.escape(M["our_folder"]).replace(r"\\", r"[\\/]+") + r"[\\/]", re.I)     # any python started from our folder there
MEMORY = []                             # the reasons of programs ended for memory
SHORT = []                              # those of them that were the whole machine's, not our own size


def python_path(root):
    """hydra 1.3.4 first (the bundle's own copy, as on the 4090; the environment here has the same version), then warp."""
    over = Path(root) / "overlay_hydra134"
    warp = Path(sys.executable).parents[1] / "Lib/site-packages/isaacsim/extscache/omni.warp.core-1.8.2+wx64"
    if not (over / "hydra").is_dir() or not warp.is_dir():
        raise SystemExit("REFUSE missing %s or %s" % (over, warp))
    return os.pathsep.join((str(over), str(warp)))


def settle_at(priority, threads):
    import psutil
    me, want = psutil.Process(), {"below_normal": psutil.BELOW_NORMAL_PRIORITY_CLASS, "idle": psutil.IDLE_PRIORITY_CLASS}[priority]
    me.nice(want)
    me.cpu_affinity(threads)
    if sorted(me.cpu_affinity()) != threads or me.nice() != want:
        raise SystemExit("REFUSE not at %s priority on threads %d-%d" % (priority, threads[0], threads[-1]))


def lower():
    """This process, and with it everything it starts."""
    settle_at(M["priority"], THREADS)


def quiet():
    """For the steps that may run beside other programs of ours: idle priority, other threads than the exams."""
    settle_at("idle", QUIET_THREADS)


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (n, ctypes.c_uint64) for n in ("phys", "phys_free", "commit", "commit_free", "virt", "virt_free", "ext_free")]


def free_memory():
    """(free memory, free commit memory) of the whole machine in MB, or None."""
    m = MemoryStatus()
    m.length = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        return None
    return m.phys_free // 1048576, m.commit_free // 1048576


def short_of_memory():
    """A reason not to start: too little free memory or disk of the whole machine; None = enough."""
    got = free_memory()
    if got is None:
        return "the free memory cannot be read"
    ram, commit = got
    if ram < FREE_RAM_MB or commit < FREE_COMMIT_MB:
        return "only %d MB of memory and %d MB of commit free, %d and %d needed" % (ram, commit, FREE_RAM_MB, FREE_COMMIT_MB)
    disk = shutil.disk_usage(PACK).free // 1000000000
    return "only %d GB of disk free, %d needed" % (disk, M["free_disk_gb"]) if disk < M["free_disk_gb"] else None


def busy():
    """A reason not to start: another training / exam program of ours, or too little free memory. Other programs are left alone."""
    import psutil
    mine = {os.getpid()} | {p.pid for p in psutil.Process().parents()}
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        name, line = (p.info["name"] or "").lower(), " ".join(p.info["cmdline"] or [])
        if p.info["pid"] not in mine and (name.startswith(("python", "powershell")) and USV.search(line) or name.startswith("python") and OURS.search(line)):
            return "another program of ours runs: pid %d %s" % (p.info["pid"], line[:160])
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                       timeout=120, stdin=subprocess.DEVNULL, creationflags=0x08000000)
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
                               capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, creationflags=0x08000000)
            got = {x.split()[0]: int(x.split()[1]) for x in r.stdout.splitlines() if len(x.split()) == 2}
        except Exception:
            return None
    if not got:
        return None
    return sum(v for name, v in got.items() if name.startswith("pid_") and int(name.split("_")[1]) in pids) / 1048576.0


def largest(n=6):
    """The n programs of the whole machine that hold the most committed memory: name, pid, MB. Only read, nothing is done to them."""
    import psutil
    got = []
    for p in psutil.process_iter(["name", "memory_info"]):
        if p.info["memory_info"] is not None:
            got.append((p.info["memory_info"].private // 1048576, p.pid, p.info["name"] or "?"))
    return ", ".join("%s pid %d %d MB" % (name, pid, mb) for mb, pid, name in sorted(got, reverse=True)[:n])


def family(proc):
    import psutil
    try:
        return [proc] + proc.children(recursive=True)
    except psutil.Error:
        return []


def end(p, name, why, say):
    """Ends the program we started and its children, nothing else; writes down the six largest programs of the machine first."""
    import psutil
    try:
        top = largest()
    except Exception as exc:                                          # never in the way of the stop
        top = "not readable: %s" % exc
    say("OVER LIMIT", name, why, "- ending pid %d and its children only" % p.pid)
    try:
        tree = family(psutil.Process(p.pid))
    except psutil.Error:
        tree = []
    for q in reversed(tree):
        try:
            q.kill()
        except psutil.Error:
            pass
    say("LARGEST PROGRAMS AT THE STOP (committed memory):", top)
    p.wait(60)


def run_quiet(name, cmd, log, env, cwd, limit, say):
    """A CPU program of ours: (exit code or None, why). The free commit memory of the machine is read every 2 s; below the line it is ended."""
    with open(log, "xb") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=str(cwd), creationflags=0x08000000)
    t0 = time.time()
    while True:
        try:
            return p.wait(COMMIT_SAMPLE_S), None
        except subprocess.TimeoutExpired:
            pass
        left, why = free_memory(), None
        if left is not None and left[1] < STOP_FREE_COMMIT_MB:
            why = "only %d MB of commit memory left on the machine" % left[1]
            MEMORY.append(why)
            SHORT.append(why)
        elif time.time() - t0 > limit:
            why = "guard time %d s" % limit
        if why:
            end(p, name, why, say)
            return None, why


def watch(name, cmd, log, env, cwd, limit, say):
    """Run one simulator program; its exit code, or None when it was ended for a limit. Every SAMPLE_S one line goes to <log>.use.csv:
    time, GPU MB, committed MB, processes, the lowest free commit MB of the whole machine since the line before (read every COMMIT_SAMPLE_S;
    below the line the program is ended at once, with the last known numbers in that line)."""
    import psutil
    if gpu_mb({os.getpid()}) is None:
        raise SystemExit("STOP the GPU memory per process cannot be read: nothing started")
    with open(log, "xb") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=str(cwd),
                             creationflags=0x00004000 | 0x08000000)              # below normal, no window
    proc, me, t0 = psutil.Process(p.pid), psutil.Process(), time.time()
    last, used, blind, gpu_top, commit_top, why = t0, 0.0, 0, 0.0, 0.0, None
    tick, low, gpu, commit, procs, stopped = 0, None, None, 0.0, [], False
    say("START", name, "pid", p.pid, "guard %d s, limits %d MB GPU and %d MB committed, %d MB commit left on the machine"
        % (limit, MAX_GPU_MB, MAX_COMMIT_MB, STOP_FREE_COMMIT_MB))
    while True:
        try:
            p.wait(COMMIT_SAMPLE_S)
            break
        except subprocess.TimeoutExpired:
            pass
        tick, left = tick + 1, free_memory()
        if left is not None:
            low = left[1] if low is None else min(low, left[1])
        short = left is not None and left[1] < STOP_FREE_COMMIT_MB
        if not short and tick % (SAMPLE_S // COMMIT_SAMPLE_S):
            continue
        if not short:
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
            f.write("%s,%s,%.0f,%d,%s%s\n" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "?" if gpu is None else "%.0f" % gpu,
                                          commit, len(procs), "?" if low is None else low, ",suspended" if stopped else ""))
        low = None
        if short:
            why = "only %d MB of commit memory left on the machine" % left[1]
            MEMORY.append(why)
            SHORT.append(why)
        elif gpu is not None and gpu > MAX_GPU_MB:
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
            end(p, name, why, say)
            break
    say("PEAK", name, "GPU %.0f MB, committed %.0f MB, %.0f s, exit %s" % (gpu_top, commit_top, time.time() - t0, p.returncode))
    return None if why else p.returncode


def capped(log):
    return "CAP-RUN torch memory fraction %.3f" % float(FRACTION) in Path(log).read_text(encoding="utf-8", errors="replace")
