"""G77 D22 memory worker (DEV CANDIDATE; part of the METHOD "PPO with memory", never of the task). One child process
of scripts/ppo_memory_g77s22.py holds the classical ray-return memory (scripts/planner_memory.py RayReturnMemory, the
UNMODIFIED class the journal memory planner and MPPI use) of a contiguous block of env rows and updates it with exactly
the calls JournalMemoryPlannerController._pose makes (classical_planner_pid.py:870-878): memory.update(row, estimated
COM xy (world), root-link heading, the 36 estimated ray ranges, ray range) once per control step, memory.reset(rows)
on episode resets. Several workers update disjoint row blocks in parallel (every row is independent, so the result
does not depend on the number of workers).

It reads nothing but its pipe: no env, no simulator, no torch. numpy + planner_memory (loaded from THIS folder, sha256
checked against the value the parent sends). Protocol on stdin / stdout: frames of an 8-byte little-endian length + a
pickle; requests {"op": "init" | "step" | "dump" | "close", ...}; every reply carries "ok"; an error replies
{"ok": False, "error": traceback} and the worker exits 3. EOF on stdin (the parent died) ends the worker with 0.
usage (by the parent only): python -I -B g77s22_memory_worker.py
"""
import hashlib
import importlib.util
import os
import pickle
import struct
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKER_VERSION = "g77s22-memory-worker-v1"


def read_frame(stream):
    head = stream.read(8)
    if not head:
        return None
    if len(head) != 8:
        raise EOFError("truncated frame header")
    (size,) = struct.unpack("<Q", head)
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("truncated frame")
    return pickle.loads(data)


def write_frame(stream, obj):
    data = pickle.dumps(obj, protocol=4)
    stream.write(struct.pack("<Q", len(data)))
    stream.write(data)
    stream.flush()


def load_planner_memory(expected_sha256):
    path = HERE / "planner_memory.py"
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != expected_sha256:
        raise RuntimeError("planner_memory.py sha256 %s != the parent's %s" % (got, expected_sha256))
    spec = importlib.util.spec_from_file_location("_g77s22_worker_planner_memory", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, str(path), got


def main():
    import numpy as np
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr                                   # nothing but frames on the pipe
    memory = None
    cpu = 0.0
    while True:
        request = read_frame(stdin)
        if request is None:
            return 0
        op = request.get("op")
        try:
            if op == "init":
                pm, path, digest = load_planner_memory(request["planner_memory_sha256"])
                memory = pm.RayReturnMemory(int(request["num_envs"]), rules=request.get("rules"),
                                            **request["memory_kwargs"])
                write_frame(stdout, {"ok": True, "version": WORKER_VERSION, "pid": os.getpid(), "module": path,
                                     "sha256": digest, "constants": dict(memory.constants),
                                     "rules": dict(memory.rules), "numpy": np.__version__})
            elif op == "step":
                t0 = time.process_time()
                reset = [int(i) for i in request["reset"]]
                if reset:
                    memory.reset(reset)
                origins, yaws, rays = request["origins"], request["yaws"], request["rays"]
                max_range = request["max_range"]
                for k in range(memory.num_envs):
                    memory.update(k, origins[k], yaws[k], rays[k], max_range)
                sizes = np.asarray([memory.size(k) for k in range(memory.num_envs)], dtype=np.int64)
                points = (np.concatenate([memory._points[k] for k in range(memory.num_envs)], axis=0)
                          if int(sizes.sum()) else np.zeros((0, 2), dtype=np.float64))
                cpu += time.process_time() - t0
                write_frame(stdout, {"ok": True, "sizes": sizes, "points": points, "counts": dict(memory.counts),
                                     "peak": int(memory.peak_entries), "cpu_s": cpu})
            elif op == "dump":
                n = memory.num_envs
                write_frame(stdout, {"ok": True, "step": memory.step.copy(),
                                     "keys": [memory._keys[k].copy() for k in range(n)],
                                     "points": [memory._points[k].copy() for k in range(n)],
                                     "seen": [memory._seen[k].copy() for k in range(n)],
                                     "side": [memory._side[k].copy() for k in range(n)],
                                     "counts": dict(memory.counts), "peak": int(memory.peak_entries)})
            elif op == "close":
                write_frame(stdout, {"ok": True, "cpu_s": cpu})
                return 0
            else:
                raise ValueError("unknown op %r" % (op,))
        except Exception:  # noqa: BLE001 - reported to the parent, then the worker ends
            write_frame(stdout, {"ok": False, "error": traceback.format_exc()[-4000:]})
            return 3


if __name__ == "__main__":
    sys.exit(main())
