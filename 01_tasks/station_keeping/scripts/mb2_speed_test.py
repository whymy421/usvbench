"""18 item 21 (2026-12-10): the 30-minute speed test of moving basin v2 before deciding local machine or rental.

PLAN ONLY by default: prints the trainer command (the moving-basin switches of 18 items 3, 16-19: version 2 lock,
obs_frames 3, rw_route max with its three lines, route_starts on, the 06 / 18 numbers) and the reading rule. Nothing is
launched without --go; 18 says nothing trains until 史进 has answered the design items, so --go is for later.

--go: runs the trainer for 30 minutes of wall clock (hidden, below-normal priority, cores 16-31 on Windows), then stops
it and reads <out>/heartbeat.json (train_journal_ppo.StepMonitor.heartbeat: timestep, wall_s) -> PPO steps per second
per env and the projected hours for --budget-timesteps. The first certificate check (18 item 16) is
scripts/check_mb2_certificate.py <out>/ppo_fix.json.

Run: python -B scripts/mb2_speed_test.py --out <new run dir> [--python <isaac python>] [--num-envs 64]
         [--budget-timesteps N] [--seed 90001] [--go]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WALL_S = 30 * 60
SWITCHES = ["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext",
            "--a11-decision-hz", "10", "--a11-rw-scale", "vnext",
            "--a11-rw-progress-amp", "vnext", "--a11-rw-progress-clawback", "off",      # 18 item 25: clawback off
            "--a11-rw-route", "max", "--a11-route-starts", "on",                        # 18 items 3, 18, 19
            "--a11-obs-frames", "3",                                                   # 18 item 17
            "--a11-rw-time-cost", "vnext", "--a11-rw-obstacle", "vnext", "--a11-rw-astern-event", "vnext"]
ENV = {"USVBENCH_MOVING_BASIN_VERSION": "2"}                                           # 18 item 16


def command(args):
    return [args.python, "-B", str(HERE / "train_journal_ppo.py"), "--task", "journal:moving_basin",
            "--vessel", args.vessel, "--training-seed", str(args.seed), "--num-envs", str(args.num_envs),
            "--budget-timesteps", str(args.budget_timesteps), "--out", str(args.out), "--headless"] + SWITCHES


def read_heartbeat(out):
    try:
        return json.loads((Path(out) / "heartbeat.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--vessel", default="blueboat")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--budget-timesteps", type=int, default=96000)
    p.add_argument("--seed", type=int, default=90001)
    p.add_argument("--go", action="store_true", help="actually launch the 30-minute run (default: print the plan)")
    args = p.parse_args(argv)
    cmd = command(args)
    print("env: %s" % " ".join("%s=%s" % kv for kv in ENV.items()))
    print("command: %s" % subprocess.list2cmdline(cmd))
    print("reading: after %d s, steps/s = heartbeat timestep / wall_s; hours to the budget = budget / (steps/s) / 3600"
          % WALL_S)
    if not args.go:
        print("PLAN ONLY (no --go): nothing launched")
        return 0
    if args.out.exists():
        print("refused: %s exists (the trainer needs a NEW run directory)" % args.out)
        return 2
    env = dict(os.environ, **ENV)
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = 0x08000000 | 0x4000                     # CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, **kw)
    try:
        import psutil
        psutil.Process(proc.pid).cpu_affinity(list(range(16, 32)))
    except Exception as exc:                                           # noqa: BLE001 (affinity is best effort)
        print("affinity not set: %s" % exc)
    deadline = time.monotonic() + WALL_S
    while time.monotonic() < deadline and proc.poll() is None:
        time.sleep(15)
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
    beat = read_heartbeat(args.out)
    if not beat or not beat.get("wall_s"):
        print("no heartbeat: the run did not get going (see %s)" % args.out)
        return 1
    rate = float(beat["timestep"]) / float(beat["wall_s"])
    hours = float(args.budget_timesteps) / rate / 3600.0 if rate > 0 else float("inf")
    print("speed: %d PPO steps per env in %.0f s = %.2f steps/s per env (%d envs); budget %d -> %.1f h"
          % (beat["timestep"], beat["wall_s"], rate, args.num_envs, args.budget_timesteps, hours))
    return 0


if __name__ == "__main__":
    sys.exit(main())
