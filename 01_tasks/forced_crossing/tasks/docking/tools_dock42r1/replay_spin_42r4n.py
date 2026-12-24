"""42r4n run sheet: replay 42r3n p100 exam tracks (the spin at the berth centre, plus a crash and a few others) through
the REAL DockingEnv journal branch + A11 + 42r1 reward on the CPU harness (tests_journal/test_dock_r1_20261203.py:
stubbed Isaac Lab, scripted motion = plumbing, not physics). The track (berth frame: x, y, heading, velocity) is placed
on the harness scenario's berth; the yaw rate is the TRACE's own recorded yaw rate (column r) of the control sample
being played (the stock script leaves it 0; v1 took a finite difference of the stepped heading, which spikes once per
control tick and made E flicker: superseded). One row per (track, params set). Per control tick: reward, F parts, referee conjunction / dwell, the
circling sum, circled latch. Read-only on the traces.

usage: python -B replay_spin_42r4n.py --tree TREE --traces DIR_WITH_*.trace.json.gz --out OUT.json
       --params "k=v,..." [--params "k=v,..."] [--episodes e000,e001,...] [--ticks 2600]"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
ap = argparse.ArgumentParser()
ap.add_argument("--tree", required=True)
ap.add_argument("--traces", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--params", action="append", required=True)
ap.add_argument("--episodes", default="")
ap.add_argument("--ticks", type=int, default=2600)
ARGS = ap.parse_args()
ROOT = Path(ARGS.tree).resolve()
DOCK = ROOT / "tasks" / "docking"
for p in (ROOT, DOCK, DOCK / "tests_journal", ROOT / "scripts"):
    sys.path.insert(0, str(p))
import torch  # noqa: E402

torch.set_num_threads(1)
import test_dock_r1_20261203 as T  # noqa: E402
from usvb_trace import decode_trace  # noqa: E402


def load_track(path):
    d = decode_trace(json.load(gzip.open(path)))
    c = d["columns"]
    cx, cy = d["scene"]["dock"]["xy"]
    hx, hy = d["scene"]["dock"]["heading_vec"]
    h = math.atan2(hy, hx)
    dt = d["control_step_s"]
    out = []
    for i in range(len(c["x"])):
        if c["x"][i] is None:
            continue
        dx, dy = c["x"][i] - cx, c["y"][i] - cy
        vx, vy = c["vx"][i] or 0.0, c["vy"][i] or 0.0
        out.append((i * dt, dx * hx + dy * hy, -dx * hy + dy * hx, c["yaw"][i] - h, vx * hx + vy * hy,
                    -vx * hy + vy * hx, c["r"][i] or 0.0))
    return out, d["outcome"].get("outcome")


def plan_track(track):
    dt = track[1][0] - track[0][0]

    def f(t, info):
        th = info["theta"]
        k = min(len(track) - 1, max(0, int(round(t / dt))))
        _, xb, yb, yr, vxb, vyb, _ = track[k]
        x, y = T.berth_xy(info, xb, yb)
        c, s = math.cos(th), math.sin(th)
        return x, y, th + yr, c * vxb - s * vyb, s * vxb + c * vyb
    return f


def with_yaw_rate(env, script, tracks):
    """yaw rate of row i = the trace's r at the control sample the script is playing (same index rule as plan_track)."""
    robot = env.robot
    inner = robot.integrate
    n = int(env.num_envs)

    def integrate(*a, **k):
        inner(*a, **k)
        vel = robot.data.root_com_vel_w.clone()
        for i in range(n):
            tr = tracks[i]
            tdt = tr[1][0] - tr[0][0]
            j = min(len(tr) - 1, max(0, int(round(script.sub[i] * script.dt / tdt))))
            vel[i, 5] = tr[j][6]
        robot.data.root_com_vel_w = vel
    robot.integrate = integrate


def run(params, names, tracks):
    pd = {"crash": "-5"}
    pd.update(dict(kv.split("=", 1) for kv in params.split(",") if kv.strip()))
    attrs = dict(T.R1_ATTRS, dock_r1_params=",".join("%s=%s" % kv for kv in pd.items()), rw_terminal_dangerous=5.0)
    env = T.env_with(attrs, len(names))
    script = T.H.Script(env, [plan_track(tracks[k][0]) for k in names], T.TD.info)
    with_yaw_rate(env, script, [tracks[k][0] for k in names])
    env.reset()
    a = env._a11
    o = env._jd_oracle
    logs = {k: [] for k in names}
    ends = {k: None for k in names}
    for _ in range(ARGS.ticks):
        _, r, te, tr, _ = env.step(torch.zeros(len(names), 2))
        done = (te | tr).reshape(-1)
        for i, k in enumerate(names):
            if ends[k] is not None:
                continue
            logs[k].append({"r": float(r.reshape(-1)[i]), **{p: float(a.r1.parts[p][i]) for p in "ABCDEH"},
                            "conj": bool(o.conjunction[i]), "dwell": float(o.dwell_s[i]),
                            "acc": float(a.circle_acc[i]), "circled": bool(a.circled[i]),
                            "yr": float(env.robot.data.root_com_vel_w[i, 5])})
            if bool(done[i]):
                out = a.last_outcome[i]
                ends[k] = {"tier": out["tier"], "circling": out.get("circling"),
                           "F_end": out["dock_r1"]["F_end"], "crash_void": out["dock_r1"]["crash_void"],
                           "topup": out["dock_r1"]["topup"], "terms": out.get("stage3_terms_raw")}
        if all(v is not None for v in ends.values()):
            break
    return {"params": attrs["dock_r1_params"], "logs": logs, "ends": ends}


def summary(log, end):
    spin = [x for x in log if abs(x["yr"]) > 1.0]
    return {"ticks": len(log), "return": sum(x["r"] for x in log), "tier": (end or {}).get("tier"),
            "circling": (end or {}).get("circling"),
            "first_circled_s": next((j / 60.0 for j, x in enumerate(log) if x["circled"]), None),
            "spin_ticks": len(spin), "E_mean_while_spinning": (sum(x["E"] for x in spin) / len(spin)) if spin else None,
            "reward_abs_max": max((abs(x["r"]) for x in log), default=0.0),
            "E_max_while_spinning": max((x["E"] for x in spin), default=None),
            "max_dwell": max((x["dwell"] for x in log), default=0.0),
            "max_abs_circle_sum_turns": max((abs(x["acc"]) for x in log), default=0.0) / (2 * math.pi),
            "H_end": (end or {}).get("F_end", {}).get("H"), "crash_void": (end or {}).get("crash_void")}


def main():
    tdir = Path(ARGS.traces)
    files = sorted(tdir.glob("*.trace.json.gz"))
    if ARGS.episodes:
        want = set(ARGS.episodes.split(","))
        files = [f for f in files if f.name.split("_")[0] in want]
    tracks = {f.name.split("_")[0]: load_track(f) for f in files}
    names = sorted(tracks)
    res = {"_meta": {"tree": str(ROOT), "traces": str(tdir), "episodes": names,
                     "exam_outcomes": {k: tracks[k][1] for k in names}}}
    for p in ARGS.params:
        g = run(p, names, tracks)
        res[p] = {"summary": {k: summary(g["logs"][k], g["ends"][k]) for k in names}, "logs": g["logs"],
                  "ends": g["ends"]}
        for k in names:
            print(p, k, json.dumps(res[p]["summary"][k]), flush=True)
    Path(ARGS.out).write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    main()
