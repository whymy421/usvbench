"""Exam episode traces (`*.traces/eNNN_j000.trace.json.gz`, format usvb-episode-trace-v2) and an APPROXIMATE replay.

The traces keep the state (x, y, yaw, u, v, r, goal, static disks) to 1 mm / 0.1 mrad and the applied action (surge, yaw)
to 1e-4, but NOT the observation that produced the action.  So a trace can only give a tolerance replay: the observation
is rebuilt from the recorded state with the adapter's own builder, the frozen policy is run, and the action is compared
with the recorded one.  The byte-for-byte replay needs recorded observations (checks.replay_check, left to the run
machine).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from . import config as C
from . import obs as O


def load_trace(path):
    with gzip.open(str(path), "rt", encoding="utf-8") as f:
        return json.load(f)


def decode_column(col):
    """qdelta: running sum of the integers times `scale`; None entries stay NaN (the first non-null value is absolute)."""
    if not isinstance(col, dict) or col.get("enc") != "qdelta":
        return np.asarray(col, dtype=np.float64)
    out = np.full(len(col["d"]), np.nan)
    acc, started = 0, False
    for i, v in enumerate(col["d"]):
        if v is None:
            continue
        acc += int(v)
        started = True
        out[i] = acc * float(col["scale"])
    return out


def columns(trace, names):
    return {n: decode_column(trace["columns"][n]) for n in names}


def replay_trace(trace_path, spec, loaded_policy, geom, *, kext, max_decisions=None):
    """Rebuild the observations of one hazard_nav-carrier exam episode and compare the policy's actions with the recorded
    ones.  Returns {n, max_abs_diff, within_0p05, bytes_equal, ...}.  The takeover is the episode's own start (its own
    route length / d0 / clock from the trace), so this checks the observation formulas and the frozen policy, not the
    harbour rebase."""
    from .adapter import HarbourState, SegmentAdapter
    tr = load_trace(trace_path)
    c = columns(tr, ("x", "y", "yaw", "u", "v", "r", "act_surge", "act_yaw", "goal_x", "goal_y"))
    n = len(c["x"])
    times = tr["times"]
    ob = [row for row in tr["static_obstacles"] if int(row[4]) == 0]
    centers = np.array([[r[1], r[2]] for r in ob], dtype=np.float64).reshape(-1, 2)
    radii = np.array([r[3] for r in ob], dtype=np.float64)
    adapter = SegmentAdapter(spec, 0, geom, kext=kext, policy=loaded_policy)
    adapter.end_xy = np.array((c["goal_x"][0], c["goal_y"][0]))
    adapter.d0 = float(tr["record"]["d0_m"])
    adapter.lines = {"standard_time_s": float(times["standard_time_s"]), "extreme_time_s": float(times["extreme_time_s"]),
                     "route_length_m": float(times["route_length_m"]), "k_standard": kext["k_standard"],
                     "k_extreme": kext["k_extreme"]}
    adapter.t0_tick = 0
    got, want = [], []
    last = n - 1
    for d in range(0, last, spec.hold_ticks):
        if max_decisions is not None and len(got) >= max_decisions:
            break
        rays = O.ray_ranges((c["x"][d], c["y"][d]), c["yaw"][d], centers, radii, spec.ray_max_range_m, spec.ray_count)
        st = HarbourState(tick=d, pos_xy=np.array((c["x"][d], c["y"][d])), yaw=float(c["yaw"][d]),
                          body_vel=np.array((c["u"][d], c["v"][d], c["r"][d])), rays=rays)
        vec, _ = adapter.observe(st)
        got.append(np.asarray(loaded_policy.act(vec), dtype=np.float32))
        want.append((c["act_surge"][d + 1], c["act_yaw"][d + 1]))
    got, want = np.array(got), np.array(want, dtype=np.float64)
    diff = np.abs(got.astype(np.float64) - want)
    return {"trace": str(trace_path), "decisions": int(len(got)), "max_abs_diff": float(diff.max()) if diff.size else None,
            "median_abs_diff": float(np.median(diff)) if diff.size else None,
            "within_0p05": float(np.mean(diff.max(axis=1) <= 0.05)) if diff.size else None,
            "within_0p01": float(np.mean(diff.max(axis=1) <= 0.01)) if diff.size else None,
            "quantisation_note": "state to 1 mm / 0.1 mrad, action to 1e-4: byte equality is not expected"}
