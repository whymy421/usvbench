"""Run-sheet lines 1 and 9 (D20261204-01 section 2.2; GPT reviews r1 block 2 and r2 block 1): replay old exam tracks and
scripted boundary paths through the REAL DockingEnv journal branch + A11 + 42r1 reward on the CPU harness (tests_journal/
test_dock_r1_20261203.py: stubbed Isaac Lab, scripted motion = plumbing, not physics; REAL scenario, walls, contacts,
referee oracle). v3 (GPT r2): ONE run per group, the REAL trainer pipeline (Pipeline: preflight of the FORMAL 42r2
arguments, the 6-tick decision hold, tiers5 penalty, the skrl-like recorder); inside that same run every control tick
is captured (env.step wrapper) with a 42r1 state snapshot taken right after DockR1.after_settle (before any reset), so
the tick ledger, the end ticks and the per-DECISION-STEP reconciliation (fed / scale vs sum_k gamma_tick^k r_k over
the step's ticks, gamma from the plan) share one timeline. Every row's route start, contract deadline and standard /
extreme lines are set (all cached copies: a11 lines / standard / extreme / deadline, referee and estimate-twin
deadlines): exam tracks to their OWN (certificate), scripted rows to ONE common reference (n_e000's) so the cases
compare at the same start and stage.
v4 (GPT r3): the start / start heading / frozen deadline enter through the SCENARIO itself (journal_docking.
build_scenario patched for the replay rows), so spawn, referee start, route, lines and direct time follow from the
reset; only the stop deadline (the track's contract deadline) is set right after the env's reset; end-tick berth
coordinates converted before the reset; crash-and-success on one tick = a controlled pair (same_tick_pair). Earlier description (v2):
  ledger    env.step per CONTROL tick; after every 42r1 settlement (DockR1.after_settle, i.e. BEFORE the env resets a
            finished row) a snapshot of F, A..H, the old route measure r_now, ok, the referee's entered, B's latched
            weight, this tick's V / Q / top-up / crash void and the episode terms -> every tick incl. the END tick;
  pipeline  the REAL trainer pieces (a11_family_test_support.Pipeline: preflight of the FORMAL 42r2 arguments, the
            6-tick decision hold, tiers5 penalty, the skrl-like recorder = what PPO is fed) -> per decision step;
            reconciled: sum(fed) / reward scale == sum(ledger tick rewards) of the same first episode.
Exam tracks: the row's route start, its episode deadline (the referee's contract deadline) and its standard / extreme
lines are set to the TRACK's own (from its certificate record), so the replay ends on the track's own stop tick.
Formal values: dock_r1_params crash -5 (+ the given params), rw_terminal_dangerous 5.

Cases: n_e000_around, c_e000_dock, c_e011_hit (exam tracks); graze_legal (0.75 m off the axis), graze_hit_after
(0.9 m: legal entry, then the side wall), graze_tip (1.1 m: the wall tip, no entry), exit_reenter (dock, back out 2 m
past the mouth line, come back in), ram_after (dock, creep into the back wall), astern_then_legal (reverse IN at
0.75 m off the axis = an illegal crossing, out again, then a legal entry on the axis: GPT r1 block 1), inside_start
(curriculum inside5 stage 0 rows that drew an inside start, straight to the centre).

usage: python -B replay_cases.py --tree TREE_ROOT --traces R_DIR --out OUT.json [--params gate=r2] [--no-pipeline]
"""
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
ap.add_argument("--traces", required=True, help="reward_audit_20261112 (holds PULL_42r1c_20261203, PULL_42r1n_...)")
ap.add_argument("--out", required=True)
ap.add_argument("--params", default="", help="extra dock_r1_params k=v,... (crash=-5 is always set)")
ap.add_argument("--ticks", type=int, default=3200)
ap.add_argument("--no-pipeline", action="store_true")
ARGS = ap.parse_args()
ROOT = Path(ARGS.tree).resolve()
DOCK = ROOT / "tasks" / "docking"
for p in (ROOT, DOCK, DOCK / "tests_journal", ROOT / "scripts"):
    sys.path.insert(0, str(p))
import torch  # noqa: E402

torch.set_num_threads(1)
import test_dock_r1_20261203 as T  # noqa: E402
from usvb_trace import decode_trace  # noqa: E402

RD = Path(ARGS.traces)
TRACES = {"n_e000_around": RD / "PULL_42r1n_20261204/q11/certs/D02-DK-BB-42r1n_p100.traces/e000_j000.trace.json.gz",
          "c_e000_dock": RD / "PULL_42r1c_20261203/q11/certs/D02-DK-BB-42r1c_p100.traces/e000_j000.trace.json.gz",
          "c_e011_hit": RD / "PULL_42r1c_20261203/q11/certs/D02-DK-BB-42r1c_p100.traces/e011_j000.trace.json.gz"}
PARAMS = {"crash": "-5"}
PARAMS.update(dict(kv.split("=", 1) for kv in ARGS.params.split(",") if kv.strip()))
PSTR = ",".join("%s=%s" % kv for kv in PARAMS.items())
# the FORMAL 42r2 A11 arguments (pack make_pack_d02l: COMMON_K + VALID_K + the group's own); 42r1 trees get the same
# minus gate (PARAMS without gate)
BASE_A11 = ["--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz", "10", "--a11-rw-scale", "old",
            "--a11-rw-terminal", "tiers5", "--a11-rw-astern-event", "vnext", "--a11-budget-rule", "vnext",
            "--a11-rw-progress-amp", "vnext", "--a11-rw-time-cost", "vnext", "--a11-rw-obstacle", "vnext",
            "--a11-rw-astern", "vnext", "--a11-rw-circle", "on", "--a11-obs-speed-norm", "vessel_top",
            "--a11-obs-dock-motion", "on", "--a11-rw-dock-r1", "on", "--a11-rw-dangerous", "5.0",
            "--a11-dock-r1-params", PSTR, "--a11-dock-promote-on", "success", "--a11-dock-promote-count", "referee",
            "--a11-dock-promote-by", "validation", "--a11-dock-promote-min", "32", "--a11-dock-promote-streak", "1",
            "--a11-dock-validate-always", "on"]
N_ARGS = BASE_A11 + ["--a11-dock-curriculum", "formal"]
C_ARGS = BASE_A11 + ["--a11-dock-curriculum", "inside5", "--a11-dock-stage-budget", "0.2", "--a11-dock-final-formal",
                     "0.2", "--a11-curriculum-screen-min", "8", "--a11-dock-top-mix", "full"]

def load_track(path):
    """(rows (t, x_b, y_b, yaw_rel, vx_b, vy_b) in the exam berth frame, the track's own episode values)."""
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
                    -vx * hy + vy * hx))
    rv = (d.get("record") or {}).get("referee_vnext") or {}
    own = {"deadline_s": rv.get("contract_deadline_s") or rv.get("episode_runtime_cap_s"),
           "frozen_deadline_s": rv.get("frozen_deadline_s") or rv.get("contract_deadline_s"),
           "standard_time_s": rv.get("standard_time_s"), "extreme_time_s": rv.get("extreme_time_s"),
           "stop_s": out[-1][0], "outcome": d["outcome"].get("outcome")}
    return out, own


def plan_track(track):
    dt = track[1][0] - track[0][0]

    def f(t, info):
        th = info["theta"]
        k = min(len(track) - 1, max(0, int(round(t / dt))))
        _, xb, yb, yr, vxb, vyb = track[k]
        x, y = T.berth_xy(info, xb, yb)
        c, s = math.cos(th), math.sin(th)
        return x, y, th + yr, c * vxb - s * vyb, s * vxb + c * vyb
    return f


def plan_exit_reenter(arrive_s, hold_s, out_m, out_speed=1.5, back_in_speed=1.5):
    base = T.plan_arrive(lambda inf: arrive_s)

    def f(t, info):
        if t < arrive_s + hold_s:
            return base(t, info)
        th = info["theta"]
        xo = float(info["berth"]["opening_x_m"]) - out_m
        d_out = -xo
        t1 = arrive_s + hold_s + d_out / out_speed
        if t < t1:
            x, v = -out_speed * (t - arrive_s - hold_s), -out_speed
        elif t < t1 + d_out / back_in_speed:
            x, v = xo + back_in_speed * (t - t1), back_in_speed
        else:
            x, v = 0.0, 0.0
        px, py = T.berth_xy(info, x, 0.0)
        return px, py, th, v * math.cos(th), v * math.sin(th)
    return f


def plan_astern_then_legal(y_off=0.75):
    """= tests_journal/test_dock_r2_20261204.plan_astern_then_legal (copied: the old tree has no such test)."""
    def f(t, info):
        if "legs" not in info:
            b, th = info["berth"], info["theta"]
            o = float(b["opening_x_m"])
            s = info["route"][0]
            c, sn = math.cos(th), math.sin(th)
            sx = c * (s[0] - b["center_xy"][0]) + sn * (s[1] - b["center_xy"][1])
            sy = -sn * (s[0] - b["center_xy"][0]) + c * (s[1] - b["center_xy"][1])
            p1, p2, p3, p4 = (o - 2.0, y_off), (o + 1.0, y_off), (o - 3.0, 0.0), (0.0, 0.0)
            y1 = math.atan2(p1[1] - sy, p1[0] - sx)
            moves = [((sx, sy), p1, 3.0, y1, y1), (p1, p1, 1.5, y1, math.pi), (p1, p2, 1.5, math.pi, math.pi),
                     (p2, p3, 2.0, math.pi, math.pi), (p3, p3, 1.5, math.pi, 2.0 * math.pi),
                     (p3, p4, 2.0, 2.0 * math.pi, 2.0 * math.pi)]
            legs, t0 = [], 0.0
            for a_, b_, v, ya, yb in moves:
                d = math.hypot(b_[0] - a_[0], b_[1] - a_[1])
                dur = d / v if d > 0 else v
                legs.append((t0, dur, a_, b_, ya, yb, d > 0))
                t0 += dur
            info["legs"] = legs
        th = info["theta"]
        for t0, dur, a_, b_, ya, yb, moving in info["legs"]:
            if t <= t0 + dur:
                u = (t - t0) / dur
                x, y = a_[0] + u * (b_[0] - a_[0]), a_[1] + u * (b_[1] - a_[1])
                yr = ya + u * (yb - ya)
                vx, vy = ((b_[0] - a_[0]) / dur, (b_[1] - a_[1]) / dur) if moving else (0.0, 0.0)
                break
        else:
            x, y, yr = info["legs"][-1][3][0], info["legs"][-1][3][1], info["legs"][-1][5]
            vx = vy = 0.0
        px, py = T.berth_xy(info, x, y)
        c, sn = math.cos(th), math.sin(th)
        return px, py, th + yr, c * vx - sn * vy, sn * vx + c * vy
    return f



TRACKS = {k: load_track(v) for k, v in TRACES.items()}
REF = TRACKS["n_e000_around"]                 # the common start / lines / deadline of every scripted row


def plan_ram_at(arrive_s, ram_s, speed=0.3):
    return T.plan_arrive_then_ram(arrive_s, ram_s, speed)


SCRIPTED = [("graze_legal", lambda: T.plan_offset_entry(9.0, 0.75)),
            ("graze_hit_after", lambda: T.plan_offset_entry(9.0, 0.9)),
            ("graze_tip", lambda: T.plan_offset_entry(9.0, 1.1)),
            ("centre_legal", lambda: T.plan_arrive(lambda inf: 9.0)),
            ("exit_reenter", lambda: plan_exit_reenter(7.0, 1.0, 2.0)),
            ("ram_after", lambda: T.plan_arrive_then_ram(9.0, 12.0)),
            ("astern_then_legal", lambda: plan_astern_then_legal()),
            # hold completes 2 s past the extreme line: the journal referee's success, tiers5 'safe_failure'
            ("late_beyond_extreme", lambda: T.plan_arrive(lambda inf: inf["lines"]["extreme_time_s"] - 3.0)),
            # still holding (3 s into the 5 s hold) when the episode deadline ends it: a true timeout in the hold
            ("holding_at_deadline", lambda: T.plan_arrive(lambda inf: inf["lines"]["episode_deadline_s"] - 3.0))]
CASES = [(k, "trace") for k in TRACES] + SCRIPTED


import dataclasses  # noqa: E402
import importlib  # noqa: E402

JD = importlib.import_module("tasks.docking.journal_docking")
_ORIG_BUILD = JD.build_scenario
SCEN_ROWS = {}                                  # env row -> case name (rows whose scenario is patched)


def patched_build(vehicle, tier, seed, i, k, walls):
    """GPT r3 block 2: the row's scenario itself carries the track's (or the common reference's) start, start heading
    and frozen deadline, so the spawn, the referee's first position, the route, the lines (standard / extreme /
    direct time from the frozen deadline) and every cache derived from them are consistent from the reset on."""
    sc = _ORIG_BUILD(vehicle, tier, seed, i, k, walls)
    name = SCEN_ROWS.get(int(i))
    if name is None:
        return sc
    track, own = own_values(name)
    th = float(sc.berth_heading_rad)
    cx, cy = (float(v) for v in sc.berth["center_xy"])
    xb, yb, yr = track[0][1], track[0][2], track[0][3]
    sx, sy = cx + xb * math.cos(th) - yb * math.sin(th), cy + xb * math.sin(th) + yb * math.cos(th)
    fz = float(own["frozen_deadline_s"])
    return dataclasses.replace(sc, start_xy=(sx, sy), start_heading_rad=th + yr, deadline_s=fz,
                               deadline_steps=int(round(fz * 60.0)))


JD.build_scenario = patched_build


def own_values(name):
    return (TRACKS[name] if name in TRACKS else REF)


def stop_override(env, ids, names):
    """After the env's reset of these rows: the episode's STOP deadline = the track's contract deadline (exam
    semantics: the track ran to it), in every copy (referee, estimate twin + 1 s, env, a11 deadline / lines)."""
    a = env._a11
    for i in ids:
        name = names[i]
        if name is None:
            continue
        dl = float(own_values(name)[1]["deadline_s"])
        env._jd_oracle.deadline_s[i] = dl
        env._jd_deadline[i] = dl
        if getattr(env, "_jd_memory", None) is not None:
            env._jd_memory.deadline_s[i] = dl + 1.0
        a.deadline[i] = dl
        if isinstance(a.lines[i], dict):
            a.lines[i]["episode_deadline_s"] = dl


def same_tick_pair():
    """Crash and success on the same control tick (GPT r3 / r4): (1) probe two rows stopping at the centre (arrive
    8 s) -> each row's success tick; (2) the same two rows again on the SAME path, row 1 gets ONLY a wall-contact
    signal (clearance -1 mm handed to the referee) during exactly the control tick that completes its 5 s hold; its
    pose, heading and speed are row 0's (whole hull inside the berth logged per tick)."""
    arrive = lambda: T.plan_arrive(lambda inf: 8.0)                     # noqa: E731
    probe = run_group([("pair_probe_0", arrive), ("pair_probe_1", arrive)], N_ARGS)
    t_s = probe["pair_probe_1"]["log"][-1]["t"]
    j = int(round(t_s / T.DT)) - 1                                     # 0-based control tick of the success
    pair = run_group([("pair_no_contact", arrive), ("pair_contact_signal_on_success_tick", arrive)], N_ARGS,
                     contact_at={1: j})
    pair["_probe"] = {"row1_success_t": t_s, "row1_tier": probe["pair_probe_1"]["end"]["tier"], "control_tick": j,
                      "row0_tier": probe["pair_probe_0"]["end"]["tier"],
                      "row0_success_t": probe["pair_probe_0"]["log"][-1]["t"]}
    return pair


N_INSIDE = 8


def run_group(cases, args, keep_inside=False, contact_at=None):
    names = [n for n, _ in cases]
    plans = [plan_track(TRACKS[n][0]) if k == "trace" else k() for n, k in cases]
    patched = [None if keep_inside else n for n in names]
    SCEN_ROWS.clear()
    SCEN_ROWS.update({i: n for i, n in enumerate(patched) if n is not None})
    pipe = T.H.Pipeline(T.TASK, "blueboat", args, T.TD.build(len(cases)), plans, T.TD.info)
    env = pipe.env
    orig_reset = env._reset_idx

    def reset_idx(env_ids):
        orig_reset(env_ids)
        ids = [int(v) for v in torch.as_tensor(env_ids).reshape(-1).tolist()] if env_ids is not None else \
            list(range(int(env.num_envs)))
        stop_override(env, ids, patched)
    env._reset_idx = reset_idx
    if contact_at:
        # GPT r4: a contact SIGNAL only (pose, heading and speed untouched): at the control-step sample (dones) of
        # control tick j the wall clearance the env hands to the referee (and its own contact terms) is -1 mm for that
        # row. episode_length_buf is j in the substeps of tick j and j + 1 at its dones; j + 1 also equals the next
        # tick's substeps, which never come (the row ends at tick j)
        orig_clear = env._journal_clearance

        def clearance(state, *, sweep=True):
            c = orig_clear(state, sweep=sweep)
            buf = env.episode_length_buf
            for row, j in contact_at.items():
                if int(buf[row]) == j + 1:
                    c = c.clone()
                    c[row] = -1.0e-3
            return c
        env._journal_clearance = clearance
    a = env._a11
    o = env._jd_oracle
    n = len(cases)
    snap = {}
    orig_settle = a.r1.after_settle

    def after_settle(adjust, done, last_outcome, t_now):
        res = orig_settle(adjust, done, last_outcome, t_now)
        r1 = a.r1
        snap.clear()
        snap.update(F=r1.F.clone(), parts={k: v.clone() for k, v in r1.parts.items()}, r_old=r1.r_now.clone(),
                    ok=getattr(r1, "ok_now", torch.zeros_like(done)).clone(), entered=o.entered.clone(),
                    lat=r1.lat_frozen.clone(), tick={k: v.clone() for k, v in r1.last_tick.items()},
                    circle=a.ep_terms["circle"].clone(), progress=a.ep_terms["progress"].clone(),
                    com=a._com().clone(), dwell=o.dwell_s.clone(),
                    lx=a._berth_local_x(a._com()).clone(), ly=a._berth_local_y(a._com()).clone(),
                    contained=o._contains(a._com()[:, 0], a._com()[:, 1], a.forward_and_yaw()[1]).clone(),
                    direct=a.direct.clone(), standard=a.standard.clone(), extreme=a.extreme.clone(),
                    deadline=a.deadline.clone(), ref_deadline=o.deadline_s.clone(),
                    route=[(a.lines[k] or {}).get("route_length_m") for k in range(len(a.lines))])
        return res
    a.r1.after_settle = after_settle
    logs = [[] for _ in range(n)]
    closed = [False] * n
    end = [None] * n
    orig_step = env.step
    tick_no = [0]

    def step(actions):
        out = orig_step(actions)
        r = out[1].double().reshape(-1)
        done = (out[2] | out[3]).reshape(-1)
        lx, ly = snap["lx"], snap["ly"]                     # converted BEFORE the reset (GPT r3)
        for i in range(n):
            if closed[i]:
                continue
            row = {"tick": tick_no[0], "t": round(len(logs[i]) * T.DT + T.DT, 4), "reward": float(r[i]),
                   "x": round(float(lx[i]), 4), "y": round(float(ly[i]), 4), "entered": bool(snap["entered"][i]),
                   "ok": bool(snap["ok"][i]), "F": float(snap["F"][i]),
                   "parts": {k: float(v[i]) for k, v in snap["parts"].items()}, "r_old": float(snap["r_old"][i]),
                   "lat": float(snap["lat"][i]), "tick_pay": {k: float(v[i]) for k, v in snap["tick"].items()},
                   "circle": float(snap["circle"][i]), "progress": float(snap["progress"][i]),
                   "dwell": float(snap["dwell"][i]), "contained": bool(snap["contained"][i])}
            if bool(done[i]):
                out_i = dict(a.last_outcome[i] or {})
                end[i] = {"tier": out_i.get("tier"), "code": out_i.get("code"),
                          "time_to_success_s": out_i.get("time_to_success_s"),
                          "episode_deadline_s": out_i.get("episode_deadline_s"), "start_kind": out_i.get("start_kind"),
                          "dock_r1": out_i.get("dock_r1"), "terminal": float(a.terminal_now[i]),
                          "stage3_terms_raw": {k: float(v) for k, v in (out_i.get("stage3_terms_raw") or {}).items()},
                          "cache": {"direct_s": float(snap["direct"][i]), "standard_s": float(snap["standard"][i]),
                                    "extreme_s": float(snap["extreme"][i]), "deadline_s": float(snap["deadline"][i]),
                                    "route_length_m": snap["route"][i],
                                    "referee_deadline_s": float(snap["ref_deadline"][i])},   # before the reset (GPT r4)
                          "first_tick_berth_xy": [logs[i][0]["x"], logs[i][0]["y"]] if logs[i] else [row["x"], row["y"]]}
                row["done"] = True
                closed[i] = True
            logs[i].append(row)
        tick_no[0] += 1
        return out
    env.step = step
    try:
        fed, flags, outcome = pipe.run_first_episodes(max_steps=ARGS.ticks)
        scale = pipe.scale()
        hold = int(pipe.plan["a11"]["hold_ticks"])
        g_tick = float(pipe.gamma) ** (1.0 / hold)
        res = {}
        for i, name in enumerate(names):
            ticks = [row["reward"] for row in logs[i]]
            steps = [sum(r * g_tick ** j for j, r in enumerate(ticks[k:k + hold])) for k in range(0, len(ticks), hold)]
            per = [fed[i][k] / scale - steps[k] for k in range(min(len(steps), len(fed[i])))]
            res[name] = {"log": logs[i], "end": end[i],
                         "pipeline": {"decision_steps": len(fed[i]), "ledger_steps": len(steps), "ticks": len(ticks),
                                      "max_abs_step_diff": max((abs(d) for d in per), default=None),
                                      "sum_fed_over_scale": sum(fed[i]) / scale, "sum_steps": sum(steps),
                                      "gamma": float(pipe.gamma), "gamma_tick": g_tick, "hold": hold, "scale": scale,
                                      "tier": (outcome[i] or {}).get("tier"),
                                      "start_kind": (outcome[i] or {}).get("start_kind")}}
        return res
    finally:
        pipe.close()


def validation_cut():
    """What a validation pause does to the open episodes (env.reset mid-episode, test_v_once_across_validation_reset):
    the 42r1 state starts afresh, V counts reset, the first tick after it pays no F income."""
    attrs = dict(T.R1_ATTRS, dock_r1_params=dict(PARAMS), rw_terminal_dangerous=5.0,
                 a11_progress_gamma_tick=0.9996196491395988 ** (1.0 / 6.0))
    env = T.env_with(attrs, 2)
    T.H.Script(env, [T.plan_arrive(lambda inf: 8.0), T.plan_arrive(lambda inf: 8.0)], T.TD.info)
    env.reset()
    a = env._a11
    for _ in range(4 * 60):
        env.step(torch.zeros(2, 2))
    before = {"v_pay_count_row0": [float(v) for v in a.r1.v_pay_count[0]], "F_row0": float(a.r1.F[0])}
    env.reset()
    after = {"v_pay_count_sum": float(a.r1.v_pay_count.sum()), "fresh_all": bool(a.r1.fresh.all())}
    _, r, _, _, _ = env.step(torch.zeros(2, 2))
    first_tick = [float(v) for v in r.reshape(-1)]
    for _ in range(16 * 60):
        env.step(torch.zeros(2, 2))
    summ = a.summary()["dock_r1"]
    return {"before": before, "after_reset": after, "first_tick_rewards": first_tick,
            "v_double_paid_ticks": int(summ["v_double_paid_ticks"]), "v_paid_more_than_once": summ["v_paid_more_than_once"]}


def main():
    res = {"_meta": {"tree": str(ROOT), "params": PSTR, "n_args": N_ARGS, "c_args": C_ARGS,
                     "reference": {k: v for k, v in REF[1].items()}}}
    res.update(run_group(CASES, N_ARGS))
    ins = run_group([("inside_%d" % k, lambda: T.plan_to_centre(4.0)) for k in range(N_INSIDE)], C_ARGS,
                    keep_inside=True)
    kept = sorted(k for k, v in ins.items() if v["end"] and v["end"].get("start_kind") == T.AD.KIND_NAMES[T.AD.KIND_INSIDE])
    if kept:
        res["inside_start"] = ins[kept[0]]
    res["_meta"]["inside_rows_kept"] = len(kept)
    res["_meta"]["validation_cut"] = validation_cut()
    pair = same_tick_pair()
    res["_meta"]["same_tick_probe"] = pair.pop("_probe")
    res.update(pair)
    Path(ARGS.out).write_text(json.dumps(res), encoding="utf-8")
    for k, v in res.items():
        if k.startswith("_"):
            continue
        e = v["end"] or {}
        last = v["log"][-1] if v["log"] else {}
        p = v["pipeline"]
        print("%-18s tier %-16s ticks %5d stop %6.2f F_end %7.3f H_end %5.2f ret %8.3f | steps %d/%d max|step diff| %s" % (
            k, e.get("tier"), len(v["log"]), last.get("t", float("nan")), last.get("F", float("nan")),
            last.get("parts", {}).get("H", float("nan")), sum(r["reward"] for r in v["log"]), p["decision_steps"],
            p["ledger_steps"], None if p["max_abs_step_diff"] is None else "%.1e" % p["max_abs_step_diff"]), flush=True)
    print("validation cut", json.dumps(res["_meta"]["validation_cut"]))


if __name__ == "__main__":
    main()
