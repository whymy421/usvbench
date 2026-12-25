"""Task card T20261203-02 (D20261203-03 + D20261203-06 = docking 42r1, rw_dock_r1): CPU tests.

Run: python -B tasks/docking/tests_journal/test_dock_r1_20261203.py   (CPU, 1 thread)
"""
from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
DOCK = HERE.parent
ROOT = DOCK.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DOCK))
sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: E402

torch.set_num_threads(1)
import test_journal_docking_env as D  # noqa: E402,F401  (installs the Isaac Lab stubs)
import a11_family_test_support as H  # noqa: E402
import a11_eval_family_support as E  # noqa: E402
import test_a11_docking as TD  # noqa: E402

A = importlib.import_module("tasks._shared.ppo_vnext_a11")
TM = importlib.import_module("tasks._shared.ppo_vnext_a11_terms")
AD = importlib.import_module("tasks.docking.a11_docking")
DG = importlib.import_module("tasks.docking.dock_diag_start")
DP = importlib.import_module("tasks.docking.journal_d7_pool")
M = E.M
A11T = H.A11T
TASK = "journal:docking"
DT = H.CONTROL_DT
HOLD_S = 5.0
NEW = {"dock_promote_count": ("journal", "referee"), "dock_promote_by": ("training", "validation"),
       "rw_dock_bowl": ("off", "on"), "dock_circle_rule": ("old", "record_1p5L")}
VAL_ATTRS = {"rw_terminal": "tiers5", "dock_curriculum": "inside5", "dock_promote_on": "success",
             "dock_promote_count": "referee", "dock_promote_by": "validation"}
VAL_ARGS = ["--a11-dock-curriculum", "inside5", "--a11-dock-promote-on", "success", "--a11-dock-promote-count",
            "referee", "--a11-dock-promote-by", "validation"]
HOLD_ATTRS = {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", "rw_dock_hold": "on",
              "a11_progress_gamma_tick": 0.9999}



R1 = importlib.import_module("tasks.docking.a11_dock_r1")
R1ARGS = (H.FULL_BASE + ["--a11-rw-progress-amp", "vnext", "--a11-rw-time-cost", "vnext", "--a11-rw-obstacle",
                         "vnext", "--a11-rw-astern", "vnext", "--a11-rw-circle", "on", "--a11-rw-astern-event", "vnext",
                         "--a11-rw-dangerous", "2", "--a11-rw-dock-r1", "on"])


def run_pipe(args, plans, max_steps=4000):
    pipe = H.Pipeline(TASK, "blueboat", args, TD.build(len(plans)), plans, TD.info)
    try:
        rewards, flags, outcome = pipe.run_first_episodes(max_steps=max_steps)
        summary = pipe.installed.summary()
        return rewards, outcome, summary, pipe.gamma, pipe.scale()
    finally:
        pipe.close()


R1_ATTRS = {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", "rw_time_cost": "vnext", "rw_obstacle": "vnext",
            "rw_astern": "vnext", "rw_circle": "on", "rw_astern_event": "vnext", "rw_dock_r1": "on",
            "rw_terminal_dangerous": 2.0, "a11_progress_gamma_tick": 0.9999}
CHARGES = ("time", "obstacle", "astern", "circle", "astern_event")


def env_with(attrs, n):
    return TD.make_env(dict(attrs), n)


def plan_arrive(arrival_fn):
    return H.plan_path(lambda inf: inf["route"], lambda inf, length: length / arrival_fn(inf))


def plan_to_centre(seconds):
    """From the ACTUAL spawn straight to the berth centre in ``seconds``, then stopped (any start kind)."""
    return H.plan_path(lambda inf: [inf["start"], tuple(inf["berth"]["center_xy"])],
                       lambda inf, length: max(length, 1e-6) / seconds)


def plan_offset_entry(arrive_s, y_off):
    """start -> alignment point -> mouth -> centre, the alignment and mouth points shifted y_off sideways (berth
    frame), arriving at the centre at arrive_s and stopping on the berth heading."""
    def pts(inf):
        b = inf["berth"]
        h = inf["theta"]
        c = tuple(b["center_xy"])
        o = float(b["opening_x_m"])
        u, n = (math.cos(h), math.sin(h)), (-math.sin(h), math.cos(h))
        at = lambda x, y: (c[0] + x * u[0] + y * n[0], c[1] + x * u[1] + y * n[1])  # noqa: E731
        return [inf["route"][0], at(o - 2.0, y_off), at(o + 0.5, y_off), c]
    return H.plan_path(pts, lambda inf, length: length / arrive_s)


def plan_dock_then_out(arrive_s, out_after_s, side_m):
    base = plan_arrive(lambda inf: arrive_s)

    def f(t, info):
        x, y, yaw, vx, vy = base(t, info)
        t0 = arrive_s + out_after_s
        if t >= t0:
            back = min(side_m, 1.0 * (t - t0))
            v = 1.0 if back < side_m else 0.0
            return x - math.cos(yaw) * back, y - math.sin(yaw) * back, yaw, -v * math.cos(yaw), -v * math.sin(yaw)
        return x, y, yaw, vx, vy
    return f


def plan_arrive_then_ram(arrive_s, ram_s, speed=0.3):
    """Dock by arrive_s, then from ram_s creep forward along the berth heading at ``speed`` (<= the success speed:
    the hold keeps running) until the bow touches the back wall (contact = dangerous, still in the circle)."""
    base = plan_arrive(lambda inf: arrive_s)

    def f(t, info):
        x, y, yaw, vx, vy = base(t, info)
        if t >= ram_s:
            d = speed * (t - ram_s)
            return x + math.cos(yaw) * d, y + math.sin(yaw) * d, yaw, speed * math.cos(yaw), speed * math.sin(yaw)
        return x, y, yaw, vx, vy
    return f


def ledger_run(case, plans, ticks, attrs=R1_ATTRS, parts=None):
    """Steps control tick by control tick; checks on every row and tick that the env reward equals the sum of its
    parts (the potential term gamma F' - F, minus the en-route charges, the terminal value, the long-astern failure
    refund and the 42r1 payments outside F) to float32 resolution: 'old reward left over' = 0. Returns per row the first episode's
    (outcome, rewards)."""
    env = env_with(attrs, len(plans))
    H.Script(env, plans, TD.info)
    env.reset()
    a = env._a11
    names = ("progress", "old_removed") + CHARGES
    prev = {k: a.ep_terms[k].clone() for k in names}
    first = [None] * len(plans)
    rewards = [[] for _ in plans]
    worst = 0.0
    for _ in range(ticks):
        _, r, te, tr, _ = env.step(torch.zeros(len(plans), 2))
        done = (te | tr).reshape(-1)
        r = r.double().reshape(-1)
        for i in range(len(plans)):
            out = a.last_outcome[i] if bool(done[i]) else None
            cur = {k: (out["stage3_terms_raw"][k] if out is not None else float(a.ep_terms[k][i])) for k in names}
            d = {k: cur[k] - float(prev[k][i]) for k in names}
            want = d["progress"] - sum(d[k] for k in CHARGES) + float(a.r1.last_tick["total"][i])
            if out is not None:
                want += float(a.terminal_now[i]) + float(out["astern_event"]["refund_paid"])
            err = abs(float(r[i]) - want)
            worst = max(worst, err)
            # the env reward is float32 = float32(inner) + float32(adjust): float32 resolution of the operands (the
            # inner old reward is as large as the removed old terms; a scripted 500 m jump makes it ~1e4)
            # + 1e-4: the old terminal's hold pay (taken back by tiers5, not in old_removed) is a float32 operand too
            # and jumps when a hold breaks
            case.assertLess(err, 1e-4 + 2e-6 * (1.0 + abs(want) + abs(d["old_removed"])), "row %d tick %d: reward %.12f, parts %.12f" % (i, len(rewards[i]), r[i], want))
            if first[i] is None:
                rewards[i].append(float(r[i]))
                if parts is not None:
                    lt = {k: float(v[i]) for k, v in a.r1.last_tick.items() if k != "total"}
                    parts[i].append(dict(lt, potential=d["progress"], charges=sum(d[k] for k in CHARGES),
                                         terminal=float(a.terminal_now[i]) if out is not None else 0.0,
                                         refund=float(out["astern_event"]["refund_paid"]) if out is not None else 0.0))
                if out is not None:
                    first[i] = dict(out)
        prev = {k: a.ep_terms[k].clone() for k in names}
        if all(f is not None for f in first):
            break
    return env, first, rewards, worst


class Formulas(unittest.TestCase):
    def test_lateral_weight(self):
        hw, hb, a = 1.465, 0.465, 0.4
        lw = lambda y: float(R1.lateral_weight(torch.tensor([y], dtype=torch.float64), hw, hb, a)[0])  # noqa: E731
        self.assertAlmostEqual(lw(0.0), 1.0, places=12)
        self.assertAlmostEqual(lw(0.5), 0.9, places=12)
        self.assertAlmostEqual(lw(1.0), 0.6, places=12)
        self.assertAlmostEqual(lw(1.465), 0.0, places=12)
        self.assertAlmostEqual(lw(2.0), 0.0, places=12)
        self.assertAlmostEqual(lw(1.2325), 0.3, places=9)          # halfway between the usable edge and the wall
        ys = [k * 0.001 for k in range(2001)]
        vals = [lw(y) for y in ys]
        self.assertTrue(all(b <= a_ + 1e-12 for a_, b in zip(vals, vals[1:])))       # never rises outward
        self.assertLess(max(abs(b - a_) for a_, b in zip(vals, vals[1:])), 0.002)    # no jump

    def test_success_score_and_heading(self):
        self.assertEqual(R1.success_score(10.0, 14.5, 21.5), 60.0)
        self.assertAlmostEqual(R1.success_score(18.0, 14.5, 21.5), 47.5, places=12)
        self.assertAlmostEqual(R1.success_score(21.5, 14.5, 21.5), 35.0, places=12)
        tol = math.radians(15.0)
        g = lambda d: float(R1.heading_shape(torch.tensor(math.radians(d)), tol))     # noqa: E731
        self.assertAlmostEqual(g(0), 1.0)
        self.assertAlmostEqual(g(7.5), 0.75)
        self.assertAlmostEqual(g(15), 0.0)
        self.assertAlmostEqual(g(20), 0.0)

    def test_params(self):
        p = R1.check_params(None)
        self.assertEqual((p["center"], p["center_a"], p["heading"], p["heading_k"], p["v_back"]),
                         ("p3", 0.4, "hold", 3.0, "keep"))
        q = R1.check_params("center_a=0.3,heading_k=5,v_back=back")
        self.assertEqual((q["center_a"], q["heading_k"], q["v_back"]), (0.3, 5.0, "back"))
        for bad in ("center_a=2", "heading=x", "nope=1", "heading_k=-1", "v_ref_mps_1=0", "center_a"):
            with self.assertRaises(R1.R1Error, msg=bad):
                R1.check_params(bad)


class Tables(unittest.TestCase):
    def test_switch_tables_and_refusals(self):
        self.assertEqual(A.SWITCHES["rw_dock_r1"], ("off", "on"))
        self.assertEqual(A.DEFAULTS["rw_dock_r1"], "off")
        self.assertIn("rw_dock_r1", A.CARRIES["docking"])
        self.assertEqual(A.FAMILY_ONLY["rw_dock_r1"], ("docking",))
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["rw_dock_r1"], "off")
        self.assertEqual(H.T.A11T.STAGE3_VALUES["rw_dock_r1"], ("off", "on")) if hasattr(H.T, "A11T") else None
        blk = H.preflight(TASK, "blueboat", R1ARGS)["a11"]
        self.assertEqual(blk["switches"]["rw_dock_r1"], "on")
        self.assertEqual(blk["dock_r1_params"], {})
        blk = H.preflight(TASK, "blueboat", R1ARGS + ["--a11-dock-r1-params", "center_a=0.3"])["a11"]
        self.assertEqual(blk["dock_r1_params"], {"center_a": "0.3"})
        for extra in (["--a11-rw-progress-clawback", "on"], ["--a11-rw-dock-hold", "on"], ["--a11-rw-dock-entry", "on"]):
            with self.assertRaises(H.T.TrainingRefusal, msg=str(extra)):
                H.preflight(TASK, "blueboat", R1ARGS + extra)
        with self.assertRaises(H.T.TrainingRefusal):
            H.preflight(TASK, "blueboat", H.FULL_BASE + ["--a11-dock-r1-params", "center_a=0.3"])


class Ledger(unittest.TestCase):
    """Line 1 (tick by tick) on scripted episodes; the records (D20261203-03 section 2 last item)."""

    def test_tick_by_tick(self):
        ext = lambda inf: inf["lines"]["extreme_time_s"]                    # noqa: E731
        plans = [plan_arrive(lambda inf: 8.0),                               # 0 on time, centred
                 plan_offset_entry(9.0, 0.5),                                # 1 on time, entry 0.5 m off the axis
                 plan_dock_then_out(8.0, 3.0, 3.5),                          # 2 hold 3 s, backs out 3.5 s (hold breaks; long astern: abnormal)
                 H.plan_stay(),                                              # 3 safe failure (timeout)
                 H.plan_out_at(30, TD.OUT),                                  # 4 dangerous
                 plan_arrive(lambda inf: ext(inf) - 6.5),                    # 5 late success
                 plan_arrive(lambda inf: ext(inf) - 3.0),                    # 6 holding at the deadline: timeout
                 plan_arrive_then_ram(8.0, 9.0)]                             # 7 in the circle, creeps into the wall
        env, first, rewards, worst = ledger_run(self, plans, 3000)
        tiers = [o["tier"] for o in first]
        print("\n  ledger tiers", tiers, "worst |reward - parts| %.2e" % worst)
        self.assertEqual(tiers[:5], ["on_time", "on_time", "abnormal_timeout", "safe_failure", "dangerous"])
        self.assertEqual(tiers[5], "late")
        self.assertEqual(tiers[6], "safe_failure")
        rec = [o["dock_r1"] for o in first]
        for i in (0, 1, 5):
            # a steady hold at theta pays 3 (1 - (theta / 15)^2): row 1 ends ~4 deg off the axis (its last leg is
            # the diagonal from the shifted mouth point to the centre)
            g = 1.0 - (rec[i]["heading_end_deg"] / 15.0) ** 2
            self.assertAlmostEqual(rec[i]["heading_hold_paid_kept"], 3.0 * g, places=6)
            self.assertEqual(rec[i]["V_pay_count"], [1, 1, 1])
            self.assertEqual(rec[i]["mouth_in"], 1)
        self.assertAlmostEqual(rec[0]["lat_weight"], 1.0, places=6)
        self.assertLess(rec[1]["lat_weight"], 0.95)                          # 0.5 m off: l = 1 - 0.4 (0.5)^2 = 0.9
        self.assertGreater(rec[1]["lat_weight"], 0.85)
        self.assertGreaterEqual(rec[2]["hold_breaks"], 1)
        self.assertEqual(rec[2]["heading_hold_paid_kept"], 0.0)              # taken back at the break
        self.assertEqual(rec[6]["heading_hold_paid_kept"], 0.0)              # taken back at the timeout
        self.assertEqual(rec[4]["crash_void"], 0.0)                         # crashed at the start: nothing in circle
        # row 7: in the circle, holding, creeps into the back wall: C + D + E + H of that tick taken away, A / B / V kept
        g = 0.9999
        f = rec[7]["F_end"]
        self.assertEqual(first[7]["tier"], "dangerous")
        self.assertGreater(f["C"] + f["D"] + f["E"], 5.0)                   # really in the circle at the contact
        self.assertAlmostEqual(rec[7]["crash_void"], -g * (f["C"] + f["D"] + f["E"] + f["H"]), places=9)
        self.assertEqual(rec[7]["heading_hold_paid_kept"], 0.0)
        self.assertEqual(f["A"], 20.0)
        for i, o in enumerate(first):
            print("   ", i, o["tier"], "return %.3f" % sum(rewards[i]),
                  {k: rec[i][k] for k in ("F_end", "V_paid", "heading_hold_paid_kept", "lat_weight", "hold_breaks",
                                          "mouth_in", "mouth_out", "circle_in", "circle_out", "topup", "crash_void")})
        return first, rewards


class Defaults(unittest.TestCase):
    def test_hooks_identity_when_off(self):
        plans = [plan_arrive(lambda inf: 8.0), H.plan_stay()]
        attrs = dict(R1_ATTRS, rw_dock_r1="off")
        env = env_with(attrs, 2)
        self.assertIsNone(env._a11.r1)
        self.assertEqual(env._a11.summary()["dock_r1"], None)


CUR = importlib.import_module("tasks._shared.a11_curriculum")
TR = H.T.A11T if hasattr(H.T, "A11T") else importlib.import_module("ppo_vnext_a11")
C_ARGS = ["--a11-dock-promote-count", "referee", "--a11-dock-promote-by", "validation", "--a11-dock-promote-on",
          "success", "--num-envs", "64"]


class Curriculum(unittest.TestCase):
    """D20261203-03 section 2: pass line 32 / 64 once, screen 8, a stage held 20 % of the budget is promoted by force,
    the last 20 % at the top stage; forced promotions booked apart; the no-curriculum group (dock_curriculum formal)
    runs the same validation timetable, recorded only."""

    def book(self, record_only=False):
        return CUR.CurriculumBook(mix=None, promote_on="success", kind_names=["a", "b", "c", "d", "e"],
                                  record_only=record_only)

    def test_book_defaults_and_set(self):
        b = self.book()
        self.assertEqual((b.promote_min, b.promote_streak), (CUR.PROMOTE_MIN, CUR.PROMOTE_STREAK))
        b.promote_min, b.promote_streak = 32, 1
        ok = [{"tier": "on_time"}] * 32 + [{"tier": "safe_failure"}] * 32
        rec = b.record_validation(ok, timestep=100, budget=1000)
        self.assertTrue(rec["passed"] and rec["promoted"])
        self.assertEqual((b.stage, b.stage_entered_at, b.promotions[-1]["by"]), (1, 100, "validation"))
        rec = b.record_validation([{"tier": "on_time"}] * 31 + [{"tier": "safe_failure"}] * 33, timestep=200)
        self.assertFalse(rec["passed"])

    def test_force_to_record(self):
        b = self.book()
        b.record_start(0)
        b.record_outcome(0, "on_time")
        b.record_outcome(0, "dangerous")
        rec = b.force_to(1, "budget_stage_share", timestep=3200, budget=16000)
        self.assertEqual((rec["from_stage"], rec["to_stage"], rec["by"], rec["progress"]), (0, 1, "budget_stage_share", 0.2))
        self.assertEqual(rec["from_kind_training_tiers"], {"dangerous": 1, "on_time": 1})
        self.assertEqual(rec["from_kind_recent_successes"], 1)
        self.assertEqual((b.stage, b.stage_entered_at), (1, 3200))
        with self.assertRaises(CUR.CurriculumError):
            b.force_to(1, "x")

    def test_record_only(self):
        b = self.book(record_only=True)
        b.promote_min, b.promote_streak = 1, 1
        rec = b.record_validation([{"tier": "on_time"}] * 64, timestep=10)
        self.assertTrue(rec["passed"])
        self.assertFalse(rec["promoted"])
        self.assertEqual(b.stage, 0)
        self.assertFalse(b.at_top)
        with self.assertRaises(CUR.CurriculumError):
            b.force_to(1, "x")

    def test_gate_budget_rules(self):
        b = self.book()
        state = type("S", (), {"book": b})()
        base = type("B", (), {"_a11": state})()
        curr = {"interval_timesteps": 800, "validation_seed": 11003, "screen_min": 8, "time_factor": 1.5,
                "promote_min": 32, "promote_streak": 1, "stage_budget_share": 0.2, "final_formal_share": 0.2,
                "requested": {"dock": {"promote_min": "32", "promote_streak": "1"}}}
        gate = TR.ValidationGate({"curriculum": curr}, base, None, 16000)
        seen = []
        for t in range(1, 16001):
            rec = gate.budget_rules(b, t) if t > 0 else None
            gate._configure(b)
            if rec:
                seen.append((t, rec["from_stage"], rec["to_stage"], rec["by"]))
        self.assertEqual(seen, [(3200, 0, 1, "budget_stage_share"), (6400, 1, 2, "budget_stage_share"),
                                (9600, 2, 3, "budget_stage_share"), (12800, 3, 4, "budget_final_formal")])
        self.assertEqual((b.promote_min, b.promote_streak), (32, 1))
        # a validation promotion restarts the stage clock
        b2 = self.book()
        b2.promote_min, b2.promote_streak = 32, 1
        b2.record_validation([{"tier": "on_time"}] * 64, timestep=1000)
        self.assertIsNone(gate.budget_rules(b2, 4199))
        self.assertEqual(gate.budget_rules(b2, 4200)["to_stage"], 2)

    def test_gate_leaves_constants_when_not_asked(self):
        b = self.book()
        state = type("S", (), {"book": b})()
        base = type("B", (), {"_a11": state})()
        curr = {"interval_timesteps": 800, "validation_seed": 11003, "promote_min": 48, "promote_streak": 2,
                "requested": {"dock": {"promote_min": None, "promote_streak": None}}}
        gate = TR.ValidationGate({"curriculum": curr}, base, None, 16000)
        gate._configure(b)
        self.assertIsNone(b.promote_min_set)
        self.assertIsNone(gate.budget_rules(b, 15999))                     # shares 0 = off

    def test_cli_block(self):
        args = R1ARGS + ["--a11-dock-curriculum", "inside5"] + C_ARGS + [
            "--a11-dock-promote-min", "32", "--a11-dock-promote-streak", "1", "--a11-dock-stage-budget", "0.2",
            "--a11-dock-final-formal", "0.2", "--a11-curriculum-screen-min", "8"]
        curr = H.preflight(TASK, "blueboat", args)["a11"]["curriculum"]
        self.assertEqual((curr["promote_min"], curr["promote_streak"], curr["stage_budget_share"],
                          curr["final_formal_share"], curr["screen_min"], curr["record_only"]),
                         (32, 1, 0.2, 0.2, 8, False))
        curr = H.preflight(TASK, "blueboat", R1ARGS + ["--a11-dock-curriculum", "formal"] + C_ARGS)["a11"]["curriculum"]
        self.assertTrue(curr["record_only"])
        self.assertEqual((curr["promote_min"], curr["stage_budget_share"]), (48, 0.0))
        for extra in (["--a11-dock-promote-min", "32"], ["--a11-dock-stage-budget", "0.2"]):
            with self.assertRaises(H.T.TrainingRefusal, msg=str(extra)):
                H.preflight(TASK, "blueboat", R1ARGS + extra)
        with self.assertRaises(H.T.TrainingRefusal):
            H.preflight(TASK, "blueboat", R1ARGS + ["--a11-dock-curriculum", "inside5"] + C_ARGS
                        + ["--a11-dock-promote-min", "65"])

    def test_formal_mode_draws(self):
        attrs = dict(R1_ATTRS, dock_curriculum="formal", dock_promote_count="referee", dock_promote_by="validation",
                     dock_promote_on="success")
        env = env_with(attrs, 4)
        a = env._a11
        self.assertTrue(a.book.record_only)
        env.reset()
        self.assertEqual([a.row_kind[i] for i in range(4)], [AD.KIND_FULL] * 4)
        self.assertEqual(a.book.kind_names[0], AD.KIND_NAMES[AD.KIND_FULL])


class TopMix(unittest.TestCase):
    """owner 2026-12-03 20:05 (T20261203-02): the curriculum group's top stage (the last 20 % of the budget) starts
    every training episode full; switch dock_top_mix, default mixed = the table mix before (inside5 80 / 20)."""

    VAL = dict(R1_ATTRS, dock_curriculum="inside5", dock_promote_count="referee", dock_promote_by="validation",
               dock_promote_on="success")

    def test_tables(self):
        self.assertEqual(A.SWITCHES["dock_top_mix"], ("mixed", "full"))
        self.assertEqual(A.DEFAULTS["dock_top_mix"], "mixed")
        self.assertIn("dock_top_mix", A.CARRIES["docking"])
        self.assertEqual(A.FAMILY_ONLY["dock_top_mix"], ("docking",))
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["dock_top_mix"], "mixed")
        self.assertEqual(TR.STAGE3_VALUES["dock_top_mix"], ("mixed", "full"))
        for mode in ("on", "inside", "inside5", "formal"):
            self.assertEqual(AD.mix_table(mode), AD.mix_table(mode, False))
        mix, own = AD.mix_table("inside5", True)
        self.assertEqual(mix[:-1], AD.CURR_MIX_INSIDE5[:-1])
        self.assertEqual(mix[-1], ((AD.KIND_FULL, 1.0),))
        self.assertEqual(own, AD.CURR_OWN_INSIDE5)
        self.assertEqual(AD.mix_table("inside5")[0][-1], ((AD.KIND_FULL, 0.8), (AD.KIND_HALF, 0.2)))

    def test_cli(self):
        args = R1ARGS + ["--a11-dock-curriculum", "inside5"] + C_ARGS
        self.assertEqual(H.preflight(TASK, "blueboat", args)["a11"]["switches"]["dock_top_mix"], "mixed")
        blk = H.preflight(TASK, "blueboat", args + ["--a11-dock-top-mix", "full"])["a11"]
        self.assertEqual(blk["switches"]["dock_top_mix"], "full")
        for base in (R1ARGS, R1ARGS + ["--a11-dock-curriculum", "formal"] + C_ARGS):
            with self.assertRaises(H.T.TrainingRefusal):
                H.preflight(TASK, "blueboat", base + ["--a11-dock-top-mix", "full"])

    def test_env_draws(self):
        n = 64
        envs = {m: env_with(dict(self.VAL, dock_top_mix=m), n) for m in ("mixed", "full")}
        for m, env in envs.items():
            env.reset()
        kinds0 = {m: [env._a11.row_kind[i] for i in range(n)] for m, env in envs.items()}
        self.assertEqual(kinds0["mixed"], kinds0["full"])                 # below the top stage: unchanged
        for m, env in envs.items():
            a = env._a11
            a.book.force_to(a.book.max_stage, "budget_final_formal", timestep=12800, budget=16000)
            env.reset()
        top = {m: [env._a11.row_kind[i] for i in range(n)] for m, env in envs.items()}
        self.assertEqual(top["full"], [AD.KIND_FULL] * n)
        self.assertIn(AD.KIND_HALF, top["mixed"])
        self.assertEqual(set(top["mixed"]), {AD.KIND_FULL, AD.KIND_HALF})
        # the draw stream is consumed alike (the stages below stay draw-for-draw the same)
        self.assertTrue(torch.equal(envs["mixed"]._a11.curr_rng.get_state(), envs["full"]._a11.curr_rng.get_state()))
        cur = {m: env._a11.summary()["docking"]["curriculum"] for m, env in envs.items()}
        self.assertIn("top_mix", cur["full"])
        self.assertNotIn("top_mix", cur["mixed"])
        self.assertEqual(cur["full"]["mix"][-1], [["full", 1.0]])
        self.assertEqual(cur["mixed"]["mix"][-1], [["full", 0.8], ["half", 0.2]])

    def test_starts_split_record(self):
        """addendum 10 item 4: training starts by kind before / after 12800 of 16000, both groups."""
        curr = {"interval_timesteps": 800, "validation_seed": 11003, "screen_min": 8, "promote_min": 32,
                "promote_streak": 1, "stage_budget_share": 0.2, "final_formal_share": 0.2, "validate_always": True,
                "requested": {"dock": {"promote_min": "32", "promote_streak": "1"}}}
        for attrs, final in ((dict(self.VAL, dock_top_mix="full"), 0.2),
                             (dict(self.VAL, dock_curriculum="formal"), 0.0)):
            env = env_with(attrs, 8)
            env.reset()
            gate = TR.ValidationGate({"curriculum": dict(curr, final_formal_share=final,
                                                         stage_budget_share=final)}, env, None, 16000)
            self.assertEqual(gate.split_at, 12800)
            gate.due(12799)
            self.assertIsNone(gate.starts_before)
            before = dict(gate._starts_by_kind())
            gate.due(12800)
            self.assertEqual(gate.starts_before, before)
            if final:
                self.assertEqual(env._a11.book.stage, env._a11.book.max_stage)
            env.reset()
            if final:
                self.assertEqual([env._a11.row_kind[i] for i in range(8)], [AD.KIND_FULL] * 8)
            sp = gate.summary()["training_starts_split"]
            self.assertEqual((sp["full_before"], sp["full_after"]), (before["full"], 8))
            self.assertEqual(sum(sp["by_kind_after"].values()), 8)
            self.assertEqual(sp["by_kind_total"]["full"], before["full"] + 8)
            self.assertEqual(sp["dock_r1_episode_rows_before"], 0)
            env._a11.r1_rows.append([0] * 40)                        # a row settled after the mark
            sp = gate.summary()["training_starts_split"]
            self.assertEqual((sp["dock_r1_episode_rows_before"], sp["dock_r1_episode_rows_total"]), (0, 1))

    def test_env_refuses_without_curriculum(self):
        with self.assertRaises(A.A11Error):
            env_with(dict(R1_ATTRS, dock_top_mix="full"), 2)


class InsideStart(unittest.TestCase):
    """D20261203-06 / GPT round 2: a success started INSIDE the berth must not end with B = 0 (its lateral weight is
    latched from the start offset; the start's own F is its starting value, not income)."""

    def test_inside_start_keeps_b(self):
        attrs = dict(R1_ATTRS, dock_curriculum="inside5", dock_promote_count="referee", dock_promote_by="validation",
                     dock_promote_on="success")
        plans = [plan_to_centre(4.0) for _ in range(8)]
        env, first, rewards, worst = ledger_run(self, plans, 2000, attrs=attrs)
        a = env._a11
        seen = 0
        for i, o in enumerate(first):
            rec = o["dock_r1"]
            if o.get("start_kind") != AD.KIND_NAMES[AD.KIND_INSIDE]:
                continue
            seen += 1
            self.assertIn(o["tier"], ("on_time", "late"))
            self.assertIsNotNone(rec["lat_weight"])
            self.assertGreater(rec["F_end"]["B"], 4.0)
            self.assertEqual(rec["mouth_in"], 0)
            self.assertEqual(rec["V_counted_parts"], [False, False, False])
            # the start's F is not income: the first tick pays (almost) nothing
            self.assertLess(abs(rewards[i][0]), 0.5)
        self.assertGreater(seen, 0)
        print("\n  inside starts checked %d, worst |reward - parts| %.2e" % (seen, worst))


def berth_xy(inf, x, y):
    b, h = inf["berth"], inf["theta"]
    c = b["center_xy"]
    return (c[0] + x * math.cos(h) - y * math.sin(h), c[1] + x * math.sin(h) + y * math.cos(h))


def plan_legs(local, times, back_first=None):
    """formal start, then berth-frame points local(inf) at times(inf); back_first = metres backed straight from the
    start first (bow on the spawn heading) in back_first[1] seconds. Bow along the leg, or kept ahead when backing."""
    def f(t, info):
        if "pp" not in info:
            s0 = info["route"][0]
            pts, tt, back = [s0], [0.0], set()
            if back_first:
                d, sec = back_first
                pts.append((s0[0] - math.cos(info["yaw"]) * d, s0[1] - math.sin(info["yaw"]) * d))
                tt.append(sec)
                back.add(1)
            prev_x = None
            for (x, y), tk in zip(local(info), times(info)):
                pts.append(berth_xy(info, x, y))
                tt.append(tk + (back_first[1] if back_first else 0.0))
                if prev_x is not None and x < prev_x - 1e-9:
                    back.add(len(pts) - 1)
                prev_x = x
            info["pp"], info["tt"], info["back"] = pts, tt, back
        pts, tt = info["pp"], info["tt"]
        for k in range(1, len(pts)):
            if t <= tt[k]:
                a, b = pts[k - 1], pts[k]
                span = max(1e-9, tt[k] - tt[k - 1])
                u = (t - tt[k - 1]) / span
                vx, vy = (b[0] - a[0]) / span, (b[1] - a[1]) / span
                if math.hypot(vx, vy) < 1e-9:
                    yaw = info.get("ly", info["theta"])
                else:
                    yaw = math.atan2(vy, vx) + (math.pi if k in info["back"] else 0.0)
                if k == 1 and back_first:
                    yaw = info["yaw"]
                info["ly"] = yaw
                return a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]), yaw, vx, vy
        b = pts[-1]
        return b[0], b[1], info.get("ly", info["theta"]), 0.0, 0.0
    return f


O_ = lambda inf: float(inf["berth"]["opening_x_m"])          # noqa: E731


class Review1(unittest.TestCase):
    """GPT review round 1: (3) no jump of B at the wall line after the latch; (5) V at most once per part across a
    validation reset; (6) the success cap of the long-astern event exact for any cap; (2) validate always."""

    def test_b_no_jump_at_wall_line(self):
        # B evaluated directly (DockR1.potential) along a sideways line 0.25 m ahead of the mouth line with a latched
        # weight 1: a hull cannot really slide there (its bow is past the mouth, it meets the first wall post), but
        # the formula must still be continuous: the old hard gate dropped B from 1.25 to 0 at |y| = half width
        env = env_with(R1_ATTRS, 1)
        H.Script(env, [H.plan_stay()], TD.info)
        env.reset()
        env.step(torch.zeros(1, 2))
        a = env._a11
        r1 = a.r1
        hw = float(a.berth_half_width[0])
        c, hd = a.berth_centre[0], float(a.berth_heading[0])
        x = float(a.berth_opening[0]) - 0.25
        bs, ys = [], []
        for k in range(301):
            y = 2.5 * k / 300.0
            com = torch.stack((c[0] + x * math.cos(hd) - y * math.sin(hd),
                               c[1] + x * math.sin(hd) + y * math.cos(hd))).reshape(1, 2).to(torch.float64)
            r1.lat_frozen[0] = 1.0
            r1.prev_lx[0] = x                     # no crossing on these synthetic points
            r1.potential(com, torch.zeros(1, dtype=torch.float64), a.route_total)
            bs.append(float(r1.parts["B"][0]))
            ys.append(y)
        steps = [abs(b2 - b1) for b1, b2 in zip(bs, bs[1:])]
        self.assertAlmostEqual(bs[0], 1.25, places=9)                        # 5 x ramp 0.25 x latched 1
        self.assertLess(max(steps), 5.0 * 0.25 * (2.5 / 300.0) / 0.4 + 1e-9)    # slope <= 5 x 0.25 / 0.4 m
        self.assertEqual(max(b for b, y in zip(bs, ys) if y >= hw), 0.0)    # GPT round 2: 0 at and outside the wall
        self.assertAlmostEqual(min(b for b, y in zip(bs, ys) if y <= hw - 0.4), 1.25, places=9)
        self.assertLess(hw - 0.4, 1.0 + 0.1)                                # a straight hull's centre in the berth
        self.assertGreater(hw - 0.4, 1.0 - 1e-9)                            # (<= hw - half beam = 1.0) keeps gate 1

    def test_v_once_across_validation_reset(self):
        env = env_with(R1_ATTRS, 2)
        H.Script(env, [plan_arrive(lambda inf: 8.0), plan_arrive(lambda inf: 8.0)], TD.info)
        env.reset()
        a = env._a11
        for _ in range(4 * 60):                                             # past the first part's end point
            env.step(torch.zeros(2, 2))
        self.assertEqual(float(a.r1.v_pay_count[0, 0]), 1.0)
        env.reset()                                                         # what a validation pause does (base.reset)
        self.assertEqual(float(a.r1.v_pay_count[:, :].sum()), 0.0)
        self.assertTrue(bool(a.r1.fresh.all()))
        for _ in range(16 * 60):
            _, _, te, tr, _ = env.step(torch.zeros(2, 2))
        self.assertEqual(int(a.r1.v_double_paid_ticks), 0)
        summ = a.summary()["dock_r1"]
        self.assertEqual(summ["v_double_paid_ticks"], 0)
        self.assertEqual(summ["v_paid_more_than_once"], 0)

    def test_rev_cap_exact(self):
        back = plan_legs(lambda inf: [(O_(inf) - 2.0, 0.0), (O_(inf) + 0.5, 0.0), (0.0, 0.0)],
                         lambda inf: [5.0, 6.0, 8.0], back_first=(1.8, 3.6))
        out = {}
        for cap in (15.0, 16.0, 30.0):
            attrs = dict(R1_ATTRS, dock_r1_params={"rev_cap_success": cap})
            _, first, rewards, _ = ledger_run(self, [back], 2000, attrs=attrs)
            o = first[0]
            self.assertIn(o["tier"], ("on_time", "late"))
            out[cap] = (o["astern_event"]["charged"], o["dock_r1"]["rev_cap_refund"])
        charged = out[15.0][0]
        self.assertGreater(charged, 16.0)
        for cap, (c, refund) in out.items():
            want = max(0.0, c - cap)                                        # undiscounted; refund is compensated
            self.assertGreaterEqual(refund + 1e-9, want)
            self.assertLess(refund, want * 1.1 + 1e-9)             # discount-compensated: paid ~10 s later
        self.assertEqual(out[30.0][1], 0.0)
        print("\n  rev cap: charged %.3f refunds %s" % (charged, {k: round(v[1], 4) for k, v in out.items()}))

    def test_validate_always(self):
        b = CUR.CurriculumBook(mix=None, promote_on="success", kind_names=["a", "b"])
        state = type("S", (), {"book": b})()
        base = type("B", (), {"_a11": state})()
        curr = {"interval_timesteps": 800, "validation_seed": 11003, "screen_min": 8, "promote_min": 32,
                "promote_streak": 1, "validate_always": True,
                "requested": {"dock": {"promote_min": "32", "promote_streak": "1"}}}
        gate = TR.ValidationGate({"curriculum": curr}, base, None, 16000)
        self.assertTrue(gate.due(800))                                      # screen fails (no training yet): still due
        rec = b.record_validation([{"tier": "on_time"}] * 64, timestep=800)
        self.assertTrue(rec["promoted"])
        self.assertTrue(b.at_top)
        gate.next_at += gate.interval
        self.assertTrue(gate.due(1600))                                     # at the top: still due
        rec = b.record_validation([{"tier": "on_time"}] * 64, timestep=1600)
        self.assertFalse(rec["promoted"])
        self.assertEqual(b.stage, 1)
        gate2 = TR.ValidationGate({"curriculum": dict(curr, validate_always=False)}, base, None, 16000)
        self.assertFalse(gate2.due(800))                                    # the rule before: skipped at the top


class Smoke(unittest.TestCase):
    def test_four_tiers(self):
        plans = [TD.plan_dock(0.6), TD.plan_dock(1.3), H.plan_stay(), H.plan_out_at(30, TD.OUT)]
        rewards, outcome, summary, gamma, scale = run_pipe(R1ARGS, plans)
        for i, o in enumerate(outcome):
            r = rewards[i]
            print(i, o["tier"], len(r), "sum %.3f disc %.3f value %s" % (sum(r) / scale, H.discounted(r, gamma) / scale,
                                                                        o.get("value")))
            print("   ", {k: v for k, v in (o.get("dock_r1") or {}).items() if k != "params"})
        self.assertTrue(summary["consistent"], summary["problems"])
        r1 = summary["env"]["dock_r1"]
        json.dumps(r1, allow_nan=False)
        self.assertEqual(r1["params"]["center"], "p3")
        self.assertGreaterEqual(len(r1["episodes"]), 4)
        self.assertEqual(r1["v_paid_more_than_once"], 0)
        cols = r1["episode_columns"]
        self.assertTrue(all(len(row) == len(cols) for row in r1["episodes"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
