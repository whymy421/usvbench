"""Moving water reward (史进 12-15 via 总管; ledger moving_water_reward_20261215/移动水域奖励_新设计和账本_20261215.md
sha256 489c9177, approved as written): CPU tests on the stage-1 harness (the REAL HazardNavEnv on the CPU stub; scripted
motion = plumbing, not physics).

Tested:
  tables     the switch values in the shared table / trainer CLI / evaluation IO / certificate (one place each, equal);
             the 丙 table pinned (sha256 2397dd92, calm k_ext 2.0, k_std 1.5); dangerous 40 only under rw_mw; every
             refusal of the combination (rw_mw needs the whole approved set; pot_once only with rw_mw; moving basin only;
             bing needs tiers5 in training, obs_clock in an evaluation);
  rules      hand-computed values of the pure rules (arrival on 丙, the lag schedule and charge, the gap potential of one
             row, the start-kind split), and the env's vectorised gap potential against the scalar rule on live poses;
  combo      the new switch combination rw_route pot_once: progress is the plain difference of Phi = 20 (1 - R / R0)
             (going back pays back, nothing is paid twice for the same metre, the sum telescopes) while every line is
             paid + 5 once and never taken back; the start Phi / lines / gap value are not paid;
  ledger     ledger rows (calm, K 20, L 15, C 6, no floor = the approved column) run through the real env: standing
             still, creeping 1.5 m, circling at the formal start, standing still between the rows, the new start kind
             (brake and hold), the straight run to the goal (pose-driven past the rows, terminal by the real rule) and
             the best failure; each compared term by term with the ledger formula evaluated on the env's own R0 / T_ext /
             T_std / T_direct, and with the ledger page's number where the geometry does not enter;
  starts     the start mix (v2: 40 / 15 / 15 / 15 / 7.5 / 7.5 of the episodes without intruders) and the new 'before row 1 with
             speed' kind (bow 1..3 m before row 1's near face, lateral +-2 m, heading +-20 deg, speed 0.5..1.5 m/s,
             1.5 m from the walls and the other movers).

Run: python -B tasks/hazard_nav/test_a11_mw_reward.py   (CPU, 1 thread)
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import re
import sys
import types
import unittest
from unittest import mock

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["USVBENCH_MOVING_BASIN_VERSION"] = "2"          # 18 item 16: the moving basin is version 2
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_a11_route as TR  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

C17, S, A, J, DT, R = TR.C17, TR.S, TR.A, TR.J, TR.DT, TR.R
TM = C17.TM
T = C17.importlib.import_module("ppo_vnext_a11")    # the trainer A11 module (scripts/ppo_vnext_a11.py)
M = C17.M                       # scripts/a11_eval_policy_io.py
route_at = TR.route_at
TASK = "moving_basin"
BING_SHA = "2397dd92547b63967a5e48c91682e87351aee39e6ff08e742bb437e34ae99a5a"
V1_SHA = "d696b50e82aa3324b0ec62ccde16e33e27d5c232416cf58ce6b25943c180cf36"

# the approved combination (env cfg attributes) and the trainer flags
MW = dict(rw_terminal="tiers5", rw_progress_amp="vnext", rw_progress_clawback="off", rw_route="pot_once",
          route_starts="on", kext_table="bing", rw_mw="bing1", rw_circle="on", rw_time_cost="vnext",
          rw_obstacle="vnext", rw_astern="vnext", rw_astern_event="vnext", rw_astern_success_cap="on", obs_clock="on")
MW[A.PROGRESS_GAMMA_FIELD] = 0.9995
MW_ARGS = ["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz",
           "10", "--a11-rw-scale", "vnext", "--budget-timesteps", "16000", "--a11-rw-progress-amp", "vnext",
           "--a11-rw-progress-clawback", "off", "--a11-rw-route", "pot_once", "--a11-route-starts", "on",
           "--a11-kext-table", "bing", "--a11-rw-mw", "bing1", "--a11-rw-circle", "on", "--a11-rw-time-cost", "vnext",
           "--a11-rw-obstacle", "vnext", "--a11-rw-astern", "vnext", "--a11-rw-astern-event", "vnext",
           "--a11-rw-astern-success-cap", "on"]

# ledger rows (mw_ledger.csv bc5dd43a, calm t_d 15.45, K 20, L 15, C 6, floor none = the approved column)
LEDGER = {"stand_still": -32.0, "creep": -31.0, "circle_formal": -46.2, "seg0_stand": -15.0 - 2.0 * (
    29.6 - 0.0) / 30.9}           # placeholder, replaced by LEDGER_CSV below when the csv is present
LEDGER_CSV = Path(r"C:\usvb\newmix_src\moving_water_reward_20261215\mw_ledger.csv")


def ledger_rows():
    """{case name: row} of the approved column (calm, K 20, L 15, C 6, no floor) of mw_ledger.csv (None: not here)."""
    if not LEDGER_CSV.exists():
        return None
    import csv
    with open(LEDGER_CSV, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["condition"].startswith("静水") and float(r["K"]) == 20.0
                and float(r["lag_cap"]) == 15.0 and float(r["circle_cap"]) == 6.0 and r["floor"] == "none"]
    return {(r["start"], r["case"]): r for r in rows}


def make(n=2, **extra):
    env = C17.make_env(TASK, dict(MW, **extra), n=n)
    return env


def drive(env, n, plans, ticks, watch=None):
    """env.step with zero actions (the scripted motion moves the hull); returns (fed return, first end per row)."""
    fed = torch.zeros(n, dtype=torch.float64)
    end = [None] * n
    for k in range(ticks):
        _, rew, te, tr, _ = env.step(torch.zeros(n, 2))
        live = torch.tensor([e is None for e in end])
        fed += torch.where(live, rew.to(torch.float64), torch.zeros_like(fed))
        if watch is not None:
            watch(k, live)
        for i in range(n):
            if end[i] is None and bool(te[i] | tr[i]):
                end[i] = (k, dict(env._a11.last_outcome[i]))
        if all(e is not None for e in end):
            break
    return fed, end


def expected_lag(total_m, t_std, offset, done_of_tick, ticks, dt):
    """The ledger's lag (0.6 / s while the standard-time schedule - done > 3 m, cap 15) on the env's tick grid: ticks k = 1..ticks."""
    paid = 0.0
    for k in range(1, ticks + 1):
        t = k * dt + offset
        sched = total_m * min(1.0, max(0.0, (t - 2.0) / (t_std - 2.0)))
        if sched - done_of_tick(k) > (3.0 if t <= t_std else 0.0):
            paid += min(0.6 * dt, 15.0 - paid)
    return paid


# ------------------------------------------------------------------ 1. tables and refusals
class Tables(unittest.TestCase):
    def test_switch_tables(self):
        self.assertEqual(TM.SWITCHES3["rw_route"], ("off", "on", "max", "pot_once"))
        self.assertEqual(TM.SWITCHES3["kext_table"], ("v1", "bing", "wamv"))     # + wamv (WAM-V, 12-21)
        self.assertEqual(TM.SWITCHES3["rw_mw"], ("off", "bing1"))
        for name in ("rw_route", "kext_table", "rw_mw"):
            self.assertEqual(tuple(T.STAGE3_VALUES[name]), TM.SWITCHES3[name], name)       # trainer CLI = table
            self.assertEqual(A.DEFAULTS[name], TM.SWITCHES3[name][0])
            self.assertIn(name, A.CARRIES["hazard_nav"])
        self.assertEqual(A.MW_TASKS, (TASK,))
        self.assertEqual(R.PROGRESS_POT, {TASK: 20.0})
        self.assertEqual((R.GATE[TASK], R.GATE_COUNT[TASK]), (5.0, 3))                    # 3 lines x 5, kept
        self.assertEqual((R.MW_LAG_START_S, R.MW_LAG_MARGIN_M, R.MW_LAG_RATE, R.MW_LAG_CAP), (2.0, 3.0, 0.6, 15.0))
        self.assertEqual((R.MW_GUIDE_A, R.MW_GUIDE_D_M), (15.0, 10.0))
        self.assertEqual((R.MW_CIRCLE_CAP, R.MW_OBSTACLE_CAP), (6.0, 4.0))
        self.assertEqual((R.MW_GAP_A, R.MW_GAP_D_M, R.MW_GAP_ROWS, R.MW_GAP_WALL_MARGIN_M), (2.5, 4.0, 2, 0.25))
        self.assertEqual(R.MW_START_KINDS, ("formal", "pre_row1", "seg0", "seg1", "seg2", "near_goal"))
        self.assertEqual(R.MW_START_SHARES, (0.70, 0.075, 0.075, 0.075, 0.0375, 0.0375))
        self.assertAlmostEqual(sum(R.MW_START_SHARES), 1.0, places=12)
        np.testing.assert_allclose(np.cumsum(R.MW_START_SHARES), R.MW_START_EDGES, atol=1e-12)
        self.assertEqual((R.MW_PRE_GAP_M, R.MW_PRE_SPEED_MPS), ((1.0, 3.0), (0.5, 1.5)))
        self.assertAlmostEqual(R.MW_PRE_HEADING_RAD, math.radians(20.0))
        self.assertEqual(R.SAFE_FAILURE, -15.0)
        self.assertEqual(A.tier_value("abnormal_timeout"), -25.0)
        self.assertEqual(TM.CAPS["time"], 2.0)                                              # time cost kept
        # dangerous: 80 for the moving basin, 40 only under rw_mw
        self.assertEqual(A.dangerous_for(TASK), 80.0)
        self.assertEqual(A.dangerous_for(TASK, {"rw_mw": "off"}), 80.0)
        self.assertEqual(A.dangerous_for(TASK, {"rw_mw": "bing1"}), 40.0)
        self.assertEqual(A.dangerous_for("scatter", {"rw_mw": "bing1"}), A.dangerous_for("scatter"))
        # evaluation / certificate: training-only bundle, the two tables pinned identically everywhere
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["rw_mw"], "off")
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["rw_route"], "off")
        self.assertEqual(M.KEXT_TABLES_EVAL, ("v1", "bing", "wamv"))
        self.assertEqual(M.KEXT_TASKS_EVAL, A.MW_TASKS)
        self.assertEqual({k: M.KEXT_TABLE_SHA256_EVAL[k] for k in ("v1", "bing")}, {"v1": V1_SHA, "bing": BING_SHA})
        self.assertEqual(A.KEXT_TABLE_SHA256["bing"], BING_SHA)
        self.assertEqual(A.referee.load_table()["_sha256"], V1_SHA)
        cert = (HERE.parents[1] / "scripts" / "cert_v3.py").read_text(encoding="utf-8")
        self.assertIn('KEXT_BING_SHA256 = "%s"' % BING_SHA, cert)
        self.assertIn('KEXT_BING_FILE = ("tasks", "_shared", "referee_kext_bing_v1.json")', cert)
        self.assertIn("kext_table", M.RUN_IO_KEYS)
        self.assertIn("kext_table", M.IO_KEYS)

    def test_bing_table_pinned(self):
        raw = Path(A.KEXT_BING_TABLE_FILE).read_bytes()
        self.assertNotIn(b"\r\n", raw)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), BING_SHA)
        table = A.load_train_table("bing")
        self.assertEqual(table["_sha256"], BING_SHA)
        self.assertEqual(A.referee.k_standard(TASK, table), 1.5)
        self.assertEqual(A.referee.k_extreme([], task=TASK, table=table)[0], 2.0)
        self.assertEqual(A.load_train_table("v1")["_sha256"], V1_SHA)
        with self.assertRaises(A.A11Error):
            A.load_train_table("v2")

    def test_smoke_checker_bing(self):
        """scripts/check_mix_d2_smoke.py (the box's GPU smoke E3): a bing run's A11 lines and deadline come from the 丙
        table, the env's runtime cap stays on v1; the header's a11_kext_table_sha256 must be the run's own table."""
        import check_mix_d2_smoke as CK
        REF = A.referee
        v1, bing = A.load_train_table("v1"), A.load_train_table("bing")
        self.assertEqual(CK.KEXT_A11_TABLES["bing"][1], BING_SHA)
        self.assertEqual(Path(CK.KEXT_A11_TABLES["bing"][0]).resolve(), Path(A.KEXT_BING_TABLE_FILE).resolve())
        ref, why = CK.reference(TASK, "blueboat_v2", a11_kext="bing")
        self.assertIsNone(why)
        self.assertEqual((ref["table_sha256"], ref["a11_table_sha256"]), (V1_SHA, BING_SHA))
        self.assertIsNone(CK.reference("iceberg", "blueboat_v2", a11_kext="bing")[0])     # moving basin only
        self.assertIsNone(CK.reference(TASK, "blueboat_v2", a11_kext="v2")[0])
        dt, frozen = 1.0 / 60.0, 100.0
        for comp, level in (("calm", 0), ("current", 2), ("wind", 1)):
            comps = [] if level == 0 else REF.level_components({comp: level})
            cap_s, rec = REF.runtime_deadline_s(task=TASK, vessel="blueboat", frozen_deadline_s=frozen,
                                                components=comps, table=v1, control_dt_s=dt)
            k_b, src_b = REF.k_extreme(comps, task=TASK, table=bing)
            self.assertEqual(k_b, 2.0)
            ext_b = k_b * (frozen / 2.0) / CK.U_TOP_MPS["blueboat_v2"]
            dl_b = REF.tick_ceil_s(ext_b, dt)

            def episode(k, src, ext, dl):
                lines = {"extreme_time_s": ext, "k_extreme": k, "k_source": src, "episode_deadline_s": dl,
                         "a11_deadline_s": dl, "frozen_deadline_s": frozen, "extreme_uncapped": True,
                         "route_length_m": frozen / 2.0}
                return {"component": comp, "level": level,
                        "runtime_cap": dict(rec, components=[] if level == 0 else ["%s_D%d" % (comp, level)]),
                        "deadline": {"rule": "a11_tiers5", "twin_deadline_s": dl, "a11_lines": lines,
                                     "clock_offset_s": 0.0, "route_starts": True}}
            got, why = CK.expected_deadline(episode(k_b, src_b, ext_b, dl_b), "a11_tiers5", dt, ref,
                                            route_starts=True, task=TASK)
            self.assertIsNone(why, (comp, level))
            self.assertAlmostEqual(got, dl_b, delta=1e-9)
            v1_lines = episode(rec["k_extreme"], rec["k_extreme_source"], rec["extreme_time_s"],
                               REF.tick_ceil_s(rec["extreme_time_s"], dt))
            self.assertIsNotNone(CK.expected_deadline(v1_lines, "a11_tiers5", dt, ref, route_starts=True,
                                                      task=TASK)[1])                          # v1 lines refused
            ref1, _ = CK.reference(TASK, "blueboat_v2")
            self.assertIsNone(CK.expected_deadline(v1_lines, "a11_tiers5", dt, ref1, route_starts=True,
                                                   task=TASK)[1])                             # v1 run unchanged
        head = {"vessel": "blueboat_v2", "a11": {"switches": {"kext_table": "bing", "rw_terminal": "tiers5"}},
                "referee_inputs": {"kext_table_sha256": V1_SHA, "a11_kext_table_sha256": BING_SHA,
                                   "u_top_mps": CK.U_TOP_MPS["blueboat_v2"], "dwell_s": 0.0,
                                   "runtime_margin": CK.RUNTIME_MARGIN}}
        self.assertTrue(CK._referee_inputs_ok(head, TASK, "a11_tiers5"))
        head["referee_inputs"]["a11_kext_table_sha256"] = V1_SHA
        self.assertFalse(CK._referee_inputs_ok(head, TASK, "a11_tiers5"))
        head["a11"]["switches"]["kext_table"] = "v1"
        self.assertTrue(CK._referee_inputs_ok(head, TASK, "a11_tiers5"))

    def test_preflight_accepts(self):
        plan = C17.preflight(*MW_ARGS, task="journal:" + TASK)["a11"]
        sw = plan["switches"]
        self.assertEqual((sw["rw_route"], sw["rw_mw"], sw["kext_table"], sw["route_starts"], sw["rw_circle"]),
                         ("pot_once", "bing1", "bing", "on", "on"))
        self.assertEqual(plan["rw_terminal_dangerous"], 40.0)
        self.assertEqual(plan["code9_reward"], -40.0)
        rec = plan["a11_train_kext_table"]
        self.assertEqual((rec["name"], rec["sha256"], rec["clock_table_sha256"], rec["gamma_table_sha256"],
                          rec["eval_carries"]), ("bing", BING_SHA, BING_SHA, BING_SHA, True))
        # 总管 12-15: gamma from 丙 (the table training episodes end on). By hand: k_max(丙, moving basin) = 3.0,
        # T_ext_max = 3.0 L_max / U_top, N = 10 T_ext_max, gamma = 0.8 ** (1 / N); v1 gave 0.9998067927898169 (k 5.3)
        g = plan["gamma_vnext"]
        self.assertEqual((g["kext_table_sha256"], g["k_extreme_max"]), (BING_SHA, 3.0))
        t_ext = 3.0 * g["route_length_max_m"] / g["top_speed_mps"]
        self.assertAlmostEqual(g["gamma"], 0.8 ** (1.0 / (10.0 * t_ext)), delta=1e-15)
        if abs(g["max_deadline_s"] - 130.75) < 1e-9:                         # the MB1F plan's longest deadline
            self.assertAlmostEqual(g["gamma"], 0.9996586925424357, delta=1e-15)
        self.assertEqual(plan["kext_table_sha256"], V1_SHA)                  # the env referee's own table stays v1
        io = M.policy_io_of_plan(plan)                         # the evaluation of this run carries bing
        self.assertEqual(io["kext_table"], "bing")
        self.assertEqual(M.stamp(io)["kext_table"], "bing")

    def test_preflight_refusals(self):
        def args(**change):
            out = list(MW_ARGS)
            for flag, value in change.items():
                flag = "--a11-" + flag.replace("_", "-")
                if flag in out:
                    if value is None:
                        k = out.index(flag)
                        del out[k:k + 2]
                    else:
                        out[out.index(flag) + 1] = value
                else:
                    out += [flag, value]
            return out
        cases = [
            (args(rw_route="max"), TASK, "rw_mw=bing1 only together with rw_route=pot_once"),
            (args(kext_table=None), TASK, "rw_mw=bing1 only together with kext_table=bing"),
            (args(route_starts=None), TASK, "route_starts=on"),
            (args(rw_circle=None), TASK, "rw_circle=on"),
            (args(rw_obstacle="hint1"), TASK, "rw_obstacle=vnext"),
            (args(rw_progress_clawback="on"), TASK, "rw_progress_clawback=off"),
            (args(rw_mw=None), TASK, "rw_route=pot_once only together with rw_mw"),
            (args(rw_terminal_dangerous="80") if False else args() + ["--a11-rw-dangerous", "80"], TASK,
             "must equal 40"),
            (args(), "scatter", "moving_basin only"),
            (args(rw_mw=None, rw_route="max"), "scatter", "kext_table=bing is defined for moving_basin only"),
        ]
        for argv, task, why in cases:
            with self.assertRaises(Exception, msg=(argv, task)) as e:
                C17.preflight(*argv, task="journal:" + task)
            self.assertIn(why, str(e.exception), (task, why))
        # bing in training needs tiers5 (the env accepts it without, for the evaluation's clock)
        base = ["--a11-obs-clock", "on", "--a11-kext-table", "bing", "--budget-timesteps", "16000"]
        with self.assertRaises(Exception) as e:
            C17.preflight(*base, task="journal:" + TASK)
        self.assertIn("bing needs --a11-rw-terminal tiers5 in training", str(e.exception))

    def test_eval_io(self):
        io = M.policy_io("on", 10, task="journal:" + TASK, kext_table="bing")
        self.assertEqual(io["kext_table"], "bing")
        self.assertEqual(M.stamp(io)["kext_table"], "bing")
        self.assertNotIn("kext_table", M.stamp(M.policy_io("on", 10, task="journal:" + TASK)))   # old stamps unchanged
        for kw, why in ((dict(obs_clock="off", kext_table="bing"), "needs obs_clock on"),
                        (dict(obs_clock="on", kext_table="v2"), "kext_table must be one of"),
                        (dict(obs_clock="on", kext_table="bing", task="journal:scatter"), "moving_basin only")):
            kw.setdefault("task", "journal:" + TASK)
            with self.assertRaises(M.A11EvalError) as e:
                M.policy_io(kw.pop("obs_clock"), 10, **kw)
            self.assertIn(why, str(e.exception))
        cfg = types.SimpleNamespace()
        M.configure_cfg(cfg, io)
        self.assertEqual((cfg.kext_table, cfg.obs_clock), ("bing", "on"))
        for name, value in (("rw_mw", "bing1"), ("rw_route", "pot_once"), ("kext_table", "bing")):
            bad = types.SimpleNamespace(**{name: value})
            with self.assertRaises(M.A11EvalError):
                M.configure_cfg(bad, io)

    def test_env_refusals(self):
        for extra, why in ((dict(kext_table="v1"), "kext_table=bing"), (dict(rw_mw="off"), "pot_once only"),
                           (dict(rw_circle="off"), "rw_circle=on"), (dict(rw_terminal_dangerous=80.0), "dangerous tier 40")):
            with self.assertRaises(Exception) as e:
                make(1, **extra)
            self.assertIn(why, str(e.exception), extra)


# ------------------------------------------------------------------ 2. pure rules (hand-computed values)
class Rules(unittest.TestCase):
    def test_arrival_bing(self):
        d, s, x = 20.0, 30.0, 40.0                     # t_d, 1.5 t_d, 2.0 t_d
        for t, v in ((5, 65), (20, 65), (25, 62.5), (30, 60), (35, 55), (39, 51), (40, 50)):
            self.assertAlmostEqual(R.arrival_bing(t, d, s, x), v, msg=t)
            # the env's route (arrival_for with the v2 line = T_ext) gives the same numbers
            self.assertAlmostEqual(R.arrival_for(TASK, t, d, s, x, x), v, msg=t)
        self.assertIsNone(R.arrival_bing(40.01, d, s, x))

    def test_lag(self):
        # v2: 40 m over [2 s, 42 s] (the standard-time line)
        for t, want in ((0.0, 0.0), (2.0, 0.0), (22.0, 20.0), (42.0, 40.0), (50.0, 40.0)):
            self.assertAlmostEqual(R.mw_schedule_m(t, 42.0, 40.0), want)
        self.assertEqual(R.mw_lag_charge(22.0, 42.0, 40.0, 17.0, 0.1, 0.0), 0.0)               # 3 m behind = free
        self.assertAlmostEqual(R.mw_lag_charge(22.0, 42.0, 40.0, 16.99, 0.1, 0.0), 0.06)
        self.assertAlmostEqual(R.mw_lag_charge(22.0, 42.0, 40.0, 0.0, 0.1, 14.97), 0.03)
        self.assertEqual(R.mw_lag_charge(22.0, 42.0, 40.0, 0.0, 0.1, 15.0), 0.0)
        self.assertEqual(R.mw_lag_charge(42.0, 42.0, 40.0, 37.5, 0.1, 0.0), 0.0)               # at T_std: still 3 m free
        self.assertAlmostEqual(R.mw_lag_charge(42.1, 42.0, 40.0, 37.5, 0.1, 0.0), 0.06)        # past it: none
        self.assertEqual(R.mw_lag_charge(42.1, 42.0, 40.0, 40.0, 0.1, 0.0), 0.0)
        # standing still from 0 s: behind from 5 s on, the cap after 25 s more
        self.assertAlmostEqual(expected_lag(40.0, 42.0, 0.0, lambda k: 0.0, 400, 0.1), 15.0)
        self.assertAlmostEqual(expected_lag(40.0, 42.0, 0.0, lambda k: 0.0, 150, 0.1), 6.0, delta=0.06 + 1e-9)

    def test_guide(self):
        for edge, want in ((12.0, 0.0), (10.0, 0.0), (5.0, 7.5), (2.6, 11.1), (0.0, 15.0), (-1.0, 15.0)):
            self.assertAlmostEqual(R.mw_guide_phi(edge, True), want)
            self.assertEqual(R.mw_guide_phi(edge, False), 0.0)

    def test_guide_env(self):
        """The env's guide = the rule on live poses; 0 before row 2; in and out pays exactly the difference."""
        env = formal_env(1)
        C17.StartAwareScript(env, [C17.stay])
        env.reset()
        a = env._a11
        sc = env._journal_scenarios[0]
        line = a.route_polyline(sc)
        length, gr = route_at(line, 0)[2], float(sc.goal_radius_m)

        def at(left):
            (x, y), h, _ = route_at(line, length - left)
            place(env, 0, x, y, h)
        at(3.0)
        self.assertEqual(float(a.mw_guide_phi()[0]), 0.0)
        a.gate_paid[0] = True
        a.mw_gap_fresh[0] = True
        for left in (gr + 9.0, gr + 4.0, gr + 7.0, gr + 1.0, gr + 9.0, gr - 0.2):
            at(left)
            self.assertAlmostEqual(float(a.mw_guide_phi()[0]), R.mw_guide_phi(left - gr, True), delta=1e-4)
            pose_tick(env)
        self.assertAlmostEqual(float(a.ep_terms["guide"][0]), 15.0 - R.mw_guide_phi(9.0, True), delta=1e-4)

    def test_gap_row(self):
        P = 4.53
        piles = [-2 * P, -P, 0.0, P, 2 * P]          # gap centre lines at +-P/2, +-3P/2
        lim = 3.0                                     # only +-P/2 = +-2.265 count
        self.assertAlmostEqual(R.mw_gap_phi_row(0.0, 0.5 * P, piles, lim, P, False), 2.5)        # at the gap, in
        self.assertAlmostEqual(R.mw_gap_phi_row(-1.0, -0.5 * P, piles, lim, P, False), 2.5)      # inside the row
        self.assertAlmostEqual(R.mw_gap_phi_row(0.0, 0.0, piles, lim, P, False), 0.0)            # behind a pillar
        self.assertAlmostEqual(R.mw_gap_phi_row(2.0, 0.25 * P, piles, lim, P, False), 2.5 * 0.5 * 0.5)
        self.assertAlmostEqual(R.mw_gap_phi_row(0.5, 0.5 * P, piles, lim, P, False), 2.5 * 0.875)  # ledger hover w
        self.assertAlmostEqual(R.mw_gap_phi_row(4.0, 0.5 * P, piles, lim, P, False), 0.0)        # 4 m out: w = 0
        self.assertAlmostEqual(R.mw_gap_phi_row(9.0, 0.5 * P, piles, lim, P, True), 2.5)         # latched
        # the outer gap (1.5 P = 6.8 m) is beyond the wall limit: the nearest COUNTED line is +P/2 (e = P -> a = 0)
        self.assertAlmostEqual(R.mw_gap_phi_row(0.0, 1.5 * P, piles, lim, P, False), 0.0)
        self.assertAlmostEqual(R.mw_gap_phi_row(0.0, 0.0, piles, 2.0, P, False), 0.0)            # no gap counts
        # unsorted input, the same
        self.assertAlmostEqual(R.mw_gap_phi_row(2.0, 0.25 * P, piles[::-1], lim, P, False), 0.625)

    def test_kinds(self):
        for u, k in ((0.0, "formal"), (0.6999, "formal"), (0.7, "pre_row1"), (0.7749, "pre_row1"), (0.775, "seg0"),
                     (0.8499, "seg0"), (0.85, "seg1"), (0.9249, "seg1"), (0.925, "seg2"), (0.9624, "seg2"),
                     (0.9625, "near_goal"), (0.99999, "near_goal")):
            self.assertEqual(R.mw_pick_kind(u), k, u)
        # the env's split of a non-formal draw u < share: v = 0.7 + 0.3 u / share -> 7.5 : 7.5 : 7.5 : 3.75 : 3.75
        share = 0.3 * 1.25
        us = (np.arange(200000) + 0.5) / 200000 * share
        kinds = [R.mw_pick_kind(R.MW_START_SHARES[0] + u / share * (1.0 - R.MW_START_SHARES[0])) for u in us]
        got = {k: kinds.count(k) / len(kinds) for k in R.MW_START_KINDS[1:]}
        for k, want in zip(R.MW_START_KINDS[1:], (0.25, 0.25, 0.25, 0.125, 0.125)):
            self.assertAlmostEqual(got[k], want, delta=1e-4, msg=k)
        self.assertNotIn("formal", kinds)


# ------------------------------------------------------------------ helpers: pose-driven ticks on the real env
def place(env, i, x, y, yaw, v=0.0):
    data = env.robot.data
    pose, vel = data.root_link_pose_w.clone(), data.root_com_vel_w.clone()
    o = env.scene.env_origins[i]
    pose[i, 0], pose[i, 1] = o[0] + x, o[1] + y
    pose[i, 3], pose[i, 4:6], pose[i, 6] = math.cos(0.5 * yaw), 0.0, math.sin(0.5 * yaw)
    vel[i] = torch.tensor([v * math.cos(yaw), v * math.sin(yaw), 0.0, 0.0, 0.0, 0.0])
    data.root_link_pose_w, data.root_com_vel_w = pose, vel


def pose_tick(env):
    """One reward call of the real A11 code at the placed poses (no physics, no episode end): the clock moves one
    control tick."""
    env.episode_length_buf += 1
    return env._a11.rewards()


def formal_env(n=1, **extra):
    env = make(n, **extra)
    env._a11.route_share = 0.0                       # every episode formal (the start mix: test StartMix)
    return env


class Combination(unittest.TestCase):
    """rw_route pot_once: the plain-difference potential progress + every line paid once (pose-driven: the hull is placed
    on the route tick by tick, the movers stand at their t = 0 positions)."""

    def test_forward_back_forward(self):
        env = formal_env(1)
        C17.StartAwareScript(env, [C17.stay])
        env.reset()
        a = env._a11
        sc = env._journal_scenarios[0]
        line = a.route_polyline(sc)
        total = route_at(line, 0)[2]
        segs = R.segments_of(TASK, sc, J.quarter_turn_xy, line)
        past2 = 0.5 * (segs[1][0] + segs[1][1])                 # between row 2 and the disc: lines 1 and 2 behind
        path = list(np.linspace(0.0, past2, 120)) + list(np.linspace(past2, 0.0, 120)) + \
            list(np.linspace(0.0, past2, 120)) + list(np.linspace(past2, 1.0, 60))
        prog, gates, rs = [], [], []
        r0 = float(a.route_start[0])
        phi_start = 20.0 * (1.0 - float(a.route_last[0]) / r0)
        for s in path:
            (x, y), h, _ = route_at(line, s)
            place(env, 0, x, y, h)
            pose_tick(env)
            prog.append(float(a.ep_terms["progress"][0]))
            gates.append(float(a.gate_sum[0]))
            rs.append(float(a.route_last[0]))
        prog, gates, rs = np.array(prog), np.array(gates), np.array(rs)
        phi = 20.0 * (1.0 - rs / r0)
        print("\n  pot_once forward-back-forward: R0 %.2f, end progress %.4f (Phi end - Phi start %.4f), gates %s"
              % (r0, prog[-1], phi[-1] - phi_start, gates[-1]))
        np.testing.assert_allclose(prog, phi - phi_start, atol=1e-9)           # plain difference, telescoping
        self.assertLess(prog[239], 0.05 * 20.0)                                # back at the start: paid back
        self.assertAlmostEqual(prog.max(), prog[119], delta=1e-9)              # the second pass pays nothing new
        self.assertTrue((np.diff(gates) >= 0).all())                           # a line is never taken back
        self.assertEqual(gates[-1], 10.0)                                      # rows 1 and 2, each once
        self.assertEqual(int((np.diff(gates) > 0).sum()), 2)
        self.assertEqual(int(a.gate_paid[0].sum()), 2)
        self.assertLess(abs(r0 - total) / total, 0.05)                         # R ~ the route length (walls only)

    def test_start_not_paid(self):
        """A start between the rows: Phi(start), line 1 and row 1's gap value are the episode's starting values (not
        paid); the first ticks at the start pay nothing."""
        env = make(1)
        a = env._a11
        a.route_share = 1.0
        C17.StartAwareScript(env, [C17.stay])
        with mock.patch.object(R, "mw_pick_kind", lambda v: "seg0"):
            env.reset()
        self.assertEqual(a.route_draws[0][0], "seg0")
        self.assertTrue(bool(a.gate_paid[0, 0]))                                  # row 1 behind the start
        ov = a.start_override[0]
        place(env, 0, ov[0], ov[1], ov[2])
        for _ in range(3):
            pose_tick(env)
        self.assertAlmostEqual(float(a.ep_terms["progress"][0]), 0.0, delta=1e-5)      # float32 pose round trip
        self.assertEqual(float(a.gate_sum[0]), 0.0)
        self.assertAlmostEqual(float(a.ep_terms["gap"][0]), 0.0, delta=1e-12)     # movers fixed: Phi_gap constant
        self.assertGreaterEqual(float(a.mw_gap_prev[0]), 2.5)                     # row 1 latched in Phi_gap, unpaid


class GapPotential(unittest.TestCase):
    def test_env_matches_rule(self):
        """The env's vectorised Phi_gap = the scalar rule (mw_gap_phi_row) on live poses / live mover positions."""
        n = 2
        env = formal_env(n)
        C17.StartAwareScript(env, [C17.stay] * n)
        env.reset()
        for _ in range(30):                                       # let the movers move
            env.step(torch.zeros(n, 2))
        a = env._a11
        rng = np.random.default_rng(3)
        half_beam = float(env._journal_record.geometry.lateral_half_extent_m)
        checked = 0
        for trial in range(40):
            for i in range(n):
                sc = env._journal_scenarios[i]
                k = int(sc.quarter_turns)
                nrm = J.quarter_turn_xy(np.array((1.0, 0.0)), k)
                lat = np.array((-nrm[1], nrm[0]))
                layers = R.moving_layers(sc.layout)
                along = layers[0][0] - layers[0][1] - rng.uniform(-0.5, 6.0)      # around row 1 (and row 2 far)
                side = rng.uniform(-3.0, 3.0)
                yaw = math.atan2(nrm[1], nrm[0]) + rng.uniform(-0.6, 0.6)
                p = along * nrm + side * lat
                place(env, i, p[0], p[1], yaw)
            got = a.mw_gap_phi()
            for i in range(n):
                sc = env._journal_scenarios[i]
                k = int(sc.quarter_turns)
                nrm = J.quarter_turn_xy(np.array((1.0, 0.0)), k)
                lat = np.array((-nrm[1], nrm[0]))
                pose = env.robot.data.root_link_pose_w[i]
                o = env.scene.env_origins[i, :2].double().numpy()
                com = pose[:2].double().numpy() - o
                yaw = 2.0 * math.atan2(float(pose[6]), float(pose[3]))
                hull = R.hull_at(a.hull_np, com[0], com[1], yaw)
                bow = float((hull @ nrm).max())
                moving = sc.layout.extras["moving"]
                params = np.asarray(moving["params"])
                p = sc.layout.params
                limit = float(p["basin_half_width_m"]) - float(p["perimeter_radius_m"]) - half_beam - 0.25
                want = 0.0
                for r, (x, rad) in enumerate(R.moving_layers(sc.layout)[:2]):
                    slots = [s for s in moving["base_slots"] if s != moving["disc_slot"]
                             and abs(params[s, 0] - x) < 1e-9]
                    cs = env.obstacle_centers[i, slots, :2].double().numpy() - o
                    want += R.mw_gap_phi_row((x - rad) - bow, float(com @ lat), cs @ lat, limit,
                                             float(moving["row_period_m"]), bool(a.gate_paid[i, r]))
                self.assertAlmostEqual(float(got[i]), want, delta=1e-6, msg=(trial, i))   # float32 pose
                checked += want > 0.0
        self.assertGreater(checked, 5)                             # the check met positive values too


# ------------------------------------------------------------------ 3. ledger rows through the real env
def lines_of(a, i, out=None):
    """The episode's T_direct / T_std / T_ext: from its outcome record when given (the env has auto-reset the row by
    then and holds the NEXT episode's lines), else the live row."""
    if out is not None:
        return dict(td=float(out["direct_time_s"]), std=float(out["standard_time_s"]), ext=float(out["extreme_time_s"]))
    return dict(td=float(a.direct[i]), std=float(a.standard[i]), ext=float(a.extreme[i]))


class Ledger(unittest.TestCase):
    """Ledger rows (approved column) on the real env, term by term against the ledger formula with the env's own
    numbers (R0 = the formal route, T_ext / T_std / T_direct of the 丙 lines, the env's tick)."""

    @classmethod
    def setUpClass(cls):
        cls.rows = ledger_rows()

    def ledger_total(self, start, case):
        if self.rows is None:
            return None
        return float(self.rows[(start, case)]["total"])

    def check_terms(self, a, i, out, want):
        terms = out["stage3_terms_raw"]
        for name, value in want.items():
            if name.startswith("_"):
                continue
            if name == "terminal":
                self.assertAlmostEqual(out["value"], value, delta=1e-9, msg=name)
            else:
                self.assertAlmostEqual(terms[name], value, delta=want.get("_tol_" + name, 0.03), msg=name)

    def run_case(self, plan, kind="formal", n=1, ticks=4000):
        env = make(n)
        a = env._a11
        a.route_share = 0.0 if kind == "formal" else 1.0
        C17.StartAwareScript(env, [plan] * n)
        with mock.patch.object(R, "mw_pick_kind", lambda v: kind):
            env.reset()
        # the first episode as drawn (the env auto-resets the row at its end: read nothing live afterwards)
        ov = a.start_override.get(0)
        first = {"kind": a.route_draws[0][0], "offset": float(a.clock_offset[0]), "r0": float(a.route_start[0]),
                 "total": float(a.mw_total[0]), "r_start": None if ov is None else float(ov[4])}
        trace = []
        fed, end = drive(env, n, None, ticks, watch=lambda k, live: trace.append(
            (float(a.circle_h_now[0]), float(a.mw_gap_prev[0]))))
        return env, a, fed, end, trace, first

    def test_stand_still(self):
        """一直不动（安全超时）: ledger -32.0 = time -2, lag -15, safe -15 (geometry-free)."""
        env, a, fed, end, _, first = self.run_case(C17.stay)
        k, out = end[0]
        ln = lines_of(a, 0, out)
        ticks = k + 1
        self.assertEqual(out["tier"], "safe_failure")
        want = {"terminal": -15.0, "progress": 0.0, "time": min(2.0, 2.0 * ticks * DT / ln["ext"]), "lag": 15.0,
                "circle": 0.0, "astern": 0.0, "astern_event": 0.0, "gap": 0.0}
        self.check_terms(a, 0, out, want)
        terms = out["stage3_terms_raw"]
        total = -15.0 - terms["time"] - terms["lag"] - terms["obstacle"] + terms["gap"] + terms["progress"]
        print("\n  ledger stand still: env %.3f (obstacle %.3f), ledger %s" % (float(fed[0]), terms["obstacle"],
                                                                             self.ledger_total("正式起点", "一直不动（安全超时）")))
        self.assertAlmostEqual(float(fed[0]), total, delta=0.02)
        if self.rows is not None:
            self.assertAlmostEqual(total + terms["obstacle"], self.ledger_total("正式起点", "一直不动（安全超时）"),
                                   delta=0.02)
        # GPT 12-15 item 2: T_ext off the tick grid (the stop tick is rounded up, so the last tick would pass the cap):
        # the time charge is capped at exactly 2 and standing still is exactly -32 (+ the obstacle / gap terms)
        self.assertGreater(ticks * DT - ln["ext"], 1e-6)
        self.assertAlmostEqual(terms["time"], 2.0, delta=1e-12)
        self.assertAlmostEqual(terms["lag"], 15.0, delta=1e-12)
        self.assertAlmostEqual(total + terms["obstacle"] - terms["gap"], -32.0, delta=1e-12)

    def test_arrival_off_grid(self):
        """GPT 12-15 item 1 (总管): T_ext off the tick grid (e.g. 29.61 s at 60 Hz). The episode stops on the first tick
        at / after T_ext, but the 丙 verdict takes the REAL arrival time: arriving on that tick (after T_ext) = failure
        (safe -15, the astern-event refund applies), arriving exactly at T_ext = 50 - 15 (late, segment 2)."""
        for arrive_at, want_tier, want_value in (("tick", "safe_failure", -15.0), ("exact", "late", 35.0)):
            env = formal_env(1)
            a = env._a11
            C17.StartAwareScript(env, [C17.stay])
            env.reset()
            twin = env._journal_twin
            orig = a.rewards
            seen = {}

            def rewards():                     # the twin says "arrived" on the stop tick, at the chosen time
                done = bool((env.reset_terminated | env.reset_time_outs)[0])
                if done and not seen:
                    t_stop = float(env.episode_length_buf[0]) * DT
                    t = t_stop if arrive_at == "tick" else float(a.extreme[0])
                    seen.update(t_stop=t_stop, t=t, ext=float(a.extreme[0]))
                    twin.c_success[0] = True
                    twin.c_time_to_success[0] = t
                return orig()
            env._get_rewards = rewards               # the env calls A11 through _get_rewards (a11_hazard_nav install)
            fed, end = drive(env, 1, None, 4000)
            k, out = end[0]
            self.assertGreater(seen["t_stop"] - seen["ext"], 1e-6, seen)           # off the grid
            self.assertLess(seen["t_stop"] - seen["ext"], DT + 1e-9, seen)         # less than a tick past
            self.assertEqual(out["tier"], want_tier, (arrive_at, seen, out))
            self.assertAlmostEqual(out["value"], want_value, delta=1e-9)
            self.assertAlmostEqual(out["time_to_success_s"], seen["t"], delta=1e-12)

    def test_creep(self):
        """往前挪 1.5 m 停住（安全超时）: ledger -31.0 = progress 20 x 1.5 / R0 + the stand-still charges."""
        lines = {}

        def creep(t, start, sc):
            s = min(1.0 * t, 1.5)
            (x, y), h, _ = route_at(lines.setdefault(id(sc), env_line[0](sc)), s)
            return x, y, h, (1.0 if t < 1.5 else 0.0) * math.cos(h), (1.0 if t < 1.5 else 0.0) * math.sin(h)
        env_line = [None]
        env = make(1)
        a = env._a11
        a.route_share = 0.0
        env_line[0] = a.route_polyline
        C17.StartAwareScript(env, [creep])
        env.reset()
        fed, end = drive(env, 1, None, 4000)
        k, out = end[0]
        ln = lines_of(a, 0, out)
        r0 = float(a.route_start[0])
        terms = out["stage3_terms_raw"]
        self.assertEqual(out["tier"], "safe_failure")
        self.check_terms(a, 0, out, {"terminal": -15.0, "progress": 20.0 * 1.5 / r0, "_tol_progress": 0.02,
                                     "time": min(2.0, 2.0 * (k + 1) * DT / ln["ext"]), "lag": 15.0, "circle": 0.0})
        total = (terms["progress"] + terms["gap"] - 15.0 - terms["time"] - terms["lag"] - terms["obstacle"]
                 - terms["astern"])
        led = self.ledger_total("正式起点", "往前挪 1.5 m 停住（28160 正式起点，安全超时）")
        print("\n  ledger creep 1.5 m: env %.3f (R0 %.2f, obstacle %.3f, gap %.3f), ledger %s" % (
            float(fed[0]), r0, terms["obstacle"], terms["gap"], led))
        self.assertAlmostEqual(float(fed[0]), total, delta=0.02)
        # by hand, without the gap term (it depends on where the movers are): -15 - 2 - 15 + 20 x 1.5 / R0
        self.assertAlmostEqual(total + terms["obstacle"] - terms["gap"], -32.0 + 20.0 * 1.5 / r0, delta=0.03)
        self.assertLessEqual(abs(terms["gap"]), 2.5 + 1e-9)
        if led is not None:                 # the ledger row includes its own gap value (bow 1.5 m nearer row 1)
            self.assertAlmostEqual(total + terms["obstacle"] - terms["progress"] + 20.0 * 1.5 / 44.0, led, delta=0.3)

    def test_circle_formal(self):
        """原地兜圈（判转圈，异常超时）: ledger -46.2 = abnormal -25, lag -15, time -2, circling 6 x (time circled) /
        T_ext, progress 20 x 0.5 / R0. The boat creeps 0.5 m in 1 s, then turns at 1 rad/s on the spot: the circling
        rule flags it once the net turn passes 2 pi (from 1 + 2 pi s)."""
        lines = {}
        env = make(1)
        a = env._a11
        a.route_share = 0.0

        def spin(t, start, sc):
            line = lines.setdefault(id(sc), a.route_polyline(sc))
            (x, y), h, _ = route_at(line, min(0.5 * t, 0.5))
            yaw = start[2] + max(0.0, t - 1.0) * 1.0          # from the spawn yaw: the rule's sample 0
            return x, y, yaw, 0.0, 0.0
        C17.StartAwareScript(env, [spin])
        env.reset()
        hs = []
        fed, end = drive(env, 1, None, 4000, watch=lambda k, live: hs.append(float(a.circle_h_now[0])))
        k, out = end[0]
        ln = lines_of(a, 0, out)
        r0 = 44.0 if abs(float(a.route_start[0]) - 44.0) < 1e-9 else float(a.route_start[0])
        terms = out["stage3_terms_raw"]
        self.assertEqual(out["tier"], "abnormal_timeout")
        self.assertTrue(out["circling"])
        first = hs.index(1.0)
        t_flag = (first + 1) * DT
        # by hand: 1 s + one full turn at the earliest; while the hull swings, the remaining-route length (read off the
        # hull) can still make progress records in the first turn, and each record restarts the count (circling rule)
        self.assertGreaterEqual(t_flag, 1.0 + 2.0 * math.pi - 3 * DT)
        self.assertLessEqual(t_flag, 1.0 + 2.0 * math.pi + 1.5)
        circ = min(6.0, 6.0 * sum(hs) * DT / ln["ext"])
        self.assertAlmostEqual(circ, 6.0 * ((k + 1) * DT - t_flag) / ln["ext"], delta=0.02)
        self.check_terms(a, 0, out, {"terminal": -25.0, "progress": 20.0 * 0.5 / r0, "_tol_progress": 0.02,
                                     "lag": 15.0, "circle": circ, "time": min(2.0, 2.0 * (k + 1) * DT / ln["ext"])})
        total = (terms["progress"] + terms["gap"] - 25.0 - terms["time"] - terms["lag"] - terms["circle"]
                 - terms["obstacle"] - terms["astern"])
        led = self.ledger_total("正式起点", "原地兜圈（判转圈，异常超时）")
        print("\n  ledger circling (formal): env %.3f (circle %.3f from %.2f s, T_ext %.2f), ledger %s"
              % (float(fed[0]), terms["circle"], t_flag, ln["ext"], led))
        self.assertAlmostEqual(float(fed[0]), total, delta=0.02)
        # the ledger flags circling from 8.0 s on its T_ext 30.9 s: the same formula, its own numbers
        if led is not None:
            mine = 20.0 * 0.5 / 44.0 - 25.0 - 2.0 - 15.0 - 6.0 * (30.9 - 8.0) / 30.9
            self.assertAlmostEqual(mine, led, delta=0.05)

    def test_seg0_stand_still(self):
        """两排之间起步 · 停住不动（安全超时）: line 1 not paid (behind the start), clock offset, lag on the offset clock,
        safe -15, progress 0; gap: row 1 latched (unpaid), row 2 changes only with the movers (|gap| <= 2.5)."""
        env, a, fed, end, _, first = self.run_case(C17.stay, kind="seg0")
        k, out = end[0]
        self.assertEqual(first["kind"], "seg0")
        self.assertEqual(out["route_start"], "seg0")
        ln = lines_of(a, 0, out)
        terms = out["stage3_terms_raw"]
        off = first["offset"]
        self.assertAlmostEqual(out["clock_offset_s"], off, delta=1e-12)
        done = first["r0"] - first["r_start"]
        lag = expected_lag(first["total"], ln["std"], off, lambda kk: done, k + 1, DT)
        self.assertGreater(off, 0.0)
        self.assertEqual(out["tier"], "safe_failure")
        self.assertEqual(out["gate_sum"], 0.0)
        self.check_terms(a, 0, out, {"terminal": -15.0, "progress": 0.0, "lag": lag, "_tol_lag": 0.02,
                                     "time": min(2.0, 2.0 * (k + 1) * DT / ln["ext"])})
        self.assertLessEqual(abs(terms["gap"]), 2.5 + 1e-9)
        self.assertAlmostEqual((k + 1) * DT + off, ln["ext"], delta=2 * DT)          # the episode ends at T_ext
        led = self.ledger_total("两排之间起步", "停住不动（安全超时）")
        print("\n  ledger between the rows, stand still: env %.3f (offset %.2f s, lag %.2f, gap %.3f), ledger %s"
              % (float(fed[0]), off, terms["lag"], terms["gap"], led))

    def test_near_goal_stand_still(self):
        """Started close to the goal and stays: nothing is charged until the (offset) clock passes T_std, then 0.6 / s."""
        env, a, fed, end, _, first = self.run_case(C17.stay, kind="near_goal")
        k, out = end[0]
        ln = lines_of(a, 0, out)
        self.assertEqual(out["route_start"], "near_goal")
        self.assertLess(first["offset"], ln["std"])
        lag = expected_lag(first["total"], ln["std"], first["offset"], lambda kk: first["r0"] - first["r_start"], k + 1, DT)
        self.assertGreater(lag, 2.0)
        self.assertAlmostEqual(out["stage3_terms_raw"]["lag"], lag, delta=0.02)
        self.assertAlmostEqual(out["stage3_terms_raw"]["guide"], 0.0, delta=1e-9)

    def test_pre_row1_brake_hold(self):
        """新起点 · 刹住、不动（安全超时）: the new start kind, held at its start: safe -15; the gap potential before
        row 1 (bow 1..3 m out: w 0.25..0.75) moves with the movers, never above 2.5 w in all (the hover test)."""
        env, a, fed, end, trace, first = self.run_case(C17.stay, kind="pre_row1")
        k, out = end[0]
        self.assertEqual(first["kind"], "pre_row1")
        self.assertEqual(out["route_start"], "pre_row1")
        terms = out["stage3_terms_raw"]
        self.assertEqual(out["tier"], "safe_failure")
        self.assertEqual(out["gate_sum"], 0.0)
        phis = [p for _, p in trace[:-1]]               # the last entry is read after the auto-reset
        self.assertLessEqual(max(phis), 2.5 * 0.75 + 1e-9)
        self.assertLessEqual(abs(terms["gap"]), 2.5 * 0.75 + 1e-9)            # net of a hover: bounded by 2.5 w
        print("\n  ledger new start, brake and hold: env %.3f (gap %.3f, max Phi_gap %.3f), ledger %s"
              % (float(fed[0]), terms["gap"], max(phis), self.ledger_total("新起点：第一排前 1–3 m、带速度",
                                                                        "刹住、不动（安全超时）")))

    def test_straight_run_and_best_failure(self):
        """直跑速度到 / 最好的失败 (pose-driven past the movers at t = 0, constant speed along the route): progress
        20 (R0 - R_end) / R0, lines 3 x 5, gap 5 - Phi_gap(start), time 2 t / T_ext, lag 0; the terminal by the real
        rule (arrival_for with the 丙 v2 line = T_ext) at the arrival time."""
        env = formal_env(1)
        C17.StartAwareScript(env, [C17.stay])
        env.reset()
        a = env._a11
        sc = env._journal_scenarios[0]
        line = a.route_polyline(sc)
        r0 = float(a.route_start[0])
        ln = lines_of(a, 0)
        gr = float(sc.goal_radius_m)
        length = route_at(line, 0)[2]
        target = length - gr - 0.3                               # inside the goal circle at the end
        speed = target / ln["td"]
        ticks = int(math.ceil(ln["td"] / DT))
        for kk in range(1, ticks + 1):
            (x, y), h, _ = route_at(line, min(speed * kk * DT, target))
            place(env, 0, x, y, h, v=speed)
            pose_tick(env)
        t_arr = ticks * DT
        terms = {name: float(a.ep_terms[name][0]) for name in a.term_names}
        self.assertAlmostEqual(terms["progress"], 20.0 * (r0 - float(a.route_last[0])) / r0, delta=1e-9)
        self.assertGreater(terms["progress"], 0.9 * 20.0 * (target / length))
        self.assertEqual(float(a.gate_sum[0]), 15.0)
        self.assertAlmostEqual(terms["lag"], 0.0, delta=1e-12)
        self.assertAlmostEqual(terms["guide"], 14.55, delta=1e-4)            # stops 0.3 m before the circle's edge
        self.assertAlmostEqual(terms["time"], 2.0 * t_arr / ln["ext"], delta=1e-9)
        self.assertLessEqual(terms["gap"], 5.0 + 1e-9)
        self.assertAlmostEqual(float(a.mw_gap_prev[0]), 5.0, delta=1e-12)             # both rows latched
        arrive = R.arrival_for(TASK, t_arr, ln["td"], ln["std"], ln["ext"], a.route_v2_line[0])
        self.assertAlmostEqual(a.route_v2_line[0], ln["ext"], delta=1e-12)
        self.assertAlmostEqual(arrive, 65.0, delta=0.05)
        total = terms["progress"] + 15.0 + terms["gap"] + arrive - terms["time"] - terms["obstacle"]
        led = self.ledger_total("正式起点", "直跑速度到（t_d）")
        print("\n  ledger straight run at t_d: env terms %.3f (progress %.2f, gap %.2f, obstacle %.2f), ledger %s"
              % (total, terms["progress"], terms["gap"], terms["obstacle"], led))
        # on time / late / at the limit: the arrival values of the ledger rows by the env's rule and lines
        for t, v in ((ln["std"], 60.0), (0.5 * (ln["std"] + ln["ext"]), 55.0), (ln["ext"], 50.0)):
            self.assertAlmostEqual(R.arrival_for(TASK, t, ln["td"], ln["std"], ln["ext"], a.route_v2_line[0]), v,
                                   delta=1e-9)
        # the best failure (0.1 m short at T_ext): the same terms but the safe -15 and the lag 0; its total is
        # below the worst success (ledger: 21.1 < 45.2): checked with the env's numbers
        best_fail = 20.0 * (target - 0.1 - gr * 0.0) / length + 15.0 + 5.0 - 2.0 - 1.0 - 15.0
        worst_success = 20.0 * (length - gr) / length + 15.0 + 5.0 + 35.0 - 2.0 - 4.0 - 2.0 - 15.0 - 15.0 - 6.0
        self.assertGreater(worst_success - best_fail, 5.0)


# ------------------------------------------------------------------ 4. start mix and the new start kind
class StartMix(unittest.TestCase):
    def test_pre_row1_geometry(self):
        n = 4
        env = make(n)
        a = env._a11
        a.route_share = 1.0
        C17.StartAwareScript(env, [C17.stay] * n)
        with mock.patch.object(R, "mw_pick_kind", lambda v: "pre_row1"):
            env.reset()
        drawn = 0
        for i in range(n):
            sc = env._journal_scenarios[i]
            if a.route_draws[i][0] != "pre_row1":
                continue
            drawn += 1
            x, y, yaw, speed = a.start_override[i][:4]
            k = int(sc.quarter_turns)
            nrm = J.quarter_turn_xy(np.array((1.0, 0.0)), k)
            (x1, r1) = R.moving_layers(sc.layout)[0]
            hull = R.hull_at(a.hull_np, x, y, yaw)
            gap = (x1 - r1) - float((hull @ nrm).max())
            self.assertGreaterEqual(gap, 1.0 - 1e-9)
            self.assertLessEqual(gap, 3.0 + 1e-9)
            self.assertGreaterEqual(speed, 0.5)
            self.assertLessEqual(speed, 1.5)
            line = a.route_polyline(sc)
            d = np.diff(line, axis=0)
            # heading within 20 deg of the route's direction there (the route runs along the row normal near row 1)
            heading = math.atan2(nrm[1], nrm[0])
            self.assertLessEqual(abs(math.atan2(math.sin(yaw - heading), math.cos(yaw - heading))),
                                 math.radians(20.0) + math.radians(15.0))
            # walls and the movers of row 2 / the disc: CLEARANCE_M; row 1: kept off by the bow gap
            native = list(sc.native_slots)
            params = np.asarray(sc.layout.extras["moving"]["params"])
            others = [s for s in native if abs(params[s, 0] - x1) > 1e-9]
            static = list(sc.static_slots)
            cs = np.concatenate((np.asarray(sc.centers)[static], np.asarray(sc.centers)[others]))
            rs = np.concatenate((np.asarray(sc.radii)[static], np.asarray(sc.radii)[others]))
            self.assertGreaterEqual(R.hull_clearance(hull, cs, rs), R.CLEARANCE_M - 1e-9)
            row1 = [s for s in native if abs(params[s, 0] - x1) < 1e-9]
            self.assertGreater(R.hull_clearance(hull, np.asarray(sc.centers)[row1], np.asarray(sc.radii)[row1]), 0.9)
            self.assertFalse(any(R.past_gate(g, hull) for g in R.gates_of(TASK, sc, J.quarter_turn_xy)))
            self.assertGreater(float(a.clock_offset[i]), 0.0)
            # the env's start velocity: forward at the drawn speed
            vel = env.robot.data.root_com_vel_w[i, :2].double().numpy()
            self.assertAlmostEqual(float(np.hypot(*vel)), speed, delta=1e-5)
        print("\n  pre_row1 starts drawn: %d / %d, book %s" % (drawn, n, a.route_book.get("mw_no_point")))
        self.assertGreaterEqual(drawn, n - 1)

    def test_near_goal_geometry(self):
        n = 8
        env = make(n)
        a = env._a11
        a.route_share = 1.0
        C17.StartAwareScript(env, [C17.stay] * n)
        with mock.patch.object(R, "mw_pick_kind", lambda v: "near_goal"):
            env.reset()
        drawn = 0
        for i in range(n):
            if a.route_draws[i][0] != "near_goal":
                continue
            drawn += 1
            sc = env._journal_scenarios[i]
            x, y, yaw, speed = a.start_override[i][:4]
            dx, dy = float(sc.goal_xy[0]) - x, float(sc.goal_xy[1]) - y
            edge = math.hypot(dx, dy) - float(sc.goal_radius_m)
            self.assertTrue(1.0 - 1e-9 <= edge <= 5.0 + 1e-9, edge)
            turn = yaw - math.atan2(dy, dx)
            self.assertLessEqual(abs(math.atan2(math.sin(turn), math.cos(turn))), math.radians(30.0) + 1e-9)
            self.assertTrue(0.5 <= speed <= 1.5)
            self.assertTrue(bool(a.gate_paid[i].all()))
            self.assertGreater(float(a.extreme[i]) - float(a.clock_offset[i]), 3.0)        # time left to go in
        print("\n  near_goal starts drawn: %d / %d" % (drawn, n))
        self.assertGreaterEqual(drawn, n - 2)

    def test_shares(self):
        """The drawn kinds over many resets of 8 rows: formal ~70 %, then 7.5 / 7.5 / 7.5 / 3.75 / 3.75 (appearing episodes always
        formal, the others scaled up)."""
        n = 8
        env = make(n)
        a = env._a11
        C17.StartAwareScript(env, [C17.stay] * n)
        env.reset()
        ids = list(range(n))
        sc = [env._journal_scenarios[i] for i in ids]
        starts = np.zeros((n, 2))
        yaws = np.zeros(n)
        kinds = {k: 0 for k in R.MW_START_KINDS}
        draws = 0
        with mock.patch.object(type(a), "mw_draw_start", lambda self, i, rng, scenario, kind: None):
            for ordinal in range(250):
                a.mw_book = {k: 0 for k in R.MW_START_KINDS}
                a.route_draw_starts(ids, [ordinal] * n, sc, starts, yaws)
                for k, v in a.mw_book.items():
                    kinds[k] += v
                draws += n
        share = {k: v / draws for k, v in kinds.items()}
        print("\n  start mix over %d draws: %s (route share without intruders %.4f)"
              % (draws, {k: round(v, 3) for k, v in share.items()}, a.route_share))
        want = dict(zip(R.MW_START_KINDS, R.MW_START_SHARES))
        for k in R.MW_START_KINDS:
            self.assertAlmostEqual(share[k], want[k], delta=0.04, msg=k)


if __name__ == "__main__":
    unittest.main(verbosity=2)
