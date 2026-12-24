"""Task 11 (gate-to-point obstacle avoidance = journal path_hazard) final reward, 史进 12-15 via 总管 (第 11 题奖励_新设计和
账本_20261215_v2.md 44a5bf05, ledger ledger_task11_design_v2.py d47f340c -> csv 82d3e74c). CPU tests of
  * hand-computed values of every new piece (tasks/_shared/ppo_vnext_a11_terms.py):
      arrival 65 / 60 / 50 at T_direct / T_std / T_ext (t_d 22.46 s: midpoints 62.5 / 55; just past the limit = failure);
      the schedule (5 s grace, 4 m allowance, 0.3 per second, cap 10); circling cap 6 (spec-5 formula);
      the warning (0.2 x h per second, cap 4, edge band 0.5 m); crash -60, timeout -15;
  * ledger rows of the v2 page recomputed through the same functions (0.1 s steps, as the ledger script);
  * the env (scripted plumbing on the stubbed path hazard env, as test_a11_path_hazard_terms_b4.py): the plain potential
    difference (forward then back nets 0, no discount, not reset at the end), 4 gates x 3 once each, the settlement
    values, the schedule charge and cap, kept in a success;
  * kext_table bing: the 丙 table (2397dd92) for the training episode end, the verdict, the score AND the clock; the
    evaluation (a11_eval_policy_io v8, --a11-kext-table bing) builds the identical observation; cert_v3 judges a
    bing-stamped certificate on 丙;
  * switch wiring: trainer flags, combination refusals, evaluation refuses the training-only switches.
Run: python -B tasks/path_hazard/tests_journal/test_task11_bing_20261215.py   (CPU, 1 thread)
"""
from __future__ import annotations

import csv
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import ph_fixtures as F  # noqa: E402

STUBS = F.install_stubs()
import a11_family_test_support as H  # noqa: E402
import a11_eval_family_support as E  # noqa: E402
import a11_eval_policy_io as IO  # noqa: E402

A = importlib.import_module("tasks._shared.ppo_vnext_a11")
TM = importlib.import_module("tasks._shared.ppo_vnext_a11_terms")
PH = importlib.import_module("tasks.path_hazard.a11_path_hazard")
REF = A.referee
DT = H.CONTROL_DT
TASK = "journal:path_hazard"
EPISODES = 3
BING_SHA = "2397dd92547b63967a5e48c91682e87351aee39e6ff08e742bb437e34ae99a5a"
GAMMA_TICK = 0.9998810323494943 ** (1.0 / 6.0)
# the proposed training switch set (old PH-BB-42M2 set minus rw_route max, plus the task-11 switches)
SW = {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", "rw_progress_clawback": "off", "rw_task11": "on",
      "kext_table": "bing", "rw_time_cost": "vnext", "rw_obstacle": "vnext", "rw_pillar_warn": "on",
      "rw_circle": "on", "rw_astern_event": "vnext"}
TRAIN_FLAGS = (H.FULL_BASE + [x for k, v in SW.items() if k != "rw_terminal"
                              for x in ("--a11-" + k.replace("_", "-"), v)]
               + ["--a11-rw-dangerous", "60", "--a11-obs-speed-norm", "vessel_top",
                  "--a11-obs-yawrate-norm", "vessel_rmax"])
EVAL_FLAGS = ["--a11-obs-clock", "on", "--a11-decision-hz", "10", "--a11-obs-speed-norm", "vessel_top",
              "--a11-obs-yawrate-norm", "vessel_rmax", "--a11-kext-table", "bing"]
TRAIN_ATTRS = dict(SW, obs_clock="on", obs_speed_norm="vessel_top", obs_yawrate_norm="vessel_rmax",
                   referee_version="vnext", **{A.PROGRESS_GAMMA_FIELD: GAMMA_TICK, A.DANGEROUS_FIELD: 60.0})
# hand line set of the v2 page: t_d 22.46 s (ph_exam_stats.json median), calm 丙 k_ext 2.0, PH dwell 0
TD, TSTD, TEXT = 22.46, 1.5 * 22.46, 2.0 * 22.46            # 22.46 / 33.69 / 44.92
L_LEDGER = 67.38
LEDGER_CSV = Path(r"C:\usvb\newmix_src\checkfix\三题奖励_20261215\到点避障\ledger_task11_design_v2.csv")
LEDGER_CSV_SHA = "82d3e74c"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name + "_t11", str(ROOT / "scripts" / (name + ".py")))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------ 1. hand values
class HandValues(unittest.TestCase):
    def test_arrival(self):
        f = lambda t: TM.task11_arrival(t, TD, TSTD, TEXT)       # noqa: E731
        self.assertEqual(f(10.0), 65.0)                          # faster than the straight-line run: still 65
        self.assertEqual(f(22.46), 65.0)                         # T_direct
        self.assertAlmostEqual(f(28.075), 62.5, places=12)       # midpoint 22.46 .. 33.69
        self.assertAlmostEqual(f(33.69), 60.0, places=12)        # T_std = 1.5 t_d
        self.assertAlmostEqual(f(39.305), 55.0, places=12)       # midpoint 33.69 .. 44.92
        self.assertAlmostEqual(f(44.92), 50.0, places=12)        # T_ext = 2.0 t_d (丙 calm)
        self.assertAlmostEqual(f(25.0), 65.0 - 5.0 * 2.54 / 11.23, places=12)
        self.assertAlmostEqual(f(40.0), 60.0 - 10.0 * 6.31 / 11.23, places=12)

    def test_just_past_the_limit_is_a_failure(self):
        u = REF.U_TOP_MPS["blueboat"]
        for t, ok in ((44.92, True), (44.92 + DT, False)):
            v = REF.judge(task="path_hazard", vessel="blueboat", route_length_m=TD * u, k_std=1.5, k_ext=2.0,
                          frozen_deadline_s=None, success=True, time_to_success_s=t)
            self.assertEqual(bool(v["success_vnext"]), ok, t)
            self.assertAlmostEqual(v["extreme_time_s"], TEXT, places=9)
            tier = A.terminal_tier(0, v, 0.0, 99.0, circling=False)
            self.assertEqual(tier in ("on_time", "late"), ok, (t, tier))
        self.assertEqual(tier, "safe_failure")                    # settled as -15 (test 4)

    def test_schedule(self):
        s = lambda t: TM.task11_schedule_m(t, L_LEDGER, TEXT)    # noqa: E731
        self.assertEqual(s(0.0), 0.0)
        self.assertEqual(s(5.0), 0.0)                             # 5 s grace
        self.assertAlmostEqual(s(5.0 + 0.5 * 39.92), 0.5 * L_LEDGER, places=12)
        self.assertAlmostEqual(s(TEXT), L_LEDGER, places=12)
        self.assertEqual(s(60.0), L_LEDGER)
        t = torch.tensor([3.0, 24.96, 50.0], dtype=torch.float64)
        self.assertTrue(torch.allclose(TM.task11_schedule_m(t, torch.full_like(t, L_LEDGER), torch.full_like(t, TEXT)),
                                       torch.tensor([0.0, 33.69, L_LEDGER], dtype=torch.float64), atol=1e-12))

    def test_lag_step(self):
        def step(t, done, charged=0.0):
            c, b = TM.task11_lag_step(torch.tensor([t], dtype=torch.float64), torch.tensor([done], dtype=torch.float64),
                                      torch.tensor([L_LEDGER], dtype=torch.float64),
                                      torch.tensor([TEXT], dtype=torch.float64), DT,
                                      torch.tensor([charged], dtype=torch.float64))
            return float(c[0]), bool(b[0])
        t4 = 5.0 + 4.0 * 39.92 / L_LEDGER                          # the schedule is exactly 4 m ahead of a still boat
        self.assertEqual(step(4.9, 0.0), (0.0, False))              # grace
        self.assertEqual(step(t4 - 1e-6, 0.0), (0.0, False))       # 4 m allowance (strict)
        c, b = step(t4 + 1e-6, 0.0)
        self.assertTrue(b)
        self.assertAlmostEqual(c, 0.3 * DT, places=15)              # 0.005 per 1/60 s tick
        self.assertEqual(step(30.0, TM.task11_schedule_m(30.0, L_LEDGER, TEXT) - 3.9), (0.0, False))
        self.assertAlmostEqual(step(30.0, 0.0, 9.998)[0], 0.002, places=12)   # cap 10
        self.assertEqual(step(30.0, 0.0, 10.0), (0.0, True))
        # a still boat over a whole calm episode: 0.3 x (44.92 - 7.37) s = 11.27 > 10 -> 10 (ledger row 2: lag_s 37.6)
        charged, behind_s = torch.zeros(1, dtype=torch.float64), 0.0
        for k in range(1, int(round(TEXT / DT)) + 1):
            c, b = TM.task11_lag_step(torch.tensor([k * DT], dtype=torch.float64), torch.zeros(1, dtype=torch.float64),
                                      torch.tensor([L_LEDGER], dtype=torch.float64),
                                      torch.tensor([TEXT], dtype=torch.float64), DT, charged)
            charged = charged + c
            behind_s += float(b[0]) * DT
        self.assertAlmostEqual(float(charged[0]), 10.0, places=12)
        self.assertAlmostEqual(behind_s, TEXT - t4, delta=2 * DT)

    def test_circle_cap_and_time(self):
        n, te = 2700, 2700 * DT                                     # a whole 45 s T_ext circling / navigating
        self.assertAlmostEqual(sum(TM.step_charge(TM.TASK11_CIRCLE_CAP, 1.0, DT, te) for _ in range(n)), 6.0,
                               places=9)
        self.assertAlmostEqual(sum(TM.step_charge(TM.CAPS["time"], 1.0, DT, te) for _ in range(n)), 2.0, places=9)
        self.assertAlmostEqual(sum(TM.step_charge(TM.TASK11_CIRCLE_CAP, 0.5, DT, te) for _ in range(n)), 3.0,
                               places=9)
        self.assertEqual(TM.CAPS["circle"], 1.0)                    # the old cap, unchanged without rw_task11

    def test_warning(self):
        e = TM.warn_edge_intensity(torch.tensor([0.0, 0.25, 0.5, 1.0]))
        self.assertTrue(torch.allclose(e, torch.tensor([0.5, 0.125, 0.0, 0.0], dtype=torch.float64)))
        one = torch.ones(1, dtype=torch.float64)
        self.assertAlmostEqual(float(TM.warn_step(one, DT, torch.zeros(1, dtype=torch.float64))[0]), 0.2 * DT,
                               places=15)
        self.assertAlmostEqual(float(TM.warn_step(one, DT, torch.tensor([3.999], dtype=torch.float64))[0]), 0.001,
                               places=12)
        charged = torch.zeros(1, dtype=torch.float64)
        for _ in range(int(60 / DT)):                               # h = 1 for 60 s: 0.2 x 60 = 12 -> 4
            charged = charged + TM.warn_step(one, DT, charged)
        self.assertAlmostEqual(float(charged[0]), 4.0, places=12)

    def test_constants(self):
        self.assertEqual((TM.TASK11_PROGRESS, TM.TASK11_GATE, TM.TASK11_ARRIVE, TM.TASK11_SAFE_FAILURE),
                         (20.0, 3.0, (65.0, 60.0, 50.0), -15.0))
        self.assertEqual((TM.TASK11_GRACE_S, TM.TASK11_LAG_MARGIN_M, TM.TASK11_LAG_RATE, TM.TASK11_LAG_CAP,
                          TM.TASK11_CIRCLE_CAP), (5.0, 4.0, 0.3, 10.0, 6.0))
        self.assertEqual((TM.WARN_RATE_PER_S, TM.WARN_CAP, TM.WARN_EDGE_BAND_M, TM.WARN_EDGE_WEIGHT),
                         (0.2, 4.0, 0.5, 0.5))


# ------------------------------------------------------------------ 2. ledger rows through the real functions
def ledger_total(profile, te, end_t, outcome, warn=0.0, circle=0.0, astern=0.0, force_lag_cap=False):
    """The ledger script's run() with every reward piece taken from ppo_vnext_a11_terms (0.1 s steps; gates at the
    ledger's nominal 16 / 32 / 48 m + the goal)."""
    dt = 0.1
    n = int(round(end_t / dt + 1e-9))
    ts = [dt * (k + 1) for k in range(n) if dt * (k + 1) <= end_t + 1e-9]
    s = [profile(t) for t in ts]
    charged = torch.zeros(1, dtype=torch.float64)
    for t, d in zip(ts, s):
        c, _ = TM.task11_lag_step(torch.tensor([t], dtype=torch.float64), torch.tensor([d], dtype=torch.float64),
                                  torch.tensor([L_LEDGER], dtype=torch.float64), torch.tensor([te], dtype=torch.float64),
                                  dt, charged)
        charged = charged + c
    lag = TM.TASK11_LAG_CAP if force_lag_cap else float(charged[0])
    phi = TM.TASK11_PROGRESS * (s[-1] if s else 0.0) / L_LEDGER          # Phi(end) - Phi(start), never reset
    gates = sum(1 for g in (16.0, 32.0, 48.0) if max(s, default=0.0) >= g)
    if outcome == "arrive":
        term = TM.task11_arrival(end_t, TD, TSTD, te) - (TM.TASK11_LATE_DROP if end_t > TSTD else 0.0)
        gates += 1
    else:
        term = {"timeout": TM.TASK11_SAFE_FAILURE, "abnormal": -25.0, "crash": -60.0}[outcome]
        astern = 0.0                                                       # spec 17 item 8: refunded on a failure
    tc = sum(TM.step_charge(TM.CAPS["time"], 1.0, dt, te) for _ in ts)
    return phi + TM.TASK11_GATE * gates + term - tc - warn - circle - astern - lag


def lin(t_arr, frac=1.0):
    return lambda t: min(frac * L_LEDGER, frac * L_LEDGER * t / t_arr)


class LedgerRows(unittest.TestCase):
    """CSV row numbers as in the file (row 1 = header); calm, T_ext 44.92."""
    ROWS = {2: ("一直不动", -27.0), 11: ("直跑速度到（t_d）", 95.95), 12: ("准时线上到", 90.45),
            14: ("刚好在极限上到（匀速）", 79.99), 15: ("诚实的慢船：中途卡柱 10 s，极限前 1 s 到", 78.9),
            4: ("慢慢往前，到极限只走了 2/3（过 2 门）", -5.74), 18: (None, 29.99)}

    def test_rows(self):
        te = TEXT
        t_arr = te - 1.0
        v = L_LEDGER / (t_arr - 10.0)

        def stall(t):
            return v * t if t <= 12.0 else (v * 12.0 if t <= 22.0 else min(L_LEDGER, v * (t - 10.0)))
        got = {2: ledger_total(lambda t: 0.0, te, te, "timeout"),
               4: ledger_total(lin(te, 2 / 3), te, te, "timeout"),
               11: ledger_total(lin(TD), te, TD, "arrive"),
               12: ledger_total(lin(TSTD), te, TSTD, "arrive"),
               14: ledger_total(lin(te), te, te, "arrive"),
               15: ledger_total(stall, te, t_arr, "arrive", warn=1.0),
               18: ledger_total(lin(te), te, te, "arrive", warn=TM.WARN_CAP, circle=TM.TASK11_CIRCLE_CAP,
                                astern=30.0, force_lag_cap=True)}
        for row, (_, want) in self.ROWS.items():
            self.assertAlmostEqual(got[row], want - (15.0 if row in (14, 15, 18) else 0.0), delta=0.0051, msg=row)   # 14, 15, 18 arrive late: 15 less than the ledger (12-16)
        if LEDGER_CSV.exists():                                  # the ledger file itself (5070; not in the pack)
            with open(LEDGER_CSV, encoding="utf-8-sig", newline="") as f:
                table = list(csv.DictReader(f))
            for row, (name, want) in self.ROWS.items():
                rec = table[row - 2]
                self.assertEqual(rec["condition"], "calm")
                if name is not None:
                    self.assertEqual(rec["case"], name)
                self.assertAlmostEqual(float(rec["total"]), want, places=9, msg=row)
        print("\n  ledger v2 rows recomputed through ppo_vnext_a11_terms: %s"
              % {r: round(got[r], 3) for r in sorted(got)})


# ------------------------------------------------------------------ 3. switches and wiring
class Wiring(unittest.TestCase):
    def test_tables(self):
        self.assertEqual(A.A11_VERSION, "a11-vnext-stage3-v19-task11")
        for name, values in (("kext_table", ("v1", "bing", "wamv")), ("rw_pillar_warn", ("off", "on")),
                             ("rw_task11", ("off", "on"))):
            self.assertEqual(A.SWITCHES[name], values)
            self.assertEqual(A.DEFAULTS[name], values[0])
            self.assertIn(name, A.CARRIES["path_hazard"])
            self.assertEqual(H.A11T.STAGE3_VALUES[name], values)
        self.assertEqual(IO.TRAINING_ONLY_SWITCHES["rw_pillar_warn"], "off")
        self.assertEqual(IO.TRAINING_ONLY_SWITCHES["rw_task11"], "off")
        self.assertNotIn("kext_table", IO.TRAINING_ONLY_SWITCHES)          # an evaluation input (v8)
        t = A.load_train_table("bing")
        self.assertEqual(t["_sha256"], BING_SHA)
        self.assertEqual(A.KEXT_TABLE_SHA256["bing"], BING_SHA)
        self.assertEqual(IO.KEXT_TABLE_SHA256_EVAL["bing"], BING_SHA)
        self.assertEqual(IO.KEXT_TABLE_SHA256_EVAL["v1"], REF.KEXT_TABLE_SHA256)
        self.assertEqual(A.load_train_table("v1")["_sha256"], REF.KEXT_TABLE_SHA256)
        self.assertEqual(t["k_extreme"]["calm"]["0"], 2.0)
        self.assertEqual(t["k_extreme"]["current"]["3"], 2.7)

    def test_combinations(self):
        good = dict(A.DEFAULTS, **SW)
        self.assertEqual(A.combination_problems(good), [])
        self.assertEqual(A.family_problems("path_hazard", "path_hazard", good), [])
        for bad in ({"kext_table": "v1"}, {"rw_terminal": "old"}, {"rw_progress_amp": "old"},
                    {"rw_progress_clawback": "on"}, {"rw_route": "max"}):
            sw = dict(good, **bad)
            self.assertTrue(A.combination_problems(sw) or A.family_problems("path_hazard", "path_hazard", sw), bad)
        self.assertTrue(A.combination_problems(dict(good, rw_obstacle="old")))          # the warning needs vnext
        for name in ("rw_task11", "rw_pillar_warn", "kext_table"):
            sw = dict(A.DEFAULTS, **{name: A.SWITCHES[name][1]})
            self.assertTrue(A.family_problems("hazard_nav", "reach", sw), name)        # path hazard only
        # the evaluation's case: bing alone (no tiers5, no reward switch) is accepted by the shared table
        self.assertFalse(any("kext_table" in p for p in A.combination_problems(dict(A.DEFAULTS, kext_table="bing"))))

    def test_trainer_preflight(self):
        blk = H.preflight(TASK, "blueboat", TRAIN_FLAGS)["a11"]
        for k, v in SW.items():
            self.assertEqual(blk["switches"][k], v, k)
        self.assertEqual(blk["rw_terminal_dangerous"], 60.0)
        rec = blk["a11_train_kext_table"]
        self.assertEqual((rec["name"], rec["sha256"], rec["clock_table_sha256"]), ("bing", BING_SHA, BING_SHA))
        # 总管 12-15: gamma from 丙 (episodes end on 丙): k_max 3.0 (v1 5.3), L_max 106.175 m, 10 Hz ->
        # gamma = 0.8 ** (1 / (3.0 x 106.175 / U_top x 10)) = 0.99978983... (v1: 0.99988103...)
        self.assertEqual(rec["gamma_table_sha256"], BING_SHA)
        g = blk["gamma_vnext"]
        self.assertEqual((g["kext_table_sha256"], g["k_extreme_max"]), (BING_SHA, 3.0))
        n = 3.0 * g["route_length_max_m"] / REF.U_TOP_MPS["blueboat"] * 10.0
        self.assertAlmostEqual(g["gamma"], 0.8 ** (1.0 / n), places=15)
        self.assertAlmostEqual(g["gamma"], 0.9997898334024592, places=13)
        self.assertEqual(blk["shared_version"], "a11-vnext-stage3-v19-task11")
        for drop in ("--a11-rw-terminal", "--a11-kext-table"):
            i = TRAIN_FLAGS.index(drop)
            with self.assertRaises(H.T.TrainingRefusal, msg=drop):
                H.preflight(TASK, "blueboat", TRAIN_FLAGS[:i] + TRAIN_FLAGS[i + 2:])
        with self.assertRaises(H.T.TrainingRefusal):
            H.preflight(TASK, "blueboat", TRAIN_FLAGS + ["--a11-rw-route", "max"])
        with self.assertRaises(H.T.TrainingRefusal):                                     # bing needs tiers5
            H.preflight(TASK, "blueboat", ["--a11-obs-clock", "on", "--a11-kext-table", "bing"])


# ------------------------------------------------------------------ 4. the env
def make_cfg(n, attrs=None):
    cfg = F.journal_cfg("blueboat_v2", num_envs=n, episodes=EPISODES)
    for key, value in (attrs or {}).items():
        setattr(cfg, key, value)
    return cfg


def make_env(attrs, n):
    return F.make_env(make_cfg(n, attrs))


def info(env, i):
    layout = env._jph_layouts[i]
    a11 = env._a11
    return {"route": [tuple(float(v) for v in q) for q in layout.witness.vertices_m],
            "lines": a11.lines[i] if a11 is not None else None,
            "pillar": (float(env._jph_centers[i, 0, 0]), float(env._jph_centers[i, 0, 1]))}


def plan_route(fraction):
    return H.plan_path(lambda inf: inf["route"],
                       lambda inf, length: length / (fraction * inf["lines"]["standard_time_s"]))


def plan_forward_back(share=0.6, speed=1.0):
    """share of the FIRST leg out (no gate reached) at ``speed``, turned round (bow first, no astern), back to the
    start, then still."""
    def f(t, inf):
        a, b = np.asarray(inf["route"][0], float), np.asarray(inf["route"][1], float)
        d = share * float(np.linalg.norm(b - a))
        x = speed * t
        s = x if x <= d else max(0.0, 2.0 * d - x)
        u = (b - a) / np.linalg.norm(b - a)
        p = a + s * u
        yaw = float(np.arctan2(u[1], u[0])) + (0.0 if x <= d else float(np.pi))
        v = speed if x <= d else (-speed if x <= 2.0 * d else 0.0)
        return float(p[0]), float(p[1]), yaw, v * float(u[0]), v * float(u[1])
    return f


def plan_into_pillar(speed=1.5):
    return H.plan_path(lambda inf: [inf["start"], inf["pillar"]], lambda inf, length: speed)


def first_episodes(env, n, max_ticks=6000, per_tick=None):
    a11 = env._a11
    first = [None] * n
    for _ in range(max_ticks):
        _, _, te, tr, _ = env.step(torch.zeros(n, 2))
        if per_tick is not None:
            per_tick(te | tr)
        for i in (te | tr).reshape(-1).nonzero().flatten().tolist():
            if first[i] is None:
                first[i] = dict(a11.last_outcome[i] or {})
        if all(x is not None for x in first):
            break
    return first


class BingEnv(unittest.TestCase):
    def test_lines_deadline_clock(self):
        env = make_env(TRAIN_ATTRS, 4)
        env.reset()
        a = env._a11
        self.assertEqual(a.table["_sha256"], BING_SHA)
        self.assertTrue(a.uncapped)
        ks = {float(v) for d in a.table["k_extreme"].values() for v in d.values()}
        for i in range(4):
            t_d = float(a.lines[i]["route_length_m"]) / REF.U_TOP_MPS["blueboat"]
            self.assertAlmostEqual(float(a.standard[i]), 1.5 * t_d, places=6)
            self.assertIn(round(float(a.extreme[i]) / t_d, 6), ks)
            self.assertAlmostEqual(float(a.direct[i]), t_d, places=6)
            self.assertAlmostEqual(float(a.deadline[i]), A.extreme_deadline(float(a.extreme[i]), 1e9, DT,
                                                                            uncapped=True), places=9)
        t = env.episode_length_buf.to(torch.float64) * DT
        self.assertTrue(torch.equal(a.clock_obs(), A.clock_features(torch, t, a.standard, a.extreme)
                                    .to(a.clock_obs().dtype)))
        v1 = make_env(dict(TRAIN_ATTRS, kext_table="v1", rw_task11="off"), 4)
        v1.reset()
        self.assertFalse(torch.allclose(v1._a11.extreme, a.extreme))                    # the v1 lines differ
        print("\n  丙 lines: T_ext / t_d = %s, v1 %s" % ([round(float(e / d), 3) for e, d in zip(a.extreme, a.direct)],
                                                       [round(float(e / d), 3) for e, d in
                                                        zip(v1._a11.extreme, v1._a11.direct)]))

    def test_limit_tick(self):
        env = make_env(TRAIN_ATTRS, 1)
        H.Script(env, [H.plan_stay()], info)
        env.reset()
        a = env._a11
        dl = float(a.deadline[0])
        n_end = int(round(dl / DT))
        ended, last_clock = None, None
        for k in range(1, n_end + 5):
            before = a.clock_obs()[0].clone()
            _, _, te, tr, _ = env.step(torch.zeros(1, 2))
            if bool((te | tr).reshape(-1)[0]):
                ended = k
                break
            last_clock = before
        self.assertEqual(ended, n_end)
        self.assertGreater(float(last_clock[1]), 0.0)
        out = a.last_outcome[0]
        self.assertEqual(out["tier"], "safe_failure")
        self.assertEqual(out["value"], -15.0)
        self.assertAlmostEqual(dl, A.extreme_deadline(out["extreme_time_s"], 1e9, DT, uncapped=True), places=9)
        print("\n  丙 T_ext %.3f s (t_d %.3f s), episode ended at tick %d (%.3f s); still boat: %s"
              % (out["extreme_time_s"], out["task11"]["direct_time_s"], ended, ended * DT,
                 json.dumps(out["task11"], sort_keys=True)))


class EpisodeValues(unittest.TestCase):
    def test_tiers_values_gates_lag(self):
        plans = [plan_route(0.6), plan_route(1.2), H.plan_stay(), plan_into_pillar(), plan_forward_back(),
                 H.plan_spin(1.0)]
        env = make_env(TRAIN_ATTRS, len(plans))
        H.Script(env, plans, info)
        env.reset()
        a = env._a11
        self.assertTrue(a.task11 and a.progress_plain and a.route_gates and a.lag_on)
        self.assertEqual(a.circle_cap, 6.0)
        k = int(env.cfg.num_waypoints)
        # per-tick: the progress pay is the plain difference 20 (p' - p) on every live tick (no discount)
        state = {"p": torch.zeros(len(plans), dtype=torch.float64),
                 "prog": torch.zeros(len(plans), dtype=torch.float64), "worst": 0.0, "ticks": 0}

        def per_tick(done):
            live = ~done.reshape(-1)
            pay = a.ep_terms["progress"] - state["prog"]
            want = 20.0 * (a.p_now - state["p"])
            if bool(live.any()):
                state["worst"] = max(state["worst"], float((pay - want)[live].abs().max()))
                state["ticks"] += 1
            state["p"], state["prog"] = a.p_now.clone(), a.ep_terms["progress"].clone()
            state["p"][~live] = 0.0
            state["prog"][~live] = 0.0
        first = first_episodes(env, len(plans), per_tick=per_tick)
        self.assertLess(state["worst"], 1e-9)
        self.assertGreater(state["ticks"], 100)
        tiers = [o["tier"] for o in first]
        self.assertEqual(tiers[:4], ["on_time", "late", "safe_failure", "dangerous"])
        for i in (0, 1):
            o = first[i]
            want = TM.task11_arrival(o["time_to_success_s"], o["task11"]["direct_time_s"], o["standard_time_s"],
                                     o["extreme_time_s"]) - (15.0 if o["tier"] == "late" else 0.0)
            self.assertAlmostEqual(o["value"], want, places=9)
            self.assertTrue(60.0 <= o["value"] <= 65.0 if o["tier"] == "on_time" else 35.0 <= o["value"] <= 45.0)
            self.assertEqual(o["task11"]["gate_sum"], 3.0 * k)                       # 4 gates x 3 (goal included)
            self.assertGreater(o["stage3_terms_raw"]["progress"], 15.0)               # Phi(end) kept: no reset
            self.assertLessEqual(o["task11"]["lag_charged"], 10.0)
        self.assertGreater(first[0]["value"], first[1]["value"])
        self.assertEqual(first[2]["value"], -15.0)
        self.assertAlmostEqual(first[2]["task11"]["lag_charged"], 10.0, places=9)    # still: the cap
        self.assertEqual(first[2]["task11"]["gate_sum"], 0.0)
        self.assertEqual(first[3]["value"], -60.0)                                     # crash
        fb = first[4]                                                                  # forward then back: nets 0
        self.assertEqual(fb["tier"], "safe_failure")
        self.assertEqual(fb["task11"]["gate_sum"], 0.0)
        self.assertLess(abs(fb["stage3_terms_raw"]["progress"]), 1e-9)
        self.assertLessEqual(first[5]["stage3_terms_raw"]["circle"], 6.0 + 1e-9)
        self.assertGreater(first[5]["stage3_terms_raw"]["circle"], 1.0)               # above the old cap 1
        print("\n  tiers %s values %s" % (tiers, [round(o["value"], 3) for o in first]))
        print("  task11 records %s" % [{k: round(v, 3) if isinstance(v, float) else v for k, v in o["task11"].items()}
                                       for o in first])
        print("  progress terms %s, circle %s" % ([round(o["stage3_terms_raw"]["progress"], 4) for o in first],
                                                  [round(o["stage3_terms_raw"]["circle"], 3) for o in first]))
        summary = a.summary()
        self.assertIn("task11", summary["path_hazard"])
        self.assertEqual(summary["kext_table"]["sha256"], BING_SHA)
        self.assertIn("pillar_warn", summary)

    def test_back_past_a_gate(self):
        """Ledger row 7 ('out past gate 1, back to the start, stays'): the detour measure looks at the referee's current
        segment AND the one before it (detour_progress), so after gate 1 the way back along segment 1 is measured: the
        progress goes back to 0 at the start (Phi' - Phi pays it back), gate 1's +3 is kept, timeout -15. The turn is
        made before the detour corner near the pillar (a 180 deg scripted turn there touches it)."""
        def plan(t, inf, share=0.29, speed=1.5):
            route = inf["route"]
            d = share * H.polyline_length(route)
            x = speed * t
            if x <= d:
                return H.polyline_motion(route, speed, t)
            s = max(0.0, 2.0 * d - x)
            px, py, yaw, vx, vy = H.polyline_motion(route, 1.0, s)
            moving = 1.0 if x <= 2.0 * d else 0.0
            return px, py, yaw + float(np.pi), -vx * speed * moving, -vy * speed * moving
        plans = [plan]
        env = make_env(TRAIN_ATTRS, 1)
        H.Script(env, plans, info)
        env.reset()
        a = env._a11
        best = {"prog": 0.0}

        def per_tick(done):
            best["prog"] = max(best["prog"], float(a.ep_terms["progress"][0]))
        first = first_episodes(env, 1, per_tick=per_tick)
        o = first[0]
        self.assertEqual(o["task11"]["gate_sum"], 3.0)
        self.assertEqual(o["tier"], "safe_failure")
        self.assertEqual(o["value"], -15.0)
        self.assertGreater(best["prog"], 5.0)                                          # it did go out past gate 1
        self.assertLess(abs(o["stage3_terms_raw"]["progress"]), 1e-9)                  # and gave it all back
        print("\n  out past gate 1 and back: tier %s, progress max %.3f -> end %.2e, gates %.0f, lag %.3f, value %.1f"
              % (o["tier"], best["prog"], o["stage3_terms_raw"]["progress"], o["task11"]["gate_sum"],
                 o["task11"]["lag_charged"], o["value"]))

    def test_warning_charged_and_capped(self):
        env = make_env(TRAIN_ATTRS, 2)
        H.Script(env, [plan_into_pillar(0.4), plan_route(0.6)], info)
        env.reset()
        first = first_episodes(env, 2)
        w = [o["task11"]["warn_charged"] for o in first]
        self.assertGreater(w[0], 0.0)
        self.assertLessEqual(max(w), 4.0 + 1e-12)
        self.assertAlmostEqual(first[0]["stage3_terms_raw"]["obstacle"], w[0], places=9)   # the warning IS the term
        print("\n  warning charged (into pillar, route): %s" % [round(x, 4) for x in w])

    def test_off_is_old(self):
        """rw_task11 off: the old PH reward (no lag, cap 1, discounted progress)."""
        env = make_env(dict(TRAIN_ATTRS, rw_task11="off", rw_pillar_warn="off", kext_table="v1"), 1)
        env.reset()
        a = env._a11
        self.assertFalse(a.task11 or a.progress_plain or a.route_gates or a.lag_on)
        self.assertEqual(a.circle_cap, 1.0)
        self.assertEqual(a.table["_sha256"], REF.KEXT_TABLE_SHA256)


# ------------------------------------------------------------------ 5. training vs exam observation
def eval_plans(n):
    return ([H.plan_path(lambda inf: inf["route"], lambda inf, length: 1.5), H.plan_spin(1.0),
             H.plan_astern(5.0), H.plan_out_at(40, lambda inf: 500.0)] * n)[:n]


def eval_info(env, i):
    layout = env._jph_layouts[i]
    return {"route": [tuple(float(v) for v in q) for q in layout.witness.vertices_m]}


FAM = E.Family(TASK, lambda n: make_cfg(n, {"referee_version": "vnext"}), F.make_env, eval_plans, eval_info)


class TrainExamObservation(unittest.TestCase):
    def test_identical(self):
        rep = E.observation_equality(self, FAM, TRAIN_FLAGS, EVAL_FLAGS, steps=200)
        self.assertEqual(rep["obs_dim"], 48)
        print("\n  " + json.dumps(rep, sort_keys=True))

    def test_v1_exam_differs(self):
        """The same trajectory evaluated on v1 sees another clock (why the exam must run --a11-kext-table bing)."""
        envs = []
        for table in ("bing", "v1"):
            io = IO.policy_io("on", 10, "vessel_top", "vessel_rmax", 1, "off", task=TASK, kext_table=table)
            cfg = make_cfg(1, {"referee_version": "vnext"})
            IO.configure_cfg(cfg, io)
            env = F.make_env(cfg)
            H.Script(env, [H.plan_stay()], eval_info)
            env.reset()
            envs.append(env)
        self.assertEqual(envs[0]._a11.table["_sha256"], BING_SHA)
        differs = 0
        for _ in range(600):
            x = [e.step(torch.zeros(1, 2))[0]["policy"] for e in envs]
            differs += int(not torch.equal(x[0], x[1]))
        self.assertGreater(differs, 0)


class EvalIOAndCert(unittest.TestCase):
    def test_policy_io(self):
        io = IO.policy_io("on", 10, "vessel_top", "vessel_rmax", task=TASK, kext_table="bing")
        self.assertEqual(IO.stamp(io)["kext_table"], "bing")
        io1 = IO.policy_io("on", 10, "vessel_top", "vessel_rmax", task=TASK)
        self.assertNotIn("kext_table", IO.stamp(io1))
        for kw in (dict(kext_table="v2"), dict(kext_table="bing", obs_clock="off")):
            args = dict(obs_clock="on", decision_hz=10, task=TASK)
            args.update(kw)
            with self.assertRaises(IO.A11EvalError):
                IO.policy_io(**args)
        with self.assertRaises(IO.A11EvalError):
            IO.policy_io("on", 10, task="journal:reach", kext_table="bing")
        blk = {"switches": dict(A.DEFAULTS, obs_clock="on", decision_hz=10, kext_table="bing",
                                obs_speed_norm="vessel_top", obs_yawrate_norm="vessel_rmax"), "task": "path_hazard"}
        self.assertEqual(IO.policy_io_of_plan(blk)["kext_table"], "bing")
        run = {"io": dict(io), "checkpoint_sha256s": None, "run_dir": "x"}
        self.assertTrue(any("kext_table" in p for p in IO.run_problems(io1, run)))
        self.assertFalse(IO.run_problems(io, run))
        with self.assertRaises(IO.A11EvalError):
            IO.configure_cfg(types.SimpleNamespace(kext_table="bing"), io)
        for name in ("rw_task11", "rw_pillar_warn"):
            with self.assertRaises(IO.A11EvalError):
                IO.configure_cfg(types.SimpleNamespace(**{name: "on"}), io)

    def test_launcher_flag(self):
        L = load_script("a11_eval_launch")
        self.assertEqual(L.OPTIONAL_FLAGS["--a11-kext-table"], "v1")

    def test_cert_table(self):
        C = load_script("cert_v3")
        h1 = {"resolved_config": {"a11_eval_policy_io": {"obs_clock": "on"}}}
        hb = {"resolved_config": {"a11_eval_policy_io": {"obs_clock": "on", "kext_table": "bing"}}}
        self.assertEqual(C.referee_kext_name({}), "v1")
        self.assertEqual(C.referee_kext_name(hb), "bing")
        self.assertEqual(C.referee_vnext_table(h1)["_sha256"], REF.KEXT_TABLE_SHA256)
        self.assertEqual(C.referee_vnext_table(hb)["_sha256"], BING_SHA)
        with self.assertRaises(ValueError):
            C.referee_kext_name({"resolved_config": {"a11_eval_policy_io": {"kext_table": "v2"}}})


class SmokeChecker(unittest.TestCase):
    """scripts/check_mix_d2_smoke.py (the rental GPU smoke's 'check' step, --deadline-rule a11_tiers5): a path hazard
    training on 丙 is accepted with the EXACT pinned 丙 sha (总管 12-15 pre-approval); nothing else is widened."""

    def setUp(self):
        self.C = load_script("check_mix_d2_smoke")
        self.ref, why = self.C.reference("path_hazard", "blueboat_v2")
        self.assertIsNone(why)

    def episode(self, k_a11, l_m=60.0):
        C, dt = self.C, DT
        u = C.U_TOP_MPS["blueboat_v2"]
        k1 = float(self.ref["columns"]["calm"]["0"])
        frozen = 2.0 * l_m
        ext1, ext_a = k1 * l_m / u, k_a11 * l_m / u
        limit = C.tick_ceil(ext_a, dt)
        cap = {"components": [], "k_extreme": k1, "k_extreme_source": "calm", "extreme_time_s": ext1,
               "frozen_deadline_s": frozen, "runtime_cap_s": max(frozen, C.tick_ceil(1.2 * ext1, dt))}
        lines = {"extreme_time_s": ext_a, "episode_deadline_s": limit, "a11_deadline_s": limit, "k_extreme": k_a11,
                 "frozen_deadline_s": frozen, "route_length_m": l_m, "extreme_uncapped": True, "k_source": "calm"}
        dl = {"rule": "a11_tiers5", "a11_lines": lines, "route_starts": False, "clock_offset_s": 0.0,
              "twin_deadline_s": limit}
        return {"level": 0, "component": "calm", "runtime_cap": cap, "deadline": dl}, limit

    def test_a11_reference(self):
        C = self.C
        self.assertIs(C.a11_reference("path_hazard", self.ref, REF.KEXT_TABLE_SHA256)[0], self.ref)
        bing, why = C.a11_reference("path_hazard", self.ref, BING_SHA)
        self.assertIsNone(why)
        self.assertEqual(bing["table_sha256"], BING_SHA)
        self.assertEqual(bing["columns"]["calm"]["0"], 2.0)
        self.assertEqual(bing["u_top"], self.ref["u_top"])
        for task, sha in (("iceberg", BING_SHA), ("docking", BING_SHA), ("path_hazard", "0" * 64),
                          ("path_hazard", BING_SHA[:-1] + "0")):
            self.assertIsNone(C.a11_reference(task, self.ref, sha)[0], (task, sha))
        saved = dict(C.A11_KEXT_TABLES)
        try:                                                     # the file read must have the pinned sha
            C.A11_KEXT_TABLES[BING_SHA] = C.KEXT_TABLE_PATH
            self.assertIn("pinned", C.a11_reference("path_hazard", self.ref, BING_SHA)[1])
        finally:
            C.A11_KEXT_TABLES.clear()
            C.A11_KEXT_TABLES.update(saved)

    def test_referee_inputs(self):
        C = self.C
        ri = {"kext_table_sha256": C.KEXT_TABLE_SHA256, "u_top_mps": C.U_TOP_MPS["blueboat_v2"], "dwell_s": 0.0,
              "runtime_margin": C.RUNTIME_MARGIN}
        head = lambda a11: {"vessel": "blueboat_v2", "referee_inputs": dict(ri, a11_kext_table_sha256=a11)}  # noqa
        self.assertTrue(C._referee_inputs_ok(head(C.KEXT_TABLE_SHA256), "path_hazard", "a11_tiers5"))
        self.assertTrue(C._referee_inputs_ok(head(BING_SHA), "path_hazard", "a11_tiers5"))
        self.assertFalse(C._referee_inputs_ok(head(BING_SHA), "iceberg", "a11_tiers5"))
        self.assertFalse(C._referee_inputs_ok(head("0" * 64), "path_hazard", "a11_tiers5"))
        bad = {"vessel": "blueboat_v2", "referee_inputs": dict(ri, kext_table_sha256=BING_SHA,
                                                               a11_kext_table_sha256=BING_SHA)}
        self.assertFalse(C._referee_inputs_ok(bad, "path_hazard", "a11_tiers5"))   # the env referee stays v1

    def test_expected_deadline(self):
        C = self.C
        bing = C.a11_reference("path_hazard", self.ref, BING_SHA)[0]
        x, limit = self.episode(2.0)
        got, why = C.expected_deadline(x, "a11_tiers5", DT, self.ref, task="path_hazard", a11_ref=bing)
        self.assertIsNone(why)
        self.assertAlmostEqual(got, limit, places=9)
        # the same 丙 episode judged on v1 (the old checker) is refused; a v1 episode still passes without a11_ref
        self.assertIsNone(C.expected_deadline(x, "a11_tiers5", DT, self.ref, task="path_hazard")[0])
        x1, limit1 = self.episode(float(self.ref["columns"]["calm"]["0"]))
        self.assertAlmostEqual(C.expected_deadline(x1, "a11_tiers5", DT, self.ref, task="path_hazard")[0], limit1,
                               places=9)
        self.assertIsNone(C.expected_deadline(x1, "a11_tiers5", DT, self.ref, task="path_hazard", a11_ref=bing)[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
