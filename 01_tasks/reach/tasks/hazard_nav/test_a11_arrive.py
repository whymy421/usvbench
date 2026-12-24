"""rw_arrive (A11 v20, reach; tasks/_shared/ppo_vnext_a11.py ARRIVE_RULE): CPU tests on the stage-1 harness (the REAL
HazardNavEnv on the CPU stub, scripted motion = plumbing, not physics).

Tested: the switch tables and refusals; the pinned v2 table; arrive_value at and between the anchors; on reach, an
arrival scripted at chosen times gets the arrival value of its own time (65 / 65..60 / 60..50 / 10 after the v2 extreme),
a row that never arrives the safe failure -15, and the summary counts the bands; with the switch off the old tiers5
values stay.
Run: python -B tasks/hazard_nav/test_a11_arrive.py   (CPU, 1 thread)
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a11_curriculum_t17 as C17  # noqa: E402
import torch  # noqa: E402

S, FAM, T, A11T, A, M, DT = C17.S, C17.FAM, C17.T, C17.A11T, C17.A, C17.M, C17.DT
ON = {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", "rw_progress_clawback": "off", "rw_arrive": "on",
      A.PROGRESS_GAMMA_FIELD: 0.9995}
OFF = dict(ON, rw_arrive="off")
SMOOTH = dict(ON, rw_arrive="smooth")


def arrive_at(times, i):
    """Stay at the start, then (from times[i] on; None: never) sit on the goal."""
    def f(t, start, sc):
        if times[i] is not None and t >= times[i] - 1e-9:
            return float(sc.goal_xy[0]), float(sc.goal_xy[1]), start[2], 0.0, 0.0
        return start[0], start[1], start[2], 0.0, 0.0
    return f


def run(attrs, fractions):
    """One reach env, one row per entry of ``fractions``: ('direct' | 'standard' | 'v2' | 'v1', share) places the
    arrival at that line x share (None: never arrives). Returns (env, outcomes)."""
    n = len(fractions)
    env = C17.make_env("reach", attrs, n=n)
    times = [None] * n
    C17.StartAwareScript(env, [arrive_at(times, i) for i in range(n)])
    env.reset()
    a11 = env._a11
    for i, spec in enumerate(fractions):
        if spec is None:
            continue
        name, share = spec
        if name == "v1":
            line = float(a11.lines[i]["extreme_time_s"])
        elif a11.arrive_on:
            line = a11.arrive_lines[i]["%s_s" % ("extreme_v2" if name == "v2" else name)]
        else:
            line = {"direct": float(a11.direct[i]), "standard": float(a11.standard[i])}[name]
        times[i] = line * share
    outcomes = [None] * n
    for _ in range(int(60.0 / DT)):
        _, _, te, tr, _ = env.step(torch.zeros(n, 2))
        for i in (te | tr).nonzero().flatten().tolist():
            if outcomes[i] is None:
                outcomes[i] = dict(a11.last_outcome[i])
        if all(o is not None for o in outcomes):
            break
    return env, outcomes


class Tables(unittest.TestCase):
    def test_tables_and_refusals(self):
        self.assertEqual(A.SWITCHES["rw_arrive"], ("off", "on", "smooth"))
        self.assertEqual(A11T.STAGE3_VALUES["rw_arrive"], ("off", "on", "smooth"))
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["rw_arrive"], "off")
        self.assertEqual(A.A11_VERSION, "a11-vnext-stage3-v21")
        base_s = list(C17.BASE)
        base_s[base_s.index("--a11-rw-progress-clawback") + 1] = "off"
        plan = C17.preflight(*base_s, "--a11-rw-arrive", "smooth", task="journal:reach")
        self.assertEqual(plan["a11"]["switches"]["rw_arrive"], "smooth")
        with self.assertRaises(Exception) as e:
            C17.preflight(*base_s, "--a11-rw-arrive", "smooth", task="journal:iceberg")
        self.assertIn("rw_arrive", str(e.exception))
        base = list(C17.BASE)
        base[base.index("--a11-rw-progress-clawback") + 1] = "off"
        plan = C17.preflight(*base, "--a11-rw-arrive", "on", task="journal:reach")
        self.assertEqual(plan["a11"]["switches"]["rw_arrive"], "on")
        for extra, task, why in ((C17.BASE + ["--a11-rw-arrive", "on"], "reach", "rw_progress_clawback"),
                                 (base + ["--a11-rw-arrive", "on"], "iceberg", "rw_arrive"),
                                 (base + ["--a11-rw-arrive", "on", "--a11-rw-progress-amp", "old"], "reach",
                                  "rw_progress_amp")):
            with self.assertRaises(Exception) as e:
                C17.preflight(*extra, task="journal:" + task)
            self.assertIn(why, str(e.exception))

    def test_pinned_v2_table(self):
        raw = Path(A.ARRIVE_TABLE_FILE).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), A.ARRIVE_TABLE_SHA256)
        table = A.referee.load_table(A.ARRIVE_TABLE_FILE, expected_sha256=A.ARRIVE_TABLE_SHA256)
        v1 = A.referee.load_table()
        self.assertEqual(table["k_extreme"]["calm"]["0"], 1.6)
        self.assertEqual(table["k_standard"], 1.5)
        # episode length = max(v1, v2) = the v1 extreme: v1 >= v2 in every D0-D2 class (both tables)
        for col, cells in table["k_extreme"].items():
            for dose, k in cells.items():
                if int(dose) <= 2:
                    self.assertGreaterEqual(float(v1["k_extreme"][col][dose]), float(k), (col, dose))

    def test_hard_constraint_1_new_form(self):
        """总管 12-10: every failure's total < every arrival's total, progress counted on both sides.
        Reach: worst arrival 20 + 10 = 30, best failure 20 - 15 = 5, margin 25."""
        self.assertEqual(A.arrive_constraint_margin(), 25.0)
        worst_arrival = 20.0 + min(A.ARRIVE_ANCHORS + (A.ARRIVE_AFTER_V2,))
        for failure in (A.ARRIVE_SAFE_FAILURE, A.TIERS5["abnormal_timeout"], -A.DANGEROUS_DEFAULT):
            for p in (0.0, 0.5, 1.0):                        # any failure progress, at most the full 20
                self.assertLess(20.0 * p + failure, worst_arrival)
        self.assertEqual(A.arrive_constraint_margin(dangerous=-25.0), -15.0)   # a 'dangerous' bonus would break it

    def test_arrive_value(self):
        f = lambda t: A.arrive_value(t, 10.0, 15.0, 16.0, DT)          # noqa: E731
        for t, v in ((5.0, 65.0), (10.0, 65.0), (12.5, 62.5), (15.0, 60.0), (15.5, 55.0), (16.0, 50.0),
                     (16.0 + DT / 2, 50.0), (16.0 + DT, 10.0), (30.0, 10.0)):
            self.assertAlmostEqual(f(t), v, msg=t)


    def test_arrive_value_smooth(self):
        """smooth: as 'on' up to the v2 line (no snap), then 50 -> 10 linear, 10 reached at v2 + (v1 - v2) / 2."""
        f = lambda t: A.arrive_value(t, 10.0, 15.0, 16.0, DT, extreme_s=24.0, smooth=True)   # noqa: E731
        for t, v in ((5.0, 65.0), (10.0, 65.0), (12.5, 62.5), (15.0, 60.0), (15.5, 55.0), (16.0, 50.0),
                     (17.0, 40.0), (18.0, 30.0), (19.0, 20.0), (20.0, 10.0), (23.9, 10.0), (24.0, 10.0)):
            self.assertAlmostEqual(f(t), v, msg=t)
        self.assertAlmostEqual(f(16.0 + DT / 2), 50.0 - 40.0 * (DT / 2) / 4.0)     # continuous: no snap to 50
        self.assertEqual(A.arrive_value(17.0, 10.0, 15.0, 16.0, DT, extreme_s=16.0, smooth=True), 10.0)
        with self.assertRaises(ValueError):
            A.arrive_value(17.0, 10.0, 15.0, 16.0, DT, smooth=True)
        # the step version ('on') is unchanged
        self.assertEqual(A.arrive_value(17.0, 10.0, 15.0, 16.0, DT), 10.0)
        # æ€»ç®¡ 12-11 (a): the lowest arrival value is still 10 > safe failure -15 > abnormal -25 > dangerous -60
        values = [f(t / 10.0) for t in range(0, 260)]
        self.assertEqual(min(values), A.ARRIVE_AFTER_V2)
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(values, values[1:])))   # never rises with time
        self.assertGreater(min(values), A.ARRIVE_SAFE_FAILURE)
        self.assertGreater(A.ARRIVE_SAFE_FAILURE, A.TIERS5["abnormal_timeout"])
        self.assertGreater(A.TIERS5["abnormal_timeout"], -A.DANGEROUS_DEFAULT)
        self.assertEqual(A.arrive_constraint_margin(), 25.0)


class Wiring(unittest.TestCase):
    def test_reach_values_smooth(self):
        rows = [("direct", 0.8), ("standard", 0.97), ("v2", 0.995), ("v2", 1.05), ("v1", 0.98), None]
        env, outs = run(SMOOTH, rows)
        for i, (spec, out) in enumerate(zip(rows, outs)):
            self.assertIsNotNone(out, i)
            line = out["arrive"]
            print("  smooth row %d %s: tier %s, t %s, value %.3f, band %s, lines %s" % (
                i, spec, out["tier"], out["time_to_success_s"], out["value"], line["band"],
                {k: round(v, 3) for k, v in line.items() if isinstance(v, float)}))
            if spec is None:
                self.assertEqual((out["tier"], out["value"], line["band"]), ("safe_failure", -15.0, None))
                continue
            self.assertAlmostEqual(line["extreme_s"], out["extreme_time_s"], places=9)
            want = A.arrive_value(out["time_to_success_s"], line["direct_s"], line["standard_s"],
                                  line["extreme_v2_s"], DT, extreme_s=line["extreme_s"], smooth=True)
            self.assertAlmostEqual(out["value"], want, places=9)
        self.assertEqual(outs[0]["value"], 65.0)
        self.assertTrue(10.0 < outs[3]["value"] < 50.0, outs[3])          # just past v2: on the slope, not 10
        self.assertEqual(outs[4]["value"], 10.0)                          # near the episode end: the floor
        self.assertEqual(env._a11.summary()["arrive"]["mode"], "smooth")

    def test_reach_values(self):
        rows = [("direct", 0.8), ("direct", 1.0), ("standard", 0.97), ("v2", 0.995), ("v2", 1.05), ("v1", 0.98),
                None]
        env, outs = run(ON, rows)
        a11 = env._a11
        for i, (spec, out) in enumerate(zip(rows, outs)):
            self.assertIsNotNone(out, i)
            line = out["arrive"]
            print("  row %d %s: tier %s, t %s, value %.3f, band %s, lines %s" % (
                i, spec, out["tier"], out["time_to_success_s"], out["value"], line["band"],
                {k: round(v, 3) for k, v in line.items() if isinstance(v, float)}))
            self.assertLess(line["direct_s"], line["standard_s"])
            self.assertLess(line["standard_s"], line["extreme_v2_s"])
            self.assertLessEqual(line["extreme_v2_s"], out["episode_deadline_s"] + 1e-9)
            self.assertLess(line["extreme_v2_s"], out["extreme_time_s"])          # v2 inside the v1 episode
            if spec is None:
                self.assertEqual((out["tier"], out["value"], line["band"]), ("safe_failure", -15.0, None))
                continue
            self.assertTrue(out["success"], out)
            want = A.arrive_value(out["time_to_success_s"], line["direct_s"], line["standard_s"],
                                  line["extreme_v2_s"], DT)
            self.assertAlmostEqual(out["value"], want, places=9)
        self.assertEqual(outs[0]["value"], 65.0)
        self.assertEqual(outs[0]["arrive"]["band"], "le_direct")
        self.assertTrue(60.0 < outs[2]["value"] < 65.0, outs[2])
        self.assertTrue(50.0 <= outs[3]["value"] < 60.0, outs[3])
        self.assertEqual(outs[4]["value"], 10.0)
        self.assertEqual(outs[5]["value"], 10.0)
        self.assertEqual(outs[5]["arrive"]["band"], "after_v2")
        summary = a11.summary()["arrive"]
        seen = {}
        for out in outs[:6]:
            seen[out["arrive"]["band"]] = seen.get(out["arrive"]["band"], 0) + 1
        for band, k in seen.items():                     # rows that ended early ran further episodes: at least
            self.assertGreaterEqual(summary["success_bands"][band], k, band)
        self.assertEqual(set(summary["success_bands"]), {"le_direct", "direct_standard", "standard_v2", "after_v2"})
        self.assertEqual(summary["table_v2_sha256"], A.ARRIVE_TABLE_SHA256)
        self.assertEqual(summary["anchors"], [65.0, 60.0, 50.0])

    def test_off_keeps_tiers5(self):
        env, outs = run(OFF, [("direct", 0.8), ("v1", 0.98), None])
        self.assertEqual([o["value"] for o in outs], [A.TIERS5["on_time"], A.TIERS5["late"], A.TIERS5["safe_failure"]])
        self.assertNotIn("arrive", outs[0])
        self.assertNotIn("arrive", env._a11.summary())


if __name__ == "__main__":
    unittest.main(verbosity=2)
