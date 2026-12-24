"""42r7 (史进 12-06 'on time'; 总管 12-06 reading B): CPU tests of dock_r1_params v_w (V's pay per approach part) and
s_late0 (a step at the standard line: on time s_std, late s_late0 just past the line, linear to s_ext at the extreme).
Defaults (v_w 5, s_late0 -1 = off) = 42r6n bit for bit.

Scripted episodes on the harness of test_dock_r5_20261205.py (via test_dock_r6c_20261205.py's 42r6n parameters).
Run: python -B tasks/docking/tests_journal/test_dock_r7_20261206.py   (CPU, 1 thread)
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_dock_r6c_20261205 as R6C  # noqa: E402  (installs the stubs)
import torch  # noqa: E402

R5 = R6C.R5
R4, T = R5.R4, R5.T
R1 = T.R1
P6N = R6C.P6C                                            # 42r6n as run
P7 = dict(P6N, v_w=10.0, s_late0=25.0)                   # 42r7 (reading B: 40 | 25 -> 15)


class Params(unittest.TestCase):
    def test_defaults_and_refusals(self):
        p = R1.check_params(None)
        self.assertEqual((p["v_w"], p["v_w3"], p["v3_gate"], p["s_late0"]), (5.0, -1.0, "com", -1.0))
        for bad in ("v_w3=-2", "v_w3=-0.5", "v3_gate=legal"):
            with self.assertRaises(R1.R1Error, msg=bad):
                R1.check_params(bad)
        q = R1.check_params(P7)
        self.assertEqual((q["v_w"], q["s_late0"], q["s_std"], q["s_ext"]), (10.0, 25.0, 40.0, 15.0))
        for bad in ("v_w=-1", "s_std=40,s_ext=15,s_late0=41", "s_std=40,s_ext=15,s_late0=14", "s_late0=nan"):
            with self.assertRaises(R1.R1Error, msg=bad):
                R1.check_params(bad)
        R1.check_params("s_std=40,s_ext=15,s_late0=15")      # the ends are allowed
        R1.check_params("s_std=40,s_ext=15,s_late0=40")


class Score(unittest.TestCase):
    def test_off_is_the_old_formula(self):
        for t in (10.0, 14.5, 14.5 + 1e-12, 15.0, 18.0, 21.5, 30.0):
            old = 40.0 if t <= 14.5 else 40.0 - 25.0 * min(1.0, (t - 14.5) / 7.0)
            self.assertEqual(R1.success_score(t, 14.5, 21.5, 40.0, 15.0), old)
            self.assertEqual(R1.success_score(t, 14.5, 21.5, 40.0, 15.0, -1.0, on_time=False), old)
            self.assertEqual(R1.success_score(t, 14.5, 21.5, 40.0, 15.0, None, on_time=True), old)

    def test_step(self):
        s = lambda t, **k: R1.success_score(t, 14.5, 21.5, 40.0, 15.0, 25.0, **k)
        self.assertEqual(s(10.0), 40.0)
        self.assertEqual(s(14.5), 40.0)
        self.assertEqual(s(14.5 + 1e-10), 40.0)               # the referee's own tolerance (t <= standard + 1e-9)
        self.assertAlmostEqual(s(14.5 + 1e-6), 25.0, places=5)
        self.assertAlmostEqual(s(18.0), 25.0 - 10.0 * 0.5, places=12)
        self.assertEqual(s(21.5), 15.0)
        self.assertEqual(s(30.0), 15.0)
        self.assertEqual(s(16.0, on_time=True), 40.0)         # the referee's verdict wins when given
        self.assertEqual(s(14.0, on_time=False), 25.0)

    def test_steep_slope(self):
        s = lambda t, w, **k: R1.success_score(t, 14.5, 21.5, 40.0, 15.0, 25.0, ramp_s=w, **k)
        self.assertEqual(s(14.5, 1.5), 40.0)
        self.assertAlmostEqual(s(14.5 + 0.75, 1.5), 32.5, places=12)
        self.assertAlmostEqual(s(16.0, 1.5), 25.0, places=12)
        self.assertAlmostEqual(s(16.0 + 2.75, 1.5), 20.0, places=12)   # half of the remaining 5.5 s
        self.assertEqual(s(21.5, 1.5), 15.0)
        self.assertEqual(s(30.0, 2.0), 15.0)
        self.assertAlmostEqual(s(14.5 + 1e-6, 2.0), 40.0 - 7.5e-6, places=9)   # continuous at the line
        self.assertEqual(s(16.0, 0.0), R1.success_score(16.0, 14.5, 21.5, 40.0, 15.0, 25.0))   # 0 = the step
        with self.assertRaises(R1.R1Error):
            R1.check_params("s_late_ramp_s=1.5")                        # needs s_late0 on
        with self.assertRaises(R1.R1Error):
            R1.check_params("s_std=40,s_ext=15,s_late0=25,s_late_ramp_s=-1")
        self.assertEqual(R1.check_params(None)["s_late_ramp_s"], 0.0)

    def test_small_step_then_slope(self):
        s = lambda t, top, **k: R1.success_score(t, 14.5, 21.5, 40.0, 15.0, 25.0, ramp_s=1.5, late_top=top, **k)
        self.assertEqual(s(14.5, 32.0), 40.0)                               # on time
        self.assertAlmostEqual(s(14.5 + 1e-6, 32.0), 32.0, places=4)        # the step
        self.assertAlmostEqual(s(14.5 + 0.75, 32.0), 28.5, places=12)
        self.assertAlmostEqual(s(16.0, 32.0), 25.0, places=12)
        self.assertEqual(s(21.5, 32.0), 15.0)
        for t in (14.6, 15.0, 16.0, 18.0):                                  # -1 = the pure slope
            self.assertEqual(s(t, -1.0), R1.success_score(t, 14.5, 21.5, 40.0, 15.0, 25.0, ramp_s=1.5))
        self.assertEqual(R1.check_params(None)["s_late_top"], -1.0)
        R1.check_params("s_std=40,s_ext=15,s_late0=25,s_late_ramp_s=1.5,s_late_top=32")
        for bad in ("s_std=40,s_ext=15,s_late0=25,s_late_top=32",                       # needs a ramp
                    "s_std=40,s_ext=15,s_late0=25,s_late_ramp_s=1.5,s_late_top=24",
                    "s_std=40,s_ext=15,s_late0=25,s_late_ramp_s=1.5,s_late_top=41"):
            with self.assertRaises(R1.R1Error, msg=bad):
                R1.check_params(bad)


def first_v(o):
    return [float(x) for x in o["dock_r1"]["V_paid"]]


class Episodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = [T.plan_arrive(lambda inf: 8.0),                          # 0 success
                     T.plan_arrive(lambda inf: 12.0),                         # 1 success, late (12 s + 5 s hold)
                     R6C.plan_stop_at(lambda inf: T.O_(inf) + 1.0) if hasattr(R6C, "plan_stop_at") else
                     R5.R4.plan_arrive_then_spin(8.0, 8.5),                   # 2 stops past the mouth / spins
                     T.plan_arrive_then_ram(8.0, 10.0, 0.3),                  # 3 creeps into the back wall (crash)
                     T.H.plan_stay()]                                         # 4 never moves
        cls.r6 = R4.run(P6N, cls.plans)
        cls.r6x = R4.run(dict(P6N, v_w=5.0, s_late0=-1.0), cls.plans)
        cls.r7 = R4.run(P7, cls.plans)
        cls.r7v = R4.run(dict(P6N, v_w=10.0), cls.plans)
        cls.r7s = R4.run(dict(P6N, v_w=10.0, v_w3=5.0), cls.plans)            # 总管 12-06: 10 / 10 / 5
        cls.r7g = R4.run(dict(P6N, v_w=10.0, v_w3=5.0, v3_gate="referee"), cls.plans)

    def test_part3_own_weight(self):
        _, f6, _, _ = self.r6
        _, fs, _, _ = self.r7s
        for i in range(len(self.plans)):
            v6, vs = first_v(f6[i]), first_v(fs[i])
            for k, (a, b) in enumerate(zip(v6, vs)):
                self.assertAlmostEqual(b, (1.0 if k == 2 else 2.0) * a, places=9, msg=(i, k))

    def test_referee_gate(self):
        _, fs, ws, _ = self.r7s
        _, fg, wg, _ = self.r7g
        for i in range(len(self.plans)):
            self.assertEqual(fs[i]["tier"], fg[i]["tier"], i)
            vs, vg = first_v(fs[i]), first_v(fg[i])
            self.assertEqual(vs[:2], vg[:2], i)                       # parts 1-2 untouched
            if fg[i]["dock_r1"]["referee_entered"] or vs[2] > 0:
                # a legal entry pays part 3 at most what the COM crossing paid (the latch comes at or after it)
                self.assertLessEqual(vg[2], vs[2] + 1e-9, i)
            if not fg[i]["dock_r1"]["referee_entered"]:
                self.assertEqual(vg[2], 0.0, i)
        # rows with a legal entry well before any danger: part 3 still paid
        self.assertGreater(first_v(fg[0])[2], 0.0)

    def test_defaults_bit_for_bit(self):
        _, f6, w6, _ = self.r6
        _, fx, wx, _ = self.r6x
        for i in range(len(self.plans)):
            self.assertEqual(w6[i], wx[i], i)
            self.assertEqual(f6[i]["tier"], fx[i]["tier"], i)

    def test_v_doubles_and_only_v_moves(self):
        _, f6, w6, _ = self.r6
        _, fv, wv, _ = self.r7v
        for i in range(len(self.plans)):
            self.assertEqual(f6[i]["tier"], fv[i]["tier"], i)
            v6, vv = first_v(f6[i]), first_v(fv[i])
            for a, b in zip(v6, vv):
                self.assertAlmostEqual(b, 2.0 * a, places=9, msg=i)
            self.assertEqual(len(w6[i]), len(wv[i]), i)
            diff = [b - a for a, b in zip(w6[i], wv[i])]
            moved = [k for k, x in enumerate(diff) if abs(x) > 1e-12]
            # only the V pay ticks move, and by the V pay itself (the reward scale k is the same on every tick)
            self.assertLessEqual(len(moved), 3, i)
            if sum(v6) > 0:
                k = sum(diff) / sum(v6)
                self.assertAlmostEqual(k, 1.0, places=5)          # V is paid unscaled
                for t in moved:                                   # rewards come back as float32: 1e-5 relative
                    self.assertTrue(any(abs(diff[t] - a) < 1e-5 * max(1.0, a) for a in v6 if a > 0), (i, t, diff[t]))

    def test_step_moves_only_late_successes(self):
        _, fv, wv, _ = self.r7v
        _, f7, w7, _ = self.r7
        late = 0
        for i in range(len(self.plans)):
            self.assertEqual(fv[i]["tier"], f7[i]["tier"], i)
            diff = [b - a for a, b in zip(wv[i], w7[i])]
            moved = [k for k, x in enumerate(diff) if abs(x) > 1e-12]
            if f7[i]["tier"] == "late":
                late += 1
                self.assertEqual(moved, [len(diff) - 1], i)   # the settle tick only
                # the settle-tick change is exactly the terminal value's change (out['value'] = terminal_value)
                self.assertAlmostEqual(diff[-1], f7[i]["value"] - fv[i]["value"], delta=1e-4, msg=i)
                self.assertTrue(15.0 <= f7[i]["value"] <= 25.0, (i, f7[i]["value"]))
                self.assertTrue(fv[i]["value"] - f7[i]["value"] > 9.9, i)   # the 15 step less the slope so far
            else:
                self.assertEqual(moved, [], i)
                if f7[i]["tier"] == "on_time":
                    self.assertEqual((f7[i]["value"], fv[i]["value"]), (40.0, 40.0), i)
        self.assertGreaterEqual(late, 1)
        self.tiers = [f["tier"] for f in f7]
        print("tiers", self.tiers, "late rows", late)


if __name__ == "__main__":
    unittest.main(verbosity=2)
