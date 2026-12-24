"""42r6 (史进 12-05, 'the door pit'; 总管 12-05 approved success scores 40 / 15 unchanged): CPU tests of dock_r1_params
e_depth_pow (E_brake x wc ** p, wc = C's mouth ramp) and e_stop_full zero (E_stop full only at v = 0). Defaults
(e_depth_pow 0, e_stop_full tol) = 42r5 bit for bit.

Scripted episodes on the harness of test_dock_r5_20261205.py.
Run: python -B tasks/docking/tests_journal/test_dock_r6_20261205.py   (CPU, 1 thread)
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
import test_dock_r5_20261205 as R5  # noqa: E402  (installs the stubs)
import torch  # noqa: E402

R4, T = R5.R4, R5.T
R1 = T.R1
P5 = R5.P5
P6 = dict(P5, e_brake_w=10.0, e_stop_w=8.0, e_depth_pow=2.0, e_stop_full="zero")


def watch6(a, i):
    x = R5.watch5(a, i)
    x["C"] = float(a.r1.parts["C"][i])
    return x


def plan_stop_at(x_local):
    """formal start -> 2 m outside the mouth at 4 s -> berth-frame x_local on the axis at 7 s, then held."""
    return T.plan_legs(lambda inf: [(T.O_(inf) - 2.0, 0.0), (x_local(inf), 0.0)], lambda inf: [4.0, 7.0])


class Params(unittest.TestCase):
    def test_defaults_and_refusals(self):
        p = R1.check_params(None)
        self.assertEqual((p["e_depth_pow"], p["e_stop_full"]), (0.0, "tol"))
        q = R1.check_params(P6)
        self.assertEqual((q["e_brake_w"], q["e_stop_w"], q["e_depth_pow"], q["e_stop_full"], q["s_std"], q["s_ext"]),
                         (10.0, 8.0, 2.0, "zero", 40.0, 15.0))
        for bad in ("gate=r2,e_mode=brake,e_depth_pow=-1",
                    "gate=r2,e_mode=brake,c_from=circle,e_depth_pow=2",
                    "gate=r2,c_from=mouth,e_depth_pow=2",
                    "e_stop_full=zero",
                    "gate=r2,e_mode=brake,e_stop_full=half"):
            with self.assertRaises(R1.R1Error, msg=bad):
                R1.check_params(bad)


class Episodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = [T.plan_arrive(lambda inf: 8.0),                          # 0 success
                     plan_stop_at(lambda inf: T.O_(inf) + 1.0),               # 1 stops 1 m past the mouth (the door pit)
                     T.plan_arrive_then_ram(8.0, 10.0, 0.3),                  # 2 creeps into the back wall at 0.3
                     R4.plan_arrive_then_spin(8.0, 8.5),                      # 3 spins on the spot
                     T.H.plan_stay()]                                         # 4 never moves
        cls.r5 = R4.run(P5, cls.plans)
        cls.r5x = R4.run(dict(P5, e_depth_pow=0.0, e_stop_full="tol"), cls.plans)
        cls.r6 = R4.run(P6, cls.plans, watch=watch6)

    def test_r5_bit_for_bit(self):
        _, f5, w5, _ = self.r5
        _, fx, wx, _ = self.r5x
        for i in range(len(self.plans)):
            self.assertEqual(w5[i], wx[i], i)
            self.assertEqual(f5[i]["tier"], fx[i]["tier"], i)

    def test_parts_follow_the_formula(self):
        _, first, _, seen = self.r6
        n = 0
        for i in range(len(self.plans)):
            for x in seen[i][:-1]:            # the last sample is read after the auto-reset of the done row
                self.assertAlmostEqual(x["E"], x["Eb"] + x["Es"], places=9)
                if not x["ok"]:
                    self.assertEqual((x["Eb"], x["Es"]), (0.0, 0.0))
                    continue
                wc = x["C"] / 10.0
                va = float(R1.v_allow(torch.tensor(x["d"], dtype=torch.float64)))
                want = 10.0 * wc ** 2 * min(1.0, max(0.0, 1.0 - max(0.0, x["v"] - va)))
                self.assertAlmostEqual(x["Eb"], want, places=6)
                if x["d"] > 2.5:
                    self.assertEqual(x["Es"], 0.0)
                elif abs(x["yr"]) < 0.05:     # yaw-rate factor 1
                    self.assertAlmostEqual(x["Es"], 8.0 * min(1.0, max(0.0, (0.6 - x["v"]) / 0.6)), places=6)
                n += 1
        self.assertGreater(n, 500)

    def test_success(self):
        _, first, w, seen = self.r6
        f = first[0]
        self.assertEqual(f["tier"], "on_time")
        r = f["dock_r1"]
        self.assertAlmostEqual(r["E_brake_end"], 10.0, places=6)
        self.assertGreater(r["E_stop_end"], 7.5)
        self.assertAlmostEqual(r["params"]["s_std"], 40.0)
        env, _, _, _ = self.r6
        self.assertAlmostEqual(env._a11.r1.f_max, 78.0)
        _, f5, w5, _ = self.r5
        print("\n  success return 42r5 %.3f 42r6 %.3f (F max 70 -> 78)" % (sum(w5[0]), sum(w[0])))
        self.assertGreater(sum(w[0]), sum(w5[0]))

    def test_door_stop_gets_little_brake(self):
        _, first, _, seen = self.r6
        late = [x for x in seen[1][600:-1] if x["ok"] and x["v"] < 0.05]
        self.assertTrue(late)
        for x in late:
            self.assertLess(x["Eb"], 1.0)          # 10 x (1 / 4.5)^2 ~ 0.49 one metre past the mouth (42r5: 7)
            self.assertEqual(x["Es"], 0.0)
        print("\n  door stop 1 m: d %.2f C %.3f E_brake %.3f" % (late[-1]["d"], late[-1]["C"], late[-1]["Eb"]))

    def test_crash_keep_bounded_by_weighted_brake(self):
        _, first, _, seen = self.r6
        r = first[2]["dock_r1"]
        self.assertEqual(first[2]["tier"], "dangerous")
        last, prev = seen[2][-2], seen[2][-3]
        vc = max(last["v"], prev["v"])
        keep = min(last["Eb"], prev["Eb"], 3.5 * min(1.0, max(0.0, 1.0 - vc / 2.5)))
        self.assertAlmostEqual(r["crash_keep"], keep, places=9)

    def test_spin_keeps_brake_not_stop(self):
        _, first, _, seen = self.r6
        late = [x for x in seen[3][700:-1] if abs(x["yr"]) > 1.0]
        self.assertTrue(late)
        self.assertTrue(all(x["Es"] < 1e-9 for x in late))

    def test_never_moved(self):
        _, first, _, _ = self.r6
        r = first[4]["dock_r1"]
        self.assertEqual((r["E_brake_end"], r["E_stop_end"], r["crash_keep"]), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
