"""42r3n (史进 12-04: the decision's fallback 'C ramp from the mouth', dock_r1_params c_from=mouth): CPU tests.

The REAL reward code on the harness of test_dock_r1_20261203.py, the boat PLACED (tools_dock42r1/scan_outside_wall.py's
build / evaluate), the same way as test_dock_r2_20261204.py.

Run: python -B tasks/docking/tests_journal/test_dock_r3_20261204.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools_dock42r1"))
import scan_outside_wall as S  # noqa: E402  (installs the stubs through test_dock_r1_20261203)

R1 = S.T.R1
R_TOL = 2.5


class Params(unittest.TestCase):
    def test_choices(self):
        self.assertEqual(R1.check_params(None)["c_from"], "circle")
        self.assertEqual(R1.check_params("gate=r2,c_from=mouth")["c_from"], "mouth")
        with self.assertRaises(R1.R1Error):
            R1.check_params("c_from=mouth")                 # needs gate r2
        with self.assertRaises(R1.R1Error):
            R1.check_params("gate=r2,c_from=door")


class Placed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env2, cls.a2, cls.o2 = S.build(64, {"gate": "r2"})
        cls.env3, cls.a3, cls.o3 = S.build(64, {"gate": "r2", "c_from": "mouth"})
        cls.g = S.geometry(cls.env2, cls.a2, cls.o2)
        g3 = S.geometry(cls.env3, cls.a3, cls.o3)
        assert abs(g3["opening"] - cls.g["opening"]) < 1e-12

    def F(self, which, xl, yl, rel_deg=0.0, v=0.0, G=0, seg=1):
        env, a, o = (self.env2, self.a2, self.o2) if which == 2 else (self.env3, self.a3, self.o3)
        x, y = S.to_world(self.g, xl, yl)
        parts, _ = S.evaluate(env, a, o, [(x, y, self.g["heading"] + math.radians(rel_deg), v)], G, seg)[0]
        return parts

    def test_outside_and_not_entered_identical(self):
        # no legal entry (G 0) anywhere, or G 1 with the COM outside the berth rectangle: every part as 42r2
        pts = [(self.g["opening"] - 3.0, 0.0), (self.g["opening"] - 0.2, 0.3), (-3.0, 0.0), (0.0, 0.0),
               (2.25, 0.0), (0.0, 2.75), (-3.0, -2.75), (-6.0, 0.5)]
        for xl, yl in pts:
            for G in (0, 1):
                if G == 1 and self.g["opening"] <= xl <= 0.8 and abs(yl) <= self.g["half_width"]:
                    continue
                for rel, v in ((0.0, 0.0), (45.0, 1.0)):
                    p2, p3 = self.F(2, xl, yl, rel, v, G), self.F(3, xl, yl, rel, v, G)
                    for k in p2:
                        self.assertAlmostEqual(p2[k], p3[k], places=12, msg=(xl, yl, G, k))

    def test_inside_c_ramp(self):
        xm = self.g["opening"]
        d_m = abs(xm)
        xs = [xm + 0.05 + 0.25 * k for k in range(int((d_m - 0.05) / 0.25) + 1)]
        c3 = [self.F(3, x, 0.0, G=1)["C"] for x in xs]
        self.assertLess(c3[0], 0.12)                                        # 10 x 0.05 / 4.5 just past the mouth
        self.assertTrue(all(b >= c - 1e-12 for c, b in zip(c3, c3[1:])))   # never falls towards the centre
        for x, c in zip(xs, c3):
            want = 10.0 * min(1.0, max(0.0, (d_m - abs(x)) / (d_m - R_TOL)))
            self.assertAlmostEqual(c, want, places=5, msg=x)
        for x in xs:
            p2, p3 = self.F(2, x, 0.0, G=1), self.F(3, x, 0.0, G=1)
            self.assertGreaterEqual(p3["C"], p2["C"] - 1e-12)              # C never below 42r2
            for k in [k for k in p2 if k != "C"]:
                self.assertAlmostEqual(p2[k], p3[k], places=12, msg=(x, k))  # only C changes
        self.assertAlmostEqual(self.F(3, -R_TOL, 0.0, G=1)["C"], 10.0, places=5)
        self.assertAlmostEqual(self.F(3, 0.0, 0.0, G=1)["C"], 10.0, places=5)

    def test_inside_f_monotone_and_capped(self):
        xm = self.g["opening"]
        xs = [xm + 0.05 + 0.25 * k for k in range(28)]
        f = [sum(self.F(3, x, 0.0, G=1).values()) for x in xs]
        self.assertTrue(all(b >= c - 1e-9 for c, b in zip(f, f[1:])))
        self.assertAlmostEqual(sum(self.F(3, 0.0, 0.0, G=1).values()), 45.0, places=6)   # same top as 42r2 (H 0)

    def test_offset_inside(self):
        # off the axis inside the berth, C follows the distance to the centre
        p = self.F(3, -4.0, 1.0, G=1)
        d = math.hypot(4.0, 1.0)
        d_m = abs(self.g["opening"])
        self.assertAlmostEqual(p["C"], 10.0 * (d_m - d) / (d_m - R_TOL), places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
