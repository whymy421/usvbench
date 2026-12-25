"""42r6 third version (史进 12-05: v_allow falls from the mouth, depth power 1.5, E_stop from 3.5 m): CPU tests of
dock_r1_params e_vallow r6 (V_ALLOW_KNOTS_R6), e_stop_out (E_stop weight linear from R + e_stop_out to R) and
e_stop_band (GPT r2: the referee tolerance kept outside the circle and in its outer band, falling to 0 at R - band). Defaults
(e_vallow r5, e_stop_out 0) = 69370d2 bit for bit.

Run: python -B tasks/docking/tests_journal/test_dock_r6c_20261205.py   (CPU, 1 thread)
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
import test_dock_r6_20261205 as R6  # noqa: E402  (installs the stubs)
import torch  # noqa: E402

R5, R4, T = R6.R5, R6.R4, R6.T
R1 = T.R1
P6 = R6.P6
P6C = dict(P6, e_vallow="r6", e_depth_pow=1.5, e_stop_out=1.0, e_stop_band=0.5, e_stop_radial="on")


def watch6c(a, i):
    x = R6.watch6(a, i)
    r1 = a.r1
    com = r1.h._com()[i].to(torch.float64); c = r1.h.berth_centre[i].to(torch.float64)
    dd = float(torch.linalg.vector_norm(com - c))
    u = (c - com) / max(dd, 1e-6)
    vv = a.env.robot.data.root_com_vel_w[i, :2].to(torch.float64)
    x.update({"vx": float(vv[0]), "vy": float(vv[1]), "ux": float(u[0]), "uy": float(u[1]),
              "v_in": float((vv * u).sum()), "v_pen": float(getattr(r1, "v_pen", torch.zeros(i + 1))[i])})
    return x


class Params(unittest.TestCase):
    def test_defaults_and_refusals(self):
        p = R1.check_params(None)
        self.assertEqual((p["e_vallow"], p["e_stop_out"]), ("r5", 0.0))
        q = R1.check_params(P6C)
        self.assertEqual((q["e_vallow"], q["e_stop_out"], q["e_depth_pow"], q["e_stop_band"], q["e_stop_radial"]),
                         ("r6", 1.0, 1.5, 0.5, "on"))
        for bad in ("e_vallow=r6", "e_stop_out=1", "gate=r2,e_mode=brake,e_stop_out=-1", "gate=r2,e_mode=brake,e_vallow=r7",
                    "gate=r2,e_mode=brake,e_stop_band=0.5", "gate=r2,e_mode=brake,e_stop_full=zero,e_stop_band=-1",
                    "gate=r2,e_mode=brake,e_stop_full=zero,e_stop_radial=on", "gate=r2,e_mode=brake,e_stop_radial=maybe",
                    "gate=r2,e_mode=brake,e_stop_full=zero,e_stop_band=1.5"):
            with self.assertRaises(R1.R1Error, msg=bad):
                R1.check_params(bad)

    def test_v_allow_r6_knots(self):
        d = torch.tensor([0.0, 0.6, 1.0, 1.75, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 20.0], dtype=torch.float64)
        want = [0.3, 0.3, 0.5, 1.15, 1.7, 2.0, 2.3, 2.5, 2.9, 2.95, 3.0, 3.0]
        for x, w in zip(R1.v_allow(d, R1.V_ALLOW_KNOTS_R6).tolist(), want):
            self.assertAlmostEqual(x, w, places=12)
        self.assertEqual(R1.v_allow(d).tolist(), R1.v_allow(d, R1.V_ALLOW_KNOTS).tolist())


class Episodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = [T.plan_arrive(lambda inf: 8.0),                                  # 0 success
                     R6.plan_stop_at(lambda inf: T.O_(inf) + 1.0),                    # 1 door stop 1 m
                     R6.plan_stop_at(lambda inf: -3.0),                               # 2 stops 0.5 m outside the circle
                     T.plan_arrive_then_ram(8.0, 10.0, 0.3),                          # 3 creeps into the back wall
                     T.H.plan_stay(),                                                 # 4 never moves
                     T.plan_legs(lambda inf: [(T.O_(inf) - 2.0, 0.8), (-3.0, 0.8), (-2.2, 0.8)],  # 5 parallel to the axis
                                 lambda inf: [4.0, 7.0, 10.0])]                       # 0.8 m off it (GPT r4 (6): 2-D v_pen)
        cls.r6 = R4.run(P6, cls.plans)
        cls.r6x = R4.run(dict(P6, e_vallow="r5", e_stop_out=0.0, e_stop_band=0.0, e_stop_radial="off"), cls.plans)
        cls.r6c = R4.run(P6C, cls.plans, watch=watch6c)

    def test_69370d2_bit_for_bit(self):
        _, f6, w6, _ = self.r6
        _, fx, wx, _ = self.r6x
        for i in range(len(self.plans)):
            self.assertEqual(w6[i], wx[i], i)
            self.assertEqual(f6[i]["tier"], fx[i]["tier"], i)

    def test_parts_follow_the_formula(self):
        _, first, _, seen = self.r6c
        n = 0
        for i in range(len(self.plans)):
            for x in seen[i][:-1]:
                self.assertAlmostEqual(x["E"], x["Eb"] + x["Es"], places=9)
                if not x["ok"]:
                    self.assertEqual((x["Eb"], x["Es"]), (0.0, 0.0))
                    continue
                wc = x["C"] / 10.0
                va = float(R1.v_allow(torch.tensor(x["d"], dtype=torch.float64), R1.V_ALLOW_KNOTS_R6))
                self.assertAlmostEqual(x["Eb"], 10.0 * wc ** 1.5 * min(1.0, max(0.0, 1.0 - max(0.0, x["v"] - va))), places=6)
                ws = 1.0 if x["d"] <= 2.5 else min(1.0, max(0.0, 3.5 - x["d"]))
                if ws == 0.0:
                    self.assertEqual(x["Es"], 0.0)
                elif abs(x["yr"]) < 0.05:
                    tol = 0.3 * min(1.0, max(0.0, (x["d"] - 2.0) / 0.5))       # referee v_tol 0.3, band 0.5 m
                    exc = min(max(0.0, x["v_in"]), tol)
                    vpen = ((x["vx"] - exc * x["ux"]) ** 2 + (x["vy"] - exc * x["uy"]) ** 2) ** 0.5
                    self.assertAlmostEqual(x["v_pen"], vpen, places=9)
                    if tol == 0.0:
                        self.assertAlmostEqual(vpen, x["v"], places=9)
                    self.assertAlmostEqual(x["Es"], 8.0 * ws * min(1.0, max(0.0, (0.6 - vpen) / 0.6)), places=6)
                n += 1
        self.assertGreater(n, 500)
        # GPT r4 (6): the off-axis row has ticks with BOTH an inward and a sideways component inside the band
        mixed = [x for x in seen[5][:-1] if x["ok"] and 2.0 < x["d"] <= 3.5 and x["v_in"] > 0.02
                 and abs((x["vx"] ** 2 + x["vy"] ** 2) - x["v_in"] ** 2) > 0.02 ** 2]
        self.assertTrue(mixed, "no 2-D sample in the band")

    def test_stop_outside_circle_gets_part_of_stop(self):
        _, first, _, seen = self.r6c
        late = [x for x in seen[2][600:-1] if x["ok"] and x["v"] < 0.02 and abs(x["yr"]) < 0.05]
        self.assertTrue(late)
        x = late[-1]
        self.assertGreater(x["d"], 2.5)
        self.assertAlmostEqual(x["Es"], 8.0 * (3.5 - x["d"]) * min(1.0, (0.6 - x["v_pen"]) / 0.6), places=5)
        print("\n  stop at d %.2f: E_stop %.3f E_brake %.3f" % (x["d"], x["Es"], x["Eb"]))

    def test_door_stop_light(self):
        _, first, _, seen = self.r6c
        late = [x for x in seen[1][600:-1] if x["ok"] and x["v"] < 0.05]
        self.assertTrue(late)
        self.assertTrue(all(x["Eb"] < 1.2 and x["Es"] == 0.0 for x in late))
        print("\n  door stop 1 m: E_brake %.3f (10 x 0.222^1.5 = 1.048)" % late[-1]["Eb"])

    def test_success_and_never_moved(self):
        _, first, _, _ = self.r6c
        self.assertEqual(first[0]["tier"], "on_time")
        self.assertAlmostEqual(first[0]["dock_r1"]["E_brake_end"], 10.0, places=6)
        r = first[4]["dock_r1"]
        self.assertEqual((r["E_brake_end"], r["E_stop_end"], r["crash_keep"]), (0.0, 0.0, 0.0))


class RadialPen(unittest.TestCase):
    """the v_pen formula on hand-made velocities (no episode): inward up to tol excused, sideways / outward in full,
    tol 0 -> |v| whatever the direction, the centre (d -> 0) finite"""
    def pen(self, vx, vy, comx, comy, tol):
        com = torch.tensor([[comx, comy]], dtype=torch.float64); c = torch.zeros(1, 2, dtype=torch.float64)
        d = torch.linalg.vector_norm(com - c, dim=-1)
        u = (c - com) / d.clamp_min(1e-6).unsqueeze(-1)
        vxy = torch.tensor([[vx, vy]], dtype=torch.float64)
        v_in = (vxy * u).sum(-1).clamp_min(0.0)
        exc = torch.minimum(v_in, torch.tensor([tol], dtype=torch.float64))
        return float(torch.linalg.vector_norm(vxy - exc.unsqueeze(-1) * u, dim=-1))

    def test_cases(self):
        self.assertAlmostEqual(self.pen(0.25, 0.0, -2.6, 0.0, 0.3), 0.0, places=12)     # inward 0.25 excused
        self.assertAlmostEqual(self.pen(0.5, 0.0, -2.6, 0.0, 0.3), 0.2, places=12)      # inward 0.5: 0.2 counts
        self.assertAlmostEqual(self.pen(-0.25, 0.0, -2.6, 0.0, 0.3), 0.25, places=12)   # outward: full
        self.assertAlmostEqual(self.pen(0.0, 0.25, -2.6, 0.0, 0.3), 0.25, places=12)    # sideways: full
        self.assertAlmostEqual(self.pen(0.2, 0.2, -2.6, 0.0, 0.3), 0.2, places=12)      # 45 deg: inward part excused
        for vx, vy in ((0.3, 0.0), (0.0, 0.3), (0.2, -0.1)):
            self.assertAlmostEqual(self.pen(vx, vy, 0.0, 0.0, 0.0), (vx * vx + vy * vy) ** 0.5, places=12)  # centre
            self.assertAlmostEqual(self.pen(vx, vy, -1e-9, 0.0, 0.0), (vx * vx + vy * vy) ** 0.5, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
