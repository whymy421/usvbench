"""Task card T20261204-03 (D20261204-01 = docking 42r2, dock_r1_params gate=r2): CPU tests.

The REAL reward code on the harness of test_dock_r1_20261203.py, the boat PLACED (tools_dock42r1/scan_outside_wall.py's
build / evaluate). The bit-identity of gate=off with 297f512 and the V / circling identity of gate=r2 are checked on
whole replays by tools_dock42r1/replay_cases.py + compare_replays.py (run sheet line 9).

Run: python -B tasks/docking/tests_journal/test_dock_r2_20261204.py   (CPU, 1 thread)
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


class Params(unittest.TestCase):
    def test_gate_choices(self):
        self.assertEqual(R1.check_params(None)["gate"], "off")
        self.assertEqual(R1.check_params("gate=r2")["gate"], "r2")
        with self.assertRaises(R1.R1Error):
            R1.check_params("gate=on")
        self.assertIn("referee_entered", R1.ROW_COLUMNS)
        self.assertIn("sim_stop_s", R1.ROW_COLUMNS)


class Placed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env, cls.a, cls.o = S.build(64, {"gate": "r2"})
        cls.g = S.geometry(cls.env, cls.a, cls.o)

    def F(self, xl, yl, rel_deg=0.0, v=0.0, G=0, seg=1):
        x, y = S.to_world(self.g, xl, yl)
        parts, _ = S.evaluate(self.env, self.a, self.o, [(x, y, self.g["heading"] + math.radians(rel_deg), v)], G, seg)[0]
        return parts

    def test_reference_and_outside(self):
        ref = sum(self.F(self.g["opening"] - 2.0, 0.0).values())
        self.assertAlmostEqual(ref, 20.0 * (1.0 - 2.0 / self.g["L_mouth"]), places=6)     # the first-leg cap
        for xl, yl in ((2.25, 0.0), (0.0, 2.75), (-3.0, -2.75), (-6.0, 0.0), (-3.0, 0.5), (0.0, 0.0)):
            for seg in (1, 2):
                p = self.F(xl, yl, seg=seg)
                self.assertLessEqual(sum(p.values()), ref + 1e-9, (xl, yl, seg, p))   # G 0, past the mouth line
                self.assertEqual(p["B"] + p["C"] + p["D"] + p["E"], 0.0, (xl, yl, seg, p))

    def test_outside_with_entry_latched(self):
        # G 1 but the COM outside the berth rectangle (behind the back wall / beside a side wall): no B C D E
        for xl, yl in ((2.25, 0.0), (0.0, 2.75)):
            p = self.F(xl, yl, G=1)
            self.assertEqual(p["B"] + p["C"] + p["D"] + p["E"], 0.0)
            self.assertLessEqual(p["A"], 20.0 * (1.0 - 2.0 / self.g["L_mouth"]) + 1e-9)

    def test_inside_legal(self):
        p = self.F(0.0, 0.0, G=1)
        self.assertAlmostEqual(sum(p.values()), 45.0, places=6)                      # A B C D E full (H 0)
        q = self.F(-3.0, 0.0, G=1)
        self.assertEqual(q["A"], 20.0)
        self.assertGreater(q["C"], 0.0)

    def test_front_a_monotone_no_latch(self):
        xs = [self.g["opening"] - 12.0 + 0.25 * k for k in range(49)]                  # up to the mouth line
        for seg in (1, 2):
            a = [self.F(x, 0.0, seg=seg)["A"] for x in xs]
            self.assertTrue(all(b >= c - 1e-9 for c, b in zip(a, a[1:])), seg)
        # no latch: the same point gives the same A whatever the segment memory
        for xl, yl in ((4.0, -1.0), (-8.0, 0.5), (0.0, 3.0)):
            self.assertAlmostEqual(self.F(xl, yl, seg=1)["A"], self.F(xl, yl, seg=2)["A"], places=12)

    def test_past_mouth_falls_away(self):
        # past the mouth line without a legal entry A falls with the distance from the mouth midpoint
        a = [self.F(self.g["opening"] + d, 2.75)["A"] for d in (0.0, 2.0, 4.0, 6.0, 8.0)]
        self.assertTrue(all(b < c for c, b in zip(a, a[1:])), a)


def plan_astern_then_legal(y_off=0.75):
    """GPT review r1 block 1: from the formal start forward to (mouth - 2 m, y_off); turn in place to bow-out; reverse
    IN (bow out: not a legal entry for the referee) to 1 m past the mouth line; forward OUT to 3 m before the mouth on
    the axis; turn in place to the berth heading; forward straight in on the axis to the centre (a legal entry); stop.
    Turns take 1.5 s each (an instant 180 deg flip is a swept contact on the harness)."""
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
                dur = d / v if d > 0 else v                     # a turn: v is its duration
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
        px, py = S.T.berth_xy(info, x, y)
        c, sn = math.cos(th), math.sin(th)
        return px, py, th + yr, c * vx - sn * vy, sn * vx + c * vy
    return f


class AsternLatch(unittest.TestCase):
    """GPT review r1 block 1: an astern (illegal) crossing must not latch B's lateral weight under gate r2."""

    def run_case(self, params):
        attrs = dict(S.T.R1_ATTRS, dock_r1_params=params, rw_terminal_dangerous=5.0)
        env = S.T.env_with(attrs, 1)
        S.T.H.Script(env, [plan_astern_then_legal()], S.T.TD.info)
        env.reset()
        a = env._a11
        lat_seen, out = [], None
        for _ in range(3000):
            _, _, te, tr, _ = env.step(torch.zeros(1, 2))
            if bool((te | tr).reshape(-1)[0]):
                out = a.last_outcome[0]
                break
            lat_seen.append(float(a.r1.lat_frozen[0]))
        return out, lat_seen

    def test_r2_latch_from_legal_entry(self):
        out, lat = self.run_case({"crash": -5.0, "gate": "r2"})
        rec = out["dock_r1"]
        self.assertTrue(rec["referee_entered"])
        self.assertGreaterEqual(rec["mouth_in"], 2)                     # the astern crossing is still recorded
        self.assertAlmostEqual(rec["lat_weight"], 1.0, places=6)         # latched at the legal entry on the axis
        self.assertAlmostEqual(rec["F_end"]["B"], 5.0, places=6)

    def test_off_keeps_42r1_latch(self):
        out, lat = self.run_case({"crash": -5.0})
        rec = out["dock_r1"]
        self.assertLess(rec["lat_weight"], 0.9)                         # 42r1: the first COM crossing (astern) latches


import torch  # noqa: E402

if __name__ == "__main__":
    unittest.main(verbosity=2)
