"""42r5 (史进 12-05, '只动 E'; 总管 12-05 approved keep cap 3.5): CPU tests of dock_r1_params e_mode=brake
(E = E_brake 7 by an allowed-speed curve from the legal entry + E_stop 3 in the circle, slow x yaw-rate factor; a crash
keeps min(E_brake now, before, 3.5 x (1 - v / 2.5)) of E_brake). Default e_mode zone = 42r4n bit for bit.

Scripted episodes on the harness of test_dock_r1_20261203.py / test_dock_r4_20261205.py.
Run: python -B tasks/docking/tests_journal/test_dock_r5_20261205.py   (CPU, 1 thread)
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
sys.path.insert(0, str(HERE))
import test_dock_r4_20261205 as R4  # noqa: E402  (installs the stubs)
import torch  # noqa: E402

T = R4.T
R1 = T.R1
P4 = R4.P4
P5 = dict(P4, e_mode="brake", s_std=40.0, s_ext=15.0)
G = 0.9999


def watch5(a, i):
    r1 = a.r1
    d = float(torch.linalg.vector_norm(r1.h._com()[i] - r1.h.berth_centre[i]))
    return {"E": float(r1.parts["E"][i]), "Eb": float(r1.e_brake[i]), "Es": float(r1.e_stop[i]),
            "v": float(r1.v_now[i]), "d": d, "ok": bool(r1.ok_now[i]), "H": float(r1.parts["H"][i]),
            "conj": bool(a.env._jd_oracle.conjunction[i]), "yr": float(a.env.robot.data.root_com_vel_w[i, 5])}


def plan_fast_into_back(speed_time):
    """formal start -> 2 m outside the mouth at 4 s -> straight on to 3 m past the centre (the back wall stops it)."""
    return T.plan_legs(lambda inf: [(T.O_(inf) - 2.0, 0.0), (3.0, 0.0)], lambda inf: [4.0, 4.0 + speed_time(inf)])


def run_recoded(params, plans, code, ticks=3000):
    """R4.run, but every dangerous outcome is re-labelled with termination ``code`` before the reward settles it
    (GPT impl r1 item 1: only a COLLISION, code 2, keeps part of E_brake)."""
    attrs = dict(T.R1_ATTRS, dock_r1_params=params, rw_terminal_dangerous=5.0)
    env = T.env_with(attrs, len(plans))
    T.H.Script(env, plans, T.TD.info)
    R4.with_yaw_rate(env)
    env.reset()
    a = env._a11
    inner = a.r1.after_settle

    def after_settle(adjust, done, last_outcome, t_now):
        for i in done.nonzero().flatten().tolist():
            if last_outcome[i] is not None and last_outcome[i].get("tier") == "dangerous":
                last_outcome[i]["code"] = code
        return inner(adjust, done, last_outcome, t_now)
    a.r1.after_settle = after_settle
    first = [None] * len(plans)
    for _ in range(ticks):
        _, r, te, tr, _ = env.step(torch.zeros(len(plans), 2))
        done = (te | tr).reshape(-1)
        for i in range(len(plans)):
            if first[i] is None and bool(done[i]):
                first[i] = dict(a.last_outcome[i])
        if all(f is not None for f in first):
            break
    return first


class Params(unittest.TestCase):
    def test_defaults_and_refusals(self):
        p = R1.check_params(None)
        self.assertEqual(p["e_mode"], "zone")
        q = R1.check_params(P5)
        self.assertEqual((q["e_mode"], q["e_brake_w"], q["e_stop_w"], q["e_keep_w"], q["e_keep_v"], q["e_stop_v"],
                          q["e_brake_zero"]), ("brake", 7.0, 3.0, 3.5, 2.5, 0.6, 1.0))
        for bad in ("e_mode=brake", "e_mode=fast", "gate=r2,e_mode=brake,e_keep_w=8", "gate=r2,e_brake_zero=0",
                    "gate=r2,e_stop_v=0", "gate=r2,e_brake_w=-1"):
            with self.assertRaises(R1.R1Error, msg=bad):
                R1.check_params(bad)

    def test_v_allow_knots(self):
        d = torch.tensor([0.0, 0.3, 0.6, 0.8, 1.0, 1.75, 2.5, 3.0, 3.5, 4.5, 7.0, 20.0], dtype=torch.float64)
        want = [0.3, 0.3, 0.3, 0.4, 0.5, 1.15, 2.0, 2.35, 2.7, 3.0, 3.0, 3.0]
        for x, w in zip(R1.v_allow(d).tolist(), want):
            self.assertAlmostEqual(x, w, places=12)


class Episodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = [T.plan_arrive(lambda inf: 8.0),                          # 0 success
                     R4.plan_arrive_then_spin(8.0, 8.5),                      # 1 spins on the spot
                     T.plan_arrive_then_ram(8.0, 10.0, 0.3),                  # 2 creeps into the back wall at 0.3
                     plan_fast_into_back(lambda inf: (3.0 - T.O_(inf)) / 2.2),  # 3 2.2 m/s into the back wall
                     T.H.plan_stay()]                                         # 4 never moves
        cls.r4 = R4.run(P4, cls.plans)
        cls.r4z = R4.run(dict(P4, e_mode="zone", e_brake_w=9.0, e_stop_w=1.0, e_keep_w=0.5), cls.plans)
        cls.r5 = R4.run(P5, cls.plans, watch=watch5)

    def test_zone_bit_for_bit(self):
        _, f4, w4, _ = self.r4
        _, fz, wz, _ = self.r4z
        for i in range(len(self.plans)):
            self.assertEqual(w4[i], wz[i], i)
            self.assertEqual(f4[i]["tier"], fz[i]["tier"], i)
            self.assertIsNone(fz[i]["dock_r1"]["E_brake_end"])

    def test_parts_follow_the_formula(self):
        _, first, _, seen = self.r5
        n = 0
        for i in range(len(self.plans)):
            for x in seen[i][:-1]:           # the last sample is read after the auto-reset of the done row
                self.assertAlmostEqual(x["E"], x["Eb"] + x["Es"], places=9)
                if not x["ok"]:
                    self.assertEqual((x["Eb"], x["Es"]), (0.0, 0.0))
                    continue
                va = float(R1.v_allow(torch.tensor(x["d"], dtype=torch.float64)))
                self.assertAlmostEqual(x["Eb"], 7.0 * min(1.0, max(0.0, 1.0 - max(0.0, x["v"] - va))), places=6)
                if x["d"] > 2.5:
                    self.assertEqual(x["Es"], 0.0)
                n += 1
        self.assertGreater(n, 500)

    def test_success(self):
        _, first, w, seen = self.r5
        f = first[0]
        self.assertEqual(f["tier"], "on_time")
        r = f["dock_r1"]
        self.assertAlmostEqual(r["E_brake_end"], 7.0, places=6)
        self.assertAlmostEqual(r["E_stop_end"], 3.0, places=6)
        self.assertAlmostEqual(r["params"]["s_std"], 40.0)
        held = [x for x in seen[0][:-1] if x["conj"] and x["H"] > 1.0]
        self.assertTrue(held and all(abs(x["E"] - 10.0) < 1e-6 for x in held))
        # same plan, 42r4n vs 42r5: the success total moves 5 from the score to the top-up (F max 65 -> 70)
        _, f4, w4, _ = self.r4
        print("\n  success return 42r4n %.3f 42r5 %.3f" % (sum(w4[0]), sum(w[0])))
        self.assertLess(abs(sum(w4[0]) - sum(w[0])), 0.6)

    def test_spin_keeps_brake_not_stop(self):
        _, first, _, seen = self.r5
        late = [x for x in seen[1][700:] if abs(x["yr"]) > 1.0]
        self.assertTrue(late)
        self.assertTrue(all(x["Es"] < 1e-9 and abs(x["Eb"] - 7.0) < 1e-6 for x in late))

    def test_crash_keep(self):
        _, first, _, seen = self.r5
        for i in (2, 3):
            f = first[i]
            self.assertEqual(f["tier"], "dangerous", i)
            r = f["dock_r1"]
            last = seen[i][-2]                # the terminal tick (seen[-1] is after the auto-reset)
            prev = seen[i][-3]
            vc = max(last["v"], prev["v"])
            cap = 3.5 * min(1.0, max(0.0, 1.0 - vc / 2.5))
            keep = min(last["Eb"], prev["Eb"], cap)
            self.assertAlmostEqual(r["crash_keep"], keep, places=9)
            fe = r["F_end"]
            self.assertAlmostEqual(r["crash_void"], -G * (fe["C"] + fe["D"] + fe["E"] - keep + fe["H"]), places=9)
            print("\n  crash row %d: v_c %.3f E_brake %.3f keep %.3f void %.3f" % (i, vc, last["Eb"], keep, r["crash_void"]))
        self.assertGreater(first[2]["dock_r1"]["crash_keep"], 2.5)        # 0.3 m/s creep: keeps most of the 3.5
        self.assertLess(first[3]["dock_r1"]["crash_keep"], 0.5)           # 2.2 m/s at the wall: keeps ~nothing

    def test_keep_only_for_collision(self):
        _, first, _, _ = self.r5
        self.assertEqual(first[2]["dock_r1"]["end_code"], 2)                 # the creep into the back wall: a collision
        other = run_recoded(P5, [self.plans[2]], 4)[0]                       # same track booked as code 4 (not a collision)
        r = other["dock_r1"]
        self.assertEqual(other["tier"], "dangerous")
        self.assertEqual(r["end_code"], 4)
        self.assertEqual(r["crash_keep"], 0.0)
        fe = r["F_end"]
        self.assertAlmostEqual(r["crash_void"], -G * (fe["C"] + fe["D"] + fe["E"] + fe["H"]), places=9)

    def test_never_moved(self):
        _, first, _, _ = self.r5
        r = first[4]["dock_r1"]
        self.assertEqual((r["E_brake_end"], r["E_stop_end"], r["crash_keep"]), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
