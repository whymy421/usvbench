"""42r4n (史进 12-05, 'arrived but cannot stop'): CPU tests of the three dock_r1_params switches
circle_excl_s (circling exclusion needs a held conjunction), e_yaw rate (E also reads the yaw rate), h_weight / h_keep
(a heavier H, kept only at a success). Defaults = 42r3n bit for bit.

Scripted episodes on the harness of test_dock_r1_20261203.py; the scripted robot gets its yaw rate from the scripted
heading (finite difference per physics substep), which the stock script leaves at 0.

Run: python -B tasks/docking/tests_journal/test_dock_r4_20261205.py   (CPU, 1 thread)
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
import torch  # noqa: E402

T = S.T
R1 = T.R1
P3 = {"crash": -5.0, "gate": "r2", "c_from": "mouth"}
P4 = dict(P3, circle_excl_s=1.0, e_yaw="rate", e_rate_tol=0.05, e_rate_hi=0.5, h_weight=20.0, h_keep="success",
          s_std=45.0, s_ext=20.0)
SPIN = 1.2


def plan_arrive_then_spin(arrive_s, spin_from_s, rate=SPIN):
    base = T.plan_arrive(lambda inf: arrive_s)

    def f(t, info):
        x, y, yaw, vx, vy = base(t, info)
        if t >= spin_from_s:
            return x, y, yaw + rate * (t - spin_from_s), 0.0, 0.0
        return x, y, yaw, vx, vy
    return f


def with_yaw_rate(env):
    """Wrap the scripted integrate: angular z velocity = the scripted heading's change over the substep."""
    robot = env.robot
    inner = robot.integrate
    prev = [None] * int(env.num_envs)
    dt = float(env.cfg.sim.dt)

    def integrate(*args, **kwargs):
        inner(*args, **kwargs)
        data = robot.data
        q = data.root_link_pose_w
        vel = data.root_com_vel_w.clone()
        for i in range(int(env.num_envs)):
            yaw = 2.0 * math.atan2(float(q[i, 6]), float(q[i, 3]))
            if prev[i] is not None:
                d = math.atan2(math.sin(yaw - prev[i]), math.cos(yaw - prev[i]))
                vel[i, 5] = d / dt
            prev[i] = yaw
        data.root_com_vel_w = vel
    robot.integrate = integrate


def run(params, plans, ticks=3000, watch=None):
    attrs = dict(T.R1_ATTRS, dock_r1_params=params, rw_terminal_dangerous=5.0)
    env = T.env_with(attrs, len(plans))
    T.H.Script(env, plans, T.TD.info)
    with_yaw_rate(env)
    env.reset()
    a = env._a11
    first = [None] * len(plans)
    rewards = [[] for _ in plans]
    seen = [[] for _ in plans]
    for _ in range(ticks):
        _, r, te, tr, _ = env.step(torch.zeros(len(plans), 2))
        done = (te | tr).reshape(-1)
        for i in range(len(plans)):
            if first[i] is None:
                rewards[i].append(float(r.reshape(-1)[i]))
                if watch is not None:
                    seen[i].append(watch(a, i))
                if bool(done[i]):
                    first[i] = dict(a.last_outcome[i])
        if all(f is not None for f in first):
            break
    return env, first, rewards, seen


def watch(a, i):
    o = a.env._jd_oracle
    return {"E": float(a.r1.parts["E"][i]), "H": float(a.r1.parts["H"][i]), "conj": bool(o.conjunction[i]),
            "dwell": float(o.dwell_s[i]), "circled": bool(a.circled[i]), "acc": float(a.circle_acc[i]),
            "yr": float(a.env.robot.data.root_com_vel_w[i, 5])}


class Params(unittest.TestCase):
    def test_defaults_and_refusals(self):
        p = R1.check_params(None)
        self.assertEqual((p["circle_excl_s"], p["e_yaw"], p["h_weight"], p["h_keep"]), (0.0, "off", 5.0, "end"))
        q = R1.check_params(P4)
        self.assertEqual((q["circle_excl_s"], q["e_yaw"], q["h_weight"], q["h_keep"]), (1.0, "rate", 20.0, "success"))
        for bad in ("circle_excl_s=-1", "h_weight=0", "e_yaw=spin", "h_keep=never", "e_rate_tol=0.5,e_rate_hi=0.5",
                    "e_rate_tol=-0.1"):
            with self.assertRaises(R1.R1Error, msg=bad):
                R1.check_params(bad)


class Episodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ext = lambda inf: inf["lines"]["extreme_time_s"]                    # noqa: E731
        cls.plans = [T.plan_arrive(lambda inf: 8.0),                         # 0 success (hold from ~8 s)
                     plan_arrive_then_spin(8.0, 8.5),                        # 1 arrives, spins on the spot
                     T.plan_arrive(lambda inf: ext(inf) - 3.0),              # 2 holding at the deadline: timeout
                     T.H.plan_stay()]                                        # 3 never moves: timeout
        cls.r3 = run(P3, cls.plans, watch=watch)
        cls.r4 = run(P4, cls.plans, watch=watch)
        cls.r3x = run(dict(P3, circle_excl_s=0.0, e_yaw="off", h_weight=5.0, h_keep="end"), cls.plans)

    def test_defaults_bit_for_bit(self):
        _, f3, w3, _ = self.r3
        _, fx, wx, _ = self.r3x
        for i in range(len(self.plans)):
            self.assertEqual(w3[i], wx[i], i)
            self.assertEqual(f3[i]["tier"], fx[i]["tier"])

    def test_spin_42r3n_never_circles(self):
        _, first, _, seen = self.r3
        s = seen[1]
        self.assertEqual(first[1]["tier"], "safe_failure")                  # the 42r3n p100 picture
        self.assertFalse(any(x["circled"] for x in s))
        self.assertTrue(any(x["conj"] for x in s[600:]))                    # it sweeps the band while spinning
        late = [x for x in s[700:] if abs(x["yr"]) > 1.0]
        self.assertTrue(late)
        self.assertTrue(all(abs(x["E"] - 5.0) < 1e-9 for x in late))       # 42r3n: E full while spinning

    def test_spin_42r4n_circles_and_loses_e(self):
        _, first, _, seen = self.r4
        s = seen[1]
        self.assertEqual(first[1]["tier"], "abnormal_timeout")              # the circling rule fires now
        k = next(j for j, x in enumerate(s) if x["circled"])
        self.assertLess(k / 60.0, 8.5 + 2 * math.pi / SPIN + 1.0)           # within about one turn of the start
        late = [x for x in s[700:] if abs(x["yr"]) > 1.0]
        self.assertTrue(late)
        self.assertTrue(all(x["E"] < 1e-9 for x in late))                    # |r| 1.2 > e_rate_hi 0.5: no E
        # the band passes while spinning are short: never reach circle_excl_s
        self.assertLess(max(x["dwell"] for x in s[600:]), 1.0)
        self.assertEqual(first[1]["dock_r1"]["F_end"]["H"], 0.0)

    def test_success_h_and_scores(self):
        _, f3, w3, _ = self.r3
        _, f4, w4, s4 = self.r4
        self.assertEqual(f3[0]["tier"], "on_time")
        self.assertEqual(f4[0]["tier"], "on_time")
        self.assertAlmostEqual(f4[0]["dock_r1"]["F_end"]["H"], 20.0, places=6)
        # H climbs 4 per second of dwell
        hold = [x for x in s4[0] if x["conj"] and 0.5 < x["dwell"] < 4.5]
        self.assertTrue(hold)
        self.assertTrue(all(abs(x["H"] - 4.0 * x["dwell"]) < 1e-6 for x in hold))
        self.assertTrue(all(x["E"] > 4.99 for x in hold))                   # stopped: E full under e_yaw rate
        self.assertAlmostEqual(f4[0]["dock_r1"]["params"]["s_std"], 45.0)
        # same plan, same total income on a success: the on-time score moved 15 into H (gamma 0.9999 per tick)
        print("\n  success return 42r3n %.3f 42r4n %.3f" % (sum(w3[0]), sum(w4[0])))

    def test_h_void_at_timeout(self):
        _, f3, _, _ = self.r3
        _, f4, _, _ = self.r4
        g = 0.9999
        self.assertEqual(f4[2]["tier"], "safe_failure")
        h = f4[2]["dock_r1"]["F_end"]["H"]
        self.assertGreater(h, 4.0)                                           # holding when the deadline came
        self.assertAlmostEqual(f4[2]["dock_r1"]["crash_void"], -g * h, places=9)
        self.assertEqual(f3[2]["dock_r1"]["crash_void"], 0.0)                # 42r3n kept H at a timeout
        self.assertEqual(f4[3]["dock_r1"]["crash_void"], 0.0)                # nothing held: nothing taken


class Exclusion(unittest.TestCase):
    def test_circling_excluded(self):
        env, a, o = S.build(4, dict(P3, crash=-2.0))
        o.conjunction[:] = torch.tensor([True, True, True, False])
        o.dwell_s[:] = torch.tensor([0.0, 0.99, 1.0, 3.0], dtype=o.dwell_s.dtype)
        self.assertEqual(a.r1.circling_excluded().tolist(), [True, True, True, False])
        env4, a4, o4 = S.build(4, dict(P4, crash=-2.0))
        o4.conjunction[:] = torch.tensor([True, True, True, False])
        o4.dwell_s[:] = torch.tensor([0.0, 0.99, 1.0, 3.0], dtype=o4.dwell_s.dtype)
        self.assertEqual(a4.r1.circling_excluded().tolist(), [False, False, True, False])


if __name__ == "__main__":
    unittest.main(verbosity=2)
