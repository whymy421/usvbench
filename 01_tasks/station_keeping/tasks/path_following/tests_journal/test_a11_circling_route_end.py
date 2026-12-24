"""A04 Q1 (owner 2026-11-26 '改'; failmode.py rules a04-3): after the route's end the circling record is the distance to
the goal circle (tasks/_shared/a11_family.circling_step 'goal_gap'; path following and path hazard pass it).

1. Engine unit tests (a bare A11Family state, no env): the 'miss the circle by 0.3 m and swing round to enter' track is
   circling under the old rule and is not under the new one; an orbit outside the circle after the route end and a spin
   in place at the route end still are; goal_gap None is the old rule bit for bit (reference copy of the pre-Q1 step).
2. The REAL PathFollowingEnv on its CPU fixture (scripted motion = plumbing, not physics): the same miss-and-swing track
   around the last gate; the A11 outcome says not circling, and with 'goal_gap_m' dropped (= the old rule) it says
   circling.

Run: python -B tasks/path_following/tests_journal/test_a11_circling_route_end.py   (CPU, 1 thread)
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
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
import torch  # noqa: E402

torch.set_num_threads(1)
import f3_fixtures as F  # noqa: E402

F.install_isaaclab_stubs()
import a11_family_test_support as H  # noqa: E402

A = F.load("_shared.ppo_vnext_a11")
FAM = F.load("_shared.a11_family")
DT = H.CONTROL_DT
L = 1.2008258461952209                    # any hull length works for the unit tests (BlueBoat-like)


def bare_state(n=1, total=30.0):
    s = FAM.A11Family.__new__(FAM.A11Family)
    f64 = dict(dtype=torch.float64)
    s.n, s.device, s.hull_length = n, "cpu", L
    s.circle_fresh = torch.ones(n, dtype=torch.bool)
    s.circle_best = torch.zeros(n, **f64)
    s.circle_acc = torch.zeros(n, **f64)
    s.circle_prev_yaw = torch.zeros(n, **f64)
    s.circle_max_turns = torch.zeros(n, **f64)
    s.circled = torch.zeros(n, dtype=torch.bool)
    s.circle_h_now = torch.zeros(n, **f64)
    s.circle_goal_best = torch.zeros(n, **f64)
    s.circle_past_end = torch.zeros(n, dtype=torch.bool)
    s.route_total = torch.full((n,), float(total), **f64)
    return s


def old_step(s, yaw, progressed, excluded, restart=None):
    """The pre-Q1 circling_step (a5c0b5f / d2e2650 tasks/_shared/a11_family.py), copied verbatim."""
    dpsi = torch.atan2(torch.sin(yaw - s.circle_prev_yaw), torch.cos(yaw - s.circle_prev_yaw))
    fresh = s.circle_fresh | excluded
    if restart is not None:
        fresh = fresh | restart
    record = fresh | (progressed > s.circle_best + A.CIRCLE_PROGRESS_L * s.hull_length)
    s.circle_best = torch.where(record, progressed, s.circle_best)
    acc = torch.where(record, torch.zeros_like(s.circle_acc), s.circle_acc) + dpsi
    acc = torch.where(excluded, torch.zeros_like(acc), acc)
    s.circle_acc = acc
    s.circle_max_turns = torch.maximum(s.circle_max_turns, acc.abs() / (2.0 * torch.pi))
    same_way = (dpsi != 0.0) & ((dpsi > 0) == (acc > 0))
    beyond = (acc.abs() > 2.0 * torch.pi) & same_way & ~excluded
    s.circle_h_now = beyond.to(torch.float64)
    s.circled = s.circled | beyond
    s.circle_prev_yaw = yaw
    s.circle_fresh = torch.zeros_like(s.circle_fresh)


GOAL, R = (30.0, 0.0), 2.0


def miss_and_swing(r_pass=2.3, r_end=1.95, turns=1.05, seconds_per_turn=8.0):
    """Route (0, 0) -> (30, 0) ending at the goal (radius 2): along y = -2.3 past the goal 0.3 m outside its circle,
    then round the goal counter-clockwise (radius 2.3 -> 1.95) and in: (x, y, yaw) per tick."""
    out = [(2.0 * DT * i, -r_pass, 0.0) for i in range(int(15.0 / DT) + 1)]
    n = int(turns * seconds_per_turn / DT)
    for i in range(1, n + 1):
        th = 2 * math.pi * turns * i / n
        rad = r_pass - (r_pass - r_end) * i / n
        out.append((GOAL[0] + rad * math.sin(th), GOAL[1] - rad * math.cos(th), th))
    return out


def run_track(track, with_gap=True, total=30.0, step=None):
    s = bare_state(total=total)
    for x, y, yaw in track:
        progressed = torch.tensor([min(max(x, 0.0), total)], dtype=torch.float64)    # projection on the x axis route
        gap = torch.tensor([max(0.0, math.hypot(x - GOAL[0], y - GOAL[1]) - R)], dtype=torch.float64)
        args = (torch.tensor([yaw], dtype=torch.float64), progressed, torch.zeros(1, dtype=torch.bool), None)
        if step is not None:
            step(s, *args)
        else:
            s.circling_step(*args, gap if with_gap else None)
    return s


class EngineRule(unittest.TestCase):
    def test_miss_and_swing_is_not_circling(self):
        old, new = run_track(miss_and_swing(), with_gap=False), run_track(miss_and_swing())
        self.assertTrue(bool(old.circled[0]))
        self.assertGreater(float(old.circle_max_turns[0]), 1.0)
        self.assertFalse(bool(new.circled[0]))
        self.assertLess(float(new.circle_max_turns[0]), 1.0)
        self.assertTrue(bool(new.circle_past_end[0]))
        print("\n  miss and swing: old %.3f turns (circling), new %.3f turns"
              % (float(old.circle_max_turns[0]), float(new.circle_max_turns[0])))

    def test_orbit_outside_the_circle_after_the_route_end_still_circles(self):
        track = [(2.0 * DT * i, 0.0, 0.0) for i in range(int(13.0 / DT) + 1)]          # to (26, 0)
        n = int(30.0 / DT)
        for i in range(1, n + 1):                                                     # 3 turns at 4 m round the goal
            th = 2 * math.pi * 3 * i / n
            track.append((GOAL[0] - 4.0 * math.cos(th), GOAL[1] - 4.0 * math.sin(th), th - math.pi / 2))
        s = run_track(track, total=28.0)
        self.assertTrue(bool(s.circle_past_end[0]))
        self.assertTrue(bool(s.circled[0]))
        self.assertGreater(float(s.circle_max_turns[0]), 2.5)

    def test_spin_at_the_route_end_still_circles(self):
        track = [(2.0 * DT * i, -2.5, 0.0) for i in range(int(15.5 / DT) + 1)]
        x, y, _ = track[-1]
        track += [(x, y, 2 * math.pi * 2 * i / 600) for i in range(1, 601)]
        self.assertTrue(bool(run_track(track).circled[0]))

    def test_goal_gap_none_is_the_old_rule_bit_for_bit(self):
        gen = torch.Generator().manual_seed(7)
        n = 5
        a, b = bare_state(n), bare_state(n)
        yaw = torch.zeros(n, dtype=torch.float64)
        prog = torch.zeros(n, dtype=torch.float64)
        for k in range(3000):
            yaw = yaw + (torch.rand(n, generator=gen, dtype=torch.float64) - 0.3) * 0.2
            prog = prog + (torch.rand(n, generator=gen, dtype=torch.float64) - 0.4) * 0.05
            excl = torch.rand(n, generator=gen) < 0.01
            restart = torch.rand(n, generator=gen) < 0.005
            a.circling_step(yaw.clone(), prog.clone(), excl, restart)
            old_step(b, yaw.clone(), prog.clone(), excl, restart)
            for name in ("circle_best", "circle_acc", "circle_max_turns", "circled", "circle_h_now", "circle_prev_yaw",
                         "circle_fresh"):
                self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), (k, name))
        self.assertFalse(bool(a.circle_past_end.any()))                 # never touched without goal_gap


# ------------------------------------------------------------------ real env
def make_env(attrs, n=1):
    cfg = F.journal_cfg("blueboat_v2", num_envs=n, episodes=2)
    for key, value in attrs.items():
        setattr(cfg, key, value)
    return F.make_env(cfg)


def route_info(env, i):
    layout = env._journal_layouts[i]
    route = [tuple(float(v) for v in q) for q in F.jpf.route_of(layout)]
    return {"route": route, "radius": float(layout.params["gate_radius_m"])}


def plan_miss_and_swing(speed=2.0, miss=0.3, turns=1.3, seconds_per_turn=8.0, enter=0.05):
    """Through every gate centre but the last; the last leg aims beside the last gate (miss metres outside its circle,
    on the leg's left) and 0.5 m past it, then swings clockwise round the last gate and enters it."""
    def f(t, info):
        if "pts" not in info:
            route, r = info["route"], info["radius"]
            (ax, ay), (gx, gy) = route[-2], route[-1]
            seg = math.hypot(gx - ax, gy - ay)
            ux, uy = (gx - ax) / seg, (gy - ay) / seg
            nx, ny = -uy, ux
            q = (gx + nx * (r + miss) + ux * 0.5, gy + ny * (r + miss) + uy * 0.5)
            info["pts"] = list(route[:-1]) + [q]
            info["leg_len"] = H.polyline_length(info["pts"])
            info["theta0"] = math.atan2(q[1] - gy, q[0] - gx)
            info["r0"] = math.hypot(q[0] - gx, q[1] - gy)
            info["goal"] = (gx, gy)
            info["r_end"] = r - enter
        t_leg = info["leg_len"] / speed
        if t <= t_leg:
            return H.polyline_motion(info["pts"], speed, t)
        tau = min(t - t_leg, turns * seconds_per_turn)
        frac = tau / (turns * seconds_per_turn)
        th = info["theta0"] - 2 * math.pi * turns * frac
        rad = info["r0"] - (info["r0"] - info["r_end"]) * frac
        gx, gy = info["goal"]
        v = 2 * math.pi * rad / seconds_per_turn
        return gx + rad * math.cos(th), gy + rad * math.sin(th), th - math.pi / 2, v * math.sin(th), -v * math.cos(th)
    return f


class RealPathFollowingEnv(unittest.TestCase):
    def run_env(self, drop_gap, miss=0.7):
        env = make_env({"obs_clock": "on"})
        if drop_gap:
            original = env._a11.progress_now

            def old_rule():
                out = original()
                out.pop("goal_gap_m")
                return out
            env._a11.progress_now = old_rule
        H.Script(env, [plan_miss_and_swing(miss=miss)], info_fn=route_info)
        env.reset()
        for k in range(6000):
            _, _, te, tr, _ = env.step(torch.zeros(1, 2))
            if bool((te | tr).any()):
                return env._a11.last_outcome[0], k
        raise AssertionError("the scripted episode did not end")

    def test_miss_and_swing_in_the_env(self):
        new, k_new = self.run_env(False)
        old, k_old = self.run_env(True)
        print("\n  path following env, miss + swing: ends tick %d code %d success %s; turns old %.3f (circling %s) new "
              "%.3f (circling %s)" % (k_new, new["code"], new["success"], old["max_same_direction_turns"],
                                      old["circling"], new["max_same_direction_turns"], new["circling"]))
        self.assertEqual(k_new, k_old)
        self.assertEqual(new["code"], 1)
        self.assertTrue(new["success"])
        self.assertTrue(old["circling"])
        self.assertFalse(new["circling"])
        self.assertLess(new["max_same_direction_turns"], 1.0)

    def test_known_limit_record_phase(self):
        """KNOWN LIMIT of the Q1 rule as specified (reported, not fixed): the goal-circle record moves in steps of
        0.5 L, counted from the goal's start. Missing the circle by 0.3 m on this route, the last record before the
        route end is at 0.52 m from the circle (< 0.5 L = 0.60 m), so no new record is possible before the boat
        enters: the swing of 1.2 turns is still 'circling' under the new rule too (with a 0.7 m miss the swing does
        make a new record: test above)."""
        new, _ = self.run_env(False, miss=0.3)
        old, _ = self.run_env(True, miss=0.3)
        print("\n  path following env, miss 0.3 m: turns old %.3f new %.3f (both circling: record phase)"
              % (old["max_same_direction_turns"], new["max_same_direction_turns"]))
        self.assertTrue(old["circling"])
        self.assertTrue(new["circling"])
        self.assertEqual(new["max_same_direction_turns"], old["max_same_direction_turns"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
