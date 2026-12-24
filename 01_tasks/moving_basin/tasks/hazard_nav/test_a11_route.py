"""rw_route / route_starts (A11 v19, a11_route.py): CPU tests on the stage-1 harness (real HazardNavEnv, scripted motion).
Run: python -B tasks/hazard_nav/test_a11_route.py"""
from __future__ import annotations

import importlib
import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a11_curriculum_t17 as C17  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

S, FAM, T, A11T, A, M, J, DT = C17.S, C17.FAM, C17.T, C17.A11T, C17.A, C17.M, C17.J, C17.DT
R = importlib.import_module(S.ROOT + ".hazard_nav.a11_route")
TASKS = ("iceberg", "ring", "forced_crossing")
ON = {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", "rw_progress_clawback": "off", "rw_route": "on",
      A.PROGRESS_GAMMA_FIELD: 0.9995}
BOTH = dict(ON, route_starts="on")


def route_at(line, s):
    seg = np.diff(line, axis=0)
    ln = np.hypot(*seg.T)
    e = np.cumsum(ln)
    s = min(max(s, 0.0), e[-1])
    i = min(int(np.searchsorted(e, s)), len(ln) - 1)
    d = seg[i] / ln[i]
    return line[i] + d * (s - (e[i] - ln[i])), math.atan2(d[1], d[0]), e[-1]


class Tables(unittest.TestCase):
    def test_tables(self):
        # pot_once: moving water 12-15 (rw_mw only)
        for name, values in (("rw_route", ("off", "on", "max", "pot_once")), ("route_starts", ("off", "on"))):
            self.assertEqual(A.SWITCHES[name], values)
            self.assertEqual(A11T.STAGE3_VALUES[name], values)
            self.assertEqual(M.TRAINING_ONLY_SWITCHES[name], "off")
        base = list(C17.BASE)
        base[base.index("--a11-rw-progress-clawback") + 1] = "off"
        for task in TASKS:
            plan = C17.preflight(*base, "--a11-rw-route", "on", "--a11-route-starts", "on", task="journal:" + task)
            self.assertEqual(plan["a11"]["switches"]["rw_route"], "on")
        for extra, task, why in ((C17.BASE + ["--a11-rw-route", "on"], "ring", "rw_progress_clawback"),
                                 (base + ["--a11-route-starts", "on"], "ring", "rw_route"),
                                 (base + ["--a11-rw-route", "on"], "path_hazard", "max only")):
            with self.assertRaises(Exception) as e:
                C17.preflight(*extra, task="journal:" + task)
            self.assertIn(why, str(e.exception))

    def test_arrival(self):
        for t, v in ((5, 65), (10, 65), (12.5, 62.5), (15, 60), (20.5, 47.5), (26, 35)):
            self.assertAlmostEqual(R.arrival(t, 10.0, 15.0, 26.0), v)


class Geometry(unittest.TestCase):
    def test_filled_field(self):
        """Along random reachable hull positions R is finite and a 2 cm step never moves it by more than a few cm."""
        for task in TASKS:
            env = C17.make_env(task, ON, n=6)
            env.reset()
            a11 = env._a11
            worst = 0.0
            rng = np.random.default_rng(1)
            seen = near = 0
            for i in range(6):
                sc = env._journal_scenarios[i]
                cs = np.asarray(sc.centers)[list(sc.static_slots)]
                rs = np.asarray(sc.radii)[list(sc.static_slots)]
                b = sc.bounds
                for _ in range(400):
                    p = np.array((rng.uniform(b[0] + .7, b[1] - .7), rng.uniform(b[2] + .7, b[3] - .7)))
                    if rng.random() < 0.6:           # beside a disk
                        k = rng.integers(len(cs))
                        a = rng.uniform(0, 2 * math.pi)
                        p = cs[k] + (rs[k] + rng.uniform(.3, .9)) * np.array((math.cos(a), math.sin(a)))
                    ang = rng.uniform(0, 2 * math.pi)
                    q = p + 0.02 * np.array((math.cos(ang), math.sin(ang)))
                    yaw = rng.uniform(-math.pi, math.pi)
                    hull = R.hull_at(a11.hull_np, *p, yaw)
                    hq = R.hull_at(a11.hull_np, *q, yaw)
                    if not all(b[0] < h[:, 0].min() and h[:, 0].max() < b[1] and b[2] < h[:, 1].min() and
                               h[:, 1].max() < b[3] for h in (hull, hq)):
                        continue
                    if min(R.hull_clearance(hull, cs, rs), R.hull_clearance(hq, cs, rs)) < 0.0 or \
                            (np.hypot(*(cs - p).T) < rs + .25).any() or (np.hypot(*(cs - q).T) < rs + .25).any():
                        continue
                    out = []
                    for x in (p, q):
                        loc = torch.as_tensor(np.tile(x, (6, 1)), dtype=torch.float64)
                        goal = env.target_pos.to(torch.float64) - env.scene.env_origins[:, :2].to(torch.float64)
                        out.append(float(a11.route_raw(loc, goal)[i]))
                    self.assertTrue(all(map(math.isfinite, out)), (task, i, p, out))
                    seen += 1
                    near += (np.hypot(*(cs - p).T) - rs).min() < .7
                    worst = max(worst, abs(out[1] - out[0]))
            print("\n  %s filled field: %d pairs (%d beside a disk), worst change over 2 cm %.3f m" % (task, seen, near, worst))
            self.assertLess(worst, 0.10, task)

    def test_starts(self):
        for task in TASKS:
            env = C17.make_env(task, BOTH, n=8)
            env.reset()
            a11 = env._a11
            rng = np.random.default_rng(2)
            for i in range(8):
                sc = env._journal_scenarios[i]
                gate = R.gate_of(task, sc, J.quarter_turn_xy)
                self.assertFalse(R.past_gate(gate, sc.start_xy))
                if gate is not None:
                    g = np.asarray(sc.goal_xy)
                    ang = np.arange(16) * math.pi / 8
                    circle = g + float(sc.goal_radius_m) * np.stack((np.cos(ang), np.sin(ang)), -1)
                    self.assertTrue(R.past_gate(gate, circle), (task, i, gate, g))
                f, o, c = a11.scenario_field(sc)[:3]
                rem = lambda xy: C17.importlib.import_module(S.ROOT + ".hazard_nav.a11_hazard_nav")._bilinear_np(f, o, c, xy)
                line = a11.route_polyline(sc)
                got = [R.draw_start(rng, line, sc, a11.hull_np, gate, rem) for _ in range(40)]
                self.assertTrue(all(got), (task, i))
                cs = np.asarray(sc.centers)[list(sc.static_slots)]
                rs = np.asarray(sc.radii)[list(sc.static_slots)]
                for x, y, yaw, v, r, k in got:
                    self.assertGreaterEqual(R.hull_clearance(R.hull_at(a11.hull_np, x, y, yaw), cs, rs), 1.5)
                    self.assertGreater(math.hypot(x - sc.goal_xy[0], y - sc.goal_xy[1]), sc.goal_radius_m + 0.99)
                    self.assertTrue(0 <= v <= 2)
            print("\n  %s starts drawn by the env: %s" % (task, a11.route_book))


class Wiring(unittest.TestCase):
    def test_last_tick_counts(self):
        """Arriving on the deadline tick (T_ext rounded up) is a late success worth 35; one tick later a safe failure."""
        for extra, tier, value in ((0, "late", 35.0), (1, "safe_failure", -15.0)):
            env = C17.make_env("ring", ON, n=1)

            def pose(sc, left, s=1e9):           # on the route, at most "left" m before its end
                line = env._a11.route_polyline(sc)
                (x, y), h, _ = route_at(line, min(s, route_at(line, 0)[2] - left))
                return x, y, h, 0.0, 0.0

            def plan(t, start, sc):
                if t >= (int(round(env._a11.lines[0]["episode_deadline_s"] / DT)) + extra) * DT - 1e-9:
                    return pose(sc, 1.5)
                return pose(sc, 2.6, 3.0 * t)
            C17.StartAwareScript(env, [plan])
            env.reset()
            for _ in range(6000):
                _, _, te, tr, _ = env.step(torch.zeros(1, 2))
                if bool((te | tr).any()):
                    break
            out = env._a11.last_outcome[0]
            self.assertEqual(out["tier"], tier, out)
            self.assertAlmostEqual(out["value"], value, places=6)
    def test_off_bit_identical(self):
        for task in TASKS:
            outs = []
            for extra in ({}, {"rw_route": "off", "route_starts": "off"}):
                torch.manual_seed(0)
                env = C17.make_env(task, dict({k: v for k, v in C17.CURR_ATTRS.items() if k != "curriculum"}, **extra), n=3)
                C17.StartAwareScript(env, [C17.go_goal(1.5)] * 3)
                o, _ = env.reset()
                rows = [o["policy"].clone()]
                for _ in range(120):
                    o, r, *_ = env.step(torch.zeros(3, 2))
                    rows += [o["policy"].clone(), r.clone()]
                outs.append(rows)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(*outs)), task)

    def test_there_and_back(self):
        """Along the formal route past the gate and back to the start: progress and gate net 0; peak = the share walked."""
        for task in TASKS:
            env = C17.make_env(task, dict(ON, **({} if task == "forced_crossing" else {"journal_reward_version": 4}),
                                          rw_time_cost="vnext", rw_obstacle="vnext", rw_astern="vnext", rw_circle="on",
                                          rw_astern_event="vnext"), n=2)
            lines = {}
            fed = torch.zeros(2, dtype=torch.float64)

            def plan(t, start, sc):
                line = lines.setdefault(id(sc), env._a11.route_polyline(sc))
                total = route_at(line, 0)[2]
                s = 4.0 * t
                top = total - float(sc.goal_radius_m) - 1.0
                if s > top:
                    s = max(0.0, 2 * top - s)
                (x, y), h, _ = route_at(line, s)
                return x, y, h, 1.5 * math.cos(h), 1.5 * math.sin(h)
            C17.StartAwareScript(env, [plan] * 2)
            env.reset()
            a11 = env._a11
            peak, gpeak, done = torch.zeros(2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64), None
            for k in range(6000):
                _, rew, te, tr, _ = env.step(torch.zeros(2, 2))
                fed += rew.to(torch.float64)
                if bool((te | tr).any()):
                    done = (k, te, tr)
                    break
                peak = torch.maximum(peak, a11.ep_terms["progress"])
                gpeak = torch.maximum(gpeak, a11.gate_sum)
                if k * DT > 2 * max(route_at(l, 0)[2] for l in lines.values()) / 4.0 + 1:
                    break
            print("\n  %s there and back: peak progress %s gate %s, end progress %s gate %s, episode end %s"
                  % (task, peak.tolist(), gpeak.tolist(), a11.ep_terms["progress"].tolist(), a11.gate_sum.tolist(), done))
            print("  fed reward over the whole trip (only the small charges are left): %s" % fed.tolist())
            self.assertTrue(((fed < 0.3) & (fed > -7.5)).all())
            self.assertTrue((peak > 0.7 * R.PROGRESS[task]).all())
            self.assertTrue((gpeak == R.GATE[task]).all())
            self.assertIsNone(done)
            if True:
                self.assertTrue((a11.ep_terms["progress"].abs() < 0.2).all())
                self.assertTrue((a11.gate_sum == 0).all())

    def test_route_start_clock(self):
        env = C17.make_env("ring", dict(BOTH, obs_clock="on"), n=8)
        C17.StartAwareScript(env, [C17.stay] * 8)
        env.reset()
        a11 = env._a11
        moved = list(a11.start_override)
        self.assertTrue(moved)
        for i in range(8):
            off = float(a11.clock_offset[i])
            self.assertEqual(off > 0, i in moved)
            if i in moved:
                done = 1 - a11.start_override[i][4] / float(a11.route_start[i])
                self.assertLessEqual(off, 1.4 * done * float(a11.direct[i]) + DT)
                v = env.robot.data.root_com_vel_w[i]
                self.assertAlmostEqual(math.hypot(float(v[0]), float(v[1])), a11.start_override[i][3], places=4)
        end = [None] * 8
        extreme = (a11.deadline - a11.clock_offset).tolist()
        offs = a11.clock_offset.tolist()
        held = a11.gate_held.tolist()
        for k in range(1, int(max(a11.deadline.tolist()) / DT) + 3):
            _, _, te, tr, _ = env.step(torch.zeros(8, 2))
            for i in range(8):
                if end[i] is None and bool(te[i] | tr[i]):
                    end[i] = k
                    out = a11.last_outcome[i]
                    self.assertEqual(out["tier"], "safe_failure")
                    self.assertEqual(out["clock_offset_s"], offs[i])
                    self.assertEqual(out["gate_sum"], 0.0)
                    self.assertEqual(out["gate_held"], held[i])
                    self.assertLess(abs(out["stage3_terms_raw"]["progress"]), 1e-3, (i, out))
        for i in range(8):
            self.assertLessEqual(abs(end[i] * DT - extreme[i]), DT + 1e-9, (i, end[i] * DT, extreme[i]))


if __name__ == "__main__":
    unittest.main(verbosity=2)