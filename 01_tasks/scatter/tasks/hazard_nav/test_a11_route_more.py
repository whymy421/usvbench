"""rw_route max on reach / scatter / fortress / moving basin and the moving basin's route starts (2026-12-10, 总管 approved
reward_audit_20261112/PPO_DESIGN_20261210/18 item 6 nos. 3, 6, 16, 18, 19, 23): CPU tests on the stage-1 harness.
Run: python -B tasks/hazard_nav/test_a11_route_more.py"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["USVBENCH_MOVING_BASIN_VERSION"] = "2"          # 18 item 16: the moving basin is version 2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a11_route as TR  # noqa: E402
import test_a11_route_max as TM  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

C17, S, A, J, DT, R = TR.C17, TR.S, TR.A, TR.J, TR.DT, TR.R
route_at = TR.route_at
NEW = ("reach", "scatter", "fortress", "moving_basin")
VESSEL = "blueboat_v2"


def attrs(task, **extra):
    # the four tasks run on their own default journal reward version (4 / 5 need the geodesic denominator split,
    # which their cfg does not set; rw_route takes the old progress out either way)
    return dict(TR.ON, rw_route="max", **TM.TERMS, **extra)


class Tables(unittest.TestCase):
    def test_tables(self):
        self.assertEqual(set(R.TASKS) | {"harbour_mission"}, set(A.ROUTE_TASKS))
        self.assertEqual(set(R.MAX_ONLY) | {"harbour_mission"}, set(A.ROUTE_MAX_ONLY))
        self.assertEqual(set(R.STARTS_TASKS) | {"harbour_mission"}, set(A.ROUTE_STARTS_TASKS))
        self.assertEqual(R.GATE_COUNT["fortress"] * R.GATE["fortress"], 10.0)            # 01:22 outer 5 + inner 5
        self.assertEqual(R.GATE_COUNT["moving_basin"] * R.GATE["moving_basin"], 15.0)    # 06:76 three lines x 5
        self.assertEqual((R.PROGRESS["scatter"], R.PROGRESS["fortress"], R.PROGRESS["moving_basin"]), (30.0, 22.0, 30.0))
        self.assertEqual(R.formal_share("moving_basin"), 0.5)
        self.assertEqual(R.formal_share("ring"), 0.6)
        self.assertEqual(R.intruder_components("moving_basin"), ("appearing",))          # item 19
        self.assertEqual(R.intruder_components("iceberg"), ("dynamic", "appearing"))

    def test_preflight(self):
        base = list(C17.BASE)
        base[base.index("--a11-rw-progress-clawback") + 1] = "off"
        for task in NEW:
            plan = C17.preflight(*base, "--a11-rw-route", "max", task="journal:" + task)
            self.assertEqual(plan["a11"]["switches"]["rw_route"], "max")
        for task in ("scatter", "moving_basin", "fortress"):
            plan = C17.preflight(*base, "--a11-rw-route", "max", "--a11-route-starts", "on", task="journal:" + task)
            self.assertEqual(plan["a11"]["switches"]["route_starts"], "on")
        import mb2_speed_test as MS                           # 18 item 21: the speed test's switches pass preflight
        plan = C17.preflight(*MS.SWITCHES, "--budget-timesteps", "16000", task="journal:moving_basin")
        self.assertEqual((str(plan["a11"]["switches"]["obs_frames"]), plan["a11"]["switches"]["route_starts"]),
                         ("3", "on"))
        refused = [(t, ("--a11-rw-route", "on"), "max only") for t in NEW]
        refused += [(t, ("--a11-rw-route", "max", "--a11-route-starts", "on"), "route_starts") for t in ("reach",)]
        for task, extra, why in refused:
            with self.assertRaises(Exception) as e:
                C17.preflight(*base, *extra, task="journal:" + task)
            self.assertIn(why, str(e.exception), (task, extra))


class Geometry(unittest.TestCase):
    def test_fortress_gates(self):
        for env_id in range(6):
            sc = J.build_scenario("fortress", VESSEL, 2, S.SEED, env_id, 0)
            gates = R.gates_of("fortress", sc, J.quarter_turn_xy)
            self.assertEqual([g[0] for g in gates], ["circle_in", "circle_in"])
            self.assertGreater(gates[0][1], gates[1][1])                 # outer first
            for g in gates:
                self.assertFalse(R.past_gate(g, sc.start_xy))
                ang = np.arange(16) * math.pi / 8
                circle = np.asarray(sc.goal_xy) + float(sc.goal_radius_m) * np.stack((np.cos(ang), np.sin(ang)), -1)
                self.assertTrue(R.past_gate(g, circle))
            for k, gr in enumerate(sc.layout.gates):    # the gate chord midpoint: just inside its pillar-centre circle
                mid = J.quarter_turn_xy(np.asarray(gr.midpoint_m), sc.quarter_turns)
                self.assertLess(float(np.hypot(*mid)), gates[k][1])
                self.assertGreater(float(np.hypot(*mid)), gates[k][1] - 1.0)

    def test_moving_basin_gates_and_segments(self):
        for env_id in range(6):
            sc = J.build_scenario("moving_basin", VESSEL, 2, S.SEED, env_id, 0)
            m = sc.layout.extras["moving"]
            self.assertEqual(int(m["moving_basin_version"]), 2)
            gates = R.gates_of("moving_basin", sc, J.quarter_turn_xy)
            self.assertEqual(len(gates), 3)
            native = list(sc.native_slots)
            c0, r0 = np.asarray(sc.centers)[native], np.asarray(sc.radii)[native]
            for g in gates:                                                # the start before, the goal past
                self.assertFalse(R.past_gate(g, sc.start_xy))
                self.assertTrue(R.past_gate(g, sc.goal_xy))
                # the plane is the far surface of one layer: some movers (t = 0) touch it from behind
                n, p = np.asarray(g[2]), np.asarray(g[1])
                far = (c0 - p) @ n + r0
                self.assertTrue(np.isclose(far, 0.0, atol=1e-6).any())
            route = J.quarter_turn_xy(np.asarray(sc.layout.witness.vertices_m, dtype=np.float64), sc.quarter_turns)
            segs = R.segments_of("moving_basin", sc, J.quarter_turn_xy, route)
            self.assertEqual(len(segs), 3)
            flat = [v for s in segs for v in s]
            self.assertEqual(flat, sorted(flat))
            self.assertTrue(all(hi - lo > 1.0 for lo, hi in segs), segs)

    def test_moving_basin_starts(self):
        """Each segment: the hull wholly between its planes, CLEARANCE_M from the walls AND from every mover at t = 0;
        the draws without a segment / avoid / gate list stay the 12-09 draws bit for bit."""
        env = C17.make_env("moving_basin", attrs("moving_basin", route_starts="on"), n=4)
        env.reset()
        a11 = env._a11
        mod = C17.importlib.import_module(S.ROOT + ".hazard_nav.a11_hazard_nav")
        rng = np.random.default_rng(5)
        for i in range(4):
            sc = env._journal_scenarios[i]
            f, o, c = a11.scenario_field(sc)[:3]
            rem = lambda xy: mod._bilinear_np(f, o, c, xy)  # noqa: E731
            line = a11.route_polyline(sc)
            gates = R.gates_of("moving_basin", sc, J.quarter_turn_xy)
            native = list(sc.native_slots)
            avoid = (np.asarray(sc.centers)[native], np.asarray(sc.radii)[native])
            static = list(sc.static_slots)
            cs = np.concatenate((np.asarray(sc.centers)[static], avoid[0]))
            rs = np.concatenate((np.asarray(sc.radii)[static], avoid[1]))
            for k, arc in enumerate(R.segments_of("moving_basin", sc, J.quarter_turn_xy, line)):
                got = [R.draw_start(rng, line, sc, a11.hull_np, gates, rem, arc=arc, avoid=avoid) for _ in range(20)]
                self.assertGreaterEqual(sum(g is not None for g in got), 18, (i, k))
                for g in got:
                    if g is None:
                        continue
                    hull = R.hull_at(a11.hull_np, g[0], g[1], g[2])
                    self.assertGreaterEqual(R.hull_clearance(hull, cs, rs), R.CLEARANCE_M - 1e-9)
                    self.assertEqual([R.past_gate(gt, hull) for gt in gates], [j <= k for j in range(3)], (i, k))
            # 12-09 call shape unchanged
            r1, r2 = np.random.default_rng(9), np.random.default_rng(9)
            a = [R.draw_start(r1, line, sc, a11.hull_np, None, rem) for _ in range(5)]
            b = [R.draw_start(r2, line, sc, a11.hull_np, None, rem, arc=None, avoid=None) for _ in range(5)]
            self.assertEqual(a, b)

    def test_version_1_refused(self):
        sc = J.build_scenario("moving_basin", VESSEL, 2, S.SEED, 0, 0)
        lay1 = J.layouts.build_layout("moving_basin", 2, VESSEL, J.scenario_generator(S.SEED, 0, 0, J.LAYOUT_GROUP
                                                                                       + "moving_basin"),
                                      moving_basin_version=1)
        with self.assertRaises(RuntimeError):
            R.moving_layers(lay1)
        self.assertEqual(len(R.moving_layers(sc.layout)), 3)


def plan_back_and_forth(env, lines):
    def plan(t, start, sc):
        line = lines.setdefault(id(sc), env._a11.route_polyline(sc))
        top = route_at(line, 0)[2] - float(sc.goal_radius_m) - 1.0
        low = 0.3 * top
        s = 4.0 * t
        if s <= top:
            pos = s
        elif s <= 2 * top - low:
            pos = 2 * top - s
        else:
            pos = min(top, low + (s - (2 * top - low)))
        (x, y), h, _ = route_at(line, pos)
        return x, y, h, 0.0, 0.0
    return plan


class Behaviour(unittest.TestCase):
    def test_doubling_back(self):
        """Forward to 1 m before the goal circle, back to 30 %, forward again: progress never decreases and ends at its
        running maximum; each gate is paid once and never taken back; a row that ran to the end has every gate.
        (Not the moving basin: a scripted run along the route meets the moving pillars; its lines: test_moving_basin_lines.)"""
        for task in ("reach", "scatter", "fortress"):
            n = 3
            env = C17.make_env(task, attrs(task), n=n)
            lines = {}
            C17.StartAwareScript(env, [plan_back_and_forth(env, lines)] * n)
            env.reset()
            a11 = env._a11
            tops = [route_at(a11.route_polyline(env._journal_scenarios[i]), 0)[2]
                    - float(env._journal_scenarios[i].goal_radius_m) - 1.0 for i in range(n)]
            ticks = int((2.4 * max(tops)) / 4.0 / DT) + 15
            ended = torch.zeros(n, dtype=torch.bool)
            trace, gates, alive = [], [], []
            for _ in range(ticks):
                _, _, te, tr, _ = env.step(torch.zeros(n, 2))
                ended |= (te | tr).to("cpu")
                if bool(ended.all()):
                    break
                trace.append(a11.ep_terms["progress"].clone())
                gates.append(a11.gate_sum.clone())
                alive.append(~ended.clone())
            tr_, gt, al = torch.stack(trace), torch.stack(gates), torch.stack(alive)
            step = torch.where(al[1:] & al[:-1], tr_[1:] - tr_[:-1], torch.zeros_like(tr_[1:]))
            gstep = torch.where(al[1:] & al[:-1], gt[1:] - gt[:-1], torch.zeros_like(gt[1:]))
            full = R.GATE_COUNT[task] * R.GATE[task]
            print("\n  %s doubling back (max): ended %s, progress %s (price %s), gates %s (full %s), min step %.2e"
                  % (task, ended.tolist(), a11.ep_terms["progress"].tolist(), R.PROGRESS[task], a11.gate_sum.tolist(),
                     full, float(step.min())))
            self.assertTrue((step >= -1e-12).all(), task)
            self.assertTrue((gstep >= 0).all(), task)
            self.assertTrue(((gstep > 0) & (gstep != R.GATE[task])).sum() == 0, task)   # one gate per payment tick
            for i in range(n):
                if bool(ended[i]):
                    continue
                prog = float(a11.ep_terms["progress"][i])
                self.assertAlmostEqual(prog, float(tr_[:, i].max()), delta=1e-9)
                self.assertGreater(prog, 0.7 * R.PROGRESS[task], (task, i))
                self.assertLessEqual(prog, R.PROGRESS[task] + 1e-6)
                self.assertEqual(float(a11.gate_sum[i]), full, (task, i))
                self.assertEqual(int((gstep[:, i] > 0).sum()), R.GATE_COUNT[task], (task, i))   # one payment per gate
            self.assertFalse(bool(ended.all()), task)

    def test_moving_basin_lines(self):
        """gate_now on the env (the hull placed at the middle of each start segment and before the first row): the
        lines held are exactly those behind the hull, in order."""
        n = 2
        env = C17.make_env("moving_basin", attrs("moving_basin"), n=n)
        env.reset()
        a11 = env._a11
        data = env.robot.data
        for k in range(-1, 3):
            pose = data.root_link_pose_w.clone()
            for i in range(n):
                sc = env._journal_scenarios[i]
                line = a11.route_polyline(sc)
                segs = R.segments_of("moving_basin", sc, J.quarter_turn_xy, line)
                s = 0.5 * segs[0][0] if k < 0 else 0.5 * (segs[k][0] + segs[k][1])
                (x, y), h, _ = route_at(line, s)
                o = env.scene.env_origins[i]
                pose[i, 0], pose[i, 1] = o[0] + x, o[1] + y
                pose[i, 3], pose[i, 4:6], pose[i, 6] = math.cos(0.5 * h), 0.0, math.sin(0.5 * h)
            data.root_link_pose_w = pose
            held = a11.gate_now()
            for i in range(n):
                self.assertEqual(held[i].tolist(), [j <= k for j in range(3)], (k, i))

    def test_moving_basin_route_starts(self):
        n = 8
        env = C17.make_env("moving_basin", attrs("moving_basin", route_starts="on", obs_clock="on"), n=n)
        C17.StartAwareScript(env, [C17.stay] * n)
        env.reset()
        a11 = env._a11
        book = a11.route_book
        print("\n  moving basin route starts: %s" % book)
        self.assertGreater(book["route"], 0)
        self.assertEqual(book["moving_basin"]["versions"], [2])
        speeds = book["moving_basin"]["layout_mover_speed_mps"]
        self.assertEqual(len(speeds), 1)
        self.assertAlmostEqual(speeds[0], 0.24, delta=1e-3)               # 0.08 x top speed ~3.0 m/s (18 item 16)
        self.assertEqual(book["moving_basin"]["mover_speed_over_top"], [0.08])
        for i, ov in a11.start_override.items():
            sc = env._journal_scenarios[i]
            hull = R.hull_at(a11.hull_np, ov[0], ov[1], ov[2])
            held = [R.past_gate(g, hull) for g in R.gates_of("moving_basin", sc, J.quarter_turn_xy)]
            self.assertEqual(a11.gate_paid[i].tolist(), held)              # gates behind the start are not paid
            self.assertTrue(any(held))                                     # every segment lies past row 1
            self.assertGreater(float(a11.clock_offset[i]), 0.0)
        route = a11.summary()["route"]
        self.assertEqual(route["formal_share"], 0.5)
        self.assertEqual(route["gate_count"], 3)
        self.assertEqual(route["starts"]["moving_basin"]["versions"], [2])


OLD_ARRIVAL = ("iceberg", "ring", "forced_crossing")


def arrive_at(env, when):
    """On the route 2.6 m before its end until ``when(a11)`` (seconds), then 1.5 m before it (inside the goal circle)."""
    def pose(sc, left, s=1e9):
        line = env._a11.route_polyline(sc)
        (x, y), h, _ = route_at(line, min(s, route_at(line, 0)[2] - left))
        return x, y, h, 0.0, 0.0

    def plan(t, start, sc):
        if t >= when(env._a11) - 1e-9:
            return pose(sc, 1.5)
        return pose(sc, 2.6, 3.0 * t)
    return plan


def first_outcome(env):
    for _ in range(20000):
        _, _, te, tr, _ = env.step(torch.zeros(1, 2))
        if bool((te | tr).any()):
            return dict(env._a11.last_outcome[0])
    raise AssertionError("no episode end")


class Arrival(unittest.TestCase):
    """2026-12-10 (总管): arrival by task family. Old tasks keep 65 / 60 / 35 (D1-only comparison); new tasks the 06 rule
    65 / 60 / 50 at T_direct / T_std / v2 line, 10 after the v2 line."""

    def test_families_pinned(self):
        self.assertEqual(set(R.NEW_ARRIVAL_TASKS),
                         {"reach", "scatter", "fortress", "moving_basin", "harbour_mission", "station_keeping", "path_hazard"})
        for task in OLD_ARRIVAL:
            self.assertEqual(R.arrival_family(task), "old", task)
        for task in R.NEW_ARRIVAL_TASKS:
            self.assertEqual(R.arrival_family(task), "new", task)
        # every rw_route task is in exactly one family and the old family is exactly the three retrains
        self.assertEqual({t for t in A.ROUTE_TASKS if R.arrival_family(t) == "old"}, set(OLD_ARRIVAL))
        self.assertEqual(R.ARRIVE, (65.0, 60.0, 35.0))
        self.assertEqual((R.ARRIVE_NEW, R.ARRIVE_PAST_V2), ((65.0, 60.0, 50.0), 10.0))
        d, s, v2, x = 10.0, 15.0, 16.0, 26.0
        for task in OLD_ARRIVAL:                        # the old curve, the v2 line plays no part
            for t, v in ((5, 65), (10, 65), (12.5, 62.5), (15, 60), (16.5, 60 - 25 * 1.5 / 11), (20.5, 47.5), (26, 35)):
                self.assertAlmostEqual(R.arrival_for(task, t, d, s, x, v2), v, msg=(task, t))
        for task in R.NEW_ARRIVAL_TASKS:
            for t, v in ((5, 65), (10, 65), (12.5, 62.5), (15, 60), (15.5, 55), (16, 50), (16.001, 49.992), (17, 42), (21, 10), (26, 10)):
                self.assertAlmostEqual(R.arrival_for(task, t, d, s, x, v2), v, msg=(task, t))
            with self.assertRaises(ValueError):
                R.arrival_for(task, 12.0, d, s, x, None)
        self.assertEqual(R.past_v2(17, 16, 16), 10)
        self.assertEqual(R.kext_v2_table()["k_extreme"]["calm"]["0"], 1.6)
        self.assertEqual(R.kext_v2_table()["k_extreme_fortress_calm"], 3.9)
        self.assertEqual((R.required_dwell_s("harbour_mission"), R.required_dwell_s("station_keeping"),
                          R.required_dwell_s("reach")), (5.0, 80.0, 0.0))

    def test_episode_values(self):
        """Full episodes (scripted arrival time): a new task between T_std and the v2 line scores 50..60 and after the
        v2 line 10; an old task at the same times keeps the 65 / 60 / 35 curve (above 35, never 10)."""
        mid = lambda a, v2: 0.5 * (float(a.standard[0]) + v2)
        for task in ("reach", "fortress", "ring"):
            new = R.arrival_family(task) == "new"
            for which in ("mid", "after"):
                extra = dict(TR.ON) if not new else attrs(task)
                env = C17.make_env(task, extra, n=1)

                def v2_of(a, task=task):
                    return a.route_v2_line[0] if new else R.v2_line_s(task, a.lines[0], [])
                when = ((lambda a: mid(a, v2_of(a))) if which == "mid" else (lambda a: v2_of(a) + 2.0))
                C17.StartAwareScript(env, [arrive_at(env, when)])
                env.reset()
                a = env._a11
                t_d = (float(a.lines[0]["standard_time_s"])) / float(a.lines[0]["k_standard"])
                if new:
                    k = 3.9 if task == "fortress" else 1.6                 # calm fixture: v2 calm / fortress column
                    self.assertAlmostEqual(a.route_v2_line[0], k * t_d, places=9)
                else:
                    self.assertIsNone(a.route_v2_line[0])
                o = first_outcome(env)
                self.assertTrue(o["success"], (task, which, o))
                self.assertEqual(o["arrival_family"], "new" if new else "old")
                t = o["time_to_success_s"]
                if new:
                    want = R.arrival_new(t, o["direct_time_s"], o["standard_time_s"], o["v2_line_s"],
                                         o["extreme_time_s"])
                    band = (50.0, 60.0) if which == "mid" else (10.0, 50.0)
                else:
                    want = R.arrival(t, o["direct_time_s"], o["standard_time_s"], o["extreme_time_s"])
                    band = (35.0 + 1e-6, 60.0)
                print("\n  arrival %s %s: t %.2f (T_std %.2f, v2 %s, T_ext %.2f) -> %.3f"
                      % (task, which, t, o["standard_time_s"], o.get("v2_line_s"), o["extreme_time_s"], o["value"]))
                self.assertAlmostEqual(o["value"], want, places=9)
                self.assertGreaterEqual(o["value"], band[0] - 1e-9, (task, which))
                self.assertLessEqual(o["value"], band[1] + 1e-9, (task, which))


if __name__ == "__main__":
    unittest.main(verbosity=2)
