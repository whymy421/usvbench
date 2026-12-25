"""Route starts of the fortress (route_starts on, rw_route max; 2026-12-22): CPU tests on the stage-1 harness, as the moving
basin's in test_a11_route_more.py. Run: python -B tasks/hazard_nav/test_a11_fortress_starts.py"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a11_route_more as TM  # noqa: E402
import numpy as np  # noqa: E402

C17, S, J, R, attrs = TM.C17, TM.S, TM.J, TM.R, TM.attrs


def make(n, starts="on"):
    env = C17.make_env("fortress", attrs("fortress", route_starts=starts, obs_clock="on"), n=n)
    C17.StartAwareScript(env, [C17.stay] * n)
    env.reset()
    return env


class FortressStarts(unittest.TestCase):
    def test_draws(self):
        """Each region: the hull wholly between its walls, CLEARANCE_M from every pillar, heading and speed in range."""
        env = make(4)
        a11 = env._a11
        mod = C17.importlib.import_module(S.ROOT + ".hazard_nav.a11_hazard_nav")
        rng = np.random.default_rng(5)
        for i in range(4):
            sc = env._journal_scenarios[i]
            f, o, c = a11.scenario_field(sc)[:3]
            rem = lambda xy: mod._bilinear_np(f, o, c, xy)  # noqa: E731
            line = a11.route_polyline(sc)
            gates = R.gates_of("fortress", sc, J.quarter_turn_xy)
            arcs = R.segments_of("fortress", sc, J.quarter_turn_xy, line)
            self.assertEqual(len(arcs), 3)
            self.assertEqual(arcs[0][0], 0.0)
            self.assertEqual([a[1] for a in arcs[:2]], [a[0] for a in arcs[1:]])     # no gap, no overlap
            slots = list(sc.static_slots)
            cs, rs = np.asarray(sc.centers)[slots], np.asarray(sc.radii)[slots]
            for k, arc in enumerate(arcs):
                got = [R.draw_start(rng, line, sc, a11.hull_np, gates, rem, arc=arc, region=k) for _ in range(20)]
                self.assertGreaterEqual(sum(g is not None for g in got), 18, (i, k))
                for g in got:
                    if g is None:
                        continue
                    hull = R.hull_at(a11.hull_np, g[0], g[1], g[2])
                    self.assertGreaterEqual(R.hull_clearance(hull, cs, rs), R.CLEARANCE_M - 1e-9)
                    self.assertEqual([R.past_gate(gt, hull) for gt in gates], [j < k for j in range(2)], (i, k))
                    self.assertGreaterEqual(math.hypot(g[0] - sc.goal_xy[0], g[1] - sc.goal_xy[1]),
                                            float(sc.goal_radius_m) + R.GOAL_MARGIN_M - 1e-9)
                    self.assertTrue(0.0 <= g[3] <= R.SPEED_MPS)
                    self.assertGreater(g[4], 0.0)

    def test_env_reset(self):
        """The env's own reset: gates behind the start count as passed and unpaid, the clock is set forward, the book adds up."""
        n = 24
        env = make(n)
        a11, book = env._a11, env._a11.route_book
        print("\n  fortress route starts: %s" % book)
        self.assertGreater(book["route"], 0)
        self.assertGreater(book["formal"], 0)
        self.assertEqual(book["no_point"], 0)
        self.assertEqual(book["formal"] + book["route"] + book["intruder_formal"], n)
        self.assertEqual(sum(book["segments"]), book["route"])
        self.assertTrue(all(v > 0 for v in book["segments"]), book["segments"])
        self.assertEqual(len(a11.start_override), book["route"])
        for i in range(n):
            sc = env._journal_scenarios[i]
            ov = a11.start_override.get(i)
            if ov is None:
                self.assertEqual(float(a11.clock_offset[i]), 0.0)
                self.assertEqual(a11.gate_paid[i].tolist(), [False, False])
                continue
            hull = R.hull_at(a11.hull_np, ov[0], ov[1], ov[2])
            held = [R.past_gate(g, hull) for g in R.gates_of("fortress", sc, J.quarter_turn_xy)]
            self.assertEqual(a11.gate_paid[i].tolist(), held)
            self.assertGreaterEqual(float(a11.clock_offset[i]), 0.0)
            if held[0]:
                self.assertGreater(float(a11.clock_offset[i]), 0.0)
        route = a11.summary()["route"]
        self.assertEqual(route["formal_share"], 0.6)
        self.assertEqual(route["gate_count"], 2)

    def test_shares(self):
        """Many draws of the task's own rule: 40 % part-way, a third of them in each region (no simulator state used)."""
        env = make(4)
        a11 = env._a11
        built = a11.scenario_field(env._journal_scenarios[0])          # one scene: its field once
        a11.scenario_field = lambda scenario: built
        ids, scen = [0] * 1500, [env._journal_scenarios[0]] * 1500
        before = dict(a11.route_book, segments=list(a11.route_book.get("segments", [0, 0, 0])))
        a11.route_draw_starts(ids, range(100, 1600), scen, np.zeros((1500, 2)), np.zeros(1500))
        book = a11.route_book
        part = (book["route"] - before["route"]) / 1500.0
        self.assertAlmostEqual(part, 0.4, delta=0.05)
        seg = np.asarray(book["segments"]) - np.asarray(before["segments"])
        self.assertTrue(bool((np.abs(seg / seg.sum() - 1.0 / 3.0) < 0.07).all()), seg.tolist())

    def test_off(self):
        env = make(8, starts="off")
        self.assertEqual(env._a11.start_override, {})
        self.assertEqual(env._a11.clock_offset.tolist(), [0.0] * 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
