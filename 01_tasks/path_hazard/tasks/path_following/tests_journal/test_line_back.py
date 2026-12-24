"""A11 v18 (2026-12-08): the way back to the line (rw_line back_in / back_out / back_max) and the off-line training
starts (start_off). CPU, the stub simulator of the F3 tests. Run: python -B test_line_back.py"""
from __future__ import annotations

import math
import types
import unittest

import numpy as np
import torch

import test_line_rule as L
from test_line_rule import A, DT, F, H, LR, PF, WithRule, make_cfg

NEW = {"back_in": "0.5", "back_out": "0.75", "back_max": "20", "start_off": "0.2"}


def track(points, back_max=20.0, wait=False, route=((0.0, 0.0), (30.0, 0.0))):
    """(closer, farther, tracker) of a polyline walked in 2 cm steps beside one segment."""
    t = LR.LineTracker(1, len(route) - 1)
    t.back_max = back_max
    r = torch.tensor([route], dtype=torch.float64)
    p = torch.tensor([points[0]], dtype=torch.float64)
    t.reset([0], r, 2.0, p)
    t.wait[0] = wait
    closer = farther = 0.0
    for q in points[1:]:
        q = torch.tensor([q], dtype=torch.float64)
        n = max(1, int(math.ceil(float(torch.linalg.vector_norm(q - p)) / 0.02)))
        last = p
        for k in range(1, n + 1):
            b = p + (q - p) * k / n
            t.step(torch.ones(1, dtype=torch.bool), last, b, torch.tensor([1]), torch.tensor([False]),
                   torch.tensor([DT], dtype=torch.float64))
            closer += float(t.tick_back[0])
            farther += float(t.tick_away[0])
            last = b
        p = q
    return closer, farther, t


class Way(unittest.TestCase):
    def test_inside_the_band_is_free(self):
        c, f, _ = track([(0, 0), (5, 1.9), (10, -1.9), (15, 0)])
        self.assertEqual((c, f), (0.0, 0.0))

    def test_only_the_outside_part_counts(self):
        c, f, _ = track([(5, 0), (5, 6), (5, 0)])
        self.assertAlmostEqual(f, 4.0, places=6)
        self.assertAlmostEqual(c, 4.0, places=6)

    def test_parallel_drift_is_free(self):
        c, f, _ = track([(2, 5), (20, 5)])
        self.assertAlmostEqual(c + f, 0.0, places=9)

    def test_past_the_end_is_away(self):
        c, f, _ = track([(25, 1), (40, 1)])
        self.assertAlmostEqual(f, math.hypot(10, 1) - 2.0, places=6)

    def test_far_is_bounded_and_every_loop_loses(self):
        c, f, _ = track([(5, 0), (5, 40), (5, 0)])
        self.assertAlmostEqual(f, 20.0, places=6)
        self.assertAlmostEqual(c, 20.0, places=6)
        rng = np.random.default_rng(1)
        for _ in range(5):
            pts = [(15.0, 0.0)] + [tuple(v) for v in rng.uniform((-20, -30), (50, 30), (12, 2))] + [(15.0, 0.0)]
            c, f, _ = track(pts)
            self.assertAlmostEqual(c, f, places=6)                 # closed loop: in = out
            self.assertLess(0.5 * c - 0.75 * f, 0.0)

    def test_off_by_default(self):
        c, f, _ = track([(5, 0), (5, 6), (5, 0)], back_max=0.0)
        self.assertEqual((c, f), (0.0, 0.0))

    def test_wait_counts_from_the_band(self):
        _, _, t = track([(3, 4), (3, 3)], wait=True)
        self.assertEqual((float(t.distance[0]), float(t.off_distance[0])), (0.0, 0.0))
        self.assertTrue(bool(t.wait[0]))
        _, _, t = track([(3, 4), (3, 0), (13, 0)], wait=True)
        self.assertAlmostEqual(float(t.distance[0]), 12.0, places=6)
        self.assertAlmostEqual(float(t.off_distance[0]), 0.0, places=9)
        _, _, t = track([(3, 4), (3, 0), (3, 4)], wait=True)        # left again after the band: counted as always
        self.assertAlmostEqual(float(t.off_distance[0]), 2.0, places=6)
        _, _, t = track([(3, 4), (3, 0)])
        self.assertAlmostEqual(float(t.off_distance[0]), 2.0, places=6)


class Mix:
    """Stand-in mixture: a fixed cycle of five components."""
    def __init__(self):
        from fractions import Fraction
        self.w = {"dynamic": Fraction(1, 10), "appearing": Fraction(1, 10)}

    def weights(self):
        return self.w

    def component(self, env, episode):
        return ("dynamic", "appearing", "calm", "current", "wind")[(env + episode) % 5]


class Starts(WithRule):
    def env(self, n=1, **extra):
        cfg = make_cfg(n)
        cfg.rw_terminal, cfg.rw_line, cfg.obs_line, cfg.obs_clock = "tiers5", "on", "on", "on"
        cfg.line_params = dict(NEW, **extra)
        return F.make_env(cfg)

    def draws(self, a11, n, episodes):
        out = []
        for e in range(episodes):
            for i in range(n):
                lay = F.jpf.journal_layout("blueboat_v2", a11.env._journal_tier, 42, i, e)
                r = F.jpf.route_of(lay)
                s, h, b = [list(map(float, lay.start))], [float(lay.start_heading_rad)], [list(map(float, lay.bounds_m))]
                off = a11.training_starts([0], [e * n + i], [r], s, h, b)[0]
                out.append((off, np.asarray(r, float), s[0], h[0], b[0], lay))
        return out

    def test_share_sides_distance_bounds(self):
        a11 = self.env()._a11
        rows = self.draws(a11, 40, 25)
        on = [r for r in rows if r[0]]
        self.assertTrue(0.16 < len(on) / len(rows) < 0.24, len(on))
        left, heads = 0, []
        for off, r, s, h, b, lay in rows:
            d = (r[1] - r[0]) / np.linalg.norm(r[1] - r[0])
            w = np.asarray(s) - r[0]
            lateral, along = d[0] * w[1] - d[1] * w[0], float(w @ d)
            if not off:
                self.assertEqual(s, [float(v) for v in lay.start])
                self.assertEqual(h, float(lay.start_heading_rad))
                continue
            self.assertTrue(2.0 - 1e-9 <= abs(lateral) <= 4.0 + 1e-9)
            self.assertTrue(-1e-9 <= along <= 0.5 * np.linalg.norm(r[1] - r[0]) + 1e-9)
            self.assertTrue(b[0] < s[0] < b[1] and b[2] < s[1] < b[3])
            left += lateral > 0
            heads.append(h)
        self.assertTrue(0.35 < left / len(on) < 0.65, left / len(on))
        self.assertTrue(min(heads) < -2.0 and max(heads) > 2.0)
        print("\n  off-line starts %d of %d, left %d, no room %d" % (len(on), len(rows), left,
                                                                  a11.line_counts["offline_start_no_room"]))

    def test_never_on_obstacle_episodes(self):
        env = self.env(start_off="0.5")
        a11 = env._a11
        old, env._conditions = env._conditions, types.SimpleNamespace(training_mixture=Mix())
        try:
            lay = F.jpf.journal_layout("blueboat_v2", env._journal_tier, 42, 0, 0)
            r, got = F.jpf.route_of(lay), {}
            for e in range(2000):
                s, h, b = [[0.0, 0.0]], [0.0], [list(map(float, lay.bounds_m))]
                off = a11.training_starts([0], [e], [r], s, h, b)[0]
                got.setdefault(Mix().component(0, e), []).append(off)
        finally:
            env._conditions = old
        self.assertFalse(any(got["dynamic"]) or any(got["appearing"]))
        self.assertTrue(0.58 < np.mean(got["calm"]) < 0.67, np.mean(got["calm"]))     # 0.5 / 0.8

    def test_off_means_the_official_start(self):
        for extra in ({"start_off": "0"},):
            a11 = self.env(**extra)._a11
            s, h = [[1.0, 2.0]], [0.3]
            self.assertIsNone(a11.training_starts([0], [0], [np.zeros((5, 2))], s, h, [[0, 1, 0, 1]]))
            self.assertEqual((s, h), ([[1.0, 2.0]], [0.3]))
        a11 = self.env(start_off="0.5")._a11
        a11.validating = True
        self.assertIsNone(a11.training_starts([0], [0], [np.zeros((5, 2))], [[1.0, 2.0]], [0.3], [[0, 1, 0, 1]]))

    def test_episode_from_an_offline_start_can_succeed(self):
        n = 12
        env = self.env(n, start_off="0.5")

        def plan(t, inf):                                            # official start pose is replaced by the script
            return H.plan_path(lambda q: q["route"], L.fast)(t, inf)
        H.Script(env, [plan] * n, L.info)
        env.reset()
        flagged = list(env._a11.offline_start)
        self.assertTrue(any(flagged) and not all(flagged))
        self.assertEqual(flagged, env._journal_oracle.line.wait.tolist())
        for i, off in enumerate(flagged):
            gap = float(torch.linalg.vector_norm(env._journal_oracle.previous_xy[i] - env._journal_oracle.route[i, 0]))
            self.assertEqual(gap > 1.9, off)
        done = [False] * n
        for _ in range(4000):
            _, _, te, tr, _ = env.step(torch.zeros(n, 2))
            done = [a or b for a, b in zip(done, (te | tr).tolist())]
            if all(done):
                break
        counts = env._a11.summary()["line_rule"]
        self.assertGreaterEqual(counts["offline_starts_ended"], sum(flagged))
        self.assertGreaterEqual(counts["offline_start_successes"], sum(flagged))

    def test_reward_out_and_back(self):
        env = self.env(1, start_off="0", off_rate="0", off_cap="0")

        def plan(t, inf):                                            # on leg 1 at 5 m: out to 5 m and back
            (ax, ay), (bx, by) = inf["route"][0], inf["route"][1]
            ll = math.hypot(bx - ax, by - ay)
            ux, uy = (bx - ax) / ll, (by - ay) / ll
            e = min(t, 5.0) if t < 8 else max(0.0, 13.0 - t)
            return ax + ux * 5 - uy * e, ay + uy * 5 + ux * e, math.atan2(uy, ux), 0.0, 0.0
        H.Script(env, [plan], L.info)
        env.reset()
        for _ in range(int(14.0 / DT)):
            env.step(torch.zeros(1, 2))
        self.assertAlmostEqual(float(env._a11.ep_terms["offline"][0]), 0.75 * 3.0, places=4)
        self.assertAlmostEqual(float(env._a11.ep_terms["progress"][0]) - 0.5 * float(env._journal_oracle.line.paid[0]),
                               0.5 * 3.0, places=4)


class Refuse(unittest.TestCase):
    def test_numbers(self):
        for bad in ({"back_in": 0.8, "back_out": 0.5}, {"start_off": 0.6}, {"back_in": 0.5}):
            with self.assertRaises(A.A11Error, msg=str(bad)):
                PF.check_line_params(bad)

    def test_trainer_takes_them(self):
        text = ",".join("%s=%s" % kv for kv in NEW.items())
        blk = H.preflight(L.TASK, "blueboat", L.TRAIN + ["--a11-line-params", text])["a11"]
        self.assertEqual(blk["line_params"], NEW)


if __name__ == "__main__":
    unittest.main(verbosity=2)