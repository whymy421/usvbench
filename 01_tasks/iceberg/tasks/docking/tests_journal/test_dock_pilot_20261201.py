"""Docking pilot 2026-12-01 (rw_dock_hold, dock_curriculum): pure checks of the start geometry, the mix, the
promotion rule, the switch tables and the offline return ordering of the reward the pilot trains with."""
import importlib.util
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class DockPilot(unittest.TestCase):
    def setUp(self):
        import tasks.docking.a11_docking as D
        import tasks._shared.ppo_vnext_a11 as A
        self.D, self.A = D, A

    def test_switch_tables(self):
        A = self.A
        for name in ("rw_dock_hold", "dock_curriculum"):
            self.assertIn(name, A.SWITCHES)
            self.assertEqual(A.DEFAULTS[name], "off")
            self.assertIn(name, A.CARRIES["docking"])
            self.assertEqual(A.FAMILY_ONLY[name], ("docking",))
            self.assertNotIn(name, A.OBS_SWITCHES)          # the evaluator never replays it
        T = _load("a11_cli", "scripts/ppo_vnext_a11.py")
        for name in ("rw_dock_hold", "dock_curriculum"):
            self.assertEqual(T.STAGE3_VALUES[name], A.SWITCHES[name])

    def test_easy_and_half_pose(self):
        D = self.D
        # berth heading 0, centre (10, 5), mouth at x = -7 (scale 1): easy start 2 m outside the mouth on the axis
        (x, y), yaw = D.curriculum_pose(0, (10.0, 5.0), 0.0, -7.0, 1.0, 0.5, 0.5)
        self.assertAlmostEqual(x, 10.0 - 9.0)
        self.assertAlmostEqual(y, 5.0)
        self.assertAlmostEqual(yaw, 0.0)
        (x, y), yaw = D.curriculum_pose(0, (0.0, 0.0), 0.0, -7.0, 1.0, 1.0, 1.0)
        self.assertAlmostEqual(y, 0.25)
        self.assertAlmostEqual(yaw, math.radians(10.0))
        # half start: x = -13, yaw points at the mouth centre (+- 25 deg)
        (x, y), yaw = D.curriculum_pose(1, (0.0, 0.0), 0.0, -7.0, 1.0, 1.0, 0.5)
        self.assertAlmostEqual(x, -13.0)
        self.assertAlmostEqual(y, 1.5)
        self.assertAlmostEqual(yaw, math.atan2(-1.5, 6.0))
        # rotated berth and scale 4.478: easy start stays on the axis 2 s outside the mouth
        s, h = 4.478, 1.0
        (x, y), yaw = D.curriculum_pose(0, (0.0, 0.0), h, -7.0 * s, s, 0.5, 0.5)
        self.assertAlmostEqual(math.hypot(x, y), 9.0 * s)
        self.assertAlmostEqual(math.atan2(-y, -x), h)
        self.assertAlmostEqual(yaw, h)

    def test_mix_and_promotion(self):
        D = self.D
        self.assertEqual([D.curriculum_kind(u, 0) for u in (0.1, 0.79, 0.81)], [0, 0, 2])
        self.assertEqual([D.curriculum_kind(u, 1) for u in (0.1, 0.5, 0.9)], [0, 1, 2])
        self.assertEqual([D.curriculum_kind(u, 2) for u in (0.1, 0.5, 0.9)], [1, 2, 2])
        self.assertFalse(D.promote([True] * 127, 0))
        self.assertTrue(D.promote([True] * 128, 0))
        self.assertFalse(D.promote([True] * 64 + [True] * 47 + [False] * 17, 0))
        self.assertTrue(D.promote([False] * 50 + [True] * 48 + [False] * 16 + [True] * 48 + [False] * 16, 0))

    def test_offline_return_ordering(self):
        """The pilot reward (tiers5, Phi = 15 p_path + 5 f, clawback on, time cost 2 over T_lim): discounted returns of
        park-outside / enter-no-hold / crash at the mouth / on-time success keep the outcome order (GPT 12-01 table)."""
        gamma = 0.8 ** (1.0 / 440.0)                 # 10 Hz, N = 440 (44 s)
        def tc(m):                                   # time cost 2 x dt / T_lim per step, discounted over m steps
            return (2.0 / 440.0) * (1.0 - gamma ** m) / (1.0 - gamma)
        # clawback on: the potential is 0 at the start and at the true end, so shaping sums to exactly 0
        park = -5.0 * gamma ** 439 - tc(440)
        no_hold = -5.0 * gamma ** 439 - tc(440)
        crash = -61.0 * gamma ** 79 - tc(80)
        success = 60.0 * gamma ** 144 - tc(95)
        self.assertGreater(success, 40.0)
        self.assertGreater(success, park)
        self.assertGreater(park, crash)
        self.assertLess(crash, -48.0)
        self.assertAlmostEqual(success, 55.35, places=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
