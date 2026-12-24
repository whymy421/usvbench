"""B1 diagnostic start override (tasks/docking/dock_diag_start.py, USVBENCH_DOCK_DIAG_START), CPU tests.

Pure checks (switch parsing, poses, draws), the referee latch on the REAL tensor oracle (a start inside the berth can
never succeed without the entry latch; with it, a boat at rest in the berth succeeds after the 5 s hold), and the
REAL DockingEnv on the stubbed-Isaac CPU harness of test_journal_docking_env.py: unset = the admitted starts; easy /
inside = the diagnostic poses, the certificate stamp, and (inside) the latch on the referee and the estimate twin.

Run: python -B tasks/docking/tests_journal/test_dock_diag_start_20261201.py   (CPU, 1 thread)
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
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
import torch  # noqa: E402

torch.set_num_threads(1)
import test_journal_docking_env as H  # noqa: E402  (installs the Isaac Lab stubs; its tests are not collected here)
from tasks.docking import dock_diag_start as DG  # noqa: E402
from tasks.docking import a11_docking as AD  # noqa: E402
from tasks.docking.journal_contract_torch import DockingEpisodeBatch  # noqa: E402

VAR = "USVBENCH_DOCK_DIAG_START"


class Switch(unittest.TestCase):
    def test_parse(self):
        self.assertIsNone(DG.requested_kind({}))
        self.assertIsNone(DG.requested_kind({VAR: ""}))
        self.assertIsNone(DG.requested_kind({VAR: "  "}))
        self.assertEqual(DG.requested_kind({VAR: "easy"}), "easy")
        self.assertEqual(DG.requested_kind({VAR: "inside"}), "inside")
        # T-20 (2026-12-02) added mid5 / half / full; an unknown name is still refused.
        for k in ("mid5", "half", "full"):
            self.assertEqual(DG.requested_kind({VAR: k}), k)
        with self.assertRaises(ValueError):
            DG.requested_kind({VAR: "far"})
        self.assertEqual(DG.ENV_VAR, VAR)
        st = DG.stamp("easy")
        self.assertTrue(st["diagnostic"])
        self.assertIn("DIAGNOSTIC", st["note"])

    def test_the_evaluator_scanner_finds_the_literal_read(self):
        """eval_protocol refuses an ambient USVBENCH_* variable unless --allow-env names it, and --allow-env only
        takes names the task tree reads literally: the module must read the variable by its literal name."""
        text = (ROOT / "tasks" / "docking" / "dock_diag_start.py").read_text(encoding="utf-8")
        self.assertIn('os.environ.get("USVBENCH_DOCK_DIAG_START"', text)


class Poses(unittest.TestCase):
    def test_easy_is_the_curriculum_easy_start(self):
        for heading, scale in ((0.0, 1.0), (1.0, 1.0), (-2.5, 4.478)):
            centre, opening = (3.0, -2.0), -7.0 * scale
            for i, k in ((0, 0), (5, 0), (7, 3)):
                (x, y), a = DG.pose("easy", centre, heading, opening, scale, 11002, i, k)
                u_y, u_yaw = DG.draws(11002, i, k)
                ref = AD.curriculum_pose(0, centre, heading, opening, scale, u_y, u_yaw)
                self.assertEqual(((x, y), a), ref)
                c, s = math.cos(heading), math.sin(heading)
                xl = c * (x - centre[0]) + s * (y - centre[1])
                yl = -s * (x - centre[0]) + c * (y - centre[1])
                self.assertAlmostEqual(xl, opening - 2.0 * scale)          # 2 s outside the mouth line
                self.assertLessEqual(abs(yl), 0.25 * scale + 1e-12)
                self.assertLessEqual(abs(a - heading), math.radians(10.0) + 1e-12)   # bow at the mouth

    def test_inside_pose(self):
        for heading, scale in ((0.0, 1.0), (0.7, 1.0), (2.0, 4.478)):
            centre = (1.0, 2.0)
            for i, sign in ((0, 1.0), (1, -1.0), (6, 1.0), (9, -1.0)):
                (x, y), a = DG.pose("inside", centre, heading, -7.0, scale, 11002, i, 0)
                self.assertAlmostEqual(math.hypot(x - centre[0], y - centre[1]), 1.5 * scale)
                self.assertAlmostEqual(math.atan2(centre[1] - y, centre[0] - x), heading)   # on the axis, mouth side
                self.assertAlmostEqual(a - heading, sign * math.radians(8.0))

    def test_draws_are_keyed(self):
        self.assertEqual(DG.draws(11002, 3, 1), DG.draws(11002, 3, 1))
        self.assertNotEqual(DG.draws(11002, 3, 1), DG.draws(11002, 4, 1))
        self.assertNotEqual(DG.draws(11002, 3, 1), DG.draws(11002, 3, 2))
        state = __import__("random").getstate()
        DG.draws(1, 2, 3)
        self.assertEqual(state, __import__("random").getstate())          # the global RNG is untouched
        with self.assertRaises(ValueError):
            DG.pose("full", (0.0, 0.0), 0.0, -7.0, 1.0, 1, 0, 0)


def _oracle_at_rest(latch, steps=70, dt=0.1):
    """One row at rest at x = -1.5, yaw 8 deg in a berth (centre 0, heading 0, mouth -7, back 3, half width 1.5)."""
    hull = [(0.6, 0.3), (-0.6, 0.3), (-0.6, -0.3), (0.6, -0.3)]
    o = DockingEpisodeBatch(1, "cpu", hull)
    o.reset([0], [[-1.5, 0.0]], berth=dict(center_x=0.0, center_y=0.0, heading_rad=0.0, opening_x_m=-7.0,
                                           back_x_m=3.0, half_width_m=1.5),
            deadline_s=60.0, hold_s=5.0, position_tolerance_m=2.5, heading_tolerance_rad=math.radians(15.0),
            speed_tolerance_mps=0.3, capsize_angle_rad=1.0, min_heave_m=-1.0, max_heave_m=1.0)
    if latch:
        o.entered[0], o.has_entry[0], o.entry_time[0] = True, True, 0.0
    yaw = math.radians(8.0)
    f64 = torch.float64
    state = {"com": torch.tensor([[-1.5, 0.0, 0.0]], dtype=f64),
             "quat": torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]], dtype=f64),
             "lin": torch.zeros((1, 3), dtype=f64), "ang": torch.zeros((1, 3), dtype=f64),
             "water": torch.zeros(1, dtype=f64), "nominal": torch.zeros(1, dtype=f64)}
    for n in range(1, steps + 1):
        code = int(o.step(n * dt, state)[0])
        if code:
            return code, n * dt, o
    return 0, steps * dt, o


class Latch(unittest.TestCase):
    def test_inside_start_needs_the_latch(self):
        code, t, o = _oracle_at_rest(latch=False)
        self.assertEqual(code, 0)                    # 7 s at rest in the berth: no crossing, no latch, no success
        self.assertFalse(bool(o.entered[0]))
        code, t, o = _oracle_at_rest(latch=True)
        self.assertNotEqual(code, 0)
        self.assertTrue(bool(o.success[0]))
        self.assertAlmostEqual(t, 5.1, places=6)      # hold starts at the first sample (0.1 s), 5 s later
        res = o.last_completed[0]
        self.assertTrue(res["berth_entry_latched"])
        self.assertEqual(res["berth_entry_time_s"], 0.0)


class RealEnv(unittest.TestCase):
    def setUp(self):
        self._old = os.environ.pop(VAR, None)

    def tearDown(self):
        os.environ.pop(VAR, None)
        if self._old is not None:
            os.environ[VAR] = self._old

    def _env(self, kind):
        if kind is None:
            os.environ.pop(VAR, None)
        else:
            os.environ[VAR] = kind
        env = H.make_env("blueboat_v2")
        env.reset()
        return env

    @staticmethod
    def _poses(env):
        pose = env.robot.data.root_link_pose_w.to(torch.float64)
        xy = (pose[:, :2] - env.scene.env_origins[:, :2].to(torch.float64))
        w, z = pose[:, 3], pose[:, 6]
        return xy, torch.atan2(2.0 * w * z, 1.0 - 2.0 * z * z)

    def test_unset_keeps_the_admitted_starts(self):
        env = self._env(None)
        self.assertIsNone(env._jd_diag_start)
        self.assertNotIn("diagnostic_start", env.docking_level_table)
        xy, yaw = self._poses(env)
        for i in range(env.num_envs):
            s = env._jd_scenarios[i]
            self.assertAlmostEqual(float(xy[i, 0]), s.start_xy[0], places=4)
            self.assertAlmostEqual(float(xy[i, 1]), s.start_xy[1], places=4)
        self.assertFalse(bool(env._jd_oracle.entered.any()))

    def test_easy(self):
        env = self._env("easy")
        self.assertEqual(env.docking_level_table["diagnostic_start"]["kind"], "easy")
        xy, yaw = self._poses(env)
        for i in range(env.num_envs):
            b, h = env._jd_scenarios[i].berth, float(env._jd_heading[i])
            (x, y), a = DG.pose("easy", b["center_xy"], h, float(b["opening_x_m"]), env._jd_scale, int(env.cfg.seed),
                                i, int(env._jd_task_episode[i]))
            self.assertAlmostEqual(float(xy[i, 0]), x, places=4)
            self.assertAlmostEqual(float(xy[i, 1]), y, places=4)
            self.assertAlmostEqual(math.remainder(float(yaw[i]) - a, 2 * math.pi), 0.0, places=5)
            # the referee's own berth frame puts it outside the mouth line
            lx = (math.cos(h) * (x - float(env._jd_oracle.cx[i])) + math.sin(h) * (y - float(env._jd_oracle.cy[i])))
            self.assertLess(lx, float(env._jd_oracle.opening[i]))
        self.assertFalse(bool(env._jd_oracle.entered.any()))         # easy: the boat must still enter

    def test_inside_sets_the_latch(self):
        env = self._env("inside")
        self.assertEqual(env.docking_level_table["diagnostic_start"]["kind"], "inside")
        xy, yaw = self._poses(env)
        for i in range(env.num_envs):
            b, h = env._jd_scenarios[i].berth, float(env._jd_heading[i])
            c = b["center_xy"]
            self.assertAlmostEqual(math.hypot(float(xy[i, 0]) - c[0], float(xy[i, 1]) - c[1]), 1.5 * env._jd_scale,
                                   places=4)
        self.assertTrue(bool(env._jd_oracle.entered.all()))
        self.assertTrue(bool(env._jd_oracle.has_entry.all()))
        if env._jd_memory is not None:
            self.assertTrue(bool(env._jd_memory.entered.all()))
        # the latch is set again on later resets (rows that finish and restart)
        env._reset_idx(torch.tensor([1]))
        self.assertTrue(bool(env._jd_oracle.entered[1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
