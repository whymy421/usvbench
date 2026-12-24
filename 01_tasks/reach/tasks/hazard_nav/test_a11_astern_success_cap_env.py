"""rw_astern_success_cap, the env's own refusal (review REVIEW_astern_cap_20261211T215310Z.md condition 2): A11HazardNav
refuses the cap on a task outside ASTERN_SUCCESS_CAP_TASKS by itself (not only the trainer preflight). On the reach line
ASTERN_SUCCESS_CAP_TASKS = ARRIVE_TASKS = reach. CPU stub env (tasks/hazard_nav/test_a11_curriculum_t17.make_env).
Run: python -B tasks/hazard_nav/test_a11_astern_success_cap_env.py   (CPU, 1 thread)
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a11_curriculum_t17 as C17  # noqa: E402

A = C17.A
CAP_ON = {"rw_terminal": "tiers5", "rw_astern_event": "vnext", "rw_astern_success_cap": "on",
          A.PROGRESS_GAMMA_FIELD: 0.9995}


class EnvRefusal(unittest.TestCase):
    def test_reach_builds_with_the_cap(self):
        self.assertEqual(A.ASTERN_SUCCESS_CAP_TASKS, ("reach",))
        env = C17.make_env("reach", CAP_ON, n=2)
        self.assertTrue(env._a11.success_cap_on)
        self.assertEqual(env._a11.switches["rw_astern_success_cap"], "on")

    def test_other_hazard_nav_tasks_refuse_the_cap(self):
        for task in ("ring", "forced_crossing", "scatter"):
            with self.assertRaises(A.A11Error) as e:
                C17.make_env(task, CAP_ON, n=2)
            self.assertIn("rw_astern_success_cap", str(e.exception), task)

    def test_cap_off_builds_on_other_tasks(self):
        env = C17.make_env("ring", dict(CAP_ON, rw_astern_success_cap="off"), n=2)
        self.assertFalse(env._a11.success_cap_on)


if __name__ == "__main__":
    unittest.main(verbosity=2)
