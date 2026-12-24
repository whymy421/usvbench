"""Reach mix_d2 command line, CPU dry-run preflight only (no simulator, nothing written).

总管 12-10 evening (史进 "考的掺，不考的不掺": the reach exam tests dynamic D3/D4): reach d1_d2 mixes dynamic AND
appearing, like iceberg. The plan has block 20 = calm 6 / 7 suites with dynamic; --mixture-no-dynamic is refused on
reach (NO_DYNAMIC_TASKS is empty on this branch).
Run: python -B tasks/hazard_nav/test_reach_mix_cli.py   (CPU, 1 thread)
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["USVBENCH_SA_RULE"] = "state_anchored_v4"     # the campaign rule (as test_train_mix_d2_env.py)
os.environ["USVBENCH_REFEREE"] = "vnext"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a11_curriculum_t17 as C17  # noqa: E402

BASE = list(C17.BASE)
BASE[BASE.index("--a11-rw-progress-clawback") + 1] = "off"
BASE[BASE.index("--budget-timesteps") + 1] = "32000"
CMD = BASE + ["--a11-rw-arrive", "on", "--mixture-mode", "d1_d2"]


class ReachMixCli(unittest.TestCase):
    def test_reach_command_mixes_dynamic(self):
        plan = C17.preflight(*CMD, task="journal:reach")
        mix = plan["mixture"]
        self.assertEqual((mix["mode"], mix["block_length"], mix["calm_slots"]), ("d1_d2", 20, 6))
        self.assertIn("dynamic", mix["suites"])
        self.assertIn("appearing", mix["suites"])
        self.assertNotIn("dynamic_wired", mix)                 # the default spec, byte-identical to iceberg's form
        self.assertEqual(plan["a11"]["switches"]["rw_arrive"], "on")

    def test_no_dynamic_flag_is_refused_on_reach(self):
        with self.assertRaises(C17.T.TrainingRefusal) as e:
            C17.preflight(*CMD, "--mixture-no-dynamic", task="journal:reach")
        self.assertIn("--mixture-no-dynamic is defined for", str(e.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
