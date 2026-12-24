"""Narrow gate (forced_crossing) mix_d2 command line (总管 12-10), CPU dry-run preflight only (no simulator, nothing
written).

- forced_crossing --mixture-mode d1_d2 WITHOUT --mixture-no-dynamic is refused (its exam has no intruder cell,
  journal_config.py MAIN_TABLE_HAZARD_EXCLUSIONS);
- with it: block 17 = calm 5 / 6 suites without dynamic, dynamic_wired false, no dynamic token, and the plan's own
  schedule (rebuilt from the plan's mixture stamp) has zero dynamic episodes;
- --mixture-no-dynamic is refused off forced_crossing (iceberg, reach: reach mixes dynamic again, 总管 12-10 evening)
  and without d1_d2.
Run: python -B tasks/hazard_nav/test_fc_mix_cli.py   (CPU, 1 thread)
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

TM = C17.importlib.import_module(C17.S.ROOT + "._shared.conditions.training_mixture")
CMD = list(C17.BASE) + ["--mixture-mode", "d1_d2", "--mixture-no-dynamic"]
SIX = ["waves", "wind", "current", "actuator", "perception", "appearing"]


class FcMixCli(unittest.TestCase):
    def refused(self, args, task, why):
        with self.assertRaises(C17.T.TrainingRefusal) as e:
            C17.preflight(*args, task="journal:" + task)
        self.assertIn(why, str(e.exception))

    def test_fc_command_schedule_has_zero_dynamic_episodes(self):
        plan = C17.preflight(*CMD, task="journal:forced_crossing")
        mix = plan["mixture"]
        self.assertEqual((mix["mode"], mix["block_length"], mix["calm_slots"]), ("d1_d2", 17, 5))
        self.assertEqual(mix["suites"], SIX)
        self.assertIs(mix["dynamic_wired"], False)
        self.assertFalse(any(str(t).startswith("dynamic=") for t in plan.get("condition_tokens") or ()))
        # the plan's mixture, rebuilt from the plan's own fields, is the one the run uses (same digest), and its
        # schedule has no dynamic episode for 8 envs x 680 episodes (40 blocks)
        m = TM.TrainingMixture(seed=int(mix["seed"]), task=mix["task"], vessel=mix["vessel"],
                               appearing_wired=True, purpose=mix["purpose"], mode="d1_d2",
                               hazard_rule=mix["hazard_rule"], dynamic_wired=False)
        self.assertEqual(m.digest(), mix["mixture_sha256"])
        for env in range(8):
            for episode in range(680):
                self.assertNotEqual(m.component(env, episode), "dynamic")
                self.assertEqual(m.hazard_dose("dynamic", env, episode), 0)

    def test_fc_d1_d2_without_no_dynamic_is_refused(self):
        self.refused([a for a in CMD if a != "--mixture-no-dynamic"], "forced_crossing", "needs --mixture-no-dynamic")

    def test_no_dynamic_off_fc_or_without_d1_d2_is_refused(self):
        self.refused(CMD, "iceberg", "--mixture-no-dynamic is defined for")
        self.refused(CMD, "reach", "--mixture-no-dynamic is defined for")
        self.refused([a for a in CMD if a not in ("--mixture-mode", "d1_d2")], "forced_crossing",
                     "--mixture-no-dynamic is defined for")

    def test_reach_d1_d2_mixes_dynamic_on_this_branch(self):
        """No stale reach rule: reach d1_d2 without --mixture-no-dynamic is NOT refused for want of the flag."""
        try:
            plan = C17.preflight(*[a for a in CMD if a != "--mixture-no-dynamic"], task="journal:reach")
        except C17.T.TrainingRefusal as exc:
            self.assertNotIn("needs --mixture-no-dynamic", str(exc))
        else:
            self.assertNotIn("dynamic_wired", plan["mixture"])
            self.assertIn("dynamic", plan["mixture"]["suites"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
