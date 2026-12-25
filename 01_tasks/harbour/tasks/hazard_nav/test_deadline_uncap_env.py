"""Deadline uncap (owner decision 2026-11-26) on the REAL HazardNavEnv (journal_test_support stub DirectRLEnv), CPU.

Run: python -B tasks/hazard_nav/test_deadline_uncap_env.py   (CPU, 1 thread; about two minutes)

WAM-V reach, current D4 (k_extreme 5.3 > 2 x U_top = 4.518, so the v-next extreme time passes the frozen deadline):
* referee v-next ($USVBENCH_REFEREE=vnext): the env cfg's episode cap = max(plan max deadline, largest table extreme)
  > the plan max deadline; the contract twin's deadline = the runtime cap >= the extreme time > the frozen deadline;
  a parked ship (no thrust, integrator off) runs PAST the frozen deadline to the runtime cap and ends there with the
  timeout code; the D7 row (D0: no live intruder) does not raise;
* referee v1 (unset): episode cap = the plan max deadline, twin deadline = the frozen deadline, the episode ends at the
  frozen deadline (old behaviour); the v1 helper returns the frozen value itself;
* A11 lines under v-next are the uncapped table extreme, under v1 the old option-甲 lines (unchanged).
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
import torch  # noqa: E402

torch.set_num_threads(1)
import journal_test_support as S  # noqa: E402

RESTORE = S.install_isaaclab_stubs()
FAM = S.load_family()
import importlib  # noqa: E402

R = importlib.import_module(S.ROOT + "._shared.journal_referee_vnext")
A = importlib.import_module(S.ROOT + "._shared.ppo_vnext_a11")
DT = FAM.plans.CONTROL_DT_S
TASK, VESSEL, TOKENS = "reach", "wamv_vrx_v2_opt1", ("current=D4",)
TIMEOUT = int(FAM.contracts.TerminationReason.TIMEOUT)


class _Referee:
    def __init__(self, value):
        self.value, self.saved = value, os.environ.get(R.REFEREE_ENV)

    def __enter__(self):
        if self.value is None:
            os.environ.pop(R.REFEREE_ENV, None)
        else:
            os.environ[R.REFEREE_ENV] = self.value

    def __exit__(self, *exc):
        if self.saved is None:
            os.environ.pop(R.REFEREE_ENV, None)
        else:
            os.environ[R.REFEREE_ENV] = self.saved


def build(referee):
    with _Referee(referee):
        pool = S.admitted_pool(FAM, TASK, VESSEL, num_envs=1, episodes=(0, 1, 2))
        cfg = S.journal_cfg(FAM, TASK, VESSEL, tokens=TOKENS, num_envs=1, pool=pool)
        env = S.make_env(FAM, cfg)
    env.robot.integrate = lambda dt: None            # parked at the spawn pose: no drift, no contact, no bounds exit
    return cfg, env


def first_episode(env, limit_steps):
    """Steps (after the ONE env.reset() of the test) until row 0's first episode ends; (control steps, code)."""
    actions = torch.zeros((1, 2))
    for k in range(1, limit_steps + 1):
        _, _, te, tr, _ = env.step(actions)
        if bool(te[0]) or bool(tr[0]):
            return k, int(env.termination_reason[0])
    raise AssertionError("no episode end within %d steps" % limit_steps)


class DeadlineUncapEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = R.load_table()

    def test_vnext_runs_to_the_extreme_time_past_the_frozen_deadline(self):
        cfg, env = build("vnext")
        plan = cfg.journal_plan
        cap_cfg = R.episode_cap_s(task=TASK, vessel=VESSEL, max_deadline_s=plan.max_deadline_s, table=self.table,
                                  control_dt_s=DT)
        self.assertEqual(cfg.episode_length_s, cap_cfg)
        self.assertGreater(cfg.episode_length_s, plan.max_deadline_s)
        env.reset()
        frozen = float(env._journal_scenarios[0].deadline_s)
        record = env.journal_runtime_caps[0]
        twin_deadline = float(env._journal_twin.deadline[0])
        length = frozen / 2.0                                         # reach: dwell 0, L = frozen / 2
        extreme = 5.3 * length / R.U_TOP_MPS["wamv"]
        self.assertAlmostEqual(record["extreme_time_s"], extreme, places=9)
        self.assertEqual(record["k_extreme_source"], "current_D4")
        self.assertTrue(record["extended"])
        self.assertEqual(twin_deadline, record["runtime_cap_s"])
        observed = R.RUNTIME_MARGIN * extreme                         # todo D01: runs to 1.2 x the extreme time
        self.assertGreaterEqual(twin_deadline + 1e-9, observed)
        self.assertLess(twin_deadline - DT, observed)
        self.assertGreater(twin_deadline, frozen)
        self.assertLessEqual(twin_deadline, cfg.episode_length_s + 1e-9)
        self.assertTrue(env._d7_bridge.adapter.allow_runtime_past_frozen_deadline)
        steps, code = first_episode(env, int(round(twin_deadline / DT)) + 10)
        self.assertEqual(code, TIMEOUT)
        self.assertEqual(steps, int(round(twin_deadline / DT)))        # ran past the frozen deadline, no raise
        self.assertGreater(steps * DT, frozen + 1.0)
        stamp = env.episode_dynamic_hazards[0]
        self.assertEqual(stamp["payload"]["assignment"]["dose"], 0)
        self.assertGreater(stamp["payload"]["runtime"]["last_time_s"], frozen)

    def test_v1_unchanged(self):
        cfg, env = build(None)
        plan = cfg.journal_plan
        self.assertEqual(cfg.episode_length_s, plan.max_deadline_s)
        self.assertFalse(env._d7_bridge.adapter.allow_runtime_past_frozen_deadline)
        env.reset()
        scenario = env._journal_scenarios[0]
        self.assertIs(env.journal_runtime_deadline_s(0, 0, scenario.deadline_s), scenario.deadline_s)
        self.assertIsNone(getattr(env, "journal_runtime_caps", None))
        self.assertEqual(float(env._journal_twin.deadline[0]), float(scenario.deadline_s))
        steps, code = first_episode(env, int(round(scenario.deadline_s / DT)) + 10)
        self.assertEqual(code, TIMEOUT)
        self.assertEqual(steps, int(round(scenario.deadline_s / DT)))

    def test_a11_lines(self):
        frozen = 200.0
        old = A.episode_lines(TASK, VESSEL, frozen, [("current", 4)], self.table)
        self.assertTrue(old["extreme_capped"]); self.assertEqual(old["extreme_time_s"], frozen)
        self.assertNotIn("extreme_uncapped", old)
        self.assertEqual(A.extreme_deadline(old["extreme_time_s"], frozen, DT), frozen)
        new = A.episode_lines(TASK, VESSEL, frozen, [("current", 4)], self.table, uncapped=True)
        self.assertFalse(new["extreme_capped"])
        self.assertAlmostEqual(new["extreme_time_s"], 5.3 * 100.0 / R.U_TOP_MPS["wamv"], places=9)
        end = A.extreme_deadline(new["extreme_time_s"], frozen, DT, uncapped=True)
        self.assertGreater(end, frozen); self.assertLess(end - DT, new["extreme_time_s"])
        late = A.judge_success(TASK, VESSEL, new, True, frozen + 1.0)
        self.assertTrue(late["late"])                                  # a success past the frozen deadline counts
        self.assertFalse(A.judge_success(TASK, VESSEL, old, True, frozen + 1.0)["success_vnext"])


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        RESTORE()
