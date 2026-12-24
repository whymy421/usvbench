"""Deadline uncap on the REAL PathHazardEnv (ph_fixtures stub DirectRLEnv), CPU (RESULT_path_hazard_uncap_a11_20261126).

Run: python -B tasks/path_hazard/tests_journal/test_deadline_uncap_path_hazard.py   (CPU, 1 thread; several minutes)

WAM-V path hazard, current D4 (k_extreme 5.3 > 2 x U_top = 4.518, so the v-next extreme time passes the frozen deadline;
the referee route length is frozen deadline / 2 = the witness L_nom, commit 678dac1):
* referee v-next ($USVBENCH_REFEREE=vnext): the env cfg's episode cap = max(plan max deadline, largest table extreme)
  > the plan max deadline; the oracle (contract twin) deadline = the runtime cap >= the extreme time > the frozen
  deadline; a parked ship (integrator off) runs PAST the frozen deadline to the runtime cap and ends there with the
  timeout code; its D7 row (D0: no live intruder) does not raise; the A11 lines are the uncapped table extreme and
  the tiers5 end is not capped;
* referee v1 (unset): episode cap = the plan max deadline, oracle deadline = the frozen deadline (the helper returns
  the frozen value itself), the episode ends at the frozen deadline; A11 keeps the option-甲 lines.
"""
from __future__ import annotations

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
import ph_fixtures as F  # noqa: E402

F.install_stubs()
import importlib  # noqa: E402

R = importlib.import_module("tasks._shared.journal_referee_vnext")
A = importlib.import_module("tasks._shared.ppo_vnext_a11")
PLANS = importlib.import_module("tasks._shared.journal_cfg_v2")
FAM = importlib.import_module("tasks._shared.a11_family")
DT = PLANS.CONTROL_DT_S
TASK, VESSEL, TOKENS = "path_hazard", "wamv_vrx_v2_opt1", ("current=D4",)
TIMEOUT = 3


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


def build(referee, attrs=None):
    with _Referee(referee):
        cfg = F.journal_cfg(VESSEL, tokens=TOKENS, num_envs=1, episodes=2)
        for key, value in (attrs or {}).items():
            setattr(cfg, key, value)
        env = F.make_env(cfg)
    env.robot.integrate = lambda dt: None            # parked at the spawn pose: no drift, no contact, no bounds exit
    return cfg, env


def first_episode(env, limit_steps):
    actions = torch.zeros((1, 2))
    for k in range(1, limit_steps + 1):
        _, _, te, tr, _ = env.step(actions)
        if bool(te[0]) or bool(tr[0]):
            return k, int(env.termination_reason[0])
    raise AssertionError("no episode end within %d steps" % limit_steps)


class DeadlineUncapPathHazard(unittest.TestCase):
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
        self.assertTrue(FAM.bridge_adapter(env._d7_bridge).allow_runtime_past_frozen_deadline)
        env.reset()
        frozen = float(env._jph_layouts[0].deadline_s)
        record = env.journal_runtime_caps[0]
        twin_deadline = float(env._jph_oracle.deadline[0])
        extreme = 5.3 * (frozen / 2.0) / R.U_TOP_MPS["wamv"]             # path hazard: dwell 0, L = frozen / 2
        self.assertAlmostEqual(record["extreme_time_s"], extreme, places=9)
        self.assertEqual(record["k_extreme_source"], "current_D4")
        self.assertTrue(record["extended"])
        self.assertEqual(twin_deadline, record["runtime_cap_s"])
        self.assertEqual(float(env._jph_deadline[0]), twin_deadline)
        observed = R.RUNTIME_MARGIN * extreme                         # todo D01: runs to 1.2 x the extreme time
        self.assertGreaterEqual(twin_deadline + 1e-9, observed)
        self.assertLess(twin_deadline - DT, observed)
        self.assertGreater(twin_deadline, frozen)
        self.assertLessEqual(twin_deadline, cfg.episode_length_s + 1e-9)
        self.assertEqual(env._scenario_params[0]["layout"]["deadline_s"], frozen)   # the record keeps the frozen one
        steps, code = first_episode(env, int(round(twin_deadline / DT)) + 10)
        self.assertEqual(code, TIMEOUT)
        self.assertEqual(steps, int(round(twin_deadline / DT)))       # ran past the frozen deadline, no raise
        self.assertGreater(steps * DT, frozen + 1.0)
        stamp = env.episode_dynamic_hazards[0]
        self.assertEqual(stamp["payload"]["assignment"]["dose"], 0)
        self.assertGreater(stamp["payload"]["runtime"]["last_time_s"], frozen)
        print("\n  v-next: frozen %.3f s, extreme %.3f s, runtime cap %.3f s, env cap %.3f s; ended at step %d "
              "(%.3f s) with code %d" % (frozen, extreme, twin_deadline, cfg.episode_length_s, steps, steps * DT, code))

    def test_v1_unchanged(self):
        cfg, env = build(None)
        plan = cfg.journal_plan
        self.assertEqual(cfg.episode_length_s, plan.max_deadline_s)
        self.assertFalse(FAM.bridge_adapter(env._d7_bridge).allow_runtime_past_frozen_deadline)
        env.reset()
        frozen = env._jph_layouts[0].deadline_s
        self.assertIs(env.journal_runtime_deadline_s(0, 0, frozen), frozen)
        self.assertIsNone(getattr(env, "journal_runtime_caps", None))
        self.assertEqual(float(env._jph_oracle.deadline[0]), float(frozen))
        steps, code = first_episode(env, int(round(frozen / DT)) + 10)
        self.assertEqual(code, TIMEOUT)
        self.assertEqual(steps, int(round(frozen / DT)))
        print("\n  v1: frozen %.3f s, ended at step %d with code %d" % (frozen, steps, code))

    def test_a11_tiers5_end(self):
        """tiers5 under v-next: the twin deadline = the first tick at or after the UNCAPPED extreme (> frozen); under
        v1 the option-甲 lines (extreme capped at the frozen deadline). The clock observation: 46 -> 48."""
        out = {}
        for referee in ("vnext", None):
            cfg, env = build(referee, {"rw_terminal": "tiers5", "obs_clock": "on"})
            obs, _ = env.reset()
            frozen = float(env._jph_layouts[0].deadline_s)
            lines = env._a11.lines[0]
            out[referee] = (frozen, lines, float(env._jph_oracle.deadline[0]), int(obs["policy"].shape[-1]))
        frozen, lines, deadline, width = out["vnext"]
        extreme = 5.3 * (frozen / 2.0) / R.U_TOP_MPS["wamv"]
        self.assertEqual(width, 48)
        self.assertTrue(lines.get("extreme_uncapped"))
        self.assertFalse(lines["extreme_capped"])
        self.assertAlmostEqual(lines["extreme_time_s"], extreme, places=9)
        self.assertEqual(deadline, A.extreme_deadline(extreme, frozen, DT, uncapped=True))
        self.assertGreater(deadline, frozen)
        frozen1, lines1, deadline1, width1 = out[None]
        self.assertEqual(frozen1, frozen)
        self.assertNotIn("extreme_uncapped", lines1)
        self.assertTrue(lines1["extreme_capped"])
        self.assertEqual(lines1["extreme_time_s"], frozen1)
        self.assertEqual(deadline1, frozen1)
        self.assertEqual(width1, 48)
        print("\n  A11 tiers5, WAM-V current D4: v-next end %.3f s (extreme %.3f, frozen %.3f); v1 end %.3f s (capped)"
              % (deadline, extreme, frozen, deadline1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
