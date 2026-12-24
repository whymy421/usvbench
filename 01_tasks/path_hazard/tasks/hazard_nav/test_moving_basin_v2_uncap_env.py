"""A10 moving basin v2 x deadline uncap (2026-11-26) on the REAL HazardNavEnv (journal_test_support stub), CPU.

Run: python -B tasks/hazard_nav/test_moving_basin_v2_uncap_env.py   (CPU, 1 thread)

WAM-V moving basin, current D4, $USVBENCH_MOVING_BASIN_VERSION=2, referee v-next: k_extreme 5.3 > 2 x U_top, so the
runtime cap passes the frozen deadline. Under v2 every row and the disc move at every dose (D0 = native 0.08), so the
D7 rule of commit 9d83357 (any mover of nonzero speed = live intruder) raised past the frozen deadline. The v2 movers
are closed-form periodic NativeMotion laws (no release / reveal / trajectory end), so adapters.live_intruder no
longer counts them: the parked ship runs to the runtime cap, the movers are still moving after the frozen deadline,
and the episode ends with the timeout code. Route-task intruders and v1 basin movers are unchanged
(conditions/dynamic/tests/test_deadline_uncap.py).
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
import journal_test_support as S  # noqa: E402

RESTORE = S.install_isaaclab_stubs()
FAM = S.load_family()
import importlib  # noqa: E402

R = importlib.import_module(S.ROOT + "._shared.journal_referee_vnext")
DT = FAM.plans.CONTROL_DT_S
TASK, VESSEL, TOKENS = "moving_basin", "wamv_vrx_v2_opt1", ("current=D4",)
TIMEOUT = int(FAM.contracts.TerminationReason.TIMEOUT)
MB_ENV = "USVBENCH_MOVING_BASIN_VERSION"


class _Env:
    def __init__(self, **values):
        self.values = values
        self.saved = {k: os.environ.get(k) for k in values}

    def __enter__(self):
        for k, v in self.values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class MovingBasinV2Uncap(unittest.TestCase):
    def test_v2_movers_run_past_the_frozen_deadline_under_vnext(self):
        with _Env(**{R.REFEREE_ENV: "vnext", MB_ENV: "2"}):
            pool = S.admitted_pool(FAM, TASK, VESSEL, num_envs=1, episodes=(0, 1, 2))
            cfg = S.journal_cfg(FAM, TASK, VESSEL, tokens=TOKENS, num_envs=1, pool=pool)
            env = S.make_env(FAM, cfg)
            env.robot.integrate = lambda dt: None        # parked at the spawn pose
            env.reset()
            frozen = float(env._journal_scenarios[0].deadline_s)
            record = env.journal_runtime_caps[0]
            twin_deadline = float(env._journal_twin.deadline[0])
            self.assertEqual(record["k_extreme_source"], "current_D4")
            self.assertTrue(record["extended"])
            self.assertGreater(twin_deadline, frozen + 1.0)
            adapter = env._d7_bridge.adapter
            self.assertTrue(adapter.allow_runtime_past_frozen_deadline)
            episode = adapter.episodes[0]
            encounter = episode.assignment.candidate.request.encounter
            self.assertEqual(encounter.meta("moving_basin_version"), 2)
            self.assertEqual(encounter.dose, 0)
            self.assertTrue(all(o.speed_bound_mps > 0.0 for o in encounter.intruders if o.kind == "translate"))
            self.assertTrue(any(o.speed_bound_mps > 0.0 for o in encounter.intruders))   # the old rule: "live"
            self.assertFalse(adapter.live_intruder(episode))
            actions = torch.zeros((1, 2))
            end_steps = int(round(twin_deadline / DT))
            code = None
            for k in range(1, end_steps + 11):
                _, _, te, tr, _ = env.step(actions)
                if bool(te[0]) or bool(tr[0]):
                    code = int(env.termination_reason[0])
                    break
            self.assertEqual(code, TIMEOUT)
            self.assertEqual(k, end_steps)                  # ran past the frozen deadline to the runtime cap, no raise
            stamp = env.episode_dynamic_hazards[0]
            self.assertGreater(stamp["payload"]["runtime"]["last_time_s"], frozen + 1.0)
            # the movers keep moving after the frozen deadline (closed-form periodic law)
            t1, t2 = frozen + 1.0, frozen + 2.0
            moved = [abs(o.position(t2)[0] - o.position(t1)[0]) + abs(o.position(t2)[1] - o.position(t1)[1])
                     for o in episode.objects if o.kind == "translate"]
            self.assertTrue(moved and all(m > 0.0 for m in moved))

    def test_v1_basin_movers_still_live(self):
        """v1 (switch unset) at a moving dose keeps the 9d83357 rule: the encounter carries no v2 label."""
        with _Env(**{MB_ENV: None}):
            d = FAM.dynamic if hasattr(FAM, "dynamic") else importlib.import_module(
                S.ROOT + "._shared.conditions.dynamic")
            adapter = d.make_adapter("moving_basin")
            obj = d.native.NativeMotion("translate", 0.0, 0.0, 1.0, 0.5, span_m=2.0)
            enc = d.native_encounter(d.EpisodeKey(0, 0, 0, "d7_moving_basin"), 3,
                                     d.envelope_from_spec_v2(
                                         importlib.import_module(S.ROOT + "._shared.vehicles_v2")
                                         .get_vehicle_v2(VESSEL))[0], (obj,), 100.0)
            self.assertIsNone(enc.meta("moving_basin_version"))

            class _Ep:            # the fields live_intruder reads
                release = None
                objects = enc.intruders
                assignment = type("A", (), {"candidate": type("C", (), {
                    "request": type("Q", (), {"encounter": enc})()})()})()
            self.assertTrue(adapter.live_intruder(_Ep()))


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        RESTORE()
