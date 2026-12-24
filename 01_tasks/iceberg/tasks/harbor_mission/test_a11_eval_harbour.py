"""A11 evaluation side, harbour mission (a11_eval_policy_io v4 / a11_eval_launch v3), CPU tests.

The REAL HarborMissionEnv on its CPU fixture (harbour_journal_fixtures; scripted motion = plumbing, not physics); the
bodies are scripts/a11_eval_family_support.py: trainer observation == evaluation observation (clock, speed / yaw-rate
divisors, 10 Hz hold), the old path bit-identical, the launcher against a training run and its refusals.

Run: python -B tasks/harbor_mission/test_a11_eval_harbour.py   (CPU, 1 thread)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import torch  # noqa: E402

torch.set_num_threads(1)
import harbour_journal_fixtures as F  # noqa: E402

F.install_isaaclab_stubs()
import a11_family_test_support as H  # noqa: E402
import a11_eval_family_support as E  # noqa: E402

TASK = "journal:harbour_mission"
OBS = ["--a11-obs-speed-norm", "vessel_top", "--a11-obs-yawrate-norm", "vessel_rmax"]
TRAIN_10HZ = ["--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz", "10",
              "--budget-timesteps", "16000"] + OBS
FLAGS_10HZ = ["--a11-obs-clock", "on", "--a11-decision-hz", "10"] + OBS
TRAIN_FULL_60HZ = (["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext",
                    "--a11-rw-scale", "vnext", "--budget-timesteps", "16000", "--a11-rw-progress-amp", "vnext",
                    "--a11-rw-progress-clawback", "on", "--a11-rw-time-cost", "vnext", "--a11-rw-obstacle", "vnext",
                    "--a11-rw-astern", "vnext", "--a11-rw-circle", "on"] + OBS)
FLAGS_60HZ = ["--a11-obs-clock", "on", "--a11-decision-hz", "60"] + OBS


def make_cfg(n):
    return F.journal_cfg("blueboat_v2", num_envs=n)


def make_env(cfg):
    spec = F.vehicles_v2.get_vehicle_v2("blueboat_v2")
    F.FakeRigidObject.MASS = spec.mass_kg
    F.FakeRigidObject.INERTIA = spec.inertia_com_kg_m2
    return F.env_module().HarborMissionEnv(cfg)


def plans(n):
    return ([H.plan_stay(), H.plan_spin(1.0), H.plan_astern(5.0, speed=0.3), H.plan_out_at(40, lambda inf: 800.0)]
            * n)[:n]


FAM = E.Family(TASK, make_cfg, make_env, plans)


class EvalObservation(unittest.TestCase):
    def test_10hz_clock_divisors(self):
        rep = E.observation_equality(self, FAM, TRAIN_10HZ, FLAGS_10HZ, steps=200)
        self.assertEqual((rep["base"], rep["obs_dim"]), (49, 51))
        print("\n  " + json.dumps(rep, sort_keys=True))

    def test_60hz_every_reward_switch_in_training(self):
        rep = E.observation_equality(self, FAM, TRAIN_FULL_60HZ, FLAGS_60HZ, steps=200)
        self.assertEqual(rep["obs_dim"], 51)
        print("\n  " + json.dumps(rep, sort_keys=True))

    def test_every_switch_is_seen(self):
        wrong = E.one_off(FLAGS_10HZ)
        self.assertEqual(len(wrong), 4)
        print("\n  " + json.dumps(E.sensitivity(self, FAM, TRAIN_10HZ, wrong), sort_keys=True, indent=1))


class OldPath(unittest.TestCase):
    def test_bit_identical(self):
        print("\n  " + json.dumps(E.old_path_identical(self, FAM, steps=200), sort_keys=True))


class Launcher(unittest.TestCase):
    def test_training_run_and_refusals(self):
        wrong = ["--a11-obs-clock", "on", "--a11-decision-hz", "10", "--a11-obs-speed-norm", "vessel_top"]
        rep = E.launcher_and_refusals(self, FAM, TRAIN_10HZ, FLAGS_10HZ, wrong)
        print("\n  " + json.dumps(rep, sort_keys=True, indent=1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
