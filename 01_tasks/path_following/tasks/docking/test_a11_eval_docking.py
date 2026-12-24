"""A11 evaluation side, docking (a11_eval_policy_io v4 / a11_eval_launch v3), CPU tests.

The REAL DockingEnv on the CPU harness of test_journal_docking_env.py (class-default reward version 3: base width 44;
scripted motion = plumbing, not physics); the bodies are scripts/a11_eval_family_support.py: trainer observation ==
evaluation observation (clock, speed divisor, 10 Hz hold), the old path bit-identical, the launcher against a training
run and its refusals.

Run: python -B tasks/docking/test_a11_eval_docking.py   (CPU, 1 thread)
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
import test_journal_docking_env as D  # noqa: E402  (installs the stubs; its tests are not collected here)
import a11_family_test_support as H  # noqa: E402
import a11_eval_family_support as E  # noqa: E402
import test_a11_docking as TD  # noqa: E402  (its pool / cfg helpers; its tests are not collected here)

TASK = "journal:docking"
OBS = ["--a11-obs-speed-norm", "vessel_top"]
TRAIN_10HZ = ["--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz", "10",
              "--budget-timesteps", "16000"] + OBS
FLAGS_10HZ = ["--a11-obs-clock", "on", "--a11-decision-hz", "10"] + OBS
TRAIN_FULL_60HZ = (["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext",
                    "--a11-rw-scale", "vnext", "--budget-timesteps", "16000"] + H.NEW_TERMS
                   + ["--a11-rw-dock-entry", "on"] + OBS)
FLAGS_60HZ = ["--a11-obs-clock", "on", "--a11-decision-hz", "60"] + OBS


def make_env(cfg):
    return D.docking_env.DockingEnv(cfg)


def info(env, i):
    sc = env._jd_scenarios[i]
    theta = float(sc.berth_heading_rad)
    path = [tuple(float(v) for v in sc.start_xy)] + [TD.rot(tuple(float(v) for v in w), theta)
                                                      for w in sc.layout.waypoints]
    return {"route": path}


def plans(n):
    return ([H.plan_path(lambda inf: inf["route"], lambda inf, length: 1.2), H.plan_spin(1.0),
             H.plan_astern(5.0, speed=0.3), H.plan_out_at(40, lambda inf: 500.0)] * n)[:n]


FAM = E.Family(TASK, TD.make_cfg, make_env, plans, info)


class EvalObservation(unittest.TestCase):
    def test_10hz_clock_speed_divisor(self):
        rep = E.observation_equality(self, FAM, TRAIN_10HZ, FLAGS_10HZ, steps=200)
        self.assertEqual((rep["base"], rep["obs_dim"]), (44, 46))
        print("\n  " + json.dumps(rep, sort_keys=True))

    def test_60hz_every_reward_switch_in_training(self):
        rep = E.observation_equality(self, FAM, TRAIN_FULL_60HZ, FLAGS_60HZ, steps=200)
        self.assertEqual(rep["obs_dim"], 46)
        print("\n  " + json.dumps(rep, sort_keys=True))

    def test_every_switch_is_seen(self):
        wrong = E.one_off(FLAGS_10HZ)
        self.assertEqual(len(wrong), 3)
        print("\n  " + json.dumps(E.sensitivity(self, FAM, TRAIN_10HZ, wrong), sort_keys=True, indent=1))


class OldPath(unittest.TestCase):
    def test_bit_identical(self):
        print("\n  " + json.dumps(E.old_path_identical(self, FAM, steps=200), sort_keys=True))


class Launcher(unittest.TestCase):
    def test_training_run_and_refusals(self):
        wrong = ["--a11-obs-clock", "on", "--a11-decision-hz", "10"]           # the speed divisor missing
        rep = E.launcher_and_refusals(self, FAM, TRAIN_10HZ, FLAGS_10HZ, wrong)
        print("\n  " + json.dumps(rep, sort_keys=True, indent=1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
