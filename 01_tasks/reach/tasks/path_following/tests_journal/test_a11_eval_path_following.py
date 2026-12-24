"""A11 evaluation side, path following (a11_eval_policy_io v4 / a11_eval_launch v3), CPU tests.

The REAL PathFollowingEnv on its CPU fixture (f3_fixtures; scripted motion = plumbing, not physics); the bodies are
scripts/a11_eval_family_support.py: trainer observation == evaluation observation (clock, 10 Hz hold; this family
carries no motion divisor), the old path bit-identical, the launcher against a training run and its refusals.

Run: python -B tasks/path_following/tests_journal/test_a11_eval_path_following.py   (CPU, 1 thread)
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
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
import torch  # noqa: E402

torch.set_num_threads(1)
import f3_fixtures as F  # noqa: E402

F.install_isaaclab_stubs()
import a11_family_test_support as H  # noqa: E402
import a11_eval_family_support as E  # noqa: E402

A = F.load("_shared.ppo_vnext_a11")
TASK = "journal:path_following"
EPISODES = 3
TRAIN_10HZ = ["--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz", "10",
              "--budget-timesteps", "16000"]
FLAGS_10HZ = ["--a11-obs-clock", "on", "--a11-decision-hz", "10"]
TRAIN_FULL_60HZ = (["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext",
                    "--a11-rw-scale", "vnext", "--budget-timesteps", "16000"] + H.NEW_TERMS + ["--a11-rw-offline", "on"])
FLAGS_60HZ = ["--a11-obs-clock", "on", "--a11-decision-hz", "60"]


def make_cfg(n):
    return F.journal_cfg("blueboat_v2", num_envs=n, episodes=EPISODES)


def info(env, i):
    layout = env._journal_layouts[i]
    route = [tuple(float(v) for v in q) for q in F.jpf.route_of(layout)]
    return {"route": route}


def plan_route(speed=1.5):
    return H.plan_path(lambda inf: inf["route"], lambda inf, length: speed)


def plans(n):
    return ([plan_route(), H.plan_spin(1.0), H.plan_astern(5.0), H.plan_out_at(40, lambda inf: 500.0)] * n)[:n]


FAM = E.Family(TASK, make_cfg, F.make_env, plans, info)


class EvalObservation(unittest.TestCase):
    def test_10hz_clock(self):
        rep = E.observation_equality(self, FAM, TRAIN_10HZ, FLAGS_10HZ, steps=200)
        self.assertEqual((rep["base"], rep["obs_dim"]), (43, 45))
        print("\n  " + json.dumps(rep, sort_keys=True))

    def test_60hz_every_reward_switch_in_training(self):
        rep = E.observation_equality(self, FAM, TRAIN_FULL_60HZ, FLAGS_60HZ, steps=200)
        self.assertEqual(rep["obs_dim"], 45)
        print("\n  " + json.dumps(rep, sort_keys=True))

    def test_every_switch_is_seen(self):
        wrong = E.one_off(FLAGS_10HZ)
        self.assertEqual(len(wrong), 2)
        print("\n  " + json.dumps(E.sensitivity(self, FAM, TRAIN_10HZ, wrong), sort_keys=True, indent=1))


class OldPath(unittest.TestCase):
    def test_bit_identical(self):
        print("\n  " + json.dumps(E.old_path_identical(self, FAM, steps=200), sort_keys=True))


class Launcher(unittest.TestCase):
    def test_training_run_and_refusals(self):
        wrong = ["--a11-obs-clock", "off", "--a11-decision-hz", "10"]
        rep = E.launcher_and_refusals(self, FAM, TRAIN_10HZ, FLAGS_10HZ, wrong)
        print("\n  " + json.dumps(rep, sort_keys=True, indent=1))

    def test_motion_divisors_refused(self):
        for flags in (["--a11-obs-speed-norm", "vessel_top"], ["--a11-obs-yawrate-norm", "vessel_rmax"],
                      ["--a11-obs-sk-timer", "on"]):
            with self.assertRaises(E.L.LaunchError, msg=str(flags)):
                E.L.prepare(FLAGS_10HZ + flags + ["--a11-script", str(E.EVALUATOR), "--task", TASK,
                                                  "--checkpoint", "x.pt", "--out", "never.json"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
