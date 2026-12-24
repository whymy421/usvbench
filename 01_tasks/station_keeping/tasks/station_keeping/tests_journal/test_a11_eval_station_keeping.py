"""A11 evaluation side, station keeping (a11_eval_policy_io v4 / a11_eval_launch v3), CPU tests.

The REAL StationKeepingEnv on its CPU fixture (station_journal_fixtures; scripted motion = plumbing, not physics); the
bodies are scripts/a11_eval_family_support.py: trainer observation == evaluation observation (clock, station-keeping
timer, speed / yaw-rate divisors, 10 Hz hold), the old path bit-identical, the launcher against a training run and its
refusals.

Run: python -B tasks/station_keeping/tests_journal/test_a11_eval_station_keeping.py   (CPU, 1 thread)
"""
from __future__ import annotations

import json
import math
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
import station_journal_fixtures as F  # noqa: E402

F.install_isaaclab_stubs()
import a11_family_test_support as H  # noqa: E402
import a11_eval_family_support as E  # noqa: E402

A = F.ns("_shared.ppo_vnext_a11")
TASK = "journal:station_keeping"
OBS = ["--a11-obs-sk-timer", "on", "--a11-obs-speed-norm", "vessel_top", "--a11-obs-yawrate-norm", "vessel_rmax"]
TRAIN_10HZ = ["--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz", "10",
              "--budget-timesteps", "16000"] + OBS
FLAGS_10HZ = ["--a11-obs-clock", "on", "--a11-decision-hz", "10"] + OBS
TRAIN_FULL_60HZ = (["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext",
                    "--a11-rw-scale", "vnext", "--budget-timesteps", "16000"] + H.NEW_TERMS
                   + ["--a11-rw-sk-window", "on"] + OBS)
FLAGS_60HZ = ["--a11-obs-clock", "on", "--a11-decision-hz", "60"] + OBS
TRAIN_B06 = ["--a11-gamma-rule", "vnext", "--a11-decision-hz", "10", "--budget-timesteps", "16000"]
FLAGS_B06 = ["--a11-obs-clock", "off", "--a11-decision-hz", "10"]


def make_cfg(n):
    return F.journal_cfg("blueboat_v2", num_envs=n)


def info(env, i):
    return {"station": [float(v) for v in env._jstation[i]], "radius": float(env._jradius[i])}


def plan_enter(seconds=1.2):
    """Straight from the spawn to the station centre in ``seconds``, then still there (enters the circle early)."""
    def f(t, inf):
        s, c = inf["start"], inf["station"]
        k = min(1.0, t / seconds)
        yaw = math.atan2(c[1] - s[1], c[0] - s[0])
        v = 0.0 if k >= 1.0 else math.hypot(c[0] - s[0], c[1] - s[1]) / seconds
        return s[0] + k * (c[0] - s[0]), s[1] + k * (c[1] - s[1]), yaw, v * math.cos(yaw), v * math.sin(yaw)
    return f


def plans(n):
    """Enter early, astern at 0.5 m/s (an unclipped speed), spin, and out of bounds at control tick 40 of every episode
    (episode ends mid-hold)."""
    return ([plan_enter(1.2), H.plan_astern(5.0, speed=0.5), H.plan_spin(1.0), H.plan_out_at(40, lambda inf: 400.0)]
            * n)[:n]


FAM = E.Family(TASK, make_cfg, F.make_env, plans, info)


class EvalObservation(unittest.TestCase):
    def test_10hz_clock_timer_divisors(self):
        rep = E.observation_equality(self, FAM, TRAIN_10HZ, FLAGS_10HZ, steps=200)
        self.assertEqual((rep["base"], rep["obs_dim"]), (42, 45))
        print("\n  " + json.dumps(rep, sort_keys=True))

    def test_60hz_every_reward_switch_in_training(self):
        rep = E.observation_equality(self, FAM, TRAIN_FULL_60HZ, FLAGS_60HZ, steps=200)
        self.assertEqual(rep["obs_dim"], 45)
        print("\n  " + json.dumps(rep, sort_keys=True))

    def test_b06_hold_only(self):
        rep = E.observation_equality(self, FAM, TRAIN_B06, FLAGS_B06, steps=200)
        self.assertEqual(rep["obs_dim"], 42)
        print("\n  " + json.dumps(rep, sort_keys=True))

    def test_every_switch_is_seen(self):
        """Negative controls: an evaluation one switch off from the training FAILS the equality (clock, rate, timer,
        each divisor)."""
        wrong = E.one_off(FLAGS_10HZ)
        self.assertEqual(len(wrong), 5)
        print("\n  " + json.dumps(E.sensitivity(self, FAM, TRAIN_10HZ, wrong), sort_keys=True, indent=1))


class OldPath(unittest.TestCase):
    def test_bit_identical(self):
        print("\n  " + json.dumps(E.old_path_identical(self, FAM, steps=200), sort_keys=True))


class Launcher(unittest.TestCase):
    def test_training_run_and_refusals(self):
        wrong = ["--a11-obs-clock", "on", "--a11-decision-hz", "10", "--a11-obs-speed-norm", "vessel_top",
                 "--a11-obs-yawrate-norm", "vessel_rmax"]                      # the timer missing
        rep = E.launcher_and_refusals(self, FAM, TRAIN_10HZ, FLAGS_10HZ, wrong)
        print("\n  " + json.dumps(rep, sort_keys=True, indent=1))

    def test_tables_match_the_trainer(self):
        M = E.M
        self.assertEqual(set(M.TASK_CARRIER), {t for ts in A.CARRIED.values() for t in ts})
        for carrier, tasks in A.CARRIED.items():
            for t in tasks:
                self.assertEqual(M.TASK_CARRIER[t], carrier)
            self.assertEqual(set(M.OBS_CARRIES[carrier]), {s for s in A.OBS_SWITCHES if s in A.CARRIES[carrier]})
        self.assertEqual(M.FRAMES_TASKS, A.FRAMES_TASKS)
        self.assertEqual(M.HAZARD_NAV, A.STAGE1_CARRIER)
        self.assertEqual(M.OBS_DEFAULTS, {k: A.DEFAULTS[k] for k in A.OBS_SWITCHES})
        self.assertEqual(M.OBS_SK_TIMER, A.SWITCHES["obs_sk_timer"])
        self.assertEqual(M.FRAME_RAYS, A.FRAMES_RAY_COUNT)
        # every env switch is an evaluation input or refused in an evaluation (nothing unaccounted)
        trainer_side = {"gamma_rule", "decision_hz", "rw_scale", "budget_rule", "mixture_exceptions"}
        self.assertEqual(set(A.SWITCHES), set(A.OBS_SWITCHES) | set(M.TRAINING_ONLY_SWITCHES) | {"decision_hz", "kext_table"})
        self.assertIn("kext_table", M.RUN_IO_KEYS)                         # an evaluation input (its own IO key)
        self.assertTrue(trainer_side - {"decision_hz"} <= set(M.TRAINING_ONLY_SWITCHES))
        for name, old in M.TRAINING_ONLY_SWITCHES.items():
            self.assertEqual(old, A.DEFAULTS[name], name)
        # the trainer's A11 numbers = the evaluation's (obs_extra) for this family's switch sets
        for args in (TRAIN_10HZ, TRAIN_FULL_60HZ, TRAIN_B06):
            blk = H.preflight(TASK, "blueboat", args)["a11"]
            io = M.policy_io_of_plan(blk)
            self.assertEqual(io["obs_extra"], blk["obs_extra"])
            self.assertIsNone(io["obs_dim"])                                   # read from the env at install
        refused = M.task_problems(M.policy_io("on", 10, obs_sk_timer="on"), "journal:docking")
        self.assertEqual(len(refused), 1)
        with self.assertRaises(E.L.LaunchError):
            E.L.prepare(["--a11-obs-clock", "on", "--a11-decision-hz", "10", "--a11-obs-sk-timer", "on",
                         "--a11-script", str(E.EVALUATOR), "--task", "journal:path_following",
                         "--checkpoint", "x.pt", "--out", "never.json"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
