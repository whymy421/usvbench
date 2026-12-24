"""train_mbv2_fix (2026-12-10): moving basin v2 TRAINING rows that are not admitted run the native movers at D0.

Before: every training episode whose mixture component is not "dynamic" (calm, waves, ..., appearing) got the D24
beyond-grid row and NotAdmittedBridge froze the v2 movers at their time-zero positions, although v2 moves at every
dose (moving_basin_v2.py: D0 = NATIVE_MU x top speed = the main-table D0 cells). Now, with a TRAINING D7 pool
(TRAINING_ADAPTER), the not-admitted row runs basin_runtime_movers(..., dose=0); evaluation pools are unchanged.

CPU, REAL HazardNavEnv on the journal_test_support stub, training seed 90001 (training_smoke; never 41041):
* TrainingRows: mixture arm (mode d1) and calm arm: every not-admitted row moves, at the D0 speed, on the
  D0 trajectories; the stamp lists the movers under native_objects_d0_moving with their speed bound; the A11
  obstacle velocities see them; the header carries the rule.
* SweptContact: the not-admitted row's swept contact uses the movers' speed bound (E4 bridge rule); a frozen row 0.
* EvalPathUnchanged: an evaluation run (in-memory admitted E4 pool, seed 42) through an admitted episode and a
  beyond-grid (frozen) episode gives the SAME digest of every published obstacle, physical mask, A11 velocity, stamp
  and header as commit 3fc027c (GOLDEN_EVAL_DIGEST, printed by ``--eval-digest`` run on the 3fc027c tree).

Run: python -B tasks/hazard_nav/test_train_mbv2_d0_movers.py      (CPU, 1 thread)
     python -B tasks/hazard_nav/test_train_mbv2_d0_movers.py --eval-digest     (prints the eval digest only)
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ["USVBENCH_MOVING_BASIN_VERSION"] = "2"
os.environ["USVBENCH_SA_RULE"] = "state_anchored_v4"       # the campaign rule the trainer requires
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

torch.set_num_threads(1)
import journal_test_support as S  # noqa: E402

RESTORE = S.install_isaaclab_stubs()
FAM = S.load_family()
J, D = FAM.journal, FAM.dynamic


def imp(name):
    return importlib.import_module(S.ROOT + "." + name)


A11HN = imp("hazard_nav.a11_hazard_nav")
TASK, VESSEL, TRAIN_SEED = "moving_basin", "blueboat_v2", 90001
# digest of the evaluation run below on commit 3fc027c (the tree before this change)
GOLDEN_EVAL_DIGEST = "bb93250dade25285f723ec1b8a7f14cdf7a123936a3e0b1da1bcd57b09799bdf"


# ------------------------------------------------------------------------------------------------ evaluation --
def eval_digest():
    """sha256 of an evaluation run: admitted episode 0 then beyond-grid (frozen) episode 1, 2 envs, dynamic=D1."""
    pool = S.admitted_pool(FAM, TASK, VESSEL, num_envs=2, episodes=(0,), seed=S.SEED)
    cfg = S.journal_cfg(FAM, TASK, VESSEL, tokens=("dynamic=D1",), num_envs=2, pool=pool)
    env = S.make_env(FAM, cfg)
    h = hashlib.sha256()
    modes = set()

    def take(tag):
        modes.update(env._d7_bridge.is_not_admitted(i) for i in range(env.num_envs))
        h.update(tag.encode())
        h.update(env.obstacle_centers.detach().cpu().numpy().tobytes())
        h.update(env.obstacle_radii.detach().cpu().numpy().tobytes())
        h.update(env._d7_physical.detach().cpu().numpy().tobytes())
        h.update(env._d7_visible.detach().cpu().numpy().tobytes())
        h.update(repr([env._d7_bridge.is_not_admitted(i) for i in range(env.num_envs)]).encode())
        h.update(repr(A11HN.d7_object_velocities(env, range(env.num_envs))).encode())

    env.reset()
    h.update(json.dumps(env.dynamic_hazard_header, sort_keys=True, default=str).encode())
    take("reset")
    env._journal_twin.deadline[:] = 3 * FAM.plans.CONTROL_DT_S
    for k in range(3):
        env.step(S.zero_action(env, (0.5, 0.0)))
        take("e0s%d" % k)
    env._journal_twin.deadline[:] = 4 * FAM.plans.CONTROL_DT_S
    for k in range(4):
        env.step(S.zero_action(env, (0.5, 0.1)))
        take("e1s%d" % k)
    for rec in env.journal_completed_records:
        h.update(json.dumps({k: rec.get(k) for k in ("dynamic_hazards", "termination_code", "scenario_hashes",
                                                      "scenario_episode", "d7_exposure")},
                            sort_keys=True, default=str).encode())
    if modes != {False, True}:      # the run covers an admitted row AND a frozen not-admitted row
        raise AssertionError("eval run modes %r" % (modes,))
    return h.hexdigest()


class EvalPathUnchanged(unittest.TestCase):
    def test_eval_run_is_byte_identical_to_3fc027c(self):
        self.assertEqual(eval_digest(), GOLDEN_EVAL_DIGEST)

    def test_eval_bridge_is_off(self):
        pool = S.admitted_pool(FAM, TASK, VESSEL, num_envs=2, episodes=(0,), seed=S.SEED)
        env = S.make_env(FAM, S.journal_cfg(FAM, TASK, VESSEL, tokens=("dynamic=D1",), num_envs=2, pool=pool))
        self.assertFalse(env._d7_bridge.d0_movers)
        self.assertNotIn("training_d0_movers", env.dynamic_hazard_header)


# ------------------------------------------------------------------------------------------------ training --
def training_env(arm, n):
    TP, TH = imp("hazard_nav.training_pool"), imp("_shared.training_hazards")
    TM, AC = imp("_shared.conditions.training_mixture"), imp("_shared.conditions.appearing.config")
    if arm == "mixture":
        m = TM.TrainingMixture(seed=TRAIN_SEED, task=TASK, vessel=VESSEL, appearing_wired=TASK in AC.WIRED_TASKS,
                               purpose="training_smoke")
        tokens = m.required_tokens()
    else:
        m, tokens = None, []
    cfg = S.journal_cfg(FAM, TASK, VESSEL, tokens=tokens, seed=TRAIN_SEED, num_envs=n)
    cfg.seed = TRAIN_SEED
    pools = TP.training_pools(cfg, m, cache=TH.TrainingHazardCache(), purpose="training_smoke")
    cfg.journal_d7_pool, cfg.journal_appearing_pool = pools["d7"], pools["appearing"]
    cfg.journal_training_mixture = m
    env = S.make_env(FAM, cfg)
    env.robot.integrate = lambda dt: None           # boat held still: only D7-published slots can move
    return m, env


class TrainingRows(unittest.TestCase):
    def check_arm(self, arm, n):
        m, env = training_env(arm, n)
        bridge = env._d7_bridge
        self.assertTrue(bridge.d0_movers)
        self.assertEqual(env.dynamic_hazard_header["training_d0_movers"]["rule"], J.TRAINING_D0_MOVERS_RULE)
        self.assertEqual(env.dynamic_hazard_header["not_admitted_rule"], J.TRAINING_D0_MOVERS_RULE)
        env.reset()
        top = J.vessel_envelope(VESSEL).top_speed_mps
        speed0 = imp("_shared.moving_basin_v2").native_ratio(0, VESSEL) * top
        self.assertAlmostEqual(speed0, 0.08 * top, places=12)
        na = [i for i in range(n) if bridge.is_not_admitted(i)]
        if m is None:
            self.assertEqual(na, list(range(n)))
        for i in range(n):          # every non-dynamic episode is a not-admitted row
            if m is not None and m.component(i, 0) != "dynamic":
                self.assertIn(i, na)
        self.assertTrue(na)
        start = env.obstacle_centers.clone()
        env._journal_twin.deadline[:] = 1.0e6
        for _ in range(30):
            env.step(S.zero_action(env))
        for i in na:
            row = bridge.moving_row(i)
            self.assertIsNotNone(row)
            sc = env._journal_scenarios[i]
            slots = list(sc.native_slots)
            self.assertEqual([s for s, _ in row["objects"]], slots)
            self.assertAlmostEqual(row["obstacle_speed_bound_mps"], speed0, places=12)
            movers = J.basin_runtime_movers(sc, J.vessel_envelope(VESSEL), dose=0)
            t = row["last_time_s"]
            self.assertGreater(t, 0.0)
            moved = 0
            for slot, obj, ref in zip(slots, [o for _, o in row["objects"]], movers):
                self.assertEqual(obj, ref)                                  # the D0 runtime object itself
                self.assertAlmostEqual(float(obj.speed_bound_mps), speed0, places=12)
                x, y = ref.position(t)
                gx = float(env.obstacle_centers[i, slot, 0] - env.scene.env_origins[i, 0])
                gy = float(env.obstacle_centers[i, slot, 1] - env.scene.env_origins[i, 1])
                self.assertAlmostEqual(gx, x, delta=1e-3)
                self.assertAlmostEqual(gy, y, delta=1e-3)
                moved += int(not torch.equal(env.obstacle_centers[i, slot], start[i, slot]))
            self.assertEqual(moved, len(slots))                             # every native pillar moved
        vel = A11HN.d7_object_velocities(env, range(n))
        for i in na:
            speeds = [math.hypot(vx, vy) for r, _, vx, vy in vel if r == i]
            self.assertEqual(len(speeds), len(env._journal_scenarios[i].native_slots))
            self.assertLessEqual(max(speeds), speed0 + 1e-9)
            self.assertGreater(max(speeds), 0.5 * speed0)
        env._journal_twin.deadline[:] = 31 * FAM.plans.CONTROL_DT_S       # finish the episodes: stamps
        env.step(S.zero_action(env))
        for i in na:
            rec = env.journal_completed_records[i]
            payload = D.read_stamp(rec["dynamic_hazards"])["payload"]
            self.assertEqual(payload["exposure"], "not_admitted")
            a = payload["assignment"]
            self.assertEqual(a["native_objects_frozen"], [])
            self.assertEqual(len(a["native_objects_d0_moving"]), len(env._journal_scenarios[i].native_slots))
            self.assertTrue(all(abs(o["speed_bound_mps"] - speed0) < 1e-12 for o in a["native_objects_d0_moving"]))
            self.assertEqual(payload["not_admitted"]["training_d0_movers"]["rule"], J.TRAINING_D0_MOVERS_RULE)
            self.assertEqual(payload["semantics"]["training_d0_movers"], J.TRAINING_D0_MOVERS_RULE)
            self.assertEqual(payload["not_admitted"]["rule"], J.TRAINING_D0_MOVERS_RULE)
            self.assertEqual(payload["semantics"]["not_admitted"], J.TRAINING_D0_MOVERS_RULE)
        return na

    def test_mixture_arm(self):
        self.check_arm("mixture", 6)

    def test_calm_arm(self):
        self.check_arm("calm", 3)


# ---------------------------------------------------------------------------------------------- swept contact --
class SweptContact(unittest.TestCase):
    def deviation(self, d0_movers):
        inner = SimpleNamespace(adapter=None, cfg=None, dt=1.0 / 120.0, own_speed_bound=3.0, rows={})
        bridge = J.NotAdmittedBridge(inner, TASK, d0_movers=d0_movers)
        sc = J.build_scenario(TASK, VESSEL, 2, TRAIN_SEED, 0, 5)
        key = J.d7_key(sc)
        bridge.stage(0, sc)
        bridge.reset_rows((0,), {0: J.NotAdmittedAssignment(J.beyond_grid_record(key), 1, "test")})
        dyn = J._dynamic()
        seen = []
        real = dyn.swept_interval_safe

        def spy(*args):
            seen.append(args)
            return True
        dyn.swept_interval_safe = spy
        try:
            pose = dyn.Pose(float(sc.start_xy[0]), float(sc.start_xy[1]), float(sc.start_yaw), 0.0)
            bridge.step({0: 0}, {0: pose})
            bridge.step({0: 4}, {0: pose})
        finally:
            dyn.swept_interval_safe = real
        self.assertEqual(len(seen), 1)
        return seen[0][7], bridge

    def test_moving_row_sweeps_with_the_movers_speed_bound(self):
        dev, bridge = self.deviation(True)
        bound = bridge.moving_row(0)["obstacle_speed_bound_mps"]
        self.assertGreater(bound, 0.0)
        self.assertEqual(dev, (3.0 + bound) * (4 * (1.0 / 120.0)) * 0.5)

    def test_frozen_row_unchanged(self):
        dev, bridge = self.deviation(False)
        self.assertEqual(dev, (3.0 + 0.0) * (4 * (1.0 / 120.0)) * 0.5)
        self.assertIsNone(bridge.moving_row(0))
        self.assertNotIn("d0_movers", bridge.rows[0])
        self.assertTrue(all(float(o.speed_mps) == 0.0 for _, o in bridge.rows[0]["objects"]))

    def test_d0_movers_only_on_the_basin(self):
        inner = SimpleNamespace(adapter=None, cfg=None, dt=1.0 / 120.0, own_speed_bound=3.0, rows={})
        with self.assertRaises(ValueError):
            J.NotAdmittedBridge(inner, "iceberg", d0_movers=True)


if __name__ == "__main__":
    try:
        if "--eval-digest" in sys.argv:
            print("EVAL_DIGEST", eval_digest())
        else:
            unittest.main(verbosity=2)
    finally:
        RESTORE()
