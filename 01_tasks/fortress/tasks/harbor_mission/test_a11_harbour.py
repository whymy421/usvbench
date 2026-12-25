"""A11 stage 3 wiring part 2: harbour mission, SKELETON (tasks/harbor_mission/a11_harbour.py), CPU tests.

The REAL HarborMissionEnv on its CPU fixture (harbour_journal_fixtures; scripted motion = plumbing, not physics), the
REAL preflight and trainer pieces (scripts/a11_family_test_support.py). The success tiers are NOT tested here: a
scripted harbour mission (gates in order, transit, berth hold) was not built; the spec-4 intervals are not
guaranteed on this task anyway (the old milestone / stage bonuses stay, the progress measure is not specified).

Run: python -B tasks/harbor_mission/test_a11_harbour.py   (CPU, 1 thread)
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
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import torch  # noqa: E402

torch.set_num_threads(1)
import harbour_journal_fixtures as F  # noqa: E402

F.install_isaaclab_stubs()
import a11_family_test_support as H  # noqa: E402

A = F.load("_shared.ppo_vnext_a11")
DT = H.CONTROL_DT
TASK = "journal:harbour_mission"
CAPS = {"time": 2.0, "obstacle": 2.0, "astern": 2.0, "circle": 1.0}
SKELETON = ["--a11-rw-time-cost", "vnext", "--a11-rw-obstacle", "vnext", "--a11-rw-astern", "vnext",
            "--a11-rw-circle", "on"]
FULL = H.FULL_BASE + SKELETON


def make_cfg(n, attrs=None):
    cfg = F.journal_cfg("blueboat_v2", num_envs=n)
    for key, value in (attrs or {}).items():
        setattr(cfg, key, value)
    return cfg


def make(cfg):
    spec = F.vehicles_v2.get_vehicle_v2("blueboat_v2")
    F.FakeRigidObject.MASS = spec.mass_kg
    F.FakeRigidObject.INERTIA = spec.inertia_com_kg_m2
    return F.env_module().HarborMissionEnv(cfg)


def build(n):
    def f(blk):
        cfg = make_cfg(n)
        H.A11T.configure(cfg, blk)
        return make(cfg)
    return f


OUT = lambda inf: 800.0     # noqa: E731


class Preflight(unittest.TestCase):
    def test_carried_and_refused(self):
        plan = H.preflight(TASK, "wamv", FULL + ["--a11-obs-speed-norm", "vessel_top", "--a11-obs-yawrate-norm",
                                                 "vessel_rmax"])
        self.assertEqual(plan["a11"]["switches"]["rw_obstacle"], "vnext")
        # A11 v6 (spec 18): the harbour progress p is defined, rw_progress_amp / rw_progress_clawback are carried
        # (tasks/harbor_mission/test_a11_harbour_progress.py); the line / docking terms stay refused
        H.preflight(TASK, "blueboat", ["--a11-rw-terminal", "tiers5", "--a11-rw-progress-amp", "vnext",
                                       "--a11-rw-progress-clawback", "on"])
        for extra in (["--a11-rw-terminal", "tiers5", "--a11-rw-offline", "on"],
                      ["--a11-rw-terminal", "tiers5", "--a11-rw-dock-entry", "on"]):
            with self.assertRaises(H.T.TrainingRefusal, msg=str(extra)):
                H.preflight(TASK, "blueboat", extra)


class FailureTiers(unittest.TestCase):
    def test_failure_tiers_from_the_trainer_reward(self):
        plans = [H.plan_stay(), H.plan_astern(5.0, speed=0.3), H.plan_spin(1.0), H.plan_out_at(30, OUT)]
        expected = [("stay", "safe_failure"), ("astern 5 s", "abnormal_timeout"), ("spin", "abnormal_timeout"),
                    ("out @30", "dangerous")]
        pipe = H.Pipeline(TASK, "blueboat", FULL, build(len(plans)), plans)
        try:
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=8000)
            table = H.tier_rows(self, pipe, rewards, flags, outcome, expected, CAPS)
            summary = pipe.installed.summary()
        finally:
            pipe.close()
        H.print_table("harbour (skeleton), BlueBoat, failure tiers (10 Hz, 1/50, gamma vnext)", table)
        returns = {row[0]: row[4] for row in table}
        # the rows that do not move along the mission land in their spec-4 interval; the rows that move do NOT:
        # the OLD phase-potential progress (reward_progress_scale x metres, not replaced: rw_progress_amp is not
        # carried on harbour) adds -scale x the metres moved backwards / sideways (finding of stage 3 part 2)
        for row in table:
            if row[0] in ("stay", "spin"):
                self.assertTrue(row[5], row)
        self.assertLess(returns["astern 5 s"], returns["spin"])           # 1.5 m astern costs the old progress
        self.assertLess(returns["out @30"], -60.0)
        print("  NOTE: astern / out rows are outside their spec-4 intervals: the old harbour progress (%.1f per metre) "
              "is still in the reward" % float(pipe.env.cfg.reward_progress_scale))
        self.assertTrue(summary["consistent"], summary["problems"])


class TenVersusSixty(unittest.TestCase):
    def test_same_trajectory_returns(self):
        plans = [H.plan_out_at(61, OUT), H.plan_astern(5.0, speed=0.3)]
        out = {}
        for hz, budget in (("10", "16000"), ("60", "96000")):
            args = ["--a11-rw-terminal", "tiers5", "--a11-gamma-rule", "vnext", "--a11-decision-hz", hz,
                    "--a11-rw-scale", "vnext", "--budget-timesteps", budget] + SKELETON
            pipe = H.Pipeline(TASK, "blueboat", args, build(len(plans)), plans)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=60000)
                out[hz] = ([H.discounted(r, pipe.gamma) / pipe.scale() for r in rewards],
                           [o["tier"] for o in outcome], [len(r) for r in rewards])
            finally:
                pipe.close()
        r10, r60 = out["10"][0], out["60"][0]
        self.assertEqual(out["10"][1], out["60"][1])
        for a, b in zip(r10, r60):
            self.assertLessEqual(abs(a - b), 0.01 * max(abs(a), abs(b)), (a, b))
        print("\n  harbour, 10 Hz vs 60 Hz returns (raw): %s vs %s; tiers %s; PPO steps %s vs %s"
              % (["%.4f" % v for v in r10], ["%.4f" % v for v in r60], out["10"][1], out["10"][2], out["60"][2]))


class Obstacle(unittest.TestCase):
    def test_old_clearance_terms_out_new_term_in(self):
        """rw_obstacle: diff = -(new charge) + (barrier + log proximity term), the old part recomputed here from the
        env's legacy clearance / ray formulas."""
        import math

        def target(env, i):
            # the nearest static disk (env-local), the boat drives straight at it
            origins = env.scene.env_origins[i, :2]
            centers = env.obstacle_centers[i] - origins
            active = env.obstacle_active[i]
            s = env.robot.data.root_link_pose_w[i, :2] - origins
            d = torch.where(active, torch.linalg.vector_norm(centers - s, dim=-1), torch.full_like(active.float(), 1e9))
            return {"aim": tuple(float(v) for v in centers[int(d.argmin())])}

        def plan(t, inf):
            ax, ay = inf["aim"][0] - inf["start"][0], inf["aim"][1] - inf["start"][1]
            ll = math.hypot(ax, ay)
            c, s = ax / ll, ay / ll
            return inf["start"][0] + c * 1.5 * t, inf["start"][1] + s * 1.5 * t, math.atan2(s, c), c * 1.5, s * 1.5
        outs = []
        for attrs in ({"rw_terminal": "tiers5"}, {"rw_terminal": "tiers5", "rw_obstacle": "vnext"}):
            env = make(make_cfg(1, attrs))
            H.Script(env, [plan], target)
            env.reset()
            outs.append(env)
        worst, hs, olds = 0.0, [], []
        for k in range(1200):
            r = []
            for env in outs:
                _, rr, te, tr, _ = env.step(torch.zeros(1, 2))
                r.append(float(rr[0]))
                ended = bool((te | tr).any())
            if ended:
                break
            env = outs[1]
            cfg = env.cfg
            active = float(env._phase_at_step_start[0] < 3)
            clearance = env._clearance().double()
            proximity = torch.clamp((cfg.safe_clearance_m - clearance) / cfg.safe_clearance_m, 0.0, 1.0)
            barrier = cfg.reward_clearance_scale * env.control_step_s * float(proximity.square()[0])
            rays = env._ray_ranges_m().double()
            cap = cfg.safe_clearance_m + cfg.half_beam_m
            prox = float(-cfg.reward_prox_scale * env.control_step_s
                         * torch.log(rays.clamp(cfg.prox_ray_floor_m, cap) / cap).mean(dim=-1)[0]) * active
            h = float(env._a11.obstacle_detail["h_per_obstacle"][0].max())
            want = (barrier + prox) - 2.0 * h * DT / float(env._a11.extreme[0])
            worst = max(worst, abs((r[1] - r[0]) - want))
            hs.append(h)
            olds.append(barrier + prox)
        self.assertLess(worst, 5e-5)
        self.assertGreater(max(hs), 0.5)                     # the term rises before the contact
        print("\n  harbour obstacle term: %d ticks, h max %.3f, old terms removed max %.4f per tick, worst |diff - "
              "want| %.2e" % (len(hs), max(hs), max(olds), worst))


class Observation(unittest.TestCase):
    def test_clock_and_divisors(self):
        old = make(make_cfg(1))
        new = make(make_cfg(1, {"obs_clock": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"}))
        self.assertIsNone(old._a11)
        outs = []
        for env in (old, new):
            H.Script(env, [H.plan_stay()])
            env.reset()
            for _ in range(30):
                o, *_ = env.step(torch.zeros(1, 2))
            outs.append(o["policy"][0].clone())
        self.assertEqual(outs[0].shape[0], 49)
        self.assertEqual(outs[1].shape[0], 51)
        keep = [i for i in range(49) if i not in (3, 4, 5)]
        self.assertTrue(torch.equal(outs[0][keep], outs[1][keep]))
        t = 30 * DT
        a11 = new._a11
        self.assertAlmostEqual(float(outs[1][49]), max(-1.0, min(1.0, (float(a11.standard[0]) - t)
                                                                     / float(a11.standard[0]))), places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
