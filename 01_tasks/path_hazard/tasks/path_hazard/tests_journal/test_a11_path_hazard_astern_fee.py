"""path_hazard (task 11), WAM-V conversion (史进 2026-12-21; 大脑回复_20261221 item 11): rw_astern vnext replaces the old
reverse-action tax on both vessels, and its constants follow the vessel. CPU, 1 thread.
Run: python -B tasks/path_hazard/tests_journal/test_a11_path_hazard_astern_fee.py

The switch and its blueboat behaviour are covered by test_a11_path_hazard_terms_b4.py; here, per vessel and per tick:
r(vnext) - r(old) = -(2 * h * dt / T_ext) - (old tax), h from the vessel's own U_top (dead band 0.03 U_top) and L
(free distance 0.5 L), T_ext the row's extreme time; total per episode <= 2.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_a11_path_hazard_terms_b4 as B  # noqa: E402   (installs the stubs)

torch, F, H, A, TM, DT, EPISODES = B.torch, B.F, B.H, B.A, B.TM, B.DT, B.EPISODES


class AsternFeePerVessel(unittest.TestCase):
    def run_vessel(self, vehicle, ticks=600):
        top, length = A.top_speed_mps(vehicle), A.hull_length_m(vehicle)
        plans = [H.plan_astern(20.0, 0.3 * top)]
        envs = []
        for extra in ({}, {"rw_astern": "vnext"}):
            cfg = F.journal_cfg(vehicle, num_envs=1, episodes=EPISODES)
            for key, value in dict({"rw_terminal": "tiers5"}, **extra).items():
                setattr(cfg, key, value)
            env = F.make_env(cfg)
            H.Script(env, plans, B.info)
            env.reset()
            envs.append(env)
        a11 = envs[1]._a11
        scale = float(envs[1].cfg.reward_reverse_action_scale)
        self.assertGreater(scale, 0.0)
        action = torch.tensor([[-0.6, 0.0]])
        dist, prev, worst, total, counted = 0.0, 0.0, 0.0, 0.0, 0
        for _ in range(ticks):
            out = [env.step(action.clone()) for env in envs]
            if bool((out[0][2] | out[0][3])[0]):
                break
            t_ext = float(a11.extreme[0])
            dist, h = TM.astern_step_ref(dist, float(a11.u_ground[0]), float(a11.u_water[0]), top, length, DT)
            charge = float(a11.ep_terms["astern"][0]) - prev
            prev += charge
            worst = max(worst, abs(charge - 2.0 * h * DT / t_ext))
            old = -scale * DT * 0.6 ** 2
            worst = max(worst, abs((float(out[1][1][0]) - float(out[0][1][0])) - (-charge - old)))
            total += charge
            counted += 1
        self.assertGreater(counted, 100)
        self.assertLess(worst, 2e-5)
        self.assertGreater(dist, 0.5 * length)
        self.assertGreater(total, 0.0)
        self.assertLessEqual(total, 2.0 + 1e-9)
        print("\n  %s: U_top %.3f, L %.3f, T_ext %.1f s, %d ticks, fee %.4f, worst %.1e"
              % (vehicle, top, length, float(a11.extreme[0]), counted, total, worst))

    def test_blueboat(self):
        self.run_vessel("blueboat_v2")

    def test_wamv(self):
        self.run_vessel("wamv_vrx_v2_opt1")


if __name__ == "__main__":
    unittest.main(verbosity=2)