"""Scatter: the new astern fee (rw_astern vnext, spec 5.3) replaces the old reverse-action tax (WAM-V conversion,
史进 2026-12-21; 大脑回复_20261221 item 11). CPU, 1 thread. Run: python -B tasks/hazard_nav/test_a11_scatter_astern_fee.py

The term itself is the shared one (ppo_vnext_a11_terms.astern_step, cap 2, charged by the hazard_nav engine); this
file pins what the scatter plan relies on:
  * the default (rw_astern old) keeps the old tax and charges nothing new; no 'a11' block is added to the plan;
  * rw_astern vnext on scatter takes the old tax back and charges 2 * h * dt / T_ext, h from the vessel's own
    U_top and L, T_ext the episode's extreme time (so the fee follows the vessel; total per episode <= 2);
  * rw_astern vnext without rw_terminal tiers5 is refused; evaluation treats rw_astern as training-only.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_a11_vnext_stage3_wiring as W  # noqa: E402   (installs the stubs, loads the family)

torch, ST1, S, FAM, A, TM, M, DT = W.torch, W.ST1, W.ST1.S, W.FAM, W.A, W.TM, W.M, W.DT
VESSELS = {"blueboat": "blueboat_v2", "wamv": "wamv_vrx_v2_opt1"}


def run_pair(vessel, switches, ticks, fraction=0.3):
    """Scatter, tiers5, constant astern at ``fraction`` U_top with the throttle alternating 0 / -0.5: returns the
    default env, the switched env, and the per-tick reward tensors [ticks, 1]."""
    vehicle = VESSELS[vessel]
    top = A.top_speed_mps(vehicle)
    plans = [W.plan_line(fraction * top, astern=True)]
    action = lambda k: torch.tensor([[-0.5 if k % 2 else 0.0, 0.0]])                    # noqa: E731
    out = []
    for extra in ({}, switches):
        pool = S.admitted_pool(FAM, "scatter", vehicle, num_envs=1, episodes=(0, 1, 2))
        cfg = S.journal_cfg(FAM, "scatter", vehicle, num_envs=1, pool=pool)
        for key, value in dict({"rw_terminal": "tiers5"}, **extra).items():
            setattr(cfg, key, value)
        env = S.make_env(FAM, cfg)
        ST1.Script(env, plans)
        env.reset()
        rewards = []
        for k in range(ticks):
            _, r, te, tr, _ = env.step(action(k))
            if bool((te | tr).any()):
                raise AssertionError("episode ended inside the window at tick %d (%s)" % (k, vessel))
            rewards.append(r.double().clone())
        out.append((env, torch.stack(rewards)))
    return out[0][0], out[1][0], out[0][1], out[1][1], top


class AsternFeeOnScatter(unittest.TestCase):
    def check_vessel(self, vessel, ticks):
        env0, env1, r0, r1, top = run_pair(vessel, {"rw_astern": "vnext"}, ticks)
        vehicle = VESSELS[vessel]
        length = A.hull_length_m(vehicle)
        a = env1._a11
        self.assertTrue(a.astern_on)
        self.assertFalse(env0._a11.astern_on)
        t_ext = float(a.extreme[0])
        cfg = env1.cfg
        speed = 0.3 * top
        dist, want = 0.0, []
        for k in range(ticks):
            reverse = cfg.reward_reverse_action_scale * DT * (0.5 if k % 2 else 0.0) ** 2   # the old tax, taken back
            dist, h = TM.astern_step_ref(dist, -speed, -speed, top, length, DT)
            want.append(reverse - 2.0 * h * DT / t_ext)
        diff = (r1 - r0)[:, 0]
        self.assertLess(float((diff - torch.tensor(want, dtype=torch.float64)).abs().max()), 2e-6)
        self.assertGreater(dist, 0.5 * length)                                           # the fee did start
        self.assertLessEqual(float(a.ep_terms["astern"][0]), 2.0 + 1e-9)               # cap 2 per episode
        self.assertGreater(float(a.ep_terms["astern"][0]), 0.0)
        return top, length, t_ext

    def test_blueboat(self):
        self.check_vessel("blueboat", 360)

    def test_wamv_constants_follow_the_vessel(self):
        top_b, len_b, _ = self.check_vessel("blueboat", 240)
        top_w, len_w, _ = self.check_vessel("wamv", 360)
        self.assertNotAlmostEqual(top_b, top_w)
        self.assertNotAlmostEqual(len_b, len_w)
        # the free distance 0.5 L and the dead band 0.03 U_top are read from the vessel, not hard-coded
        self.assertAlmostEqual(TM.ASTERN_FREE_L, 0.5)
        self.assertAlmostEqual(TM.ASTERN_SPEED_FRACTION, 0.03)

    def test_fee_scales_with_extreme_time(self):
        # the same astern state charges (cap * h * dt / T_ext): twice the T_ext, half the charge (per-second rate
        # follows the task run time, no hand-set per-vessel number)
        d, h = TM.astern_step_ref(0.0, -1.0, -1.0, 2.0, 1.0, 1.0)
        self.assertGreater(h, 0.0)
        self.assertAlmostEqual(TM.step_charge(2.0, h, DT, 100.0) * 2.0, TM.step_charge(2.0, h, DT, 50.0), places=12)

    def test_synthetic_values(self):
        # u_top 2 m/s, L 1 m, dt 0.1: free distance 0.5 m, rate = max(0, -u - 0.06)
        dist, hs = 0.0, []
        for _ in range(10):
            dist, h = TM.astern_step_ref(dist, -1.0, -1.0, 2.0, 1.0, 0.1)
            hs.append(h)
        self.assertEqual(hs[:5], [0.0] * 5)                          # D = 0.094 .. 0.47 m: still inside 0.5 L
        self.assertAlmostEqual(hs[5], (1.0 - 0.06) / 2.0)            # D = 0.564 m: charged, h = a / U_top
        self.assertEqual(TM.astern_step_ref(5.0, +0.5, +0.5, 2.0, 1.0, 0.1)[1], 0.0)    # ahead: nothing
        self.assertEqual(TM.astern_step_ref(5.0, -0.05, -0.05, 2.0, 1.0, 0.1)[1], 0.0)   # inside the dead band
        self.assertEqual(TM.astern_step_ref(5.0, -1.0, +0.5, 2.0, 1.0, 0.1)[1], 0.0)   # carried by the current
        self.assertAlmostEqual(TM.astern_step_ref(5.0, -4.0, -4.0, 2.0, 1.0, 0.1)[1], 1.0)   # clipped at 1


class Refusals(unittest.TestCase):
    def test_needs_tiers5_and_is_training_only(self):
        sw = A.read_switches(W.types.SimpleNamespace())
        self.assertEqual(sw["rw_astern"], "old")
        self.assertNotEqual(A.combination_problems(dict(sw, rw_astern="vnext")), [])
        self.assertEqual(A.combination_problems(dict(sw, rw_astern="vnext", rw_terminal="tiers5")), [])
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["rw_astern"], "old")
        self.assertIn("rw_astern", A.CARRIES["hazard_nav"])
        self.assertIn("scatter", A.CARRIED["hazard_nav"])
        ok = dict(sw, rw_astern="vnext", rw_terminal="tiers5")
        self.assertEqual(A.family_problems("hazard_nav", "scatter", ok, trainer=True), [])

    def test_default_adds_nothing(self):
        base = W.preflight(task="journal:scatter")
        same = W.preflight("--a11-rw-astern", "old", task="journal:scatter")
        on = W.preflight("--a11-rw-terminal", "tiers5", "--a11-rw-astern", "vnext", task="journal:scatter")
        for plan in (base, same, on):
            plan.pop("utc", None)
        self.assertEqual(base, same)
        self.assertNotIn("a11", base)
        self.assertEqual(on["a11"]["switches"]["rw_astern"], "vnext")


if __name__ == "__main__":
    unittest.main(verbosity=2)