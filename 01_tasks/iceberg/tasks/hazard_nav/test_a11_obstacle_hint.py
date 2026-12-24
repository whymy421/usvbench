"""A11 rw_obstacle = hint1 (spec 19, owner 2026-11-27; calibration R/RESULT_obstacle_hint_calibration_20261127.md):
CPU tests.

1. Formula layer (tasks/_shared/ppo_vnext_a11_terms.py): h = [max(0, 1 - d / (0.5 L))]^2, P = 0.75 x the rise of the
   encounter's peak h, a new encounter only once the clearance is above 1 L, cap 2 per episode; the tensor stepper equals
   the scalar reference; L-scaled (the same clearance / L series pays the same on both vessels).
2. The REAL HazardNavEnv on the CPU stub (scripted motion = plumbing, not physics): with hint1 on top of tiers5 the env
   reward of a tick changes by exactly (old ray-log term taken out) - (the hint charge recomputed here from the env's
   detected-obstacle clearance); no obstacle within 0.5 L = bit-identical to tiers5 alone; the five tiers from the
   trainer's ACTUAL reward (every stage-3 reward switch on, rw_obstacle hint1, 10 Hz, 1/50, gamma vnext) stay inside
   the spec-4 intervals and ordered; 10 Hz and 60 Hz give the same episode hint total (exactly: the env charges per
   60 Hz control tick whatever the decision rate) and returns within 1 %.
3. rw_obstacle old / vnext unchanged: bit-identical reward + observation digests before / after this change
   (R/OH_hint_calib_20261127/bitident_digest.py; RESULT section 'B').

Run: python -B tasks/hazard_nav/test_a11_obstacle_hint.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import random
import sys
import types
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import test_a11_vnext_stage1 as ST1  # noqa: E402   (installs the stubs, loads the family)
import torch  # noqa: E402
import importlib  # noqa: E402

torch.set_num_threads(1)
S, FAM, T, A11T, A = ST1.S, ST1.FAM, ST1.T, ST1.A11T, ST1.A
TM = importlib.import_module(S.ROOT + "._shared.ppo_vnext_a11_terms")
import test_a11_vnext_stage3_wiring as W  # noqa: E402

DT = ST1.DT
L_BB = A.hull_length_m("blueboat_v2")
L_WV = A.hull_length_m("wamv_vrx_v2_opt1")
HINT_TERMS = ["--a11-rw-progress-amp", "vnext", "--a11-rw-progress-clawback", "on", "--a11-rw-time-cost", "vnext",
              "--a11-rw-obstacle", "hint1", "--a11-rw-astern", "vnext", "--a11-rw-circle", "on"]
FULL = ["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz",
        "10", "--a11-rw-scale", "vnext", "--budget-timesteps", "16000"] + HINT_TERMS


# ------------------------------------------------------------------ 1. formula layer
class Formula(unittest.TestCase):
    def test_constants_and_switch(self):
        # hint2 (spec 21, 2026-11-27) appended after hint1: test_a11_obstacle_hint2.py
        self.assertEqual(A.SWITCHES["rw_obstacle"], ("old", "vnext", "hint1", "hint2"))
        self.assertEqual(A.DEFAULTS["rw_obstacle"], "old")
        self.assertEqual(A11T.STAGE3_VALUES["rw_obstacle"], ("old", "vnext", "hint1", "hint2"))
        self.assertEqual((TM.HINT_ZONE_L, TM.HINT_PAY, TM.HINT_RESET_L, TM.HINT_CAP), (0.5, 0.75, 1.0, 2.0))
        self.assertEqual(TM.HINT_CAP, TM.CAPS["obstacle"])          # spec 5 cap unchanged: the tier proof holds
        self.assertIn("rw_obstacle", A.EN_ROUTE)                    # tiers5 only (owner answer 8)
        sw = dict(A.read_switches(types.SimpleNamespace()), rw_obstacle="hint1")
        self.assertTrue(A.env_active(sw))
        self.assertNotEqual(A.combination_problems(sw), [])
        self.assertEqual(A.combination_problems(dict(sw, rw_terminal="tiers5")), [])
        for carrier, tasks in A.CARRIED.items():
            for task in tasks:
                problems = A.family_problems(carrier, task, dict(sw, rw_terminal="tiers5"))
                self.assertEqual(problems == [], "rw_obstacle" in A.CARRIES[carrier], (carrier, task, problems))

    def test_intensity(self):
        L = 1.2
        for d, want in ((-0.1, 1.0), (0.0, 1.0), (0.15, 0.5625), (0.3, 0.25), (0.6, 0.0), (0.9, 0.0),
                        (math.inf, 0.0)):
            self.assertAlmostEqual(TM.hint_intensity_ref(d, L), want, places=12)
            self.assertAlmostEqual(float(TM.hint_intensity(torch.tensor([d], dtype=torch.float64), L)[0]), want,
                                   places=12)
        self.assertAlmostEqual(TM.hint_intensity_ref(0.5 * L * (1.0 - math.sqrt(0.5)), L), 0.5, places=12)

    def test_encounters_reset_and_cap(self):
        L = 1.0
        hold = [0.1] * 50
        # approach to 0.1 L, hold, leave to 0.8 L (inside 1 L: same encounter), back to 0.1 L: one payment
        series = [2.0, 1.0, 0.4, 0.2] + hold + [0.8, 0.9, 0.3, 0.1, 0.1]
        charges = TM.obstacle_hint_ref(series, L)
        self.assertAlmostEqual(sum(charges), 0.75 * TM.hint_intensity_ref(0.1, L), places=12)
        # leave beyond 1 L, come back: a second encounter pays again
        series2 = series + [1.2, 1.5, 0.3, 0.1]
        self.assertAlmostEqual(sum(TM.obstacle_hint_ref(series2, L)), 2 * 0.75 * TM.hint_intensity_ref(0.1, L),
                               places=12)
        # exactly 1 L is not 'above 1 L': no reset
        series3 = series + [1.0, 0.1]
        self.assertAlmostEqual(sum(TM.obstacle_hint_ref(series3, L)), 0.75 * TM.hint_intensity_ref(0.1, L), places=12)
        # contact peak = 1: one encounter pays P; three contacts with resets in between hit the cap 2
        touch = [2.0, 0.0, 2.0, -0.05, 2.0, 0.0, 2.0, 0.0]
        c = TM.obstacle_hint_ref(touch, L)
        self.assertAlmostEqual(c[1], 0.75, places=12)
        self.assertAlmostEqual(sum(c), 2.0, places=12)
        self.assertAlmostEqual(c[5], 0.5, places=12)              # the third contact is cut to the cap
        self.assertEqual(c[7], 0.0)

    def test_tensor_equals_reference(self):
        rng = random.Random(7)
        n, ticks = 6, 900
        series = []
        for _ in range(n):
            d, out = rng.uniform(0.0, 3.0), []
            for _ in range(ticks):
                d = max(-0.05, d + rng.gauss(0.0, 0.04))
                out.append(d)
            series.append(out)
        L = L_BB
        hint = TM.ObstacleHint(n, L)
        got = torch.zeros(n, ticks, dtype=torch.float64)
        for k in range(ticks):
            d = torch.tensor([s[k] for s in series], dtype=torch.float64)
            got[:, k] = hint.step(TM.hint_intensity(d, L), d)
        for i in range(n):
            want = torch.tensor(TM.obstacle_hint_ref(series[i], L), dtype=torch.float64)
            self.assertLess(float((got[i] - want).abs().max()), 1e-15)
        self.assertTrue(bool((hint.total <= TM.HINT_CAP + 1e-12).all()))
        # reset of one row
        hint.reset(torch.tensor([0]))
        self.assertEqual((float(hint.total[0]), float(hint.peak[0]), int(hint.encounters[0])), (0.0, 0.0, 0))

    def test_vessel_invariance(self):
        """The same clearance / L series pays the same on both vessels (everything in hull lengths)."""
        rng = random.Random(3)
        rel = [max(-0.02, 0.9 + 0.8 * math.sin(0.01 * k) + rng.gauss(0, 0.02)) for k in range(3000)]
        bb = TM.obstacle_hint_ref([r * L_BB for r in rel], L_BB)
        wv = TM.obstacle_hint_ref([r * L_WV for r in rel], L_WV)
        self.assertLess(max(abs(a - b) for a, b in zip(bb, wv)), 1e-12)
        self.assertGreater(sum(bb), 0.0)


# ------------------------------------------------------------------ 2. the real env (CPU stub)
def detected_min_clearance(env):
    detail = env._a11.obstacle_detail
    return float(detail["dmin"][0])


class EnvDecomposition(unittest.TestCase):
    def test_scatter_straight_at_the_pillar(self):
        """hint1 vs tiers5 alone, same scripted run into the blocking pillar: per tick the difference is the old
        ray-log term (recomputed from the legacy rays) minus the hint charge (recomputed from the env's detected
        clearance with the scalar reference)."""
        env = W.make_env("scatter", {"rw_terminal": "tiers5", "rw_obstacle": "hint1"})
        ST1.Script(env, [W.plan_line(2.0)])
        env.reset()
        base = W.make_env("scatter", {"rw_terminal": "tiers5"})
        ST1.Script(base, [W.plan_line(2.0)])
        base.reset()
        cfg = env.cfg
        L = env._a11.hull_length
        ds, worst, ticks, code = [], 0.0, 0, None
        charged = []
        for k in range(1500):
            _, r1, te, tr, _ = env.step(torch.zeros(1, 2))
            _, r0, _, _, _ = base.step(torch.zeros(1, 2))
            ticks += 1
            rays = env._ray_ranges_m()
            cap = cfg.safe_clearance_m + cfg.half_beam_m
            old = float(-cfg.reward_prox_scale * env.control_step_s
                        * torch.log(rays.clamp(cfg.prox_ray_floor_m, cap) / cap).mean(dim=-1)[0])
            ds.append(detected_min_clearance(env))
            want_charge = TM.obstacle_hint_ref(ds, L)[-1]
            charged.append(want_charge)
            if bool(te | tr):
                # the terminal tick: the env has already reset the row when step() returns, so the legacy rays read
                # here are the NEW episode's; the hint charge of that tick is checked through the settled record below
                code = int(env.termination_reason[0])
                terminal = float(env._a11.terminal_now[0])
                break
            worst = max(worst, abs(float(r1[0] - r0[0]) - (old - want_charge)))
        self.assertEqual(code, 2)                                          # the pillar
        self.assertLess(worst, 2e-6)
        total = sum(charged)
        self.assertAlmostEqual(total, 0.75 * max(TM.hint_intensity_ref(d, L) for d in ds), places=9)
        self.assertAlmostEqual(env._a11.last_outcome[0]["stage3_terms_raw"]["obstacle"], total, places=12)
        first = next(i for i, c in enumerate(charged) if c > 0)
        print("\n  hint1 on scatter (2 m/s straight at the pillar): %d ticks, first charge %.2f s before contact, "
              "total %.3f (P x peak h, peak h %.3f), worst |diff - want| %.2e, terminal %.0f"
              % (ticks, (ticks - 1 - first) * DT, total, max(TM.hint_intensity_ref(d, L) for d in ds), worst, terminal))

    def test_no_obstacle_near_is_bit_identical(self):
        """reach (no obstacle at all): hint1 on top of tiers5 = tiers5 alone, bit for bit (the old ray-log term is 0
        there too)."""
        rs = []
        for attrs in ({"rw_terminal": "tiers5"}, {"rw_terminal": "tiers5", "rw_obstacle": "hint1"}):
            env, out = W.env_rewards("reach", attrs, [W.plan_line(1.5)], 600)
            rs.append(torch.stack(out))
        self.assertTrue(torch.equal(rs[0], rs[1]))


class FiveTiersHint(unittest.TestCase):
    """Spec 13 items 2, 3, 7 with every stage-3 reward switch on and rw_obstacle hint1: the discounted return
    recomputed from what PPO is fed falls inside the spec-4 interval of its tier, ordered, each term under its cap."""

    def test_tiers(self):
        reach = ST1.Pipeline("reach", [ST1.plan_go(0.6), ST1.plan_go(1.3), ST1.plan_stay(), ST1.plan_astern(5.0),
                                       ST1.plan_out_at(lambda lines: 30), W.plan_go_then_out(0.99), W.plan_spin(1.0)],
                             FULL)
        scatter = ST1.Pipeline("scatter", [ST1.plan_go_speed(2.0)], FULL)
        try:
            rewards, flags, outcome = reach.run_first_episodes()
            s_rewards, s_flags, s_outcome = scatter.run_first_episodes()
        finally:
            reach.close()
            scatter.close()
        rows = [(reach, rewards, flags, outcome, i, tier) for i, tier in
                enumerate(("on_time", "late", "safe_failure", "abnormal_timeout", "dangerous", "dangerous",
                           "abnormal_timeout"))] + [(scatter, s_rewards, s_flags, s_outcome, 0, "dangerous")]
        values = []
        print("\n  hint1, every stage-3 reward switch on (10 Hz, 1/50, gamma vnext):")
        for pipe, rw, fl, oc, row, tier in rows:
            o = oc[row]
            self.assertEqual(o["tier"], tier, o)
            full = A.discounted_return(rw[row], pipe.gamma) / pipe.scale()
            lo, hi = ST1.SPEC_INTERVALS[tier]
            terms = o["stage3_terms_raw"]
            print("    %-17s code %d return %8.3f  [%6.1f, %6.1f]  obstacle %.4f" % (tier, o["code"], full, lo, hi,
                                                                                   terms["obstacle"]))
            self.assertTrue(lo <= full <= hi, (tier, full))
            self.assertLessEqual(terms["obstacle"], TM.HINT_CAP + 1e-12)
            values.append(full)
        on_time, late, safe, abnormal, danger, far, spin, crash = values
        self.assertTrue(on_time > late > safe > max(abnormal, spin) > max(danger, far, crash))
        self.assertGreater(s_outcome[0]["stage3_terms_raw"]["obstacle"], 0.5)     # the pillar crash paid the hint


class TenVersusSixtyHint(unittest.TestCase):
    def test_same_trajectory(self):
        """Same trajectories at 10 Hz and 60 Hz (gamma vnext at each rate): the episode hint totals are equal (the env
        charges per 60 Hz control tick in both) and the returns within 1 % (spec 13.8)."""
        out = {}
        for hz in ("10", "60"):
            args = ["--a11-rw-terminal", "tiers5", "--a11-gamma-rule", "vnext", "--a11-decision-hz", hz,
                    "--a11-rw-scale", "vnext", "--budget-timesteps", "16000" if hz == "10" else "96000"] + HINT_TERMS
            pipe = ST1.Pipeline("scatter", [ST1.plan_go_speed(2.0), ST1.plan_go_speed(1.0)], args)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=60000)
                out[hz] = ([A.discounted_return(r, pipe.gamma) / pipe.scale() for r in rewards],
                           [o["stage3_terms_raw"]["obstacle"] for o in outcome], [o["tier"] for o in outcome])
            finally:
                pipe.close()
        self.assertEqual(out["10"][2], out["60"][2])
        for a, b in zip(out["10"][1], out["60"][1]):
            self.assertEqual(a, b)
        for a, b in zip(out["10"][0], out["60"][0]):
            self.assertLessEqual(abs(a - b), 0.01 * max(abs(a), abs(b)), (a, b))
        print("\n  hint1 10 Hz vs 60 Hz: hint totals %s vs %s; returns %s vs %s; tiers %s"
              % (out["10"][1], out["60"][1], ["%.4f" % v for v in out["10"][0]], ["%.4f" % v for v in out["60"][0]],
                 out["10"][2]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
