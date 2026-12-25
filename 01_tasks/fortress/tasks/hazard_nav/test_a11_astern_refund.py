"""A11 v7, spec 17 item 8 (controller 2026-11-26 late): the long-astern event charge is paid back on the terminal tick
of every NON-success tier (safe failure, abnormal timeout, dangerous); the success tiers keep it. CPU tests.

The refund is carried forward at the PPO's own per-control-tick discount (AsternEvent.carry: owed = owed / gamma_tick +
charge), so a failure tier's DISCOUNTED return (= what spec 4's intervals are about) is the return without the event.
Every return is recomputed FROM THE REWARDS THE SKRL-LIKE RECORDER RECEIVES (tasks/hazard_nav/test_a11_vnext_stage1
Pipeline: the REAL HazardNavEnv on the CPU stub, the REAL preflight and trainer pieces; scripted motion = plumbing, not
physics). The family-engine side: tasks/harbor_mission/test_a11_harbour_astern_refund.py.

Run: python -B tasks/hazard_nav/test_a11_astern_refund.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import random
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import test_a11_vnext_stage1 as ST1  # noqa: E402   (installs the stubs, loads the family)
import test_a11_astern_event as EV  # noqa: E402
import torch  # noqa: E402
import importlib  # noqa: E402

torch.set_num_threads(1)
S, A = ST1.S, ST1.A
TM = importlib.import_module(S.ROOT + "._shared.ppo_vnext_a11_terms")
DT = ST1.DT
assert EV.FULL[-len(EV.EVENT):] == EV.EVENT
FULL_OFF = EV.FULL[:-len(EV.EVENT)]                  # the same run without --a11-rw-astern-event vnext
FAILURE = ("safe_failure", "abnormal_timeout", "dangerous")
TOL = 2e-4      # raw points: the env reward is float32 (a 60-point tier value carries ~4e-6 per tick)


def plan_astern_then_out(seconds, out_tick, speed=0.5):
    """Astern ``seconds`` (event fires at 3 s), stopped, then out of bounds at ``out_tick`` (dangerous)."""
    astern, out = ST1.plan_astern(seconds, speed), ST1.plan_out_at(lambda lines: out_tick)

    def f(t, sc, lines):
        return out(t, sc, lines) if t >= out_tick * DT - 1.0e-9 else astern(t, sc, lines)
    return f


PLANS = [ST1.plan_go(0.6), EV.astern_then_go(3.5, 0.3, 0.9), ST1.plan_go(1.3), EV.astern_then_go(3.5, 0.3, 1.3),
         ST1.plan_stay(), EV.twitch(2.9, 0.2, 2.9), ST1.plan_astern(5.0), ST1.plan_out_at(lambda lines: 30),
         plan_astern_then_out(4.5, 600)]
LABELS = ["on_time", "on_time+astern 3.5 s", "late", "late+astern 3.5 s", "safe (stay)", "safe (2.9+0.2+2.9)",
          "abnormal (astern 5 s)", "dangerous (out@30)", "dangerous (astern 4.5 s, out@600)"]
TIERS = ["on_time", "on_time", "late", "late", "safe_failure", "safe_failure", "abnormal_timeout", "dangerous",
         "dangerous"]


def returns(args, plans=PLANS):
    pipe = ST1.Pipeline("reach", list(plans), args)
    try:
        rewards, flags, outcome = pipe.run_first_episodes(max_steps=60000)
        values = [A.discounted_return(r, pipe.gamma) / pipe.scale() for r in rewards]
        plain = [sum(float(v) for v in r) / pipe.scale() for r in rewards]
        return values, plain, flags, outcome, pipe.gamma
    finally:
        pipe.close()


# ------------------------------------------------------------------ formula layer
class Formula(unittest.TestCase):
    def test_refund_cancels_the_discounted_charges(self):
        rng = random.Random(8)
        for gamma in (1.0, 0.99998, 0.9993):
            n, ticks = 6, 2500
            ev = TM.AsternEvent(n)
            paid = torch.zeros(n, dtype=torch.float64)
            charged = torch.zeros(n, dtype=torch.float64)
            ends = [rng.randrange(200, ticks) for _ in range(n)]
            for k in range(ticks):
                c = torch.tensor([rng.random() * 0.4 if rng.random() < 0.05 and k <= ends[i] else 0.0
                                  for i in range(n)], dtype=torch.float64)
                ev.carry(c, gamma)
                charged += c * gamma ** k
                rows = [i for i in range(n) if ends[i] == k and i % 2 == 0]     # odd rows: success, kept
                paid += ev.refund(rows) * gamma ** k
            for i in range(n):
                if i % 2 == 0:
                    self.assertAlmostEqual(float(paid[i]), float(charged[i]), places=9)
                    self.assertTrue(bool(ev.refunded[i]))
                else:
                    self.assertEqual(float(paid[i]), 0.0)
        ev.reset(torch.tensor([0]))
        self.assertEqual((float(ev.owed[0]), bool(ev.refunded[0]), float(ev.refund_paid[0])), (0.0, False, 0.0))


# ------------------------------------------------------------------ tiers, switch on vs off (10 Hz)
class TiersAndSwitchOff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.on = returns(EV.FULL)
        cls.off = returns(FULL_OFF)

    def test_tiers_intervals_order_and_failure_equals_off(self):
        v_on, p_on, flags, out_on, gamma = self.on
        v_off, p_off, _, out_off, _ = self.off
        table = []
        for row, (label, tier) in enumerate(zip(LABELS, TIERS)):
            self.assertEqual(out_on[row]["tier"], tier, (label, out_on[row]))
            self.assertEqual(out_off[row]["tier"], tier, label)
            self.assertEqual(flags[row], (True, False), label)
            ev = out_on[row]["astern_event"]
            lo, hi = ST1.SPEC_INTERVALS[tier]
            table.append((label, tier, v_on[row], v_off[row], v_on[row] - v_off[row], lo, hi, lo <= v_on[row] <= hi,
                          ev["charged"], ev["refunded"], ev["refund_paid"]))
            if tier in FAILURE:
                self.assertTrue(ev["refunded"], label)
                self.assertLess(abs(v_on[row] - v_off[row]), TOL, label)          # discounted: as without the event
                self.assertTrue(lo <= v_on[row] <= hi, (label, v_on[row]))
            else:
                self.assertFalse(ev["refunded"], label)
                self.assertEqual(ev["refund_paid"], 0.0)
        for row in (5, 6, 8):                                                     # the charge was really there
            self.assertGreater(out_on[row]["astern_event"]["charged"], 15.0 - 1e-6, LABELS[row])
            # paid back more than charged (carried forward at 1 / gamma), never less
            self.assertGreaterEqual(out_on[row]["astern_event"]["refund_paid"],
                                    out_on[row]["astern_event"]["charged"] - 1e-9)
        for row in (1, 3):                                                        # success keeps it
            self.assertLess(v_on[row], v_off[row] - 15.0, LABELS[row])
        on, on_a, late, late_a, safe, safe_tw, abnormal, danger, danger_a = v_on
        self.assertGreater(on, on_a)
        self.assertGreaterEqual(on_a, late)
        self.assertGreater(late, late_a)
        self.assertGreater(late_a, 0.0)                                           # spec 17.4: 'at least 0'
        self.assertGreater(min(late_a, 0.0), max(safe, safe_tw))
        self.assertGreater(min(safe, safe_tw), abnormal)
        self.assertGreater(abnormal, max(danger, danger_a))
        self.assertTrue(ST1.SPEC_INTERVALS["on_time"][0] <= on_a <= ST1.SPEC_INTERVALS["on_time"][1])
        print("\n  spec 17 item 8 (reach BlueBoat, every new term, 10 Hz, gamma vnext %.8f, from the PPO feed):" % gamma)
        print("  %-34s %-17s  event on  event off      diff  spec-4 interval  inside  charged  refunded  paid"
              % ("trajectory", "tier"))
        for r in table:
            print("  %-34s %-17s %9.4f %10.4f %9.5f  [%6.1f, %6.1f]  %-6s %7.3f  %-8s %6.3f" % r)
        # what a plain (undiscounted) refund would leave: the discounted return minus the plain-sum difference
        for row in (5, 6, 8):
            plain_gap = (p_on[row] - p_off[row])
            print("  %-34s undiscounted sum on - off: %.5f (the carried refund repays the discount too)"
                  % (LABELS[row], plain_gap))


# ------------------------------------------------------------------ 10 Hz = 60 Hz
class TenVersusSixty(unittest.TestCase):
    def test_rates(self):
        plans = [EV.astern_then_go(3.5, 0.3, 0.9), EV.twitch(2.9, 0.2, 2.9), ST1.plan_astern(5.0),
                 plan_astern_then_out(4.5, 600)]
        out = {}
        for hz in ("10", "60"):
            base = ["--a11-rw-terminal", "tiers5", "--a11-gamma-rule", "vnext", "--a11-decision-hz", hz,
                    "--a11-rw-scale", "vnext", "--budget-timesteps", "16000" if hz == "10" else "96000"] + EV.NEW_TERMS
            on = returns(base + EV.EVENT, plans)
            off = returns(base, plans)
            out[hz] = (on[0], off[0], [o["tier"] for o in on[3]], [o["astern_event"]["charged"] for o in on[3]])
            for row in (1, 2, 3):
                self.assertLess(abs(on[0][row] - off[0][row]), TOL, (hz, row))
            self.assertLess(on[0][0], off[0][0] - 15.0)
        self.assertEqual(out["10"][2], out["60"][2])
        self.assertEqual(out["10"][3], out["60"][3])
        for a, b in zip(out["10"][0], out["60"][0]):
            self.assertLessEqual(abs(a - b), 0.01 * max(abs(a), abs(b)), (a, b))
        print("\n  10 Hz event on %s / off %s; 60 Hz event on %s / off %s; tiers %s"
              % (["%.4f" % v for v in out["10"][0]], ["%.4f" % v for v in out["10"][1]],
                 ["%.4f" % v for v in out["60"][0]], ["%.4f" % v for v in out["60"][1]], out["10"][2]))


class EnvNeedsTheDiscount(unittest.TestCase):
    def test_refusal_without_the_tick_discount(self):
        with self.assertRaises(A.A11Error) as ctx:
            EV.env_rewards("reach", {"rw_terminal": "tiers5", "rw_astern_event": "vnext"}, [ST1.plan_stay()], 1)
        self.assertIn(A.PROGRESS_GAMMA_FIELD, str(ctx.exception))
        blk = ST1.Pipeline("reach", [ST1.plan_stay()], EV.FULL)
        try:
            self.assertIsNotNone(blk.plan["a11"]["progress_gamma_tick"])
            self.assertEqual(blk.env._a11.gamma_tick, blk.plan["a11"]["progress_gamma_tick"])
        finally:
            blk.close()
        only = ["--a11-rw-terminal", "tiers5", "--a11-gamma-rule", "vnext"] + EV.EVENT   # event without progress
        blk = ST1.Pipeline("reach", [ST1.plan_stay()], only)
        try:
            g = blk.plan["a11"]["progress_gamma_tick"]
            self.assertAlmostEqual(g, blk.gamma, places=15)                       # 60 Hz: hold 1
            blk.env.reset()
            for _ in range(5):
                blk.wrapped.step(torch.zeros(1, 2))
            summary = blk.installed.summary()
            self.assertTrue(summary["consistent"], summary["problems"])        # the discount check passes
        finally:
            blk.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
