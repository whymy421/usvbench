"""A11 v7, spec 17 item 8 on the FAMILY engine (tasks/_shared/a11_family.py), harbour BlueBoat: the long-astern event
charge is paid back (carried at the PPO per-tick discount) on the terminal tick of every non-success tier; success
tiers keep it. Same rows of two pipelines (event on / off, otherwise identical: every new term + spec-18 p + claw-back,
gamma vnext, 10 Hz, 1/50); returns recomputed from what the skrl-like recorder receives. CPU tests.

Run: python -B tasks/harbor_mission/test_a11_harbour_astern_refund.py   (CPU, 1 thread)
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
import test_a11_harbour_progress as HP  # noqa: E402   (installs the stubs)
import torch  # noqa: E402

torch.set_num_threads(1)
H = HP.H
FULL_ON = HP.FULL
FULL_OFF = H.FULL_BASE + HP.PROGRESS + HP.SKELETON
FAILURE = ("safe_failure", "abnormal_timeout", "dangerous")
TOL = 2e-4


def plan_astern_then_rush(seconds=4.0, speed=0.3):
    return HP.plan(lambda tr, w, lines, lay: tr.straight(-speed * seconds, speed)
                   .go([(0.0, 0.0), (float(lay.goal[0]), 0.0)], 2.5))


class FamilyRefund(unittest.TestCase):
    def test_on_vs_off(self):
        plans = [HP.plan_witness(0.6), HP.plan_astern_then_witness(3.5, 0.3, 0.9), H.plan_stay(),
                 H.plan_astern(5.0, speed=0.3), HP.plan_rush_straight(), plan_astern_then_rush()]
        labels = ["on_time", "on_time+astern 3.5 s", "safe (stay)", "abnormal (astern 5 s)", "dangerous (rush)",
                  "dangerous (astern 4 s, rush)"]
        tiers = ["on_time", "on_time", "safe_failure", "abnormal_timeout", "dangerous", "dangerous"]
        res = {}
        for name, args in (("on", FULL_ON), ("off", FULL_OFF)):
            pipe = H.Pipeline(HP.TASK, "blueboat", args, HP.build(len(plans)), plans)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=8000)
                res[name] = ([H.discounted(r, pipe.gamma) / pipe.scale() for r in rewards], flags, outcome,
                             [H.tier_interval(pipe, tier, len(r)) for r, tier in zip(rewards, tiers)])
                summary = pipe.installed.summary()
                self.assertTrue(summary["consistent"], summary["problems"])
            finally:
                pipe.close()
        v_on, flags, out_on, spans = res["on"]
        v_off, _, out_off, _ = res["off"]
        rows = []
        for row, (label, tier) in enumerate(zip(labels, tiers)):
            self.assertEqual(out_on[row]["tier"], tier, (label, out_on[row]))
            self.assertEqual(out_off[row]["tier"], tier, label)
            self.assertEqual(flags[row], (True, False), label)
            ev = out_on[row]["astern_event"]
            lo, hi = spans[row]                          # dangerous follows the harbour crash value (85)
            rows.append((label, tier, v_on[row], v_off[row], v_on[row] - v_off[row], lo, hi, lo <= v_on[row] <= hi,
                         ev["charged"], ev["refunded"], ev["refund_paid"]))
            if tier in FAILURE:
                self.assertTrue(ev["refunded"], label)
                self.assertLess(abs(v_on[row] - v_off[row]), TOL, label)
                self.assertTrue(lo <= v_on[row] <= hi, (label, v_on[row]))
            else:
                self.assertFalse(ev["refunded"], label)
        self.assertGreater(out_on[3]["astern_event"]["charged"], 15.0 - 1e-6)
        self.assertGreater(out_on[5]["astern_event"]["charged"], 15.0 - 1e-6)
        self.assertLess(v_on[1], v_off[1] - 15.0)                                 # success keeps the charge
        on, on_a, safe, abnormal, danger, danger_a = v_on
        self.assertTrue(on > on_a > safe > abnormal > max(danger, danger_a), v_on)
        print("\n  spec 17 item 8, harbour BlueBoat (family engine, 10 Hz, from the PPO feed):")
        print("  %-30s %-17s  event on  event off      diff  spec-4 interval  inside  charged  refunded  paid"
              % ("trajectory", "tier"))
        for r in rows:
            print("  %-30s %-17s %9.4f %10.4f %9.5f  [%6.1f, %6.1f]  %-6s %7.3f  %-8s %6.3f" % r)


if __name__ == "__main__":
    unittest.main(verbosity=2)
