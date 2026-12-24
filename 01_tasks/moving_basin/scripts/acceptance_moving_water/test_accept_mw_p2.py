"""MW-P2 (史进 12-11; in-level share 总管 12-11) acceptance of the moving water training mixture, beside
test_accept_moving_water.py (whose M1 pins the OLD rule "appearing only, dynamic 0" and is superseded by this file for
the mixture item). Same helpers (_accept_common: USVB_TREE, the trainer's own preflight builds the mixture).

  P1 the trainer's d1_d2 mixture for moving_basin carries the ladder: suites = 6 + dynamic, no rotating pair,
     block 20, calm 6; every block of every env 6 / 7 / 7, each of the 7 categories once at D1 and once at D2
     (L1 = dynamic@D1, L2 = dynamic@D2); 64 envs x 240 episodes: 30 / 35 / 35 % exactly, dynamic 2 / 20.
  P2 the plan's mixture block says so (decision text, slot tokens D1 / D2 with dynamic, ladder preset records).
Runs beside the acceptance helpers of the moving water spec (not in this repo: _accept_common.py sha256 a7246deb...,
_hn_common.py 887fa9d9..., _fam_common.py e4662b77...); test_accept_moving_water.py M1 (00c4f7fe...) is SUPERSEDED by P1
here for the mixture item (MW-P2 review 12-11 item 2) and fails by design on an MW-P2 tree (dynamic 1536 != 0).
Run: $env:USVB_TREE = '<tree>'; python -B test_accept_mw_p2.py   (from the helpers' folder)
"""
import collections
import unittest

import _accept_common as AC
from _hn_common import trainer_mixture

TASK = "moving_basin"
FRAMES = ("--a11-obs-frames", "3", "--a11-obs-frames-spacing", "0p5_1p5")


class MixP2(unittest.TestCase):
    def test_P1_ladder_mixed_6_7_7(self):
        plan, m = trainer_mixture(TASK, "--a11-route-starts", "on", *FRAMES)
        self.assertEqual(tuple(m.suites), ("waves", "wind", "current", "actuator", "perception", "dynamic",
                                           "appearing"))
        self.assertFalse(m.rotating_pair)
        self.assertEqual((int(m.block_length), int(m.calm_slots)), (20, 6))
        self.assertEqual(set(AC.block_counts(m)), {(6, 7, 7)})
        per_block = collections.Counter()
        for env in range(16):
            for block in range(12):
                rows = [m._slot_d1_d2(env, k) for k in range(20 * block, 20 * block + 20)]
                for level in (1, 2):
                    cats = sorted(c.split(".")[0] for c, d in rows if d == level)
                    self.assertEqual(cats, sorted(m.suites), (env, block, level))
                per_block[(rows.count(("dynamic", 1)), rows.count(("dynamic", 2)))] += 1
        fam, lvl = AC.schedule_counts(m)
        total = sum(lvl.values())
        print("\n  MW-P2 schedule (64 envs x 240 episodes): block %d, families %s, levels %s; per block (L1, L2) %s"
              % (m.block_length, dict(fam), dict(lvl), dict(per_block)))
        self.assertEqual(dict(per_block), {(1, 1): 16 * 12})
        self.assertEqual((lvl[0] / total, lvl[1] / total, lvl[2] / total), (0.30, 0.35, 0.35))
        self.assertEqual(fam["dynamic"] / total, 0.10)

    def test_P2_plan_mixture_block(self):
        plan, m = trainer_mixture(TASK, "--a11-route-starts", "on", *FRAMES)
        mm = plan["mixture"]["mixture_mode"]
        print("\n  plan mixture: decision %r; D1 %s; D2 %s; dynamic D2 record %s"
              % (mm["decision"], mm["slot_tokens"]["D1"], mm["slot_tokens"]["D2"],
                 mm["slot_presets"]["D2"]["dynamic"]))
        self.assertTrue(mm["decision"].startswith("MW-P2"))
        self.assertIn("dynamic=D1", mm["slot_tokens"]["D1"])
        self.assertIn("dynamic=D2", mm["slot_tokens"]["D2"])
        self.assertEqual(mm["slot_presets"]["D2"]["dynamic"]["rule"], "moving_basin_v2 ladder L2")
        self.assertEqual(plan["mixture"]["block_length"], 20)
        self.assertIn("dynamic=D2", plan["admission_d2"]["stack_tokens"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
