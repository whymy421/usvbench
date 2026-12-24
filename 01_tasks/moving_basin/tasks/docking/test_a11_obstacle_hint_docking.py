"""A11 rw_obstacle = hint1 (spec 19, 2026-11-27) on the docking family (the shared engine tasks/_shared/a11_family.py;
the berth walls are NOT exempt, as for the spec-5.2 term): CPU tests on the docking harness of test_a11_docking.py.

1. Five tiers from the trainer's ACTUAL reward with every stage-3 reward switch on and rw_obstacle hint1 (10 Hz, 1/50,
   gamma vnext): inside the spec-4 intervals and ordered; the hint is recorded per episode (last_outcome
   'obstacle_hint') and stays under its cap; a scripted on-time docking along the layout's vias pays the berth-wall hint
   (printed; the calibration's geometric ideal is 0.13, R/RESULT_obstacle_hint_calibration_20261127.md 2.3).
2. The hint charge per tick = the scalar reference on the engine's own detected clearance (obstacle_detail['dmin']).

Run: python -B tasks/docking/test_a11_obstacle_hint_docking.py   (CPU, 1 thread)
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
import test_a11_docking as TD  # noqa: E402   (installs the docking stubs and helpers)

H, A, TM = TD.H, TD.A, TD.TM
HINT_TERMS = [("hint1" if v == "vnext" and k == "--a11-rw-obstacle" else v) for k, v in
              zip(H.NEW_TERMS[0::2], H.NEW_TERMS[1::2])]
HINT_ARGS = [x for pair in zip(H.NEW_TERMS[0::2], HINT_TERMS) for x in pair]
FULL = H.FULL_BASE + HINT_ARGS + ["--a11-rw-dock-entry", "on"]


class FiveTiersHint(unittest.TestCase):
    def test_tiers_inside_spec_intervals_and_ordered(self):
        self.assertIn("hint1", FULL)
        plans = [TD.plan_dock(0.6), TD.plan_dock(1.3), H.plan_stay(), H.plan_astern(5.0, speed=0.3),
                 H.plan_spin(1.0), H.plan_out_at(30, TD.OUT), TD.plan_dock(0.6, then_out=(0.99, TD.OUT))]
        expected = [("on_time", "on_time"), ("late", "late"), ("stay", "safe_failure"),
                    ("astern 5 s", "abnormal_timeout"), ("spin", "abnormal_timeout"), ("out @30", "dangerous"),
                    ("99% then out", "dangerous")]
        pipe = H.Pipeline(TD.TASK, "blueboat", FULL, TD.build(len(plans)), plans, TD.info)
        try:
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=4000)
            table = H.tier_rows(self, pipe, rewards, flags, outcome, expected, TD.CAPS)
            summary = pipe.installed.summary()
        finally:
            pipe.close()
        H.print_table("docking, BlueBoat, every reward switch on with rw_obstacle hint1 (10 Hz, 1/50, gamma vnext)",
                      table)
        returns = {row[0]: row[4] for row in table}
        for row in table:
            self.assertTrue(row[5], row)
        self.assertTrue(returns["on_time"] > returns["late"] > returns["stay"] > max(returns["astern 5 s"],
                        returns["spin"]) > max(returns["out @30"], returns["99% then out"]))
        for o in outcome:
            self.assertIn("obstacle_hint", o)
            self.assertAlmostEqual(o["obstacle_hint"]["charged"], o["stage3_terms_raw"]["obstacle"], places=12)
            self.assertLessEqual(o["obstacle_hint"]["charged"], TM.HINT_CAP + 1e-12)
        print("  hint per episode (charged / encounters / peak h): %s" % [
            (round(o["obstacle_hint"]["charged"], 3), o["obstacle_hint"]["encounters"],
             round(o["obstacle_hint"]["peak_h"], 3)) for o in outcome])
        self.assertTrue(summary["consistent"], summary["problems"])
        self.assertEqual(summary["env"]["stage3"]["obstacle_hint"], TM.HINT_RULE)


class ChargeEqualsReference(unittest.TestCase):
    def test_per_tick(self):
        env = TD.make_env({"rw_terminal": "tiers5", "rw_obstacle": "hint1"}, 1)
        H.Script(env, [TD.plan_dock(0.6)], TD.info)
        env.reset()
        L = env._a11.hull_length
        ds, worst, ticks = [], 0.0, 0
        prev_total = 0.0
        for _ in range(4000):
            _, r, te, tr, _ = env.step(torch.zeros(1, 2))
            ticks += 1
            ds.append(float(env._a11.obstacle_detail["dmin"][0]))
            want = TM.obstacle_hint_ref(ds, L)[-1]
            if bool(te | tr):
                got = env._a11.last_outcome[0]["obstacle_hint"]["charged"] - prev_total
                worst = max(worst, abs(got - want))
                break
            total = float(env._a11.ep_terms["obstacle"][0])
            worst = max(worst, abs((total - prev_total) - want))
            prev_total = total
        self.assertLess(worst, 1e-12)
        print("\n  docking hint1, scripted on-time docking: %d ticks, min detected clearance %.3f m (%.3f L), hint "
              "total %.4f" % (ticks, min(ds), min(ds) / L, sum(TM.obstacle_hint_ref(ds, L))))


if __name__ == "__main__":
    unittest.main(verbosity=2)
