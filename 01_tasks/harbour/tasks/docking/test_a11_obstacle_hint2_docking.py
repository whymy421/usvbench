"""A11 rw_obstacle = hint2 (spec 21, controller 2026-11-27) on the docking family (the shared engine
tasks/_shared/a11_family.py; the berth walls are NOT exempt, as for hint1 and the spec-5.2 term): CPU tests on the
docking harness of test_a11_docking.py.

1. Five tiers from the trainer's ACTUAL reward with every stage-3 reward switch on and rw_obstacle hint2 (10 Hz, 1/50,
   gamma vnext): inside the spec-4 intervals and ordered; the hint is recorded per episode (last_outcome
   'obstacle_hint' with variant 'hint2') and stays under its cap.
2. Per tick on a scripted on-time docking: the engine's h equals the scalar reference recomputed from its detected
   clearances and closing times (terms.hint2_intensity_ref) and the charge equals the payment reference on that h
   series; the per-disk tau equals terms.hint2_geometry_ref from the env's own pose / COM velocity / yaw rate.

Run: python -B tasks/docking/test_a11_obstacle_hint2_docking.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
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
HINT2_TERMS = [("hint2" if v == "vnext" and k == "--a11-rw-obstacle" else v) for k, v in
               zip(H.NEW_TERMS[0::2], H.NEW_TERMS[1::2])]
HINT2_ARGS = [x for pair in zip(H.NEW_TERMS[0::2], HINT2_TERMS) for x in pair]
FULL = H.FULL_BASE + HINT2_ARGS + ["--a11-rw-dock-entry", "on"]


class FiveTiersHint2(unittest.TestCase):
    def test_tiers_inside_spec_intervals_and_ordered(self):
        self.assertIn("hint2", FULL)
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
        H.print_table("docking, BlueBoat, every reward switch on with rw_obstacle hint2 (10 Hz, 1/50, gamma vnext)",
                      table)
        returns = {row[0]: row[4] for row in table}
        for row in table:
            self.assertTrue(row[5], row)
        self.assertTrue(returns["on_time"] > returns["late"] > returns["stay"] > max(returns["astern 5 s"],
                        returns["spin"]) > max(returns["out @30"], returns["99% then out"]))
        for o in outcome:
            self.assertEqual(o["obstacle_hint"]["variant"], "hint2")
            self.assertAlmostEqual(o["obstacle_hint"]["charged"], o["stage3_terms_raw"]["obstacle"], places=12)
            self.assertLessEqual(o["obstacle_hint"]["charged"], TM.HINT_CAP + 1e-12)
            self.assertLessEqual(o["obstacle_hint"]["tau_led_charged"], o["obstacle_hint"]["charged"] + 1e-12)
        print("  hint2 per episode (charged / time-zone-led / encounters / peak h): %s" % [
            (round(o["obstacle_hint"]["charged"], 3), round(o["obstacle_hint"]["tau_led_charged"], 3),
             o["obstacle_hint"]["encounters"], round(o["obstacle_hint"]["peak_h"], 3)) for o in outcome])
        self.assertTrue(summary["consistent"], summary["problems"])
        self.assertEqual(summary["env"]["stage3"]["obstacle_hint"], TM.HINT2_RULE)


class ChargeEqualsReference(unittest.TestCase):
    def test_per_tick(self):
        env = TD.make_env({"rw_terminal": "tiers5", "rw_obstacle": "hint2"}, 1)
        H.Script(env, [TD.plan_dock(0.6)], TD.info)
        env.reset()
        a = env._a11
        L, t_stop = a.hull_length, a.stop_time
        hs, ds, worst, worst_h, worst_tau, ticks, prev_total = [], [], 0.0, 0.0, 0.0, 0, 0.0
        h1_ticks = led = 0
        for _ in range(4000):
            _, r, te, tr, _ = env.step(torch.zeros(1, 2))
            ticks += 1
            detail = a.obstacle_detail
            if not bool(te | tr):
                # tau of every detected disk from the env's own pose / COM velocity / yaw rate (reference geometry);
                # the disk centres in the hull frame are the engine's own transform of its hook's centres
                vel = env.robot.data.root_com_vel_w[0].to(torch.float64)
                body = detail["body_vel"][0]
                w, x, y, z = (float(q) for q in env.robot.data.root_link_pose_w[0, 3:7].to(torch.float64))
                yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
                c, s = math.cos(yaw), math.sin(yaw)
                self.assertAlmostEqual(float(body[0]), c * float(vel[0]) + s * float(vel[1]), places=9)
                self.assertAlmostEqual(float(body[1]), -s * float(vel[0]) + c * float(vel[1]), places=9)
                self.assertAlmostEqual(float(detail["yaw_rate"][0]), float(vel[5]), places=9)
                d_det, tau_det = [], []
                for j in range(detail["clearance_m"].shape[-1]):
                    if not bool(detail["detected"][0, j]):
                        continue
                    d_det.append(float(detail["clearance_m"][0, j]))
                    tau_det.append(float(detail["tau_s"][0, j]))
                h_ref = TM.hint2_intensity_ref(d_det, tau_det, L, t_stop)
                worst_h = max(worst_h, abs(h_ref - float(detail["h"][0])))
                hs.append(float(detail["h"][0]))
                ds.append(float(detail["dmin"][0]))
                h1_ticks += int(TM.hint_intensity_ref(ds[-1], L) > 0.0)
                led += int(float(detail["h_tau"][0]) > TM.hint_intensity_ref(ds[-1], L))
                want = TM.obstacle_hint_pay_ref(hs, ds, L)[-1]
                total = float(a.ep_terms["obstacle"][0])
                worst = max(worst, abs((total - prev_total) - want))
                prev_total = total
            else:
                break
        self.assertLess(worst, 1e-12)
        self.assertLess(worst_h, 1e-12)
        print("\n  docking hint2, scripted on-time docking: %d ticks, min detected clearance %.3f m (%.3f L), hint "
              "total %.4f (hint1 on the same series %.4f), ticks with h > 0: hint1-zone %d, time-zone-led %d"
              % (ticks, min(ds), min(ds) / L, sum(TM.obstacle_hint_pay_ref(hs, ds, L)),
                 sum(TM.obstacle_hint_ref(ds, L)), h1_ticks, led))

    def test_tau_matches_reference_geometry(self):
        """The engine's per-disk tau = terms.hint2_geometry_ref on the hull-frame centre it used (to_body of the
        hook's centres, recomputed here from the env pose), its radius and the env's own COM velocity / yaw rate."""
        env = TD.make_env({"rw_terminal": "tiers5", "rw_obstacle": "hint2"}, 1)
        H.Script(env, [TD.plan_dock(0.6)], TD.info)
        env.reset()
        a = env._a11
        verts = a.vertices.tolist()
        fam = sys.modules[type(a).__mro__[1].__module__]                     # tasks._shared.a11_family
        terms = fam.TM
        captured = {}
        original = terms.hint2_closing_time

        def spy(points_body, vertices, clearance_m, hull_vel_body, yaw_rate):
            captured.update(points=points_body.clone(), vel=hull_vel_body.clone(), r=yaw_rate.clone())
            return original(points_body, vertices, clearance_m, hull_vel_body, yaw_rate)
        terms.hint2_closing_time = spy
        worst, checked = 0.0, 0
        try:
            for _ in range(600):
                captured.clear()
                _, _, te, tr, _ = env.step(torch.zeros(1, 2))
                if bool(te | tr):
                    break
                if not captured:
                    continue
                detail = a.obstacle_detail
                pts, vel, r = captured["points"][0], captured["vel"][0], float(captured["r"][0])
                for j in range(pts.shape[0]):
                    # the disk radius implied by the engine's clearance (reference clearance at radius 0 minus it)
                    d0, _ = TM.hint2_geometry_ref(pts[j].tolist(), verts, 0.0, float(vel[0]), float(vel[1]), r)
                    radius = d0 - float(detail["clearance_m"][0, j])
                    d_ref, tau_ref = TM.hint2_geometry_ref(pts[j].tolist(), verts, radius, float(vel[0]),
                                                           float(vel[1]), r)
                    got = float(detail["tau_s"][0, j])
                    if math.isinf(tau_ref) or math.isinf(got):
                        self.assertEqual(math.isinf(tau_ref), math.isinf(got), (j, tau_ref, got))
                    else:
                        worst = max(worst, abs(got - tau_ref) / max(1.0, tau_ref))
                    checked += 1
        finally:
            terms.hint2_closing_time = original
        self.assertGreater(checked, 0)
        self.assertLess(worst, 1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
