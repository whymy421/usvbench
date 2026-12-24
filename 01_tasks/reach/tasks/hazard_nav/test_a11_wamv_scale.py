"""WAM-V conversion (史进 2026-12-21 via 总管): kext_table wamv + vessel_scale on the reach task. CPU, trainer preflight only.
Run: python -B tasks/hazard_nav/test_a11_wamv_scale.py"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE / "scripts"))
import a11_family_test_support as H  # noqa: E402

TASK = "journal:reach"
WAMV_SHA = "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5"
ARGS = ["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz", "10",
        "--a11-obs-speed-norm", "vessel_top", "--a11-obs-yawrate-norm", "vessel_rmax", "--budget-timesteps", "380000"]
NEW = ["--a11-kext-table", "wamv", "--a11-vessel-scale", "on"]


class WamvScale(unittest.TestCase):
    def test_wamv_preflight(self):
        old, new = (H.preflight(TASK, "wamv", a) for a in (ARGS, ARGS + NEW))
        so, sn = dict(old["a11"]["switches"]), dict(new["a11"]["switches"])
        self.assertEqual({k for k in sn if sn[k] != so.get(k)}, {"kext_table", "vessel_scale"})
        g = new["a11"]["gamma_vnext"]
        self.assertEqual(g["kext_table_sha256"], new["a11"]["kext_table_sha256"])   # gamma: the small boat's v1
        self.assertEqual(new["a11"]["a11_train_kext_table"]["sha256"], WAMV_SHA)
        vs = new["a11"]["a11_vessel_scale"]
        self.assertIsNone(old["a11"]["a11_vessel_scale"])
        self.assertAlmostEqual(vs["step_ratio"], 4.478 * 3.0003 / 2.2590, delta=0.02)       # reach: no dwell -> s x U ratio
        self.assertAlmostEqual(vs["lambda"]["value"], 1.0 - (1.0 - vs["lambda"]["yaml"]) / vs["step_ratio"], delta=1e-12)
        self.assertEqual(vs["rollouts"]["value"], int(round(32 * vs["step_ratio"])))
        self.assertNotEqual(old["agent"]["planned_config_sha256"], new["agent"]["planned_config_sha256"])
        print("\n  R %.4f lambda %.5f rollouts %d; gamma old %.8f new %.8f (k max %s -> %s)" % (
            vs["step_ratio"], vs["lambda"]["value"], vs["rollouts"]["value"], old["a11"]["gamma_vnext"]["gamma"],
            g["gamma"], old["a11"]["gamma_vnext"]["k_extreme_max"], g["k_extreme_max"]))

    def test_blueboat_unchanged(self):
        old = H.preflight(TASK, "blueboat", ARGS[:-1] + ["32000"])
        on = H.preflight(TASK, "blueboat", ARGS[:-1] + ["32000"] + ["--a11-vessel-scale", "on"])
        vs = on["a11"]["a11_vessel_scale"]
        self.assertEqual((vs["lambda"]["value"], vs["rollouts"]["value"]), (vs["lambda"]["yaml"], vs["rollouts"]["yaml"]))
        self.assertEqual(old["agent"]["planned_config_sha256"], on["agent"]["planned_config_sha256"])

    def test_refusals(self):
        for args, why in ((ARGS[:-1] + ["32000", "--a11-kext-table", "wamv"], "kext_table=wamv is the wamv table"),
                          ([a for a in ARGS if a not in ("--a11-rw-terminal", "tiers5")] + NEW[:2], "needs")):
            vessel = "blueboat" if "32000" in args else "wamv"
            with self.assertRaises(Exception) as e:
                H.preflight(TASK, vessel, args)
            self.assertIn(why, str(e.exception))
        with self.assertRaises(Exception) as e:                    # budget not a whole number of the new rollouts
            H.preflight(TASK, "wamv", ARGS[:-1] + ["32000"] + NEW)
        self.assertIn("vessel_scale rollouts", str(e.exception))


class VesselScaleGamma(unittest.TestCase):
    def test_wamv_gamma_is_small_boat_n_times_r(self):
        small = H.preflight(TASK, "blueboat", ARGS[:-1] + ["32000"])["a11"]["gamma_vnext"]
        new = H.preflight(TASK, "wamv", ARGS + NEW)["a11"]
        g, vs = new["gamma_vnext"], new["a11_vessel_scale"]
        # N_ref is NOT the small plan's N to 1e-6 (asked by the lead): the plan's frozen deadline is 2 L / s rounded UP
        # to a control tick (51.545566 -> 51.55 s). The measured size is pinned here, not absorbed by a wide tolerance
        self.assertAlmostEqual(g["N_ref"] / small["N"] - 1.0, -8.6008e-5, delta=1e-8)
        self.assertAlmostEqual(math.ceil(g["max_deadline_ref_s"] * 60.0) / 60.0, small["max_deadline_s"], delta=1e-9)
        self.assertAlmostEqual(small["N"], 455.30878, delta=1e-4)
        self.assertAlmostEqual(small["gamma"], 0.9995100272837913, delta=1e-12)
        self.assertEqual(g["R"], vs["step_ratio"])
        self.assertAlmostEqual(g["N"], g["N_ref"] * g["R"], delta=1e-9)
        self.assertEqual(g["gamma"], 0.8 ** (1.0 / g["N"]))
        self.assertAlmostEqual(g["gamma"], 0.99991760, delta=1e-7)
        v1 = "d696b50e82aa3324b0ec62ccde16e33e27d5c232416cf58ce6b25943c180cf36"
        self.assertEqual((g["kext_table_name"], g["kext_table_sha256"], g["k_extreme_max"]), ("v1", v1, small["k_extreme_max"]))
        rec = new["a11_train_kext_table"]
        self.assertEqual((rec["gamma_table_sha256"], rec["sha256"], rec["clock_table_sha256"]), (v1, WAMV_SHA, WAMV_SHA))
        print("\n  N_ref %.5f R %.5f N %.3f gamma %.12f" % (g["N_ref"], g["R"], g["N"], g["gamma"]))

    def test_blueboat_identical_with_the_switch_on(self):
        old, on = (H.preflight(TASK, "blueboat", ARGS[:-1] + ["32000"] + extra)["a11"]
                   for extra in ([], ["--a11-vessel-scale", "on"]))
        self.assertEqual(old["gamma_vnext"], on["gamma_vnext"])

    def test_wamv_table_without_vessel_scale_is_refused(self):
        with self.assertRaises(Exception) as e:
            H.preflight(TASK, "wamv", ARGS + NEW[:2])
        self.assertIn("needs --a11-vessel-scale on", str(e.exception))

    def test_unlisted_task_is_refused(self):
        import ppo_vnext_a11 as A11T
        from types import SimpleNamespace
        A = SimpleNamespace(referee=SimpleNamespace(task_key=lambda x: x))
        with self.assertRaises(A11T.A11TrainerError) as e:
            A11T.vessel_scale_gamma(A, "iceberg", "wamv", 100.0, 10, {})
        self.assertIn("no small-boat training table", str(e.exception))


class ConvertedValuesInForce(unittest.TestCase):
    """5070 short run 2026-12-21: the step-6 guard compared the running lambda with the yaml's, and the plan kept 32 rollouts."""

    def test_plan_rollouts_and_iterations(self):
        plan = H.preflight(TASK, "wamv", ARGS[:-1] + ["190000"] + NEW)          # 190000 is not a multiple of 32
        self.assertEqual((plan["rollouts"], plan["iterations"]), (190, 1000))
        small = H.preflight(TASK, "blueboat", ARGS[:-1] + ["32000"])
        self.assertEqual((small["rollouts"], small["iterations"]), (32, 1000))
        self.assertNotIn("lambda_run", small["g77s6"])
        self.assertIs(small["g77s6"]["lambda_changed"], False)

    def test_guard_expects_the_converted_lambda(self):
        import ppo_discount_g77s6 as G
        plan = H.preflight(TASK, "wamv", ARGS + NEW)
        blk, lam = plan["g77s6"], plan["a11"]["a11_vessel_scale"]["lambda"]["value"]
        self.assertEqual((blk["lambda"], blk["lambda_run"], blk["lambda_changed"]), (0.99, lam, True))
        def bad(b, value):
            snap = {k: b["gamma"] for k in ("agent_discount_factor", "g46_gamma", "penalty_terms_gamma")}
            return G.Guard(b, plan, {}).problems(dict(snap, agent_lambda=value))
        self.assertEqual(bad(blk, lam), [])
        self.assertEqual(len(bad(blk, 0.99)), 1)                                 # the small boat's lambda is refused here
        small = H.preflight(TASK, "blueboat", ARGS[:-1] + ["32000"])["g77s6"]
        self.assertEqual(bad(small, 0.99), [])
        self.assertEqual(len(bad(small, lam)), 1)


class WamvArriveLine(unittest.TestCase):
    """rw_arrive: the 50-point line is the tight table's WAM-V copy (GPT review 12-21: it was still the BlueBoat's)."""
    COMPONENTS = ((), (("current", 2),), (("current", 1), ("wind", 2)), (("waves", 2), ("actuator.cap", 2)))

    def setUp(self):
        sys.path.insert(0, str(TREE))
        from tasks._shared import ppo_vnext_a11 as A
        self.A = A
        self.tight, self.ext = A.load_arrive_table("wamv"), A.load_train_table("wamv")

    def lines(self, comps):
        A = self.A
        a, e = (A.episode_lines("reach", "wamv_vrx_v2_opt1", 102.18, comps, t, uncapped=True) for t in (self.tight, self.ext))
        return a["k_extreme"], a["extreme_time_s"], e["k_extreme"], e["extreme_time_s"], e["route_length_m"] / 2.2590, e["standard_time_s"]

    def test_tables(self):
        A = self.A
        self.assertEqual(A.load_arrive_table()["_sha256"], A.ARRIVE_TABLE_SHA256)
        self.assertEqual((self.tight["k_extreme"]["calm"]["0"], self.tight["k_extreme"]["current"]["2"]), (2.0, 2.5))
        for col, doses in self.tight["k_extreme"].items():
            for d, k in doses.items():
                self.assertTrue(1.5 < k <= self.ext["k_extreme"][col][d], (col, d))
        with self.assertRaises(A.A11Error):
            A.load_arrive_table("bing")

    def test_scores(self):
        A = self.A
        for comps in self.COMPONENTS:
            ka, ta, ke, te, direct, std = self.lines(comps)
            val = lambda t: A.arrive_value(t, direct, std, ta, 1.0 / 60.0, extreme_s=te, smooth=True)
            self.assertTrue(direct < std < ta <= te)
            self.assertAlmostEqual(val(std), 60.0, delta=1e-9)
            self.assertAlmostEqual(val(ta), 50.0, delta=1e-9)
            if ka < ke:
                self.assertAlmostEqual(val(ta + 0.25 * (te - ta)), 30.0, delta=1e-6)
                self.assertAlmostEqual(val(te), 10.0, delta=1e-9)

    def test_zero_width_line_at_the_extreme(self):
        A = self.A
        ka, ta, ke, te, direct, std = self.lines((("current", 2),))
        self.assertEqual((ka, ke, ta), (2.5, 2.5, te))                     # one line: exactly the same float
        val = lambda t: A.arrive_value(t, direct, std, ta, 1.0 / 60.0, extreme_s=te, smooth=True)
        self.assertAlmostEqual(val(te), 50.0, delta=1e-9)
        self.assertGreater(val(te - 1.0), 50.0)
        # an arrival on the episode's last tick (T_ext rounded up) is set to T_ext before scoring -> 50; later the episode is over
        last = A.extreme_deadline(te, 102.18, 1.0 / 60.0, uncapped=True)
        self.assertTrue(0.0 <= last - te < 1.0 / 60.0)
        self.assertEqual(A.arrive_past_v2(te + 1.0, ta, te), 10.0)         # width 0: no division
        lines = A.episode_lines("reach", "wamv_vrx_v2_opt1", 102.18, (("current", 2),), self.ext, uncapped=True)
        tier = lambda t: A.terminal_tier(1, A.judge_success("reach", "wamv_vrx_v2_opt1", lines, True, t), 0.0, 1.0e9)
        self.assertEqual((tier(te), tier(te + 1.0)), ("late", "safe_failure"))      # past the line = a failure


class WamvCapCoverage(unittest.TestCase):
    """The env's runtime cap (max(frozen, 1.2 x k of its own table v1 x t_d)) never cuts a WAM-V A11 line."""

    def test_every_wamv_cell_within_the_env_margin(self):
        import json
        shared = TREE / "tasks" / "_shared"
        v1, wamv = (json.loads((shared / n).read_text(encoding="utf-8"))
                    for n in ("referee_vnext_kext_v1.json", "referee_kext_wamv_v2.json"))
        def cells(t):
            out = {(c, d): float(v) for c, col in t["k_extreme"].items() for d, v in col.items()}
            out.update({("named", n): float(v) for n, v in t.get("k_extreme_named_combinations", {}).items()})
            out[("fortress", "calm")] = float(t["k_extreme_fortress_calm"])
            return out
        a, b = cells(v1), cells(wamv)
        self.assertEqual(set(b) - set(a), set())
        self.assertEqual([(c, b[c], a[c]) for c in sorted(b, key=str) if b[c] > 1.2 * a[c] + 1e-12], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
