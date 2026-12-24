"""WAM-V conversion of iceberg (史进 2026-12-21 via 总管): kext_table wamv + vessel_scale. CPU only (trainer preflight and the real
HazardNavEnv on the stubs). Every converted number is pinned here.
Run: python -B -m pytest -q -p no:cacheprovider tasks/hazard_nav/test_a11_wamv_scale.py"""
from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import sys
import types
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a11_curriculum_t17 as C17  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

S, FAM, A11T, A, M = C17.S, C17.FAM, C17.A11T, C17.A, C17.M
R = importlib.import_module(S.ROOT + ".hazard_nav.a11_route")
HZ = importlib.import_module(S.ROOT + ".hazard_nav.a11_hazard_nav")

WAMV = "wamv_vrx_v2_opt1"
V1_SHA = "d696b50e82aa3324b0ec62ccde16e33e27d5c232416cf58ce6b25943c180cf36"
WAMV_SHA = "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5"
LENGTH_SCALE, SPEED_RATIO = 4.47791504231185, 0.7529022118943466
STEP_RATIO = 5.9475389911193846
# the run's A11 switches (run_ice_mix.py SW = the signed small-boat plan 42M2)
SMALL = ["--mixture-mode", "d1_d2", "--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext",
         "--a11-decision-hz", "10", "--a11-obs-speed-norm", "vessel_top", "--a11-rw-progress-amp", "vnext",
         "--a11-rw-progress-clawback", "off", "--a11-rw-time-cost", "vnext", "--a11-rw-obstacle", "vnext",
         "--a11-rw-astern", "vnext", "--a11-rw-circle", "on", "--a11-rw-astern-event", "vnext", "--a11-rw-route", "on",
         "--a11-route-starts", "on"]
BIG = SMALL + ["--a11-obs-yawrate-norm", "vessel_rmax", "--a11-kext-table", "wamv", "--a11-vessel-scale", "on"]
ENV_SMALL = {"rw_terminal": "tiers5", "obs_clock": "on", "obs_speed_norm": "vessel_top", "rw_progress_amp": "vnext",
             "rw_progress_clawback": "off", "rw_time_cost": "vnext", "rw_obstacle": "vnext", "rw_astern": "vnext",
             "rw_circle": "on", "rw_astern_event": "vnext", "rw_route": "on", "route_starts": "on",
             A.PROGRESS_GAMMA_FIELD: 0.9995}
ENV_BIG = dict(ENV_SMALL, obs_yawrate_norm="vessel_rmax", kext_table="wamv", vessel_scale="on")


def preflight(vessel, args, budget, task="journal:iceberg"):
    return C17.preflight(*args, "--budget-timesteps", str(budget), task=task, vessel=vessel)


def make_env(attrs, vehicle, n=8, task="iceberg"):
    pool = S.admitted_pool(FAM, task, vehicle, num_envs=n, episodes=(0, 1, 2))
    cfg = S.journal_cfg(FAM, task, vehicle, num_envs=n, pool=pool)
    for key, value in attrs.items():
        setattr(cfg, key, value)
    return S.make_env(FAM, cfg)


class TrainerNumbers(unittest.TestCase):
    def test_wamv_plan(self):
        small, big = preflight("blueboat", SMALL, 32000), preflight("wamv", BIG, 190000)
        self.assertEqual((small["rollouts"], small["iterations"], small["budget_timesteps"]), (32, 1000, 32000))
        self.assertEqual((big["rollouts"], big["iterations"], big["budget_timesteps"], big["checkpoint_every"]),
                         (190, 1000, 190000, 3800))
        g, vs = big["a11"]["gamma_vnext"], big["a11"]["a11_vessel_scale"]
        self.assertAlmostEqual(vs["step_ratio"], STEP_RATIO, delta=1e-9)
        self.assertAlmostEqual(STEP_RATIO, LENGTH_SCALE / SPEED_RATIO, delta=1e-6)      # iceberg: no dwell (the two U_top sources differ by 5e-8)
        self.assertEqual(vs["lambda"]["yaml"], 0.99)
        self.assertAlmostEqual(vs["lambda"]["value"], 0.9983186322922923, delta=1e-12)
        self.assertEqual(vs["rollouts"]["value"], 190)
        self.assertAlmostEqual(small["a11"]["gamma_vnext"]["N"], 1147.7667503447283, delta=1e-9)
        self.assertAlmostEqual(small["a11"]["gamma_vnext"]["gamma"], 0.999805603480516, delta=1e-12)
        # N_ref is the small plan's N up to the control-tick rounding of the frozen deadline (measured, pinned)
        self.assertAlmostEqual(g["N_ref"], 1147.7238965210183, delta=1e-6)
        self.assertAlmostEqual(g["N"], 6826.132625598227, delta=1e-5)
        self.assertEqual(g["gamma"], 0.8 ** (1.0 / g["N"]))
        self.assertAlmostEqual(g["gamma"], 0.9999673109333855, delta=1e-12)
        self.assertEqual((g["kext_table_name"], g["kext_table_sha256"]), ("v1", V1_SHA))
        self.assertEqual(big["a11"]["a11_train_kext_table"]["sha256"], WAMV_SHA)
        self.assertEqual(big["a11"]["a11_train_kext_table"]["clock_table_sha256"], WAMV_SHA)
        self.assertEqual(big["g77s6"]["lambda_run"], vs["lambda"]["value"])

    def test_blueboat_unchanged_with_the_switch_on(self):
        off, on = (preflight("blueboat", SMALL + extra, 32000) for extra in ([], ["--a11-vessel-scale", "on"]))
        self.assertEqual(off["agent"]["planned_config_sha256"], on["agent"]["planned_config_sha256"])
        self.assertEqual(off["a11"]["gamma_vnext"], on["a11"]["gamma_vnext"])
        self.assertEqual(off["g77s6"], on["g77s6"])
        self.assertIsNone(off["a11"]["a11_vessel_scale"])
        self.assertNotIn("a11_train_kext_table", off["a11"])

    def test_guard(self):
        import ppo_discount_g77s6 as G
        plan = preflight("wamv", BIG, 190000)
        blk, lam = plan["g77s6"], plan["a11"]["a11_vessel_scale"]["lambda"]["value"]

        def bad(b, value):
            snap = {k: b["gamma"] for k in ("agent_discount_factor", "g46_gamma", "penalty_terms_gamma")}
            return G.Guard(b, plan, {}).problems(dict(snap, agent_lambda=value))
        self.assertEqual(bad(blk, lam), [])
        self.assertEqual(len(bad(blk, 0.99)), 1)
        small = preflight("blueboat", SMALL, 32000)["g77s6"]
        self.assertEqual(bad(small, 0.99), [])

    def test_refusals(self):
        def refused(vessel, args, why, budget=190000, task="journal:iceberg"):
            with self.assertRaises(Exception) as e:
                preflight(vessel, args, budget, task=task)
            self.assertIn(why, str(e.exception))
        refused("blueboat", SMALL + ["--a11-kext-table", "wamv"], "kext_table=wamv is the wamv table", 32000)
        refused("wamv", SMALL + ["--a11-kext-table", "wamv"], "--a11-vessel-scale on", 32000)
        refused("wamv", BIG, "vessel_scale rollouts", 32000)           # 32000 is not a whole number of 190-step iterations
        refused("wamv", BIG, "wired for iceberg only", task="journal:ring")
        refused("wamv", SMALL + ["--a11-vessel-scale", "on"], "converted for iceberg only", task="journal:ring")
        args = list(BIG)
        args[args.index("tiers5")] = "old"
        refused("wamv", args, "tiers5")


class Numbers(unittest.TestCase):
    def test_route_start_numbers(self):
        VS = A.vessel_scale
        TM = HZ.TM
        small = {"jitter_m": 2.0, "clearance_m": 1.5, "speed_mps": 2.0, "goal_margin_m": 1.0}
        self.assertEqual(R.start_numbers(), small)
        bb = VS.Scale("blueboat_v2", TM.vessel_constants("blueboat_v2"), TM.vessel_constants("blueboat_v2"))
        self.assertEqual(R.start_numbers(bb), small)
        big = R.start_numbers(VS.Scale(WAMV, TM.vessel_constants(WAMV), TM.vessel_constants("blueboat_v2")))
        for key, value in (("jitter_m", 8.9558300846237), ("clearance_m", 6.716872563467775),
                           ("speed_mps", 1.5058044237886932), ("goal_margin_m", 4.47791504231185)):
            self.assertAlmostEqual(big[key], value, delta=1e-9)
        self.assertEqual((R.ARRIVE, R.CLOCK_FACTOR), ((65.0, 60.0, 35.0), (1.1, 1.4)))       # scores / fractions: kept

    def test_every_wamv_cell_is_after_the_on_time_line_and_within_the_env_cap(self):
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
        self.assertEqual(wamv["k_standard"], 1.5)
        self.assertTrue(all(float(v) > 1.5 for col in wamv["k_extreme"].values() for v in col.values()))


class Env(unittest.TestCase):
    def test_wamv_env(self):
        env = make_env(ENV_BIG, WAMV, n=16)
        env.reset()
        a11 = env._a11
        self.assertEqual(a11.table["_sha256"], WAMV_SHA)
        self.assertAlmostEqual(a11.start_numbers["clearance_m"], 6.716872563467775, delta=1e-9)
        self.assertAlmostEqual(a11.yaw_div, a11.constants["r_max_rps"], delta=1e-12)
        self.assertAlmostEqual(a11.speed_div, a11.top_speed, delta=1e-12)
        for i in range(16):
            line = a11.lines[i]
            length = line["route_length_m"]
            self.assertAlmostEqual(line["standard_time_s"], 1.5 * length / 2.2589523496083515, delta=1e-6)
            self.assertAlmostEqual(line["extreme_time_s"], line["k_extreme"] * length / 2.2589523496083515, delta=1e-6)
            self.assertGreaterEqual(line["k_extreme"], 2.5)
        self.assertEqual(a11.summary()["vessel_scale"]["route_starts"], a11.start_numbers)
        actions = torch.zeros((16, 2))
        for _ in range(30):
            _, reward, _, _, _ = env.step(actions)
            self.assertTrue(bool(torch.isfinite(reward).all()))

    def test_wamv_route_starts_use_the_converted_numbers(self):
        env = make_env(ENV_BIG, WAMV, n=8)
        env.reset()
        a11 = env._a11
        n = a11.start_numbers
        rng, seen = np.random.default_rng(3), 0
        for i in range(8):
            sc = env._journal_scenarios[i]
            f, o, c = a11.scenario_field(sc)[:3]
            cs = np.asarray(sc.centers)[list(sc.static_slots)]
            rs = np.asarray(sc.radii)[list(sc.static_slots)]
            for _ in range(20):
                start = R.draw_start(rng, a11.route_polyline(sc), sc, a11.hull_np, None,
                                     lambda xy: HZ._bilinear_np(f, o, c, xy), n)
                if start is None:
                    continue
                x, y, yaw, speed = start[:4]
                seen += 1
                self.assertGreaterEqual(R.hull_clearance(R.hull_at(a11.hull_np, x, y, yaw), cs, rs), n["clearance_m"])
                self.assertGreaterEqual(math.hypot(x - sc.goal_xy[0], y - sc.goal_xy[1]),
                                        sc.goal_radius_m + n["goal_margin_m"])
                self.assertTrue(0.0 <= speed <= n["speed_mps"])
        self.assertGreater(seen, 40)

    def test_blueboat_env_bit_identical_with_the_switch_on(self):
        trace = []
        for attrs in (ENV_SMALL, dict(ENV_SMALL, vessel_scale="on")):
            env = make_env(attrs, "blueboat_v2", n=8)
            env.reset()
            gen = torch.Generator().manual_seed(11)
            rows = []
            for _ in range(240):
                obs, reward, te, tr, _ = env.step(2.0 * torch.rand((8, 2), generator=gen) - 1.0)
                rows.append(torch.cat((obs["policy"].double().flatten(), reward.double(), te.double(), tr.double())))
            trace.append(torch.stack(rows))
        self.assertTrue(torch.equal(trace[0], trace[1]))

    def test_env_refusals(self):
        for attrs, vehicle, task in ((dict(ENV_SMALL, kext_table="wamv"), "blueboat_v2", "iceberg"),
                                     (ENV_BIG, WAMV, "ring")):
            with self.assertRaises(Exception) as e:
                make_env(attrs, vehicle, n=1, task=task)
            self.assertIn("kext_table=wamv", str(e.exception))


class EvaluationAndSmoke(unittest.TestCase):
    def test_evaluation_carries_the_table(self):
        plan = preflight("wamv", BIG, 190000)
        io = M.policy_io_of_plan(plan["a11"])
        self.assertEqual((io["kext_table"], io["obs_yawrate_norm"], io["obs_speed_norm"]),
                         ("wamv", "vessel_rmax", "vessel_top"))
        self.assertEqual(M.stamp(io)["kext_table"], "wamv")
        small = M.policy_io_of_plan(preflight("blueboat", SMALL, 32000)["a11"])
        self.assertEqual(small["kext_table"], "v1")
        self.assertNotIn("kext_table", M.stamp(small))
        import cert_v3 as C
        head = {"resolved_config": {"a11_eval_policy_io": M.stamp(io)}}
        self.assertEqual(C.referee_vnext_table(head)["_sha256"], WAMV_SHA)
        self.assertEqual(C.referee_vnext_table({})["_sha256"], V1_SHA)

    def test_smoke_checker_inputs(self):
        import check_mix_d2_smoke as K
        ref, why = K.reference("iceberg", WAMV, a11_kext="wamv")
        self.assertIsNone(why)
        self.assertEqual((ref["table_sha256"], ref["a11_table_sha256"], ref["u_top"]),
                         (V1_SHA, WAMV_SHA, 2.2589523496083515))
        for task, vessel, name in (("iceberg", "blueboat_v2", "wamv"), ("iceberg", WAMV, "v1"), ("ring", WAMV, "wamv")):
            self.assertIsNone(K.reference(task, vessel, a11_kext=name)[0], (task, vessel, name))
        self.assertIsNotNone(K.reference("iceberg", "blueboat_v2")[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
