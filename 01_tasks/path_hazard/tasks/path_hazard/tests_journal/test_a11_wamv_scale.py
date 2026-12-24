"""WAM-V conversion of task 11 (path_hazard; 史进 2026-12-21 via 总管): kext_table wamv, vessel_scale (GAE lambda / rollouts /
gamma, the std1 behind-schedule charge, the pillar warning, the route-start numbers). CPU: trainer preflight and the REAL
PathHazardEnv on the CPU stub (scripted motion = plumbing, not physics).
Run: python -B -m pytest -q -p no:cacheprovider tasks/path_hazard/tests_journal/test_a11_wamv_scale.py"""
from __future__ import annotations

import hashlib
import importlib
import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_task11_bing_20261215 as B  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

A, TM, PH, H, F, IO, DT = B.A, B.TM, B.PH, B.H, B.F, B.IO, B.DT
ROUTE = importlib.import_module("tasks.hazard_nav.a11_route")
WAMV, BB = "wamv_vrx_v2_opt1", "blueboat_v2"
WAMV_SHA = "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5"
# the small formal switches (pack PHT11E-BB-43M2 training_args)
SMALL = B.TRAIN_FLAGS + ["--a11-rw-task11-lag", "std1", "--a11-route-starts", "on"]
NEW = ["--a11-rw-astern", "vnext", "--a11-vessel-scale", "on"]


def big(flags=SMALL, budget=95000):
    out = list(flags)
    out[out.index("--a11-kext-table") + 1] = "wamv"
    return out + NEW + ["--budget-timesteps", str(budget)]


def make(vehicle, blk, plans, share=None):
    cfg = F.journal_cfg(vehicle, num_envs=len(plans), episodes=B.EPISODES)
    H.A11T.configure(cfg, blk)
    env = F.make_env(cfg)
    if share is not None:
        env._a11.start_share = share
    H.Script(env, plans, B.info)
    return env


def drivers():
    return [B.plan_route(0.6), B.plan_route(1.2), H.plan_stay(), B.plan_into_pillar(), B.plan_forward_back(),
            H.plan_spin(1.0)]


def trace(blk, ticks=900):
    torch.manual_seed(0)
    env = make(BB, blk, drivers())
    obs, _ = env.reset()
    h, total = hashlib.sha256(obs["policy"].detach().cpu().numpy().tobytes()), 0.0
    for _ in range(ticks):
        obs, rew, te, tr, _ = env.step(torch.zeros(6, 2))
        for x in (obs["policy"], rew, te, tr):
            h.update(x.detach().cpu().numpy().tobytes())
        total += float(rew.to(torch.float64).sum())
    return h.hexdigest(), total, env


class Numbers(unittest.TestCase):
    def test_switches_and_tables(self):
        for name, values in (("kext_table", ("v1", "bing", "wamv")), ("vessel_scale", ("off", "on"))):
            self.assertEqual(A.SWITCHES[name], values)
            self.assertEqual(tuple(H.A11T.STAGE3_VALUES[name]), values)
            self.assertIn(name, A.CARRIES["path_hazard"])
        raw = Path(A.KEXT_WAMV_TABLE_FILE).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), WAMV_SHA)           # pinned bytes: never normalise the file
        self.assertEqual(IO.KEXT_TABLE_SHA256_EVAL["wamv"], WAMV_SHA)
        self.assertEqual(IO.TRAINING_ONLY_SWITCHES["vessel_scale"], "off")
        self.assertTrue(A.family_problems("hazard_nav", "reach", dict(A.DEFAULTS, vessel_scale="on")))
        w, env = A.load_train_table("wamv"), A.referee.load_table()           # the env's runtime cap never cuts first
        for suite, row in w["k_extreme"].items():
            for dose, value in row.items():
                self.assertLessEqual(value, 1.2 * env["k_extreme"][suite][dose] + 1e-9, (suite, dose))

    def test_converted_numbers(self):
        ref, w = TM.vessel_constants(BB), TM.vessel_constants(WAMV)
        sc = A.vessel_scale.Scale(WAMV, w, ref)
        ratio = sc.s * ref["top_speed_mps"] / w["top_speed_mps"]
        self.assertAlmostEqual(sc.s, 4.478, delta=0.001)
        self.assertAlmostEqual(ratio, 5.947, delta=0.001)
        self.assertAlmostEqual(sc.start_grace_s(TM.TASK11_STD_START_S, ROUTE.WAMV_START_GRACE_S), 9.76, delta=0.001)
        self.assertAlmostEqual(sc.metres(TM.TASK11_STD_MARGIN_M), 13.43, delta=0.01)
        self.assertAlmostEqual(sc.rate_per_s(TM.TASK11_STD_RATE, ratio), 0.2522, delta=0.0002)
        self.assertAlmostEqual(sc.metres(TM.WARN_EDGE_BAND_M), 2.239, delta=0.001)
        self.assertAlmostEqual(sc.rate_per_s(TM.WARN_RATE_PER_S, ratio), 0.03363, delta=0.00002)
        n = ROUTE.start_numbers(sc)
        for key, want in (("jitter_m", 8.96), ("clearance_m", 6.72), ("speed_mps", 1.506), ("goal_margin_m", 4.48)):
            self.assertAlmostEqual(n[key], want, delta=0.01)
        self.assertEqual(ROUTE.start_numbers(A.vessel_scale.Scale(BB, ref, ref)), ROUTE.start_numbers(None))
        self.assertEqual(ROUTE.start_numbers(None),
                         {"jitter_m": 2.0, "clearance_m": 1.5, "speed_mps": 2.0, "goal_margin_m": 1.0})
        # warning edge: 1 m off a pillar is outside the small band, inside the WAM-V band
        self.assertEqual(float(TM.warn_edge_intensity(1.0)), 0.0)
        self.assertAlmostEqual(float(TM.warn_edge_intensity(1.0, 2.239)), 0.5 * (1.0 - 1.0 / 2.239) ** 2, places=12)
        self.assertEqual((TM.TASK11_STD_CAP, TM.WARN_CAP, TM.TASK11_LATE_DROP, TM.TASK11_ARRIVE),
                         (40.0, 4.0, 15.0, (65.0, 60.0, 50.0)))

    def test_certificate_and_smoke_tables(self):
        import cert_v3
        C = B.load_script("check_mix_d2_smoke")
        header = {"resolved_config": {"a11_eval_policy_io": {"kext_table": "wamv"}}}
        self.assertEqual(cert_v3.referee_kext_name(header), "wamv")
        self.assertEqual(cert_v3.referee_vnext_table(header)["_sha256"], WAMV_SHA)
        ref, why = C.reference("path_hazard", WAMV)
        self.assertIsNone(why)
        self.assertEqual(ref["u_top"], A.referee.U_TOP_MPS["wamv"])
        got, why = C.a11_reference("path_hazard", ref, WAMV_SHA)
        self.assertIsNone(why)
        self.assertEqual(got["table_sha256"], WAMV_SHA)
        small = C.reference("path_hazard", BB)[0]
        self.assertIsNone(C.a11_reference("path_hazard", small, WAMV_SHA)[0])
        self.assertIsNone(C.a11_reference("path_hazard", ref, B.BING_SHA)[0])
        self.assertEqual(C.expect_vessel({"a11": {"switches": {"kext_table": "wamv"}}}), WAMV)
        self.assertEqual(C.expect_vessel({"a11": {"switches": {"kext_table": "bing"}}}), BB)


class Preflight(unittest.TestCase):
    def test_wamv(self):
        new = H.preflight(B.TASK, "wamv", big())
        a = new["a11"]
        sw = a["switches"]
        self.assertEqual((sw["kext_table"], sw["vessel_scale"], sw["rw_astern"], sw["obs_speed_norm"],
                          sw["obs_yawrate_norm"]), ("wamv", "on", "vnext", "vessel_top", "vessel_rmax"))
        vs, g = a["a11_vessel_scale"], a["gamma_vnext"]
        self.assertEqual(vs["dwell_s"], 0.0)
        self.assertAlmostEqual(vs["step_ratio"], 5.947, delta=0.001)
        self.assertAlmostEqual(vs["lambda"]["value"], 1.0 - 0.05 / vs["step_ratio"], delta=1e-12)
        self.assertEqual(vs["rollouts"]["value"], 190)
        self.assertEqual((new["rollouts"], new["iterations"], new["budget_timesteps"]), (190, 500, 95000))
        small = H.preflight(B.TASK, "blueboat", SMALL + ["--budget-timesteps", "16000"])
        ns = small["a11"]["gamma_vnext"]
        self.assertAlmostEqual(ns["N"], 1061.6344578206554, delta=1e-6)
        self.assertEqual((small["rollouts"], small["iterations"]), (32, 500))
        print("\n  N_small %.6f N_ref %.6f (rel %.2e) N %.4f gamma %.12f lambda %.8f" % (
            ns["N"], g["N_ref"], g["N_ref"] / ns["N"] - 1.0, g["N"], g["gamma"], vs["lambda"]["value"]))
        self.assertAlmostEqual(g["N_ref"] / ns["N"], 1.0, delta=2e-4)       # WAM-V deadline / s, 1/60 s rounding
        self.assertAlmostEqual(g["N"], g["N_ref"] * vs["step_ratio"], delta=1e-9)
        self.assertAlmostEqual(g["gamma"], 0.8 ** (1.0 / g["N"]), delta=1e-15)
        self.assertEqual((g["reference_table"], g["reference_table_sha256"]), ("bing", B.BING_SHA))
        rec = a["a11_train_kext_table"]
        self.assertEqual((rec["sha256"], rec["clock_table_sha256"], rec["gamma_table_sha256"]),
                         (WAMV_SHA, WAMV_SHA, B.BING_SHA))
        self.assertEqual((new["g77s6"]["gamma"], new["g46"]["gamma"]), (g["gamma"], g["gamma"]))
        # the run-time discount guard expects the scaled lambda
        blk = new["g77s6"]
        guard = H.T.G77S6.Guard(blk, new, {})
        snap = {"agent_discount_factor": g["gamma"], "g46_gamma": g["gamma"], "penalty_terms_gamma": g["gamma"],
                "agent_lambda": vs["lambda"]["value"]}
        self.assertEqual(guard.problems(snap), [])
        self.assertTrue(guard.problems(dict(snap, agent_lambda=blk["lambda"])))
        self.assertNotIn("lambda_run", small["g77s6"])
        io = IO.policy_io_of_plan(a)
        self.assertEqual((io["kext_table"], io["obs_speed_norm"], io["obs_yawrate_norm"]),
                         ("wamv", "vessel_top", "vessel_rmax"))

    def test_blueboat_plan_unchanged(self):
        args = SMALL + ["--budget-timesteps", "16000"]
        off = H.preflight(B.TASK, "blueboat", args)
        on = H.preflight(B.TASK, "blueboat", args + ["--a11-vessel-scale", "on"])
        self.assertIsNone(off["a11"]["a11_vessel_scale"])
        vs = on["a11"]["a11_vessel_scale"]
        self.assertEqual((vs["lambda"]["value"], vs["rollouts"]["value"]), (0.95, 32))
        for key in ("gamma_vnext", "a11_train_kext_table"):
            self.assertEqual(off["a11"][key], on["a11"][key])
        self.assertEqual(off["agent"]["planned_config_sha256"], on["agent"]["planned_config_sha256"])
        self.assertEqual((off["rollouts"], off["iterations"]), (on["rollouts"], on["iterations"]))

    def test_refusals(self):
        def without(flags, name, value):
            out = list(flags)
            out[out.index(name) + 1] = value
            return out
        good = big()
        for args, vessel, why in ((good, "blueboat", "kext_table=wamv is the wamv table"),
                                  (big(budget=16000), "wamv", "vessel_scale rollouts"),
                                  (without(big(budget=96000), "--a11-vessel-scale", "off"), "wamv", "needs vessel_scale on"),
                                  (without(good, "--a11-kext-table", "bing"), "wamv", "kext_table=wamv"),
                                  (without(good, "--a11-rw-astern", "old"), "wamv", "rw_astern=vnext"),
                                  (without(good, "--a11-rw-task11-lag", "v2"), "wamv", "rw_task11_lag=std1")):
            with self.assertRaises(H.T.TrainingRefusal, msg=why) as e:
                H.preflight(B.TASK, vessel, args)
            self.assertIn(why, str(e.exception))
        blk = dict(H.preflight(B.TASK, "wamv", good)["a11"])
        with self.assertRaises(A.A11Error) as e:                             # the env refuses it too
            make(BB, blk, drivers()).reset()
        self.assertIn("kext_table=wamv is the wamv table", str(e.exception))
        with self.assertRaises(A.A11Error):
            A.gamma_vnext_scaled("ring", WAMV, 400.0, 10, route_length_m=200.0, length_scale=4.478, step_ratio=5.9)


class Env(unittest.TestCase):
    def test_blueboat_trace_identical(self):
        args = SMALL + ["--budget-timesteps", "16000"]
        off = trace(H.preflight(B.TASK, "blueboat", args)["a11"])
        on = trace(H.preflight(B.TASK, "blueboat", args + ["--a11-vessel-scale", "on"])["a11"])
        self.assertEqual(off[:2], on[:2])
        a = on[2]._a11
        self.assertIsNone(off[2]._a11.vscale)
        self.assertEqual((a.lag_start_s, a.lag_margin_m, a.lag_rate, a.warn_band_m, a.warn_rate),
                         (2.0, 3.0, 1.5, 0.5, 0.2))

    def test_wamv_env(self):
        blk = H.preflight(B.TASK, "wamv", big())["a11"]
        n = 6
        env = make(WAMV, blk, drivers())
        env.reset()
        a = env._a11
        self.assertEqual(a.table["_sha256"], WAMV_SHA)
        ratio = a.vscale_run_ratio
        self.assertAlmostEqual(ratio, 5.947, delta=0.001)
        start, margin, rate = 9.76, 3.0 * a.vscale.s, 1.5 / ratio      # 9.76 s: WAMV_START_GRACE_S
        self.assertEqual((a.lag_start_s, a.lag_margin_m), (start, margin))
        self.assertAlmostEqual(a.lag_rate, rate, delta=1e-12)
        self.assertAlmostEqual(a.warn_band_m, 0.5 * a.vscale.s, delta=1e-12)
        self.assertAlmostEqual(a.warn_rate, 0.2 / ratio, delta=1e-12)
        plain, ended, biggest, warned = [0.0] * n, 0, 0.0, 0.0
        for _ in range(12000):
            std, off, total = a.standard.tolist(), a.clock_offset.tolist(), a.route_total.tolist()
            radius = env._jph_oracle.gate_radius.tolist()
            tick = (env.episode_length_buf + 1).tolist()
            before = a.warn_charged.clone()
            env.step(torch.zeros(n, 2))
            p, got = a.progress_now()["p"].tolist(), a.lag_charged.tolist()
            for i in range(n):
                if int(env.episode_length_buf[i]) != tick[i]:
                    ended += 1
                    plain[i] = 0.0
                    continue
                t = tick[i] * DT + off[i]
                due = (total[i] - radius[i]) * min(1.0, max(0.0, (t - start) / (std[i] - start)))
                if due - p[i] * total[i] > margin:
                    plain[i] += min(rate * DT, 40.0 - plain[i])
                self.assertAlmostEqual(got[i], plain[i], places=6)
                biggest = max(biggest, got[i])
                step = float(a.warn_charged[i] - before[i])
                self.assertLessEqual(step, a.warn_rate * DT + 1e-12)
                warned = max(warned, float(a.warn_charged[i]))
        self.assertGreater(ended, 0)
        self.assertGreater(biggest, 1.0)
        self.assertGreater(warned, 0.0)
        summary = a.summary()["vessel_scale"]
        self.assertAlmostEqual(summary["task11_lag"]["rate_per_s"], rate, delta=1e-12)
        print("\n  WAM-V: %d episodes ended, largest late charge %.3f, largest warning %.3f" % (ended, biggest, warned))

    def test_wamv_starts(self):
        hull = np.asarray(TM.vessel_constants(WAMV)["vertices_com"], dtype=np.float64)
        sc = A.vessel_scale.Scale(WAMV, TM.vessel_constants(WAMV), TM.vessel_constants(BB))
        numbers = ROUTE.start_numbers(sc)
        J = importlib.import_module("tasks.path_hazard.path_hazard_journal")
        got, none, speeds = 0, 0, []
        for e in range(20):
            layout = J.journal_layout(WAMV, 2, 42, e, 0)
            c, r = np.asarray(layout.centers, float), np.asarray(layout.radii, float)
            for leg in range(4):
                s = PH.draw_start(np.random.default_rng([7, e, leg]), layout, hull, leg, numbers)
                if s is None:
                    none += 1
                    continue
                got += 1
                x, y, yaw, v, _ = s
                speeds.append(v)
                self.assertGreaterEqual(float((np.hypot(*(c - (x, y)).T) - r).min()), numbers["clearance_m"])
                self.assertGreaterEqual(math.hypot(x - layout.waypoints[leg][0], y - layout.waypoints[leg][1]),
                                        float(layout.params["gate_radius_m"]) + numbers["goal_margin_m"])
                self.assertTrue(0.0 <= v <= numbers["speed_mps"])
        print("\n  WAM-V route starts: %d found, %d without a point; fastest %.3f m/s" % (got, none, max(speeds)))
        self.assertLess(none, 0.05 * (got + none))
        self.assertGreater(max(speeds), 1.2)

    def test_wamv_evaluation_env(self):
        """The exam env: kext wamv with the training switches off builds, and the clock is on the WAM-V table."""
        cfg = F.journal_cfg(WAMV, num_envs=2, episodes=B.EPISODES)
        for key, value in dict(obs_clock="on", kext_table="wamv", obs_speed_norm="vessel_top",
                               obs_yawrate_norm="vessel_rmax", referee_version="vnext").items():
            setattr(cfg, key, value)
        env = F.make_env(cfg)
        env.reset()
        self.assertEqual(env._a11.table["_sha256"], WAMV_SHA)
        self.assertIsNone(env._a11.vscale)


if __name__ == "__main__":
    unittest.main(verbosity=2)
