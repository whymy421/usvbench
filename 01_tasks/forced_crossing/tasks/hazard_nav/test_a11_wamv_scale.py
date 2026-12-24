"""WAM-V conversion of the narrow gate (史进 2026-12-21 via 总管): kext_table wamv, vessel_scale (GAE lambda / rollouts, the
behind-schedule charge, the route-start numbers). CPU: trainer preflight and the REAL HazardNavEnv on the CPU stub
(scripted motion = plumbing, not physics).
Run: python -B tasks/hazard_nav/test_a11_wamv_scale.py"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE / "tasks" / "hazard_nav"))
import test_a11_fc_bing as FB  # noqa: E402
import torch  # noqa: E402

C17, S, A, A11T, M, DT, R, TASK = FB.C17, FB.S, FB.A, FB.A11T, FB.M, FB.DT, FB.R, FB.TASK
WAMV = "wamv_vrx_v2_opt1"
WAMV_SHA = "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5"
ARGS = list(FB.ARGS)
ARGS[ARGS.index("--budget-timesteps") + 1] = "380000"                 # a whole number of 190-step iterations
ARGS += ["--a11-obs-yawrate-norm", "vessel_rmax"]
NEW = ["--a11-kext-table", "wamv", "--a11-rw-fc-lag", "std1", "--a11-vessel-scale", "on"]
ATTRS = dict(FB.OLD, kext_table="wamv", rw_fc_lag="std1", vessel_scale="on", obs_yawrate_norm="vessel_rmax")


def make_env(vehicle, attrs, n):
    pool = S.admitted_pool(C17.FAM, TASK, vehicle, num_envs=n, episodes=(0, 1, 2))
    cfg = S.journal_cfg(C17.FAM, TASK, vehicle, num_envs=n, pool=pool)
    for key, value in attrs.items():
        setattr(cfg, key, value)
    return S.make_env(C17.FAM, cfg)


def trace(attrs, ticks=1500):
    """Digest of observation / reward / termination of a BlueBoat env (lag charge and route starts running)."""
    torch.manual_seed(0)
    env = make_env("blueboat_v2", attrs, 6)
    C17.StartAwareScript(env, [FB.along(env, v) for v in (3.0, 2.0, 1.4, 1.0, 0.7)] + [C17.stay])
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
            self.assertEqual(tuple(A11T.STAGE3_VALUES[name]), values)
            self.assertIn(name, A.CARRIES["hazard_nav"])
        raw = Path(A.KEXT_WAMV_TABLE_FILE).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), WAMV_SHA)      # pinned bytes: never normalise the file
        self.assertEqual(M.KEXT_TABLE_SHA256_EVAL["wamv"], WAMV_SHA)
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["vessel_scale"], "off")

    def test_v2_cells_and_env_cap(self):
        """The v2 cells, and every cell (all doses) <= 1.2 x the env's referee table: the env's runtime cap
        max(frozen deadline, 1.2 x k_v1 x t_d) never cuts an episode before the table's T_ext."""
        w, env = A.load_train_table("wamv"), A.referee.load_table()
        k = w["k_extreme"]
        self.assertEqual([k["current"][d] for d in "234"], [2.5, 3.0, 4.8])
        self.assertEqual([k["appearing"][d] for d in "12"], [2.6, 2.8])
        self.assertEqual((k["actuator.cap"]["4"], k["calm"]["0"]), (3.3, 2.5))
        self.assertEqual(A.k_extreme_max(TASK, w), 4.8)
        cells = 0
        for suite, row in k.items():
            for dose, value in row.items():
                self.assertLessEqual(value, 1.2 * env["k_extreme"][suite][dose] + 1e-9, (suite, dose))
                cells += 1
        for name, value in w["k_extreme_named_combinations"].items():
            self.assertLessEqual(value, 1.2 * env["k_extreme_named_combinations"][name] + 1e-9, name)
        self.assertLessEqual(w["k_extreme_fortress_calm"], 1.2 * env["k_extreme_fortress_calm"])
        self.assertEqual(set(k), set(env["k_extreme"]))
        self.assertEqual(cells, sum(len(r) for r in env["k_extreme"].values()))

    def test_lag_and_start_numbers(self):
        VS, TM = A.vessel_scale, C17.TM
        ref = TM.vessel_constants("blueboat_v2")
        w = VS.Scale(WAMV, TM.vessel_constants(WAMV), ref)
        ratio = w.s * ref["top_speed_mps"] / w.c["top_speed_mps"]
        start, margin, rate = R.fc_lag_numbers(w, ratio)
        self.assertAlmostEqual(start, R.WAMV_START_GRACE_S, places=12)
        self.assertAlmostEqual(start, 9.76, delta=0.001)
        self.assertAlmostEqual(margin, 13.43, delta=0.01)
        self.assertAlmostEqual(rate, 0.252, delta=0.001)
        n = R.start_numbers(w)
        for key, want in (("jitter_m", 8.96), ("clearance_m", 6.72), ("speed_mps", 1.506), ("goal_margin_m", 4.48)):
            self.assertAlmostEqual(n[key], want, delta=0.01)
        b = VS.Scale("blueboat_v2", ref, ref)
        self.assertEqual(R.fc_lag_numbers(b, 1.0), (2.0, 3.0, 1.5))
        self.assertEqual(R.start_numbers(b), R.start_numbers(None))
        self.assertEqual(R.start_numbers(None), {"jitter_m": 2.0, "clearance_m": 1.5, "speed_mps": 2.0, "goal_margin_m": 1.0})
        print("\n  WAM-V lag start %.4f s, margin %.4f m, rate %.5f /s; starts %s" % (start, margin, rate, n))

    def test_certificate_and_smoke_tables(self):
        import cert_v3
        import check_mix_d2_smoke as CK
        header = {"resolved_config": {"a11_eval_policy_io": {"kext_table": "wamv"}}}
        self.assertEqual(cert_v3.referee_kext_name(header), "wamv")
        self.assertEqual(cert_v3.referee_vnext_table(header)["_sha256"], WAMV_SHA)
        ref, why = CK.reference(TASK, WAMV, a11_kext="wamv")
        self.assertIsNone(why)
        self.assertEqual((ref["a11_table_sha256"], ref["u_top"]), (WAMV_SHA, A.referee.U_TOP_MPS["wamv"]))
        self.assertIsNone(CK.reference(TASK, "blueboat_v2", a11_kext="wamv")[0])
        self.assertIsNone(CK.reference(TASK, WAMV, a11_kext="bing")[0])
        self.assertEqual(CK.expect_vessel({"a11": {"switches": {"kext_table": "wamv"}}}), WAMV)
        self.assertEqual(CK.expect_vessel({"a11": {"switches": {"kext_table": "bing"}}}), "blueboat_v2")


class Preflight(unittest.TestCase):
    def test_wamv_preflight(self):
        old, new = (C17.preflight(*a, vessel="wamv") for a in (ARGS, ARGS + NEW))
        so, sn = dict(old["a11"]["switches"]), dict(new["a11"]["switches"])
        self.assertEqual({k for k in sn if sn[k] != so.get(k)}, {"kext_table", "rw_fc_lag", "vessel_scale"})
        self.assertEqual((sn["obs_speed_norm"], sn["obs_yawrate_norm"]), ("vessel_top", "vessel_rmax"))
        g = new["a11"]["gamma_vnext"]
        self.assertEqual(g["kext_table_sha256"], FB.BING_SHA)                # gamma: the small boat's training table
        lines = new["a11"]["a11_train_kext_table"]
        self.assertEqual((lines["sha256"], lines["clock_table_sha256"], lines["gamma_table_sha256"]),
                         (WAMV_SHA, WAMV_SHA, FB.BING_SHA))
        vs = new["a11"]["a11_vessel_scale"]
        self.assertIsNone(old["a11"]["a11_vessel_scale"])
        self.assertEqual(vs["dwell_s"], 0.0)
        self.assertAlmostEqual(vs["step_ratio"], 5.947, delta=0.005)
        self.assertAlmostEqual(vs["lambda"]["value"], 1.0 - (1.0 - vs["lambda"]["yaml"]) / vs["step_ratio"], delta=1e-12)
        self.assertEqual(vs["rollouts"]["value"], int(round(32 * vs["step_ratio"])))
        self.assertEqual((new["rollouts"], new["iterations"]), (vs["rollouts"]["value"], 380000 // vs["rollouts"]["value"]))
        self.assertNotEqual(old["agent"]["planned_config_sha256"], new["agent"]["planned_config_sha256"])
        small = C17.preflight(*(FB.ARGS + FB.BING))["a11"]["gamma_vnext"]        # the small plan FCB-BB-42M2
        self.assertAlmostEqual(small["gamma"], 0.9995250349455781, delta=1e-12)
        # N_ref is NOT within 1e-6 of the small plan's N: -3.99e-5 (-0.0187 steps). The specified 2 x (L / s) + dwell starts
        # from the WAM-V frozen deadline, and each vessel's deadline is rounded UP to its own 1/60 s tick (93.95 s vs
        # 420.6833 / 4.4779 = 93.9463 s). Pinned at the measured size so that any other mismatch still fails.
        self.assertAlmostEqual(g["N_ref"] / small["N"] - 1.0, -3.99e-5, delta=2e-7)
        self.assertAlmostEqual(small["N"], 469.69888, delta=0.001)
        self.assertEqual((g["R"], g["reference_table"], g["reference_table_sha256"], g["k_extreme_max"]),
                         (vs["step_ratio"], "bing", FB.BING_SHA, 3.0))
        self.assertAlmostEqual(g["gamma_ref"], small["gamma"], delta=2.5e-8)     # the same tick rounding
        self.assertAlmostEqual(g["N"], g["N_ref"] * g["R"], delta=1e-9)
        self.assertAlmostEqual(g["gamma"], 0.8 ** (1.0 / g["N"]), delta=1e-15)
        self.assertAlmostEqual(g["N"], 2793.5, delta=0.5)
        self.assertEqual((new["g77s6"]["gamma"], new["g46"]["gamma"]), (g["gamma"], g["gamma"]))
        print("\n  N_small %.6f N_ref %.6f (rel %.2e) R %.6f N %.4f gamma %.12f" % (
            small["N"], g["N_ref"], g["N_ref"] / small["N"] - 1.0, g["R"], g["N"], g["gamma"]))
        # the run-time discount guard expects the scaled lambda (it would otherwise stop a WAM-V run at install)
        blk = new["g77s6"]
        guard = C17.T.G77S6.Guard(blk, new, {})
        snap = {"agent_discount_factor": g["gamma"], "g46_gamma": g["gamma"], "penalty_terms_gamma": g["gamma"],
                "agent_lambda": vs["lambda"]["value"]}
        self.assertEqual(guard.problems(snap), [])
        self.assertTrue(guard.problems(dict(snap, agent_lambda=blk["lambda"])))
        self.assertNotIn("lambda_run", old["g77s6"])
        io = M.policy_io_of_plan(new["a11"])
        self.assertEqual((io["kext_table"], io["obs_speed_norm"], io["obs_yawrate_norm"]),
                         ("wamv", "vessel_top", "vessel_rmax"))
        self.assertEqual(M.stamp(io)["kext_table"], "wamv")
        print("\n  R %.4f lambda %.5f -> %.5f rollouts %d; gamma %.8f -> %.8f (k max %s -> %s)" % (
            vs["step_ratio"], vs["lambda"]["yaml"], vs["lambda"]["value"], vs["rollouts"]["value"],
            old["a11"]["gamma_vnext"]["gamma"], g["gamma"], old["a11"]["gamma_vnext"]["k_extreme_max"],
            g["k_extreme_max"]))

    def test_blueboat_plan_unchanged(self):
        args = FB.ARGS + FB.BING
        old, on = C17.preflight(*args), C17.preflight(*(args + ["--a11-vessel-scale", "on"]))
        vs = on["a11"]["a11_vessel_scale"]
        self.assertEqual((vs["lambda"]["value"], vs["rollouts"]["value"]), (vs["lambda"]["yaml"], vs["rollouts"]["yaml"]))
        self.assertEqual(old["agent"]["planned_config_sha256"], on["agent"]["planned_config_sha256"])
        self.assertEqual(old["a11"]["gamma_vnext"], on["a11"]["gamma_vnext"])
        self.assertEqual((old["rollouts"], old["iterations"]), (on["rollouts"], on["iterations"]))

    def test_unlisted_task_has_no_gamma(self):
        with self.assertRaises(A.A11Error):
            A.gamma_vnext_scaled("ring", WAMV, 400.0, 10, route_length_m=200.0, length_scale=4.478, step_ratio=5.9)

    def test_refusals(self):
        short = list(ARGS)
        short[short.index("--budget-timesteps") + 1] = "32000"
        for args, vessel, why in ((ARGS + NEW[:2], "blueboat", "kext_table=wamv is the wamv table"),
                                  (short + NEW, "wamv", "vessel_scale rollouts"),
                                  (ARGS + NEW[:4], "wamv", "needs --a11-vessel-scale on")):
            with self.assertRaises(C17.T.TrainingRefusal) as e:
                C17.preflight(*args, vessel=vessel)
            self.assertIn(why, str(e.exception))
        with self.assertRaises(A.A11Error) as e:                 # the env (training and evaluation) refuses it too
            make_env("blueboat_v2", ATTRS, 1).reset()
        self.assertIn("kext_table=wamv is the wamv table", str(e.exception))


class Env(unittest.TestCase):
    def test_blueboat_trace_identical(self):
        off = trace(FB.NEW)
        on = trace(dict(FB.NEW, vessel_scale="on"))
        self.assertEqual(off[:2], on[:2])
        self.assertIsNone(off[2]._a11.vscale)
        self.assertEqual((on[2]._a11.lag_start_s, on[2]._a11.lag_margin_m, on[2]._a11.lag_rate), (2.0, 3.0, 1.5))
        print("\n  BlueBoat digest off == on: %s reward sum %.6f" % (off[0][:16], off[1]))

    def test_wamv_lag_tick_by_tick(self):
        n = 4
        env = make_env(WAMV, ATTRS, n)
        C17.StartAwareScript(env, [FB.along(env, v) for v in (2.2, 1.4, 0.8)] + [C17.stay])
        env.reset()
        a = env._a11
        self.assertAlmostEqual(a.vscale_run_ratio, 5.947, delta=0.005)
        start, margin, rate = R.WAMV_START_GRACE_S, 3.0 * a.vscale.s, 1.5 / a.vscale_run_ratio
        self.assertEqual((a.lag_start_s, a.lag_margin_m), (start, margin))
        self.assertAlmostEqual(a.lag_rate, rate, delta=1e-12)
        plain, charged, ended = [0.0] * n, 0.0, 0
        for _ in range(9000):
            r0, std, off = a.route_start.tolist(), a.standard.tolist(), a.clock_offset.tolist()
            goal = [float(env._journal_scenarios[i].goal_radius_m) for i in range(n)]
            tick = (env.episode_length_buf + 1).tolist()
            env.step(torch.zeros(n, 2))
            rem, got = a.route_last.tolist(), a.ep_terms["lag"].tolist()
            for i in range(n):
                if int(env.episode_length_buf[i]) != tick[i]:
                    ended += 1
                    plain[i] = 0.0
                    continue
                t = tick[i] * DT + off[i]
                want = (r0[i] - goal[i]) * min(1.0, max(0.0, (t - start) / (std[i] - start)))
                behind = want - (r0[i] - rem[i])
                if tick[i] == 1:
                    self.assertLess(behind, margin)
                if behind > margin:
                    plain[i] += min(rate * DT, 15.0 - plain[i])
                self.assertAlmostEqual(got[i], plain[i], places=9)
                charged = max(charged, got[i])
        self.assertGreater(ended, 0)
        self.assertGreater(charged, 10.0)
        summary = a.summary()
        self.assertAlmostEqual(summary["vessel_scale"]["fc_lag"]["rate_per_s"], rate, delta=1e-12)
        print("\n  WAM-V: %d episodes ended, largest charge %.3f; starts %s" % (ended, charged, a.route_book))


if __name__ == "__main__":
    unittest.main(verbosity=2)
