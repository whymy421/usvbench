"""WAM-V conversion of the ring (史进 2026-12-21 via 总管): kext_table wamv, vessel_scale (GAE lambda / rollouts / gamma, the
behind-schedule charge with its grace, the route-start numbers), LATE_DROP kept. CPU: trainer preflight and the REAL
HazardNavEnv on the CPU stub (scripted motion = plumbing, not physics).
Run: python -B -m pytest -q -p no:cacheprovider tasks/hazard_nav/test_a11_wamv_scale.py"""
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
import test_a11_ring_bing as RB  # noqa: E402
import torch  # noqa: E402

FB, TASK = RB.F, RB.TASK
C17, S, A, A11T, M, DT, R = FB.C17, FB.S, FB.A, FB.A11T, FB.M, FB.DT, FB.R
WAMV = "wamv_vrx_v2_opt1"
WAMV_SHA = "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5"
SMALL = RB.MIX + FB.BING                                       # the small plan RIB-BB-42M2's switches
SMALL_GAMMA = 0.9995690589137161                               # recorded in RIB-BB-42M2 (agent.discount_factor)
ARGS = list(RB.MIX)
ARGS[ARGS.index("--budget-timesteps") + 1] = "190000"                 # 1000 iterations of 190 steps
ARGS += ["--a11-obs-yawrate-norm", "vessel_rmax"]
NEW = ["--a11-kext-table", "wamv", "--a11-rw-fc-lag", "std1", "--a11-vessel-scale", "on"]
ATTRS = dict(FB.OLD, kext_table="wamv", rw_fc_lag="std1", vessel_scale="on", obs_yawrate_norm="vessel_rmax")


def preflight(args, vessel="wamv", task=TASK):
    return C17.preflight(*args, vessel=vessel, task="journal:" + task)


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
        self.assertEqual(A.GAMMA_REFERENCE_TABLE, {"ring": "bing"})

    def test_table_cells_and_env_cap(self):
        """Every cell <= 1.2 x the env's referee table (the env's runtime cap never cuts an episode before T_ext), and every
        extreme line is past the on-time line 1.5 (the 60 -> 50 stretch never has length 0)."""
        w, env = A.load_train_table("wamv"), A.referee.load_table()
        for suite, row in w["k_extreme"].items():
            for dose, value in row.items():
                self.assertLessEqual(value, 1.2 * env["k_extreme"][suite][dose] + 1e-9, (suite, dose))
                self.assertGreater(value, w["k_standard"], (suite, dose))
        self.assertEqual(w["k_extreme"]["calm"]["0"], 2.5)

    def test_lag_and_start_numbers(self):
        VS, TM = A.vessel_scale, C17.TM
        ref = TM.vessel_constants("blueboat_v2")
        w = VS.Scale(WAMV, TM.vessel_constants(WAMV), ref)
        ratio = w.s * ref["top_speed_mps"] / w.c["top_speed_mps"]
        start, margin, rate = R.fc_lag_numbers(w, ratio)
        self.assertEqual(start, R.WAMV_START_GRACE_S)
        self.assertEqual(R.lag_grace(TASK, w), start)
        self.assertAlmostEqual(start, 9.76, delta=0.001)
        self.assertAlmostEqual(margin, 13.43, delta=0.01)
        self.assertAlmostEqual(rate, 0.252, delta=0.001)
        n = R.start_numbers(w)
        for key, want in (("jitter_m", 8.96), ("clearance_m", 6.72), ("speed_mps", 1.506), ("goal_margin_m", 4.48)):
            self.assertAlmostEqual(n[key], want, delta=0.01)
        b = VS.Scale("blueboat_v2", ref, ref)
        self.assertEqual((R.fc_lag_numbers(b, 1.0), R.lag_grace(TASK, b), R.lag_grace(TASK)), ((2.0, 3.0, 1.5), 2.0, 2.0))
        self.assertEqual(R.start_numbers(b), R.start_numbers(None))
        self.assertEqual(R.start_numbers(None), {"jitter_m": 2.0, "clearance_m": 1.5, "speed_mps": 2.0, "goal_margin_m": 1.0})
        self.assertEqual((R.LATE_DROP, R.FC_LAG_CAP, R.ARRIVE_BING), ({"ring": 15.0}, 15.0, (65.0, 60.0, 50.0)))
        print("\n  WAM-V lag start / grace %.4f s, margin %.4f m, rate %.5f /s; starts %s" % (start, margin, rate, n))

    def test_certificate_and_smoke_tables(self):
        import cert_v3
        import check_mix_d2_smoke as CK
        header = {"resolved_config": {"a11_eval_policy_io": {"kext_table": "wamv"}}}
        self.assertEqual(cert_v3.referee_kext_name(header), "wamv")
        self.assertEqual(cert_v3.referee_vnext_table(header)["_sha256"], WAMV_SHA)
        self.assertEqual(CK.KEXT_A11_TABLES["wamv"][1], WAMV_SHA)
        self.assertIn(TASK, CK.KEXT_A11_TASKS["wamv"])
        self.assertEqual(CK.expect_vessel({"a11": {"switches": {"kext_table": "wamv"}}}), WAMV)
        self.assertEqual(CK.expect_vessel({"a11": {"switches": {"kext_table": "bing"}}}), "blueboat_v2")


class Preflight(unittest.TestCase):
    def test_wamv_preflight(self):
        old, new = preflight(RB.MIX + ["--a11-obs-yawrate-norm", "vessel_rmax"]), preflight(ARGS + NEW)     # old: 32000 steps
        so, sn = dict(old["a11"]["switches"]), dict(new["a11"]["switches"])
        self.assertEqual({k for k in sn if sn[k] != so.get(k)}, {"kext_table", "rw_fc_lag", "vessel_scale"})
        self.assertEqual((sn["obs_speed_norm"], sn["obs_yawrate_norm"]), ("vessel_top", "vessel_rmax"))
        g = new["a11"]["gamma_vnext"]
        lines = new["a11"]["a11_train_kext_table"]
        self.assertEqual((lines["sha256"], lines["clock_table_sha256"], lines["gamma_table_sha256"]),
                         (WAMV_SHA, WAMV_SHA, FB.BING_SHA))              # gamma: the small boat's training table
        vs = new["a11"]["a11_vessel_scale"]
        self.assertIsNone(old["a11"]["a11_vessel_scale"])
        self.assertEqual(vs["dwell_s"], 0.0)
        self.assertAlmostEqual(vs["step_ratio"], 5.947, delta=0.005)
        self.assertEqual((vs["lambda"]["yaml"], vs["rollouts"]["yaml"]), (0.99, 32))
        self.assertAlmostEqual(vs["lambda"]["value"], 1.0 - 0.01 / vs["step_ratio"], delta=1e-12)
        self.assertEqual(vs["rollouts"]["value"], 190)
        self.assertEqual((new["rollouts"], new["iterations"], new["budget_timesteps"]), (190, 1000, 190000))
        small = preflight(SMALL, vessel="blueboat")["a11"]["gamma_vnext"]
        self.assertEqual(small["gamma"], SMALL_GAMMA)                    # the recorded small training
        # N_ref starts from the WAM-V frozen deadline (each vessel's is rounded UP to its own tick)
        self.assertAlmostEqual(g["N_ref"] / small["N"], 1.0, delta=1e-4)
        self.assertEqual((g["R"], g["reference_table"], g["reference_table_sha256"], g["k_extreme_max"]),
                         (vs["step_ratio"], "bing", FB.BING_SHA, 3.0))
        self.assertAlmostEqual(g["N"], g["N_ref"] * g["R"], delta=1e-9)
        self.assertAlmostEqual(g["gamma"], 0.8 ** (1.0 / g["N"]), delta=1e-15)
        self.assertEqual((new["g77s6"]["gamma"], new["g46"]["gamma"]), (g["gamma"], g["gamma"]))
        blk = new["g77s6"]
        guard = C17.T.G77S6.Guard(blk, new, {})
        snap = {"agent_discount_factor": g["gamma"], "g46_gamma": g["gamma"], "penalty_terms_gamma": g["gamma"],
                "agent_lambda": vs["lambda"]["value"]}
        self.assertEqual(guard.problems(snap), [])
        self.assertTrue(guard.problems(dict(snap, agent_lambda=blk["lambda"])))
        io = M.policy_io_of_plan(new["a11"])
        self.assertEqual((io["kext_table"], io["obs_speed_norm"], io["obs_yawrate_norm"]),
                         ("wamv", "vessel_top", "vessel_rmax"))
        self.assertEqual(M.stamp(io)["kext_table"], "wamv")
        print("\n  N_small %.6f N_ref %.6f R %.6f N %.4f gamma %.12f lambda %.6f" % (
            small["N"], g["N_ref"], g["R"], g["N"], g["gamma"], vs["lambda"]["value"]))

    def test_blueboat_plan_unchanged(self):
        old, on = (preflight(a, vessel="blueboat") for a in (SMALL, SMALL + ["--a11-vessel-scale", "on"]))
        vs = on["a11"]["a11_vessel_scale"]
        self.assertEqual((vs["lambda"]["value"], vs["rollouts"]["value"]), (0.99, 32))
        self.assertEqual(old["agent"]["planned_config_sha256"], on["agent"]["planned_config_sha256"])
        self.assertEqual(old["a11"]["gamma_vnext"], on["a11"]["gamma_vnext"])
        self.assertEqual((old["rollouts"], old["iterations"]), (on["rollouts"], on["iterations"]))

    def test_refusals(self):
        short = list(ARGS)
        short[short.index("--budget-timesteps") + 1] = "32000"
        for args, vessel, task, why in (
                (SMALL[:-4] + NEW[:2], "blueboat", TASK, "kext_table=wamv is the wamv table"),
                (short + NEW, "wamv", TASK, "vessel_scale rollouts"),
                (RB.MIX + ["--a11-obs-yawrate-norm", "vessel_rmax"] + NEW[:4], "wamv", TASK, "needs --a11-vessel-scale on"),
                (ARGS + NEW + ["--mixture-no-dynamic"], "wamv", "forced_crossing", "no small-boat training table listed")):
            with self.assertRaises(C17.T.TrainingRefusal) as e:
                preflight(args, vessel=vessel, task=task)
            self.assertIn(why, str(e.exception))
        with self.assertRaises(A.A11Error) as e:                 # the env (training and evaluation) refuses it too
            make_env("blueboat_v2", ATTRS, 1).reset()
        self.assertIn("kext_table=wamv is the wamv table", str(e.exception))


class Env(unittest.TestCase):
    def test_blueboat_trace_identical(self):
        off = trace(FB.NEW)
        on = trace(dict(FB.NEW, vessel_scale="on"))
        self.assertEqual(off[:2], on[:2])
        a = on[2]._a11
        self.assertIsNone(off[2]._a11.vscale)
        self.assertEqual((a.lag_start_s, a.lag_margin_m, a.lag_rate, a.lag_grace), (2.0, 3.0, 1.5, 2.0))
        print("\n  BlueBoat digest off == on: %s reward sum %.6f" % (off[0][:16], off[1]))

    def test_wamv_lag_tick_by_tick(self):
        n = 8
        env = make_env(WAMV, ATTRS, n)
        C17.StartAwareScript(env, [FB.along(env, v) for v in (2.2, 1.7, 1.4, 1.1, 0.8, 0.6)] + [C17.stay] * 2)
        env.reset()
        a = env._a11
        self.assertTrue(a.bing and a.lag_on)
        self.assertAlmostEqual(a.vscale_run_ratio, 5.947, delta=0.005)
        start, margin, rate = R.WAMV_START_GRACE_S, 3.0 * a.vscale.s, 1.5 / a.vscale_run_ratio
        self.assertEqual((a.lag_start_s, a.lag_margin_m, a.lag_grace), (start, margin, start))
        self.assertAlmostEqual(a.lag_rate, rate, delta=1e-12)
        plain, charged, ended, kinds = [0.0] * n, 0.0, 0, set()
        for _ in range(9000):
            r0, std, off = a.route_start.tolist(), a.standard.tolist(), a.clock_offset.tolist()
            goal = [float(env._journal_scenarios[i].goal_radius_m) for i in range(n)]
            tick = (env.episode_length_buf + 1).tolist()
            env.step(torch.zeros(n, 2))
            rem, got = a.route_last.tolist(), a.ep_terms["lag"].tolist()
            for i in range(n):
                if int(env.episode_length_buf[i]) != tick[i]:
                    ended += 1
                    kinds.add(a.last_outcome[i]["route_start"])
                    plain[i] = 0.0
                    continue
                t = tick[i] * DT + off[i]
                want = (r0[i] - goal[i]) * min(1.0, max(0.0, (t - start) / (std[i] - start)))
                behind = want - (r0[i] - rem[i])
                if behind > margin and tick[i] * DT > start + 1e-9:
                    plain[i] += min(rate * DT, 15.0 - plain[i])
                self.assertAlmostEqual(got[i], plain[i], places=9)
                charged = max(charged, got[i])
        self.assertGreater(ended, 0)
        self.assertGreater(len(kinds), 1)
        self.assertAlmostEqual(charged, 15.0)
        fc = a.summary()["vessel_scale"]["fc_lag"]
        self.assertEqual((fc["grace_s"], fc["start_s"]), (start, start))
        print("\n  WAM-V: %d episodes ended, largest charge %.3f; starts %s" % (ended, charged, a.route_book))

    def test_wamv_arrival_and_late_drop(self):
        """65 / 60 / 50 on T_direct / T_std / T_ext of the WAM-V table; a late success 15 less."""
        env = make_env(WAMV, ATTRS, 8)
        C17.StartAwareScript(env, [FB.along(env, v) for v in (2.2, 1.9, 1.7, 1.6, 1.4, 1.2, 1.1, 1.0)])
        env.reset()
        a, seen = env._a11, {"on_time": [], "late": []}
        for _ in range(12000):
            tick = (env.episode_length_buf + 1).tolist()
            lines = [(float(a.direct[i]), float(a.standard[i]), float(a.extreme[i])) for i in range(8)]
            env.step(torch.zeros(8, 2))
            for i in range(8):
                if int(env.episode_length_buf[i]) != tick[i] and a.last_outcome[i]["tier"] in seen:
                    o = a.last_outcome[i]
                    t, line = o["time_to_success_s"], R.arrival_bing(o["time_to_success_s"], *lines[i])
                    self.assertAlmostEqual(lines[i][1], 1.5 * lines[i][0], places=6)
                    self.assertGreaterEqual(lines[i][2], 2.5 * lines[i][0] - 1e-6)
                    self.assertEqual(o["tier"] == "late", t > lines[i][1])
                    self.assertAlmostEqual(o["value"], line - (15.0 if o["tier"] == "late" else 0.0), places=9)
                    seen[o["tier"]].append(o["value"])
        self.assertTrue(seen["on_time"] and seen["late"])
        print("\n  WAM-V ring on time %d (%.1f .. %.1f) late %d (%.1f .. %.1f)" % (
            len(seen["on_time"]), min(seen["on_time"]), max(seen["on_time"]),
            len(seen["late"]), min(seen["late"]), max(seen["late"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
