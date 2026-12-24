"""WAM-V conversion of docking (史进 2026-12-21 via 总管): kext_table wamv, vessel_scale (GAE lambda / rollouts / gamma, the
docking reward and start-speed numbers). CPU: trainer preflight and the REAL DockingEnv on the CPU stub (scripted motion =
plumbing, not physics). Run: python -B tasks/docking/tests_journal/test_a11_wamv_scale.py"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys
import types
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import test_dock_v2c_lag_20261215 as LAG  # noqa: E402  (installs the stubs)
import test_dock_v2_20261213 as V2T  # noqa: E402
import torch  # noqa: E402

T, R4, R1, AD, A = LAG.T, LAG.R4, LAG.R1, LAG.AD, LAG.A
H, TD, D, TM = T.H, T.TD, T.D, T.TM
A11T, TRAIN = H.A11T, H.T
DVS = A.dock_vessel_scale
WAMV, WAMV_SHA = "wamv_vrx_v2_opt1", "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5"
BING_SHA = A.KEXT_BING_TABLE_SHA256
P43 = LAG.V2C                                    # plan 43V2C's dock_r1_params
FORMAL = dict(V2T.FORMAL, dock_r1_params=P43, kext_table="bing", obs_clock="on", obs_speed_norm="vessel_top",
              referee_version="vnext")
BIG = dict(FORMAL, kext_table="wamv", vessel_scale="on")
S, RUN, SPEED, TURN = 4.47791504231185, 5.947538991119382, 0.7529022118943466, 4.582441406199435
ARGS = ["--budget-timesteps", "24000", "--mixture-mode", "d1_d2", "--a11-decision-hz", "10", "--a11-dock-curriculum",
        "formal", "--a11-dock-promote-by", "validation", "--a11-dock-promote-count", "referee", "--a11-dock-promote-on",
        "success", "--a11-dock-promote-min", "32", "--a11-dock-promote-streak", "1", "--a11-dock-validate-always", "on",
        "--a11-curriculum-validate-every", "0.0333333333", "--a11-gamma-rule", "vnext", "--a11-obs-clock", "on",
        "--a11-obs-dock-motion", "on", "--a11-obs-speed-norm", "vessel_top", "--a11-rw-astern", "vnext",
        "--a11-rw-astern-event", "vnext", "--a11-rw-circle", "on", "--a11-rw-dock-r1", "on", "--a11-rw-obstacle", "vnext",
        "--a11-rw-progress-amp", "vnext", "--a11-rw-scale", "old", "--a11-rw-terminal", "tiers5", "--a11-rw-dangerous",
        "25", "--a11-rw-time-cost", "vnext", "--a11-dock-r1-params", ",".join("%s=%s" % kv for kv in P43.items())]


def args(table="bing", scale=None, budget=None, **params):
    out = list(ARGS) + ["--a11-kext-table", table] + (["--a11-vessel-scale", scale] if scale else [])
    if budget is not None:
        out[1] = str(budget)
    if params:
        out[out.index("--a11-dock-r1-params") + 1] = ",".join("%s=%s" % kv for kv in dict(P43, **params).items())
    return out


def make(vehicle, attrs, n, plans=None):
    """A DockingEnv of ``vehicle`` with the f70n30 start mix, reset, and its first observation."""
    old = os.environ.get(AD.START_MIX_ENV)
    os.environ[AD.START_MIX_ENV] = "f70n30"
    try:
        cfg = D.CFG_CLASS[vehicle]()
        cfg.berth_walls, cfg.scene.num_envs, cfg.visual.enable_water = True, n, False
        cfg.sim.gravity = (0.0, 0.0, -9.81)
        D.JC.apply_journal_conditions(cfg, D.JC.resolve_journal_conditions(presets=[], seed=D.SEED))
        cfg.journal_d7_pool = TD.pool(n, vehicle)
        for key, value in attrs.items():
            setattr(cfg, key, value)
        env = D.docking_env.DockingEnv(cfg)
    finally:
        os.environ.pop(AD.START_MIX_ENV) if old is None else os.environ.__setitem__(AD.START_MIX_ENV, old)
    H.Script(env, plans or [H.plan_stay()] * n, TD.info)
    R4.with_yaw_rate(env)
    obs, _ = env.reset()
    return env, obs


def arrive(f):
    return T.plan_arrive(lambda inf: f * (inf["lines"]["standard_time_s"] - 5.0))


def load(name):
    spec = importlib.util.spec_from_file_location(name + "_ws", str(ROOT / "scripts" / (name + ".py")))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Numbers(unittest.TestCase):
    def test_switches_and_table(self):
        self.assertEqual(A.SWITCHES["kext_table"], ("v1", "v2", "bing", "wamv"))
        self.assertEqual((A.DEFAULTS["kext_table"], A.DEFAULTS["vessel_scale"]), ("v1", "off"))
        self.assertEqual(tuple(A11T.STAGE3_VALUES["vessel_scale"]), ("off", "on"))
        self.assertEqual(hashlib.sha256(Path(A.KEXT_WAMV_TABLE_FILE).read_bytes()).hexdigest(), WAMV_SHA)
        self.assertEqual(A.load_train_table("wamv")["_sha256"], WAMV_SHA)
        self.assertEqual((T.M.KEXT_TABLE_SHA256_EVAL["wamv"], T.M.TRAINING_ONLY_SWITCHES["vessel_scale"]), (WAMV_SHA, "off"))
        self.assertEqual({k: v for k, v in A11T.DOCK_R1_CODE_DEFAULTS.items() if R1.DEFAULTS[k] != v}, {})
        # every cell <= 1.2 x the env's referee table: the env's runtime cap never cuts an episode before T_ext
        w, env = A.load_train_table("wamv")["k_extreme"], A.referee.load_table()["k_extreme"]
        self.assertEqual([(s, d) for s, row in w.items() for d, k in row.items() if k > 1.2 * env[s][d] + 1e-9], [])

    def test_every_number(self):
        scale, ratio = DVS.dock_ratios(TM, A.referee, WAMV, A.REFERENCE_VEHICLE, 5.0)
        for have, want in ((scale.s, S), (ratio, RUN), (scale.speed_ratio, SPEED), (scale.turn_ratio, TURN)):
            self.assertAlmostEqual(have, want, places=9)
        given = R1.check_params(P43)
        p, rec = DVS.convert(given, scale, ratio)
        want = {"v_ref_mps_1": 1.924, "v_ref_mps_2": 2.253, "v_ref_mps_3": 2.217, "e_brake_zero": 0.752902,
                "e_stop_v": 0.6, "e_keep_v": 1.882256, "e_rate_tol": 0.0109112, "e_rate_hi": 0.1091121,
                "circle_excl_s": 4.582441, "lag_rate": 0.1681368}
        for k, v in want.items():
            self.assertAlmostEqual(p[k], v, places=5, msg=k)
            self.assertEqual(rec[k]["small"], given[k])
        self.assertEqual({k for k in p if p[k] != given[k]}, set(want) - {"e_stop_v"})   # nothing else moves
        self.assertEqual((p["lag_cap"], p["lag_allow_m"], p["e_speed_hi"], p["s_direct"]), (15.0, 4.0, 1.5, 65.0))
        knots = DVS.allow_knots(R1.V_ALLOW_KNOTS_R6, scale)
        self.assertEqual([d for d, _ in knots], [d for d, _ in R1.V_ALLOW_KNOTS_R6])
        for (_, v), w in zip(knots, (0.3, 0.3, 0.376451, 0.865838, 1.279934, 1.731675, 2.183416, 2.258707)):
            self.assertAlmostEqual(v, w, places=5)
        with self.assertRaises(DVS.DockScaleError):                       # converted once, never twice
            DVS.convert(p, scale, ratio)

    def test_certificate_eval_and_smoke(self):
        cert, ck = load("cert_v3"), load("check_mix_d2_smoke")
        header = {"resolved_config": {"a11_eval_policy_io": {"kext_table": "wamv"}}}
        self.assertEqual(cert.referee_vnext_table(header)["_sha256"], WAMV_SHA)
        ref, why = ck.reference("docking", WAMV, a11_kext="wamv")
        self.assertIsNone(why)
        self.assertEqual((ref["a11_table_sha256"], ref["u_top"], ref["dwell"]), (WAMV_SHA, A.referee.U_TOP_MPS["wamv"], 5.0))
        self.assertIsNone(ck.reference("docking", "blueboat_v2", a11_kext="wamv")[0])
        self.assertIsNone(ck.reference("docking", WAMV, a11_kext="bing")[0])
        self.assertEqual(ck.reference("docking", "blueboat_v2", a11_kext="bing")[0]["a11_table_sha256"], BING_SHA)
        head = {"vessel": WAMV, "a11": {"switches": {"kext_table": "wamv"}}, "referee_inputs": {
            "kext_table_sha256": ck.KEXT_TABLE_SHA256, "a11_kext_table_sha256": WAMV_SHA, "dwell_s": 5.0,
            "u_top_mps": A.referee.U_TOP_MPS["wamv"], "runtime_margin": 1.2}}
        self.assertTrue(ck._referee_inputs_ok(head, "docking", "a11_tiers5"))
        self.assertFalse(ck._referee_inputs_ok(dict(head, vessel="blueboat_v2"), "docking", "a11_tiers5"))

    def test_early_stop_reports_only(self):
        es = load("early_stop_v3_dock_vessel")
        self.assertEqual(es.steps(151), {"check_a": 56625, "check_b": 75500, "window": 18875, "budget": 113250})
        seen = []

        def rule(es2, curves, step, hist, done):
            seen.append((step, curves["r"][0][0], hist[0][0]))
            return "STOP", {"check": "A"}, None
        es3 = types.SimpleNamespace(CHECK_A=12000, CHECK_B=16000, WINDOW=4000, decide=rule)
        verdict, detail, passed = es.decide(es3, None, {"r": [(18875, 1.0)]}, 56625, [(56625, {})], set(), 151)
        self.assertEqual((verdict, passed, detail["run_step"]), ("REPORT", "A", 56625))
        for have, want in zip(seen[0], (12000.0, 4000.0, 12000.0)):
            self.assertAlmostEqual(have, want, places=6)


class Preflight(unittest.TestCase):
    def pf(self, a, vessel="wamv"):
        return H.preflight("journal:docking", vessel, a)

    def test_wamv(self):
        plan, small = self.pf(args("wamv", "on", 113250)), self.pf(args(), "blueboat")
        vs, g = plan["a11"]["a11_vessel_scale"], plan["a11"]["gamma_vnext"]
        r = (1.5 * 136.0083333333 / 2.2589523496083515 + 5.0) / (1.5 * 136.0083333333 / S / 3.000326502719915 + 5.0)
        self.assertAlmostEqual(vs["step_ratio"], r, places=8)
        self.assertAlmostEqual(r, 4.721986, places=5)                         # dwell included: not the 5.95 of lag_rate
        self.assertAlmostEqual(vs["lambda"]["value"], 0.98941123, places=7)
        self.assertEqual((plan["rollouts"], plan["iterations"], plan["budget_timesteps"]), (151, 750, 113250))
        self.assertEqual((small["rollouts"], small["iterations"], small["a11"]["a11_vessel_scale"]), (32, 750, None))
        for p in (plan, small):                                              # validation every 25 updates on both boats
            self.assertEqual(p["a11"]["curriculum"]["interval_timesteps"], 25 * p["rollouts"])
        self.assertAlmostEqual(small["a11"]["gamma_vnext"]["N"], 353.716945197103, places=6)
        # N_ref differs from the small plan's N by the 1/60 s rounding of each boat's frozen deadline (-5.3e-5)
        self.assertAlmostEqual(g["N_ref"] / 353.716945197103, 1.0, delta=6e-5)
        self.assertAlmostEqual(g["gamma"], 0.8 ** (1.0 / (g["N_ref"] * r)), places=12)
        self.assertEqual((plan["g77s6"]["gamma"], plan["g46"]["gamma"]), (g["gamma"], g["gamma"]))
        lines = plan["a11"]["a11_train_kext_table"]
        self.assertEqual((lines["sha256"], lines["clock_table_sha256"], lines["gamma_table_sha256"]),
                         (WAMV_SHA, WAMV_SHA, BING_SHA))
        self.assertEqual(float(plan["a11"]["dock_r1_params"]["lag_rate"]), 1.0)     # the plan keeps the small numbers
        rec = plan["a11"]["a11_dock_vessel_scale"]["dock_r1"]
        self.assertEqual(rec["lag_rate"]["small"], 1.0)
        self.assertAlmostEqual(rec["lag_rate"]["value"], 0.1681368, places=6)
        guard = TRAIN.G77S6.Guard(plan["g77s6"], plan, {})
        snap = {"agent_discount_factor": g["gamma"], "g46_gamma": g["gamma"], "penalty_terms_gamma": g["gamma"],
                "agent_lambda": vs["lambda"]["value"]}
        self.assertEqual(guard.problems(snap), [])
        self.assertTrue(guard.problems(dict(snap, agent_lambda=0.95)))
        self.assertNotIn("lambda_run", small["g77s6"])
        io = T.M.policy_io_of_plan(plan["a11"])
        self.assertEqual((io["kext_table"], io["obs_speed_norm"]), ("wamv", "vessel_top"))

    def test_initial_log_std_is_the_small_boats(self):
        """总管 12-22: the WAM-V yaml says -1.9, the run uses the small boat's -2.3; nothing else of the models moves."""
        import copy
        plan = self.pf(args("wamv", "on", 113250))
        cfg = {v: TRAIN.load_agent_yaml(TRAIN.registration_agent_entry(H.preflight("journal:docking", v, a)["journal_id"]))[0]
               for v, a in (("wamv", args("wamv", "on", 113250)), ("blueboat", args()))}
        small = cfg["blueboat"]["models"]["policy"]["initial_log_std"]
        rec = plan["a11"]["a11_vessel_scale"]["initial_log_std"]
        self.assertEqual((small, rec["yaml"], rec["value"]), (-2.3, -1.9, small))
        done = A11T.apply_vessel_scale(copy.deepcopy(cfg["wamv"]), plan["a11"])
        self.assertEqual(done["models"]["policy"]["initial_log_std"], small)
        done["models"]["policy"]["initial_log_std"] = -1.9
        self.assertEqual(done["models"], cfg["wamv"]["models"])
        with self.assertRaises(A11T.A11TrainerError):                        # never applied twice
            A11T.apply_vessel_scale(A11T.apply_vessel_scale(copy.deepcopy(cfg["wamv"]), plan["a11"]), plan["a11"])

    def test_blueboat_on_is_a_no_op(self):
        off, on = self.pf(args(), "blueboat"), self.pf(args(scale="on"), "blueboat")
        self.assertEqual(off["agent"]["planned_config_sha256"], on["agent"]["planned_config_sha256"])
        self.assertEqual(off["a11"]["gamma_vnext"], on["a11"]["gamma_vnext"])
        self.assertIsNone(on["a11"]["a11_dock_vessel_scale"])

    def test_refusals(self):
        for a, vessel, why in ((args("wamv"), "blueboat", "kext_table=wamv is the wamv table"),
                               (args("wamv"), "wamv", "needs --a11-vessel-scale on"),
                               (args("wamv", "on", 24000), "wamv", "vessel_scale rollouts"),
                               (args("wamv", "on", 113250, lag_rate=0.168), "wamv", "already converted"),
                               (args("wamv", "on", 113250) + ["--a11-obs-yawrate-norm", "vessel_rmax"], "wamv",
                                "obs_yawrate_norm")):
            with self.assertRaises(TRAIN.TrainingRefusal) as e:
                self.pf(a, vessel)
            self.assertIn(why, str(e.exception))
        with self.assertRaises(TRAIN.TrainingRefusal):                       # a task without the conversion
            H.preflight("journal:reach", "wamv", ["--a11-vessel-scale", "on"])
        with self.assertRaises(A.A11Error):
            A.gamma_vnext_scaled("reach", WAMV, 400.0, 10, route_length_m=200.0, length_scale=S, step_ratio=5.0)
        with self.assertRaises(A.A11Error) as e:                             # the env refuses the table too
            make("blueboat_v2", BIG, 2)
        self.assertIn("kext_table=wamv is the wamv table", str(e.exception))


class Env(unittest.TestCase):
    def trace(self, attrs, ticks=1500):
        env, obs = make("blueboat_v2", attrs, 6, [arrive(f) for f in (0.7, 1.0, 1.3, 2.0)] + [H.plan_stay()] * 2)
        h, total = hashlib.sha256(obs["policy"].numpy().tobytes()), 0.0
        for _ in range(ticks):
            obs, rew, te, tr, _ = env.step(torch.zeros(6, 2))
            for x in (obs["policy"], rew, te, tr):
                h.update(x.detach().cpu().numpy().tobytes())
            total += float(rew.double().sum())
        return h.hexdigest(), total, env._a11

    def test_blueboat_trace_identical(self):
        off, on = self.trace(FORMAL), self.trace(dict(FORMAL, vessel_scale="on"))
        self.assertEqual(off[:2], on[:2])
        a = on[2]
        self.assertIsNone(a.vscale)
        self.assertIs(a.r1.p, a.r1.given)
        self.assertEqual((a.r1.p["lag_rate"], a.near_speed, a.progress_by_s), (1.0, (0.0, 2.0), 18.0))
        self.assertNotIn("vessel_scale", a.summary())
        print("\n  BlueBoat digest off == on: %s reward sum %.6f" % (off[0][:16], off[1]))

    def test_wamv_numbers_starts_and_lag(self):
        n = 12
        env, _ = make(WAMV, BIG, n)
        a = env._a11
        self.assertEqual(a.table["_sha256"], WAMV_SHA)
        self.assertIsNone(a.obs_table)                                       # the clock is on the run's own table
        s = a.summary()["vessel_scale"]
        self.assertAlmostEqual(s["progress_by_s"]["value"], 107.055702, places=5)
        self.assertAlmostEqual(s["near_speed_mps"]["value"][1], 1.505804, places=5)
        self.assertAlmostEqual(s["gate_soft_m_now"][0], 5.764583, places=5)
        self.assertAlmostEqual(float(env._jd_oracle.speed_tol[0]), 0.3, places=12)
        self.assertAlmostEqual(float(env._jd_oracle.hold_s[0]), 5.0, places=12)
        starts = [AD.KIND_NEAR == k for k in a.row_kind]
        self.assertTrue(any(starts) and not all(starts))
        # a boat that never moves: the charge tick by tick = the hand formula with the big boat's pace and rate
        arc0, full, route, std = (x.tolist() for x in (a.progress_now()["progressed_m"], a.lag_full_total, a.route_total,
                                                       a.standard))
        paid = [0.0] * n
        dt = float(a.control_dt)
        for k in range(1, int(70 / dt)):
            env.step(torch.zeros(n, 2))
            for i in range(n):
                if min(route[i], full[i] / (std[i] - 5.0) * k * dt) - arc0[i] > 4.0 * S:
                    paid[i] = min(15.0, paid[i] + dt / RUN)
                self.assertAlmostEqual(float(a.lag_paid[i]), paid[i], places=8, msg=(k, i))
        self.assertGreater(max(paid), 5.0)
        print("\n  WAM-V still rows: near %s lag %s" % (starts, [round(x, 2) for x in paid]))

    def test_wamv_brake_and_gate(self):
        """E_brake, E_stop and B of one tick against hand formulas, the boat placed inside the berth."""
        env, _ = make(WAMV, BIG, 2, [arrive(0.8)] * 2)
        a, r1 = env._a11, env._a11.r1
        seen = {"brake": 0, "stop": 0, "gate": 0}
        knots = [(d * S, v) for d, v in ((0, .3), (.6, .3), (1, .5 * SPEED), (1.75, 1.15 * SPEED), (2.5, 1.7 * SPEED),
                                         (3.5, 2.3 * SPEED), (5, 2.9 * SPEED), (7, 3 * SPEED))]
        for _ in range(int(80 / a.control_dt)):
            env.step(torch.zeros(2, 2))
            com = a._com()[0]
            if not bool(r1.ok_now[0]):
                continue
            d, v = float(torch.linalg.vector_norm(com - a.berth_centre[0])), float(r1.v_now[0])
            top = knots[-1][1]
            for (d0, v0), (d1, v1) in zip(knots, knots[1:]):
                if d0 <= d <= d1:
                    top = v0 + (v1 - v0) * (d - d0) / (d1 - d0)
            radius = 2.5 * S
            wc = min(1.0, max(0.0, (7.0 * S - d) / (4.5 * S)))
            want = 10.0 * min(1.0, max(0.0, 1.0 - max(0.0, v - top) / SPEED)) * wc ** 1.5
            self.assertAlmostEqual(float(r1.e_brake[0]), want, places=5)
            seen["brake"] += 1
            if d <= radius - 0.5 * S:                                       # tolerance band over: v_pen = |v|
                yr = abs(float(env.robot.data.root_com_vel_w[0, 5]))
                yfac = min(1.0, max(0.0, (0.5 / TURN - yr) / (0.45 / TURN)))
                want = 8.0 * max(0.0, (0.6 - v) / 0.6) * yfac * (1.0 - 0.5 * (d / radius) ** 2)
                self.assertAlmostEqual(float(r1.e_stop[0]), want, places=5)
                seen["stop"] += want > 0.0
            y = abs(float(a._berth_local_y(a._com())[0]))
            hw = float(a.berth_half_width[0])
            want = 5.0 * min(1.0, (hw - y) / (1.0034 * hw)) * float(r1.lat_frozen[0])
            if d < 6.0 * S:
                self.assertAlmostEqual(float(r1.parts["B"][0]), want, places=5)
                seen["gate"] += 1
            if a.last_outcome[0] is not None:
                break
        self.assertTrue(all(v > 20 for v in seen.values()), seen)
        self.assertIn(a.last_outcome[0]["tier"], ("on_time", "late"))
        print("\n  checked ticks %s; tier %s" % (seen, a.last_outcome[0]["tier"]))

    def test_installed_matches_plan(self):
        """run_training's order on the WAM-V: the env built from the plan passes the trainer's comparison (Installed)."""
        plan = H.preflight("journal:docking", "wamv", args("wamv", "on", 113250))
        blk = plan["a11"]
        cfg = types.SimpleNamespace()
        A11T.configure(cfg, blk)
        env, _ = make(WAMV, dict(vars(cfg), referee_version="vnext"), 2)
        env.single_observation_space = H.FakeDict({"policy": H.FakeBox(shape=(44,))})
        env.observation_space = H.FakeDict({"policy": H.FakeBox(shape=(2, 44))})
        A11T.install_env(env, plan, gym=H.FAKE_GYM)
        blk["a11_dock_vessel_scale"]["dock_r1"]["lag_rate"]["value"] = 1.0
        with self.assertRaises(A11T.A11TrainerError):
            A11T.install_env(env, plan, gym=H.FAKE_GYM)


if __name__ == "__main__":
    unittest.main(verbosity=2)
