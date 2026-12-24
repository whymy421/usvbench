"""WAM-V conversion of the moving basin (史进 2026-12-21 via 总管): kext_table wamv, vessel_scale (GAE lambda / rollouts /
gamma, the rw_mw lag charge, gap / guide distances, route starts). CPU: trainer preflight and the REAL HazardNavEnv on the
CPU stub (scripted motion = plumbing, not physics).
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
os.environ["USVBENCH_MOVING_BASIN_VERSION"] = "2"
TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE / "tasks" / "hazard_nav"))
import test_a11_mw_reward as MW_T  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

TR, C17, S, A, R, M, DT, TASK = MW_T.TR, MW_T.C17, MW_T.S, MW_T.A, MW_T.R, MW_T.M, MW_T.DT, MW_T.TASK
TM, A11T, J = C17.TM, C17.A11T, C17.J
WAMV = "wamv_vrx_v2_opt1"
WAMV_SHA = "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5"
BING_SHA = MW_T.BING_SHA
SMALL_GAMMA = 0.9996586925424357                              # recorded in MWN-BB-43M2 (agent.discount_factor)
# the small plan MWN-BB-43M2's training args (pack.json training_args)
SMALL = list(MW_T.MW_ARGS)
OBS = ["--a11-obs-speed-norm", "vessel_top", "--a11-obs-yawrate-norm", "vessel_rmax"]


def wamv_args(steps="95000"):
    args = list(SMALL)
    args[args.index("--budget-timesteps") + 1] = steps          # 500 iterations of 190 steps
    args[args.index("--a11-kext-table") + 1] = "wamv"
    return args + OBS + ["--a11-vessel-scale", "on"]


# rounded values of the WAM-V numbers (small value x s = 4.478, or x 0.753, or pi / r_max, or / 5.947)
WANT_LAG = (9.76, 13.43, 0.1009)                             # start s, margin m, rate / s
WANT_NUM = {"gap_d_m": 17.91, "gap_wall_margin_m": 1.12, "guide_d_m": 44.78, "pre_gap_m": (4.48, 13.43),
            "pre_speed_mps": (0.376, 1.129), "near_edge_m": (4.48, 22.39), "near_speed_mps": (0.376, 1.129)}
WANT_START = {"jitter_m": 8.96, "clearance_m": 6.72, "speed_mps": 1.506, "goal_margin_m": 4.48}


def preflight(args, vessel="wamv", task=TASK):
    return C17.preflight(*args, vessel=vessel, task="journal:" + task)


def make_env(vehicle, attrs, n):
    pool = S.admitted_pool(C17.FAM, TASK, vehicle, num_envs=n, episodes=(0, 1, 2))
    cfg = S.journal_cfg(C17.FAM, TASK, vehicle, num_envs=n, pool=pool)
    for key, value in attrs.items():
        setattr(cfg, key, value)
    return S.make_env(C17.FAM, cfg)


ATTRS = dict(MW_T.MW, kext_table="wamv", vessel_scale="on", obs_speed_norm="vessel_top",
             obs_yawrate_norm="vessel_rmax")


def along(env, speed):
    """Along the formal route at ``speed`` m/s from the row's actual start (a route start keeps its own arc)."""
    memo = {}

    def f(t, start, sc):
        key = (id(sc), start[0], start[1])
        if key not in memo:
            line = env._a11.route_polyline(sc)
            end = TR.route_at(line, 0)[2]
            arcs = [0.1 * k for k in range(int(end / 0.1) + 1)]
            memo[key] = (line, min(arcs, key=lambda s: math.hypot(*(TR.route_at(line, s)[0] - (start[0], start[1])))))
        line, s0 = memo[key]
        (x, y), h, _ = TR.route_at(line, s0 + speed * t)
        return x, y, h, speed * math.cos(h), speed * math.sin(h)
    return f


class Numbers(unittest.TestCase):
    def test_switches_and_tables(self):
        for name, values in (("kext_table", ("v1", "bing", "wamv")), ("vessel_scale", ("off", "on"))):
            self.assertEqual(A.SWITCHES[name], values)
            self.assertEqual(tuple(C17.T.A11.STAGE3_VALUES[name]) if hasattr(C17.T.A11, "STAGE3_VALUES") else values,
                             values)
            self.assertEqual(A.DEFAULTS[name], values[0])
            self.assertIn(name, A.CARRIES["hazard_nav"])
        raw = Path(A.KEXT_WAMV_TABLE_FILE).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), WAMV_SHA)      # pinned bytes: never normalise the file
        self.assertEqual(M.KEXT_TABLE_SHA256_EVAL["wamv"], WAMV_SHA)
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["vessel_scale"], "off")
        self.assertEqual(A.GAMMA_REFERENCE_TABLE, {"moving_basin": "bing"})

    def test_table_cells_and_env_cap(self):
        """Every cell <= 1.2 x the env's referee table (the env's runtime cap never cuts an episode before T_ext), and every
        extreme line is past the on-time line 1.5 (the 60 -> 50 stretch never has length 0)."""
        w, env = A.load_train_table("wamv"), A.referee.load_table()
        for suite, row in w["k_extreme"].items():
            for dose, value in row.items():
                self.assertLessEqual(value, 1.2 * env["k_extreme"][suite][dose] + 1e-9, (suite, dose))
                self.assertGreater(value, w["k_standard"], (suite, dose))

    def test_converted_numbers(self):
        VS = A.vessel_scale
        ref = TM.vessel_constants("blueboat_v2")
        w = VS.Scale(WAMV, TM.vessel_constants(WAMV), ref)
        ratio = w.s * ref["top_speed_mps"] / w.c["top_speed_mps"]
        start, margin, rate = R.mw_lag_numbers(w, ratio)
        self.assertEqual(start, R.WAMV_START_GRACE_S)
        for got, want, tol in zip((start, margin, rate), WANT_LAG, (0.02, 0.01, 0.0005)):
            self.assertAlmostEqual(got, want, delta=tol)
        num = R.mw_numbers(w)
        self.assertEqual(set(num), set(WANT_NUM))
        for key, want in WANT_NUM.items():
            np.testing.assert_allclose(num[key], want, atol=0.01 if "speed" not in key else 0.002, err_msg=key)
        for key, want in WANT_START.items():
            self.assertAlmostEqual(R.start_numbers(w)[key], want, delta=0.01)
        b = VS.Scale("blueboat_v2", ref, ref)
        self.assertEqual(R.mw_lag_numbers(b, 1.0), (2.0, 3.0, 0.6))
        self.assertEqual(R.mw_lag_numbers(), (2.0, 3.0, 0.6))
        self.assertEqual(R.mw_numbers(b), R.mw_numbers(None))
        self.assertEqual(R.mw_numbers(None), {"gap_d_m": 4.0, "gap_wall_margin_m": 0.25, "guide_d_m": 10.0,
                                              "pre_gap_m": (1.0, 3.0), "pre_speed_mps": (0.5, 1.5),
                                              "near_edge_m": (1.0, 5.0), "near_speed_mps": (0.5, 1.5)})
        self.assertEqual(R.start_numbers(b), R.start_numbers(None))
        self.assertEqual(R.start_numbers(None), {"jitter_m": 2.0, "clearance_m": 1.5, "speed_mps": 2.0,
                                                 "goal_margin_m": 1.0})
        # unchanged: scores, prices, caps, shares
        self.assertEqual((R.MW_LATE_DROP, R.MW_LAG_CAP, R.MW_CIRCLE_CAP, R.MW_OBSTACLE_CAP, R.MW_GAP_A, R.MW_GUIDE_A),
                         (15.0, 15.0, 6.0, 4.0, 2.5, 15.0))
        print("\n  WAM-V lag %s; %s; starts %s" % (R.mw_lag_numbers(w, ratio), num, R.start_numbers(w)))

    def test_certificate_and_smoke_tables(self):
        import cert_v3
        import check_mix_d2_smoke as CK
        header = {"resolved_config": {"a11_eval_policy_io": {"kext_table": "wamv"}}}
        self.assertEqual(cert_v3.referee_kext_name(header), "wamv")
        self.assertEqual(cert_v3.referee_vnext_table(header)["_sha256"], WAMV_SHA)
        self.assertEqual(CK.KEXT_A11_TABLES["wamv"][1], WAMV_SHA)
        self.assertEqual(CK.KEXT_A11_TASKS["wamv"], (TASK,))
        self.assertEqual(CK.expect_vessel({"a11": {"switches": {"kext_table": "wamv"}}}), WAMV)
        self.assertEqual(CK.expect_vessel({"a11": {"switches": {"kext_table": "bing"}}}), "blueboat_v2")
        ref, why = CK.reference(TASK, WAMV, a11_kext="wamv")
        self.assertIsNone(why)
        self.assertEqual((ref["a11_table_sha256"], ref["u_top"]), (WAMV_SHA, A.referee.U_TOP_MPS["wamv"]))
        self.assertIsNone(CK.reference(TASK, "blueboat_v2", a11_kext="wamv")[0])

    def test_eval_io(self):
        io = M.policy_io("on", 10, task="journal:" + TASK, kext_table="wamv", obs_speed_norm="vessel_top",
                         obs_yawrate_norm="vessel_rmax")
        self.assertEqual(M.stamp(io)["kext_table"], "wamv")
        with self.assertRaises(M.A11EvalError):
            M.policy_io("on", 10, task="journal:scatter", kext_table="wamv")


class Preflight(unittest.TestCase):
    def test_wamv_preflight(self):
        new = preflight(wamv_args())
        small = preflight(SMALL, vessel="blueboat")
        so, sn = dict(small["a11"]["switches"]), dict(new["a11"]["switches"])
        self.assertEqual({k for k in sn if sn[k] != so.get(k)},
                         {"kext_table", "vessel_scale", "obs_speed_norm", "obs_yawrate_norm"})
        self.assertEqual(new["a11"]["rw_terminal_dangerous"], 40.0)
        lines = new["a11"]["a11_train_kext_table"]
        self.assertEqual((lines["sha256"], lines["clock_table_sha256"], lines["gamma_table_sha256"]),
                         (WAMV_SHA, WAMV_SHA, BING_SHA))                 # gamma: the small boat's training table
        vs = new["a11"]["a11_vessel_scale"]
        self.assertIsNone(small["a11"]["a11_vessel_scale"])
        self.assertEqual(vs["dwell_s"], 0.0)
        self.assertAlmostEqual(vs["step_ratio"], 5.947, delta=0.005)
        self.assertEqual((vs["lambda"]["yaml"], vs["rollouts"]["yaml"]), (0.99, 32))
        self.assertAlmostEqual(vs["lambda"]["value"], 1.0 - 0.01 / vs["step_ratio"], delta=1e-12)
        self.assertEqual(vs["rollouts"]["value"], 190)
        self.assertEqual((new["rollouts"], new["iterations"], new["budget_timesteps"]), (190, 500, 95000))
        self.assertEqual((small["rollouts"], small["iterations"], small["budget_timesteps"]), (32, 500, 16000))
        g, gs = new["a11"]["gamma_vnext"], small["a11"]["gamma_vnext"]
        self.assertAlmostEqual(gs["gamma"], SMALL_GAMMA, delta=2e-8)
        self.assertAlmostEqual(g["N_ref"] / 653.6788573583738, 1.0, delta=2e-3)
        self.assertEqual((g["R"], g["reference_table"], g["reference_table_sha256"], g["k_extreme_max"]),
                         (vs["step_ratio"], "bing", BING_SHA, 3.0))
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
        print("\n  N_small %.6f N_ref %.6f R %.6f N %.4f gamma %.12f lambda %.8f route %.3f (small %.3f)" % (
            gs["N"], g["N_ref"], g["R"], g["N"], g["gamma"], vs["lambda"]["value"], g["route_length_max_m"],
            gs["route_length_max_m"]))

    def test_blueboat_plan_unchanged(self):
        old, on = (preflight(a, vessel="blueboat") for a in (SMALL, SMALL + ["--a11-vessel-scale", "on"]))
        vs = on["a11"]["a11_vessel_scale"]
        self.assertEqual((vs["lambda"]["value"], vs["rollouts"]["value"]), (0.99, 32))
        self.assertEqual(old["agent"]["planned_config_sha256"], on["agent"]["planned_config_sha256"])
        self.assertEqual(old["a11"]["gamma_vnext"], on["a11"]["gamma_vnext"])
        self.assertEqual((old["rollouts"], old["iterations"]), (on["rollouts"], on["iterations"]))

    def test_refusals(self):
        no_scale = wamv_args("96000")[:-2]
        small_wamv = list(SMALL)
        small_wamv[small_wamv.index("--a11-kext-table") + 1] = "wamv"
        scatter = ["--a11-obs-clock", "on", "--budget-timesteps", "16000", "--a11-vessel-scale", "on"]
        for args, vessel, task, why in (
                (small_wamv, "blueboat", TASK, "kext_table=wamv is the wamv table"),
                (wamv_args("16000"), "wamv", TASK, "vessel_scale rollouts"),
                (no_scale, "wamv", TASK, "needs --a11-vessel-scale on"),
                (scatter, "wamv", "scatter", "no small-boat training table listed"),
                (scatter[:4] + ["--a11-kext-table", "wamv"], "wamv", "scatter", "moving_basin only")):
            with self.assertRaises(Exception) as e:
                preflight(args, vessel=vessel, task=task)
            self.assertIn(why, str(e.exception), (task, why))
        with self.assertRaises(Exception) as e:                 # the env (training and evaluation) refuses it too
            make_env("blueboat_v2", ATTRS, 1)
        self.assertIn("kext_table=wamv is the wamv table", str(e.exception))


def trace(attrs, ticks=1200):
    """Digest of observation / reward / termination of a BlueBoat env (lag charge and route starts running)."""
    torch.manual_seed(0)
    env = make_env("blueboat_v2", attrs, 8)
    C17.StartAwareScript(env, [along(env, v) for v in (3.0, 2.0, 1.4, 1.0, 0.7, 0.4)] + [C17.stay] * 2)
    obs, _ = env.reset()
    h, total = hashlib.sha256(obs["policy"].detach().cpu().numpy().tobytes()), 0.0
    for _ in range(ticks):
        obs, rew, te, tr, _ = env.step(torch.zeros(8, 2))
        for x in (obs["policy"], rew, te, tr):
            h.update(x.detach().cpu().numpy().tobytes())
        total += float(rew.to(torch.float64).sum())
    return h.hexdigest(), total, env


class Env(unittest.TestCase):
    def test_blueboat_trace_identical(self):
        off = trace(MW_T.MW)
        on = trace(dict(MW_T.MW, vessel_scale="on"))
        self.assertEqual(off[:2], on[:2])
        a = on[2]._a11
        self.assertIsNone(off[2]._a11.vscale)
        self.assertEqual((a.lag_start_s, a.lag_margin_m, a.lag_rate, a.jitter_slack_m), (2.0, 3.0, 0.6, 0.5))
        self.assertEqual(off[2]._a11.mw_book, a.mw_book)
        print("\n  BlueBoat digest off == on: %s reward sum %.6f starts %s" % (off[0][:16], off[1], a.mw_book))


class WamvEnv(unittest.TestCase):
    """One WAM-V env for all three checks (a WAM-V moving-basin scenario takes ~10 s of CPU to build and admit, and a
    full episode is > 10 000 control ticks): lag over the first 40 s with the clock / the cap moved by hand, the arrival
    value from a few metres outside the goal circle."""

    @classmethod
    def setUpClass(cls):
        cls.env = make_env(WAMV, ATTRS, 4)

    def test_wamv_lag_tick_by_tick(self):
        env, n = self.env, 4
        C17.StartAwareScript(env, [along(env, 1.4), along(env, 0.5), C17.stay, C17.stay])
        env.reset()
        a = env._a11
        self.assertTrue(a.mw_on and a.vscale is not None)
        self.assertAlmostEqual(a.vscale_run_ratio, 5.947, delta=0.005)
        start, margin, rate = R.WAMV_START_GRACE_S, 3.0 * a.vscale.s, 0.6 / a.vscale_run_ratio
        self.assertEqual((a.lag_start_s, a.lag_margin_m), (start, margin))
        self.assertAlmostEqual(a.lag_rate, rate, delta=1e-12)
        self.assertAlmostEqual(a.jitter_slack_m, 2.239, delta=0.001)
        # row 2: the clock past T_std (margin 0); row 3: 0.01 left of the cap 15
        plain, paid, ended, past = [0.0] * n, [0.0] * n, 0, 0
        a.clock_offset[2] = float(a.standard[2]) - 5.0
        a.mw_lag_paid[3] = paid[3] = 14.99
        first = [None] * n
        for _ in range(2400):
            r0, std, off = a.mw_total.tolist(), a.standard.tolist(), a.clock_offset.tolist()
            rs = a.route_start.tolist()
            tick = (env.episode_length_buf + 1).tolist()
            env.step(torch.zeros(n, 2))
            rem, got = a.route_last.tolist(), a.ep_terms["lag"].tolist()
            for i in range(n):
                if int(env.episode_length_buf[i]) != tick[i]:
                    ended += 1
                    plain[i] = paid[i] = 0.0
                    continue
                t = tick[i] * DT + off[i]
                behind = R.mw_schedule_m(t, std[i], r0[i], start) - (rs[i] - rem[i])
                if behind > (margin if t <= std[i] else 0.0):
                    charge = max(0.0, min(rate * DT, 15.0 - paid[i]))
                    plain[i] += charge
                    paid[i] += charge
                    past += t > std[i]
                    if first[i] is None:
                        first[i] = t
                self.assertAlmostEqual(got[i], plain[i], places=8)
        self.assertGreater(past, 0)
        self.assertGreater(max(plain[:2]), 0.0)
        out = a.summary()
        self.assertEqual(out["mw"]["lag"]["start_s"], start)
        self.assertEqual(out["mw"]["lag"]["rate_per_s"], a.lag_rate)
        self.assertEqual(out["vessel_scale"]["mw_numbers"], a.mw_num)
        self.assertEqual(out["route"]["arrival"]["values"], [65.0, 60.0, 50.0])
        self.assertIn("丙", out["route"]["arrival"]["rule"])
        print("\n  WAM-V lag: %d episodes ended, first charge at %s, sums %s, %d charged ticks past T_std; starts %s"
              % (ended, first, plain, past, a.mw_book))

    def test_wamv_route_starts(self):
        """Every start kind draws on the WAM-V layouts, inside the converted distances and speeds."""
        env = self.env
        C17.StartAwareScript(env, [C17.stay] * 4)
        env.reset()
        a = env._a11
        num, sn = a.mw_num, a.start_numbers
        seen = {k: 0 for k in R.MW_START_KINDS[1:]}
        for i in range(4):
            sc = env._journal_scenarios[i]
            layers = R.moving_layers(sc.layout)
            normal = J.quarter_turn_xy(np.array((1.0, 0.0)), int(sc.quarter_turns))
            face = J.quarter_turn_xy(np.array((layers[0][0] - layers[0][1], 0.0)), int(sc.quarter_turns))
            centres, radii = np.asarray(sc.centers), np.asarray(sc.radii)
            static = list(sc.static_slots)
            for kind in seen:
                for trial in range(8):
                    start = a.mw_draw_start(i, np.random.default_rng([i, trial, len(kind)]), sc, kind)
                    if start is None:
                        continue
                    seen[kind] += 1
                    x, y, yaw, v = start[:4]
                    q = np.array((x, y))
                    if static:
                        self.assertGreaterEqual(float((np.hypot(*(centres[static] - q).T) - radii[static]).min()),
                                                sn["clearance_m"] - 1e-9)
                    edge = float(np.hypot(*(q - np.asarray(sc.goal_xy)))) - float(sc.goal_radius_m)
                    self.assertGreaterEqual(edge, sn["goal_margin_m"] - 1e-9)
                    if kind == "pre_row1":
                        gap = -float(((R.hull_at(a.hull_np, x, y, yaw) - face) @ normal).max())
                        self.assertTrue(num["pre_gap_m"][0] - 1e-9 <= gap <= num["pre_gap_m"][1] + 1e-9, gap)
                        self.assertTrue(num["pre_speed_mps"][0] <= v <= num["pre_speed_mps"][1], v)
                    elif kind == "near_goal":
                        self.assertTrue(num["near_edge_m"][0] - 1e-9 <= edge <= num["near_edge_m"][1] + 1e-9, edge)
                        self.assertTrue(num["near_speed_mps"][0] <= v <= num["near_speed_mps"][1], v)
                    else:
                        self.assertTrue(0.0 <= v <= sn["speed_mps"], v)
        print("\n  WAM-V starts drawn (4 layouts x 8 tries) %s" % seen)
        self.assertTrue(all(seen.values()), seen)

    def test_wamv_arrival_and_late_drop(self):
        """65 / 60 / 50 on T_direct / T_std / T_ext of the WAM-V table; a late success 15 less."""
        env = self.env
        # quick scripted drive along the formal route (8 m/s and up; a jump next to the goal would be swept into the
        # obstacles). A row that meets a moving obstacle resets and tries again at another speed.
        speed = [8.0, 9.0, 10.0, 11.0]
        C17.StartAwareScript(env, [(lambda i: lambda t, s, sc: along(env, speed[i])(t, s, sc))(i) for i in range(4)])
        env.reset()
        a = env._a11

        def clock(i):
            direct, std, ext = float(a.direct[i]), float(a.standard[i]), float(a.extreme[i])
            self.assertAlmostEqual(std, 1.5 * direct, places=6)
            self.assertGreater(ext, std)
            # 65 before T_direct; between T_direct and T_std; twice past T_std (late)
            a.clock_offset[i] = (0.0, 0.5 * (direct + std), std + 5.0, 0.5 * (std + ext))[i]
        for i in range(4):
            clock(i)
        done = [None] * 4
        for _ in range(9000):
            tick = (env.episode_length_buf + 1).tolist()
            lines = [(float(a.direct[i]), float(a.standard[i]), float(a.extreme[i])) for i in range(4)]
            env.step(torch.zeros(4, 2))
            for i in range(4):
                if int(env.episode_length_buf[i]) == tick[i]:
                    continue
                o = a.last_outcome[i]
                if done[i] is None and o["tier"] in ("on_time", "late"):
                    done[i] = (dict(o), lines[i])
                speed[i] = 8.0 + (speed[i] - 8.0 + 1.3) % 6.0
                clock(i)
            if all(done):
                break
        for i, item in enumerate(done):
            self.assertIsNotNone(item, i)
            o, line = item
            t = o["time_to_success_s"]
            late = t > line[1]
            self.assertEqual(o["tier"], "late" if late else "on_time", o)
            self.assertEqual(late, i >= 2)
            self.assertAlmostEqual(o["value"], R.arrival_bing(t, *line) - (15.0 if late else 0.0), places=9)
        self.assertEqual(done[0][0]["value"], 65.0)
        print("\n  WAM-V arrivals %s on lines %s" % ([(o["tier"], round(o["value"], 3), round(o["time_to_success_s"], 1)) for o, _ in done], done[0][1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
