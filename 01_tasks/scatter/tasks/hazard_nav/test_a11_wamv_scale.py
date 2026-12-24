"""WAM-V conversion of scatter (史进 2026-12-21 via 总管): kext_table wamv (every A11 line, the 50-point line on the
WAM-V arrive table), vessel_scale (GAE lambda / rollouts / gamma, the route-start numbers), the WAM-V observation
divisors, rw_astern vnext. CPU: trainer preflight and the REAL HazardNavEnv on the CPU stub (scripted motion = plumbing,
not physics).
Run: python -B -m pytest -q -p no:cacheprovider tasks/hazard_nav/test_a11_wamv_scale.py"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE / "tasks" / "hazard_nav"))
import test_a11_curriculum_t17 as C17  # noqa: E402
import torch  # noqa: E402
import importlib  # noqa: E402

torch.set_num_threads(1)
S, A, A11T, M, T = C17.S, C17.A, C17.A11T, C17.M, C17.T
R = importlib.import_module(S.ROOT + ".hazard_nav.a11_route")
TM = importlib.import_module(S.ROOT + "._shared.ppo_vnext_a11_terms")

TASK = "scatter"
WAMV = "wamv_vrx_v2_opt1"
V1_SHA = "d696b50e82aa3324b0ec62ccde16e33e27d5c232416cf58ce6b25943c180cf36"
WAMV_SHA = "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5"
ARRIVE_SHA = "8180fed2b56b9ac56e47a4b004a5c22515518630cba985e42f8dbba9dd30bb1e"
# the small boat's formal switches (plan SC-BB-42M2 a11.switches)
ARGS = ["--a11-decision-hz", "10", "--a11-gamma-rule", "vnext", "--a11-obs-clock", "on", "--a11-rw-terminal", "tiers5",
        "--a11-rw-time-cost", "vnext", "--a11-rw-obstacle", "vnext", "--a11-rw-progress-amp", "vnext",
        "--a11-rw-progress-clawback", "off", "--a11-rw-route", "max", "--a11-rw-scale", "vnext",
        "--a11-rw-astern-event", "vnext", "--a11-route-starts", "on"]
OBS = ["--a11-rw-astern", "vnext", "--a11-obs-speed-norm", "vessel_top", "--a11-obs-yawrate-norm", "vessel_rmax"]
NEW = ["--a11-kext-table", "wamv", "--a11-vessel-scale", "on"]
SMALL = ARGS + ["--budget-timesteps", "32000"]
BIG = ARGS + OBS + NEW + ["--budget-timesteps", "190000"]
ENV = {"rw_terminal": "tiers5", "obs_clock": "on", "rw_time_cost": "vnext", "rw_obstacle": "vnext",
       "rw_progress_amp": "vnext", "rw_route": "max", "rw_astern_event": "vnext", "route_starts": "on",
       "a11_progress_gamma_tick": 0.99996}
ENV_WAMV = dict(ENV, rw_astern="vnext", obs_speed_norm="vessel_top", obs_yawrate_norm="vessel_rmax",
                kext_table="wamv", vessel_scale="on")


def preflight(args, vessel="blueboat", task="journal:scatter"):
    return C17.preflight(*args, task=task, vessel=vessel)


def make_env(vehicle, attrs, n):
    pool = S.admitted_pool(C17.FAM, TASK, vehicle, num_envs=n, episodes=(0, 1, 2))
    cfg = S.journal_cfg(C17.FAM, TASK, vehicle, num_envs=n, pool=pool)
    for key, value in attrs.items():
        setattr(cfg, key, value)
    return S.make_env(C17.FAM, cfg)


def run(vehicle, attrs, speeds, ticks):
    torch.manual_seed(0)
    n = len(speeds) + 1
    env = make_env(vehicle, attrs, n)
    C17.StartAwareScript(env, [C17.go_goal(v) for v in speeds] + [C17.stay])
    obs, _ = env.reset()
    h, ends = hashlib.sha256(obs["policy"].detach().cpu().numpy().tobytes()), 0
    for _ in range(ticks):
        obs, rew, te, tr, _ = env.step(torch.zeros(n, 2))
        for x in (obs["policy"], rew, te, tr):
            h.update(x.detach().cpu().numpy().tobytes())
        ends += int((te | tr).sum())
    return h.hexdigest(), ends, env


class Tables(unittest.TestCase):
    def test_switches_and_pins(self):
        for name, values in (("kext_table", ("v1", "wamv")), ("vessel_scale", ("off", "on"))):
            self.assertEqual(A.SWITCHES[name], values)
            self.assertEqual(tuple(A11T.STAGE3_VALUES[name]), values)
            self.assertIn(name, A.CARRIES["hazard_nav"])
            self.assertEqual(A.DEFAULTS[name], values[0])
        for path, sha in ((A.KEXT_WAMV_TABLE_FILE, WAMV_SHA), (A.ARRIVE_WAMV_TABLE_FILE, ARRIVE_SHA)):
            self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(), sha)   # pinned bytes: never normalise
        self.assertEqual(M.KEXT_TABLE_SHA256_EVAL, {"v1": V1_SHA, "wamv": WAMV_SHA})
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["vessel_scale"], "off")
        self.assertEqual(A.load_train_table("v1")["_sha256"], V1_SHA)
        self.assertNotIn(TASK, A.referee.DWELL_S)                                        # scatter has no dwell

    def test_env_cap_covers_the_wamv_table(self):
        """every WAM-V cell <= 1.2 x the env's referee (v1): the env's runtime cap max(frozen, 1.2 x k_v1 x t_d) never
        cuts an episode before the WAM-V table's extreme time."""
        w, env = A.load_train_table("wamv"), A.referee.load_table()
        for suite, row in w["k_extreme"].items():
            for dose, value in row.items():
                self.assertLessEqual(value, 1.2 * env["k_extreme"][suite][dose] + 1e-9, (suite, dose))

    def test_fifty_point_line(self):
        w, arr = A.load_train_table("wamv"), A.load_arrive_table()
        capped = open_cells = 0
        k_std = A.referee.k_standard(TASK, w)
        t_d = 137.3 / 7.0                                                                # any direct time, float noise
        for suite, row in w["k_extreme"].items():
            for dose, ext in row.items():
                line = arr["k_extreme"][suite][dose]
                self.assertLessEqual(line, ext + 1e-9, (suite, dose))
                std, extreme = k_std * t_d, ext * t_d
                v2 = R.capped_v2_line_s(line * t_d, extreme)
                if line >= ext - 1e-9:
                    capped += 1
                    self.assertEqual(v2, extreme)                                        # no zero-width segment
                    self.assertEqual(R.arrival_new(extreme, t_d, std, v2, extreme), 50.0)
                else:
                    open_cells += 1
                    self.assertEqual(v2, line * t_d)
                    self.assertAlmostEqual(R.arrival_new(v2, t_d, std, v2, extreme), 50.0, places=9)
                    self.assertLess(R.arrival_new(extreme, t_d, std, v2, extreme), 50.0)
        self.assertGreater(capped, 0)
        self.assertGreater(open_cells, 0)
        self.assertEqual(R.capped_v2_line_s(99.0, 100.0), 99.0)
        self.assertEqual(R.capped_v2_line_s(100.0 - 1e-12, 100.0), 100.0)
        print("\n  50-point line cells: %d capped at the extreme line, %d below it" % (capped, open_cells))

    def test_start_numbers_and_obs_divisors(self):
        ref, w = TM.vessel_constants("blueboat_v2"), TM.vessel_constants(WAMV)
        sc = A.vessel_scale.Scale(WAMV, w, ref)
        self.assertAlmostEqual(sc.s, 4.47791504231185, places=9)
        self.assertAlmostEqual(sc.speed_ratio, 2.2589523496083515 / 3.000326502719915, delta=1e-7)   # vessel constants
        n = R.start_numbers(sc)
        for key, want in (("jitter_m", 2.0 * sc.s), ("clearance_m", 1.5 * sc.s), ("goal_margin_m", 1.0 * sc.s),
                          ("speed_mps", 2.0 * sc.speed_ratio)):
            self.assertAlmostEqual(n[key], want, places=12)
        for key, want in (("jitter_m", 8.956), ("clearance_m", 6.717), ("speed_mps", 1.506), ("goal_margin_m", 4.478)):
            self.assertAlmostEqual(n[key], want, delta=0.002)
        base = {"jitter_m": 2.0, "clearance_m": 1.5, "speed_mps": 2.0, "goal_margin_m": 1.0}
        self.assertEqual(R.start_numbers(None), base)
        self.assertEqual(R.start_numbers(A.vessel_scale.Scale("blueboat_v2", ref, ref)), base)
        print("\n  WAM-V route starts %s; U_top %.4f r_max %.4f" % (n, w["top_speed_mps"], w["r_max_rps"]))


class Preflight(unittest.TestCase):
    def test_wamv_converted_numbers(self):
        small, big = preflight(SMALL), preflight(BIG, "wamv")
        sa, sb = small["a11"]["switches"], big["a11"]["switches"]
        self.assertEqual({k for k in sb if sb[k] != sa[k]},
                         {"rw_astern", "obs_speed_norm", "obs_yawrate_norm", "kext_table", "vessel_scale"})
        self.assertEqual((sb["obs_speed_norm"], sb["obs_yawrate_norm"], sb["rw_astern"]),
                         ("vessel_top", "vessel_rmax", "vnext"))
        self.assertEqual((sa["rw_astern"], sa["obs_speed_norm"]), ("old", "fixed2"))
        vs = big["a11"]["a11_vessel_scale"]
        s, speed = 4.47791504231185, 2.2589523496083515 / 3.000326502719915
        self.assertAlmostEqual(vs["step_ratio"], s / speed, places=9)
        self.assertAlmostEqual(vs["step_ratio"], 5.9477, delta=0.0005)
        self.assertEqual(vs["dwell_s"], 0.0)
        self.assertEqual(vs["lambda"]["yaml"], 0.99)
        self.assertAlmostEqual(vs["lambda"]["value"], 1.0 - 0.01 / vs["step_ratio"], places=12)
        self.assertAlmostEqual(vs["lambda"]["value"], 0.998319, delta=1e-6)
        self.assertEqual((vs["rollouts"]["yaml"], vs["rollouts"]["value"]), (32, 190))
        self.assertEqual((small["rollouts"], small["iterations"], small["checkpoint_every"]), (32, 1000, 640))
        self.assertEqual((big["rollouts"], big["iterations"], big["checkpoint_every"]), (190, 1000, 3800))
        self.assertEqual((small["g44"]["warmup_timesteps"], big["g44"]["warmup_timesteps"]), (1600, 9500))
        g, gs = big["a11"]["gamma_vnext"], small["a11"]["gamma_vnext"]
        self.assertAlmostEqual(gs["N"], 914.5921277275613, places=6)
        self.assertAlmostEqual(gs["gamma"], 0.999756048269698, places=14)                # the formal small plan
        # N_ref differs from the small plan's N by the deadline tick rounding only (each vessel rounds up its own tick)
        self.assertAlmostEqual(g["N_ref"] / gs["N"], 1.0, delta=1e-4)
        self.assertAlmostEqual(g["gamma_ref"], gs["gamma"], delta=3e-8)
        self.assertEqual((g["reference_table"], g["kext_table_sha256"], g["k_extreme_max"]),
                         ("v1", V1_SHA, gs["k_extreme_max"]))
        self.assertAlmostEqual(g["N"], g["N_ref"] * vs["step_ratio"], places=9)
        self.assertAlmostEqual(g["gamma"], 0.8 ** (1.0 / g["N"]), places=15)
        self.assertEqual((big["g77s6"]["gamma"], big["g46"]["gamma"]), (g["gamma"], g["gamma"]))
        lines = big["a11"]["a11_train_kext_table"]
        self.assertEqual((lines["sha256"], lines["clock_table_sha256"], lines["gamma_table_sha256"],
                          lines["arrive_table_sha256"]), (WAMV_SHA, WAMV_SHA, V1_SHA, ARRIVE_SHA))
        print("\n  N_small %.6f N_ref %.6f (rel %.2e) R %.6f N %.4f gamma %.12f lambda %.8f" % (
            gs["N"], g["N_ref"], g["N_ref"] / gs["N"] - 1.0, vs["step_ratio"], g["N"], g["gamma"],
            vs["lambda"]["value"]))
        # the run-time discount guard expects the scaled lambda (else it stops a WAM-V run at install)
        blk = big["g77s6"]
        guard = T.G77S6.Guard(blk, big, {})
        snap = {"agent_discount_factor": g["gamma"], "g46_gamma": g["gamma"], "penalty_terms_gamma": g["gamma"],
                "agent_lambda": vs["lambda"]["value"]}
        self.assertEqual(guard.problems(snap), [])
        self.assertTrue(guard.problems(dict(snap, agent_lambda=blk["lambda"])))
        self.assertNotIn("lambda_run", small["g77s6"])

    def test_blueboat_plan_unchanged_with_switch_on(self):
        off = preflight(SMALL)
        on = preflight(SMALL + ["--a11-vessel-scale", "on"])
        self.assertEqual(off["agent"]["planned_config_sha256"], on["agent"]["planned_config_sha256"])
        self.assertEqual(off["a11"]["gamma_vnext"], on["a11"]["gamma_vnext"])
        self.assertEqual((off["rollouts"], off["iterations"], off["g77s6"]), (on["rollouts"], on["iterations"],
                                                                              on["g77s6"]))
        self.assertIsNone(off["a11"]["a11_vessel_scale"])
        self.assertNotIn("a11_train_kext_table", off["a11"])

    def test_refusals(self):
        short = ARGS + OBS + NEW + ["--budget-timesteps", "32000"]
        no_vs = ARGS + OBS + ["--a11-kext-table", "wamv", "--budget-timesteps", "32000"]
        for args, vessel, task, why in (
                (BIG, "blueboat", "journal:scatter", "kext_table=wamv is the wamv table"),
                (short, "wamv", "journal:scatter", "vessel_scale rollouts"),
                (no_vs, "wamv", "journal:scatter", "needs --a11-vessel-scale on"),
                (BIG, "wamv", "journal:reach", "kext_table=wamv is defined for scatter only"),
                (["--a11-rw-terminal", "tiers5", "--a11-vessel-scale", "on", "--budget-timesteps", "32000"], "wamv",
                 "journal:reach", "vessel_scale=on off the BlueBoat is defined for scatter only"),
                (["--a11-kext-table", "wamv", "--budget-timesteps", "32000"], "wamv", "journal:scatter", "tiers5")):
            with self.assertRaises(T.TrainingRefusal) as e:
                preflight(args, vessel, task)
            self.assertIn(why, str(e.exception))
        with self.assertRaises(A.A11Error) as e:                 # the env (training and evaluation) refuses it too
            make_env("blueboat_v2", ENV_WAMV, 1).reset()
        self.assertIn("kext_table=wamv is the wamv table", str(e.exception))


class Evaluation(unittest.TestCase):
    def test_policy_io_certificate_smoke(self):
        import cert_v3
        import check_mix_d2_smoke as CK
        import a11_eval_launch as L
        big = preflight(BIG, "wamv")
        io = M.policy_io_of_plan(big["a11"])
        self.assertEqual((io["kext_table"], io["obs_speed_norm"], io["obs_yawrate_norm"]),
                         ("wamv", "vessel_top", "vessel_rmax"))
        self.assertEqual(M.stamp(io)["kext_table"], "wamv")
        self.assertNotIn("kext_table", M.stamp(M.policy_io_of_plan(preflight(SMALL)["a11"])))
        self.assertIn("kext_table", M.RUN_IO_KEYS)
        self.assertEqual(L.OPTIONAL_FLAGS["--a11-kext-table"], "v1")
        with self.assertRaises(M.A11EvalError):
            M.policy_io(kext_table="wamv")                                   # needs the clock
        with self.assertRaises(M.A11EvalError):
            M.policy_io(obs_clock="on", kext_table="bing")
        header = {"resolved_config": {"a11_eval_policy_io": {"kext_table": "wamv"}}}
        self.assertEqual(cert_v3.referee_kext_name(header), "wamv")
        self.assertEqual(cert_v3.referee_vnext_table(header)["_sha256"], WAMV_SHA)
        self.assertEqual(cert_v3.referee_vnext_table({})["_sha256"], V1_SHA)
        ref, why = CK.reference(TASK, WAMV, a11_kext="wamv")
        self.assertIsNone(why)
        self.assertEqual((ref["a11_table_sha256"], ref["table_sha256"], ref["u_top"]),
                         (WAMV_SHA, V1_SHA, A.referee.U_TOP_MPS["wamv"]))
        self.assertIsNone(CK.reference(TASK, "blueboat_v2", a11_kext="wamv")[0])
        self.assertIsNone(CK.reference(TASK, WAMV)[0])
        self.assertIsNone(CK.reference("fortress", WAMV, a11_kext="wamv")[0])
        self.assertIsNone(CK.reference(TASK, "blueboat_v2")[1])


class Env(unittest.TestCase):
    def test_blueboat_trace_identical(self):
        speeds = (3.0, 2.0, 1.4, 1.0, 0.7)
        off = run("blueboat_v2", ENV, speeds, 3000)
        on = run("blueboat_v2", dict(ENV, vessel_scale="on"), speeds, 3000)
        self.assertEqual(off[:2], on[:2])
        self.assertGreater(off[1], 0)
        self.assertIsNone(off[2]._a11.vscale)
        self.assertEqual(on[2]._a11.start_numbers, R.start_numbers(None))
        print("\n  BlueBoat digest off == on: %s, %d episode ends" % (off[0][:16], off[1]))

    def test_wamv_env(self):
        seen = []
        real = R.draw_start

        def spy(*args, **kwargs):
            seen.append(kwargs.get("numbers"))
            return real(*args, **kwargs)

        speeds = (2.25, 1.6, 1.1, 0.8, 0.55)
        with mock.patch.object(R, "draw_start", spy):
            _, ends, env = run(WAMV, ENV_WAMV, speeds, 9000)
        a = env._a11
        self.assertEqual((a.table["_sha256"], a.arrive_table["_sha256"]), (WAMV_SHA, ARRIVE_SHA))
        self.assertTrue(seen)
        self.assertEqual(seen[0], R.start_numbers(a.vscale))
        self.assertGreater(a.route_book["route"], 0)
        k_std = A.referee.k_standard(TASK, a.table)
        for i, v2 in a.route_v2_line.items():
            extreme = float(a.extreme[i])
            self.assertLessEqual(v2, extreme)
            self.assertGreater(v2, float(a.standard[i]))
            self.assertAlmostEqual(float(a.standard[i]) / k_std, float(a.direct[i]), delta=0.05)
        summary = a.summary()
        self.assertEqual(summary["route"]["arrival"]["kext_v2_sha256"], ARRIVE_SHA)
        self.assertEqual(summary["vessel_scale"]["route_starts"], a.start_numbers)
        self.assertGreater(ends, 0)
        print("\n  WAM-V: %d episode ends; starts %s; lines (std, v2, extreme) %s" % (
            ends, a.route_book, [(round(float(a.standard[i]), 1), round(v, 1), round(float(a.extreme[i]), 1))
                                 for i, v in sorted(a.route_v2_line.items())][:3]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
