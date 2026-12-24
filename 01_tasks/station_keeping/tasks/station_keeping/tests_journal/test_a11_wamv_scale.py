"""WAM-V conversion of station keeping (史进 2026-12-21 via 总管): kext_table wamv (every A11 line; the 50-point line on the
WAM-V arrive table), vessel_scale (GAE lambda / rollouts / gamma, R with the 80 s dwell), the WAM-V observation divisors,
evaluation, certificate, smoke checker. CPU: the real preflight and the REAL StationKeepingEnv on its CPU fixture
(scripted motion = plumbing, not physics).
Run: python -B -m pytest -q -p no:cacheprovider tasks/station_keeping/tests_journal/test_a11_wamv_scale.py"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_a11_station_keeping as SK  # noqa: E402
import torch  # noqa: E402

F, H, A, TM = SK.F, SK.H, SK.A, SK.TM
T, A11T = H.T, H.A11T
R = F.ns("hazard_nav.a11_route")
TASK, KEY = "journal:station_keeping", "station_keeping"
WAMV, BLUE = "wamv_vrx_v2_opt1", "blueboat_v2"
V1_SHA = "d696b50e82aa3324b0ec62ccde16e33e27d5c232416cf58ce6b25943c180cf36"
WAMV_SHA = "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5"
ARRIVE_SHA = "8180fed2b56b9ac56e47a4b004a5c22515518630cba985e42f8dbba9dd30bb1e"
U_BLUE, U_WAMV, S = 3.000326502719915, 2.2589523496083515, 4.47791504231185
# the small boat's formal switches (plan SK-BB-42M2)
SWITCHES = {"rw_terminal": "tiers5", "obs_clock": "on", "gamma_rule": "vnext", "decision_hz": "10", "rw_scale": "vnext",
            "rw_progress_amp": "vnext", "rw_progress_clawback": "off", "rw_route": "max", "rw_time_cost": "vnext",
            "rw_obstacle": "vnext", "rw_astern_event": "vnext", "obs_sk_timer": "on", "route_starts": "on",
            "rw_astern": "vnext", "rw_astern_success_cap": "on"}


def cli(switches):
    return [x for k, v in switches.items() for x in ("--a11-" + k.replace("_", "-"), v)]


ARGS = cli(SWITCHES) + ["--mixture-mode", "d1_d2"]
OBS = ["--a11-obs-speed-norm", "vessel_top", "--a11-obs-yawrate-norm", "vessel_rmax"]
NEW = ["--a11-kext-table", "wamv", "--a11-vessel-scale", "on"]
SMALL = ARGS + ["--budget-timesteps", "32000"]
BIG = ARGS + OBS + NEW + ["--budget-timesteps", "45000"]
ENV = dict({k: v for k, v in SWITCHES.items() if k not in ("gamma_rule", "decision_hz", "rw_scale")},
           **{A.PROGRESS_GAMMA_FIELD: 0.99996})
ENV_WAMV = dict(ENV, obs_speed_norm="vessel_top", obs_yawrate_norm="vessel_rmax", kext_table="wamv")


def build(vehicle, n):
    def f(blk):
        cfg = F.journal_cfg(vehicle, num_envs=n)
        A11T.configure(cfg, blk)
        SK._set_referee(cfg, "vnext")
        return F.make_env(cfg)
    return f


def make_env(vehicle, attrs, n):
    cfg = F.journal_cfg(vehicle, num_envs=n)
    for key, value in attrs.items():
        setattr(cfg, key, value)
    SK._set_referee(cfg, "vnext")
    return F.make_env(cfg)


def digest_run(vehicle, attrs, n, ticks):
    torch.manual_seed(0)
    env = make_env(vehicle, attrs, n)
    H.Script(env, [H.plan_stay(), H.plan_spin(0.2), H.plan_astern(4.0), H.plan_stay()][:n], SK.info)
    obs, _ = env.reset()
    h, ends = hashlib.sha256(obs["policy"].numpy().tobytes()), 0
    for _ in range(ticks):
        obs, rew, te, tr, _ = env.step(torch.zeros(n, 2))
        for x in (obs["policy"], rew, te, tr):
            h.update(x.detach().numpy().tobytes())
        ends += int((te | tr).sum())
    return h.hexdigest(), ends


class Tables(unittest.TestCase):
    def test_switches_and_pins(self):
        for name, values in (("kext_table", ("v1", "wamv")), ("vessel_scale", ("off", "on"))):
            self.assertEqual(A.SWITCHES[name], values)
            self.assertEqual(tuple(A11T.STAGE3_VALUES[name]), values)
            self.assertEqual(A.DEFAULTS[name], values[0])
        self.assertEqual([c for c in A.CARRIES if "kext_table" in A.CARRIES[c]], [KEY])
        self.assertEqual(A.WAMV_TASKS, (KEY,))
        for path, sha in ((A.KEXT_WAMV_TABLE_FILE, WAMV_SHA), (A.ARRIVE_WAMV_TABLE_FILE, ARRIVE_SHA)):
            self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(), sha)   # pinned bytes: never normalise
        self.assertEqual(A.load_train_table("v1")["_sha256"], V1_SHA)
        self.assertEqual(A.referee.DWELL_S[KEY], 80.0)
        self.assertEqual((TM.SK_GRACE_S, TM.SK_HOLD_END_S), (20.0, 80.0))              # task seconds: never converted

    def test_env_cap_covers_the_wamv_table(self):
        """1.2 x (k_v1 t_d + 80) >= k_wamv t_d + 80 for every cell: the env's runtime cap (table v1) never cuts the line."""
        w, env = A.load_train_table("wamv")["k_extreme"], A.referee.load_table()["k_extreme"]
        for suite, row in w.items():
            for dose, value in row.items():
                self.assertLessEqual(value, 1.2 * env[suite][dose] + 1e-9, (suite, dose))


class Preflight(unittest.TestCase):
    def test_converted_numbers(self):
        small, big = H.preflight(TASK, "blueboat", SMALL), H.preflight(TASK, "wamv", BIG)
        sa, sb = small["a11"]["switches"], big["a11"]["switches"]
        self.assertEqual({k: sb[k] for k in sb if sb[k] != sa[k]},
                         {"obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax", "kext_table": "wamv",
                          "vessel_scale": "on"})
        vs = big["a11"]["a11_vessel_scale"]
        self.assertEqual((vs["k_standard"], vs["dwell_s"]), (1.5, 80.0))
        route = (big["a11"]["gamma_vnext"]["max_deadline_s"] - 80.0) / 2.0                       # the referee's longest route
        t_small, t_big = 1.5 * route / S / U_BLUE + 80.0, 1.5 * route / U_WAMV + 80.0
        self.assertAlmostEqual(vs["t_std_ref_s"], t_small, places=9)
        self.assertAlmostEqual(vs["t_std_s"], t_big, places=9)
        self.assertAlmostEqual(vs["t_std_ref_s"], 87.386377, places=5)
        self.assertAlmostEqual(vs["t_std_s"], 123.930763, places=5)
        self.assertAlmostEqual(vs["step_ratio"], 1.418193174736388, places=12)             # not 5.95: 80 s hold on both
        self.assertEqual(vs["lambda"]["yaml"], 0.95)
        self.assertAlmostEqual(vs["lambda"]["value"], 0.9647438720685608, places=12)
        self.assertEqual((vs["rollouts"]["yaml"], vs["rollouts"]["value"]), (32, 45))
        for plan, want in ((small, (32, 1000, 32000, 640, 1600)), (big, (45, 1000, 45000, 900, 2250))):
            self.assertEqual((plan["rollouts"], plan["iterations"], plan["budget_timesteps"], plan["checkpoint_every"],
                              plan["g44"]["warmup_timesteps"]), want)
            over = {o["path"]: o["value"] for o in plan["agent"]["overrides"]}
            self.assertEqual((over["trainer.timesteps"], over["agent.experiment.checkpoint_interval"]), (want[2], want[3]))
        g, gs = big["a11"]["gamma_vnext"], small["a11"]["gamma_vnext"]
        self.assertEqual((gs["N"], gs["gamma"]), (1060.9965946339878, 0.9997897070651649))       # the formal small plan
        self.assertEqual((g["N_ref"], g["gamma_ref"], g["max_deadline_ref_s"]), (gs["N"], gs["gamma"], gs["max_deadline_s"]))
        self.assertAlmostEqual(g["N"], 1504.6981289284718, places=8)
        self.assertAlmostEqual(g["gamma"], 0.8 ** (1.0 / g["N"]), places=15)
        self.assertAlmostEqual(g["gamma"], 0.9998517131097701, places=14)
        self.assertEqual((g["kext_table_name"], g["kext_table_sha256"]), ("v1", V1_SHA))
        self.assertEqual((big["g77s6"]["gamma"], big["g46"]["gamma"]), (g["gamma"], g["gamma"]))
        rec = big["a11"]["a11_train_kext_table"]
        self.assertEqual((rec["sha256"], rec["clock_table_sha256"], rec["gamma_table_sha256"], rec["arrive_table_sha256"]),
                         (WAMV_SHA, WAMV_SHA, V1_SHA, ARRIVE_SHA))

    def test_guard_expects_the_converted_lambda(self):
        big, small = H.preflight(TASK, "wamv", BIG), H.preflight(TASK, "blueboat", SMALL)
        lam = big["a11"]["a11_vessel_scale"]["lambda"]["value"]

        def problems(plan, value):
            g = plan["g77s6"]["gamma"]
            return T.G77S6.Guard(plan["g77s6"], plan, {}).problems(
                {"agent_discount_factor": g, "g46_gamma": g, "penalty_terms_gamma": g, "agent_lambda": value})
        self.assertEqual((problems(big, lam), len(problems(big, 0.95))), ([], 1))
        self.assertEqual((problems(small, 0.95), len(problems(small, lam))), ([], 1))
        self.assertNotIn("lambda_run", small["g77s6"])

    def test_blueboat_plan_unchanged_with_the_switch_on(self):
        off, on = (H.preflight(TASK, "blueboat", SMALL + x) for x in ([], ["--a11-vessel-scale", "on"]))
        for key in ("agent", "rollouts", "iterations", "g77s6", "g46", "g44", "mixture"):
            self.assertEqual(off[key], on[key], key)
        self.assertEqual(off["a11"]["gamma_vnext"], on["a11"]["gamma_vnext"])
        self.assertIsNone(off["a11"]["a11_vessel_scale"])
        self.assertNotIn("a11_train_kext_table", off["a11"])

    def test_refusals(self):
        for args, vessel, task, why in (
                (BIG, "blueboat", TASK, "kext_table=wamv is the wamv table"),
                (BIG[:-1] + ["32000"], "wamv", TASK, "vessel_scale rollouts"),
                (ARGS + OBS + NEW[:2] + ["--budget-timesteps", "32000"], "wamv", TASK, "needs --a11-vessel-scale on"),
                (["--a11-kext-table", "wamv", "--budget-timesteps", "32000"], "wamv", TASK, "tiers5"),
                (["--a11-rw-terminal", "tiers5"] + NEW, "wamv", "journal:reach",
                 "kext_table=wamv is defined for station_keeping only"),
                (["--a11-rw-terminal", "tiers5", "--a11-vessel-scale", "on"], "wamv", "journal:docking",
                 "vessel_scale=on off the BlueBoat is defined for station_keeping only")):
            with self.assertRaises(T.TrainingRefusal) as e:
                H.preflight(task, vessel, args)
            self.assertIn(why, str(e.exception))
        with self.assertRaises(A.A11Error) as e:                                            # the env refuses it too
            make_env(BLUE, ENV_WAMV, 1)
        self.assertIn("kext_table=wamv is the wamv table", str(e.exception))


class FiftyPointLine(unittest.TestCase):
    """rw_route max: 65 / 60 / 50 at T_direct / T_std / the tight line, then a fall to 10 halfway to T_ext."""

    def value(self, a, lines, comps, t):
        a.lines[0], a.line_components[0] = lines, comps
        a.standard[0], a.extreme[0] = lines["standard_time_s"], lines["extreme_time_s"]
        a.direct[0] = lines["route_length_m"] / a.top_speed
        a.settled_success[0], a.settled_tts[0] = True, t
        return a.settled(0, "late", 35.0)[1]

    def test_every_cell(self):
        env = make_env(WAMV, ENV_WAMV, 1)
        env.reset()
        a, frozen = env._a11, float(env._jlayouts[0].deadline_s)
        self.assertEqual((a.table["_sha256"], a.arrive_table["_sha256"]), (WAMV_SHA, ARRIVE_SHA))
        capped = below = 0
        for suite, row in a.table["k_extreme"].items():
            for dose in row:
                comps = [] if suite == "calm" else [(suite, int(dose))]
                lines = A.episode_lines(KEY, WAMV, frozen, comps, a.table, uncapped=True)
                t_std, t_ext = lines["standard_time_s"], lines["extreme_time_s"]
                direct = lines["route_length_m"] / a.top_speed + 80.0
                f = lambda t: self.value(a, lines, comps, t)  # noqa: E731
                k50 = A.referee.k_extreme(comps, task=KEY, table=a.arrive_table)[0]
                want = 80.0 + k50 * lines["route_length_m"] / U_WAMV
                line = a.v2_line(0) if f(t_std) else None
                self.assertAlmostEqual(line, want, delta=1e-4)
                self.assertAlmostEqual(f(direct), 65.0, places=9)
                self.assertAlmostEqual(f(t_std), 60.0, places=9)
                self.assertAlmostEqual(f(line), 50.0, places=9)
                if k50 >= lines["k_extreme"] - 1e-12:                    # capped: no segment after the 50-point line
                    capped += 1
                    self.assertEqual(line, t_ext)
                    self.assertEqual((f(t_ext), f(t_ext + 9e-10)), (50.0, 50.0))       # the judge's tolerance: still 50
                else:
                    below += 1
                    self.assertLess(line, t_ext)
                    self.assertAlmostEqual(f(line + 0.25 * (t_ext - line)), 30.0, places=6)
                    self.assertAlmostEqual(f(t_ext), 10.0, places=9)
        self.assertGreater(capped, 0)
        self.assertGreater(below, 0)
        print("\n  50-point line cells: %d at the extreme line, %d below it" % (capped, below))

    def test_blueboat_keeps_the_tight_table(self):
        env = make_env(BLUE, ENV, 1)
        env.reset()
        a = env._a11
        self.assertIsNone(a.arrive_table)
        self.assertEqual((a.table["_sha256"], R.kext_v2_table()["k_extreme"]["calm"]["0"]), (V1_SHA, 1.6))
        self.assertEqual(a.v2_line(0), R.v2_line_s(KEY, a.lines[0], a.line_components[0], 80.0))


class Env(unittest.TestCase):
    def test_blueboat_trace_identical_with_the_switch_on(self):
        off, on = (digest_run(BLUE, dict(ENV, **x), 4, 6600) for x in ({}, {"vessel_scale": "on"}))
        self.assertEqual(off, on)
        self.assertGreater(off[1], 0)

    def test_wamv_episodes_through_the_trainer(self):
        """hold on time / hold late / stay / leave the window on the WAM-V: codes, tiers, lines, divisors, terminal."""
        switches = dict(SWITCHES, route_starts="off")                                    # scripted from the formal start
        args = cli(switches) + ["--mixture-mode", "d1_d2"] + OBS + NEW + ["--budget-timesteps", "45000"]
        plans = [SK.plan_hold(0.8), SK.plan_hold(1.1), H.plan_stay(), SK.plan_hold(0.8, leave_after=30.0)]
        pipe = H.Pipeline(TASK, "wamv", args, build(WAMV, len(plans)), plans, SK.info)
        try:
            a = pipe.env._a11
            self.assertEqual((a.table["_sha256"], a.speed_div, a.yaw_div),
                             (WAMV_SHA, a.top_speed, TM.vessel_constants(WAMV)["r_max_rps"]))
            _, flags, out = pipe.run_first_episodes(max_steps=4000)
            summary = pipe.installed.summary()
        finally:
            pipe.close()
        self.assertEqual([o["tier"] for o in out], ["on_time", "late", "safe_failure", "safe_failure"])
        self.assertEqual([o["code"] for o in out], [1, 1, 3, 3])
        for o in out[:2]:
            want = R.arrival_new(o["time_to_success_s"], o["arrival_direct_s"], o["standard_time_s"], o["v2_line_s"],
                                 o["extreme_time_s"])
            self.assertAlmostEqual(o["value"], want, places=9)
            self.assertAlmostEqual(o["hold_paid"], 15.0, delta=0.02)                     # 0.25 / s x the 60 s window
        self.assertEqual([o["value"] for o in out[2:]], [-15.0, -15.0])
        self.assertAlmostEqual(out[3]["hold_paid"], 0.0, places=6)
        self.assertTrue(summary["consistent"], summary["problems"])
        print("\n  WAM-V: %s" % [(o["tier"], round(o["value"], 3), round(o["standard_time_s"], 2),
                                  round(o["v2_line_s"], 2), round(o["extreme_time_s"], 2)) for o in out])

    def test_wamv_route_starts_run(self):
        digest = digest_run(WAMV, ENV_WAMV, 4, 6600)
        self.assertGreater(digest[1], 0)


class Evaluation(unittest.TestCase):
    def test_policy_io_and_certificate(self):
        import a11_eval_launch as L
        import a11_eval_policy_io as M
        import cert_v3
        io = M.policy_io_of_plan(H.preflight(TASK, "wamv", BIG)["a11"])
        self.assertEqual((io["kext_table"], io["obs_speed_norm"], io["obs_yawrate_norm"], io["obs_sk_timer"]),
                         ("wamv", "vessel_top", "vessel_rmax", "on"))
        self.assertEqual(M.stamp(io)["kext_table"], "wamv")
        self.assertNotIn("kext_table", M.stamp(M.policy_io_of_plan(H.preflight(TASK, "blueboat", SMALL)["a11"])))
        self.assertIn("kext_table", M.RUN_IO_KEYS)
        self.assertEqual(M.KEXT_TABLE_SHA256_EVAL, {"v1": V1_SHA, "wamv": WAMV_SHA})
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["vessel_scale"], "off")
        self.assertEqual(L.OPTIONAL_FLAGS["--a11-kext-table"], "v1")
        for bad in (dict(kext_table="wamv"), dict(obs_clock="on", kext_table="bing")):
            with self.assertRaises(M.A11EvalError):
                M.policy_io(**bad)
        header = {"resolved_config": {"a11_eval_policy_io": M.stamp(io)}}
        self.assertEqual(cert_v3.referee_vnext_table(header)["_sha256"], WAMV_SHA)
        self.assertEqual(cert_v3.referee_vnext_table({})["_sha256"], V1_SHA)

    def test_smoke_checker(self):
        import check_mix_d2_smoke as CK
        ref, why = CK.reference(KEY, WAMV, a11_kext="wamv")
        self.assertIsNone(why)
        self.assertEqual((ref["a11_table_sha256"], ref["table_sha256"], ref["u_top"], ref["dwell"]),
                         (WAMV_SHA, V1_SHA, U_WAMV, 80.0))
        for task, vessel, name in ((KEY, BLUE, "wamv"), (KEY, WAMV, "v1"), ("scatter", WAMV, "wamv"), (KEY, WAMV, "bing")):
            self.assertIsNone(CK.reference(task, vessel, a11_kext=name)[0], (task, vessel, name))
        self.assertIsNone(CK.reference(KEY, BLUE)[1])
        dt, frozen = 1.0 / 60.0, 2.0 * 50.0 + 80.0
        comps, v1 = [("current", 2)], A.referee.load_table()
        cap, rec = A.referee.runtime_deadline_s(task=KEY, vessel=WAMV, frozen_deadline_s=frozen, components=comps,
                                                table=v1, control_dt_s=dt)

        def row(table, offset):
            lines = A.episode_lines(KEY, WAMV, frozen, comps, table, uncapped=True)
            end = A.extreme_deadline(lines["extreme_time_s"], frozen, dt, uncapped=True)
            a11 = dict(lines, episode_deadline_s=end, a11_deadline_s=end - offset, extreme_uncapped=True)
            return end - offset, {"component": "current", "level": 2, "runtime_cap": dict(rec, components=["current_D2"]),
                                  "deadline": {"rule": "a11_tiers5", "clock_offset_s": offset, "route_starts": True,
                                               "a11_lines": a11,
                                               "twin_deadline_s": math.ceil((end - offset - 1e-9) / dt) * dt}}
        self.assertNotEqual(v1["k_extreme"]["current"]["2"], A.load_train_table("wamv")["k_extreme"]["current"]["2"])
        for offset in (0.0, 45.3):
            want, x = row(A.load_train_table("wamv"), offset)
            got, why = CK.expected_deadline(x, "a11_tiers5", dt, ref, route_starts=True, task=KEY)
            self.assertIsNone(why)
            self.assertAlmostEqual(got, want, delta=dt)
            self.assertIsNone(CK.expected_deadline(row(v1, offset)[1], "a11_tiers5", dt, ref, route_starts=True,
                                                   task=KEY)[0])                         # lines still on v1: refused


if __name__ == "__main__":
    unittest.main(verbosity=2)
