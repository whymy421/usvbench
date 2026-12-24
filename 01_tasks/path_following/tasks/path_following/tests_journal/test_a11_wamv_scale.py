"""WAM-V conversion of path following (owner 2026-12-21): kext_table wamv, vessel_scale, the line tolerance and the
rw_line numbers x / ÷ s. CPU: trainer preflight + the REAL PathFollowingEnv on its fixture with scripted motion.
Run: python -B tasks/path_following/tests_journal/test_a11_wamv_scale.py"""
from __future__ import annotations

import json
import math
import unittest

import numpy as np
import torch

import test_line_rule as L
from test_line_rule import A, DT, F, H, LR, WithRule

TASK, WAMV = L.TASK, "wamv_vrx_v2_opt1"
S, R = 4.47791504231185, 5.947538991119383             # hard-coded: length scale, run-time ratio on this route
TOL = 8.9558300846237
V1_SHA = "d696b50e82aa3324b0ec62ccde16e33e27d5c232416cf58ce6b25943c180cf36"
WAMV_SHA = "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5"
SMALL = {"per_m": 0.5, "off_rate": 0.2, "off_cap": 6.0, "back_in": 0.5, "back_out": 0.75, "back_max": 20.0,
         "start_off": 0.2}
BIG = {"per_m": 0.11165910815089088, "off_rate": 0.03362735415415211, "off_cap": 6.0, "back_in": 0.11165910815089088,
       "back_out": 0.16748866222633632, "back_max": 89.558300846237, "start_off": 0.2}
# the switches of the small boat's formal trainings D02-PF-BB-42M2 .. 44M2
FORMAL = ("--a11-obs-clock on --a11-gamma-rule vnext --a11-decision-hz 10 --a11-rw-scale old --a11-rw-terminal tiers5 "
          "--a11-rw-astern-event vnext --a11-rw-time-cost vnext --a11-rw-obstacle vnext --a11-rw-astern vnext "
          "--a11-rw-circle on --a11-rw-line on --a11-obs-line on --a11-line-params per_m=0.5,off_rate=0.2,off_cap=6,"
          "back_in=0.5,back_out=0.75,back_max=20,start_off=0.2").split()
NEW = ["--a11-kext-table", "wamv", "--a11-vessel-scale", "on"]
NORMS = ["--a11-obs-speed-norm", "vessel_top", "--a11-obs-yawrate-norm", "vessel_rmax"]


def plan(vessel, budget, *extra, args=FORMAL):
    return H.preflight(TASK, vessel, list(args) + ["--budget-timesteps", str(budget)] + list(extra))


def small():
    return plan("blueboat", 32000)


def big(*extra):
    return plan("wamv", 190000, *NEW, *extra)


def close(case, got, want):
    case.assertEqual(set(got), set(want))
    for k in want:
        case.assertAlmostEqual(got[k], want[k], delta=1e-9, msg=k)


def cfg_of(vessel, n=1, **kw):
    cfg = F.journal_cfg(vessel, num_envs=n, episodes=3)
    cfg.rw_terminal, cfg.rw_line, cfg.obs_line, cfg.obs_clock = "tiers5", "on", "on", "on"
    cfg.line_params = {k: str(v) for k, v in SMALL.items()}
    if vessel == WAMV:
        cfg.kext_table, cfg.vessel_scale = "wamv", "on"
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


class Plan(WithRule):
    def test_wamv_numbers(self):
        p = big()
        a = p["a11"]
        vs, g, line = a["a11_vessel_scale"], a["gamma_vnext"], a["a11_line_scale"]
        self.assertAlmostEqual(vs["step_ratio"], R, delta=1e-9)
        self.assertEqual((p["rollouts"], p["iterations"], p["budget_timesteps"]), (190, 1000, 190000))
        self.assertEqual((vs["rollouts"]["yaml"], vs["rollouts"]["value"], vs["lambda"]["yaml"]), (32, 190, 0.95))
        self.assertAlmostEqual(vs["lambda"]["value"], 0.9915931614614619, delta=1e-12)
        self.assertAlmostEqual(g["gamma"], 0.999971365740106, delta=1e-12)
        self.assertAlmostEqual(g["N"], 7792.775414844569, delta=1e-6)
        self.assertEqual((g["kext_table_name"], g["kext_table_sha256"]), ("v1", V1_SHA))
        self.assertEqual(a["a11_train_kext_table"]["sha256"], WAMV_SHA)
        close(self, line["small_boat"], SMALL)
        close(self, line["in_force"], BIG)
        self.assertAlmostEqual(line["tolerance_m"], TOL, delta=1e-9)
        np.testing.assert_allclose(line["start_offset_m"], [TOL, 2 * TOL], atol=1e-9)
        self.assertAlmostEqual(line["start_bounds_margin_m"], TOL, delta=1e-9)
        self.assertEqual({k: float(v) for k, v in a["line_params"].items()}, SMALL)        # the run sheet's own numbers

    def test_small_boat_unchanged(self):
        off, on = small(), plan("blueboat", 32000, "--a11-vessel-scale", "on")
        self.assertAlmostEqual(off["a11"]["gamma_vnext"]["N"], 1310.2823964112383, delta=1e-9)
        self.assertAlmostEqual(off["a11"]["gamma_vnext"]["gamma"], 0.99982971262369, delta=1e-14)
        self.assertEqual(off["a11"]["gamma_vnext"], on["a11"]["gamma_vnext"])
        self.assertEqual(off["agent"]["planned_config_sha256"], on["agent"]["planned_config_sha256"])
        self.assertEqual((off["rollouts"], on["rollouts"], on["iterations"]), (32, 32, 1000))
        for p in (off, on):
            self.assertNotIn("a11_line_scale", p["a11"])
            self.assertNotIn("obs_norms_not_applicable", p["a11"])
            self.assertNotIn("lambda_run", p["g77s6"])

    def test_motion_norms_are_dropped_for_the_wamv_only(self):
        a, b = big(), big(*NORMS)
        self.assertEqual(a["a11"]["switches"], b["a11"]["switches"])
        self.assertEqual(a["a11"]["obs_extra"], b["a11"]["obs_extra"])
        self.assertEqual(b["a11"]["obs_norms_not_applicable"]["asked"],
                         {"obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"})
        with self.assertRaises(Exception):
            plan("blueboat", 32000, *NORMS)

    def test_refusals(self):
        with self.assertRaises(Exception) as e:
            plan("blueboat", 32000, "--a11-kext-table", "wamv")
        self.assertIn("kext_table=wamv is the wamv table", str(e.exception))
        with self.assertRaises(Exception) as e:
            plan("wamv", 32000, *NEW[:2])
        self.assertIn("--a11-vessel-scale on", str(e.exception))
        with self.assertRaises(Exception) as e:
            plan("wamv", 32000, *NEW)
        self.assertIn("vessel_scale rollouts", str(e.exception))
        twice = [x.replace("per_m=0.5", "per_m=0.112").replace("back_max=20", "back_max=89.6") for x in FORMAL]
        with self.assertRaises(Exception) as e:                          # already converted numbers: never converted twice
            plan("wamv", 190000, *NEW, args=twice)
        self.assertIn("give the small boat's 0.5", str(e.exception))

    def test_guard_expects_the_converted_lambda(self):
        import ppo_discount_g77s6 as G
        for p, good, bad in ((big(), 0.9915931614614619, 0.95), (small(), 0.95, 0.9915931614614619)):
            blk = p["g77s6"]
            snap = {k: blk["gamma"] for k in ("agent_discount_factor", "g46_gamma", "penalty_terms_gamma")}
            self.assertEqual(G.Guard(blk, p, {}).problems(dict(snap, agent_lambda=good)), [])
            self.assertEqual(len(G.Guard(blk, p, {}).problems(dict(snap, agent_lambda=bad))), 1)


class Referee(WithRule):
    def test_tolerance(self):
        self.assertEqual(LR.tolerance_m("blueboat_v2"), 2.0)
        self.assertAlmostEqual(LR.tolerance_m(WAMV), TOL, delta=1e-9)
        for other in ("wamv_v2", "heron", "warpauv"):
            with self.assertRaises(ValueError):
                LR.tolerance_m(other)

    def test_scaled_track_same_verdict(self):
        """The same track x s has the same share and verdict; the BlueBoat's 2 m would fail the WAM-V one."""
        route, rng = np.array(L.ROUTE), np.random.default_rng(3)
        verdicts = set()
        for amp in (0.5, 1.5, 1.95, 2.05, 2.5, 5.0):
            pts = np.array(L.zigzag([tuple(p) for p in route], amp))
            xy = [pts[0]]
            for a, b in zip(pts[:-1], pts[1:]):
                n = int(np.linalg.norm(b - a) / 0.05) + 1
                xy += [a + (b - a) * k / n for k in range(1, n + 1)]
            xy = np.array(xy) + rng.normal(0, 1e-3, (len(xy), 2))
            t = DT * np.arange(len(xy))
            a = LR.judge_track(xy, t, route, 2.0)
            b = LR.judge_track(xy * S, t * R, route * S, 2.0 * S, vehicle=WAMV)
            self.assertEqual((a["gates"], a["record"]["line_ok"]), (b["gates"], b["record"]["line_ok"]))
            self.assertAlmostEqual(a["record"]["on_line_share"], b["record"]["on_line_share"], places=6)
            self.assertAlmostEqual(0.5 * a["record"]["weighted_new_m"], BIG["per_m"] * b["record"]["weighted_new_m"],
                                   places=6)
            self.assertAlmostEqual(0.2 * a["record"]["off_line_time_s"],
                                   BIG["off_rate"] * b["record"]["off_line_time_s"], places=6)
            verdicts.add(a["record"]["line_ok"])
        self.assertEqual(verdicts, {True, False})

    def test_certificate_carries_the_tolerance(self):
        """PID / MPPI style run (no A11): 5 m beside the line fails the BlueBoat, passes the WAM-V; the certificate says why."""
        for vessel, tol, ok in (("blueboat_v2", 2.0, False), (WAMV, TOL, True)):
            env = F.make_env(F.journal_cfg(vessel, num_envs=1, episodes=1))
            self.assertAlmostEqual(env._journal_oracle.line.tol, tol, delta=1e-9)

            def inf(e, i):
                lay = e._journal_layouts[i]
                return {"route": [tuple(float(v) for v in q) for q in F.jpf.route_of(lay)], "d": float(lay.deadline_s)}
            H.Script(env, [H.plan_path(lambda q: L.zigzag(q["route"], 5.0), lambda q, ln: ln / (0.4 * q["d"]))], inf)
            env.reset()
            for _ in range(60000):
                _, _, te, tr, _ = env.step(torch.zeros(1, 2))
                if bool((te | tr)[0]):
                    break
            got = env.journal_episode_results[0].evaluator_fields()
            self.assertAlmostEqual(got["path_line_rule"]["tolerance_m"], tol, delta=1e-9)
            self.assertEqual((got["episode_success"], got["path_line_rule"]["line_ok"]), (ok, ok), vessel)


class Env(WithRule):
    def test_numbers_in_force(self):
        for vessel, tol, want, start in (("blueboat_v2", 2.0, SMALL, (2.0, 4.0)), (WAMV, TOL, BIG, (TOL, 2 * TOL))):
            a11 = F.make_env(cfg_of(vessel))._a11
            close(self, a11.line_params, want)
            self.assertEqual(a11.line_params_small, SMALL)
            self.assertAlmostEqual(a11.line.tol, tol, delta=1e-9)
            self.assertAlmostEqual(a11.line.back_max, want["back_max"], delta=1e-9)
            np.testing.assert_allclose(a11.start_offset_m, start, atol=1e-9)
            self.assertAlmostEqual(a11.start_margin_m, start[0], delta=1e-9)
            self.assertEqual(a11.table["_sha256"], WAMV_SHA if vessel == WAMV else V1_SHA)
            json.dumps(a11.summary(), default=str)
        with self.assertRaises(Exception):                               # rw_line on the WAM-V needs the conversion
            F.make_env(cfg_of(WAMV, vessel_scale="off"))

    def test_offline_starts(self):
        env = F.make_env(cfg_of(WAMV))
        a11, n = env._a11, 0
        for e in range(400):
            lay = F.jpf.journal_layout(WAMV, env._journal_tier, 42, 0, e)
            r = np.asarray(F.jpf.route_of(lay), float)
            s, h, b = [list(map(float, lay.start))], [0.0], [list(map(float, lay.bounds_m))]
            if a11.training_starts([0], [e], [r], s, h, b)[0]:
                d = (r[1] - r[0]) / np.linalg.norm(r[1] - r[0])
                w = np.asarray(s[0]) - r[0]
                self.assertTrue(TOL - 1e-9 <= abs(d[0] * w[1] - d[1] * w[0]) <= 2 * TOL + 1e-9)
                x0, x1, y0, y1 = b[0]
                self.assertTrue(x0 + TOL <= s[0][0] <= x1 - TOL and y0 + TOL <= s[0][1] <= y1 - TOL)
                n += 1
        self.assertTrue(0.12 < n / 400 < 0.28, n)
        print("\n  WAM-V off-line starts %d of 400, no room %d" % (n, a11.line_counts["offline_start_no_room"]))

    def test_out_and_back_pays_like_the_small_boat(self):
        """1.5 tolerances beyond the band and back, lengths x s and times x R: the same points on both vessels."""
        got = {}
        for vessel, s, r in (("blueboat_v2", 1.0, 1.0), (WAMV, S, R)):
            env = F.make_env(cfg_of(vessel, line_params=dict({k: str(v) for k, v in SMALL.items()}, start_off="0")))

            def go(t, inf, s=s, r=r):
                (ax, ay), (bx, by) = inf["route"][0], inf["route"][1]
                ll = math.hypot(bx - ax, by - ay)
                ux, uy = (bx - ax) / ll, (by - ay) / ll
                e = s * (min(t / r, 5.0) if t < 8 * r else max(0.0, 13.0 - t / r))
                return ax + ux * 5 * s - uy * e, ay + uy * 5 * s + ux * e, math.atan2(uy, ux), 0.0, 0.0

            def inf(e, i):
                return {"route": [tuple(float(v) for v in q) for q in F.jpf.route_of(e._journal_layouts[i])]}
            H.Script(env, [go], inf)
            env.reset()
            for _ in range(int(14.0 * r / DT)):
                obs = env.step(torch.zeros(1, 2))[0]["policy"]
            self.assertEqual(obs.shape[1], 48)
            t = env._a11.ep_terms
            got[vessel] = (float(t["offline"][0]), float(t["progress"][0]))
        print("\n  off-line charge / pay: %s" % got)
        np.testing.assert_allclose(got[WAMV], got["blueboat_v2"], atol=0.01)
        self.assertGreater(got[WAMV][0], 2.0)


class EnvMatchesPlan(WithRule):
    def test_installed_checks_the_conversion(self):
        """The trainer's own order (configure -> env -> install) for the WAM-V; a wrong plan number is refused."""
        def build(blk):
            cfg = F.journal_cfg(WAMV, num_envs=1, episodes=1)
            H.A11T.configure(cfg, blk)
            return F.make_env(cfg)
        args = FORMAL + ["--budget-timesteps", "190000"] + NEW + NORMS
        pipe = H.Pipeline(TASK, "wamv", args, build, [H.plan_stay()])
        try:
            self.assertEqual(pipe.base_width, 43)
            close(self, pipe.env._a11.line_params, pipe.blk["a11_line_scale"]["in_force"])
        finally:
            pipe.close()
        original = H.A11T.line_scale_block
        H.A11T.line_scale_block = lambda *a: dict(original(*a), tolerance_m=2.0)
        try:
            with self.assertRaises(H.A11T.A11TrainerError):
                H.Pipeline(TASK, "wamv", args, build, [H.plan_stay()])
        finally:
            H.A11T.line_scale_block = original


class Launcher(unittest.TestCase):
    def test_norms_dropped_and_table_passed(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            for vessel, ok in (("wamv", True), ("blueboat", False)):
                argv = L.FLAGS + NORMS + ["--a11-script", str(L.E.EVALUATOR), "--task", TASK, "--vessel", vessel,
                                          "--checkpoint", "x.pt", "--out", str(Path(tmp) / "never.json")]
                if not ok:
                    with self.assertRaises(L.E.L.LaunchError):
                        L.E.L.prepare(argv)
                    continue
                io = L.E.L.prepare(argv + ["--a11-kext-table", "wamv"])[0]
                self.assertEqual((io["kext_table"], io["obs_speed_norm"], io["obs_yawrate_norm"]),
                                 ("wamv", "fixed2", "fixed"))


class CapCoverage(unittest.TestCase):
    def test_every_wamv_cell_within_the_env_margin(self):
        """The env's runtime cap (max(frozen, 1.2 x k_v1 x t_d)) never cuts a WAM-V A11 line."""
        def cells(t):
            out = {(c, d): float(v) for c, col in t["k_extreme"].items() for d, v in col.items()}
            out.update({("named", n): float(v) for n, v in t.get("k_extreme_named_combinations", {}).items()})
            return out
        a, b = cells(A.referee.load_table()), cells(A.load_train_table("wamv"))
        self.assertEqual(set(b) - set(a), set())
        self.assertEqual([(c, b[c], a[c]) for c in sorted(b, key=str) if b[c] > 1.2 * a[c] + 1e-12], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
