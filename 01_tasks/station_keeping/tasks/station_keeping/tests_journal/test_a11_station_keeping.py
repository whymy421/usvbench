"""A11 stage 3 wiring part 2: station keeping (tasks/station_keeping/a11_station_keeping.py), CPU tests.

The REAL StationKeepingEnv on its CPU fixture (station_journal_fixtures; scripted motion = plumbing, not physics), the
REAL preflight and trainer pieces in run_training's order (scripts/a11_family_test_support.py). Every return of the
tier tests is recomputed FROM THE REWARDS THE SKRL-LIKE RECORDER RECEIVES (= what PPO is fed).

Run: python -B tasks/station_keeping/tests_journal/test_a11_station_keeping.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
import torch  # noqa: E402

torch.set_num_threads(1)
import station_journal_fixtures as F  # noqa: E402

F.install_isaaclab_stubs()
import a11_family_test_support as H  # noqa: E402

A = F.ns("_shared.ppo_vnext_a11")
TM = F.ns("_shared.ppo_vnext_a11_terms")
DT = H.CONTROL_DT
TASK = "journal:station_keeping"
SK_CAPS = {"time": 2.0, "obstacle": 2.0, "astern": 2.0, "circle": 1.0, "sk_window": 2.0}
FULL_SK = H.FULL_BASE + H.NEW_TERMS + ["--a11-obs-sk-timer", "on", "--a11-rw-sk-window", "on"]


def _set_referee(cfg, referee):
    """The referee is chosen after the cfg was built (v1 episode cap): re-derive the episode cap the way
    journal_runtime_cfg_v2.__post_init__ does under that referee (todo D01, 2026-11-27: the v-next cap now includes the
    1.2 runtime margin, so the v1 cap no longer covers a station-keeping episode's v-next runtime cap)."""
    cfg.referee_version = referee
    cfg.episode_length_s = F.ns("_shared.journal_runtime_cfg_v2").episode_cap_s(cfg, cfg.journal_plan)


def make_env(attrs, n, referee=None):
    cfg = F.journal_cfg("blueboat_v2", num_envs=n)
    for key, value in attrs.items():
        setattr(cfg, key, value)
    if referee is not None:
        _set_referee(cfg, referee)
    return F.make_env(cfg)


def build(n, referee=None):
    def f(blk):
        cfg = F.journal_cfg("blueboat_v2", num_envs=n)
        H.A11T.configure(cfg, blk)
        if referee is not None:
            _set_referee(cfg, referee)
        return F.make_env(cfg)
    return f


def info(env, i):
    station = [float(v) for v in env._jstation[i]]
    lines = env._a11.lines[i] if env._a11 is not None and env._a11.lines[i] is not None else A.episode_lines(
        "station_keeping", "blueboat_v2", float(env._jlayouts[i].deadline_s), [], A.referee.load_table())
    return {"station": station, "radius": float(env._jradius[i]), "lines": lines}


def approach_time(inf, fraction):
    """The entry time a = fraction x (T_std - 80) (on time iff a + 80 <= T_std)."""
    return fraction * (inf["lines"]["standard_time_s"] - 80.0)


def plan_hold(fraction, offset_frac=0.0, leave_after=None, back_after=None):
    """Straight to the station, entering the circle at ``fraction`` x (T_std - 80); hold at ``offset_frac`` x R from
    the centre (sideways); ``leave_after``: s after the entry, move 2 R out (left the circle), back to the hold point
    ``back_after`` s after the entry (None: stays out)."""
    def f(t, inf):
        s, c, r = inf["start"], inf["station"], inf["radius"]
        d0 = math.hypot(c[0] - s[0], c[1] - s[1])
        ux, uy = (c[0] - s[0]) / d0, (c[1] - s[1]) / d0
        a = approach_time(inf, fraction)
        v = (d0 - r) / a
        hold = (c[0] - uy * offset_frac * r, c[1] + ux * offset_frac * r)
        yaw = math.atan2(uy, ux)
        if leave_after is not None and t >= a + leave_after and (back_after is None or t < a + back_after):
            return c[0] - uy * 2.0 * r, c[1] + ux * 2.0 * r, yaw, 0.0, 0.0
        if back_after is not None and t >= a + back_after:
            return hold[0], hold[1], yaw, 0.0, 0.0
        dist = v * t
        if dist < d0 - r:
            return s[0] + ux * dist, s[1] + uy * dist, yaw, ux * v, uy * v
        # inside: slide from the entry point to the hold point in 1 s, then stay
        entry = (s[0] + ux * (d0 - r), s[1] + uy * (d0 - r))
        k = min(1.0, (t - a) / 1.0)
        return entry[0] + k * (hold[0] - entry[0]), entry[1] + k * (hold[1] - entry[1]), yaw, 0.0, 0.0
    return f


def plan_approach_then_out(fraction_of_gap, seconds=20.0):
    def f(t, inf):
        s, c, r = inf["start"], inf["station"], inf["radius"]
        d0 = math.hypot(c[0] - s[0], c[1] - s[1])
        ux, uy = (c[0] - s[0]) / d0, (c[1] - s[1]) / d0
        stop = fraction_of_gap * (d0 - r)
        v = stop / seconds
        yaw = math.atan2(uy, ux)
        if t > seconds + DT:
            x, y = s[0] + ux * stop, s[1] + uy * stop
            return x - uy * 400.0, y + ux * 400.0, yaw, 0.0, 0.0
        return s[0] + ux * v * t, s[1] + uy * v * t, yaw, ux * v, uy * v
    return f


OUT = lambda inf: 400.0     # noqa: E731  (far outside every station-keeping layout box)


# ------------------------------------------------------------------ switch table / preflight
class Preflight(unittest.TestCase):
    def test_carried_and_refused(self):
        plan = H.preflight(TASK, "wamv", ["--a11-gamma-rule", "vnext", "--a11-decision-hz", "10",
                                          "--a11-budget-rule", "vnext"])
        blk = plan["a11"]
        self.assertEqual(plan["budget_timesteps"], blk["budget"]["rule"]["ppo_steps_per_env"])
        self.assertIsNone(blk["obs_dim"])                      # read from the env at install
        print("\n  B06 settings on WAM-V station keeping: gamma %.7f (N = %.0f), budget %d PPO steps = %.0f s per env"
              % (blk["gamma_vnext"]["gamma"], blk["gamma_vnext"]["N"], plan["budget_timesteps"],
                 blk["budget"]["simulated_s_per_env"]))
        ok = H.preflight(TASK, "blueboat", FULL_SK + ["--a11-mixture-exceptions", "calm"])["a11"]
        self.assertEqual(ok["obs_extra"], 3)
        for extra in (["--a11-rw-sk-window", "on"],                               # needs tiers5 (answer 8)
                      ["--a11-rw-terminal", "tiers5", "--a11-rw-offline", "on"],  # line tasks only
                      ["--a11-rw-terminal", "tiers5", "--a11-rw-dock-entry", "on"]):
            with self.assertRaises(H.T.TrainingRefusal, msg=str(extra)):
                H.preflight(TASK, "blueboat", extra)
        with self.assertRaises(H.T.TrainingRefusal):
            H.preflight(TASK, "wamv", ["--a11-mixture-exceptions", "calm"])           # no WAM-V exception


# ------------------------------------------------------------------ five tiers from the trainer's actual reward
class FiveTiers(unittest.TestCase):
    """Spec 13 items 2, 3, 7 with EVERY station-keeping reward switch on (tiers5 + progress + claw-back + time +
    obstacle + astern + circle + window, gamma vnext, 10 Hz, 1/50)."""

    def test_tiers_inside_spec_intervals_and_ordered(self):
        plans = [plan_hold(0.6), plan_hold(1.3), H.plan_stay(), plan_hold(0.6, leave_after=30.0),
                 H.plan_astern(5.0), H.plan_spin(1.0), H.plan_out_at(30, OUT), plan_approach_then_out(0.99)]
        expected = [("on_time", "on_time"), ("late", "late"), ("stay", "safe_failure"),
                    ("left in window", "safe_failure"), ("astern 5 s", "abnormal_timeout"),
                    ("spin", "abnormal_timeout"), ("out @30", "dangerous"), ("99% then out", "dangerous")]
        pipe = H.Pipeline(TASK, "blueboat", FULL_SK, build(len(plans)), plans, info)
        try:
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=4000)
            table = H.tier_rows(self, pipe, rewards, flags, outcome, expected, SK_CAPS)
            summary = pipe.installed.summary()
        finally:
            pipe.close()
        H.print_table("station keeping, BlueBoat, every reward switch on (10 Hz, 1/50, gamma vnext)", table)
        returns = {row[0]: row[4] for row in table}
        for row in table:
            self.assertTrue(row[5], row)
        self.assertTrue(returns["on_time"] > returns["late"] > max(returns["stay"], returns["left in window"])
                        > max(returns["astern 5 s"], returns["spin"]) > max(returns["out @30"],
                                                                           returns["99% then out"]))
        self.assertEqual(outcome[0]["code"], 1)                  # settled at a + 80 (rule 1.2)
        self.assertEqual(outcome[3]["code"], 3)                  # left the circle in the window
        self.assertAlmostEqual(outcome[0]["time_to_success_s"] - 80.0,
                               approach_time({"lines": outcome[0]}, 0.6), delta=2.0 * DT)
        # with the claw-back the progress sum is the potential's discount drift (gamma_tick - 1) Phi; in the 80 s
        # hold Phi = 20 every tick, so the drift is a few points (reported; the discounted drift is >= -20 (1 - 0.8))
        self.assertGreater(outcome[0]["stage3_terms_raw"]["progress"], -5.0)
        self.assertLess(returns["99% then out"], -48.0)          # claw-back: no progress kept
        self.assertTrue(summary["consistent"], summary["problems"])
        # counted over every episode of the run (rows keep running new episodes until the last row's first ends)
        self.assertGreaterEqual(summary["env"]["station_keeping"]["ended_success"], 2)
        self.assertGreaterEqual(summary["env"]["station_keeping"]["ended_window_exit"], 1)


class TenVersusSixty(unittest.TestCase):
    def test_same_trajectory_returns(self):
        plans = [plan_hold(0.6), H.plan_out_at(61, OUT), H.plan_astern(5.0)]
        out = {}
        for hz, budget in (("10", "16000"), ("60", "96000")):
            args = ["--a11-rw-terminal", "tiers5", "--a11-gamma-rule", "vnext", "--a11-decision-hz", hz,
                    "--a11-rw-scale", "vnext", "--budget-timesteps", budget, "--a11-rw-sk-window", "on"] + H.NEW_TERMS
            pipe = H.Pipeline(TASK, "blueboat", args, build(len(plans)), plans, info)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=40000)
                out[hz] = ([H.discounted(r, pipe.gamma) / pipe.scale() for r in rewards],
                           [o["tier"] for o in outcome], [len(r) for r in rewards], pipe.hold.summary())
            finally:
                pipe.close()
        r10, r60 = out["10"][0], out["60"][0]
        self.assertEqual(out["10"][1], out["60"][1])
        for a, b in zip(r10, r60):
            self.assertLessEqual(abs(a - b), 0.01 * max(abs(a), abs(b)), (a, b))
        print("\n  station keeping, 10 Hz vs 60 Hz returns (raw): %s vs %s; tiers %s; PPO steps %s vs %s"
              % (["%.4f" % v for v in r10], ["%.4f" % v for v in r60], out["10"][1], out["10"][2], out["60"][2]))


# ------------------------------------------------------------------ decomposition (subtract old, add new)
class Decomposition(unittest.TestCase):
    def run_pair(self, extra, plans, ticks, referee=None, allow_end=False):
        """Per control tick the env reward of tiers5 alone and of tiers5 + ``extra`` (same scripted motion); with
        ``allow_end`` the run stops at the first episode end (that tick included: the same tier in both arms)."""
        base = {"rw_terminal": "tiers5"}
        outs = []
        for attrs in (base, dict(base, **extra)):
            env = make_env(attrs, len(plans), referee)
            H.Script(env, plans, info)
            env.reset()
            rows = []
            for _ in range(ticks):
                _, r, te, tr, _ = env.step(torch.zeros(len(plans), 2))
                rows.append(r.double().clone())
                if bool((te | tr).any()):
                    if not allow_end:
                        raise AssertionError("an episode ended inside the decomposition window")
                    break
            outs.append((env, torch.stack(rows)))
        if outs[0][1].shape != outs[1][1].shape:
            raise AssertionError("the two arms ended at different ticks")
        return outs

    def test_progress_old_distance_term_out_phi_in(self):
        g = 0.9999
        (env0, r0), (env1, r1) = self.run_pair({"rw_progress_amp": "vnext", A.PROGRESS_GAMMA_FIELD: g},
                                               [plan_hold(0.6)], 900)
        a11 = env1._a11
        inf = dict(info(env1, 0), start=(float(env1._jlayouts[0].start[0]), float(env1._jlayouts[0].start[1])))
        s, c, rad = inf["start"], inf["station"], inf["radius"]
        d0 = math.hypot(c[0] - s[0], c[1] - s[1])
        f = plan_hold(0.6)
        scale = float(env1.cfg.reference_reward_distance_scale)
        phi_prev, entered, worst, jump = 0.0, False, 0.0, 0.0
        for k in range(900):
            x, y, *_ = f((k + 1) * 2 * F.DT, inf)
            d = math.hypot(c[0] - x, c[1] - y)
            entered = entered or d <= rad
            p = 1.0 if entered else min(1.0, max(0.0, 1.0 - (d - rad) / (d0 - rad)))
            want = (g * 20.0 * p - phi_prev) - (-d / scale)
            jump = max(jump, abs(20.0 * p - phi_prev))
            phi_prev = 20.0 * p
            worst = max(worst, abs(float(r1[k, 0] - r0[k, 0]) - want))
        self.assertLess(worst, 5e-5)
        self.assertTrue(bool(torch.isfinite(a11.first_entry[0])))
        v = (d0 - rad) / approach_time(inf, 0.6)
        self.assertLess(jump, 20.0 * v * DT / (d0 - rad) * 1.01)               # no jump at the entry (spec 3)
        print("\n  station keeping progress: worst |diff - (gamma Phi' - Phi + d / scale)| %.2e over 900 ticks; "
              "largest |dPhi| %.5f = %.3f x one tick of motion (no jump at the entry, p = 1 from there on)"
              % (worst, jump, jump / (20.0 * v * DT / (d0 - rad))))

    def test_window_charge(self):
        plans = [plan_hold(0.15, offset_frac=0.5)]
        (env0, r0), (env1, r1) = self.run_pair({"rw_sk_window": "on"}, plans, 12000, allow_end=True)
        outcome = env1._a11.last_outcome[0]
        self.assertEqual(outcome["code"], 1)
        a = float(outcome["time_to_success_s"]) - 80.0           # the row was reset after its end
        diff = (r1 - r0)[:, 0]
        charged = (diff.abs() > 1e-9).nonzero().flatten().tolist()
        self.assertTrue(charged)
        t_first, t_last = (charged[0] + 1) * DT, (charged[-1] + 1) * DT
        self.assertAlmostEqual(t_first - a, 20.0, delta=2 * DT)
        self.assertAlmostEqual(t_last - a, 80.0, delta=2 * DT)
        per = -2.0 * 0.25 * DT / 60.0                     # 2 x (0.5 R / R)^2 x dt / 60
        self.assertLess(float((diff[charged] - per).abs().max()), 2e-6)
        total = float(-diff.sum())
        self.assertAlmostEqual(total, 0.5, delta=0.01)
        print("\n  window charge: first at a + %.3f s, last at a + %.3f s, total %.4f (= 2 x 0.25 over 60 s)"
              % (t_first - a, t_last - a, total))

    def test_rule12_tracker_matches_the_vnext_twin(self):
        """Under the v-next referee the twin computes rule 1.2 itself: A11's settlement equals the twin's latched
        v-next verdict (success / exit time) on a straight hold and on a window exit."""
        plans = [plan_hold(0.4), plan_hold(0.4, leave_after=50.0), plan_hold(0.4, leave_after=10.0, back_after=15.0),
                 plan_hold(0.4, leave_after=10.0)]
        pipe = H.Pipeline(TASK, "blueboat", ["--a11-rw-terminal", "tiers5"], build(len(plans), referee="vnext"),
                          plans, info)
        try:
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=40000)
            twin = pipe.env._jtwin
            vn = {k: v.clone() for k, v in twin.c_vn.items()}
        finally:
            pipe.close()
        # leaving inside a..a+20 and coming back is allowed; still outside at a+20 is a failure (rule 1.2)
        self.assertEqual([o["code"] for o in outcome], [1, 3, 1, 3])
        for i, o in enumerate(outcome):
            self.assertEqual(bool(vn["success"][i]), o["code"] == 1, i)
            self.assertTrue(bool(vn["has_decided"][i]), i)
        self.assertAlmostEqual(float(vn["decided"][0]), outcome[0]["time_to_success_s"], places=9)
        print("\n  rule 1.2: A11 tracker codes %s = the v-next twin's verdicts %s (decided at %s s)"
              % ([o["code"] for o in outcome], [bool(v) for v in vn["success"].tolist()],
                 ["%.3f" % v for v in vn["decided"].tolist()]))


class Observation(unittest.TestCase):
    def test_timer_clock_and_divisors(self):
        old = make_env({}, 1)
        new = make_env({"obs_clock": "on", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top",
                        "obs_yawrate_norm": "vessel_rmax"}, 1)
        self.assertIsNone(old._a11)
        outs = []
        for env in (old, new):
            H.Script(env, [plan_hold(0.15)], info)
            env.reset()
            seq = []
            for _ in range(900):
                o, *_ = env.step(torch.zeros(1, 2))
                seq.append(o["policy"][0].clone())
            outs.append(seq)
        a = float(new._a11.first_entry[0])
        last_old, last_new = outs[0][-1], outs[1][-1]
        self.assertEqual(last_old.shape[0], 42)
        self.assertEqual(last_new.shape[0], 45)
        keep = [i for i in range(42) if i not in (3, 4, 5)]
        self.assertTrue(torch.equal(last_old[keep], last_new[keep]))
        t = 900 * DT
        self.assertAlmostEqual(float(last_new[44]), (t - a) / 80.0, places=5)
        before = int(a / DT) - 5
        self.assertEqual(float(outs[1][before][44]), -1.0)
        r_max = TM.vessel_constants("blueboat_v2")["r_max_rps"]
        self.assertEqual(new._a11.yaw_div, r_max)


class TimerReadsEstimate(unittest.TestCase):
    """总管 12-12: obs_sk_timer flips on the first tick the ESTIMATED position (est.position) is inside the circle, never
    on the true COM. Fixture: the D5 estimate is replaced per row - row 0 always estimated at the station centre (true
    boat still 10 m out), row 1 always estimated 400 m away (true boat enters and holds). True and estimated positions
    sit on opposite sides of the circle edge for the whole approach / hold."""

    def test_timer_uses_estimate_only(self):
        env = make_env({"obs_clock": "on", "obs_sk_timer": "on"}, 2)
        H.Script(env, [plan_hold(0.15), plan_hold(0.15)], info)
        orig = env.journal_estimates

        def shifted(true_com_xy_local, body_rates, rays):
            est = orig(true_com_xy_local, body_rates, rays)
            pos = est.position.clone()
            pos[0] = env._jstation[0].to(pos.dtype)
            pos[1] = env._jstation[1].to(pos.dtype) + 400.0
            return est._replace(position=pos) if hasattr(est, "_replace") else __import__("dataclasses").replace(
                est, position=pos)
        env.journal_estimates = shifted
        env.reset()
        seq, true_a = [], []
        for _ in range(900):
            o, *_ = env.step(torch.zeros(2, 2))
            seq.append(o["policy"][:, 44].clone())
            true_a.append(env._a11.first_entry.clone())
        # row 0: the estimate is inside from the first tick, the true COM is not (true a comes later)
        self.assertTrue(math.isnan(float(true_a[0][0])))
        self.assertGreaterEqual(float(seq[0][0]), 0.0)
        self.assertTrue(math.isfinite(float(true_a[-1][0])))
        a0 = float(env._a11.obs_first_entry[0])
        self.assertLess(a0, float(true_a[-1][0]))
        self.assertAlmostEqual(float(seq[-1][0]), (900 * DT - a0) / 80.0, places=5)
        # row 1: the true COM entered and holds, the estimate never did: the timer stays -1
        self.assertTrue(math.isfinite(float(true_a[-1][1])))
        self.assertTrue(all(float(v[1]) == -1.0 for v in seq))
        print("\n  obs_sk_timer from est.position: row 0 a_est %.3f s < true a %.3f s; row 1 true a %.3f s, timer -1"
              % (a0, float(true_a[-1][0]), float(true_a[-1][1])))


class FaceFlow(unittest.TestCase):
    """总管 12-11: already-holding starts (in_circle, clock offset > 0) with current / wind face the INCOMING flow
    (flow-to + pi) +- 30 deg; every other row keeps the heading draw_starts gave it; reproducible per seed."""

    SKM = F.ns("station_keeping.a11_station_keeping")

    def family(self, seed):
        from types import SimpleNamespace
        a = self.SKM.A11StationKeeping.__new__(self.SKM.A11StationKeeping)
        a.env = SimpleNamespace(cfg=SimpleNamespace(seed=seed))
        a.validating = False
        a.route_draws = {}
        return a

    def draw(self, seed, flows, n=400):
        a = self.family(seed)
        ids, ordinals = list(range(n)), [7] * n
        starts = [[0.0, 0.0] for _ in ids]
        headings = [0.25] * n
        a.draw_starts(ids, ordinals, starts, headings, [[3.0, -2.0]] * n, [5.0] * n)
        drawn = list(headings)
        turned = a.face_flow(ids, ordinals, headings, flows)
        return a, drawn, headings, turned

    def test_bow_faces_the_incoming_flow_only_on_holding_rows_with_current_or_wind(self):
        n = 400
        comps = ["current", "wind", None, "current"]
        flows = [(comps[i % 4], None if comps[i % 4] is None else -3.0 + 0.015 * i) for i in range(n)]
        a, drawn, headings, turned = self.draw(42, flows, n)
        half = self.SKM.FLOW_FACING_HALF_RAD
        self.assertAlmostEqual(half, math.radians(30.0))
        holding = [i for i in range(n) if a.route_draws[i][0] == "in_circle" and a.route_draws[i][1] > 0.0]
        self.assertGreater(len(holding), 50)
        devs = []
        for i in range(n):
            component, flow_to = flows[i]
            if i in holding and component is not None:
                self.assertIn(i, turned)
                incoming = flow_to + math.pi                              # where the flow comes FROM
                dev = math.atan2(math.sin(headings[i] - incoming), math.cos(headings[i] - incoming))
                self.assertLessEqual(abs(dev), half + 1e-12, i)
                self.assertLessEqual(abs(headings[i]), math.pi + 1e-12)
                # against the flow-to direction the bow is at least 150 deg away (it points INTO the flow)
                to = math.atan2(math.sin(headings[i] - flow_to), math.cos(headings[i] - flow_to))
                self.assertGreaterEqual(abs(to), math.pi - half - 1e-12)
                self.assertEqual(turned[i], (component, incoming, headings[i]))
                devs.append(dev)
            else:
                self.assertNotIn(i, turned)
                self.assertEqual(headings[i], drawn[i], i)               # calm / other disturbance / formal / entered
        self.assertGreater(len(devs), 30)
        self.assertLess(min(devs), -0.5 * half)                           # spread over the whole +- 30 deg band
        self.assertGreater(max(devs), 0.5 * half)

    def test_reproducible_per_seed_and_draw_starts_unchanged(self):
        n = 200
        flows = [("wind", 1.0)] * n
        _, d1, h1, t1 = self.draw(42, flows, n)
        _, d2, h2, t2 = self.draw(42, flows, n)
        self.assertEqual((d1, h1, t1), (d2, h2, t2))
        _, d3, h3, _ = self.draw(43, flows, n)
        self.assertNotEqual(h1, h3)
        _, d4, h4, t4 = self.draw(42, [(None, None)] * n, n)                # all calm: nothing turned
        self.assertEqual(t4, {})
        self.assertEqual((d4, h4), (d1, d1))                              # the draw_starts stream is untouched


if __name__ == "__main__":
    unittest.main(verbosity=2)
