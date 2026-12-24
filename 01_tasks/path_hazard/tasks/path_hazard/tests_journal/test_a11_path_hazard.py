"""A11 stage 3 on path hazard (tasks/path_hazard/a11_path_hazard.py), CPU tests.

Since RESULT_path_hazard_uncap_a11_20261126 the referee has the route length of this task (frozen deadline / 2 = the
witness L_nom, commit 678dac1): rw_terminal tiers5, obs_clock, gamma_rule and budget_rule are accepted; the en-route
time / obstacle / astern / circling / offline terms are carried since A11 v11 (T20261201-05; their tests:
test_a11_path_hazard_terms_b4.py) and refused without tiers5; this file keeps the runs WITHOUT them (the old swift tax
stays in the reward there, FiveTiers). Tested: the refusal table, the
five tiers recomputed FROM THE REWARDS THE SKRL-LIKE RECORDER RECEIVES (= what PPO is fed; the REAL preflight and
trainer pieces, scripts/a11_family_test_support.py), 10 Hz vs 60 Hz, the old terminal terms taken back (reward
versions 1 and 2) against the old env's own reward, the clock observation, the detour-route progress (owner answers
2 + 11) and the motion divisors. The scripted motion is plumbing, not physics.

Run: python -B tasks/path_hazard/tests_journal/test_a11_path_hazard.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import random
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import ph_fixtures as F  # noqa: E402

F.install_stubs()
import a11_family_test_support as H  # noqa: E402
import importlib  # noqa: E402

A = importlib.import_module("tasks._shared.ppo_vnext_a11")
TM = importlib.import_module("tasks._shared.ppo_vnext_a11_terms")
PH = importlib.import_module("tasks.path_hazard.a11_path_hazard")
DT = H.CONTROL_DT
TASK = "journal:path_hazard"
EPISODES = 3
# path hazard carries the progress (detour route) and its claw-back, no other en-route term
TERMS = ["--a11-rw-progress-amp", "vnext", "--a11-rw-progress-clawback", "on"]
FULL = H.FULL_BASE + TERMS + ["--a11-obs-speed-norm", "vessel_top", "--a11-obs-yawrate-norm", "vessel_rmax"]
CAPS = {}
OUT = lambda inf: 500.0     # noqa: E731


def make_env(attrs, n=2):
    cfg = F.journal_cfg("blueboat_v2", num_envs=n, episodes=EPISODES)
    for key, value in attrs.items():
        setattr(cfg, key, value)
    return F.make_env(cfg)


def build(n):
    def f(blk):
        cfg = F.journal_cfg("blueboat_v2", num_envs=n, episodes=EPISODES)
        H.A11T.configure(cfg, blk)
        return F.make_env(cfg)
    return f


def detour_side(env, i, side=0):
    """Row i's detour route, one side (a11 tables; the old env has none: a probe env with the progress switch)."""
    sides = env._a11.tables["sides"][i]
    return [tuple(float(v) for v in sides[k, side, j]) for k in range(sides.shape[0]) for j in range(sides.shape[2])]


def info(env, i):
    a11 = env._a11
    layout = env._jph_layouts[i]
    lines = a11.lines[i] if a11 is not None and a11.lines[i] is not None else A.episode_lines(
        "path_hazard", "blueboat_v2", float(layout.deadline_s), [], A.referee.load_table())
    # the scripted route = the layout's admitted D4 witness polyline (collision-free for the hull, through every gate
    # disk; its time-equivalent length is the referee's L_nom); a detour side polyline can clip a wild pillar
    witness = [tuple(float(v) for v in q) for q in layout.witness.vertices_m]
    return {"route": witness, "lines": lines,
            "pillar": (float(env._jph_centers[i, 0, 0]), float(env._jph_centers[i, 0, 1]))}


def plan_route(fraction, then_out=None):
    """Along the layout's witness route (through every gate disk), the end reached at fraction x T_std."""
    return H.plan_path(lambda inf: inf["route"],
                       lambda inf, length: length / (fraction * inf["lines"]["standard_time_s"]), then_out)


def plan_into_pillar(speed=2.0):
    """Straight from the spawn into the first designated blocker (static obstacle 0): a collision."""
    return H.plan_path(lambda inf: [inf["start"], inf["pillar"]], lambda inf, length: speed)


def tables_of(route, blockers, clearance):
    t = PH.detour_tables(route, blockers, clearance)
    return {k: torch.as_tensor(v, dtype=torch.float64).unsqueeze(0) for k, v in t.items()}


class Refusals(unittest.TestCase):
    def test_lines_accepted_en_route_refused(self):
        blk = H.preflight(TASK, "blueboat", FULL)["a11"]
        self.assertEqual(blk["switches"]["rw_terminal"], "tiers5")
        self.assertEqual(blk["switches"]["obs_clock"], "on")
        self.assertIsNotNone(blk["gamma_vnext"])
        self.assertEqual(blk["gamma_vnext"]["route_length_source"], "frozen_deadline")
        self.assertEqual(A.LINES_UNAVAILABLE, ())
        for vessel in ("blueboat", "wamv"):
            rule = H.preflight(TASK, vessel, ["--a11-budget-rule", "vnext", "--a11-decision-hz", "10"])
            budget = rule["a11"]["budget"]
            print("\n  path hazard budget rule, %s 10 Hz: %d PPO steps = %.0f s per env (medians %.2f / %.2f s)"
                  % (vessel, rule["budget_timesteps"], budget["simulated_s_per_env"],
                     budget["rule"]["standard_time_median_s"], budget["rule"]["standard_time_median_blueboat_s"]))
        # since A11 v11 (T20261201-05 / B4) the five en-route terms are carried (with tiers5): see
        # test_a11_path_hazard_terms_b4.py; without tiers5 they are refused (answer 8)
        for extra in (["--a11-rw-time-cost", "vnext"], ["--a11-rw-obstacle", "vnext"], ["--a11-rw-astern", "vnext"],
                      ["--a11-rw-circle", "on"], ["--a11-rw-offline", "on"],
                      ["--a11-rw-terminal", "tiers5", "--a11-rw-sk-window", "on"],
                      ["--a11-rw-terminal", "tiers5", "--a11-rw-dock-entry", "on"],
                      ["--a11-rw-progress-amp", "vnext", "--a11-rw-progress-clawback", "on"]):
            with self.assertRaises(H.T.TrainingRefusal, msg=str(extra)) as caught:
                H.preflight(TASK, "blueboat", extra)
            self.assertNotIn("unverified", str(caught.exception))
            print("  refused %-60s %s" % (" ".join(extra), str(caught.exception)[:100]))


class FiveTiers(unittest.TestCase):
    def test_tiers_inside_spec_intervals_and_ordered(self):
        plans = [plan_route(0.6), plan_route(1.3), H.plan_stay(), H.plan_astern(5.0), H.plan_spin(1.0),
                 H.plan_out_at(30, OUT), plan_route(0.6, then_out=(0.9, OUT))]
        expected = [("on_time", "on_time"), ("late", "late"), ("stay", "safe_failure"),
                    ("astern 5 s", "abnormal_timeout"), ("spin", "abnormal_timeout"), ("out @30", "dangerous"),
                    ("90% then out", "dangerous")]
        pipe = H.Pipeline(TASK, "blueboat", FULL, build(len(plans)), plans, info)
        try:
            self.assertEqual(pipe.base_width, 46)
            self.assertEqual(int(pipe.blk["obs_extra"]), 2)
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=4000)
            table = H.tier_rows(self, pipe, rewards, flags, outcome, expected, CAPS)
            summary = pipe.installed.summary()
        finally:
            pipe.close()
        H.print_table("path hazard, BlueBoat, tiers5 + clock + progress + claw-back + divisors (10 Hz, 1/50, gamma "
                      "vnext)", table)
        returns = {row[0]: row[4] for row in table}
        # The old 'swift' tax of this reward (cfg.reward_swift_scale x dt x (1 - |v| / SPEED_SCALE_MPS) every tick,
        # path_hazard_env._get_rewards) is an en-route time term that rw_time_cost replaces; rw_time_cost is not
        # switched on in this file (its run: test_a11_path_hazard_terms_b4.py), so it stays in the reward. The long slow rows (stay, astern, spin: the whole T_ext
        # nearly stopped) leave the spec interval by exactly that tax: recomputed here independently (scripted speed,
        # the hold's per-tick discount) and added back, they are inside.
        speed_scale = float(F.install_stubs()["env"].SPEED_SCALE_MPS)
        swift = float(pipe.env.cfg.reward_swift_scale)
        g_tick = pipe.gamma ** (1.0 / int(pipe.blk["hold_ticks"]))
        slow = {"stay": lambda t: 0.0, "astern 5 s": lambda t: 0.5 if t < 5.0 else 0.0, "spin": lambda t: 0.0}
        for row, (label, tier, code, steps, ret, inside, _) in enumerate(table):
            if label not in slow:
                self.assertTrue(inside, table[row])
                continue
            ticks = int(round(outcome[row]["episode_deadline_s"] / DT))
            tax = sum(g_tick ** t * swift * DT * (1.0 - min(1.0, slow[label]((t + 1) * DT) / speed_scale))
                      for t in range(ticks))
            lo, hi = H.SPEC_INTERVALS[tier]
            print("  %-12s return %.3f, old swift tax (discounted) %.3f, without it %.3f, spec [%g, %g]"
                  % (label, ret, -tax, ret + tax, lo, hi))
            self.assertFalse(inside, table[row])                       # the known gap (report: 和预期不一样)
            self.assertTrue(lo <= ret + tax <= hi, (label, ret, tax))
        self.assertTrue(returns["on_time"] > returns["late"] > returns["stay"] > max(returns["astern 5 s"],
                        returns["spin"]) > max(returns["out @30"], returns["90% then out"]))
        self.assertEqual(outcome[0]["code"], 1)
        self.assertEqual(outcome[1]["code"], 1)
        self.assertTrue(outcome[0]["on_time"] and outcome[1]["late"])
        self.assertEqual(outcome[2]["code"], 3)
        self.assertLess(returns["90% then out"], -48.0)
        self.assertTrue(summary["consistent"], summary["problems"])


class TenVersusSixty(unittest.TestCase):
    def test_same_trajectory_returns(self):
        plans = [plan_route(0.7), H.plan_out_at(61, OUT), H.plan_astern(5.0), H.plan_spin(1.0)]
        out = {}
        for hz, budget in (("10", "16000"), ("60", "96000")):
            args = ["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext",
                    "--a11-decision-hz", hz, "--a11-rw-scale", "vnext", "--budget-timesteps", budget] + TERMS
            pipe = H.Pipeline(TASK, "blueboat", args, build(len(plans)), plans, info)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=40000)
                out[hz] = ([H.discounted(r, pipe.gamma) / pipe.scale() for r in rewards],
                           [o["tier"] for o in outcome], [len(r) for r in rewards], pipe.hold.summary())
            finally:
                pipe.close()
        r10, r60 = out["10"][0], out["60"][0]
        self.assertEqual(out["10"][1], out["60"][1])
        self.assertEqual(out["10"][1], ["on_time", "dangerous", "abnormal_timeout", "abnormal_timeout"])
        for a, b in zip(r10, r60):
            self.assertLessEqual(abs(a - b), 0.01 * max(abs(a), abs(b)), (a, b))
        print("\n  path hazard, 10 Hz vs 60 Hz returns (raw): %s vs %s; tiers %s; PPO steps %s vs %s"
              % (["%.4f" % v for v in r10], ["%.4f" % v for v in r60], out["10"][1], out["10"][2], out["60"][2]))


class OldTerminalTakenBack(unittest.TestCase):
    """rw_terminal tiers5 alone against the old env, the SAME scripted rows (env rewards, no trainer): every tick but
    the ending one is bit-identical; on the ending tick diff = tier value - the old terminal terms, the old terms read
    from the OLD env's own state (its contact flags before / after the step; its max_episode_length)."""

    def run_pair(self, version):
        base = {"journal_reward_version": version}      # the journal cfgs default to version 2 (g77s26)
        plans = [plan_route(0.6), plan_into_pillar()]
        envs = []
        for attrs in (base, dict(base, rw_terminal="tiers5")):
            env = make_env(attrs, len(plans))
            self.assertEqual(env._jfail_version, version)
            H.Script(env, plans, info)
            envs.append(env)
        old = envs[0]
        inner = old._get_rewards

        def recorded():
            # the OLD env's contact flags around its own reward (the reset after the step clears _contact_prev)
            before = old._contact_prev.clone()
            reward = inner()
            old._test_contact = (before, old._contact_prev.clone())
            return reward
        old._get_rewards = recorded
        for env in envs:
            env.reset()
        log = {"r": [[], []], "contact_before": [], "contact_after": [], "k": [], "codes": [[], []], "done": [[], []]}
        ended = [False, False]
        for _ in range(3000):
            out = [env.step(torch.zeros(len(plans), 2)) for env in envs]
            log["contact_before"].append(old._test_contact[0])
            log["contact_after"].append(old._test_contact[1])
            log["k"].append(int(envs[0].episode_length_buf[0]))
            for e, (_, r, te, tr, _) in enumerate(out):
                log["r"][e].append(r.double().clone())
                log["codes"][e].append(torch.as_tensor(envs[e].termination_reason).clone())
                log["done"][e].append((te | tr).clone())
            done = log["done"][0][-1]
            ended = [ended[i] or bool(done[i]) for i in range(len(plans))]
            if all(ended):
                break
        return envs, log

    def check(self, version):
        envs, log = self.run_pair(version)
        cfg = envs[0].cfg
        n_steps = len(log["r"][0])
        seen = {}
        for i in range(2):
            for k in range(n_steps):
                if bool(log["done"][0][k][i]) != bool(log["done"][1][k][i]):
                    raise AssertionError("row %d: the two envs end on different ticks (%d)" % (i, k))
                d = float(log["r"][1][k][i] - log["r"][0][k][i])
                if not bool(log["done"][0][k][i]):
                    self.assertEqual(d, 0.0, (version, i, k))
                    continue
                code = int(log["codes"][0][k][i])
                self.assertEqual(code, int(log["codes"][1][k][i]))
                outcome = envs[1]._a11.last_outcome[i]
                if code == 1:
                    rem = max(0.0, min(1.0, 1.0 - float(torch.tensor(float(k + 1)) / float(envs[0].max_episode_length))))
                    old = float(cfg.reward_goal_entry_bonus) + float(cfg.reward_goal_time_bonus) * rem
                    want = A.TIERS5[outcome["tier"]] - old
                else:
                    if version == 1:
                        now = bool(log["contact_after"][k][i])
                        entry = now and not bool(log["contact_before"][k][i])
                        old = -float(cfg.reward_contact_entry_penalty) * entry - float(cfg.reward_contact_dwell_penalty) * now
                    else:
                        old = -25.0
                    want = A.tier_value(outcome["tier"], A.DANGEROUS_DEFAULT) - old
                self.assertAlmostEqual(d, want, places=4, msg=(version, i, k, code, outcome))
                seen[i] = (code, outcome["tier"], d, want, k + 1)
                break
        self.assertEqual(seen[0][:2], (1, "on_time"))
        self.assertEqual(seen[1][:2], (2, "dangerous"))
        print("\n  reward version %d: success tick %d diff %.4f (want %.4f); collision tick %d diff %.4f (want %.4f); "
              "every other tick identical" % (version, seen[0][4], seen[0][2], seen[0][3], seen[1][4], seen[1][2],
                                              seen[1][3]))

    def test_version_1(self):
        self.check(1)

    def test_version_2(self):
        self.check(2)


class Clock(unittest.TestCase):
    def test_clock_appended_rest_unchanged(self):
        """obs_clock alone (allowed without tiers5): 46 -> 48 numbers, the first 46 bit-identical to the old env, the
        last 2 = ppo_vnext_a11.clock_features(t, T_std, T_ext) of the row's referee lines; the reward untouched."""
        def straight(t, inf):
            return (inf["start"][0] + 1.0 * t * math.cos(inf["yaw"]), inf["start"][1] + 1.0 * t * math.sin(inf["yaw"]),
                    inf["yaw"], math.cos(inf["yaw"]), math.sin(inf["yaw"]))
        old, new = make_env({}, 1), make_env({"obs_clock": "on"}, 1)
        outs = []
        for env in (old, new):
            H.Script(env, [straight])
            env.reset()
            rows = []
            for _ in range(240):
                o, r, *_ = env.step(torch.zeros(1, 2))
                rows.append((o["policy"][0].clone(), float(r[0]), int(env.episode_length_buf[0])))
            outs.append(rows)
        a11 = new._a11
        lines = a11.lines[0]
        self.assertEqual(lines["route_length_m"], float(new._jph_layouts[0].deadline_s) / 2.0)
        worst = 0.0
        for (o0, r0, _), (o1, r1, k) in zip(*outs):
            self.assertEqual(o0.shape[0], 46)
            self.assertEqual(o1.shape[0], 48)
            self.assertTrue(torch.equal(o0, o1[:46]))
            self.assertEqual(r0, r1)
            want = A.clock_features(torch, torch.tensor([k * DT], dtype=torch.float64),
                                    torch.tensor([lines["standard_time_s"]], dtype=torch.float64),
                                    torch.tensor([lines["extreme_time_s"]], dtype=torch.float64))[0].float()
            worst = max(worst, float((o1[46:] - want).abs().max()))
        self.assertLess(worst, 1e-6)
        print("\n  clock: 240 ticks, first 46 numbers identical, clock vs clock_features worst %.1e; T_std %.3f s, "
              "T_ext %.3f s (L %.3f m = frozen deadline / 2)" % (worst, lines["standard_time_s"],
                                                                lines["extreme_time_s"], lines["route_length_m"]))


class DetourRoute(unittest.TestCase):
    """Owner answer 11 (A12's 45-degree trapezoid) + answer 2 (nearest point on the current or the previous
    segment), pure function tests."""

    def test_no_blocker_is_the_line_progress(self):
        rnd = random.Random(5)
        for _ in range(50):
            route = np.array([[0.0, 0.0]] + [[rnd.uniform(-30, 30), rnd.uniform(-30, 30)] for _ in range(4)])
            tab = tables_of(route, {}, 0.8)
            for _ in range(20):
                p = torch.tensor([[rnd.uniform(-30, 30), rnd.uniform(-30, 30)]], dtype=torch.float64)
                cur = torch.tensor([rnd.randint(1, 4)])
                a, arc_a, d_a, _ = PH.detour_progress(p, tab, cur)
                b, arc_b, d_b, _ = TM.line_progress(p, torch.as_tensor(route).unsqueeze(0), cur)
                self.assertAlmostEqual(float(arc_a), float(arc_b), places=9)
                self.assertAlmostEqual(float(d_a), float(d_b), places=9)

    def test_detour_sides_continuous_and_monotone(self):
        """Walking along either side of the trapezoid (left or right), the progress is continuous and increasing;
        both sides end at the same arc (the shorter side's length counts for both)."""
        route = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 30.0]])
        blockers = {0: (15.0, 0.4, 1.0)}
        tab = tables_of(route, blockers, 0.8)
        det = TM.trapezoid_detour(route[0], route[1], (15.0, 0.4), 1.0, 0.8)
        ends = []
        for sgn in (1, -1):
            poly = [tuple(route[0])] + det[sgn]["poly"] + [tuple(route[1]), tuple(route[2])]
            prev, worst, decreasing = None, 0.0, 0
            step = 0.01
            n = int(H.polyline_length(poly) / step)
            for k in range(n + 1):
                x, y, *_ = H.polyline_motion(poly, 1.0, k * step)
                cur = 1 if x < 30.0 - 1e-9 and k * step < H.polyline_length(poly[:-1]) - 2.0 else 2
                _, arc, _, _ = PH.detour_progress(torch.tensor([[x, y]], dtype=torch.float64), tab,
                                                  torch.tensor([cur]))
                arc = float(arc)
                if prev is not None:
                    worst = max(worst, abs(arc - prev) / step)
                    decreasing += int(arc < prev - 1e-9)
                prev = arc
            _, end_arc, _, _ = PH.detour_progress(torch.tensor([list(poly[-1])], dtype=torch.float64), tab,
                                                  torch.tensor([2]))
            ends.append(float(end_arc))                    # at the exact end point (the walk stops < one step short)
            self.assertLess(worst, 1.5, sgn)
            self.assertEqual(decreasing, 0, sgn)
        self.assertAlmostEqual(ends[0], ends[1], places=6)
        self.assertAlmostEqual(ends[0], float(tab["cum"][0, -1]), places=6)
        print("\n  detour route: both sides continuous (|d arc / ds| <= 1.5) and monotone; total effective length "
              "%.3f m (line %.1f m, detour nominal %.3f m)" % (ends[0], 60.0, det["nominal_m"]))


class EnvWiring(unittest.TestCase):
    def test_progress_amp_alone(self):
        """rw_progress_amp alone (no tiers5: allowed): the env reward changes by exactly (new - old) every tick, the old
        part = 20 per metre of distance progress + the threading gate bonus, Phi stays continuous along the gate
        route; the referee lines exist now (has_lines) but no tier is paid without tiers5."""
        g = 0.9999
        outs = [make_env({}, 1), make_env({"rw_progress_amp": "vnext", A.PROGRESS_GAMMA_FIELD: g}, 1)]
        probe = make_env({"rw_progress_amp": "vnext", A.PROGRESS_GAMMA_FIELD: g}, 1)
        probe.reset()
        route = detour_side(probe, 0)
        runs = []
        for env in outs:
            H.Script(env, [lambda t, inf: H.polyline_motion(route, 1.5, t)])
            env.reset()
            rows, ledger = [], []
            for _ in range(1500):
                _, r, te, tr, _ = env.step(torch.zeros(1, 2))
                rows.append(float(r[0]))
                ledger.append(None if env._a11 is None else {k: float(v[0]) for k, v in env._a11.ep_terms.items()})
                if bool((te | tr).any()):
                    break
            runs.append((rows, ledger))
        (r0, _), (r1, l1) = runs
        n = min(len(r0), len(r1))
        prev = {k: 0.0 for k in l1[0]}
        worst, jumps = 0.0, 0.0
        total = float(outs[1]._a11.route_total[0])
        for k in range(n - 1):
            new = l1[k]["progress"] - prev["progress"]
            old = l1[k]["old_removed"] - prev["old_removed"]
            prev = l1[k]
            worst = max(worst, abs((r1[k] - r0[k]) - (new - old)))
            jumps = max(jumps, abs(new) / (20.0 * 1.5 * DT / total))
        a11 = outs[1]._a11
        self.assertLess(worst, 1e-4)
        self.assertLess(jumps, 1.2)
        self.assertTrue(a11.has_lines)
        self.assertFalse(a11.tiers5)
        self.assertGreater(a11.blocked_segments, 0)
        print("\n  path hazard env: %d ticks, worst |diff - (new - old)| %.2e, largest |dPhi| %.3f ticks of motion, "
              "blocked segments built %d, Phi now %.3f" % (n, worst, jumps, a11.blocked_segments,
                                                          float(a11.phi_prev[0])))

    def test_divisors(self):
        old = make_env({}, 1)
        new = make_env({"obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"}, 1)
        outs = []
        for env in (old, new):
            H.Script(env, [lambda t, inf: (inf["start"][0] + 2.6 * t * math.cos(inf["yaw"]),
                                           inf["start"][1] + 2.6 * t * math.sin(inf["yaw"]), inf["yaw"],
                                           2.6 * math.cos(inf["yaw"]), 2.6 * math.sin(inf["yaw"]))])
            env.reset()
            for _ in range(30):
                o, *_ = env.step(torch.zeros(1, 2))
            outs.append(o["policy"][0].clone())
        self.assertEqual(outs[0].shape[0], 46)
        self.assertEqual(float(outs[0][43]), 1.0)                       # 2.6 / 2.0 clipped
        self.assertAlmostEqual(float(outs[1][43]), 2.6 / A.top_speed_mps("blueboat"), places=4)
        self.assertTrue(torch.equal(outs[0][:43], outs[1][:43]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
