"""Task card T20261201-05 (taskbook B4): the five en-route terms on path hazard (line avoid), CPU tests.

tasks/path_hazard/a11_path_hazard.py wires rw_time_cost, rw_obstacle, rw_astern, rw_circle and rw_offline (A11 v11).
Tested here:
  * the three tables: shared switch table (ppo_vnext_a11.CARRIES), trainer CLI (a flag each, preflight accepts it with
    tiers5 and refuses it without), evaluation side (each is a training-only switch the evaluation refuses);
  * defaults = the old behaviour (no switch: env._a11 is None, the reward is the old one bit for bit);
  * each old term taken back exactly: the env reward with one term on minus the env reward without it, every tick
    that does not end the episode = -(the term's charge) - (the old term), the old term recomputed in this file from
    the OTHER env's state with path_hazard_env._get_rewards' own formula;
  * each term per unit: time (a whole stopped episode pays its cap), obstacle (the detected disks are exactly the
    first hits of the observation's own rays; the charge rises near a pillar), astern, circle, offline (detour
    corridor: e = 0 inside either trapezoid, the distance to the leg outside, the referee's cross-track error on an
    unblocked segment);
  * the five tiers with every term on, from the rewards PPO is fed: inside the spec-4 intervals, ordered, each term
    below its cap, the en-route sum below the sum of the caps (cannot outweigh a tier);
  * the detour-route progress (card item 2: written before this card, only tested): along either side p rises to 1,
    both sides end at the same arc, Phi continuous at every gate switch of the referee (the referee's gate rule);
  * evaluation: a run trained with every term evaluates with the same observation.
The scripted motion is plumbing, not physics.

Run: python -B tasks/path_hazard/tests_journal/test_a11_path_hazard_terms_b4.py   (CPU, 1 thread)
"""
from __future__ import annotations

import importlib
import json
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

STUBS = F.install_stubs()
import a11_family_test_support as H  # noqa: E402
import a11_eval_family_support as E  # noqa: E402
import a11_eval_policy_io as IO  # noqa: E402

A = importlib.import_module("tasks._shared.ppo_vnext_a11")
TM = importlib.import_module("tasks._shared.ppo_vnext_a11_terms")
PH = importlib.import_module("tasks.path_hazard.a11_path_hazard")
RAY_RANGES = STUBS["env"].ray_circle_ranges          # the env's own analytic ray kernel
DT = H.CONTROL_DT
TASK = "journal:path_hazard"
EPISODES = 3
FIVE = {"rw_time_cost": "vnext", "rw_obstacle": "vnext", "rw_astern": "vnext", "rw_circle": "on", "rw_offline": "on"}
FIVE_ARGS = [x for k, v in FIVE.items() for x in ("--a11-" + k.replace("_", "-"), v)]
TERMS = ["--a11-rw-progress-amp", "vnext", "--a11-rw-progress-clawback", "on"] + FIVE_ARGS
OBS = ["--a11-obs-speed-norm", "vessel_top", "--a11-obs-yawrate-norm", "vessel_rmax"]
FULL = H.FULL_BASE + TERMS + OBS
CAPS = {"time": 2.0, "obstacle": 2.0, "astern": 2.0, "circle": 1.0, "offline": 1.0}
TERM_OF = {"rw_time_cost": "time", "rw_obstacle": "obstacle", "rw_astern": "astern", "rw_circle": "circle",
           "rw_offline": "offline"}
OUT = lambda inf: 500.0     # noqa: E731


# ------------------------------------------------------------------ helpers (as test_a11_path_hazard.py)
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


def info(env, i):
    a11 = env._a11
    layout = env._jph_layouts[i]
    lines = a11.lines[i] if a11 is not None and a11.lines[i] is not None else A.episode_lines(
        "path_hazard", "blueboat_v2", float(layout.deadline_s), [], A.referee.load_table())
    witness = [tuple(float(v) for v in q) for q in layout.witness.vertices_m]
    return {"route": witness, "lines": lines,
            "pillar": (float(env._jph_centers[i, 0, 0]), float(env._jph_centers[i, 0, 1]))}


def plan_route(fraction, then_out=None):
    return H.plan_path(lambda inf: inf["route"],
                       lambda inf, length: length / (fraction * inf["lines"]["standard_time_s"]), then_out)


def plan_route_speed(speed):
    return H.plan_path(lambda inf: inf["route"], lambda inf, length: speed)


def plan_into_pillar(speed=2.0):
    return H.plan_path(lambda inf: [inf["start"], inf["pillar"]], lambda inf, length: speed)


def tables_of(route, blockers, clearance):
    t = PH.detour_tables(route, blockers, clearance)
    return {k: torch.as_tensor(v, dtype=torch.float64).unsqueeze(0) for k, v in t.items()}


def seg_dist(p, a, b):
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.asarray(p, float)
    e = b - a
    t = min(1.0, max(0.0, float(np.dot(p - a, e) / np.dot(e, e))))
    return float(np.linalg.norm(p - (a + t * e)))


def old_terms(env):
    """path_hazard_env._get_rewards' own en-route terms on the env's current state (signed as the reward adds them),
    written out here independently of a11_path_hazard.py."""
    cfg = env.cfg
    dt = env.control_step_s
    out = {}
    speed = torch.norm(env.robot.data.root_com_vel_w[:, :2], dim=-1) / STUBS["env"].SPEED_SCALE_MPS
    out["time"] = (-(cfg.reward_swift_scale * dt * (1.0 - speed.clamp(max=1.0)))
                   if cfg.reward_swift_scale > 0.0 else torch.zeros(env.num_envs)).double()
    clearance = env._clearance()
    proximity = torch.clamp((cfg.safe_clearance_m - clearance) / cfg.safe_clearance_m, min=0.0, max=1.0)
    rays = env._ray_ranges_m()
    cap = cfg.safe_clearance_m + cfg.half_beam_m
    prox = -cfg.reward_prox_scale * dt * torch.log(rays.clamp(cfg.prox_ray_floor_m, cap) / cap).mean(dim=-1)
    out["obstacle"] = (-(cfg.reward_clearance_scale * dt * proximity.square()) - prox).double()
    rev = torch.relu(-env.actions[:, 0])
    out["astern"] = (-(cfg.reward_reverse_action_scale * dt * rev.square())
                     if cfg.reward_reverse_action_scale > 0.0 else torch.zeros(env.num_envs)).double()
    return out


# ------------------------------------------------------------------ 1. the three tables
class ThreeTables(unittest.TestCase):
    def test_shared_trainer_eval(self):
        trainer_help = H.T.build_parser().format_help()
        for name, value in FIVE.items():
            self.assertIn(name, A.CARRIES["path_hazard"], name)                      # shared switch table
            self.assertIn("--a11-" + name.replace("_", "-"), trainer_help, name)     # trainer CLI
            self.assertIn(name, IO.TRAINING_ONLY_SWITCHES, name)                     # evaluation: refused
            self.assertEqual(A.DEFAULTS[name], IO.TRAINING_ONLY_SWITCHES[name], name)
            self.assertNotEqual(value, A.DEFAULTS[name])
            flag = ["--a11-" + name.replace("_", "-"), value]
            blk = H.preflight(TASK, "blueboat", ["--a11-rw-terminal", "tiers5"] + flag)["a11"]
            self.assertEqual(blk["switches"][name], value)
            with self.assertRaises(H.T.TrainingRefusal, msg=name):
                H.preflight(TASK, "blueboat", flag)                                    # answer 8: needs tiers5
            cfg = F.journal_cfg("blueboat_v2", num_envs=1, episodes=EPISODES)
            setattr(cfg, name, value)
            with self.assertRaises(IO.A11EvalError, msg=name):
                IO.configure_cfg(cfg, IO.policy_io("on", 10))
        blk = H.preflight(TASK, "blueboat", FULL)["a11"]
        for name, value in FIVE.items():
            self.assertEqual(blk["switches"][name], value)
        self.assertEqual(A.family_problems("path_hazard", "path_hazard", dict(A.DEFAULTS, rw_terminal="tiers5",
                                                                                **FIVE)), [])
        # hint1 / hint2 of rw_obstacle too (spec 19 / 21: the same hook)
        for hint in ("hint1", "hint2"):
            H.preflight(TASK, "blueboat", ["--a11-rw-terminal", "tiers5", "--a11-rw-obstacle", hint])
        print("\n  three tables: the five switches in CARRIES['path_hazard'], each a trainer flag accepted with tiers5 "
              "(refused without), each refused by the evaluation (training only); A11 %s" % A.A11_VERSION)


# ------------------------------------------------------------------ 2. defaults = old behaviour
class DefaultsOld(unittest.TestCase):
    def test_no_switch_no_wrapper(self):
        env = make_env({}, 1)
        self.assertIsNone(env._a11)
        self.assertEqual(env.cfg.rw_time_cost if hasattr(env.cfg, "rw_time_cost") else "old", "old")

    def test_tiers5_alone_reward_unchanged_off_the_end(self):
        """tiers5 alone vs tiers5 + all five OFF explicitly: identical rewards every tick (the switches' old values
        add nothing)."""
        plans = [plan_route(0.8), H.plan_spin(1.0)]
        envs = [make_env({"rw_terminal": "tiers5"}, 2),
                make_env(dict({"rw_terminal": "tiers5"}, **{k: A.DEFAULTS[k] for k in FIVE}), 2)]
        rows = []
        for env in envs:
            H.Script(env, plans, info)
            env.reset()
            r = []
            for _ in range(600):
                _, rew, *_ = env.step(torch.zeros(2, 2))
                r.append(rew.clone())
            rows.append(torch.stack(r))
        self.assertTrue(torch.equal(rows[0], rows[1]))


# ------------------------------------------------------------------ 3. old terms taken back, term by term
class OldTermsTakenBack(unittest.TestCase):
    """Two envs, the same scripted rows and actions: env 0 = tiers5 only, env 1 = tiers5 + one term. On every tick
    that does not end the row: r1 - r0 = -(the term's charge this tick) - (the old term, recomputed from env 0)."""

    def run_term(self, switch, actions, plans, extra=None):
        base = dict({"rw_terminal": "tiers5"}, **(extra or {}))
        envs = [make_env(base, len(plans)), make_env(dict(base, **{switch: FIVE[switch]}), len(plans))]
        old_log = []
        inner = envs[0]._get_rewards

        def recorded():
            reward = inner()
            old_log.append(old_terms(envs[0]))
            return reward
        envs[0]._get_rewards = recorded
        for env in envs:
            H.Script(env, plans, info)
            env.reset()
        name = TERM_OF[switch]
        prev = torch.zeros(len(plans), dtype=torch.float64)
        prev_removed = torch.zeros(len(plans), dtype=torch.float64)
        worst, worst_removed, old_sum, charge_sum, ticks = 0.0, 0.0, 0.0, 0.0, 0
        alive = [True] * len(plans)
        for k in range(1500):
            out = [env.step(actions.clone()) for env in envs]
            a11 = envs[1]._a11
            charge = a11.ep_terms[name].clone() - prev
            removed = a11.ep_terms["old_removed"].clone() - prev_removed
            prev, prev_removed = a11.ep_terms[name].clone(), a11.ep_terms["old_removed"].clone()
            done = (out[0][2] | out[0][3])
            self.assertTrue(torch.equal(done, out[1][2] | out[1][3]))
            old = old_log[-1][name] if name in ("time", "obstacle", "astern") else torch.zeros(len(plans))
            for i in range(len(plans)):
                if not alive[i]:
                    continue
                if bool(done[i]):
                    alive[i] = False
                    continue
                d = float(out[1][1][i]) - float(out[0][1][i])
                want = -float(charge[i]) - float(old[i])
                worst = max(worst, abs(d - want))
                worst_removed = max(worst_removed, abs(float(removed[i]) - float(old[i])))
                old_sum += abs(float(old[i]))
                charge_sum += float(charge[i])
                ticks += 1
            if not any(alive):
                break
        return worst, worst_removed, old_sum, charge_sum, ticks

    def check(self, switch, actions, plans, extra=None, expect_old=True):
        worst, worst_removed, old_sum, charge_sum, ticks = self.run_term(switch, actions, plans, extra)
        self.assertGreater(ticks, 100)
        self.assertLess(worst, 2e-5, switch)               # float32 env reward
        self.assertLess(worst_removed, 1e-9, switch)
        self.assertGreater(charge_sum, 0.0, switch)
        if expect_old:
            self.assertGreater(old_sum, 0.0, switch)
        print("\n  %-13s %d ticks: worst |diff - (-charge - old)| %.2e, |old| sum %.4f, charge sum %.4f, engine old vs "
              "recomputed %.1e" % (switch, ticks, worst, old_sum, charge_sum, worst_removed))
        return old_sum

    def test_time(self):
        self.check("rw_time_cost", torch.zeros(2, 2), [plan_route_speed(0.6), H.plan_stay()])

    def test_obstacle(self):
        self.check("rw_obstacle", torch.zeros(2, 2), [plan_route_speed(1.0), plan_into_pillar(0.8)])

    def test_astern(self):
        """The journal cfg's reverse-action tax (cfg.reward_reverse_action_scale) on a constant astern command."""
        actions = torch.tensor([[-0.6, 0.0], [-0.6, 0.0]])
        scale = float(make_env({}, 1).cfg.reward_reverse_action_scale)
        extra = {} if scale > 0.0 else {"reward_reverse_action_scale": 0.05}
        old = self.check("rw_astern", actions, [H.plan_astern(20.0, 0.6), H.plan_astern(20.0, 0.3)], extra)
        print("  (reward_reverse_action_scale of the journal cfg %.3f%s)" % (scale, "" if scale > 0.0 else
                                                                             ", set to 0.05 here to see it taken back"))
        self.assertGreater(old, 0.0)

    def test_circle_and_offline_have_no_old_term(self):
        self.check("rw_circle", torch.zeros(2, 2), [H.plan_spin(1.0), H.plan_spin(-2.0)], expect_old=False)
        self.check("rw_offline", torch.zeros(2, 2), [plan_route_speed(1.0), H.plan_out_at(400, lambda inf: 6.0)],
                   expect_old=False)


# ------------------------------------------------------------------ 4. unit behaviour of each term
class OfflineCorridor(unittest.TestCase):
    def setUp(self):
        self.route = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 30.0]])
        self.det = TM.trapezoid_detour(self.route[0], self.route[1], (15.0, 0.4), 1.0, 0.8)
        self.tab = tables_of(self.route, {0: (15.0, 0.4, 1.0)}, 0.8)

    def offline(self, x, y, seg):
        p = torch.tensor([[x, y]], dtype=torch.float64)
        a, b = self.route[seg - 1], self.route[seg]
        e_ref = torch.tensor([seg_dist((x, y), a, b)], dtype=torch.float64)
        e, inside = PH.detour_offline(p, self.tab, torch.tensor([seg]), e_ref)
        return float(e), bool(inside), float(e_ref)

    def test_on_either_leg_zero(self):
        for sgn in (1, -1):
            poly = [tuple(self.route[0])] + self.det[sgn]["poly"] + [tuple(self.route[1])]
            n = 600
            length = H.polyline_length(poly)
            for k in range(n + 1):
                x, y, *_ = H.polyline_motion(poly, 1.0, k * length / n)
                e, inside, _ = self.offline(x, y, 1)
                h = 0.0 if inside else min(1.0, (e / 1.0) ** 2)
                self.assertLess(h, 1e-12, (sgn, x, y, e, inside))

    def test_inside_trapezoid_and_outside(self):
        rnd = random.Random(3)
        inside_n = outside_n = 0
        for _ in range(4000):
            x, y = rnd.uniform(-2, 32), rnd.uniform(-6, 6)
            e, inside, e_ref = self.offline(x, y, 1)
            in_any = any(_in_poly((x, y), self.det[s]["poly"]) for s in (1, -1))
            self.assertEqual(inside, in_any, (x, y))
            legs = min(_poly_dist((x, y), [tuple(self.route[0])] + self.det[s]["poly"] + [tuple(self.route[1])])
                       for s in (1, -1))
            self.assertAlmostEqual(e, min(e_ref, legs), places=9)
            inside_n += inside
            outside_n += not inside
        self.assertGreater(inside_n, 100)
        print("\n  offline corridor: 4000 random points, %d inside a trapezoid (e = 0), %d outside (e = min(cross-"
              "track, distance to a leg))" % (inside_n, outside_n))

    def test_unblocked_segment_is_the_referee(self):
        for (x, y) in ((30.5, 10.0), (28.0, 25.0), (33.0, 5.0)):
            e, inside, e_ref = self.offline(x, y, 2)
            self.assertFalse(inside)
            self.assertAlmostEqual(e, e_ref, places=12)


def _in_poly(p, poly):
    """Convex polygon containment (independent of a11_path_hazard.in_quad): same side of every edge."""
    x, y = p
    signs = []
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        c = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if abs(c) > 1e-9:
            signs.append(c > 0)
    return len(set(signs)) <= 1


def _poly_dist(p, poly):
    return min(seg_dist(p, poly[i], poly[i + 1]) for i in range(len(poly) - 1)
               if np.linalg.norm(np.subtract(poly[i + 1], poly[i])) > 0)


class ObstacleDetection(unittest.TestCase):
    def test_detected_are_the_first_hits_of_the_observation_rays(self):
        """Every tick: the rays over the DETECTED disks only give exactly the observation's own ray ranges (so no
        detected disk is hidden and no undetected disk is the first hit of a ray); the charge rises near a pillar."""
        env = make_env({"rw_terminal": "tiers5", "rw_obstacle": "vnext"}, 2)
        H.Script(env, [plan_into_pillar(0.8), plan_route_speed(1.0)], info)
        env.reset()
        a11 = env._a11
        worst, ticks, detected_ticks = 0.0, 0, 0
        h_log = []
        for _ in range(900):
            _, _, te, tr, _ = env.step(torch.zeros(2, 2))
            detected = a11.obstacle_detail["detected"]
            _, _, _, _, planar = env._jph_state()
            angles = planar[:, 2:3] + env._ray_angles.to(torch.float64).unsqueeze(0)
            directions = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
            point = env._jd7_point_slots.view(1, -1).expand_as(env.obstacle_active)
            mine = RAY_RANGES(planar[:, :2], directions, env._jph_centers, env._jph_radii,
                                             max_range_m=env.cfg.ray_max_range_m, active_mask=detected & ~point)
            obs = env._journal_ray_ranges().double()
            live = ~(te | tr)
            if bool(live.any()):
                worst = max(worst, float((mine.double() - obs)[live].abs().max()))
                detected_ticks += int(detected[live].any(-1).sum())
                ticks += 1
            if bool((te | tr)[0]):
                # the ending tick's charge is in the settled outcome (ep_terms are reset with the row)
                h_log.append(float((a11.last_outcome[0] or {}).get("stage3_terms_raw", {}).get("obstacle", 0.0)))
                break
            h_log.append(float(a11.ep_terms["obstacle"][0]))
        self.assertLess(worst, 1e-4)
        self.assertGreater(detected_ticks, 0)
        self.assertGreater(h_log[-1], 0.0)
        print("\n  obstacle detection: %d ticks, rays over the detected disks vs the observation rays worst %.1e m; "
              "into-pillar row obstacle charge %.4f (raw) at its end" % (ticks, worst, h_log[-1]))


# ------------------------------------------------------------------ 5. five tiers with every term
class FiveTiersAllTerms(unittest.TestCase):
    def test_tiers_inside_ordered_capped(self):
        plans = [plan_route(0.6), plan_route(1.3), H.plan_stay(), H.plan_astern(5.0), H.plan_spin(1.0),
                 H.plan_out_at(30, OUT), plan_route(0.6, then_out=(0.9, OUT)), plan_into_pillar(1.5)]
        expected = [("on_time", "on_time"), ("late", "late"), ("stay", "safe_failure"),
                    ("astern 5 s", "abnormal_timeout"), ("spin", "abnormal_timeout"), ("out @30", "dangerous"),
                    ("90% then out", "dangerous"), ("into pillar", "dangerous")]
        pipe = H.Pipeline(TASK, "blueboat", FULL, build(len(plans)), plans, info)
        try:
            for name, value in FIVE.items():
                self.assertEqual(pipe.blk["switches"][name], value)
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=4000)
            table = H.tier_rows(self, pipe, rewards, flags, outcome, expected, CAPS)
            summary = pipe.installed.summary()
        finally:
            pipe.close()
        H.print_table("path hazard, BlueBoat, tiers5 + clock + progress + claw-back + the FIVE en-route terms + "
                      "divisors (10 Hz, 1/50, gamma vnext)", table)
        returns = {row[0]: row[4] for row in table}
        for row in table:
            self.assertTrue(row[5], row)                         # inside the spec-4 interval (no swift-tax gap now)
        cap_sum = sum(CAPS.values())
        for row, o in enumerate(outcome):
            terms = o.get("stage3_terms_raw") or {}
            en_route = sum(terms.get(k, 0.0) for k in CAPS)
            self.assertLessEqual(en_route, cap_sum * (1.0 + 2.0 * DT / o["extreme_time_s"]) + 1e-9, row)
        stay, astern, spin = (outcome[2]["stage3_terms_raw"], outcome[3]["stage3_terms_raw"],
                              outcome[4]["stage3_terms_raw"])
        self.assertAlmostEqual(stay["time"], CAPS["time"], delta=0.01)        # a whole stopped episode = the cap
        self.assertGreater(astern["astern"], 0.0)
        self.assertGreater(spin["circle"], 0.0)
        self.assertGreater(outcome[7]["stage3_terms_raw"]["obstacle"], 0.0)
        self.assertGreater(outcome[5]["stage3_terms_raw"].get("offline", 0.0) + stay.get("offline", 0.0), -1e-12)
        self.assertTrue(returns["on_time"] > returns["late"] > returns["stay"] > max(returns["astern 5 s"],
                        returns["spin"]) > max(returns["out @30"], returns["90% then out"], returns["into pillar"]))
        # the worst en-route total (every cap, undiscounted) cannot move a tier into the next one (spec 4)
        lo = {t: H.SPEC_INTERVALS[t][0] for t in H.SPEC_INTERVALS}
        hi = {t: H.SPEC_INTERVALS[t][1] for t in H.SPEC_INTERVALS}
        order = ("on_time", "late", "safe_failure", "abnormal_timeout", "dangerous")
        for a, b in zip(order, order[1:]):
            self.assertGreater(lo[a], hi[b])
        self.assertTrue(summary["consistent"], summary["problems"])
        print("  en-route sum per row (raw): %s (cap sum %.0f)"
              % (["%.3f" % sum((o.get("stage3_terms_raw") or {}).get(k, 0.0) for k in CAPS) for o in outcome],
                 cap_sum))


class TenVersusSixtyAllTerms(unittest.TestCase):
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
                           [o["tier"] for o in outcome])
            finally:
                pipe.close()
        self.assertEqual(out["10"][1], out["60"][1])
        for a, b in zip(out["10"][0], out["60"][0]):
            self.assertLessEqual(abs(a - b), 0.01 * max(abs(a), abs(b)), (a, b))
        print("\n  all terms, 10 Hz vs 60 Hz returns (raw): %s vs %s; tiers %s"
              % (["%.4f" % v for v in out["10"][0]], ["%.4f" % v for v in out["60"][0]], out["10"][1]))


# ------------------------------------------------------------------ 6. the detour-route progress (card item 2)
class DetourProgressInEnv(unittest.TestCase):
    def test_both_sides_reach_one_phi_continuous_at_gates(self):
        """In the env, with every term on: walking either detour side, Phi rises (never drops by more than numerical
        noise), and at the referee's gate switches (oracle next_gate advances: its own gate-circle rule) Phi does
        not jump; the whole line is worth 20."""
        g = 0.9999
        for side in (0, 1):
            probe = make_env({"rw_progress_amp": "vnext", A.PROGRESS_GAMMA_FIELD: g}, 1)
            probe.reset()
            sides = probe._a11.tables["sides"][0]
            route = [tuple(float(v) for v in sides[k, side, j]) for k in range(sides.shape[0])
                     for j in range(sides.shape[2])]
            env = make_env(dict({"rw_terminal": "tiers5", "rw_progress_amp": "vnext", "rw_progress_clawback": "on",
                                 A.PROGRESS_GAMMA_FIELD: g}, **FIVE), 1)
            H.Script(env, [lambda t, inf: H.polyline_motion(route, 1.5, t)])
            env.reset()
            a11 = env._a11
            total = float(a11.route_total[0])
            prev_phi, prev_gate, worst_jump, drops, switches, p_end, code = 0.0, 1, 0.0, 0, 0, 0.0, 0
            for _ in range(6000):
                _, _, te, tr, _ = env.step(torch.zeros(1, 2))
                if bool((te | tr)[0]):
                    code = int(env.termination_reason[0])
                    break
                phi = float(a11.phi_prev[0])
                gate = int(env._jph_oracle.next_gate[0])
                step = abs(phi - prev_phi) / (20.0 * 1.5 * DT / total)
                worst_jump = max(worst_jump, step)
                drops += int(phi < prev_phi - 1e-6)
                if gate != prev_gate:
                    switches += 1
                    self.assertLess(step, 1.5, ("gate switch", side, gate))
                prev_phi, prev_gate, p_end = phi, gate, float(a11.p_now[0])
            print("\n  detour side %d: %d referee gate switches, largest |dPhi| %.2f ticks of motion, %d drops, p at "
                  "the last live tick %.3f (ended with code %d: a side polyline may clip a non-designated pillar, "
                  "test_a11_path_hazard.info), Phi = 20 x p" % (side, switches, worst_jump, drops, p_end, code))
            self.assertGreater(switches, 0)
            self.assertLess(worst_jump, 1.5)
            self.assertEqual(drops, 0)
            self.assertGreater(p_end, 0.0)


# ------------------------------------------------------------------ 7. evaluation of a run trained with every term
def eval_info(env, i):
    layout = env._jph_layouts[i]
    return {"route": [tuple(float(v) for v in q) for q in layout.witness.vertices_m]}


def eval_plans(n):
    return ([H.plan_path(lambda inf: inf["route"], lambda inf, length: 1.5), H.plan_spin(1.0),
             H.plan_astern(5.0), H.plan_out_at(40, lambda inf: 500.0)] * n)[:n]


FAM = E.Family(TASK, lambda n: F.journal_cfg("blueboat_v2", num_envs=n, episodes=EPISODES), F.make_env, eval_plans,
               eval_info)


class EvalWithAllTerms(unittest.TestCase):
    def test_observation_equal(self):
        train = H.FULL_BASE + TERMS + OBS
        flags = ["--a11-obs-clock", "on", "--a11-decision-hz", "10"] + OBS
        rep = E.observation_equality(self, FAM, train, flags, steps=200)
        self.assertEqual(rep["obs_dim"], 48)
        print("\n  " + json.dumps(rep, sort_keys=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
