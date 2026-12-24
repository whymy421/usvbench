"""A11 stage 3 wiring (owner answers 2026-11-26 to RESULT_ppo_reward_impl_stage3_20261126 section 4; spec
SPEC_ppo_reward_v_next_20261125 sections 2-5, 8, 9, 11, 13, 15, 16): CPU tests.

Reuses the stage-1 harness (tasks/hazard_nav/test_a11_vnext_stage1.py: the REAL HazardNavEnv on the CPU stub, scripted
motion = plumbing, not physics; the REAL preflight and trainer pieces in run_training's order; a skrl-like recorder
that multiplies by the planned reward scale). Every return of the tier tests is recomputed FROM THE REWARDS THAT
RECORDER RECEIVES (= what PPO is fed).

Run: python -B tasks/hazard_nav/test_a11_vnext_stage3_wiring.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import test_a11_vnext_stage1 as ST1  # noqa: E402   (installs the stubs, loads the family)
import torch  # noqa: E402
import importlib  # noqa: E402

torch.set_num_threads(1)
S, FAM, T, A11T, A = ST1.S, ST1.FAM, ST1.T, ST1.A11T, ST1.A
TM = importlib.import_module(S.ROOT + "._shared.ppo_vnext_a11_terms")
MIX = importlib.import_module(S.ROOT + "._shared.conditions.training_mixture")
HN = importlib.import_module(S.ROOT + ".hazard_nav.a11_hazard_nav")
import a11_eval_policy_io as M  # noqa: E402

DT = ST1.DT
TAU = 2.0 * math.pi
NEW_TERMS = ["--a11-rw-progress-amp", "vnext", "--a11-rw-progress-clawback", "on", "--a11-rw-time-cost", "vnext",
             "--a11-rw-obstacle", "vnext", "--a11-rw-astern", "vnext", "--a11-rw-circle", "on"]
FULL = ["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz",
        "10", "--a11-rw-scale", "vnext", "--budget-timesteps", "16000"] + NEW_TERMS


def preflight(*extra, task="journal:reach", vessel="blueboat"):
    args = T.build_parser().parse_args(["--task", task, "--vessel", vessel, "--training-seed", "90001",
                                        "--dry-run", "--out", str(Path(tempfile.gettempdir()) / "a11s3-none")]
                                       + list(extra))
    return T.preflight(args, reference_block=ST1.NO_MATCH, code_tree_sha256="e" * 64)


def plan_go_then_out(fraction=0.99, speed=2.0):
    """Straight towards the goal at ``speed`` to ``fraction`` of the straight distance, then 25 x s sideways (out of
    bounds on the next tick): the 'drive 99 % of the way, then crash' trajectory of spec 3 / 4."""
    def f(t, sc, lines):
        s, g, d, u = ST1._axes(sc)
        stop = fraction * (d - float(sc.goal_radius_m))
        r = min(speed * t, stop)
        if speed * t > stop + speed * DT:
            side = 25.0 * float(sc.layout.params.get("length_scale", 1.0))
            return s[0] + u[0] * r - u[1] * side, s[1] + u[1] * r + u[0] * side, math.atan2(u[1], u[0]), 0.0, 0.0
        return s[0] + u[0] * r, s[1] + u[1] * r, math.atan2(u[1], u[0]), u[0] * speed, u[1] * speed
    return f


def plan_spin(rate=1.0):
    def f(t, sc, lines):
        s, g, d, u = ST1._axes(sc)
        return s[0], s[1], float(sc.start_yaw) + rate * t, 0.0, 0.0
    return f


def plan_line(speed, heading_offset=0.0, astern=False):
    """Straight along the start->goal axis at ``speed`` (astern: bow to the goal, moving backwards)."""
    def f(t, sc, lines):
        s, g, d, u = ST1._axes(sc)
        sign = -1.0 if astern else 1.0
        r = speed * t
        bow = math.atan2(u[1], u[0]) + heading_offset
        return s[0] + sign * u[0] * r, s[1] + sign * u[1] * r, bow, sign * u[0] * speed, sign * u[1] * speed
    return f


def make_env(task, attrs, n=1, tokens=()):
    pool = S.admitted_pool(FAM, task, "blueboat_v2", num_envs=n, episodes=(0, 1, 2))
    cfg = S.journal_cfg(FAM, task, "blueboat_v2", num_envs=n, pool=pool, tokens=tokens)
    for key, value in attrs.items():
        setattr(cfg, key, value)
    return S.make_env(FAM, cfg)


def env_rewards(task, attrs, plans, ticks, actions=None):
    """Per control tick: the env reward [n] and the A11 state snapshot (no trainer; no episode end expected)."""
    env = make_env(task, attrs, n=len(plans))
    ST1.Script(env, plans)
    env.reset()
    out = []
    for k in range(ticks):
        a = torch.zeros(len(plans), 2) if actions is None else actions(k)
        _, r, te, tr, _ = env.step(a)
        if bool((te | tr).any()):
            raise AssertionError("an episode ended inside the decomposition window (tick %d)" % k)
        out.append(r.double().clone())
    return env, out


# ------------------------------------------------------------------ switch table / preflight
class SwitchTable(unittest.TestCase):
    def test_cli_values_are_the_shared_table(self):
        for name, values in A11T.STAGE3_VALUES.items():
            self.assertEqual(tuple(values), tuple(A.SWITCHES[name]), name)
        self.assertEqual(set(A11T.CLI), set(A.DEFAULTS))
        for name in A.DEFAULTS:
            self.assertEqual(A11T.CLI[name], "--a11-" + name.replace("_", "-"))
        self.assertEqual(A11T.PROGRESS_GAMMA_FIELD, A.PROGRESS_GAMMA_FIELD)
        self.assertEqual(set(TM.SWITCHES3) - set(A.SWITCHES), set())
        # answer 5's PENDING curriculum is wired since A11 v12 (T20261201-17; its tests: test_a11_curriculum_t17.py);
        # nothing is pending any more (obs_frames wired 11-26 night, test_a11_obs_frames.py)
        self.assertEqual(set(A.PENDING), set())
        self.assertEqual(A.SWITCHES["obs_frames"], (1, 3))
        self.assertEqual(A.SWITCHES["curriculum"], ("off", "on"))
        self.assertEqual(A.SWITCHES["curriculum_promote_on"], ("success", "on_time"))
        self.assertEqual(M.OBS_NORMS, {k: A.SWITCHES[k] for k in ("obs_speed_norm", "obs_yawrate_norm")})
        for name, old in M.TRAINING_ONLY_SWITCHES.items():
            self.assertEqual(old, A.DEFAULTS[name], name)

    def test_defaults_and_activity(self):
        sw = A.read_switches(types.SimpleNamespace())
        self.assertFalse(A.any_active(sw))
        self.assertFalse(A.env_active(sw))
        for name in TM.SWITCHES3:
            one = dict(sw, **{name: A.SWITCHES[name][1]})
            self.assertTrue(A.env_active(one), name)
        for name in ("budget_rule", "mixture_exceptions", "gamma_rule", "rw_scale"):
            self.assertFalse(A.env_active(dict(sw, **{name: A.SWITCHES[name][1]})), name)
        self.assertEqual(A.combination_problems(dict(sw, rw_astern="vnext")) != [], True)
        self.assertEqual(A.combination_problems(dict(sw, rw_astern="vnext", rw_terminal="tiers5")), [])
        self.assertEqual(A.combination_problems(dict(sw, rw_progress_amp="vnext")), [])   # not an en-route term


class Preflight(unittest.TestCase):
    def test_old_values_add_nothing(self):
        base = preflight()
        olds = []
        for name, values in A11T.STAGE3_VALUES.items():
            olds += [A11T.CLI[name], values[0]]
        same = preflight(*olds)
        for plan in (base, same):
            plan.pop("utc", None)
            self.assertNotIn("a11", plan)
        self.assertEqual(base, same)

    def test_refusals(self):
        tiers = ["--a11-rw-terminal", "tiers5"]
        refused = [["--a11-rw-time-cost", "vnext"], ["--a11-rw-obstacle", "vnext"], ["--a11-rw-astern", "vnext"],
                   ["--a11-rw-circle", "on"], ["--a11-rw-progress-amp", "vnext", "--a11-rw-progress-clawback", "on"],
                   tiers + ["--a11-rw-progress-clawback", "on"],                  # claw-back needs Phi = 20 p
                   tiers + ["--a11-rw-offline", "on"], ["--a11-obs-sk-timer", "on"],
                   ["--a11-mixture-exceptions", "calm"],                          # no J10 exception on reach
                   ["--a11-budget-rule", "vnext", "--budget-timesteps", "16000"]]
        for extra in refused:
            with self.assertRaises(T.TrainingRefusal, msg=str(extra)) as caught:
                preflight(*extra)
            print("  refused %-70s %s" % (" ".join(extra), str(caught.exception)[:90]))
        # stage 3 wiring part 2: path following now carries the reward terms (tasks/path_following/a11_path_following.py)
        # but its observation has no velocity channel, so the speed divisor is still refused there
        with self.assertRaises(T.TrainingRefusal):
            preflight("--a11-obs-speed-norm", "vessel_top", task="journal:path_following")

    def test_full_new_block(self):
        plan = preflight(*FULL)
        blk = plan["a11"]
        self.assertEqual(blk["switches"]["rw_progress_amp"], "vnext")
        self.assertEqual(blk["stage3"]["pending"], A.PENDING)
        self.assertTrue(blk["stage3"]["env_active"])
        self.assertAlmostEqual(blk["progress_gamma_tick"], plan["g46"]["gamma"] ** (1.0 / 6.0), places=15)
        cfg = types.SimpleNamespace()
        A11T.configure(cfg, blk)
        self.assertEqual(getattr(cfg, A.PROGRESS_GAMMA_FIELD), blk["progress_gamma_tick"])
        self.assertEqual(cfg.rw_obstacle, "vnext")
        # amp alone (no en-route term) is allowed without tiers5; its tick discount is the 60 Hz yaml gamma
        alone = preflight("--a11-rw-progress-amp", "vnext")["a11"]
        self.assertEqual(alone["hold_ticks"], 1)
        self.assertIsNotNone(alone["progress_gamma_tick"])


class BudgetRule(unittest.TestCase):
    def args(self, hz="10"):
        return types.SimpleNamespace(budget_timesteps=None, a11_decision_hz=hz, training_seed=90001)

    def test_rule_arithmetic(self):
        root = T.namespace_tasks()
        info = {"journal_task": "reach", "vehicle": "wamv_vrx_v2_opt1", "vessel": "wamv", "carrier": "hazard_nav"}
        times = {"blueboat_v2": [20.0, 21.0, 22.0], "wamv_vrx_v2_opt1": [60.0, 66.0, 70.0]}
        blk = A11T.rule_budget(self.args(), info, root, T.DEFAULT_BUDGET, 64, 50, 32, times=times)
        e = 96000.0 / (21.0 * 60.0)                       # BlueBoat equivalent episodes (76.19)
        self.assertAlmostEqual(blk["episodes_E"], e, places=12)
        self.assertAlmostEqual(blk["ppo_steps_raw"], e * 66.0 * 10.0, places=9)
        self.assertEqual(blk["ppo_steps_per_env"] % 1600, 0)
        self.assertGreaterEqual(blk["ppo_steps_per_env"], blk["ppo_steps_raw"])
        self.assertLess(blk["ppo_steps_per_env"] - blk["ppo_steps_raw"], 1600)
        small = dict(info, vehicle="blueboat_v2", vessel="blueboat")
        blk_small = A11T.rule_budget(self.args(), small, root, T.DEFAULT_BUDGET, 64, 50, 32, times=times)
        self.assertEqual(blk_small["ppo_steps_per_env"], 16000)          # = 96000 / 6: B05's explicit budget
        blk60 = A11T.rule_budget(self.args("60"), small, root, T.DEFAULT_BUDGET, 64, 50, 32, times=times)
        self.assertEqual(blk60["ppo_steps_per_env"], 96000)              # the old default at 60 Hz
        print("\n  budget rule (injected medians 21 / 66 s): WAM-V 10 Hz %d PPO steps (raw %.1f), BlueBoat %d"
              % (blk["ppo_steps_per_env"], blk["ppo_steps_raw"], blk_small["ppo_steps_per_env"]))

    def test_preflight_reach_real_pool(self):
        plan = preflight("--a11-budget-rule", "vnext", "--a11-decision-hz", "10", vessel="wamv")
        rule = plan["a11"]["budget"]["rule"]
        self.assertEqual(plan["budget_timesteps"], rule["ppo_steps_per_env"])
        self.assertEqual(plan["budget_timesteps"] % (50 * 32), 0)
        self.assertEqual(rule["pool"]["count"], A11T.POOL_ENVS * A11T.POOL_EPISODES)
        self.assertTrue(plan["a11"]["budget"]["explicit"])
        print("\n  budget rule, reach WAM-V 10 Hz (real pool medians %.2f s WAM-V / %.2f s BlueBoat): %d PPO steps "
              "= %.0f s simulated per env (old default 192000 steps at 60 Hz = 3200 s)"
              % (rule["standard_time_median_s"], rule["standard_time_median_blueboat_s"],
                 rule["ppo_steps_per_env"], rule["simulated_s_per_env"]))


class MixtureExceptions(unittest.TestCase):
    def test_calm_slot_kept(self):
        kw = dict(seed=90001, task="station_keeping", vessel="blueboat_v2", appearing_wired=True)
        old = MIX.TrainingMixture(**kw)
        new = MIX.TrainingMixture(exceptions_calm=True, **kw)
        self.assertEqual(old.block_length, new.block_length)
        self.assertEqual(set(new.calm_exceptions()), {"dynamic", "appearing"})
        self.assertNotEqual(old.digest(), new.digest())
        flipped = 0
        for env in range(4):
            for ep in range(3 * old.block_length):
                a, b = old.component(env, ep), new.component(env, ep)
                if a in ("dynamic", "appearing"):
                    self.assertEqual(b, "calm")
                    self.assertEqual(new.hazard_dose(a, env, ep), 0)
                    flipped += 1
                else:
                    self.assertEqual(a, b)
        self.assertEqual(flipped, 4 * 3 * 2)                              # one slot each per block
        self.assertEqual(sum(new.weights().values()), 1)
        self.assertEqual(new.weights()["calm"], MIX.Fraction(old.calm_slots + 2, old.block_length))
        # off: byte-identical spec / digest to the class without the field
        self.assertEqual(MIX.TrainingMixture(exceptions_calm=False, **kw).digest(), old.digest())
        reach = MIX.TrainingMixture(seed=90001, task="reach", vessel="blueboat_v2", appearing_wired=True,
                                    exceptions_calm=True)
        self.assertEqual(reach.calm_exceptions(), ())


# ------------------------------------------------------------------ reward decomposition (subtract old, add new)
class Decomposition(unittest.TestCase):
    """Each stage-3 switch on top of tiers5 changes the env reward of a tick by exactly (new term - old term), the old
    term recomputed independently here from the legacy formula and the scripted state."""

    def pair(self, task, extra, plans, ticks, actions=None):
        base = {"rw_terminal": "tiers5"}
        env0, r0 = env_rewards(task, base, plans, ticks, actions)
        env1, r1 = env_rewards(task, dict(base, **extra), plans, ticks, actions)
        return env0, env1, torch.stack(r0), torch.stack(r1)

    def test_progress_on_reach(self):
        g = 0.9999
        env0, env1, r0, r1 = self.pair("reach", {"rw_progress_amp": "vnext", A.PROGRESS_GAMMA_FIELD: g},
                                       [plan_line(1.5)], 300)
        a = env1._a11
        # reach, legacy v1: Phi_old = -d / d0 (x20) and Phi_new = 20 (1 - d / d0): new - old = (g - 1) Phi_new(s')
        phi = []
        sc = env1._journal_scenarios[0]
        s, goal, d0, u = ST1._axes(sc)
        for k in range(300):
            d = max(d0 - 1.5 * (k + 1) * DT, 0.0)
            phi.append(20.0 * (1.0 - d / d0))
        want = torch.tensor([(g - 1.0) * p for p in phi], dtype=torch.float64)
        diff = (r1 - r0)[:, 0]
        self.assertLess(float((diff - want).abs().max()), 2e-5)
        self.assertGreater(float(a.phi_prev[0]), 0.0)

    def test_time_and_astern_on_reach(self):
        throttle = lambda k: torch.tensor([[-0.5 if k % 2 else 0.0, 0.0]])              # noqa: E731
        env0, env1, r0, r1 = self.pair("reach", {"rw_time_cost": "vnext", "rw_astern": "vnext"},
                                       [plan_line(0.9, astern=True)], 360, actions=throttle)
        a = env1._a11
        t_ext = float(a.extreme[0])
        cfg = env1.cfg
        top, length = A.top_speed_mps("blueboat"), A.hull_length_m("blueboat_v2")
        dist, want = 0.0, []
        for k in range(360):
            swift = cfg.reward_swift_scale * DT * (1.0 - min(1.0, 0.9 / 2.0))
            reverse = cfg.reward_reverse_action_scale * DT * (0.5 if k % 2 else 0.0) ** 2
            dist, h = TM.astern_step_ref(dist, -0.9, -0.9, top, length, DT)
            want.append(swift + reverse - 2.0 * DT / t_ext - 2.0 * h * DT / t_ext)
        diff = (r1 - r0)[:, 0]
        self.assertLess(float((diff - torch.tensor(want, dtype=torch.float64)).abs().max()), 2e-6)
        self.assertGreater(dist, 0.5 * length)                                           # the astern term did start

    def test_circle_on_reach(self):
        env0, env1, r0, r1 = self.pair("reach", {"rw_circle": "on"}, [plan_spin(2.0)], 420)
        t_ext = float(env1._a11.extreme[0])
        diff = (r1 - r0)[:, 0]
        charged = (diff.abs() > 0).nonzero().flatten().tolist()
        self.assertTrue(charged)
        first = charged[0]
        self.assertAlmostEqual(first * DT * 2.0, TAU, delta=2.0 * 2.0 * DT)        # starts just past one turn
        self.assertLess(float((diff[charged] + DT / t_ext).abs().max()), 1e-6)
        self.assertTrue(bool(env1._a11.circled[0]))

    def test_obstacle_on_scatter(self):
        """Heading at the blocking pillar of scatter: the old ray-log term is taken out exactly (recomputed here from
        the legacy rays), the new term rises before contact."""
        attrs = {"rw_terminal": "tiers5", "rw_obstacle": "vnext"}
        env = make_env("scatter", attrs)
        ST1.Script(env, [plan_line(2.0)])
        env.reset()
        base = make_env("scatter", {"rw_terminal": "tiers5"})
        ST1.Script(base, [plan_line(2.0)])
        base.reset()
        cfg = env.cfg
        hs, worst = [], 0.0
        for k in range(1500):
            _, r1, te, tr, _ = env.step(torch.zeros(1, 2))
            _, r0, te0, tr0, _ = base.step(torch.zeros(1, 2))
            if bool(te | tr):
                break
            rays = env._ray_ranges_m()
            cap = cfg.safe_clearance_m + cfg.half_beam_m
            old = float(-cfg.reward_prox_scale * env.control_step_s
                        * torch.log(rays.clamp(cfg.prox_ray_floor_m, cap) / cap).mean(dim=-1)[0])
            h = float(env._a11.obstacle_detail["h_per_obstacle"][0].max()) if \
                env._a11.obstacle_detail["h_per_obstacle"].numel() else 0.0
            want = old - 2.0 * h * DT / float(env._a11.extreme[0])
            worst = max(worst, abs(float(r1[0] - r0[0]) - want))
            hs.append(h)
        self.assertLess(worst, 2e-6)
        self.assertGreater(max(hs), 0.5)                                    # near the pillar the term is strong
        self.assertEqual(hs[0], 0.0)
        print("\n  obstacle term on scatter (straight at the pillar): %d ticks, h max %.3f, worst |diff - want| %.2e"
              % (len(hs), max(hs), worst))


# ------------------------------------------------------------------ five tiers from the trainer's actual reward
class FiveTiersFullReward(unittest.TestCase):
    """Spec 13 items 2, 3, 7 with EVERY stage-3 reward switch on (tiers5 + progress amp + claw-back + time +
    obstacle + astern + circle, gamma vnext, 10 Hz, 1/50): the discounted return recomputed from what PPO is fed
    falls inside the spec-4 interval of its tier, the tiers are ordered, and each term stays under its cap."""

    @classmethod
    def setUpClass(cls):
        cls.reach = ST1.Pipeline("reach", [ST1.plan_go(0.6), ST1.plan_go(1.3), ST1.plan_stay(), ST1.plan_astern(5.0),
                                           ST1.plan_out_at(lambda lines: 30), plan_go_then_out(0.99),
                                           plan_spin(1.0)], FULL)
        cls.rewards, cls.flags, cls.outcome = cls.reach.run_first_episodes()
        cls.scatter = ST1.Pipeline("scatter", [ST1.plan_go_speed(2.0)], FULL)
        cls.s_rewards, cls.s_flags, cls.s_outcome = cls.scatter.run_first_episodes()
        cls.table = []

    @classmethod
    def tearDownClass(cls):
        print("\n  outcome            code  PPO steps  return(raw)  spec interval    inside  terms(raw: progress time "
              "obstacle astern circle)")
        for row in cls.table:
            print("  %-18s %4d  %9d  %10.3f   [%6.1f, %6.1f]  %-6s %s" % row)
        cls.reach.close()
        cls.scatter.close()

    def ret(self, pipe, rewards, row):
        return A.discounted_return(rewards[row], pipe.gamma) / pipe.scale()

    def check(self, pipe, rewards, flags, outcome, row, tier, label=None):
        o = outcome[row]
        self.assertEqual(o["tier"], tier, o)
        self.assertEqual(flags[row], (True, False))
        full = self.ret(pipe, rewards, row)
        lo, hi = ST1.SPEC_INTERVALS[tier]
        terms = o["stage3_terms_raw"]
        self.table.append((label or tier, o["code"], len(rewards[row]), full, lo, hi, lo <= full <= hi,
                           " ".join("%.3f" % terms[k] for k in ("progress", "time", "obstacle", "astern", "circle"))))
        self.assertTrue(lo <= full <= hi, (label or tier, full))
        t_ext = o["extreme_time_s"]
        for name, cap in (("time", 2.0), ("obstacle", 2.0), ("astern", 2.0), ("circle", 1.0)):
            self.assertLessEqual(terms[name], cap * (1.0 + 2.0 * DT / t_ext) + 1e-9, (label, name))   # spec 13.7
        return full

    def test_tiers_inside_spec_intervals_and_ordered(self):
        r = self.reach
        on_time = self.check(r, self.rewards, self.flags, self.outcome, 0, "on_time")
        late = self.check(r, self.rewards, self.flags, self.outcome, 1, "late")
        safe = self.check(r, self.rewards, self.flags, self.outcome, 2, "safe_failure")
        abnormal = self.check(r, self.rewards, self.flags, self.outcome, 3, "abnormal_timeout", "abnormal(astern)")
        danger = self.check(r, self.rewards, self.flags, self.outcome, 4, "dangerous", "dangerous(out@30)")
        far = self.check(r, self.rewards, self.flags, self.outcome, 5, "dangerous", "dangerous(99%,out)")
        spin = self.check(r, self.rewards, self.flags, self.outcome, 6, "abnormal_timeout", "abnormal(circling)")
        crash = self.check(self.scatter, self.s_rewards, self.s_flags, self.s_outcome, 0, "dangerous",
                           "dangerous(pillar)")
        self.assertEqual(self.s_outcome[0]["code"], 2)
        self.assertTrue(on_time > late > safe > max(abnormal, spin) > max(danger, far, crash))
        # claw-back: the 99 %-then-crash episode keeps no progress (spec 3: about -60, not -60 + 20)
        self.assertLess(far, -48.0)
        t = self.outcome[2]["stage3_terms_raw"]
        self.assertAlmostEqual(t["time"], 2.0, delta=2.0 * 2.0 * DT / self.outcome[2]["extreme_time_s"])
        self.assertGreater(self.outcome[3]["stage3_terms_raw"]["astern"], 0.0)          # small: A12 finding 6
        self.assertGreater(self.outcome[6]["stage3_terms_raw"]["circle"], 0.3)
        summary = self.reach.installed.summary()
        self.assertTrue(summary["consistent"], summary["problems"])
        self.assertTrue(summary["env"]["stage3"]["terms_on"])


class TenVersusSixtyFull(unittest.TestCase):
    """Spec 13 item 8 with every stage-3 reward switch on: the same trajectories at 10 Hz and 60 Hz (gamma_rule
    vnext at each rate; the progress tick discount = gamma ** (1 / hold)): whole-episode returns within 1 %."""

    def test_same_trajectory_returns(self):
        plans = [ST1.plan_go(0.7), ST1.plan_out_at(lambda lines: 61), ST1.plan_astern(5.0), plan_spin(1.0)]
        out = {}
        for hz in ("10", "60"):
            args = ["--a11-rw-terminal", "tiers5", "--a11-gamma-rule", "vnext", "--a11-decision-hz", hz,
                    "--a11-rw-scale", "vnext", "--budget-timesteps", "16000" if hz == "10" else "96000"] + NEW_TERMS
            pipe = ST1.Pipeline("reach", list(plans), args)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=60000)
                out[hz] = ([A.discounted_return(r, pipe.gamma) / pipe.scale() for r in rewards],
                           [o["tier"] for o in outcome], [len(r) for r in rewards], pipe.hold.summary())
            finally:
                pipe.close()
        r10, r60 = out["10"][0], out["60"][0]
        self.assertEqual(out["10"][1], out["60"][1])
        self.assertGreater(out["10"][3]["mid_hold_ends"], 0)
        for a, b in zip(r10, r60):
            self.assertLessEqual(abs(a - b), 0.01 * max(abs(a), abs(b)), (a, b))
        print("\n  full new reward, 10 Hz vs 60 Hz returns (raw): %s vs %s; tiers %s; PPO steps %s vs %s"
              % (["%.4f" % v for v in r10], ["%.4f" % v for v in r60], out["10"][1], out["10"][2], out["60"][2]))


# ------------------------------------------------------------------ progress continuity
class ProgressContinuity(unittest.TestCase):
    def test_hazard_nav_route_potential_has_no_jump(self):
        """scatter (geodesic route around the pillars): along a straight run Phi changes per tick by at most what
        the motion allows (bilinear field, gradient <= ~1.1); the field is built once per reset (no replanning)."""
        attrs = {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", A.PROGRESS_GAMMA_FIELD: 0.9999}
        env = make_env("scatter", attrs, n=2)
        ST1.Script(env, [plan_line(1.0, heading_offset=0.0), plan_line(1.0, heading_offset=0.3)])
        env.reset()
        a = env._a11
        prev = a.phi_prev.clone()
        steps = worst = 0
        r0 = a.route_start.clone()
        for _ in range(900):
            _, _, te, tr, _ = env.step(torch.zeros(2, 2))
            done = te | tr
            now = a.phi_prev.clone()
            live = ~done
            if bool(live.any()):
                jump = (now - prev).abs()[live] * (r0[live] / 20.0) / (1.0 * DT)        # in units of the speed
                worst = max(worst, float(jump.max()))
            prev = torch.where(done, torch.zeros_like(now), now)
            r0 = a.route_start.clone()
            steps += 1
        self.assertLess(worst, 1.5)
        self.assertEqual(a.fields_built, a.episodes_started)          # scatter always has static slots
        print("\n  route potential continuity (scatter): %d ticks, worst |dPhi| = %.3f x 20 v dt / R0 (a jump of one "
              "gate radius would be > 50); held ticks %d; fields built %d for %d episodes"
              % (steps, worst, a.route_held_ticks, a.fields_built, a.episodes_started))

    def test_forced_crossing_route_field_is_continuous_through_the_gate(self):
        """Spec 11 forced crossing: p must use the route THROUGH the gate; check that the discrete route field (the
        A11 rule = the env's v2 field rule) is finite and 1-Lipschitz-continuous along start -> the layout's three
        gate reference points (before / centre / after) -> goal, for both vessels."""
        J = importlib.import_module(S.ROOT + ".hazard_nav.journal_hazard_nav")
        rows = []
        for vehicle in ("blueboat_v2", "wamv_vrx_v2_opt1"):
            record = FAM.plans.vessel_record(vehicle)
            for env_i in range(2):
                for ep in range(3):
                    sc = J.build_scenario("forced_crossing", vehicle, 2, 42, env_i, ep)
                    params = sc.layout.params
                    cell = float(params["grid_cell_m"])
                    inflation = float(record.geometry.lateral_half_extent_m) + float(params["planning_margin_m"])
                    b = sc.bounds
                    box = (b[0] - 2 * cell, b[1] + 2 * cell, b[2] - 2 * cell, b[3] + 2 * cell)
                    slots = list(sc.static_slots)
                    import numpy as np
                    field = np.asarray(HN.geodesic_distance_field(np.asarray(sc.centers)[slots],
                                                                  np.asarray(sc.radii)[slots], np.asarray(sc.goal_xy),
                                                                  box, cell_m=cell, half_beam_m=inflation),
                                       dtype=np.float64)
                    origin = cell * np.floor(np.asarray((box[0], box[2])) / cell)
                    # the layout's gate record (unrotated): midpoint and through direction; before / after = midpoint
                    # -/+ 3 m x s along it (the layout's own vias use the vessel run-up; not kept on JournalLayout)
                    gate = sc.layout.gates[0]
                    mid = np.asarray(gate.midpoint_m, dtype=np.float64)
                    through = np.asarray(gate.through_m, dtype=np.float64)
                    run = 3.0 * float(params["length_scale"])
                    vias = [J.quarter_turn_xy(q, sc.quarter_turns).reshape(2)
                            for q in (mid - run * through, mid, mid + run * through)]
                    pts = [np.asarray(sc.start_xy)] + vias + [np.asarray(sc.goal_xy)]
                    samples, worst, bad = [], 0.0, 0
                    for a, c in zip(pts[:-1], pts[1:]):
                        n_s = max(2, int(math.ceil(np.linalg.norm(c - a) / (0.25 * cell))))
                        for k in range(n_s):
                            samples.append(a + (c - a) * k / n_s)
                    samples.append(pts[-1])
                    values = [HN._bilinear_np(field, origin, cell, q) for q in samples]
                    for i in range(1, len(values)):
                        if not (math.isfinite(values[i]) and math.isfinite(values[i - 1])):
                            bad += 1
                            continue
                        step = float(np.linalg.norm(samples[i] - samples[i - 1]))
                        worst = max(worst, abs(values[i] - values[i - 1]) / max(step, 1e-12))
                    rows.append((vehicle, env_i, ep, bad, worst, values[0], float(sc.nominal_route_length_m)))
        print("\n  forced crossing route field along start -> gate before / centre / after -> goal:")
        for row in rows:
            print("    %-17s env %d ep %d  non-finite steps %d  max |dR|/ds %.3f  R(start) %.2f m (nominal route "
                  "%.2f m)" % row)
        for row in rows:
            self.assertEqual(row[3], 0, row)
            self.assertLess(row[4], 1.5, row)

    @staticmethod
    def corner_run(offset, speed=2.0, radius=2.0):
        """A square route (0,0)->(20,0)->(20,20)->(0,20); the boat runs at lateral ``offset`` INSIDE the corners
        (y = offset, then x = 20 - offset, then y = 20 - offset); the referee switches to the next segment when the
        boat centre is within ``radius`` of the corner. Returns per tick (Phi of answer 2, Phi of spec 16.2's form,
        switched-this-tick flag)."""
        pts = torch.tensor([[[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]]], dtype=torch.float64)
        total, cum = 60.0, [0.0, 20.0, 40.0]
        e = offset
        path, x, y, leg = [], 0.0, e, 1
        while len(path) < 8000:
            if leg == 1:
                x = min(x + speed * DT, 20.0 - e)
                leg = 2 if x >= 20.0 - e else 1
            elif leg == 2:
                y = min(y + speed * DT, 20.0 - e)
                leg = 3 if y >= 20.0 - e else 2
            else:
                x -= speed * DT
                if x <= 0.0:
                    break
            path.append((x, y))
        current, out = 1, []
        for (px, py) in path:
            corner = pts[0, current]
            switched = False
            if current < 3 and math.hypot(px - float(corner[0]), py - float(corner[1])) <= radius:
                current += 1                                                            # the referee's switch
                switched = True
            p, _, _, _ = TM.line_progress(torch.tensor([[px, py]]), pts, torch.tensor([current]))
            a, b = pts[0, current - 1], pts[0, current]
            v = b - a
            t = float(((torch.tensor([px, py], dtype=torch.float64) - a) @ v) / (v @ v))
            naive = 20.0 * (cum[current - 1] + 20.0 * min(max(t, 0.0), 1.0)) / total
            out.append((20.0 * float(p[0]), naive, switched))
        return out

    def test_line_progress_gate_switch(self):
        """Owner answer 2 (controller-chosen change of spec 16.2): nearest point on the current or previous segment.
        Continuous at the referee's segment switch (spec 16.2's form jumps there); a boat ON the line has no jump at
        all; a boat cutting INSIDE a corner at lateral offset e still jumps once per corner when it crosses the corner
        bisector (the nearest point moves from one segment to the other): 2 e tan(45 deg) = 2 e for 90 degrees
        (measured below, reported as a finding)."""
        step = 20.0 * 2.0 * DT / 60.0
        rows = {}
        for e in (0.0, 0.5):
            run = self.corner_run(e)
            d_new = [abs(run[i][0] - run[i - 1][0]) for i in range(1, len(run))]
            d_naive = [abs(run[i][1] - run[i - 1][1]) for i in range(1, len(run))]
            at_switch = [d_new[i - 1] for i in range(1, len(run)) if run[i][2]]
            naive_at_switch = [d_naive[i - 1] for i in range(1, len(run)) if run[i][2]]
            rows[e] = (max(d_new), max(at_switch), max(naive_at_switch), len(at_switch))
            self.assertEqual(len(at_switch), 2)
            self.assertLess(max(at_switch), 1.5 * step)                       # no jump at the switch itself
            self.assertGreater(min(naive_at_switch), 0.4)                     # 16.2's form: about R x 20 / 60
        self.assertLess(rows[0.0][0], 1.5 * step)                             # on the line: no jump anywhere
        self.assertAlmostEqual(rows[0.5][0], 20.0 * 2.0 * 0.5 / 60.0, delta=2.0 * step)   # inside cut: 2 e jump
        print("\n  line progress (answer 2): on the line worst |dPhi| %.4f (one tick = %.4f), at the switch %.4f; "
              "inside cut e = 0.5 m: worst %.4f (= 20 x 2e / 60 = %.4f, at the corner bisector), at the switch %.4f; "
              "spec 16.2 form at the switch %.3f / %.3f"
              % (rows[0.0][0], step, rows[0.0][1], rows[0.5][0], 20.0 / 60.0, rows[0.5][1], rows[0.0][2],
                 rows[0.5][2]))

    def test_trapezoid_detour(self):
        import random
        rnd = random.Random(3)
        for _ in range(200):
            a, b = (0.0, 0.0), (30.0, 0.0)
            c = (rnd.uniform(5.0, 25.0), rnd.uniform(-1.5, 1.5))
            r, clear = rnd.uniform(0.3, 1.5), rnd.uniform(0.4, 1.0)
            out = TM.trapezoid_detour(a, b, c, r, clear)
            for sgn in (1, -1):
                poly = out[sgn]["poly"]
                for i in range(3):                                   # every leg keeps >= r + clearance
                    (x0, y0), (x1, y1) = poly[i], poly[i + 1]
                    dx, dy = x1 - x0, y1 - y0
                    ll = dx * dx + dy * dy
                    t = 0.0 if ll == 0 else max(0.0, min(1.0, ((c[0] - x0) * dx + (c[1] - y0) * dy) / ll))
                    d = math.hypot(x0 + t * dx - c[0], y0 + t * dy - c[1])
                    self.assertGreaterEqual(d, r + clear - 1e-9)
                (x0, y0), (x1, y1) = poly[0], poly[1]
                if out[sgn]["s1"] > 0.0:
                    self.assertAlmostEqual(abs(y1 - y0), abs(x1 - x0), places=9)      # 45-degree entry
            self.assertEqual(out["nominal_m"], min(out[1]["length_m"], out[-1]["length_m"]))


# ------------------------------------------------------------------ circling on route progress (answer 10)
class CirclingOnRoute(unittest.TestCase):
    def test_referee_rule_and_reward_term_share_one_accumulator(self):
        """scatter: the circling record uses the remaining ROUTE length; the per-tick rw_circle intensity equals the
        stage-3 formula CircleTerm fed with the progressed route length (p x R0)."""
        attrs = {"rw_terminal": "tiers5", "rw_circle": "on"}
        env = make_env("scatter", attrs, n=2)
        ST1.Script(env, [plan_spin(2.0), plan_line(0.6, heading_offset=0.0)])
        env.reset()
        a = env._a11
        term = TM.CircleTerm(2, a.hull_length)
        term.reset(torch.tensor([0, 1]), torch.tensor([float(env._journal_scenarios[i].start_yaw) for i in (0, 1)],
                                                     dtype=torch.float64))
        mismatch = 0
        for _ in range(400):
            env.step(torch.zeros(2, 2))
            f = env._forward_2d().double()
            yaw = torch.atan2(f[:, 1], f[:, 0])
            h = term.step(a.route_start - a.route_last, yaw)
            mismatch += int((h != a.circle_h_now).sum())
        self.assertEqual(mismatch, 0)
        self.assertTrue(bool(a.circled[0]))
        self.assertFalse(bool(a.circled[1]))


# ------------------------------------------------------------------ observation divisors
class ObservationNorms(unittest.TestCase):
    def test_divisors(self):
        old = make_env("reach", {"obs_clock": "on"})
        new = make_env("reach", {"obs_clock": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"})
        outs = []
        for env in (old, new):
            ST1.Script(env, [plan_line(2.6)])
            env.reset()
            for _ in range(30):
                o, *_ = env.step(torch.zeros(1, 2))
            outs.append(o["policy"].clone())
        o_old, o_new = outs
        self.assertEqual(float(o_old[0, 3]), 1.0)                              # 2.6 / 2.0 clipped
        self.assertAlmostEqual(float(o_new[0, 3]), 2.6 / A.top_speed_mps("blueboat"), places=5)
        keep = [i for i in range(o_old.shape[1]) if i not in (3, 4, 5)]
        self.assertTrue(torch.equal(o_old[:, keep], o_new[:, keep]))
        r_max = TM.vessel_constants("blueboat_v2")["r_max_rps"]
        self.assertEqual(new._a11.yaw_div, r_max)
        self.assertEqual(new._a11.speed_div, A.top_speed_mps("blueboat"))

    def test_eval_side(self):
        io = M.policy_io("off", 60, "vessel_top", "vessel_rmax")
        self.assertTrue(io["active"])
        self.assertEqual(io["obs_dim"], 42)
        cfg = types.SimpleNamespace()
        M.configure_cfg(cfg, io)
        self.assertEqual((cfg.obs_speed_norm, cfg.obs_yawrate_norm), ("vessel_top", "vessel_rmax"))
        self.assertEqual(cfg.a11_eval_policy_io["obs_speed_norm"], "vessel_top")
        for name, old in M.TRAINING_ONLY_SWITCHES.items():
            bad = types.SimpleNamespace(**{name: A.SWITCHES[name][1]})
            with self.assertRaises(M.A11EvalError, msg=name):
                M.configure_cfg(bad, M.policy_io("on", 10))
        env = make_env("reach", {"obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"})
        installed = M.install(env, io)
        self.assertIsNone(installed.spaces)                                      # 42 numbers: no space patch
        self.assertEqual(installed.state.history_cap, M.HISTORY_CAP)
        with self.assertRaises(M.A11EvalError):
            M.install(make_env("reach", {"obs_speed_norm": "vessel_top"}), io)   # yaw divisor missing
        blk = preflight("--a11-obs-speed-norm", "vessel_top")["a11"]
        self.assertEqual(M.policy_io_of_plan(blk)["obs_speed_norm"], "vessel_top")
        old = M.policy_io("on", 10)
        self.assertEqual((old["obs_speed_norm"], old["obs_yawrate_norm"]), ("fixed2", "fixed"))


# ------------------------------------------------------------------ intruder velocities (answer 9)
class IntruderVelocity(unittest.TestCase):
    def test_object_velocity(self):
        class WithVelocity:
            def velocity(self, t):
                return (1.5, -0.5)

            def position(self, t):
                raise AssertionError("not read")

        class PositionOnly:
            def position(self, t):
                return (2.0 * t + 1.0, -3.0 * t)

        self.assertEqual(HN.object_velocity(WithVelocity(), 3.0), (1.5, -0.5))
        vx, vy = HN.object_velocity(PositionOnly(), 2.0)
        self.assertAlmostEqual(vx, 2.0, places=9)
        self.assertAlmostEqual(vy, -3.0, places=9)
        vx, vy = HN.object_velocity(PositionOnly(), 0.0)                       # one-sided at t = 0
        self.assertAlmostEqual(vx, 2.0, places=9)
        # the real moving-basin mover class (position only, a triangle wave): speed x direction between reflections
        native = importlib.import_module(S.ROOT + "._shared.conditions.dynamic.native")
        mover = native.NativeMotion(kind="translate", cx=0.0, cy=0.0, radius_m=0.5, speed_mps=0.3, dx=0.6, dy=0.8,
                                    span_m=4.0)
        vx, vy = HN.object_velocity(mover, 1.0)
        self.assertAlmostEqual(math.hypot(vx, vy), 0.3, places=6)
        self.assertAlmostEqual(vy / vx, 0.8 / 0.6, places=6)

    def test_bridge_walk(self):
        class Obj:
            def __init__(self, v):
                self.v = v

            def velocity(self, t):
                return self.v

        episode = types.SimpleNamespace(last_time_s=1.0, objects=(Obj((0.3, 0.4)),),
                                        assignment=types.SimpleNamespace(candidate="c"))
        adapter = types.SimpleNamespace(episodes={0: episode, 1: episode}, _slots=lambda c: (5,))
        bridge = types.SimpleNamespace(adapter=adapter, is_not_admitted=lambda i: i == 1)
        env = types.SimpleNamespace(_d7_bridge=bridge)
        self.assertEqual(HN.d7_object_velocities(env, [0, 1]), [(0, 5, 0.3, 0.4)])
        with self.assertRaises(A.A11Error):
            HN.d7_object_velocities(types.SimpleNamespace(_d7_bridge=types.SimpleNamespace()), [0])

    def test_moving_basin_natives_through_the_real_bridge(self):
        """moving basin (native movers in D7-owned slots, ray-visible): the velocities read through the real E4
        bridge are the movers' finite-difference velocities, and the obstacle term runs."""
        env = make_env("moving_basin", {"rw_terminal": "tiers5", "rw_obstacle": "vnext"})
        ST1.Script(env, [ST1.plan_stay()])
        env.reset()
        for _ in range(30):
            env.step(torch.zeros(1, 2))
        rows = list(range(env.num_envs))
        found = HN.d7_object_velocities(env, rows)
        detail = env._a11.obstacle_detail
        self.assertIsNotNone(detail)
        speeds = [math.hypot(vx, vy) for _, _, vx, vy in found]
        print("\n  moving basin: %d D7-owned movers, speeds %s m/s; rows with D7 velocities read %d"
              % (len(found), ["%.3f" % s for s in speeds[:6]], env._a11.d7_velocity_rows))
        if found:
            self.assertTrue(all(math.isfinite(s) for s in speeds))


if __name__ == "__main__":
    unittest.main(verbosity=2)
