"""A11 stage 1 (spec SPEC_ppo_reward_v_next_20261125 sections 4, 6, 7, 8, 13 items 2, 3, 8): CPU tests.

The REAL HazardNavEnv on journal_test_support's stub DirectRLEnv, with the boat's motion SCRIPTED (the stub's toy
integrator is replaced by a pose / velocity schedule per row: plumbing, not physics), driven through the REAL
trainer pieces in run_training's order (scripts/ppo_vnext_a11.py install_env -> StepHold -> train_journal_ppo
StepMonitor -> TerminalSettled / TerminalGuard, or the old ppo_penalty_g77c / ppo_bootstrap_g77d) and a skrl-like
recorder that multiplies by the planned agent.rewards_shaper_scale as skrl's Runner does. Every return below is
recomputed FROM THE REWARDS THAT RECORDER RECEIVES (= what PPO is fed). The preflight is the real one.

Run: python -B tasks/hazard_nav/test_a11_vnext_stage1.py   (CPU, 1 thread)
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
import torch  # noqa: E402

torch.set_num_threads(1)
import journal_test_support as S  # noqa: E402

RESTORE = S.install_isaaclab_stubs()
FAM = S.load_family()
import train_journal_ppo as T  # noqa: E402
import ppo_vnext_a11 as A11T  # noqa: E402
import ppo_training_fixes as FX  # noqa: E402
import ppo_penalty_g77c as G77C  # noqa: E402
import ppo_bootstrap_g77d as G77D  # noqa: E402
import importlib  # noqa: E402

A = importlib.import_module(S.ROOT + "._shared.ppo_vnext_a11")
DT = FAM.plans.CONTROL_DT_S
NO_MATCH = {"id": "RE-1", "versions": {}, "match": False, "mismatches": ["cpu test"]}
VEHICLE = {"blueboat": "blueboat_v2", "wamv": "wamv_vrx_v2_opt1"}
# spec 4 intervals (raw units) under its conditions (gamma^N >= 0.8, per-step deductions <= 11, clawback on)
SPEC_INTERVALS = {"on_time": (37.0, 60.0), "late": (17.0, 35.0), "safe_failure": (-16.0, -4.0),
                  "abnormal_timeout": (-36.0, -20.0), "dangerous": (-71.0, -48.0)}


# ------------------------------------------------------------------ fake gym / skrl stand-ins
class FakeBox:
    def __init__(self, low=None, high=None, shape=(), dtype="float32"):
        self.shape, self.dtype = tuple(shape), dtype


class FakeDict:
    def __init__(self, spaces):
        self.spaces = dict(spaces)


FAKE_GYM = types.SimpleNamespace(
    __name__="fake_gym", spaces=types.SimpleNamespace(Box=FakeBox, Dict=FakeDict),
    vector=types.SimpleNamespace(utils=types.SimpleNamespace(
        batch_space=lambda s, n: FakeBox(shape=(int(n),) + tuple(s.shape)))))


class SkrlLikeAgent:
    """record_transition multiplies the reward by the agent cfg's rewards_shaper_scale (skrl Runner's shaper)."""

    def __init__(self, scale, obs_dim=42):
        self._time_limit_bootstrap = False
        self.cfg = {"rewards_shaper_scale": float(scale)}
        self.scale = float(scale)
        self.fed = []
        self.models = {"policy": torch.nn.Sequential(torch.nn.Linear(obs_dim, 4))}
        self._state_preprocessor = types.SimpleNamespace(running_mean=torch.zeros(obs_dim))

    def record_transition(self, *, rewards, terminated, truncated, **kwargs):
        self.fed.append((rewards.detach().clone() * self.scale, terminated.detach().clone(),
                         truncated.detach().clone()))


# ------------------------------------------------------------------ scripted motion
class Script:
    """Replaces FakeRobot.integrate: per row a function f(t, scenario, lines) -> (x, y, yaw, vx, vy) env-local,
    t = the episode clock at the end of the physics substep."""

    def __init__(self, env, plans):
        self.env, self.robot, self.plans = env, env.robot, dict(enumerate(plans))
        n = env.num_envs
        self.sub = [0] * n
        self.dt = float(env.physics_dt)
        original = self.robot.write_root_state_to_sim

        def write(root_state, env_ids):
            original(root_state, env_ids)
            for i in torch.as_tensor(env_ids).reshape(-1).tolist():
                self.sub[int(i)] = 0
        self.robot.write_root_state_to_sim = write
        self.robot.integrate = self.integrate

    def integrate(self, dt):
        data = self.robot.data
        pose = data.root_link_pose_w.clone()
        vel = data.root_com_vel_w.clone()
        for i in range(self.env.num_envs):
            self.sub[i] += 1
            t = self.sub[i] * self.dt
            scenario = self.env._journal_scenarios[i]
            lines = self.env._a11.lines[i] if getattr(self.env, "_a11", None) is not None else None
            x, y, yaw, vx, vy = self.plans[i](t, scenario, lines)
            origin = self.env.scene.env_origins[i]
            pose[i, 0] = origin[0] + x
            pose[i, 1] = origin[1] + y
            pose[i, 3] = math.cos(0.5 * yaw)
            pose[i, 4:6] = 0.0
            pose[i, 6] = math.sin(0.5 * yaw)
            vel[i] = torch.tensor([vx, vy, 0.0, 0.0, 0.0, 0.0])
        data.root_link_pose_w = pose
        data.root_com_vel_w = vel


def _axes(scenario):
    s = [float(v) for v in scenario.start_xy]
    g = [float(v) for v in scenario.goal_xy]
    d = math.hypot(g[0] - s[0], g[1] - s[1])
    u = ((g[0] - s[0]) / d, (g[1] - s[1]) / d)
    return s, g, d, u


def plan_stay():
    def f(t, sc, lines):
        s, g, d, u = _axes(sc)
        return s[0], s[1], math.atan2(u[1], u[0]), 0.0, 0.0
    return f


def plan_go(fraction_of_standard):
    """Straight to the goal at the speed that reaches the goal circle at fraction x T_std."""
    def f(t, sc, lines):
        s, g, d, u = _axes(sc)
        arrive = fraction_of_standard * lines["standard_time_s"]
        v = (d - 0.5 * float(sc.goal_radius_m)) / arrive
        r = min(v * t, d)
        speed = v if v * t < d else 0.0
        return s[0] + u[0] * r, s[1] + u[1] * r, math.atan2(u[1], u[0]), u[0] * speed, u[1] * speed
    return f


def plan_go_speed(speed_mps):
    def f(t, sc, lines):
        s, g, d, u = _axes(sc)
        r = min(speed_mps * t, d)
        return s[0] + u[0] * r, s[1] + u[1] * r, math.atan2(u[1], u[0]), u[0] * speed_mps, u[1] * speed_mps
    return f


def plan_teleport_goal(tick_fn):
    """Wait at the start, appear at the goal centre at control tick tick_fn(lines) (boundary trajectories)."""
    def f(t, sc, lines):
        s, g, d, u = _axes(sc)
        k = tick_fn(lines)
        if t >= k * DT - 1.0e-9:
            return g[0], g[1], math.atan2(u[1], u[0]), 0.0, 0.0
        return s[0], s[1], math.atan2(u[1], u[0]), 0.0, 0.0
    return f


def plan_astern(seconds, speed=0.5):
    """Bow towards the goal, moving backwards at speed for ``seconds``, then stopped."""
    def f(t, sc, lines):
        s, g, d, u = _axes(sc)
        r = speed * min(t, seconds)
        v = speed if t < seconds else 0.0
        return s[0] - u[0] * r, s[1] - u[1] * r, math.atan2(u[1], u[0]), -u[0] * v, -u[1] * v
    return f


def plan_out_at(tick_fn):
    """Stopped at the start, then 25 x s sideways (out of every hazard_nav bounding box) at tick tick_fn(lines)."""
    def f(t, sc, lines):
        s, g, d, u = _axes(sc)
        k = tick_fn(lines)
        side = 25.0 * float(sc.layout.params.get("length_scale", 1.0))
        if t >= k * DT - 1.0e-9:
            return s[0] - u[1] * side, s[1] + u[0] * side, math.atan2(u[1], u[0]), 0.0, 0.0
        return s[0], s[1], math.atan2(u[1], u[0]), 0.0, 0.0
    return f


def tick_last_on_time(lines):
    return int(math.floor(lines["standard_time_s"] / DT + 1.0e-9))


def tick_first_late(lines):
    return tick_last_on_time(lines) + 1


def tick_deadline(lines):
    return int(round(lines["episode_deadline_s"] / DT))


# ------------------------------------------------------------------ pipeline (run_training's order)
class Pipeline:
    def __init__(self, task, plans, a11_args, *, vessel="blueboat", num_envs=None, terminal="tiers5_pieces"):
        n = len(plans) if num_envs is None else num_envs
        args = T.build_parser().parse_args(
            ["--task", "journal:" + task, "--vessel", vessel, "--training-seed", "90001", "--dry-run",
             "--out", str(Path(tempfile.gettempdir()) / "a11-never-created")] + list(a11_args))
        self.plan = T.preflight(args, reference_block=NO_MATCH, code_tree_sha256="e" * 64)
        blk = self.plan.get("a11")
        vehicle = VEHICLE[vessel]
        pool = S.admitted_pool(FAM, task, vehicle, num_envs=n, episodes=(0, 1, 2))
        cfg = S.journal_cfg(FAM, task, vehicle, num_envs=n, pool=pool)
        A11T.configure(cfg, blk)
        self.cfg = cfg
        self.env = env = S.make_env(FAM, cfg)
        self.script = Script(env, plans)
        env.single_observation_space = FakeDict({"policy": FakeBox(shape=(42,))})
        env.observation_space = FakeDict({"policy": FakeBox(shape=(n, 42))})
        self.installed = A11T.install_env(env, self.plan, gym=FAKE_GYM)
        self.tmp = tempfile.TemporaryDirectory(prefix="a11-test-")

        def skrl_step(actions):
            obs, rew, te, tr, extras = env.step(actions)
            return obs["policy"], rew.view(-1, 1), te.view(-1, 1), tr.view(-1, 1), extras
        self.wrapped = types.SimpleNamespace(num_envs=n, step=skrl_step)
        self.hold = A11T.install_step(self.wrapped, env, self.plan)
        if self.installed is not None:
            self.installed.step = self.hold
        tiers5 = A11T.tiers5(self.plan)
        code9 = float(blk["code9_reward"]) if tiers5 else -float(cfg.reward_contact_entry_penalty)
        plan = dict(self.plan, budget_timesteps=10 ** 9, num_envs=n, code9_reward=code9, code9_source=None)
        self.monitor = T.StepMonitor(self.wrapped, env, plan, self.tmp.name, lambda: None)
        scale = blk["reward_scale"]["value"] if blk is not None else 1.0
        obs_dim = blk["obs_dim"] if blk is not None else 42
        self.agent = SkrlLikeAgent(scale, obs_dim)
        g44 = {"failure": None, "freeze": None, "floor": None}
        if tiers5:
            self.penalty = A11T.install_penalty(g44, n, FX.FAILURE_CODES)
            self.guard = A11T.install_guard(self.agent, env)
            self.installed.penalty, self.installed.guard = self.penalty, self.guard
        else:
            self.penalty = G77C.install(g44, env, cfg, "hazard_nav", n, FX.FAILURE_CODES)
            self.guard = G77D.install(self.agent, env)
        if self.hold is not None:
            self.hold.attach_penalty(g44["failure"])
        self.monitor.g44 = g44
        if self.installed is not None:
            self.installed.check_agent(self.agent)
        self.gamma = float(self.plan["g46"]["gamma"])
        self.terminal_ticks = []                     # (row, tick within the episode, terminal value) from the env
        if env._a11 is not None and env._a11.tiers5:
            inner = env._get_rewards

            def spy():
                out = inner()
                for i in (env._a11.terminal_now != 0).nonzero().flatten().tolist():
                    self.terminal_ticks.append((i, int(env.episode_length_buf[i]), float(env._a11.terminal_now[i])))
                return out
            env._get_rewards = spy

    def run_first_episodes(self, max_steps=5000):
        """Every row's FIRST episode: the PPO-fed (scaled) rewards per step, the done flags, the env outcome."""
        env = self.env
        env.reset()
        n = env.num_envs
        rewards = [[] for _ in range(n)]
        flags = [None] * n
        outcome = [None] * n
        actions = torch.zeros((n, 2))
        for _ in range(max_steps):
            out = self.wrapped.step(actions)                     # StepMonitor.step -> StepHold.step -> env ticks
            self.agent.record_transition(states=None, actions=actions, rewards=out[1], next_states=None,
                                         terminated=out[2], truncated=out[3], infos=None, timestep=0, timesteps=1)
            fed, term, trunc = self.agent.fed[-1]
            for i in range(n):
                if flags[i] is not None:
                    continue
                rewards[i].append(float(fed.reshape(-1)[i]))
                if bool(term.reshape(-1)[i]) or bool(trunc.reshape(-1)[i]):
                    flags[i] = (bool(term.reshape(-1)[i]), bool(trunc.reshape(-1)[i]))
                    if env._a11 is not None and env._a11.tiers5:
                        outcome[i] = dict(env._a11.last_outcome[i])
                    outcome[i] = outcome[i] or {}
                    outcome[i]["code"] = env.a11_macro_termination_codes[i] if hasattr(
                        env, "a11_macro_termination_codes") else int(env.termination_reason[i])
            if all(f is not None for f in flags):
                break
        self.monitor.close()
        return rewards, flags, outcome

    def scale(self):
        blk = self.plan.get("a11")
        return blk["reward_scale"]["value"] if blk is not None else 1.0

    def terminal_part(self, row):
        """Discounted terminal contribution in PPO units: gamma_tick^(tick-1) x value x scale (first episode)."""
        ticks = int(self.plan["a11"]["hold_ticks"])
        gamma_tick = self.gamma ** (1.0 / ticks)
        for i, tick, value in self.terminal_ticks:
            if i == row:
                return gamma_tick ** (tick - 1) * value * self.scale()
        return None

    def close(self):
        self.monitor.close()
        self.tmp.cleanup()


# stage 2: the 1/50 scale is its own switch (--a11-rw-scale; stage 1 tied it to tiers5, so these stage-1 tests keep
# it on for the tiers5 lists) and a 10 Hz run needs an explicit PPO step budget (controller decisions 2026-11-26)
B05_NEW = ["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext",
           "--a11-decision-hz", "10", "--a11-rw-scale", "vnext", "--budget-timesteps", "16000"]
B05_OLD = ["--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz", "10",
           "--budget-timesteps", "16000"]


def returns_of(pipe, rewards):
    return [A.discounted_return(r, pipe.gamma) for r in rewards]


# ------------------------------------------------------------------ tests
class FiveOutcomes(unittest.TestCase):
    """Spec 13 item 2: one episode per outcome, return recomputed from what PPO is fed."""

    @classmethod
    def setUpClass(cls):
        reach = Pipeline("reach", [plan_go(0.6), plan_go(1.3), plan_stay(), plan_astern(4.0),
                                   plan_out_at(lambda lines: 30)], B05_NEW)
        cls.reach = reach
        cls.rewards, cls.flags, cls.outcome = reach.run_first_episodes()
        scatter = Pipeline("scatter", [plan_go_speed(2.0)], B05_NEW)
        cls.scatter = scatter
        cls.s_rewards, cls.s_flags, cls.s_outcome = scatter.run_first_episodes()
        cls.table = []

    @classmethod
    def tearDownClass(cls):
        print("\n  outcome            code  ticks  return(raw)  terminal part(raw)  spec interval   inside")
        for row in cls.table:
            print("  %-18s %4d  %5d  %10.3f  %17.3f   [%6.1f, %6.1f]  %s" % row)
        cls.reach.close()
        cls.scatter.close()

    def check(self, pipe, rewards, flags, outcome, row, tier):
        scale = pipe.scale()
        self.assertEqual(outcome[row]["tier"], tier, outcome[row])
        self.assertEqual(flags[row], (True, False))                          # every end reaches skrl terminated
        full = A.discounted_return(rewards[row], pipe.gamma) / scale
        part = pipe.terminal_part(row) / scale
        value = A.tier_value(tier, 60.0)
        lo, hi = sorted((0.8 * value, value))
        self.assertTrue(lo - 1e-6 <= part <= hi + 1e-6, (tier, part))          # gamma^N >= 0.8 at the episode end
        spec = SPEC_INTERVALS[tier]
        type(self).table.append((tier, outcome[row]["code"], len(rewards[row]), full, part, spec[0], spec[1],
                                 spec[0] <= full <= spec[1]))
        return full

    def test_five_outcomes_and_order(self):
        r = self.reach
        on_time = self.check(r, self.rewards, self.flags, self.outcome, 0, "on_time")
        late = self.check(r, self.rewards, self.flags, self.outcome, 1, "late")
        safe = self.check(r, self.rewards, self.flags, self.outcome, 2, "safe_failure")
        abnormal = self.check(r, self.rewards, self.flags, self.outcome, 3, "abnormal_timeout")
        danger = self.check(r, self.rewards, self.flags, self.outcome, 4, "dangerous")
        crash = self.check(self.scatter, self.s_rewards, self.s_flags, self.s_outcome, 0, "dangerous")
        self.assertEqual(self.outcome[4]["code"], 4)                          # out of bounds
        self.assertEqual(self.s_outcome[0]["code"], 2)                        # collision (scatter blocking pillar)
        self.assertEqual(self.outcome[2]["code"], 3)                          # timeout at the extreme time
        self.assertGreater(self.outcome[3]["longest_astern_s"], 3.0)
        self.assertLess(self.outcome[2]["longest_astern_s"], 1e-9)
        self.assertTrue(on_time > late > safe > abnormal > max(danger, crash))
        # the episode really ends at the applied extreme time (tiers5)
        self.assertEqual(len(self.rewards[2]), math.ceil(tick_deadline(self.outcome_lines(2)) / 6))
        # the trainer added nothing: no top-up, no bootstrap
        self.assertEqual(self.reach.penalty.summary()["rows_penalised"], 0)
        self.assertFalse(self.reach.agent._time_limit_bootstrap)
        self.assertEqual(self.reach.guard.summary()["mismatches"], 0)
        summary = self.reach.installed.summary()                              # the ppo_fix 'a11_vnext' entry
        self.assertTrue(summary["consistent"], summary["problems"])
        self.assertGreater(summary["env"]["outcomes"]["on_time"], 0)

    def outcome_lines(self, row):
        o = self.outcome[row]
        return {"episode_deadline_s": o["episode_deadline_s"]}

    def test_safe_and_abnormal_and_dangerous_returns_inside_spec_intervals(self):
        """With no progress made, stage-1 returns of these three tiers fall in the spec-4 intervals."""
        for row, tier in ((2, "safe_failure"), (3, "abnormal_timeout"), (4, "dangerous")):
            full = A.discounted_return(self.rewards[row], self.reach.gamma) / self.reach.scale()
            lo, hi = SPEC_INTERVALS[tier]
            self.assertTrue(lo <= full <= hi, (tier, full))


class Boundaries(unittest.TestCase):
    """Spec 13 item 3: slowest on-time, fastest late, crash on the last step."""

    def test_boundaries(self):
        pipe = Pipeline("reach", [plan_teleport_goal(tick_last_on_time), plan_teleport_goal(tick_first_late),
                                  plan_out_at(tick_deadline)], B05_NEW)
        try:
            rewards, flags, outcome = pipe.run_first_episodes()
            o = outcome
            self.assertEqual(o[0]["tier"], "on_time", o[0])
            self.assertLessEqual(o[0]["time_to_success_s"], o[0]["standard_time_s"])
            self.assertGreater(o[0]["time_to_success_s"] + DT, o[0]["standard_time_s"])
            self.assertEqual(o[1]["tier"], "late", o[1])
            self.assertGreater(o[1]["time_to_success_s"], o[1]["standard_time_s"])
            self.assertLess(o[1]["time_to_success_s"] - DT, o[1]["standard_time_s"])
            self.assertEqual(o[2]["tier"], "dangerous", o[2])
            self.assertEqual(o[2]["code"], 4)
            ticks = tick_deadline(o[2])
            self.assertEqual(len(rewards[2]), math.ceil(ticks / 6))           # ended on the deadline tick
            values = [A.discounted_return(r, pipe.gamma) / pipe.scale() for r in rewards]
            self.assertGreater(values[0], values[1])                          # one tick later: tier drops 60 -> 35
            self.assertGreater(values[0] - values[1], 20.0)
            self.assertLess(values[2], -40.0)
            print("\n  boundary returns (raw): slowest on-time %.3f, fastest late %.3f, crash on last step %.3f"
                  % tuple(values))
        finally:
            pipe.close()


class TenVersusSixty(unittest.TestCase):
    """Spec 13 item 8: the same trajectory at 10 Hz and 60 Hz (gamma_rule vnext at each rate): whole-episode
    returns within 1 %. Includes an episode ending inside a hold (stops at once)."""

    def test_same_trajectory_returns(self):
        plans = [plan_go(0.7), plan_out_at(lambda lines: 61), plan_astern(4.0)]
        out = {}
        for hz in ("10", "60"):
            args = ["--a11-rw-terminal", "tiers5", "--a11-gamma-rule", "vnext", "--a11-decision-hz", hz,
                    "--a11-rw-scale", "vnext", "--budget-timesteps", "16000" if hz == "10" else "96000"]
            pipe = Pipeline("reach", list(plans), args)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=4000)
                out[hz] = ([A.discounted_return(r, pipe.gamma) / pipe.scale() for r in rewards],
                           [o["tier"] for o in outcome], [len(r) for r in rewards], pipe.hold.summary())
            finally:
                pipe.close()
        r10, r60 = out["10"][0], out["60"][0]
        self.assertEqual(out["10"][1], out["60"][1])
        self.assertGreater(out["10"][3]["mid_hold_ends"], 0)                  # tick 61 is inside a hold
        for a, b in zip(r10, r60):
            self.assertLessEqual(abs(a - b), 0.01 * max(abs(a), abs(b)), (a, b))
        print("\n  10 Hz vs 60 Hz returns (raw): %s vs %s; PPO steps %s vs %s"
              % (["%.4f" % v for v in r10], ["%.4f" % v for v in r60], out["10"][2], out["60"][2]))


class OldTerminalWithHold(unittest.TestCase):
    """B05 arm A (rw_terminal old + hold): ppo_penalty_g77c charges a failure ONCE even when the row ends inside a
    hold, and ppo_bootstrap_g77d sees the latched codes (timeout <-> truncated)."""

    def test_flat_penalty_once_and_bootstrap_codes(self):
        # scatter: row 0 drives into the blocking pillar (collision; the v1 env charges the contact entry itself
        # when the pose clearance turns negative), row 1 leaves the box at tick 61 (inside a hold; never env-charged),
        # row 2 stays until the OLD deadline (timeout -> truncated, bootstrapped)
        pipe = Pipeline("scatter", [plan_go_speed(2.0), plan_out_at(lambda lines: 61), plan_stay()], B05_OLD)
        try:
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=1000)
            self.assertEqual([outcome[i]["code"] for i in range(3)], [2, 4, 3])
            self.assertEqual(flags[:2], [(True, False), (True, False)])
            self.assertEqual(flags[2], (False, True))                         # old: timeout stays truncated
            summary = pipe.penalty.summary()
            charged = summary["per_code_env_already_charged"]
            per_code = summary["per_code"]
            self.assertEqual(summary["rows_penalised"], sum(per_code.values()))
            self.assertEqual(summary["wrapper_topups"], summary["rows_penalised"] - sum(charged.values()))
            self.assertNotIn("4", charged)                                    # out of bounds: never env-charged
            self.assertTrue(pipe.agent._time_limit_bootstrap)                 # old: bootstrap on
            self.assertEqual(pipe.guard.mismatches, 0)
            self.assertGreater(pipe.guard.rows_timeout, 0)
            # each failure step carries exactly ONE -25 (raw) plus small shaping (a lost latch would make it -50)
            for row in (0, 1):
                self.assertLess(rewards[row][-1], -23.0, row)
                self.assertGreater(rewards[row][-1], -28.0, row)
            print("\n  old terminal + 10 Hz hold: failure-step rewards %.3f (collision), %.3f (out of bounds); "
                  "g77c %s" % (rewards[0][-1], rewards[1][-1], {k: summary[k] for k in
                                                               ("per_code", "per_code_env_already_charged")}))
        finally:
            pipe.close()


class ClockAndDeadline(unittest.TestCase):
    def test_clock_values_and_extreme_deadline(self):
        pipe = Pipeline("reach", [plan_stay(), plan_stay()], B05_NEW)
        try:
            env = pipe.env
            obs, _ = env.reset()
            self.assertEqual(tuple(obs["policy"].shape), (2, 44))
            self.assertTrue(torch.equal(obs["policy"][:, -2:], torch.ones(2, 2)))
            lines = env._a11.lines[0]
            k = tick_last_on_time(lines)
            for _ in range(k):
                o, *_ = env.step(torch.zeros(2, 2))
            t = k * DT
            expect = [(lines["standard_time_s"] - t) / lines["standard_time_s"],
                      (lines["extreme_time_s"] - t) / lines["extreme_time_s"]]
            self.assertAlmostEqual(float(o["policy"][0, -2]), expect[0], places=6)
            self.assertAlmostEqual(float(o["policy"][0, -1]), expect[1], places=6)
            self.assertLessEqual(lines["episode_deadline_s"], lines["frozen_deadline_s"])
            self.assertGreaterEqual(lines["episode_deadline_s"] + 1e-9, lines["extreme_time_s"])
            self.assertLess(lines["episode_deadline_s"] - DT, lines["extreme_time_s"])
            self.assertEqual(float(env._journal_twin.deadline[0]), lines["episode_deadline_s"])
        finally:
            pipe.close()

    def test_wamv_extreme_capped_at_frozen_deadline(self):
        cfg_lines = A.episode_lines("reach", "wamv_vrx_v2_opt1", 200.0, [("current", 4)], A.referee.load_table())
        self.assertTrue(cfg_lines["extreme_capped"])
        self.assertEqual(cfg_lines["extreme_time_s"], 200.0)
        self.assertEqual(A.extreme_deadline(cfg_lines["extreme_time_s"], 200.0, DT), 200.0)


class ClockOnlyAndAstern(unittest.TestCase):
    def test_obs_clock_alone_leaves_reward_and_42_numbers_bit_identical(self):
        def run(clock):
            pool = S.admitted_pool(FAM, "scatter", "blueboat_v2", num_envs=2, episodes=(0, 1, 2))
            cfg = S.journal_cfg(FAM, "scatter", "blueboat_v2", num_envs=2, pool=pool)
            if clock:
                cfg.obs_clock = "on"
            env = S.make_env(FAM, cfg)
            gen = torch.Generator().manual_seed(7)
            obs, _ = env.reset()
            out = [obs["policy"][:, :42].clone()]
            for _ in range(300):
                a = torch.rand((2, 2), generator=gen) * 2 - 1
                a[:, 0] = 0.5 + 0.5 * a[:, 0].abs()
                o, r, te, tr, _ = env.step(a)
                out += [o["policy"][:, :42].clone(), r.clone(), te.clone(), tr.clone()]
            return out, env
        old, _ = run(False)
        new, env = run(True)
        for x, y in zip(old, new):
            self.assertTrue(torch.equal(x, y))
        self.assertGreater(env._a11.reward_calls, 0)

    def test_drift_backwards_with_the_current_is_not_astern(self):
        """总待办 1.7: bow against the current, carried backwards over ground but moving ahead through the water ->
        not astern; the same ground motion in calm water is astern."""
        longest = {}
        for name, tokens in (("current", ("current=D3",)), ("calm", ())):
            pool = S.admitted_pool(FAM, "reach", "blueboat_v2", num_envs=1, episodes=(0, 1))
            cfg = S.journal_cfg(FAM, "reach", "blueboat_v2", tokens=tokens, num_envs=1)
            cfg.journal_d7_pool = pool
            cfg.rw_terminal = "tiers5"
            env = S.make_env(FAM, cfg)
            env.reset()
            c = env._conditions.current_velocity_world()[0, :2].double()
            speed = float(c.norm())
            if name == "current":
                self.assertGreater(0.6 * speed, A.ASTERN_SPEED_FRACTION * A.top_speed_mps("blueboat"))
                drift = (0.6 * c).tolist()
                bow = (-c / speed).tolist()
            else:
                drift, bow = longest["drift"], longest["bow"]
            longest["drift"], longest["bow"] = drift, bow

            def plan(t, sc, lines, drift=drift, bow=bow):
                s = [float(v) for v in sc.start_xy]
                return (s[0] + drift[0] * t, s[1] + drift[1] * t, math.atan2(bow[1], bow[0]), drift[0], drift[1])
            Script(env, [plan])
            for _ in range(int(5.0 / DT)):
                env.step(torch.zeros(1, 2))
            longest[name] = float(env._a11.astern_longest[0])
        self.assertEqual(longest["current"], 0.0)
        self.assertGreater(longest["calm"], 4.9)


class Rules(unittest.TestCase):
    def test_tier_order_rules(self):
        verdict_on = {"success_vnext": True, "on_time": True}
        verdict_late = {"success_vnext": True, "on_time": False, "late": True}
        no = {"success_vnext": False}
        self.assertEqual(A.terminal_tier(2, verdict_on, 0.0, 3.0), "dangerous")        # danger first
        self.assertEqual(A.terminal_tier(1, verdict_on, 9.0, 3.0), "on_time")         # success before abnormal
        self.assertEqual(A.terminal_tier(1, verdict_late, 0.0, 3.0), "late")
        self.assertEqual(A.terminal_tier(3, no, 3.5, 3.0), "abnormal_timeout")
        self.assertEqual(A.terminal_tier(3, no, 3.0, 3.0), "safe_failure")             # > N, not >=
        self.assertEqual(A.terminal_tier(1, no, 0.0, 3.0), "safe_failure")             # success after T_ext
        self.assertEqual(A.tier_value("dangerous", 157.0), -157.0)
        for code in A.DANGER_CODES:
            self.assertEqual(A.terminal_tier(code, verdict_on, 0.0, 3.0), "dangerous")

    def test_gamma_table_every_hazard_nav_task_and_vessel(self):
        table = A.referee.load_table()
        print("\n  gamma_rule vnext (10 Hz / 60 Hz):")
        for task in A.STAGE1_TASKS:
            for vessel, vehicle in VEHICLE.items():
                plan = FAM.plans.plan_class(task, vehicle)(2)
                g10 = A.gamma_vnext(task, vehicle, plan.max_deadline_s, 10, table)
                g60 = A.gamma_vnext(task, vehicle, plan.max_deadline_s, 60, table)
                self.assertAlmostEqual(g10["gamma"] ** g10["N"], 0.8, places=12)
                self.assertAlmostEqual(g10["gamma"] ** (1.0 / 6.0), g60["gamma"], places=12)   # same per second
                self.assertEqual(g10["k_extreme_max"], 5.4 if task == "fortress" else 5.3)
                print("    %-16s %-9s T_ext_max %7.2f s  gamma10 %.7f  gamma60 %.8f"
                      % (task, vessel, g10["extreme_time_max_s"], g10["gamma"], g60["gamma"]))

    def test_switch_validation(self):
        self.assertEqual(A.read_switches(types.SimpleNamespace()), dict(A.DEFAULTS, rw_terminal_dangerous=60.0))
        for name, bad in (("rw_terminal", "new"), ("obs_clock", True), ("decision_hz", 30), ("gamma_rule", None)):
            with self.assertRaises(A.A11Error):
                A.read_switches(types.SimpleNamespace(**{name: bad}))
        with self.assertRaises(A.A11Error):
            A.read_switches(types.SimpleNamespace(rw_terminal_dangerous=-1.0))


class Preflight(unittest.TestCase):
    def plan(self, *extra, task="journal:reach"):
        args = T.build_parser().parse_args(["--task", task, "--vessel", "blueboat", "--training-seed", "90001",
                                            "--dry-run", "--out", str(Path(tempfile.gettempdir()) / "a11-none")]
                                           + list(extra))
        return T.preflight(args, reference_block=NO_MATCH, code_tree_sha256="e" * 64)

    def test_old_values_add_nothing(self):
        base = self.plan()
        same = self.plan("--a11-rw-terminal", "old", "--a11-obs-clock", "off", "--a11-gamma-rule", "old",
                         "--a11-decision-hz", "60")
        for plan in (base, same):
            self.assertNotIn("a11", plan)
            self.assertNotIn("g77s6", plan)
        for key in ("agent", "g46", "g77s26", "code9"):
            self.assertEqual(base[key], same[key])

    def test_new_values_and_refusals(self):
        plan = self.plan(*B05_NEW)
        self.assertEqual(plan["a11"]["reward_scale"]["value"], 0.02)
        self.assertEqual(plan["g46"]["gamma"], plan["a11"]["gamma_vnext"]["gamma"])
        self.assertEqual(plan["g77s6"]["gamma"], plan["a11"]["gamma_vnext"]["gamma"])
        self.assertEqual(plan["g77s6"]["lambda"], 0.99)                       # lambda untouched
        self.assertEqual(plan["a11"]["hold_ticks"], 6)
        # stage 3 wiring part 2: path following carries tiers5; path hazard too since RESULT_path_hazard_uncap_a11_
        # 20261126 (referee lines); since A11 v11 (T20261201-05) it carries the en-route time cost too, which is still
        # refused without tiers5 (answer 8)
        ph = self.plan("--a11-rw-terminal", "tiers5", "--a11-rw-time-cost", "vnext", task="journal:path_hazard")
        self.assertEqual(ph["a11"]["switches"]["rw_terminal"], "tiers5")
        self.assertEqual(ph["a11"]["switches"]["rw_time_cost"], "vnext")
        refused = [("--a11-rw-time-cost", "vnext", "--task-override", "journal:path_hazard"),
                   ("--a11-rw-dangerous", "157"),
                   ("--a11-gamma-rule", "vnext", "--g77s6-discount-factor", "0.99"),
                   ("--a11-obs-clock", "on", "--g77s22-memory-obs")]
        for extra in refused:
            extra = list(extra)
            task = "journal:reach"
            if "--task-override" in extra:
                task = extra[extra.index("--task-override") + 1]
                extra = extra[:extra.index("--task-override")]
            with self.assertRaises(T.TrainingRefusal, msg=str(extra)):
                self.plan(*extra, task=task)
        ok = self.plan("--a11-rw-terminal", "tiers5", "--a11-rw-dangerous", "157")
        self.assertEqual(ok["a11"]["code9_reward"], -157.0)

    def test_training_record_accepts_the_a11_code9_replacement_only_as_stated(self):
        """ppo_training_record.validate: under tiers5 the code-9 replacement is -rw_terminal_dangerous (source
        a11_override); any other value is refused; without the override the old rule (-25) is unchanged."""
        R = T.R
        plan = self.plan(*B05_NEW)

        def record(reward, source):
            rec = {name: None for name in R.RECORD_FIELDS}
            rec.update(schema=R.SCHEMA, arm="mixture", purpose="training_smoke", vessel="blueboat",
                       status="completed", training_seed=90001, budget_timesteps=96000, completed_timesteps=96000,
                       num_envs=64, rollouts=32, iterations=3000, concurrency=1, registry=plan["registry"],
                       candidate_index=None, release=None, preflight_sha256="a" * 64, carrier_family="hazard_nav",
                       nonfinite_terminal={"termination_code": 9, "replacement_reward": reward, "rows_replaced": 0,
                                           "per_component": {}, "replacement_source": source,
                                           "alarm": R.code9_alarm_block(), "episodes_finished": 10})
            return rec
        base = {"carrier": "hazard_nav", "field": "reward_contact_entry_penalty", "cfg_value": 25.0,
                "value_rule": "-env_cfg.reward_contact_entry_penalty"}
        a11 = dict(base, a11_override={"field": "rw_terminal_dangerous", "value": 60.0, "rule": "x"})
        for reward, source, accepted in ((-60.0, a11, True), (-25.0, a11, False), (-25.0, base, True),
                                         (-60.0, base, False)):
            with self.assertRaises(R.RecordError) as caught:
                R.validate(record(reward, source))
            about_code9 = "code-9 replacement" in str(caught.exception)
            self.assertEqual(about_code9, not accepted, (reward, str(caught.exception)))

    def test_training_record_tiers5_override_wins_for_a_family_without_penalty(self):
        """D02 PF: path_following / station_keeping have no termination-penalty field; under tiers5 their code-9
        row is still the dangerous tier (-rw_terminal_dangerous). Without the override the 0.0 rule is unchanged."""
        R = T.R
        plan = self.plan(*B05_NEW)

        def record(carrier, reward, source):
            rec = {name: None for name in R.RECORD_FIELDS}
            rec.update(schema=R.SCHEMA, arm="mixture", purpose="training_smoke", vessel="blueboat",
                       status="completed", training_seed=90001, budget_timesteps=96000, completed_timesteps=96000,
                       num_envs=64, rollouts=32, iterations=3000, concurrency=1, registry=plan["registry"],
                       candidate_index=None, release=None, preflight_sha256="a" * 64, carrier_family=carrier,
                       nonfinite_terminal={"termination_code": 9, "replacement_reward": reward, "rows_replaced": 0,
                                           "per_component": {}, "replacement_source": source,
                                           "alarm": R.code9_alarm_block(), "episodes_finished": 10})
            return rec
        for carrier in ("path_following", "station_keeping"):
            base = {"carrier": carrier, "field": None, "cfg_value": None, "value_rule": "0.0"}
            a11 = dict(base, a11_override={"field": "rw_terminal_dangerous", "value": 60.0, "rule": "x"})
            for reward, source, accepted in ((-60.0, a11, True), (0.0, a11, False), (0.0, base, True),
                                             (-60.0, base, False)):
                with self.assertRaises(R.RecordError) as caught:
                    R.validate(record(carrier, reward, source))
                msg = str(caught.exception)
                about_code9 = "code-9 replacement" in msg or "termination penalty replaces" in msg
                self.assertEqual(about_code9, not accepted, (carrier, reward, msg))


if __name__ == "__main__":
    unittest.main(verbosity=2)
