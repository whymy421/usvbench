"""A11 stage 2 (controller decisions 2026-11-26: rw_scale split, circling, B05 budget; the evaluation side of the
policy IO): CPU tests. Reuses the stage-1 harness (tasks/hazard_nav/test_a11_vnext_stage1.py: the REAL HazardNavEnv on
the CPU stub, scripted motion, the REAL trainer pieces). Scripted motion is plumbing, not physics.

Run: python -B tasks/hazard_nav/test_a11_vnext_stage2.py   (CPU, 1 thread)
"""
from __future__ import annotations

import copy
import hashlib
import json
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

torch.set_num_threads(1)
S, FAM, T, A11T, A = ST1.S, ST1.FAM, ST1.T, ST1.A11T, ST1.A
import a11_eval_policy_io as M  # noqa: E402
import a11_eval_launch as L  # noqa: E402
import ppo_checkpoint_eval as PCE  # noqa: E402
import ppo_memory_g77s22 as G77S22  # noqa: E402
import cert_v3  # noqa: E402

DT = ST1.DT
TAU = 2.0 * math.pi
B05_COMMON = ["--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz", "10",
              "--a11-rw-scale", "old", "--budget-timesteps", "16000"]
B05_ARM_OLD = ["--a11-rw-terminal", "old"] + B05_COMMON
B05_ARM_TIERS5 = ["--a11-rw-terminal", "tiers5"] + B05_COMMON


def preflight(*extra, task="journal:reach", seed="90001"):
    args = T.build_parser().parse_args(["--task", task, "--vessel", "blueboat", "--training-seed", seed,
                                        "--dry-run", "--out", str(Path(tempfile.gettempdir()) / "a11s2-none")]
                                       + list(extra))
    return T.preflight(args, reference_block=ST1.NO_MATCH, code_tree_sha256="e" * 64)


# ------------------------------------------------------------------ scripted yaw plans
def plan_spin(rate=2.0, start_after=0.0):
    """Stopped at the start, yaw = heading-to-goal + rate x (t - start_after) (turning in place)."""
    def f(t, sc, lines):
        s, g, d, u = ST1._axes(sc)
        return s[0], s[1], float(sc.start_yaw) + rate * max(0.0, t - start_after), 0.0, 0.0
    return f


def plan_uturn_then_stop(seconds=1.5):
    """Bow turned by 180 deg over ``seconds`` at the start (a start U-turn), then still."""
    def f(t, sc, lines):
        s, g, d, u = ST1._axes(sc)
        base = float(sc.start_yaw)
        return s[0], s[1], base + math.pi * min(t, seconds) / seconds, 0.0, 0.0
    return f


def plan_orbit_half(radius=3.0, speed=1.5):
    """Half a circle around a point 3 m to the side of the start (bow along the motion), then still."""
    def f(t, sc, lines):
        s, g, d, u = ST1._axes(sc)
        n = (-u[1], u[0])
        cx, cy = s[0] + n[0] * radius, s[1] + n[1] * radius
        phi = min(speed * t / radius, math.pi)
        a0 = math.atan2(-n[1], -n[0])
        ang = a0 + phi
        x, y = cx + radius * math.cos(ang), cy + radius * math.sin(ang)
        moving = speed * t / radius < math.pi
        heading = ang + 0.5 * math.pi
        v = speed if moving else 0.0
        return x, y, heading, -v * math.sin(ang), v * math.cos(ang)
    return f


def plan_spiral_in(rate=2.0, approach=1.2):
    """Turning in place at ``rate`` while sliding straight towards the goal at ``approach`` m/s (progress records
    every 0.5 L restart the turn sum)."""
    def f(t, sc, lines):
        s, g, d, u = ST1._axes(sc)
        r = min(approach * t, d - 2.0)
        return s[0] + u[0] * r, s[1] + u[1] * r, float(sc.start_yaw) + rate * t, 0.0, 0.0
    return f


class Circling(unittest.TestCase):
    """总待办 1.7 / spec 16 item 3 / spec 13 item 6."""

    L = A.hull_length_m("blueboat_v2")

    def ref(self, yaws, dists):
        return A.circling_reference(yaws, dists, self.L)

    def test_reference_rules(self):
        n = 240
        still = [10.0] * n
        uturn = [math.pi * min(i / 90.0, 1.0) for i in range(n)]                       # 180 deg at the start
        self.assertFalse(self.ref(uturn, still)[0])
        half = [math.pi * min(i / 120.0, 1.0) for i in range(n)]                       # half a turn round a pillar
        self.assertFalse(self.ref(half, still)[0])
        spin2 = [2.0 * TAU * i / (n - 1) for i in range(n)]                            # two turns in place
        circled, turns = self.ref(spin2, still)
        self.assertTrue(circled)
        self.assertGreater(turns, 1.99)
        almost = [0.99 * TAU * i / (n - 1) for i in range(n)]                          # just under one turn
        self.assertFalse(self.ref(almost, still)[0])
        over_then_back = [1.05 * TAU * min(i, 120) / 120 - 0.5 * max(0, i - 120) / 120 for i in range(n)]
        self.assertTrue(self.ref(over_then_back, still)[0])                            # > 1 turn while turning on
        stop_at_one = [TAU * min(i, 120) / 120 for i in range(n)]                      # exactly one turn, stops
        self.assertFalse(self.ref(stop_at_one, still)[0])
        jitter = [1.2 * TAU * i / (n - 1) + (0.2 if i % 2 else -0.2) for i in range(n)]
        self.assertTrue(self.ref(jitter, still)[0])                                    # net turn, jitter no reset
        approach = [10.0 - 0.6 * self.L * i / 20.0 for i in range(n)]                  # a record every ~17 samples
        self.assertFalse(self.ref(spin2, approach)[0])                                  # progress restarts the sum

    def run_env(self, plans, ticks):
        pool = S.admitted_pool(FAM, "reach", "blueboat_v2", num_envs=len(plans), episodes=(0, 1))
        cfg = S.journal_cfg(FAM, "reach", "blueboat_v2", num_envs=len(plans), pool=pool)
        cfg.obs_clock = "on"                                    # rw_terminal old: the counting wrapper only
        env = S.make_env(FAM, cfg)
        ST1.Script(env, plans)
        env.reset()
        # sample 0 = the spawn yaw (failmode.py's start sample; its distance is never read), then one per tick
        yaws = [[float(env._journal_scenarios[i].start_yaw)] for i in range(len(plans))]
        dists = [[float("nan")] for _ in plans]
        for _ in range(ticks):
            env.step(torch.zeros(len(plans), 2))
            f = env._forward_2d().double()
            yaw = torch.atan2(f[:, 1], f[:, 0]).tolist()
            d = torch.linalg.vector_norm(env.target_pos.double() - env.robot.data.root_link_pose_w[:, :2].double(),
                                         dim=-1).tolist()
            for i in range(len(plans)):
                yaws[i].append(yaw[i])
                dists[i].append(d[i])
        return env, yaws, dists

    def test_env_stepper_equals_reference(self):
        plans = [plan_spin(2.0), plan_uturn_then_stop(), plan_orbit_half(), plan_spiral_in(), ST1.plan_stay()]
        env, yaws, dists = self.run_env(plans, 420)                           # 7 s, inside every deadline
        self.assertTrue(bool((env.episode_length_buf == 420).all()))         # no reset happened
        got = env._a11.circled.tolist()
        turns = env._a11.circle_max_turns.tolist()
        want = [self.ref(y, d) for y, d in zip(yaws, dists)]
        self.assertEqual(got, [w[0] for w in want])
        for g, w in zip(turns, want):
            self.assertAlmostEqual(g, w[1], places=9)
        self.assertEqual(got, [True, False, False, False, False])          # spin yes; U-turn, half orbit, spiral no
        print("\n  circling (env stepper = reference): spin %.2f, U-turn %.2f, half orbit %.2f, spiral-in %.2f, "
              "still %.2f turns" % tuple(turns))

    def test_circling_is_the_abnormal_tier(self):
        """tiers5: spinning in place until the extreme time -> abnormal timeout (-25), not a safe failure;
        B05 arm A (rw_terminal old): the same episode is counted abnormal, the reward untouched."""
        pipe = ST1.Pipeline("reach", [plan_spin(1.0), ST1.plan_stay()], B05_ARM_TIERS5)
        try:
            rewards, flags, outcome = pipe.run_first_episodes()
            self.assertEqual(outcome[0]["tier"], "abnormal_timeout", outcome[0])
            self.assertTrue(outcome[0]["circling"])
            self.assertLess(outcome[0]["longest_astern_s"], 1e-9)            # abnormal by circling alone
            self.assertEqual(outcome[1]["tier"], "safe_failure")
            self.assertFalse(outcome[1]["circling"])
            full = A.discounted_return(rewards[0], pipe.gamma) / pipe.scale()
            lo, hi = ST1.SPEC_INTERVALS["abnormal_timeout"]
            self.assertTrue(lo <= full <= hi, full)
            self.assertEqual(pipe.scale(), 1.0)                                 # B05: old scale in both arms
            summary = pipe.installed.summary()
            self.assertTrue(summary["consistent"], summary["problems"])
            self.assertEqual(summary["env"]["circling"]["episodes_circling"], 1)
            print("\n  circling episode under tiers5: return %.3f (raw), tier %s" % (full, outcome[0]["tier"]))
        finally:
            pipe.close()
        old = ST1.Pipeline("reach", [plan_spin(1.0)], B05_ARM_OLD)
        try:
            old.env.reset()
            ticks = int(round(old.env._a11.lines[0]["episode_deadline_s"] / DT))
            out = None
            for _ in range(int(math.ceil(ticks / 6)) + 1):
                out = old.wrapped.step(torch.zeros(1, 2))
            self.assertEqual(old.env._a11.counts["abnormal_timeout"], 1, old.env._a11.counts)
            self.assertIsNotNone(out)
        finally:
            old.close()


class RewardScaleBudgetArms(unittest.TestCase):
    def test_b05_arms_differ_only_in_rw_terminal(self):
        a, b = preflight(*B05_ARM_OLD), preflight(*B05_ARM_TIERS5)
        for plan in (a, b):
            plan.pop("utc", None)
        self.assertEqual(sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k)), ["a11"])
        diff = sorted(k for k in set(a["a11"]) | set(b["a11"]) if a["a11"].get(k) != b["a11"].get(k))
        self.assertEqual(diff, ["code9_reward", "requested", "switches", "timeout", "trainer_penalty"])
        self.assertEqual([k for k in a["a11"]["switches"] if a["a11"]["switches"][k] != b["a11"]["switches"][k]],
                         ["rw_terminal"])
        for plan in (a, b):
            self.assertEqual(plan["a11"]["reward_scale"]["value"], 1.0)
            self.assertFalse(plan["a11"]["reward_scale"]["changed"])
            self.assertEqual(plan["a11"]["switches"]["rw_scale"], "old")
        self.assertEqual(a["agent"]["planned_config_sha256"], b["agent"]["planned_config_sha256"])

    def test_rw_scale_is_its_own_switch(self):
        only = preflight("--a11-rw-scale", "vnext")
        self.assertEqual(only["a11"]["switches"]["rw_terminal"], "old")
        self.assertEqual(only["a11"]["reward_scale"]["value"], 0.02)
        planned = copy.deepcopy({"agent": {"rewards_shaper_scale": 1.0}})
        A11T.apply_agent(planned, only["a11"])
        self.assertEqual(planned["agent"]["rewards_shaper_scale"], 0.02)
        tiers = preflight("--a11-rw-terminal", "tiers5")
        self.assertEqual(tiers["a11"]["reward_scale"]["value"], 1.0)
        self.assertNotEqual(only["agent"]["planned_config_sha256"], tiers["agent"]["planned_config_sha256"])

    def test_decision_hold_needs_an_explicit_budget_and_stamps_simulated_time(self):
        with self.assertRaises(T.TrainingRefusal):
            preflight("--a11-obs-clock", "on", "--a11-decision-hz", "10")
        plan = preflight(*B05_ARM_TIERS5)
        b = plan["a11"]["budget"]
        self.assertEqual(plan["budget_timesteps"], 16000)
        self.assertEqual(plan["checkpoint_every"], 320)
        self.assertEqual(plan["iterations"], 500)
        self.assertEqual((b["ppo_steps_per_env"], b["hold_ticks"], b["control_ticks_per_env"]), (16000, 6, 96000))
        self.assertAlmostEqual(b["simulated_s_per_env"], 1600.0)
        self.assertAlmostEqual(b["old_default_simulated_s_per_env"], 1600.0)
        self.assertAlmostEqual(b["simulated_time_ratio_to_old_default"], 1.0)
        plain = preflight("--a11-rw-terminal", "tiers5")                     # 60 Hz: the default stays allowed
        self.assertFalse(plain["a11"]["budget"]["explicit"])
        self.assertEqual(plain["a11"]["budget"]["ppo_steps_per_env"], 96000)
        self.assertNotIn("a11", preflight())                                  # every switch old: no block at all


# ------------------------------------------------------------------ evaluation side
def policy(obs, seed=99):
    width = obs.shape[-1]
    g = torch.Generator().manual_seed(seed + width)
    w = torch.randn((width, 2), generator=g) * 0.4
    a = torch.tanh(obs @ w)
    a[:, 0] = 0.55 + 0.45 * a[:, 0]
    return a


def staggered_deadlines(env):
    twin_reset = env._journal_twin.reset

    def short_reset(env_ids, com, goal, radius, deadline):
        rows = torch.as_tensor(env_ids).reshape(-1).tolist()
        twin_reset(env_ids, com, goal, radius, [min(float(d), (100 + 13 * int(i)) * DT) for d, i in zip(deadline, rows)])
    env._journal_twin.reset = short_reset


def spy_actions(env):
    applied = []
    pre = env._pre_physics_step

    def spy(actions):
        applied.append(actions.detach().clone())
        return pre(actions)
    env._pre_physics_step = spy
    return applied


def fake_spaces(env, width=42):
    env.single_observation_space = ST1.FakeDict({"policy": ST1.FakeBox(shape=(width,))})
    env.observation_space = ST1.FakeDict({"policy": ST1.FakeBox(shape=(env.num_envs, width))})


class EvalPolicyIO(unittest.TestCase):
    def test_constants_match_the_trainer(self):
        self.assertEqual(M.CONTROL_HZ, A.CONTROL_HZ)
        self.assertEqual(M.CLOCK_DIM, A.CLOCK_DIM)
        self.assertEqual(M.BASE_DIM, G77S22.BASE_DIM)
        for hz in (60, 10):
            self.assertEqual(M.policy_io("on", hz)["hold_ticks"], A.hold_ticks(hz))
        for plan in (preflight(*B05_ARM_OLD), preflight(*B05_ARM_TIERS5)):
            io = M.policy_io_of_plan(plan["a11"])
            self.assertEqual({k: io[k] for k in ("obs_clock", "decision_hz", "hold_ticks", "obs_dim")},
                             {"obs_clock": "on", "decision_hz": 10, "hold_ticks": 6, "obs_dim": plan["a11"]["obs_dim"]})
        self.assertFalse(M.policy_io_of_plan(None)["active"])
        for bad in (("x", 60), ("on", 30), ("on", True), ("on", "10.5")):
            with self.assertRaises(M.A11EvalError):
                M.policy_io(*bad)

    def test_configure_cfg(self):
        cfg = S.journal_cfg(FAM, "reach", "blueboat_v2", num_envs=1)
        before = dict(vars(cfg))
        M.configure_cfg(cfg, M.policy_io())
        self.assertEqual(dict(vars(cfg)), before)                             # old IO: untouched
        M.configure_cfg(cfg, M.policy_io("on", 10))
        self.assertEqual((cfg.obs_clock, cfg.decision_hz), ("on", 10))
        self.assertEqual(getattr(cfg, M.STAMP_FIELD)["hold_ticks"], 6)
        self.assertIn(M.STAMP_FIELD, cert_v3.json_value(cfg))                  # rides in header.resolved_config
        with self.assertRaises(M.A11EvalError):
            M.configure_cfg(cfg, M.policy_io("on", 10))                       # twice
        for name, value in (("rw_terminal", "tiers5"), ("gamma_rule", "vnext"), ("rw_scale", "vnext")):
            other = S.journal_cfg(FAM, "reach", "blueboat_v2", num_envs=1)
            setattr(other, name, value)
            with self.assertRaises(M.A11EvalError):
                M.configure_cfg(other, M.policy_io("on", 10))

    def test_eval_hold_equals_the_training_step_hold(self):
        """The commands the env applies, tick by tick, and the observation the policy decides on are identical
        between the trainer's StepHold (one PPO step = 6 ticks) and the evaluation's DecisionHold (the evaluator
        steps every tick, the policy is queried every tick); episodes end inside holds."""
        n, macro = 3, 60
        plan = preflight(*B05_ARM_TIERS5)
        plan_old = preflight(*B05_ARM_OLD)
        pool = S.admitted_pool(FAM, "scatter", "blueboat_v2", num_envs=n, episodes=tuple(range(6)))
        # training side (B05 arm A env: rw_terminal old, clock on)
        cfg_t = S.journal_cfg(FAM, "scatter", "blueboat_v2", num_envs=n, pool=pool)
        A11T.configure(cfg_t, plan_old["a11"])
        env_t = S.make_env(FAM, cfg_t)
        fake_spaces(env_t)
        A11T.install_env(env_t, plan_old, gym=ST1.FAKE_GYM)
        staggered_deadlines(env_t)
        applied_t = spy_actions(env_t)

        def skrl_step(actions):
            obs, rew, te, tr, extras = env_t.step(actions)
            return obs["policy"], rew.view(-1, 1), te.view(-1, 1), tr.view(-1, 1), extras
        wrapped = types.SimpleNamespace(num_envs=n, step=skrl_step)
        hold_t = A11T.install_step(wrapped, env_t, plan_old)
        obs = env_t.reset()[0]["policy"]
        macro_obs = []
        for _ in range(macro):
            out = wrapped.step(policy(obs))
            obs = out[0]
            macro_obs.append(obs.clone())
        # evaluation side
        cfg_e = S.journal_cfg(FAM, "scatter", "blueboat_v2", num_envs=n, pool=pool)
        io = M.policy_io("on", 10)
        M.configure_cfg(cfg_e, io)
        env_e = S.make_env(FAM, cfg_e)
        fake_spaces(env_e)
        installed = M.install(env_e, io, gym=ST1.FAKE_GYM)
        staggered_deadlines(env_e)
        applied_e = spy_actions(env_e)
        obs = env_e.reset()[0]["policy"]
        tick_obs = []
        for _ in range(macro * 6):
            obs = env_e.step(policy(obs))[0]["policy"]
            tick_obs.append(obs.clone())
        self.assertEqual(len(applied_t), len(applied_e))
        for k, (x, y) in enumerate(zip(applied_t, applied_e)):
            self.assertTrue(torch.equal(x, y), k)
        for k in range(macro):
            self.assertTrue(torch.equal(macro_obs[k], tick_obs[6 * k + 5]), k)
        self.assertEqual(int(macro_obs[0].shape[-1]), 44)
        hs, ht = installed.hold.summary(), hold_t.summary()
        self.assertGreater(hs["mid_hold_ends"], 0)
        self.assertEqual(hs["mid_hold_ends"], ht["mid_hold_ends"])
        self.assertEqual(hs["zeroed_row_ticks_after_mid_hold_end"], ht["dropped_ticks_after_mid_hold_end"])
        self.assertEqual(env_t._a11.counts, env_e._a11.counts)
        self.assertEqual(installed.problems(), [])
        listed = installed.summary()["episodes_by_env"]                       # per-row episode outcomes (sidecar)
        self.assertEqual(sum(len(v) for v in listed.values()), sum(env_e._a11.counts.values()))
        self.assertEqual(sorted(listed), [str(i) for i in range(n)])
        json.dumps(listed, allow_nan=False)                                    # NaN-free (sidecar is strict JSON)
        self.assertEqual(env_t._a11.history_cap, 0)                            # training: no history kept
        print("\n  eval hold = training StepHold: %d ticks, %d decisions, %d mid-hold ends, outcomes %s"
              % (hs["control_ticks"], hs["decisions"], hs["mid_hold_ends"], env_e._a11.counts))

    def test_old_io_is_a_pass_through(self):
        n = 2
        pool = S.admitted_pool(FAM, "reach", "blueboat_v2", num_envs=n, episodes=tuple(range(6)))
        runs = []
        for launcher in (False, True):
            cfg = S.journal_cfg(FAM, "reach", "blueboat_v2", num_envs=n, pool=pool)
            if launcher:
                M.configure_cfg(cfg, M.policy_io())
            env = S.make_env(FAM, cfg)
            fake_spaces(env)
            if launcher:
                installed = M.install(env, M.policy_io(), gym=ST1.FAKE_GYM)
                self.assertIsNone(installed.hold)
                self.assertIsNone(installed.spaces)
            self.assertIsNone(env._a11)
            staggered_deadlines(env)
            applied = spy_actions(env)
            obs = env.reset()[0]["policy"]
            seen = []
            for _ in range(250):
                o, r, te, tr, _ = env.step(policy(obs))
                obs = o["policy"]
                seen += [obs.clone(), r.clone(), te.clone(), tr.clone()]
            runs.append((seen, applied))
        for x, y in zip(runs[0][0] + runs[0][1], runs[1][0] + runs[1][1]):
            self.assertTrue(torch.equal(x, y))

    # -------------------------------------------------------------- launcher and sidecar
    def fake_evaluator(self, task_id, cfg, ticks=40, close=True):
        def run_path(path, run_name=None):
            gym = self.fake_gym
            env = gym.make(task_id, cfg=cfg, render_mode=None)
            obs = env.reset()[0]["policy"]
            self.widths.append(int(obs.shape[-1]))
            for _ in range(ticks):
                obs = env.step(policy(obs))[0]["policy"]
            if close:
                env.close()
        return run_path

    def make_gym(self):
        def make(task_id, cfg=None, render_mode=None):
            env = S.make_env(FAM, cfg)
            fake_spaces(env)
            env.close = lambda: None
            return env
        return types.SimpleNamespace(make=make, spaces=ST1.FAKE_GYM.spaces, vector=ST1.FAKE_GYM.vector,
                                     __name__="fake_gym")

    def launch(self, tmp, io_args, *, close=True):
        ckpt = Path(tmp) / "agent.pt"
        ckpt.write_bytes(b"checkpoint bytes")
        out = (Path(tmp) / "cert.json").resolve()
        script = HERE.parents[1] / "scripts" / "eval_v6_frozen.py"
        argv = list(io_args) + ["--a11-script", str(script), "--task", "journal:reach", "--vessel", "blueboat",
                                "--checkpoint", str(ckpt), "--out", str(out)]
        io, script_path, rest, side, module = L.prepare(argv)
        cfg = S.journal_cfg(FAM, "reach", "blueboat_v2", num_envs=2,
                            pool=S.admitted_pool(FAM, "reach", "blueboat_v2", num_envs=2, episodes=(0, 1)))
        self.fake_gym, self.widths = self.make_gym(), []
        saved = list(sys.path)
        try:
            rec = L.run_eval(io, script_path, rest, side, module,
                             run_path=self.fake_evaluator(FAM.plans.JOURNAL_ENV_IDS[("reach", "blueboat_v2")], cfg,
                                                          close=close), gym=self.fake_gym)
        finally:
            sys.path[:] = saved
        return rec, side, cfg, ckpt, out

    def test_launcher_end_to_end_and_certificate_check(self):
        with tempfile.TemporaryDirectory(prefix="a11l-") as tmp:
            rec, side, cfg, ckpt, out = self.launch(tmp, ["--a11-obs-clock", "on", "--a11-decision-hz", "10"])
            doc = json.loads(side.read_text(encoding="ascii"))
            self.assertEqual(doc["status"], "closed")
            self.assertEqual(doc["problems"], [])
            self.assertEqual(self.widths, [44])
            self.assertEqual(doc["io"]["hold_ticks"], 6)
            self.assertEqual(doc["hooks"][0]["hold"]["control_ticks"], 40)
            self.assertEqual(doc["hooks"][0]["hold"]["decisions"], 7)
            self.assertEqual(doc["checkpoint"]["sha256"], hashlib.sha256(b"checkpoint bytes").hexdigest())
            self.assertEqual(doc["hooks"][0]["spaces"]["after"], [44])
            self.assertEqual(sorted(doc["hooks"][0]["episodes_by_env"]), ["0", "1"])
            sha = doc["checkpoint"]["sha256"]
            cert = {"header": {"resolved_config": cert_v3.json_value(cfg), "checkpoint": {"sha256": sha}}}
            expected = M.policy_io("on", 10)
            report = M.check_certificate(cert, out, expected, sha)
            self.assertTrue(report["header_stamp"])
            refusals = [
                (cert, out, M.policy_io("on", 60), sha),                      # wrong hold
                (cert, out, expected, "0" * 64),                              # other checkpoint
                (cert, Path(tmp) / "other.json", expected, sha),             # no sidecar
                (cert, out, M.policy_io(), sha),                              # old-IO run, stamped certificate
            ]
            for args in refusals:
                with self.assertRaises(M.A11EvalError, msg=str(args[2:])):
                    M.check_certificate(*args)
            with self.assertRaises(L.LaunchError):                            # the sidecar is never overwritten
                L.prepare(["--a11-obs-clock", "on", "--a11-decision-hz", "10", "--a11-script",
                           str(HERE.parents[1] / "scripts" / "eval_v6_frozen.py"), "--checkpoint", str(ckpt),
                           "--out", str(out)])
        with tempfile.TemporaryDirectory(prefix="a11l-") as tmp:
            rec, side, cfg, ckpt, out = self.launch(tmp, ["--a11-obs-clock", "on", "--a11-decision-hz", "10"],
                                                    close=False)
            self.assertEqual(json.loads(side.read_text(encoding="ascii"))["status"], "ended-without-close")
            with self.assertRaises(M.A11EvalError):
                M.check_certificate({"header": {}}, out, M.policy_io("on", 10), rec.checkpoint["sha256"])
        with tempfile.TemporaryDirectory(prefix="a11l-") as tmp:                # old IO: pass-through, recorded
            rec, side, cfg, ckpt, out = self.launch(tmp, ["--a11-obs-clock", "off", "--a11-decision-hz", "60"])
            self.assertEqual(self.widths, [42])
            self.assertFalse(hasattr(cfg, M.STAMP_FIELD))
            self.assertIsNone(json.loads(side.read_text(encoding="ascii"))["hooks"][0]["hold"])

    def test_launcher_refusals(self):
        script = str(HERE.parents[1] / "scripts" / "eval_v6_frozen.py")
        good = ["--a11-obs-clock", "on", "--a11-decision-hz", "10", "--a11-script", script]
        cases = [good[2:],                                                    # no --a11-obs-clock
                 good + ["--a11-foo", "1", "--checkpoint", "x", "--out", "y.json"],
                 ["--a11-obs-clock", "on", "--a11-decision-hz", "30", "--a11-script", script, "--checkpoint", "x",
                  "--out", "y.json"],
                 good[:4] + ["--a11-script", str(HERE / "test_a11_vnext_stage2.py"), "--checkpoint", "x",
                             "--out", "y.json"],
                 good + ["--checkpoint", "x"],                                # no --out
                 good + ["--out", "y.json"],                                  # no --checkpoint
                 good + good[:2] + ["--checkpoint", "x", "--out", "y.json"]]  # twice
        for argv in cases:
            with self.assertRaises(L.LaunchError, msg=str(argv)):
                L.prepare(argv)
        self.assertEqual(L.main(cases[0]), 2)


class CheckpointSelection(unittest.TestCase):
    """scripts/ppo_checkpoint_eval.select: an A11 policy-IO run needs the stamp + sidecar; a run without a preflight
    'a11' block is selected as before (and its best_eval.json carries no new key)."""

    def run_dir(self, tmp, plan):
        run = Path(tmp) / "run"
        (run / "ckpt").mkdir(parents=True)
        pre = run / "preflight.json"
        pre.write_text(json.dumps(plan, sort_keys=True), encoding="ascii")
        checkpoints = []
        for step in (320, 640):
            path = run / "ckpt" / ("agent_%d.pt" % step)
            path.write_bytes(("weights %d" % step).encode())
            checkpoints.append({"timestep": step, "path": "ckpt/agent_%d.pt" % step,
                                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        record = {"purpose": "training_smoke", "checkpoints": checkpoints,
                  "preflight_sha256": hashlib.sha256(pre.read_bytes()).hexdigest(), "final_checkpoint": None}
        (run / "training_record.json").write_text(json.dumps(record), encoding="ascii")
        return run, checkpoints

    def cert(self, tmp, step, sha, successes, stamp_io=None, sidecar_status=None):
        records = [{"success": i < successes} for i in range(4)]
        config = {}
        if stamp_io is not None:
            config[M.STAMP_FIELD] = M.stamp(stamp_io)
        doc = {"records": records, "header": {"complete": True, "checkpoint": {"sha256": sha}, "seed": 11002,
                                              "resolved_config": config,
                                              "seed_namespace": {"namespace": "selection", "block_id": "selection-02",
                                                                 "seed": 11002, "purpose": "selection"}}}
        path = Path(tmp) / ("cert_%d.json" % step)
        path.write_text(json.dumps(doc), encoding="utf-8")
        if sidecar_status is not None:
            side = {"schema": M.SIDECAR_SCHEMA, "status": sidecar_status, "problems": [],
                    "io": dict(stamp_io), "checkpoint": {"sha256": sha}}
            M.sidecar_path(path).write_text(json.dumps(side), encoding="ascii")
        return str(path)

    def test_a11_run_requires_its_policy_io(self):
        plan = preflight(*B05_ARM_TIERS5)
        io = M.policy_io_of_plan(plan["a11"])
        with tempfile.TemporaryDirectory(prefix="a11sel-") as tmp:
            run, cks = self.run_dir(tmp, plan)
            certs = {c["timestep"]: self.cert(tmp, c["timestep"], c["sha256"], k, io, "closed")
                     for c, k in zip(cks, (3, 2))}
            doc = PCE.select(run, certs, Path(tmp) / "best")
            self.assertEqual(doc["best"]["timestep"], 320)
            self.assertTrue(all(e["a11_policy_io"]["header_stamp"] for e in doc["evaluations"]))
            bad = {c["timestep"]: self.cert(tmp, c["timestep"] + 1, c["sha256"], 1) for c in cks}   # plain certs
            with self.assertRaises(M.A11EvalError):
                PCE.select(run, bad, Path(tmp) / "best2")
            argv = ["select", "--run-dir", str(run), "--out-dir", str(Path(tmp) / "best3")]
            for k, v in bad.items():
                argv += ["--cert", "%d=%s" % (k, v)]
            self.assertEqual(PCE.main(argv), 2)

    def test_run_without_a11_block_is_unchanged(self):
        plan = preflight()
        with tempfile.TemporaryDirectory(prefix="a11sel-") as tmp:
            run, cks = self.run_dir(tmp, plan)
            certs = {c["timestep"]: self.cert(tmp, c["timestep"], c["sha256"], k) for c, k in zip(cks, (1, 1))}
            doc = PCE.select(run, certs, Path(tmp) / "best")
            self.assertEqual(doc["best"]["timestep"], 640)                     # tie -> later
            self.assertFalse(any("a11_policy_io" in e for e in doc["evaluations"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
