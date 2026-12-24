"""A11 stage 3 wiring part 2: CPU test support for the family tests (not a test module).

The REAL family env on its own CPU fixture (stubbed Isaac Lab; the fixture is imported by the test BEFORE this module
is used), the boat's motion SCRIPTED (the fixture's toy integrator is replaced by a pose / velocity schedule per row:
plumbing, not physics), driven through the REAL trainer pieces in run_training's order (scripts/ppo_vnext_a11.py
install_env -> StepHold -> train_journal_ppo.StepMonitor -> TerminalSettled / TerminalGuard, or the old
ppo_penalty_g77c / ppo_bootstrap_g77d) and a skrl-like recorder that multiplies by the planned reward scale. Every
return is recomputed FROM THE REWARDS THAT RECORDER RECEIVES (= what PPO is fed). The preflight is the real one.
Same harness as tasks/hazard_nav/test_a11_vnext_stage1.py, family-generic.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import types

import torch

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import train_journal_ppo as T  # noqa: E402
import ppo_vnext_a11 as A11T  # noqa: E402
import ppo_training_fixes as FX  # noqa: E402
import ppo_penalty_g77c as G77C  # noqa: E402
import ppo_bootstrap_g77d as G77D  # noqa: E402

NO_MATCH = {"id": "RE-1", "versions": {}, "match": False, "mismatches": ["cpu test"]}
CONTROL_DT = 1.0 / 60.0
SPEC_INTERVALS = {"on_time": (37.0, 60.0), "late": (17.0, 35.0), "safe_failure": (-16.0, -4.0),
                  "abnormal_timeout": (-36.0, -20.0), "dangerous": (-71.0, -48.0)}
VEHICLE = {"blueboat": "blueboat_v2", "wamv": "wamv_vrx_v2_opt1"}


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

    def __init__(self, scale, obs_dim):
        self._time_limit_bootstrap = False
        self.cfg = {"rewards_shaper_scale": float(scale)}
        self.scale = float(scale)
        self.fed = []
        self.models = {"policy": torch.nn.Sequential(torch.nn.Linear(int(obs_dim), 4))}
        self._state_preprocessor = types.SimpleNamespace(running_mean=torch.zeros(int(obs_dim)))

    def record_transition(self, *, rewards, terminated, truncated, **kwargs):
        self.fed.append((rewards.detach().clone() * self.scale, terminated.detach().clone(),
                         truncated.detach().clone()))


def yaw_of_quat(q):
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class Script:
    """Replaces the fixture robot's integrate: per row a function f(t, info) -> (x, y, yaw, vx, vy) env-local, t = the
    episode clock at the end of the physics substep. ``info`` = {'start': (x, y), 'yaw': spawn yaw, 'row': i, 'env':
    env} captured at the row's root write, plus info_fn(env, i) evaluated at the first substep after the reset."""

    def __init__(self, env, plans, info_fn=None, physics_dt=None):
        self.env, self.robot, self.plans = env, env.robot, dict(enumerate(plans))
        n = int(env.num_envs)
        self.sub = [0] * n
        self.info = [None] * n
        self.dt = float(physics_dt if physics_dt is not None else env.cfg.sim.dt)
        self.info_fn = info_fn
        original = self.robot.write_root_state_to_sim

        def write(root_state, env_ids):
            original(root_state, env_ids)
            ids = torch.as_tensor(env_ids).reshape(-1).tolist()
            origins = self.env.scene.env_origins
            for k, i in enumerate(ids):
                self.sub[int(i)] = 0
                rs = root_state[k]
                self.info[int(i)] = {"start": (float(rs[0] - origins[int(i), 0]), float(rs[1] - origins[int(i), 1])),
                                     "yaw": yaw_of_quat(rs[3:7].tolist()), "row": int(i), "env": self.env,
                                     "fresh": True}
        self.robot.write_root_state_to_sim = write
        self.robot.integrate = self.integrate

    def integrate(self, *args, **kwargs):
        data = self.robot.data
        pose = data.root_link_pose_w.clone()
        vel = data.root_com_vel_w.clone()
        origins = self.env.scene.env_origins
        for i in range(int(self.env.num_envs)):
            info = self.info[i]
            if info.get("fresh"):
                info["fresh"] = False
                if self.info_fn is not None:
                    info.update(self.info_fn(self.env, i))
            self.sub[i] += 1
            t = self.sub[i] * self.dt
            x, y, yaw, vx, vy = self.plans[i](t, info)
            pose[i, 0] = float(origins[i, 0]) + x
            pose[i, 1] = float(origins[i, 1]) + y
            pose[i, 3] = math.cos(0.5 * yaw)
            pose[i, 4:6] = 0.0
            pose[i, 6] = math.sin(0.5 * yaw)
            vel[i] = torch.tensor([vx, vy, 0.0, 0.0, 0.0, 0.0], dtype=vel.dtype)
        data.root_link_pose_w = pose
        data.root_com_vel_w = vel


# ------------------------------------------------------------------ plan helpers (polyline motion)
def polyline_motion(points, speed, t, yaw_fixed=None):
    """Position / heading / velocity at time t moving along ``points`` at ``speed`` (stops at the end)."""
    d = speed * t
    for a, b in zip(points[:-1], points[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg <= 0.0:
            continue
        ux, uy = (b[0] - a[0]) / seg, (b[1] - a[1]) / seg
        if d <= seg:
            yaw = math.atan2(uy, ux) if yaw_fixed is None else yaw_fixed
            return a[0] + ux * d, a[1] + uy * d, yaw, ux * speed, uy * speed
        d -= seg
    a, b = points[-2], points[-1]
    seg = max(math.hypot(b[0] - a[0], b[1] - a[1]), 1e-12)
    yaw = math.atan2((b[1] - a[1]) / seg, (b[0] - a[0]) / seg) if yaw_fixed is None else yaw_fixed
    return b[0], b[1], yaw, 0.0, 0.0


def polyline_length(points):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points[:-1], points[1:]))


def plan_stay():
    def f(t, info):
        return info["start"][0], info["start"][1], info["yaw"], 0.0, 0.0
    return f


def plan_astern(seconds, speed=0.5):
    """Bow at the spawn heading, moving backwards for ``seconds``, then stopped."""
    def f(t, info):
        c, s = math.cos(info["yaw"]), math.sin(info["yaw"])
        r = speed * min(t, seconds)
        v = speed if t < seconds else 0.0
        return info["start"][0] - c * r, info["start"][1] - s * r, info["yaw"], -c * v, -s * v
    return f


def plan_spin(rate=1.0):
    def f(t, info):
        return info["start"][0], info["start"][1], info["yaw"] + rate * t, 0.0, 0.0
    return f


def plan_out_at(tick, distance_fn):
    """Stopped at the spawn, then ``distance_fn(info)`` metres sideways at control tick ``tick`` (out of bounds)."""
    def f(t, info):
        if t >= tick * CONTROL_DT - 1e-9:
            side = distance_fn(info)
            c, s = math.cos(info["yaw"]), math.sin(info["yaw"])
            return info["start"][0] - s * side, info["start"][1] + c * side, info["yaw"], 0.0, 0.0
        return info["start"][0], info["start"][1], info["yaw"], 0.0, 0.0
    return f


def plan_path(points_fn, speed_fn, then_out=None):
    """Along points_fn(info) at speed_fn(info, length); ``then_out`` = (fraction, distance_fn): stop at that fraction of
    the path length, then jump sideways out of bounds."""
    def f(t, info):
        if "path" not in info:
            info["path"] = points_fn(info)
            info["path_len"] = polyline_length(info["path"])
            info["speed"] = speed_fn(info, info["path_len"])
        if then_out is not None:
            fraction, distance_fn = then_out
            stop = fraction * info["path_len"]
            if info["speed"] * t > stop + info["speed"] * CONTROL_DT:
                x, y, yaw, _, _ = polyline_motion(info["path"], 1.0, stop)
                side = distance_fn(info)
                return x - math.sin(yaw) * side, y + math.cos(yaw) * side, yaw, 0.0, 0.0
        return polyline_motion(info["path"], info["speed"], t, info.get("yaw_fixed"))
    return f


# ------------------------------------------------------------------ pipeline (run_training's order)
def preflight(task_id, vessel, a11_args):
    args = T.build_parser().parse_args(["--task", task_id, "--vessel", vessel, "--training-seed", "90001",
                                        "--dry-run", "--out", str(Path(tempfile.gettempdir()) / "a11p2-never")]
                                       + list(a11_args))
    return T.preflight(args, reference_block=NO_MATCH, code_tree_sha256="e" * 64)


class Pipeline:
    """build_env(blk) -> the REAL family env (its cfg configured with A11T.configure(cfg, blk) by the caller)."""

    def __init__(self, task_id, vessel, a11_args, build_env, plans, info_fn=None, carrier=None):
        self.plan = preflight(task_id, vessel, a11_args)
        blk = self.plan.get("a11")
        self.blk = blk
        self.env = env = build_env(blk)
        n = int(env.num_envs)
        if len(plans) != n:
            raise ValueError("one plan per env row")
        self.script = Script(env, plans, info_fn)
        carrier = carrier or self.plan["carrier"]
        obs, _ = env.reset()                       # the base width of the family observation (+ A11 numbers)
        width = int(obs["policy"].shape[-1])
        extra = 0 if blk is None else int(blk.get("obs_extra", 0))
        self.base_width = width - extra
        env.single_observation_space = FakeDict({"policy": FakeBox(shape=(self.base_width,))})
        env.observation_space = FakeDict({"policy": FakeBox(shape=(n, self.base_width))})
        self.installed = A11T.install_env(env, self.plan, gym=FAKE_GYM)
        self.tmp = tempfile.TemporaryDirectory(prefix="a11p2-test-")

        def skrl_step(actions):
            obs, rew, te, tr, extras = env.step(actions)
            return obs["policy"], rew.view(-1, 1), te.view(-1, 1), tr.view(-1, 1), extras
        self.wrapped = types.SimpleNamespace(num_envs=n, step=skrl_step)
        self.hold = A11T.install_step(self.wrapped, env, self.plan)
        if self.installed is not None:
            self.installed.step = self.hold
        tiers5 = A11T.tiers5(self.plan)
        cfg = env.cfg
        code9, src = T.code9_replacement(cfg, carrier)
        if tiers5:
            code9 = float(blk["code9_reward"])
        plan = dict(self.plan, budget_timesteps=10 ** 9, num_envs=n, code9_reward=code9, code9_source=src)
        self.monitor = T.StepMonitor(self.wrapped, env, plan, self.tmp.name, lambda: None)
        scale = blk["reward_scale"]["value"] if blk is not None else 1.0
        obs_dim = blk["obs_dim"] if blk is not None else self.base_width
        self.agent = SkrlLikeAgent(scale, obs_dim)
        g44 = {"failure": None, "freeze": None, "floor": None}
        if tiers5:
            self.penalty = A11T.install_penalty(g44, n, FX.FAILURE_CODES)
            self.guard = A11T.install_guard(self.agent, env)
            self.installed.penalty, self.installed.guard = self.penalty, self.guard
        else:
            self.penalty = G77C.install(g44, env, cfg, carrier, n, FX.FAILURE_CODES)
            self.guard = G77D.install(self.agent, env)
        if self.hold is not None:
            self.hold.attach_penalty(g44["failure"])
        self.monitor.g44 = g44
        if self.installed is not None:
            self.installed.check_agent(self.agent)
        self.gamma = float(self.plan["g46"]["gamma"])

    def scale(self):
        return self.blk["reward_scale"]["value"] if self.blk is not None else 1.0

    def run_first_episodes(self, max_steps=20000, width=2):
        """Every row's FIRST episode: the PPO-fed (scaled) rewards per step, the done flags, the env outcome."""
        env = self.env
        env.reset()
        n = int(env.num_envs)
        rewards = [[] for _ in range(n)]
        flags = [None] * n
        outcome = [None] * n
        actions = torch.zeros((n, width))
        for _ in range(max_steps):
            out = self.wrapped.step(actions)
            self.agent.record_transition(states=None, actions=actions, rewards=out[1], next_states=None,
                                         terminated=out[2], truncated=out[3], infos=None, timestep=0, timesteps=1)
            fed, term, trunc = self.agent.fed[-1]
            for i in range(n):
                if flags[i] is not None:
                    continue
                rewards[i].append(float(fed.reshape(-1)[i]))
                if bool(term.reshape(-1)[i]) or bool(trunc.reshape(-1)[i]):
                    flags[i] = (bool(term.reshape(-1)[i]), bool(trunc.reshape(-1)[i]))
                    a11 = getattr(env, "_a11", None)
                    outcome[i] = dict(a11.last_outcome[i]) if a11 is not None and a11.last_outcome[i] else {}
                    outcome[i]["macro_code"] = (env.a11_macro_termination_codes[i]
                                                if hasattr(env, "a11_macro_termination_codes")
                                                else int(env.termination_reason[i]))
            if all(f is not None for f in flags):
                break
        self.monitor.close()
        return rewards, flags, outcome

    def close(self):
        self.monitor.close()
        self.tmp.cleanup()


def discounted(rewards, gamma):
    total, factor = 0.0, 1.0
    for value in rewards:
        total += factor * float(value)
        factor *= float(gamma)
    return total


# ------------------------------------------------------------------ the shared test bodies
NEW_TERMS = ["--a11-rw-progress-amp", "vnext", "--a11-rw-progress-clawback", "on", "--a11-rw-time-cost", "vnext",
             "--a11-rw-obstacle", "vnext", "--a11-rw-astern", "vnext", "--a11-rw-circle", "on"]
FULL_BASE = ["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext",
             "--a11-decision-hz", "10", "--a11-rw-scale", "vnext", "--budget-timesteps", "16000"]


def tier_interval(pipe, tier, steps):
    """The spec-4 interval of ``tier``; the dangerous one follows the task's own crash value (史进 12-10:
    A.DANGEROUS_BY_TASK, e.g. harbour 85, moving basin 80, fortress 65 instead of 60): only the final discounted reward
    changes, so the interval moves by -(value - 60) gamma^(steps - 1)."""
    lo, hi = SPEC_INTERVALS[tier]
    if tier == "dangerous":
        shared = next(m for name, m in sys.modules.items() if name.endswith("._shared.ppo_vnext_a11"))
        value = shared.DANGEROUS_BY_TASK.get(pipe.plan["task"], shared.DANGEROUS_DEFAULT)
        shift = -(value - shared.DANGEROUS_DEFAULT) * pipe.gamma ** (steps - 1)
        return lo + shift, hi + shift
    return lo, hi


def tier_rows(case, pipe, rewards, flags, outcome, expected, caps):
    """Assert every row's tier, interval, cap; returns [(label, tier, code, steps, return, inside, terms)]."""
    table = []
    for row, (label, tier) in enumerate(expected):
        o = outcome[row]
        case.assertIsNotNone(flags[row], label)
        case.assertEqual(o.get("tier"), tier, (label, o))
        case.assertEqual(flags[row], (True, False), label)
        full = discounted(rewards[row], pipe.gamma) / pipe.scale()
        lo, hi = tier_interval(pipe, tier, len(rewards[row]))
        terms = o.get("stage3_terms_raw") or {}
        t_ext = o["extreme_time_s"]
        for name, cap in caps.items():
            case.assertLessEqual(terms.get(name, 0.0), cap * (1.0 + 2.0 * CONTROL_DT / t_ext) + 1e-9, (label, name))
        table.append((label, tier, o["code"], len(rewards[row]), full, lo <= full <= hi,
                      " ".join("%s %.3f" % (k[:4], terms.get(k, 0.0)) for k in
                               ("progress", "time", "obstacle", "astern", "circle", "offline", "sk_window",
                                "dock_entry"))))
    return table


def print_table(title, table):
    print("\n  %s" % title)
    print("  %-22s %-17s code  PPO steps  return(raw) inside  terms(raw)" % ("trajectory", "tier"))
    for row in table:
        print("  %-22s %-17s %4d  %9d  %10.3f  %-6s %s" % row)


__all__ = ["T", "A11T", "FX", "G77C", "G77D", "NO_MATCH", "CONTROL_DT", "SPEC_INTERVALS", "VEHICLE", "FakeBox",
           "FakeDict", "FAKE_GYM", "SkrlLikeAgent", "Script", "polyline_motion", "polyline_length", "plan_stay",
           "plan_astern", "plan_spin", "plan_out_at", "plan_path", "preflight", "Pipeline", "discounted",
           "NEW_TERMS", "FULL_BASE", "tier_rows", "print_table"]
