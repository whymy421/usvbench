"""G77 step 7 (NC 76 section 6, step 7; design G77_STEP789_DESIGN_20261110 section 3): journal docking only. Two
INDEPENDENT training-only switches; DEV CANDIDATE on top of the steps 7-9 base (C5 + flat penalty v3 + the
StepMonitor.extras hook). tasks/ is NOT edited: everything is done by wrappers installed on the env instance by
scripts/ only, in the training process only (the evaluation process never imports this module).

Switches (CLI only, no environment variable; default None = NOTHING here runs, the trainer is the base):
  --g77s7-dock-start-m D0     near-to-far start curriculum (trial value 2.5)
  --g77s7-success-bonus B0    one-off "held for 5 s" success bonus (trial value 25)

Curriculum (switch 1). ONE global level; the quantity is d = how far the spawn lies in front of the berth mouth
(berth frame, along +x). Level k: d_k = D0 + k x LEVEL_STEP_M (1.5 m), capped at the standard approach distance A
(journal_cfg_v2: approach_distance_m = 12 m x length_scale; read from the plan params at preflight and from every
scenario's layout params at reset, they must agree). f = d / A. For a reset row whose NEW episode's training-mixture
component is not 'dynamic' / 'appearing' (the obstacle components; component = TrainingMixture.component(env,
task episode), the pure function the condition layer itself applies inside journal_reset) and while f < 1:
  berth frame: x = opening_x - d, y = y0 x f, heading = atan2(-y, opening_x - x) + delta0 x f,
  where (x0, y0, heading0) is the standard berth-frame spawn of the scenario (layout.start, layout.start_heading_rad)
  and delta0 = heading0 - atan2(-y0, opening_x - x0) (journal_layouts_v2._cand_docking draws exactly this offset);
  env frame: rotate by the berth heading theta (journal_docking.rotate_xy / wrap_angle, as build_scenario does).
f = 1 rewrites nothing (the standard spawn). A new spawn whose hull clearance to the berth walls is <= 0 keeps the
standard spawn and is counted ('clearance_fallback').
Hook: base.journal_reset is wrapped (instance attribute). DockingEnv._journal_reset_idx (docking_env.py) builds the
scenario, writes the walls, heading, bounds, deadline, the standard root state, resets the contract oracle, sets the
spawn clearance latches and THEN calls self.journal_reset(ids, berth_heading, task_episodes, ...) (the reference axis
is the BERTH heading, not the spawn yaw, and is passed through unchanged). Before calling the original, the wrapper
re-does for the moved rows exactly what the env did for the standard spawn: the root-state write (same formula), the
oracle reset (replayed with the env's own recorded arguments, only com_xy changed; DockingEpisodeBatch.reset is a pure
per-row overwrite, so replaying it for all reset rows is idempotent for the unmoved ones), _jd_prev_pose,
_jd_prev_clear, _jd_last_clear. The wave-following spawn, hydro reset, condition reset and the D7 / appearing tick 0
all run inside the original journal_reset and therefore see the new pose. Deadline and nominal route length stay the
standard ones; the spawn_pose scenario hash and journal_episode_results' scenario fields are the STANDARD spawn's.
Promotion: among finished episodes that STARTED at the current level and WERE moved, the last WINDOW (64); when the
window is full and holds >= PROMOTE_SUCCESSES (32) successes (code 1) the level goes up by one and the window is
cleared. Never down. Episodes started before install are 'unknown' and never counted.
Spawn readback (fail closed): on the first control step of every episode started under the curriculum the root xy the
simulator reports (env frame) is compared with the spawn booked for the row at its reset (moved rows: the curriculum
pose; all other rows: the scenario's standard spawn). Further than SPAWN_TOL_M (1 m; one control step from rest moves
far less, the two spawns of level 0 lie 9.5 m apart) is a mismatch: counted, and the summary is then not consistent,
so the trainer's completion check fails the run.

Success bonus (switch 2). On the step a row ends with code 1 the extras object adds ONCE
  B0 + CAP x (1 - gamma^R) / (1 - gamma)
CAP = env_cfg.reference_reward_success_bonus + reference_reward_alignment_scale + reference_reward_braking_scale (the
largest per-step journal docking reward, docking_env.py _journal_get_rewards), R = deadline_steps - k >= 0 (k = the
control steps of the episode counted here, deadline_steps = _jd_deadline / control_step_s of the episode, recorded
at its reset), gamma = plan['g46']['gamma'] (the PPO discount, step 6 override included). Raw reward units (before the
yaml rewards_shaper_scale).

Bookkeeping (both switches): per episode the start level / moved flag / component / deadline steps (journal_reset
wrapper), the control-step count, the steps with the oracle's conjunction (the "all conditions at once" flag the
reward pays reference_reward_success_bonus for); the final step's conjunction is read in a wrapper of
base._jd_oracle.reset (the env resets the oracle before journal_reset). Summary -> ppo_fix.json 'g77s7_dock';
completion check effective(). Order inside one env step: _get_dones -> _get_rewards -> _reset_idx ->
_get_observations, so when extras.rewards() runs the finished rows already hold their NEW episode; the wrapper keeps the
finished episode's start record (prev) for it.
"""
from __future__ import annotations

import collections
import importlib
import math

G77S7_VERSION = "g77s7-dock-curriculum-bonus-v1"
CLI_FLAG_DOCK = "--g77s7-dock-start-m"
CLI_FLAG_BONUS = "--g77s7-success-bonus"
CARRIER = "docking"
LEVEL_STEP_M = 1.5
WINDOW = 64
PROMOTE_SUCCESSES = 32
SUCCESS_CODE = 1
TIMEOUT_CODE = 3
OBSTACLE_COMPONENTS = ("dynamic", "appearing")
CAP_FIELDS = ("reference_reward_success_bonus", "reference_reward_alignment_scale", "reference_reward_braking_scale")
WRAPPER_MARK = "g77s7_wrapper"
RULE = ("G77 step 7 (docking, training only): %s D0 = near-to-far start curriculum (spawn d metres in front of the "
        "berth mouth, d = D0 + %.1f m per level up to the standard approach distance; rows of every mixture component "
        "except dynamic / appearing; up one level when %d of the last %d finished moved episodes started at the "
        "current level succeed; never down); %s B0 = one-off success bonus B0 + CAP (1 - gamma^R) / (1 - gamma) on "
        "the success step (CAP = success bonus + alignment + braking scales, R = control steps left to the oracle "
        "deadline); evaluation is never affected" % (CLI_FLAG_DOCK, LEVEL_STEP_M, PROMOTE_SUCCESSES, WINDOW,
                                                      CLI_FLAG_BONUS))
SPAWN_HASH_NOTE = ("the episode records (scenario hashes spawn_pose, journal_episode_results scenario fields) carry the "
                   "STANDARD spawn of the key; moved rows started from the curriculum pose; deadline and nominal route "
                   "length are the standard ones")
SPAWN_TOL_M = 1.0
READBACK_RULE = ("curriculum on: on the first control step of every episode started after install the root xy in the "
                 "env frame (robot.data.root_link_pose_w minus scene.env_origins) is compared with the spawn booked "
                 "for the row at its reset (moved rows: the curriculum pose; all other rows: the scenario's standard "
                 "spawn); further than %.1f m, or not finite, is a mismatch and the summary is not consistent; an "
                 "episode that ends on its first control step is not read back" % SPAWN_TOL_M)


class G77S7Error(ValueError):
    """Step 7 is not acceptable (refused at preflight) or its env wiring is broken (fail closed)."""


# ------------------------------------------------------------------ pure helpers
def _number(value, flag):
    if isinstance(value, bool) or value is None:
        raise G77S7Error("%s needs a number (got %r)" % (flag, value))
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise G77S7Error("%s is empty" % flag)
    else:
        text = value
    try:
        number = float(text)
    except (TypeError, ValueError):
        raise G77S7Error("%s must be a number (got %r)" % (flag, value)) from None
    if not math.isfinite(number):
        raise G77S7Error("%s must be finite (got %r)" % (flag, value))
    return number


def parse_dock_start(value, standard_m):
    d0 = _number(value, CLI_FLAG_DOCK)
    if not (0.0 < d0 < float(standard_m)):
        raise G77S7Error("%s must satisfy 0 < D0 < %r (the standard approach distance; got %r)"
                         % (CLI_FLAG_DOCK, float(standard_m), value))
    return d0


def parse_bonus(value):
    b0 = _number(value, CLI_FLAG_BONUS)
    if b0 < 0.0:
        raise G77S7Error("%s must be >= 0 (got %r)" % (CLI_FLAG_BONUS, value))
    return b0


def level_distances(d0, standard_m, step=LEVEL_STEP_M):
    """[d_0, d_1, ..., A]: D0 + k x step while below the standard distance A, then A itself (the last level)."""
    out, k = [], 0
    while True:
        d = float(d0) + float(step) * k
        if d >= float(standard_m) - 1.0e-9:
            out.append(float(standard_m))
            return out
        out.append(d)
        k += 1


def bonus_value(b0, cap, gamma, remaining):
    """B0 + CAP x (1 - gamma^R) / (1 - gamma), R >= 0 control steps."""
    r = max(int(remaining), 0)
    return float(b0) + float(cap) * (1.0 - float(gamma) ** r) / (1.0 - float(gamma))


def curriculum_spawn(start_b, heading_b, opening_x, standard_m, d):
    """Berth-frame (x, y, heading) of the curriculum spawn d metres in front of the mouth (see the docstring)."""
    x0, y0 = float(start_b[0]), float(start_b[1])
    f = float(d) / float(standard_m)
    delta = float(heading_b) - math.atan2(-y0, float(opening_x) - x0)
    x = float(opening_x) - float(d)
    y = y0 * f
    return x, y, math.atan2(-y, float(opening_x) - x) + delta * f, f


def block(dock_text, bonus_text, *, carrier, task, vehicle, plan_params, gamma):
    """The preflight 'g77s7' block, or None when neither switch is set (base behaviour)."""
    if dock_text is None and bonus_text is None:
        return None
    if carrier != CARRIER:
        raise G77S7Error("G77 step 7 (%s / %s) is defined for the docking carrier only (got carrier %r, task %r)"
                         % (CLI_FLAG_DOCK, CLI_FLAG_BONUS, carrier, task))
    try:
        standard = float(plan_params["approach_distance_m"])
        opening = float(plan_params["slip_opening_x_m"])
        hold_s = float(plan_params["hold_s"])
    except (KeyError, TypeError, ValueError):
        raise G77S7Error("the docking plan params have no approach_distance_m / slip_opening_x_m / hold_s") from None
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not (0.0 <= float(gamma) < 1.0):
        raise G77S7Error("the planned discount factor must satisfy 0 <= gamma < 1 (got %r)" % (gamma,))
    curriculum = bonus = None
    if dock_text is not None:
        d0 = parse_dock_start(dock_text, standard)
        curriculum = {"switch": CLI_FLAG_DOCK, "switch_text": str(dock_text), "d0_m": d0, "step_m": LEVEL_STEP_M,
                      "standard_m": standard, "levels_m": level_distances(d0, standard), "window": WINDOW,
                      "promote_successes": PROMOTE_SUCCESSES, "moved_components": "every mixture component except %s"
                      % " / ".join(OBSTACLE_COMPONENTS), "never_down": True,
                      "spawn_rule": "berth frame (opening_x - d, y0 d / A, atan2 to the mouth midpoint + delta0 d / A)"}
    if bonus_text is not None:
        bonus = {"switch": CLI_FLAG_BONUS, "switch_text": str(bonus_text), "b0": parse_bonus(bonus_text),
                 "gamma": float(gamma), "cap_fields": list(CAP_FIELDS),
                 "formula": "B0 + CAP (1 - gamma^R) / (1 - gamma), R = deadline_steps - episode control steps",
                 "units": "raw env reward (before the yaml rewards_shaper_scale)"}
    return {"version": G77S7_VERSION, "rule": RULE, "carrier": carrier, "task": task, "vehicle": vehicle,
            "standard_approach_m": standard, "opening_x_m": opening, "hold_s": hold_s, "gamma": float(gamma),
            "curriculum": curriculum, "bonus": bonus}


# ------------------------------------------------------------------ env side
def _host(values):
    if hasattr(values, "detach"):
        return [v for v in values.detach().to("cpu").reshape(-1).tolist()]
    return list(values)


def _modules(package_root):
    """The env's own kernels (same package the trainer loads the task modules from)."""
    imp = lambda name: importlib.import_module(package_root + "." + name)  # noqa: E731
    kernels = imp("docking.journal_kernels")
    scenario = imp("docking.journal_docking")
    reference = imp("_shared.reference_point")
    physics = imp("_shared.physics_v2")
    return {"polygon_circle_clearance": kernels.polygon_circle_clearance, "rotate_xy": scenario.rotate_xy,
            "wrap_angle": scenario.wrap_angle, "actor_position_from_com": reference.actor_position_from_com,
            "rotation_matrix": physics.rotation_matrix}


_ENV_ALWAYS = ("journal_reset", "_jd_oracle", "_jd_scenarios", "_jd_deadline", "control_step_s")
_ENV_CURRICULUM = ("robot", "scene", "_jd_water_z", "_jd_nominal", "_jd_hull", "_jd_wall_centers",
                   "_jd_wall_radii", "_jd_prev_pose", "_jd_prev_clear", "_jd_last_clear")


class Step7:
    """Wrappers on the env (journal_reset, _jd_oracle.reset) + the StepMonitor extra (rewards) + the summary."""

    def __init__(self, base, env_cfg, blk, plan, timestep=None, package_root=None, modules=None):
        import torch
        self.torch = torch
        self.base, self.blk = base, blk
        self.n = int(plan["num_envs"])
        self.timestep = timestep
        self.curriculum, self.bonus = blk.get("curriculum"), blk.get("bonus")
        missing = [a for a in _ENV_ALWAYS + (_ENV_CURRICULUM if self.curriculum else ()) if not hasattr(base, a)]
        if missing:
            raise G77S7Error("the env has no %s (not a journal docking env)" % ", ".join(missing))
        if not callable(getattr(base._jd_oracle, "reset", None)) or not hasattr(base._jd_oracle, "conjunction"):
            raise G77S7Error("the env's _jd_oracle has no reset / conjunction (not a DockingEpisodeBatch)")
        if getattr(base.journal_reset, WRAPPER_MARK, False) or getattr(base._jd_oracle.reset, WRAPPER_MARK, False):
            raise G77S7Error("journal_reset / _jd_oracle.reset are already wrapped by step 7 (installed twice?)")
        self.gamma = float(blk["gamma"])
        g46 = float(plan["g46"]["gamma"])
        if g46 != self.gamma:
            raise G77S7Error("the planned discount %r differs from plan['g46']['gamma'] %r" % (self.gamma, g46))
        if "g77s6" in plan and float(plan["g77s6"]["gamma"]) != self.gamma:
            raise G77S7Error("the step-6 discount %r differs from the step-7 gamma %r"
                             % (plan["g77s6"]["gamma"], self.gamma))
        self.dt = float(base.control_step_s)
        if not (self.dt > 0.0 and math.isfinite(self.dt)):
            raise G77S7Error("control_step_s must be positive (got %r)" % (base.control_step_s,))
        self.cap = None
        self.cap_terms = None
        if self.bonus is not None:
            terms = {}
            for name in CAP_FIELDS:
                value = getattr(env_cfg, name, None)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                        or value < 0:
                    raise G77S7Error("env cfg %s must be a finite number >= 0 (got %r)" % (name, value))
                terms[name] = float(value)
            self.cap_terms = terms
            self.cap = float(sum(terms[name] for name in CAP_FIELDS))
        self.k = None
        if self.curriculum is not None:
            self.k = modules if modules is not None else _modules(package_root)
            self.levels = [float(v) for v in self.curriculum["levels_m"]]
        self.env_module = type(base).__module__
        # ---- state
        self.level = 0
        self.window = collections.deque(maxlen=WINDOW)
        self.history = []
        if self.curriculum is not None:
            self.history.append({"level": 0, "distance_m": self.levels[0], "env_step": 0, "window_successes": None,
                                 "window_episodes": None})
        self.cur = [None] * self.n            # start record of the running episode (None = started before install)
        self.prev = [None] * self.n           # start record of the episode the last reset of the row ended
        self.serial = [0] * self.n            # resets seen by the journal_reset wrapper
        self.seen = [0] * self.n              # resets accounted for by rewards()
        self.steps = [0] * self.n
        self.conj = [0] * self.n
        self.run = [0] * self.n
        self.run_max = [0] * self.n
        self.final_conj = [False] * self.n    # oracle conjunction of the row just before its last oracle reset
        self.last_oracle = None
        self.rows = {}                        # component -> {moved, standard, clearance_fallback}
        self.outcomes = {}                    # component -> {episodes, successes}
        self.episodes = self.unknown = self.successes = self.success_unknown = 0
        self.unsynced = self.clock_mismatches = self.component_mismatches = 0
        self.resets = self.reset_calls = 0
        self.bonus_count = 0
        self.bonus_min = self.bonus_max = None
        self.bonus_sum = 0.0
        self.remaining_min = self.remaining_max = None
        self.exploit_total = self.exploit_run = 0
        self.conj_steps_sum = 0
        self.conj_steps_max = 0
        self.hold_steps_seen = set()
        self.nonfinite = 0
        self.readback = {key: {"checked": 0, "mismatches": 0, "max_m": 0.0} for key in ("moved", "standard")}
        self._pending = {}
        self._install()

    # ---------------------------------------------------------------- wrappers
    def _install(self):
        base, me = self.base, self
        oracle = base._jd_oracle
        oracle_reset = oracle.reset
        journal_reset = base.journal_reset
        self.oracle_reset_original = oracle_reset

        def wrapped_oracle_reset(env_ids, com_xy, **kwargs):
            ids = [int(i) for i in _host(env_ids)]
            conj = _host(oracle.conjunction)
            for i in ids:
                me.final_conj[i] = bool(conj[i])
            me.last_oracle = (env_ids, com_xy, kwargs, ids)
            return oracle_reset(env_ids, com_xy, **kwargs)

        def wrapped_journal_reset(env_ids, reference_axis_rad, task_episode_ids, *args, **kwargs):
            ids = [int(i) for i in _host(env_ids)] if env_ids is not None else None
            if ids:
                me._before_reset(ids, [int(e) for e in _host(task_episode_ids)])
            out = journal_reset(env_ids, reference_axis_rad, task_episode_ids, *args, **kwargs)
            if ids:
                me._after_reset(ids)
            return out

        setattr(wrapped_oracle_reset, WRAPPER_MARK, True)
        setattr(wrapped_journal_reset, WRAPPER_MARK, True)
        oracle.reset = wrapped_oracle_reset
        base.journal_reset = wrapped_journal_reset

    def _component(self, i, episode):
        layer = getattr(self.base, "_conditions", None)
        mixture = getattr(layer, "training_mixture", None)
        return "calm" if mixture is None else str(mixture.component(int(i), int(episode)))

    def _tally(self, component, key):
        row = self.rows.setdefault(component, {"moved": 0, "standard": 0, "clearance_fallback": 0})
        row[key] += 1

    def _before_reset(self, ids, episodes):
        base, torch = self.base, self.torch
        if len(episodes) != len(ids):
            raise G77S7Error("journal_reset got %d task episodes for %d rows" % (len(episodes), len(ids)))
        self.reset_calls += 1
        deadline = _host(base._jd_deadline[torch.as_tensor(ids, dtype=torch.long,
                                                            device=base._jd_deadline.device)])
        infos, candidates = {}, []
        level = self.level
        d = self.levels[level] if self.curriculum is not None else None
        for pos, (i, e) in enumerate(zip(ids, episodes)):
            scenario = base._jd_scenarios[i]
            if scenario is None or int(getattr(scenario, "env", i)) != i or int(getattr(scenario, "episode", e)) != e:
                raise G77S7Error("env row %d: _jd_scenarios does not hold the new episode %d at journal_reset" % (i, e))
            steps = int(round(float(deadline[pos]) / self.dt))
            if abs(steps * self.dt - float(deadline[pos])) > 1.0e-6:
                raise G77S7Error("row %d: deadline %r s is not a whole number of %r s control steps"
                                 % (i, deadline[pos], self.dt))
            want = getattr(scenario, "deadline_steps", None)
            if want is not None and int(want) != steps:
                raise G77S7Error("row %d: _jd_deadline gives %d steps, the scenario %d" % (i, steps, int(want)))
            hold = int(round(float(scenario.berth["hold_s"]) / self.dt))
            self.hold_steps_seen.add(hold)
            component = self._component(i, e)
            info = {"episode": e, "component": component, "deadline_steps": steps, "hold_steps": hold,
                    "level": level if self.curriculum is not None else None, "moved": False, "fallback": False}
            infos[i] = info
            if self.curriculum is not None:
                info["spawn_xy"] = (float(scenario.start_xy[0]), float(scenario.start_xy[1]))
            if self.curriculum is not None and component not in OBSTACLE_COMPONENTS:
                standard = float(scenario.layout.params["approach_distance_m"])
                if standard != float(self.curriculum["standard_m"]):
                    raise G77S7Error("row %d: the scenario's approach distance %r differs from the preflight %r"
                                     % (i, standard, self.curriculum["standard_m"]))
                if d < standard:
                    candidates.append((pos, i, scenario))
        if candidates:
            self._move(ids, infos, candidates, d)
        for i in ids:
            info = infos[i]
            if self.curriculum is not None:
                self._tally(info["component"], "moved" if info["moved"] else (
                    "clearance_fallback" if info["fallback"] else "standard"))
            self.prev[i] = self.cur[i]
            self.cur[i] = info
            self.serial[i] += 1
            self.resets += 1
        self._pending = infos

    def _move(self, ids, infos, candidates, d):
        base, torch, k = self.base, self.torch, self.k
        f64 = torch.float64
        dev = base._jd_deadline.device
        if self.last_oracle is None or self.last_oracle[3] != ids:
            raise G77S7Error("the oracle reset of this journal_reset was not seen (rows %s)" % ids)
        new = []
        for pos, i, scenario in candidates:
            layout, theta = scenario.layout, float(scenario.berth_heading_rad)
            std_env = k["rotate_xy"](layout.start, theta)
            if abs(float(std_env[0]) - float(scenario.start_xy[0])) > 1.0e-9 or \
                    abs(float(std_env[1]) - float(scenario.start_xy[1])) > 1.0e-9 or \
                    abs(k["wrap_angle"](float(layout.start_heading_rad) + theta - float(scenario.start_heading_rad)))\
                    > 1.0e-9:
                raise G77S7Error("row %d: the berth-frame spawn does not rotate onto the scenario spawn" % i)
            x, y, heading_b, _ = curriculum_spawn(layout.start, layout.start_heading_rad,
                                                  float(scenario.berth["opening_x_m"]),
                                                  float(layout.params["approach_distance_m"]), d)
            xy = k["rotate_xy"]((x, y), theta)
            new.append((pos, i, float(xy[0]), float(xy[1]), k["wrap_angle"](heading_b + theta)))
        rows = torch.as_tensor([c[1] for c in new], dtype=torch.long, device=dev)
        start = torch.tensor([[c[2], c[3]] for c in new], dtype=f64, device=dev)
        yaw = torch.tensor([c[4] for c in new], dtype=f64, device=dev)
        clear = k["polygon_circle_clearance"](start, yaw, base._jd_hull, base._jd_wall_centers[rows],
                                              base._jd_wall_radii[rows])
        ok = [bool(v > 0.0) for v in _host(clear)]
        for (pos, i, x, y, _), good in zip(new, ok):
            infos[i]["moved" if good else "fallback"] = True
            if good:
                infos[i]["spawn_xy"] = (x, y)
        keep =[c for c, good in zip(new, ok) if good]
        if not keep:
            return
        index = [n for n, good in enumerate(ok) if good]
        sel = torch.as_tensor(index, dtype=torch.long, device=dev)
        rows, start, yaw, clear = rows[sel], start[sel], yaw[sel], clear[sel]
        # root state: docking_env.py _journal_reset_idx spawn block, same formula, moved rows only
        origins = base.scene.env_origins[rows].to(f64)
        com_w = torch.stack((origins[:, 0] + start[:, 0], origins[:, 1] + start[:, 1],
                             origins[:, 2] + base._jd_water_z + base._jd_nominal), -1)
        quat = torch.stack((torch.cos(0.5 * yaw), torch.zeros_like(yaw), torch.zeros_like(yaw),
                            torch.sin(0.5 * yaw)), -1)
        offset = torch.zeros_like(com_w)
        actor = k["actor_position_from_com"](com_w, k["rotation_matrix"](quat), offset)
        root_state = base.robot.data.default_root_state[rows].clone()
        root_state[:, :3] = actor.to(root_state.dtype)
        root_state[:, 3:7] = quat.to(root_state.dtype)
        root_state[:, 7:] = 0.0
        base.robot.write_root_state_to_sim(root_state, rows)
        # contract oracle: the env's own reset call replayed with the new spawn of the moved rows
        env_ids, com_xy, kwargs, _ = self.last_oracle
        com = torch.as_tensor(com_xy, dtype=f64).to(dev).clone().reshape(len(ids), 2)
        for (pos, i, x, y, _) in keep:
            com[pos, 0], com[pos, 1] = x, y
        self.oracle_reset_original(env_ids, com, **kwargs)
        # swept-clearance reference = the (new) spawn pose
        base._jd_prev_pose[rows] = torch.cat((start, yaw.unsqueeze(-1)), -1)
        base._jd_prev_clear[rows] = clear
        base._jd_last_clear[rows] = clear

    def _after_reset(self, ids):
        layer = getattr(self.base, "_conditions", None)
        if getattr(layer, "training_mixture", None) is None:
            return
        for i in ids:
            got = layer.training_component(i)
            if got != self._pending[i]["component"]:
                self.component_mismatches += 1
                raise G77S7Error("row %d: the condition layer applied component %r, step 7 predicted %r"
                                 % (i, got, self._pending[i]["component"]))

    # ---------------------------------------------------------------- StepMonitor extra
    def _clear_row(self, i):
        self.steps[i] = self.conj[i] = self.run[i] = self.run_max[i] = 0

    def rewards(self, dones, codes):
        conj_now = _host(self.base._jd_oracle.conjunction)
        out = {}
        first = []
        for i in range(self.n):
            if i >= len(dones):
                break
            if dones[i]:
                if self.serial[i] != self.seen[i] + 1:
                    self.unsynced += 1                       # no (or several) resets seen for this ending
                    self.seen[i] = self.serial[i]
                    self._clear_row(i)
                    continue
                c = bool(self.final_conj[i])
                k = self.steps[i] + 1
                total = self.conj[i] + (1 if c else 0)
                run = self.run[i] + 1 if c else 0
                run_max = max(self.run_max[i], run)
                code = None if codes is None else int(codes[i])
                value = self._finish(i, self.prev[i], k, code, total, run_max)
                if value is not None:
                    out[i] = value
                self.seen[i] = self.serial[i]
                self._clear_row(i)
            else:
                if self.serial[i] != self.seen[i]:           # a reset without an ending (env.reset at the start)
                    self.seen[i] = self.serial[i]
                    self._clear_row(i)
                self.steps[i] += 1
                if self.steps[i] == 1 and self.curriculum is not None and self.cur[i] is not None \
                        and self.cur[i].get("spawn_xy") is not None:
                    first.append(i)
                if conj_now[i]:
                    self.conj[i] += 1
                    self.run[i] += 1
                    self.run_max[i] = max(self.run_max[i], self.run[i])
                else:
                    self.run[i] = 0
        if first:
            self._readback(first)
        return out

    def _readback(self, first):
        """First control step of the rows in first: the root xy (env frame) against the booked spawn (READBACK_RULE)."""
        base, torch = self.base, self.torch
        pose, origins = base.robot.data.root_link_pose_w, base.scene.env_origins
        rows = torch.as_tensor(first, dtype=torch.long)
        xy = pose[rows.to(pose.device), :2].detach().to("cpu", torch.float64) \
            - origins[rows.to(origins.device), :2].detach().to("cpu", torch.float64)
        flat = _host(xy)
        for n, i in enumerate(first):
            info = self.cur[i]
            want = info["spawn_xy"]
            dist = math.hypot(flat[2 * n] - want[0], flat[2 * n + 1] - want[1])
            book = self.readback["moved" if info["moved"] else "standard"]
            book["checked"] += 1
            if not math.isfinite(dist) or dist > SPAWN_TOL_M:
                book["mismatches"] += 1
            if math.isfinite(dist):
                book["max_m"] = max(book["max_m"], dist)

    def _finish(self, i, info, k, code, conj_total, conj_run):
        success = code == SUCCESS_CODE
        if info is None:
            self.unknown += 1
            if success:
                self.success_unknown += 1
            return None
        self.episodes += 1
        steps = info["deadline_steps"]
        if k > steps or (code == TIMEOUT_CODE and k != steps):
            self.clock_mismatches += 1
        remaining = max(steps - k, 0)
        comp = self.outcomes.setdefault(info["component"], {"episodes": 0, "successes": 0})
        comp["episodes"] += 1
        self.conj_steps_sum += conj_total
        self.conj_steps_max = max(self.conj_steps_max, conj_total)
        if not success:
            if conj_total >= info["hold_steps"]:
                self.exploit_total += 1
            if conj_run >= info["hold_steps"]:
                self.exploit_run += 1
        value = None
        if success:
            self.successes += 1
            comp["successes"] += 1
            if self.bonus is not None:
                value = bonus_value(self.bonus["b0"], self.cap, self.gamma, remaining)
                if not math.isfinite(value):
                    self.nonfinite += 1
                self.bonus_count += 1
                self.bonus_sum += value
                self.bonus_min = value if self.bonus_min is None else min(self.bonus_min, value)
                self.bonus_max = value if self.bonus_max is None else max(self.bonus_max, value)
                self.remaining_min = remaining if self.remaining_min is None else min(self.remaining_min, remaining)
                self.remaining_max = remaining if self.remaining_max is None else max(self.remaining_max, remaining)
        if self.curriculum is not None and info["moved"] and info["level"] == self.level \
                and self.level < len(self.levels) - 1:
            self.window.append(bool(success))
            if len(self.window) == WINDOW and sum(self.window) >= PROMOTE_SUCCESSES:
                wins = int(sum(self.window))
                self.level += 1
                self.window.clear()
                step = None
                if self.timestep is not None:
                    try:
                        step = int(self.timestep()) + 1
                    except Exception:  # noqa: BLE001 - bookkeeping only
                        step = None
                self.history.append({"level": self.level, "distance_m": self.levels[self.level], "env_step": step,
                                     "window_successes": wins, "window_episodes": WINDOW})
        return value

    # ---------------------------------------------------------------- summary
    def problems(self):
        out = []
        if self.bonus is not None and self.bonus_count != self.successes:
            out.append("bonus count %d != successes of known episodes %d" % (self.bonus_count, self.successes))
        if self.bonus is None and self.bonus_count:
            out.append("bonus paid without the switch")
        levels = [h["level"] for h in self.history]
        if levels and levels != list(range(len(levels))):
            out.append("level history %s is not 0, 1, 2, ..." % levels)
        if self.curriculum is not None and self.level != (levels[-1] if levels else 0):
            out.append("final level %d differs from the history" % self.level)
        if self.nonfinite:
            out.append("%d non-finite bonus values" % self.nonfinite)
        for value in (self.bonus_min, self.bonus_max, self.bonus_sum):
            if value is not None and not math.isfinite(value):
                out.append("non-finite bonus statistic")
        if self.clock_mismatches:
            out.append("%d episodes whose counted control steps disagree with the oracle deadline"
                       % self.clock_mismatches)
        if self.component_mismatches:
            out.append("%d component mismatches" % self.component_mismatches)
        far = [self.readback[key]["mismatches"] for key in ("moved", "standard")]
        if sum(far):
            out.append("%d first-step spawn readbacks further than %.1f m from the booked spawn (moved %d, standard %d)"
                       % (sum(far), SPAWN_TOL_M, far[0], far[1]))
        return out

    def summary(self):
        try:
            bad = self.problems()
        except Exception as exc:  # noqa: BLE001 - recorded; effective() then fails the completion check
            bad = ["%s: %s" % (type(exc).__name__, exc)]
        cur = None
        if self.curriculum is not None:
            cur = dict(self.curriculum, level_history=[dict(h) for h in self.history], final_level=self.level,
                       final_distance_m=self.levels[self.level],
                       reached_standard=self.level == len(self.levels) - 1,
                       window_now={"episodes": len(self.window), "successes": int(sum(self.window))},
                       rows_per_component={k: dict(v) for k, v in sorted(self.rows.items())},
                       spawn_readback={"tolerance_m": SPAWN_TOL_M, "rule": READBACK_RULE,
                                       "moved": dict(self.readback["moved"]),
                                       "standard": dict(self.readback["standard"])},
                       spawn_hash_note=SPAWN_HASH_NOTE)
        bonus = None
        if self.bonus is not None:
            bonus = dict(self.bonus, cap=self.cap, cap_terms=dict(self.cap_terms), count=self.bonus_count,
                         min=self.bonus_min, max=self.bonus_max,
                         mean=(self.bonus_sum / self.bonus_count) if self.bonus_count else None,
                         remaining_steps_min=self.remaining_min, remaining_steps_max=self.remaining_max)
        return {"version": G77S7_VERSION, "rule": RULE, "carrier": self.blk["carrier"], "task": self.blk["task"],
                "vehicle": self.blk["vehicle"], "gamma": self.gamma, "env_module": self.env_module,
                "curriculum": cur, "bonus": bonus,
                "episodes": {"finished_known": self.episodes, "finished_unknown": self.unknown,
                             "successes_known": self.successes, "successes_unknown": self.success_unknown,
                             "unsynced_endings": self.unsynced, "resets": self.resets,
                             "journal_reset_calls": self.reset_calls,
                             "per_component": {k: dict(v) for k, v in sorted(self.outcomes.items())}},
                "exploit_measurement": {
                    "rule": "per finished episode the control steps with the oracle conjunction (the flag the reward "
                            "pays reference_reward_success_bonus for); counted: episodes that did NOT succeed although "
                            "they had >= hold steps of it (total / longest continuous run)",
                    "hold_steps": sorted(self.hold_steps_seen),
                    "conjunction_steps_total": self.conj_steps_sum, "conjunction_steps_max_episode": self.conj_steps_max,
                    "conjunction_steps_mean": (self.conj_steps_sum / self.episodes) if self.episodes else None,
                    "not_success_with_total_ge_hold": self.exploit_total,
                    "not_success_with_run_ge_hold": self.exploit_run},
                "clock_mismatches": self.clock_mismatches, "component_mismatches": self.component_mismatches,
                "problems": bad, "consistent": not bad}


def install(base, env_cfg, plan, timestep=None, package_root=None, modules=None):
    """None without the switches; else the installed Step7 (append it to StepMonitor.extras)."""
    blk = plan.get("g77s7")
    if blk is None:
        return None
    if plan.get("carrier") != CARRIER:
        raise G77S7Error("G77 step 7 is defined for the docking carrier only (got %r)" % (plan.get("carrier"),))
    return Step7(base, env_cfg, blk, plan, timestep=timestep, package_root=package_root, modules=modules)


def effective(fix):
    """Completion check: ppo_fix.json carries a consistent g77s7_dock entry (books balanced, levels only up, finite)."""
    entry = fix.get("g77s7_dock") or {}
    return entry.get("consistent") is True and not entry.get("problems")
