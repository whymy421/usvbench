"""G77 step 9 (NC 76 section 6 step 9; design G77_STEP789_DESIGN_20261110.md section 5): harbour mission helpers.
DEV CANDIDATE on top of the steps 7-9 base; journal harbour_mission (carrier harbor_mission) only. tasks/ is NOT
edited: every change is an instance-attribute wrapper installed by scripts/ on the running env.

Two independent switches of train_journal_ppo.py (CLI only, no environment variable):
* --g77s9-segments W   segment-wise training, then chaining (training only).
* --g77s9-next-target  the observation channels 46-48 carry the NEXT target while the stage is < 2 (training AND
                       evaluation: scripts/g77s9_eval_launch.py installs the same hook around the frozen evaluator).
Without both switches NOTHING here runs: no preflight block 'g77s9', no ppo_fix.json 'g77s9_harbour', no wrapper.

Real env facts this module relies on (tasks/harbor_mission/harbor_mission_env.py unless noted):
* journal mode binds _get_dones / _reset_idx / _get_observations as INSTANCE attributes (:1620-1627); _get_rewards
  stays the class method (G77C v3 wraps it, ppo_penalty_g77c.py). Isaac Lab call order per step: _get_dones,
  _get_rewards, _reset_idx(done rows), _get_observations (harbour_journal_fixtures.py:193-209 mirrors it).
* stage = oracle.stage() mirrored into base.phase by _journal_mirror_task_state (:1840, :1847);
  0 departure, 1 transit, 2 docking, 3 complete (harbor_journal.py:832-838).
* codes: journal_dones publishes base.termination_reason (journal_env_mixin.py:534-537, termination_reason.py:
  190-192); 0 = running. A row this module force-ends keeps code 0.
* the env's stage bonus: reward_stage_goal_bonus + reward_stage_time_bonus x remaining_fraction, remaining_fraction
  = clamp((max_episode_length - episode_length_buf) / max(max_episode_length, 1), 0, 1) (:1007-1016).
* spawn phase: the global int base._jspawn_phase (:1589) is read by _journal_reset_idx for the spawn pose, the
  family hashes, the legacy automaton fields and oracle.reset_rows (:1951, :1973, :2004, :2035); the oracle keeps a
  per-row spawn_phase and accepts only 0 / 2 (harbor_journal.py:484-486, :496).
* observation 49-D (:2066-2114): 0-2 current target (dot, cross, distance / stage span), 3-5 kinematics, 6-41 rays,
  42-45 stage one-hot, 46-47 dock alignment, 48 dwell; 46-48 are zero unless stage == 2 (:2108-2112). The current
  target is gate_mid[gate_index] (gate_index = oracle.gate_passed()[:, :3].sum(-1).clamp(max=2)) for stage < 2 and
  the berth point for stage >= 2 (:2084-2089); position = journal_estimates(...).position (:2077), heading = the
  true forward (:2071); journal_estimates must run exactly once per control step (hydro_v2_layer.py:770-785) and the
  mixin stores its result in base.journal_estimate (journal_env_mixin.py:683-692).

SEGMENTS (--g77s9-segments W). Segment A: every row starts at spawn phase 0 and is ended (terminated, code 0) as soon
as its stage reaches 1; segment B: the same up to stage 2; segment C (chained): rows with an even env index start at
spawn phase 2 (dock phase), odd rows at 0, no forced end. A row keeps the rules of the segment in which its episode
started. Segment success = the episode was force-ended. Advance when, among the last W finished episodes that started
in the current segment, at least half are segment successes; never back; the window is cleared on advance. A forced
end pays the env's stage-bonus formula once, through StepMonitor.extras (raw reward units). Known side effects
(recorded in summary(), not fixed): a forced row's D7 / appearing row is stamped 'aborted' by journal_reset
(journal_env_mixin.py:593-597, :659-661); its oracle result / episode_contract_result is NOT exported (only
oracle-finished rows are, :1819-1821), so the env's episode_* buffers keep the previous episode; with mixed starts
the export stamps the GLOBAL _jspawn_phase (:1890, :1905); StepMonitor re-reads a forced row's previous appearing
stamp (episode_appearing_hazards is only latched for code != 0, journal_env_mixin.py:540-551). The dock-conjunction
farming risk (+reward_dock_conjunction per step, :1002-1003, :1026) is measured only.
Chained starts are read back (fail closed): right after each grouped reset the stage of the reset rows (base.phase,
written by _journal_reset_idx, :2005) must equal the spawn phase of their group; a mismatch is counted, makes
summary() inconsistent and so fails the trainer's completion check (infrastructure failure, never a silent run).

NEXT TARGET (--g77s9-next-target). For stage < 2 the channels 46-48 become (dot, cross, distance / span) of the
target after the current one (departure gate 1 -> gate 2 -> transit exit -> berth point), the same algorithm as
channels 0-2; span = the stage span in which that target is the current one (= gate_index). Stage >= 2 rows keep
the env's values. The position is the estimate the env computed this step (base.journal_estimate), never a second
journal_estimates call; no random number is drawn. One pure function (next_target_channels / apply_next_target)
serves the trainer and the evaluation launcher.
Pure Python at import (torch is imported inside the functions).
"""
from __future__ import annotations

import hashlib
import math
from collections import deque
from pathlib import Path

G77S9_VERSION = "g77s9-harbour-segments-next-target-v1"
HOOK_VERSION = "g77s9-next-target-hook-v1"
CLI_SEGMENTS = "--g77s9-segments"
CLI_NEXT_TARGET = "--g77s9-next-target"
CARRIER = "harbor_mission"
SEGMENT_NAMES = ("A_departure", "B_transit", "C_chained")
SEGMENT_TARGET_STAGE = (1, 2, None)             # stage at which a row of that segment is force-ended (None: never)
ADVANCE_FRACTION = 0.5
DOCK_START_PHASE = 2
FULL_START_PHASE = 0
NO_FORCE = 99                                   # target stage of a row that is never force-ended
OBS_DIM = 49
NEXT_SLICE = (46, 49)
MAX_WINDOW = 100000
SUCCESS_CODE = 1
WRAPPER_MARK = "g77s9_wrapper"
MODULE_PATH = Path(__file__).resolve()
RULE_SEGMENTS = ("G77 step 9 segments: A = spawn phase 0, forced end (terminated, code 0) at stage >= 1; B = the same "
                 "at stage >= 2; C = even env rows start at spawn phase 2, odd rows at 0, no forced end; a row keeps "
                 "the rules of the segment its episode started in; advance when at least half of the last W finished "
                 "episodes started in the current segment were force-ended (never back); a forced end pays "
                 "reward_stage_goal_bonus + reward_stage_time_bonus x remaining_fraction once (the env's stage-bonus "
                 "formula, raw units) through StepMonitor.extras")
RULE_PHASE_READBACK = ("chained starts: right after each grouped reset the stage of the reset rows (base.phase) is "
                       "read back and must equal the spawn phase of their group (2 for even env rows, 0 for odd "
                       "rows); a mismatch is counted and makes the summary inconsistent (the run then fails its "
                       "completion check)")
RULE_NEXT_TARGET = ("G77 step 9 next target: for stage < 2 the observation channels 46-48 (zero in the env) carry "
                    "(dot, cross, distance / stage span) of the target after the current one (gate 1 -> gate 2 -> "
                    "transit exit -> berth point), computed like channels 0-2 from the estimate the env already "
                    "computed; stage >= 2 rows unchanged; training and evaluation (scripts/g77s9_eval_launch.py)")
DISCLOSURE = "the harbour PPO policy trained with --g77s9-next-target observes 3 extra numbers (channels 46-48)"
SIDE_EFFECTS = ("forced rows: D7 / appearing rows stamped 'aborted' (journal_env_mixin.py:593-597, :659-661); no "
                "contract export for the forced episode (episode_* buffers keep the previous episode); mixed starts: "
                "exports stamp the global _jspawn_phase; StepMonitor re-reads a forced row's previous appearing "
                "stamp; dock-conjunction farming measured only")


class G77S9Error(ValueError):
    """A step-9 switch, env or book-keeping problem (refused at preflight / fails the run closed)."""


def module_sha256():
    return hashlib.sha256(MODULE_PATH.read_bytes()).hexdigest()


# ------------------------------------------------------------------ preflight
def parse_window(value):
    """W of --g77s9-segments: an integer 1 <= W <= MAX_WINDOW (text of ASCII digits or an int)."""
    if value is None or isinstance(value, bool):
        raise G77S9Error("%s needs a whole number of episodes (got %r)" % (CLI_SEGMENTS, value))
    if isinstance(value, int):
        window = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not (text.isascii() and text.isdigit()):
            raise G77S9Error("%s must be a whole number of episodes (got %r)" % (CLI_SEGMENTS, value))
        window = int(text)
    else:
        raise G77S9Error("%s must be a whole number of episodes (got %r)" % (CLI_SEGMENTS, value))
    if not 1 <= window <= MAX_WINDOW:
        raise G77S9Error("%s must satisfy 1 <= W <= %d (got %r)" % (CLI_SEGMENTS, MAX_WINDOW, value))
    return window


def block(segments, next_target, info):
    """The preflight 'g77s9' block, or None when neither switch is given (base behaviour)."""
    if next_target not in (True, False, None):
        raise G77S9Error("%s is a flag (got %r)" % (CLI_NEXT_TARGET, next_target))
    if segments is None and not next_target:
        return None
    carrier = (info or {}).get("carrier")
    if carrier != CARRIER:
        raise G77S9Error("G77 step 9 (%s / %s) is defined for the journal harbour mission only (carrier %s; got "
                         "task %r, carrier %r)" % (CLI_SEGMENTS, CLI_NEXT_TARGET, CARRIER,
                                                   (info or {}).get("journal_task"), carrier))
    seg = None
    if segments is not None:
        window = parse_window(segments)
        seg = {"switch": CLI_SEGMENTS, "switch_text": str(segments), "window": window,
               "advance_fraction": ADVANCE_FRACTION, "segments": list(SEGMENT_NAMES),
               "target_stage": list(SEGMENT_TARGET_STAGE), "forced_end": "terminated=True, truncated=False, code 0",
               "chained_starts": "even env index: spawn phase %d (dock); odd: %d (full)"
                                 % (DOCK_START_PHASE, FULL_START_PHASE),
               "bonus": "cfg.reward_stage_goal_bonus + cfg.reward_stage_time_bonus x remaining_fraction (env "
                        "harbor_mission_env.py:1007-1016), once per forced end, raw reward units",
               "rule": RULE_SEGMENTS}
    nxt = None
    if next_target:
        nxt = {"switch": CLI_NEXT_TARGET, "hook_version": HOOK_VERSION, "obs_slice": list(NEXT_SLICE),
               "obs_dim": OBS_DIM, "rule": RULE_NEXT_TARGET, "evaluation": "scripts/g77s9_eval_launch.py (same hook)",
               "disclosure": DISCLOSURE}
    return {"version": G77S9_VERSION, "carrier": carrier, "journal_task": info.get("journal_task"),
            "vehicle": info.get("vehicle"), "segments": seg, "next_target": nxt,
            "training_only": "segments, forced ends and the segment bonus act in the training process only"}


# ------------------------------------------------------------------ shared helpers
def _bound(base, name):
    """The journal instance attribute ``name`` (harbor_mission_env.py:1620-1627), refusing a second step-9 wrap."""
    fn = vars(base).get(name) if hasattr(base, "__dict__") else None
    if not callable(fn):
        raise G77S9Error("the env has no instance-bound %s (not a journal harbour env, harbor_mission_env.py:1622-1624)"
                         % name)
    if getattr(fn, WRAPPER_MARK, False):
        raise G77S9Error("%s is already wrapped by G77 step 9 (installed twice?)" % name)
    return fn


def _need(base, names):
    missing = [n for n in names if not hasattr(base, n)]
    if missing:
        raise G77S9Error("the env lacks %s (not a journal harbour env)" % ", ".join(missing))


def _mark(fn):
    setattr(fn, WRAPPER_MARK, True)
    return fn


# ------------------------------------------------------------------ next target (pure function + hook)
def next_target_channels(gate_index, gate_mid, berth, position, forward, span):
    """(dot, cross, distance / span) [N,3] of the target after the current one.

    gate_index [N] long = the env's current gate index (oracle.gate_passed()[:, :3].sum(-1).clamp(max=2));
    gate_mid [N,4,2] env-local gate midpoints (departure_1, departure_2, transit_exit, berth_mouth); berth [N,2]
    env-local berth point; position [N,2] the estimate; forward [N,2] unit heading; span [N,3] stage_end_x -
    stage_start_x. Next index = gate_index + 1: 1, 2 -> that gate midpoint, 3 -> the berth point (the stage-2 target
    of channels 0-2). Normalised by the span of the stage in which that target is current (index gate_index). Same
    float ops and order as harbor_mission_env.py:2090-2096."""
    import torch
    n = gate_index.shape[0]
    rows = torch.arange(n, device=gate_index.device)
    nxt = (gate_index + 1).clamp(max=3)
    gate_target = gate_mid[rows, nxt.clamp(max=2)]
    target = torch.where((nxt >= 3).unsqueeze(-1), berth, gate_target)
    to_target = target - position
    distance = torch.norm(to_target, dim=-1, keepdim=True)
    direction = to_target / distance.clamp_min(1.0e-6)
    dot = torch.sum(forward * direction, dim=-1, keepdim=True)
    cross = forward[:, 0:1] * direction[:, 1:2] - forward[:, 1:2] * direction[:, 0:1]
    stage_span = torch.gather(span, 1, gate_index.clamp(min=0, max=2).unsqueeze(-1))
    distance_norm = torch.clamp(distance / stage_span.clamp_min(1.0e-6), 0.0, 1.0)
    return torch.hstack((dot, cross, distance_norm))


def apply_next_target(observation, stage, channels):
    """A NEW [N,49] observation: channels 46-48 replaced by ``channels`` on the rows with stage < 2."""
    import torch
    if observation.dim() != 2 or observation.shape[-1] != OBS_DIM:
        raise G77S9Error("the harbour policy observation must be [N,%d] (got %s)" % (OBS_DIM, tuple(observation.shape)))
    lo, hi = NEXT_SLICE
    mask = (stage < 2).unsqueeze(-1)
    tail = torch.where(mask, channels.to(observation.dtype), observation[:, lo:hi])
    return torch.cat((observation[:, :lo], tail), -1)


def env_inputs(base, estimate):
    """The pure function's inputs, read from the env the way _journal_get_observations reads them (:2068-2095)."""
    import torch
    forward = base._forward_2d()
    dtype, dev = forward.dtype, forward.device
    stage = base.phase.clamp(max=3)
    gate_index = base._oracle.gate_passed()[:, :3].sum(-1).clamp(max=2).to(dev)
    gate_mid = torch.as_tensor(base._jgate_mid).to(device=dev, dtype=dtype)
    berth = base.berth_point - base.scene.env_origins[:, :2]
    position = estimate.position.to(device=dev, dtype=dtype)
    span = base.stage_end_x - base.stage_start_x
    return stage, dict(gate_index=gate_index, gate_mid=gate_mid, berth=berth.to(dtype), position=position,
                       forward=forward, span=span.to(dtype))


class NextTargetHook:
    """Wraps the env's instance-bound _get_observations (harbor_mission_env.py:1624); the estimate is the one the
    wrapped call produced (base.journal_estimate must be a NEW object after the call, else fail closed)."""

    def __init__(self, base):
        _need(base, ("phase", "_oracle", "_jgate_mid", "berth_point", "scene", "stage_start_x", "stage_end_x",
                     "_forward_2d"))
        if not callable(getattr(base._oracle, "gate_passed", None)):
            raise G77S9Error("the env's oracle has no gate_passed() (harbor_journal.py:840)")
        original = _bound(base, "_get_observations")
        self.base, self.original = base, original
        self.calls = 0
        self._rows = None
        me = self

        def get_observations(*args, **kwargs):
            before = getattr(base, "journal_estimate", None)
            out = original(*args, **kwargs)
            estimate = getattr(base, "journal_estimate", None)
            if estimate is None or estimate is before:
                raise G77S9Error("the env's observation did not produce a fresh journal_estimate this step "
                                 "(journal_env_mixin.py:690); the next-target hook never estimates again")
            stage, inputs = env_inputs(base, estimate)
            channels = next_target_channels(**inputs)
            out = dict(out)
            out["policy"] = apply_next_target(out["policy"], stage, channels)
            rows = (stage < 2).sum()
            me._rows = rows if me._rows is None else me._rows + rows
            me.calls += 1
            return out

        base._get_observations = _mark(get_observations)

    def rows_modified(self):
        return 0 if self._rows is None else int(self._rows)

    def summary(self):
        return {"installed": True, "hook_version": HOOK_VERSION, "obs_slice": list(NEXT_SLICE), "calls": self.calls,
                "rows_modified": self.rows_modified(), "module_sha256": module_sha256(), "rule": RULE_NEXT_TARGET,
                "disclosure": DISCLOSURE}


def install_next_target(base):
    """The ONE hook installer (trainer and scripts/g77s9_eval_launch.py)."""
    return NextTargetHook(base)


# ------------------------------------------------------------------ segments
def _rate(successes, episodes):
    return None if episodes == 0 else successes / episodes


class Segments:
    """Forced segment ends (_get_dones wrapper), grouped chained starts (_reset_idx wrapper) and the books / bonus
    (rewards(dones, codes) for StepMonitor.extras)."""

    def __init__(self, blk, base, num_envs, timestep=None):
        _need(base, ("phase", "episode_length_buf", "max_episode_length", "_jspawn_phase", "_phase_at_step_start",
                     "_dock_state", "cfg"))
        if int(base._jspawn_phase) != FULL_START_PHASE:
            raise G77S9Error("segments need the env's spawn phase %d (got _jspawn_phase %r)"
                             % (FULL_START_PHASE, base._jspawn_phase))
        if int(getattr(base, "num_envs", num_envs)) != int(num_envs):
            raise G77S9Error("the env has %r rows, the plan %r" % (getattr(base, "num_envs", None), num_envs))
        cfg = base.cfg
        self.goal = getattr(cfg, "reward_stage_goal_bonus", None)
        self.time = getattr(cfg, "reward_stage_time_bonus", None)
        for name, value in (("reward_stage_goal_bonus", self.goal), ("reward_stage_time_bonus", self.time)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise G77S9Error("env cfg %s must be a finite non-negative number (got %r)" % (name, value))
        self.goal, self.time = float(self.goal), float(self.time)
        dones_fn = _bound(base, "_get_dones")
        reset_fn = _bound(base, "_reset_idx")
        import torch
        self.base, self.n = base, int(num_envs)
        self.window_size = int(blk["window"])
        self.timestep = timestep or (lambda: None)
        dev = base.phase.device
        self._target = torch.full((self.n,), NO_FORCE, dtype=torch.long, device=dev)
        self._conj = torch.zeros(self.n, dtype=torch.long, device=dev)
        self.segment = 0
        self.window = deque(maxlen=self.window_size)
        self.history = [{"segment": SEGMENT_NAMES[0], "index": 0, "entered_at_timestep": self.timestep(),
                         "window_successes": None, "window_size": self.window_size}]
        self.start_segment = [None] * self.n            # segment of the RUNNING episode (None: started before install)
        self.start_phase = [None] * self.n
        self.ended = {}                                  # row -> (segment, start phase, conjunction steps) this step
        self._forced = {}                                # row -> remaining fraction (forced this step)
        self.per_segment = [{"episodes": 0, "segment_successes": 0, "forced_ends": 0, "codes": {}}
                            for _ in SEGMENT_NAMES]
        self.unknown_episodes = 0
        self.chained = {"dock_start": {"episodes": 0, "successes": 0}, "full_start": {"episodes": 0, "successes": 0}}
        self.chained_resets = {"dock_start": 0, "full_start": 0}
        self.chained_phase = {"checked": 0, "mismatches": 0}     # stage read back right after a grouped reset
        self.forced_total = 0
        self.bonus_count, self.bonus_min, self.bonus_max, self.bonus_sum = 0, None, None, 0.0
        self.calls = {"get_dones": 0, "reset_idx": 0, "rewards": 0}
        self.stale_appearing = 0
        hold = getattr(base, "required_hold_steps", None)
        self.required_hold_steps = None if hold is None else int(hold)
        self.dock_pay = float(getattr(cfg, "reward_dock_conjunction", 0.0) or 0.0)
        self.farm = {"episodes": 0, "episodes_with_conjunction": 0, "conjunction_steps_total": 0,
                     "conjunction_steps_max": 0, "episodes_hold_reached_without_success": 0}
        me = self

        def get_dones(*args, **kwargs):
            terminated, truncated = dones_fn(*args, **kwargs)
            return me._after_dones(terminated, truncated), truncated

        def reset_idx(env_ids=None, *args, **kwargs):
            return me._reset(reset_fn, env_ids, *args, **kwargs)

        base._get_dones = _mark(get_dones)
        base._reset_idx = _mark(reset_idx)

    # -- env side (inside env.step) --
    def _after_dones(self, terminated, truncated):
        import torch
        self.calls["get_dones"] += 1
        self.ended = {}
        self._forced = {}
        base = self.base
        at_start = base._phase_at_step_start                       # measured: the reward's dock pay term (:1002-1003)
        pay = (at_start < 3) & (at_start == 2) & base._dock_state()[3]
        self._conj += pay.to(self._conj.dtype)
        done = terminated | truncated
        mask = (base.phase >= self._target) & ~done
        if not bool(mask.any()):
            return terminated
        rows = mask.nonzero().flatten().tolist()
        length = float(base.max_episode_length)
        fraction = torch.clamp((base.max_episode_length - base.episode_length_buf.float()) / max(length, 1.0),
                               min=0.0, max=1.0)
        self._forced = dict(zip(rows, [float(v) for v in fraction[mask].tolist()]))
        return terminated | mask

    @staticmethod
    def _ids(env_ids, n):
        if env_ids is None:
            return list(range(n))
        if hasattr(env_ids, "tolist"):
            return [int(v) for v in env_ids.reshape(-1).tolist()]
        return [int(v) for v in env_ids]

    def _reset(self, original, env_ids, *args, **kwargs):
        import torch
        self.calls["reset_idx"] += 1
        base = self.base
        ids = self._ids(env_ids, self.n)
        dev = self._conj.device
        idx = torch.as_tensor(ids, dtype=torch.long, device=dev)
        if ids:
            conj = self._conj[idx].tolist()
            for i, c in zip(ids, conj):
                self.ended[i] = (self.start_segment[i], self.start_phase[i], int(c))
        seg = self.segment
        if SEGMENT_TARGET_STAGE[seg] is None and ids:
            device = env_ids.device if hasattr(env_ids, "device") else dev
            groups = ((DOCK_START_PHASE, [i for i in ids if i % 2 == 0]), (FULL_START_PHASE, [i for i in ids if i % 2]))
            saved = base._jspawn_phase
            result = None
            try:
                for phase, rows in groups:
                    if rows:
                        base._jspawn_phase = phase
                        result = original(torch.as_tensor(rows, dtype=torch.long, device=device), *args, **kwargs)
                        self._phase_readback(rows, phase)
            finally:
                base._jspawn_phase = saved
            phases = [DOCK_START_PHASE if i % 2 == 0 else FULL_START_PHASE for i in ids]
            for p in phases:
                self.chained_resets["dock_start" if p == DOCK_START_PHASE else "full_start"] += 1
        else:
            result = original(env_ids, *args, **kwargs)
            phases = [int(base._jspawn_phase)] * len(ids)
        target = SEGMENT_TARGET_STAGE[seg]
        for i, p in zip(ids, phases):
            self.start_segment[i] = seg
            self.start_phase[i] = p
        if ids:
            self._target[idx] = NO_FORCE if target is None else int(target)
            self._conj[idx] = 0
        return result

    def _phase_readback(self, rows, phase):
        """Count-only check (RULE_PHASE_READBACK): the stage of the rows just reset equals the group's spawn phase."""
        import torch
        stage = self.base.phase
        got = stage[torch.as_tensor(rows, dtype=torch.long, device=stage.device)].tolist()
        self.chained_phase["checked"] += len(rows)
        self.chained_phase["mismatches"] += sum(1 for v in got if int(v) != int(phase))

    # -- trainer side (StepMonitor.extras, after env.step) --
    def rewards(self, dones, codes):
        self.calls["rewards"] += 1
        forced, ended = self._forced, self.ended
        self._forced, self.ended = {}, {}
        if codes is None:
            raise G77S9Error("the env publishes no termination codes (journal_env_mixin.py:537)")
        done_rows = [i for i, d in enumerate(dones) if d]
        missing = [i for i in forced if i not in done_rows]
        if missing:
            raise G77S9Error("force-ended rows %s are not done in the env's step output" % missing)
        out = {}
        stamps = getattr(self.base, "episode_appearing_hazards", None)
        for i in done_rows:
            if i not in ended:
                raise G77S9Error("done row %d was not reset through the step-9 _reset_idx wrapper" % i)
            seg, phase, conj = ended[i]
            code = int(codes[i])
            if i in forced:
                if code != 0:
                    raise G77S9Error("force-ended row %d carries code %d (expected 0, running)" % (i, code))
                value = self.goal + self.time * forced[i]
                if not math.isfinite(value):
                    raise G77S9Error("non-finite segment bonus on row %d" % i)
                out[i] = value
                self.forced_total += 1
                self.bonus_count += 1
                self.bonus_sum += value
                self.bonus_min = value if self.bonus_min is None else min(self.bonus_min, value)
                self.bonus_max = value if self.bonus_max is None else max(self.bonus_max, value)
                if stamps is not None and i < len(stamps) and isinstance(stamps[i], dict):
                    self.stale_appearing += 1
            self._farm(conj, code)
            if seg is None:
                self.unknown_episodes += 1
                continue
            books = self.per_segment[seg]
            books["episodes"] += 1
            books["codes"][str(code)] = books["codes"].get(str(code), 0) + 1
            if i in forced:
                books["forced_ends"] += 1
                books["segment_successes"] += 1
            if SEGMENT_TARGET_STAGE[seg] is None:
                key = "dock_start" if phase == DOCK_START_PHASE else "full_start"
                self.chained[key]["episodes"] += 1
                self.chained[key]["successes"] += int(code == SUCCESS_CODE)
            elif seg == self.segment:
                self.window.append(i in forced)
                self._maybe_advance()
        return out

    def _farm(self, conj, code):
        f = self.farm
        f["episodes"] += 1
        f["conjunction_steps_total"] += conj
        f["conjunction_steps_max"] = max(f["conjunction_steps_max"], conj)
        f["episodes_with_conjunction"] += int(conj > 0)
        if self.required_hold_steps is not None and conj >= self.required_hold_steps and code != SUCCESS_CODE:
            f["episodes_hold_reached_without_success"] += 1

    def _maybe_advance(self):
        if len(self.window) < self.window_size or SEGMENT_TARGET_STAGE[self.segment] is None:
            return
        wins = sum(1 for v in self.window if v)
        if wins < ADVANCE_FRACTION * self.window_size:
            return
        self.segment += 1
        self.history.append({"segment": SEGMENT_NAMES[self.segment], "index": self.segment,
                             "entered_at_timestep": self.timestep(), "window_successes": wins,
                             "window_size": self.window_size})
        self.window.clear()

    def problems(self):
        out = []
        total = sum(s["episodes"] for s in self.per_segment) + self.unknown_episodes
        if total != self.farm["episodes"]:
            out.append("episodes %d != measured episodes %d" % (total, self.farm["episodes"]))
        known = sum(s["forced_ends"] for s in self.per_segment)
        if self.forced_total != self.bonus_count or self.forced_total != known:
            out.append("forced ends %d / bonus payments %d / per-segment forced ends %d differ"
                       % (self.forced_total, self.bonus_count, known))
        for name, s in zip(SEGMENT_NAMES, self.per_segment):
            if s["segment_successes"] != s["forced_ends"] or s["segment_successes"] > s["episodes"]:
                out.append("segment %s books inconsistent" % name)
            if sum(s["codes"].values()) != s["episodes"]:
                out.append("segment %s code counts differ from its episodes" % name)
        c = self.per_segment[2]
        if c["forced_ends"] or self.chained["dock_start"]["episodes"] + self.chained["full_start"]["episodes"] != \
                c["episodes"]:
            out.append("chained segment books inconsistent")
        checked, wrong = self.chained_phase["checked"], self.chained_phase["mismatches"]
        if wrong:
            out.append("%d of %d chained resets left a stage that differs from the spawn phase of the row"
                       % (wrong, checked))
        if checked != sum(self.chained_resets.values()):
            out.append("chained phase readbacks %d != chained resets %d" % (checked, sum(self.chained_resets.values())))
        indices = [h["index"] for h in self.history]
        if indices != list(range(len(indices))) or self.segment != indices[-1]:
            out.append("segment history is not monotone")
        for value in (self.bonus_min, self.bonus_max, self.bonus_sum):
            if value is not None and not math.isfinite(value):
                out.append("non-finite bonus statistic")
        return out

    def summary(self):
        base = self.base
        dock, full = self.chained["dock_start"], self.chained["full_start"]
        f = dict(self.farm)
        f.update(reward_dock_conjunction=self.dock_pay, required_hold_steps=self.required_hold_steps,
                 conjunction_steps_mean=None if f["episodes"] == 0 else f["conjunction_steps_total"] / f["episodes"],
                 measured="steps of an episode where the env's _get_rewards pays reward_dock_conjunction "
                          "(phase at step start == 2 and the legacy _dock_state conjunction, "
                          "harbor_mission_env.py:1002-1003); measured only, not changed")
        return {"window": self.window_size, "advance_fraction": ADVANCE_FRACTION, "rule": RULE_SEGMENTS,
                "history": [dict(h) for h in self.history], "final_segment": SEGMENT_NAMES[self.segment],
                "final_segment_index": self.segment, "reached_chained": self.segment == 2,
                "current_window": {"episodes": len(self.window), "segment_successes": sum(1 for v in self.window if v)},
                "per_segment": {name: {"episodes": s["episodes"], "segment_successes": s["segment_successes"],
                                       "forced_ends": s["forced_ends"], "codes": dict(sorted(s["codes"].items()))}
                                for name, s in zip(SEGMENT_NAMES, self.per_segment)},
                "episodes_started_before_install": self.unknown_episodes,
                "chained": {"dock_start": dict(dock, success_rate=_rate(dock["successes"], dock["episodes"])),
                            "full_start": dict(full, success_rate=_rate(full["successes"], full["episodes"])),
                            "resets": dict(self.chained_resets),
                            "phase_readback": dict(self.chained_phase, rule=RULE_PHASE_READBACK)},
                "forced_ends": self.forced_total,
                "segment_bonus": {"count": self.bonus_count, "min": self.bonus_min, "max": self.bonus_max,
                                  "mean": None if self.bonus_count == 0 else self.bonus_sum / self.bonus_count,
                                  "goal_bonus": self.goal, "time_bonus": self.time},
                "farming": f, "calls": dict(self.calls),
                "side_effects": {"text": SIDE_EFFECTS,
                                 "aborted_dynamic_stamps": len(getattr(base, "journal_aborted_dynamic_hazards", None)
                                                               or []),
                                 "aborted_appearing_stamps": len(getattr(base, "journal_aborted_appearing_hazards",
                                                                         None) or []),
                                 "forced_rows_with_a_previous_appearing_stamp": self.stale_appearing}}


# ------------------------------------------------------------------ install / summary / completion check
class Harbour:
    """The installed step-9 helpers; ``extras`` (segments or None) goes to StepMonitor.extras."""

    def __init__(self, blk, base, num_envs, timestep=None):
        self.blk = blk
        self.segments = None
        self.hook = None
        if blk.get("segments") is not None:
            self.segments = Segments(blk["segments"], base, num_envs, timestep)
        if blk.get("next_target") is not None:
            self.hook = install_next_target(base)
        self.extras = self.segments

    def problems(self):
        out = [] if self.segments is None else self.segments.problems()
        if self.hook is not None and self.hook.calls < 1:
            out.append("the next-target hook was installed but never called")
        return out

    def summary(self):
        try:
            bad = self.problems()
            seg = None if self.segments is None else self.segments.summary()
            hook = None if self.hook is None else self.hook.summary()
        except Exception as exc:  # noqa: BLE001 - recorded; effective() then fails the completion check
            bad, seg, hook = ["%s: %s" % (type(exc).__name__, exc)], None, None
        return {"version": G77S9_VERSION, "block": self.blk, "segments": seg,
                "next_target": hook if self.blk.get("next_target") is not None else None,
                "next_target_installed": self.hook is not None, "problems": bad, "consistent": not bad}


def install(base, plan, timestep=None):
    """None without both switches (nothing installed); else the Harbour helpers (raises G77S9Error)."""
    blk = plan.get("g77s9")
    if blk is None:
        return None
    return Harbour(blk, base, int(plan["num_envs"]), timestep)


def effective(fix):
    """Completion check: ppo_fix.json carries a consistent g77s9_harbour entry (not reaching segment C is no
    failure; it is recorded as reached_chained false)."""
    entry = fix.get("g77s9_harbour") or {}
    return entry.get("consistent") is True and not entry.get("problems")
