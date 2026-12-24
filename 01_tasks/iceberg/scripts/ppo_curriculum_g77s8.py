"""G77 step 8 (NC 76 section 6, step 8; design G77_STEP789_DESIGN_20261110 section 4): obstacle tasks ring /
fortress / iceberg (carrier hazard_nav). DEV CANDIDATE on top of the steps 7-9 base; training only. Nothing under
tasks/ is edited: both parts are wrappers installed on the env instance by scripts/ (the evaluator is a separate
process and never sees them).

Two independent switches (CLI only, no environment variable):
  --g77s8-curriculum W        success-driven obstacle curriculum, W = window of finished episodes (trial value 64)
  --g77s8-geodesic-progress   side test: ONLY the progress reward follows the env's geodesic field
Without both switches NOTHING here runs: no preflight 'g77s8' block, no ppo_fix.json 'g77s8_curriculum' entry, no
env cfg change, no wrapper (block() returns None and every other function is a no-op on None).

Curriculum rule. One global level, 0 = no static obstacle, MAX_LEVEL[task] = the full task (no masking). The env
builds and admits the FULL scenario at every reset (hazard_nav_env.py:3318-3378: build_scenario, the D7 assignment
geometry check, obstacle_active[env_ids] = static); the wrapper of the env's instance attribute _reset_idx (bound by
_journal_init, hazard_nav_env.py:2999-3000) calls it unchanged and THEN sets obstacle_active[e, s] = False for the
static slots s of scenario.static_slots that kept_slots(task, level, scenario) does not keep. Every reader of the
static obstacles (rays, swept / footprint clearance, contact predicate, reward clearance) reads obstacle_active; the
D7 intruder slot (scenario.d7_slot = STATIC_CAPACITY[task]) and the appearing slot (the last storage slot) are never
touched (kept_slots only returns slots of scenario.static_slots, all < d7_slot, checked at every reset).
Ladder (slot numbers = layout storage order, journal_layouts_v2.py / journal_geometry_v2.construct_sealed_ring):
  ring     (n pillars, gate jambs (n-1, 0)): remove k pillars on each side of the gate, k = all, 4, 2, 1, 0
  fortress (inner 0..n_in-1, jambs (n_in-1, 0); outer n_in..n-1, jambs (n-1, n_in)):
           none -> inner only with 2 extra pillars open on each side of its gate -> inner full + outer with 2 extra
           open on each side -> both gates 1 extra open on each side -> full
  iceberg  (slot 0 = the blocker on the start-goal line): keep the first 0, 1, 2 icebergs, then all
Level changes: only episodes that STARTED at the current level count (every mixture component); once the sliding
window holds W of them every finished counted episode is a decision: success rate > UP_RATE (0.70) -> level + 1,
< DOWN_RATE (0.60) -> level - 1 (never below 0, never above MAX_LEVEL); a level change clears the window. The level
a row starts at is the level when its reset ran; DirectRLEnv resets the finished rows BEFORE the trainer sees the
step (dones -> rewards -> reset -> observations), so the reset wrapper keeps the PREVIOUS episode's start record
per row and the StepMonitor extra (rewards(dones, codes) -> {}) reads that saved record. Episodes started before the
wrapper was installed are 'unknown' and never counted.

Geodesic side test. configure() sets env_cfg.reward_progress_geodesic = True BEFORE make_env, so the env allocates
its geodesic buffers (hazard_nav_env.py:292-325), writes the per-row field and the spawn geodesic distance at every
reset (hazard_nav_env.py:3373-3375, _journal_write_geodesic 3440) and its OWN reward code samples the field
(hazard_nav_env.py:1518-1519). The same flag also makes d0_per_env the geodesic spawn distance, which the
observation reads (hazard_nav_env.py:3523-3525); so after every reset the wrapper moves that value to its own
buffer d0_geo and restores d0_per_env to the env's straight-line value (the exact expression of
hazard_nav_env.py:3372 + 3375), and the env's _potential (the only reader of d0 in the progress term,
hazard_nav_env.py:1398-1413, called once from 1520) is wrapped to see d0_geo for the duration of that call. Result:
the progress reward is the env's own geodesic progress, every observation is bit-identical to the base env, the
cut-fee diagnostic (hazard_nav_env.py:1584-1587) keeps the straight-line d0. The env's _journal_write_geodesic
(called by its reset only) is wrapped to time it and, with the curriculum on, to hand it the scenario with the static
slots the current level keeps, so each reset row gets ONE field, built on exactly the slots left active.

Values go to: preflight 'g77s8' (block), ppo_fix.json 'g77s8_curriculum' (summary), completion check effective().
Raw reward units are untouched (the extra never adds reward). Pure Python except for the torch / numpy calls made
on the env's own tensors at reset time.
"""
from __future__ import annotations

import collections
import time

G77S8_VERSION = "g77s8-obstacle-curriculum-v1"
CLI_CURRICULUM = "--g77s8-curriculum"
CLI_GEODESIC = "--g77s8-geodesic-progress"
TASKS = ("ring", "fortress", "iceberg")
CARRIER = "hazard_nav"
UP_RATE = 0.70
DOWN_RATE = 0.60
SUCCESS_CODE = 1                    # tasks/_shared/termination_reason.py:22 SUCCESS = 1
MAX_WINDOW = 100000
MAX_LEVEL = {"ring": 4, "fortress": 4, "iceberg": 3}
RING_SIDE_REMOVED = (None, 4, 2, 1, 0)          # pillars removed on EACH side of the gate; None = all removed
ICEBERG_KEPT = (0, 1, 2)                        # levels 0..2 keep the first m icebergs; level 3 = all
LADDER = {
    "ring": ("no pillar", "4 pillars removed on each side of the gate", "2 removed on each side",
             "1 removed on each side (the jambs)", "full ring"),
    "fortress": ("no pillar", "inner ring only, 2 extra pillars open on each side of the inner gate",
                 "inner ring full + outer ring with 2 extra open on each side of the outer gate",
                 "both gates with 1 extra pillar open on each side", "full fortress"),
    "iceberg": ("no iceberg", "the first iceberg (slot 0, the blocker on the start-goal line)",
                "the first 2 icebergs", "all icebergs"),
}
RULE = ("G77 step 8: success-driven obstacle curriculum on ring / fortress / iceberg (training only): one global "
        "level, level 0 = no static obstacle, the top level = the full task; the env builds and admits the full "
        "scenario, the reset wrapper then sets obstacle_active False on the static slots the level does not keep "
        "(D7 and appearing slots never touched); only episodes started at the current level count; with a full "
        "window of W, success rate > %.2f -> up one level, < %.2f -> down one level (>= 0); a change clears the "
        "window" % (UP_RATE, DOWN_RATE))
GEODESIC_RULE = ("G77 step 8 side test: only the progress reward uses the env's geodesic field "
                 "(env_cfg.reward_progress_geodesic = True before make_env; the spawn geodesic d0 is kept in the "
                 "wrapper and handed to _potential only; d0_per_env, hence every observation, stays the base "
                 "straight-line value); with the curriculum on, the field of a masked row is the masked layout's")
WRAPPER_MARK = "g77s8_wrapper"


class G77S8Error(ValueError):
    """Step 8 refusal (preflight) or a fail-closed runtime inconsistency."""


# ------------------------------------------------------------------ preflight

def parse_window(value):
    """The validated window W (int, 1 <= W <= MAX_WINDOW) from the switch text; raises G77S8Error."""
    if isinstance(value, bool) or value is None:
        raise G77S8Error("%s needs a whole number of episodes (got %r)" % (CLI_CURRICULUM, value))
    if isinstance(value, int):
        window = value
    else:
        text = str(value).strip()
        if not text or not text.isdigit():
            raise G77S8Error("%s must be a positive whole number (got %r)" % (CLI_CURRICULUM, value))
        window = int(text)
    if not 1 <= window <= MAX_WINDOW:
        raise G77S8Error("%s must satisfy 1 <= W <= %d (got %r)" % (CLI_CURRICULUM, MAX_WINDOW, value))
    return window


def block(curriculum, geodesic, info):
    """The preflight 'g77s8' block, or None when neither switch is given (base behaviour)."""
    geodesic = bool(geodesic)
    if curriculum is None and not geodesic:
        return None
    window = None if curriculum is None else parse_window(curriculum)
    task = info.get("journal_task") if isinstance(info, dict) else None
    carrier = info.get("carrier") if isinstance(info, dict) else None
    if task not in TASKS or carrier != CARRIER:
        raise G77S8Error("G77 step 8 is defined for the %s tasks %s (got task %r, carrier %r)"
                         % (CARRIER, ", ".join(TASKS), task, carrier))
    cur = None
    if window is not None:
        cur = {"switch": CLI_CURRICULUM, "switch_text": str(curriculum), "window": window, "up_rate": UP_RATE,
               "down_rate": DOWN_RATE, "max_level": MAX_LEVEL[task], "start_level": 0,
               "ladder": list(LADDER[task]), "success_code": SUCCESS_CODE}
    geo = None
    if geodesic:
        geo = {"switch": CLI_GEODESIC, "rule": GEODESIC_RULE, "env_cfg_field": "reward_progress_geodesic",
               "observation_d0": "straight-line (base, restored after every reset)"}
    return {"version": G77S8_VERSION, "rule": RULE, "task": task, "carrier": carrier,
            "vessel": info.get("vessel"), "curriculum": cur, "geodesic_progress": geo}


def configure(env_cfg, blk):
    """Before make_env: the geodesic side test turns the env's own geodesic progress on (no-op otherwise)."""
    if blk is None or blk.get("geodesic_progress") is None:
        return None
    if getattr(env_cfg, "reward_progress_geodesic", None) is not False:
        raise G77S8Error("the env cfg must carry reward_progress_geodesic = False before the side test (got %r)"
                         % (getattr(env_cfg, "reward_progress_geodesic", None),))
    if getattr(env_cfg, "nav_targets_waypoint", False):
        raise G77S8Error("the env cfg has nav_targets_waypoint set (would change the observation)")
    env_cfg.reward_progress_geodesic = True
    return True


# ------------------------------------------------------------------ the ladder (pure)

def _gate_side_kept(first, count, removed):
    """Slots first..first+count-1 of one sealed ring (gate jambs first+count-1 and first) without ``removed``
    pillars on each side of the gate; removed None or 2 x removed >= count = nothing kept."""
    if removed is None or 2 * removed >= count:
        return ()
    return tuple(range(first + removed, first + count - removed))


def _jambs(layout):
    return {g.name: tuple(int(j) for j in g.jamb_indices) for g in layout.gates}


def kept_slots(task, level, scenario):
    """The static slots a level keeps active (subset of scenario.static_slots, layout storage order).

    Fail closed on any layout that does not have the slot order the ladder assumes (G77S8Error)."""
    if task not in TASKS:
        raise G77S8Error("no ladder for task %r" % (task,))
    if isinstance(level, bool) or not isinstance(level, int) or not 0 <= level <= MAX_LEVEL[task]:
        raise G77S8Error("level %r outside 0..%d for %s" % (level, MAX_LEVEL[task], task))
    static = tuple(int(s) for s in scenario.static_slots)
    n = len(static)
    if static != tuple(range(n)) or n != int(scenario.obstacle_count):
        raise G77S8Error("%s scenario static slots %r are not 0..n-1 (layout storage order assumed)" % (task, static))
    if level == MAX_LEVEL[task]:
        return static
    if level == 0:
        return ()
    layout = scenario.layout
    if task == "ring":
        if _jambs(layout) != {"ring_gate": (n - 1, 0)}:
            raise G77S8Error("ring gate jambs %r are not (n-1, 0) = %r" % (_jambs(layout), (n - 1, 0)))
        return _gate_side_kept(0, n, RING_SIDE_REMOVED[level])
    if task == "fortress":
        n_in, n_out = int(layout.extras["inner_count"]), int(layout.extras["outer_count"])
        want = {"inner_gate": (n_in - 1, 0), "outer_gate": (n - 1, n_in)}
        if n_in + n_out != n or _jambs(layout) != want:
            raise G77S8Error("fortress layout (inner %d, outer %d, n %d, jambs %r) is not the assumed order %r"
                             % (n_in, n_out, n, _jambs(layout), want))
        if level == 1:
            return _gate_side_kept(0, n_in, 2)
        if level == 2:
            return tuple(range(n_in)) + _gate_side_kept(n_in, n_out, 2)
        return _gate_side_kept(0, n_in, 1) + _gate_side_kept(n_in, n_out, 1)
    # iceberg: layout frame start (0, 0), goal (d, 0), slot 0 centred ON the start-goal line
    if layout.gates or float(layout.start[1]) != 0.0 or float(layout.goal[1]) != 0.0 \
            or float(layout.centers[0][1]) != 0.0:
        raise G77S8Error("iceberg layout does not have the blocker in slot 0 on the start-goal line")
    return tuple(range(min(ICEBERG_KEPT[level], n)))


def ladder_table(task, scenario):
    """{level: kept slots} of one scenario (report / tests)."""
    return {lvl: kept_slots(task, lvl, scenario) for lvl in range(MAX_LEVEL[task] + 1)}


# ------------------------------------------------------------------ runtime

def _ids(base, env_ids):
    import torch
    if env_ids is None:
        return list(range(int(base.num_envs)))
    return [int(i) for i in torch.as_tensor(env_ids).detach().to("cpu").reshape(-1).tolist()]


class _Proxy:
    """The fields of a HazardScenario _journal_write_geodesic reads (hazard_nav_env.py:3447-3465), with the
    curriculum's kept slots as static_slots."""

    __slots__ = ("layout", "static_slots", "bounds", "centers", "radii", "goal_xy", "start_xy")

    def __init__(self, scenario, kept):
        self.layout, self.static_slots = scenario.layout, tuple(kept)
        self.bounds, self.centers, self.radii = scenario.bounds, scenario.centers, scenario.radii
        self.goal_xy, self.start_xy = scenario.goal_xy, scenario.start_xy


class Extra:
    """StepMonitor extra: per-episode bookkeeping of the curriculum (never a reward)."""

    def __init__(self, state):
        self.state = state

    def rewards(self, dones, codes):
        self.state.on_step(dones, codes)
        return {}


class Installed:
    """The installed step-8 wrappers on one env instance (curriculum and / or geodesic side test)."""

    def __init__(self, base, blk, num_envs, timestep_getter):
        import torch
        self.base, self.blk = base, blk
        self.task = blk["task"]
        self.n = int(num_envs)
        self.timestep = timestep_getter
        cur = blk.get("curriculum")
        self.curriculum = cur is not None
        self.geodesic = blk.get("geodesic_progress") is not None
        for name in ("obstacle_active", "_journal_scenarios", "d0_per_env"):
            if not hasattr(base, name):
                raise G77S8Error("the env has no %s (not a hazard_nav journal env)" % name)
        if not callable(getattr(base, "_reset_idx", None)):
            raise G77S8Error("the env has no _reset_idx")
        if getattr(base._reset_idx, WRAPPER_MARK, False):
            raise G77S8Error("_reset_idx is already wrapped by G77 step 8 (installed twice?)")
        if tuple(base.obstacle_active.shape)[:1] != (self.n,) or base.obstacle_active.dtype != torch.bool:
            raise G77S8Error("obstacle_active must be a [num_envs, slots] bool tensor (got %r %r)"
                             % (tuple(base.obstacle_active.shape), base.obstacle_active.dtype))
        if len(base._journal_scenarios) != self.n:
            raise G77S8Error("_journal_scenarios has %d rows for %d envs" % (len(base._journal_scenarios), self.n))
        self.window = cur["window"] if self.curriculum else None
        self.max_level = MAX_LEVEL[self.task]
        self.level = 0
        self.max_level_ever = 0
        self.recent = collections.deque()
        self.history = []
        self.current = [None] * self.n          # start record of the running episode per row
        self.ended = [None] * self.n            # start record of the episode the last reset of the row ended
        self.episodes_by_start = collections.Counter()
        self.successes_by_start = collections.Counter()
        self.decisions = 0
        self.unknown_start = 0
        self.other_level = 0
        self.done_without_reset = 0
        self.episodes_done = 0
        self.steps = 0
        self.steps_at_level = collections.Counter()
        self.resets = 0
        self.resets_masked = 0
        self.slots_masked = 0
        self.masked_slot_counts = collections.Counter()
        self.kept_range_by_level = {}
        self.per_component = {}
        self.reset_wall_s = 0.0
        # geodesic side test
        self.potential_calls = 0
        self.geo_rows = 0
        self.geo_written = 0
        self.geo_written_masked = 0
        self.geo_write_s = 0.0
        self.geo_d0_min = self.geo_d0_max = None
        self.d0_geo = None
        if self.geodesic:
            cfg = getattr(base, "cfg", None)
            if getattr(cfg, "reward_progress_geodesic", None) is not True:
                raise G77S8Error("the geodesic side test needs env cfg reward_progress_geodesic = True at make_env "
                                 "(configure() before make_env)")
            for name in ("_journal_write_geodesic", "_potential"):
                if not callable(getattr(base, name, None)):
                    raise G77S8Error("the env has no %s" % name)
            if not hasattr(base, "_geodesic_fields"):
                raise G77S8Error("the env allocated no geodesic field (reward_progress_geodesic off at init?)")
            for name in ("_potential", "_journal_write_geodesic"):
                if name in vars(base):
                    raise G77S8Error("%s is already an instance attribute (wrapped twice?)" % name)
            self.d0_geo = base.d0_per_env.clone()
        # episodes that started before the install: unknown (never counted); their geodesic d0 is moved now
        before = [i for i in range(self.n) if base._journal_scenarios[i] is not None]
        for i in before:
            self.current[i] = {"level": None, "masked": False, "component": None}
        self.rows_before_install = len(before)
        if self.geodesic and before:
            self._move_d0(before, None)
        original = base._reset_idx
        me = self

        def reset_idx(env_ids=None, *args, **kwargs):
            t0 = time.perf_counter()
            out = original(env_ids, *args, **kwargs)
            me.after_reset(env_ids)
            me.reset_wall_s += time.perf_counter() - t0
            return out

        setattr(reset_idx, WRAPPER_MARK, True)
        base._reset_idx = reset_idx
        self.original_reset = original
        if self.geodesic:
            original_potential = base._potential

            def potential(distance):
                saved = base.d0_per_env
                base.d0_per_env = me.d0_geo
                try:
                    return original_potential(distance)
                finally:
                    base.d0_per_env = saved
                    me.potential_calls += 1

            setattr(potential, WRAPPER_MARK, True)
            base._potential = potential
            original_write = base._journal_write_geodesic

            def write_geodesic(env_ids, scenarios):
                # called by the env's reset only (hazard_nav_env.py:3373-3374), before the masking below; with the
                # curriculum on, the field is built on the static slots the current level keeps (the same slots
                # after_reset leaves active), so the env computes ONE field per reset row
                t0 = time.perf_counter()
                if me.curriculum:
                    proxies = []
                    for scenario in scenarios:
                        kept = kept_slots(me.task, me.level, scenario)
                        me.geo_written_masked += int(len(kept) != len(tuple(scenario.static_slots)))
                        proxies.append(_Proxy(scenario, kept))
                    scenarios = proxies
                try:
                    return original_write(env_ids, scenarios)
                finally:
                    me.geo_write_s += time.perf_counter() - t0
                    me.geo_written += len(scenarios)

            setattr(write_geodesic, WRAPPER_MARK, True)
            base._journal_write_geodesic = write_geodesic

    # -------------------------------------------------------------- reset side
    def _component(self, i):
        layer = getattr(self.base, "_conditions", None)
        if layer is None or getattr(layer, "training_mixture", None) is None:
            return "calm"
        name = layer.training_component(i)
        return "calm" if name is None else str(name)

    def _move_d0(self, ids, geo_values):
        """d0_geo[ids] = the env's spawn geodesic d0 (or geo_values), d0_per_env[ids] = the straight-line d0 the
        base env writes (hazard_nav_env.py:3372 np.linalg.norm(goals - starts, axis=1), 3375 float32)."""
        import numpy as np
        import torch
        base = self.base
        device = base.d0_per_env.device
        ids_t = torch.as_tensor(ids, dtype=torch.long, device=device)
        geo = base.d0_per_env[ids_t].clone() if geo_values is None else geo_values
        count = len(ids)
        starts = np.zeros((count, 2), dtype=np.float64)
        goals = np.zeros((count, 2), dtype=np.float64)
        for row, i in enumerate(ids):
            scenario = base._journal_scenarios[i]
            starts[row] = scenario.start_xy
            goals[row] = scenario.goal_xy
        d0 = np.linalg.norm(goals - starts, axis=1)
        if not bool(torch.isfinite(geo).all()) or not bool((geo > 0.0).all()):
            raise G77S8Error("non-finite or non-positive geodesic spawn distance on rows %r" % (ids,))
        self.d0_geo[ids_t] = geo.to(self.d0_geo.dtype)
        base.d0_per_env[ids_t] = torch.as_tensor(d0, dtype=torch.float32, device=device)
        lo, hi = float(geo.min()), float(geo.max())
        self.geo_d0_min = lo if self.geo_d0_min is None else min(self.geo_d0_min, lo)
        self.geo_d0_max = hi if self.geo_d0_max is None else max(self.geo_d0_max, hi)
        self.geo_rows += count

    def after_reset(self, env_ids):
        import torch
        base = self.base
        ids = _ids(base, env_ids)
        if not ids:
            return
        level = self.level
        active = base.obstacle_active
        device = active.device
        rows, slots, keep_rows, keep_slots = [], [], [], []
        for i in ids:
            scenario = base._journal_scenarios[i]
            if scenario is None or getattr(scenario, "task", self.task) != self.task:
                raise G77S8Error("env row %d has no %s journal scenario after the reset" % (i, self.task))
            record = {"level": level if self.curriculum else None, "masked": False,
                      "component": self._component(i)}
            if self.curriculum:
                kept = kept_slots(self.task, level, scenario)
                kept_set = set(kept)
                drop = [s for s in scenario.static_slots if s not in kept_set]
                d7 = getattr(scenario, "d7_slot", None)
                if d7 is None or any(s >= int(d7) for s in scenario.static_slots):
                    raise G77S8Error("row %d: static slots reach the D7 slot %r" % (i, d7))
                if drop:
                    rows.extend([i] * len(drop))
                    slots.extend(drop)
                    record["masked"] = True
                    self.resets_masked += 1
                    self.slots_masked += len(drop)
                    self.masked_slot_counts.update(drop)
                keep_rows.extend([i] * len(kept))
                keep_slots.extend(kept)
                lo_hi = self.kept_range_by_level.get(level)
                self.kept_range_by_level[level] = ((len(kept), len(kept)) if lo_hi is None
                                                   else (min(lo_hi[0], len(kept)), max(lo_hi[1], len(kept))))
            self.ended[i] = self.current[i]
            self.current[i] = record
        self.resets += len(ids)
        if self.curriculum:
            if rows + keep_rows:
                all_rows = torch.as_tensor(rows + keep_rows, dtype=torch.long, device=device)
                all_slots = torch.as_tensor(slots + keep_slots, dtype=torch.long, device=device)
                if not bool(active[all_rows, all_slots].all()):
                    raise G77S8Error("the env's reset did not activate every static slot (obstacle_active)")
            if rows:
                base.obstacle_active[torch.as_tensor(rows, dtype=torch.long, device=device),
                                     torch.as_tensor(slots, dtype=torch.long, device=device)] = False
        if self.geodesic:
            # the env just wrote the spawn geodesic d0 of these rows (on the kept layout, write_geodesic above)
            self._move_d0(ids, None)

    # -------------------------------------------------------------- step side
    def on_step(self, dones, codes):
        if self.curriculum:
            self.steps_at_level[self.level] += 1
        self.steps += 1
        if not any(dones):
            return
        if codes is None:
            raise G77S8Error("the env publishes no termination codes (the curriculum needs them)")
        for i, done in enumerate(dones):
            if not done:
                continue
            self.episodes_done += 1
            record = self.ended[i]
            self.ended[i] = None
            if record is None:
                self.done_without_reset += 1
                continue
            success = int(codes[i]) == SUCCESS_CODE
            comp = self.per_component.setdefault(record["component"] or "unknown", {"episodes": 0, "successes": 0})
            comp["episodes"] += 1
            comp["successes"] += int(success)
            if not self.curriculum:
                continue
            start = record["level"]
            if start is None:
                self.unknown_start += 1
                continue
            self.episodes_by_start[start] += 1
            self.successes_by_start[start] += int(success)
            if start != self.level:
                self.other_level += 1
                continue
            self.recent.append(1 if success else 0)
            if len(self.recent) > self.window:
                self.recent.popleft()
            if len(self.recent) == self.window:
                self.decisions += 1
                rate = sum(self.recent) / float(self.window)
                new = self.level
                if rate > UP_RATE and self.level < self.max_level:
                    new = self.level + 1
                elif rate < DOWN_RATE and self.level > 0:
                    new = self.level - 1
                if new != self.level:
                    self.history.append({"timestep": int(self.timestep()), "from": self.level, "to": new,
                                         "window_successes": int(sum(self.recent)), "window": self.window,
                                         "rate": rate})
                    self.level = new
                    self.max_level_ever = max(self.max_level_ever, new)
                    self.recent.clear()

    # -------------------------------------------------------------- record
    def problems(self):
        out = []
        if self.done_without_reset:
            out.append("%d finished episodes without a reset seen by the wrapper" % self.done_without_reset)
        if not getattr(self.base._reset_idx, WRAPPER_MARK, False):
            out.append("_reset_idx is no longer the step-8 wrapper")
        if self.curriculum:
            counted = sum(self.episodes_by_start.values())
            if counted + self.unknown_start + self.done_without_reset != self.episodes_done:
                out.append("episode ledger: %d counted + %d unknown + %d missing != %d finished"
                           % (counted, self.unknown_start, self.done_without_reset, self.episodes_done))
            for lvl, wins in self.successes_by_start.items():
                if wins > self.episodes_by_start[lvl]:
                    out.append("level %d: %d successes > %d episodes" % (lvl, wins, self.episodes_by_start[lvl]))
            level = 0
            for step in self.history:
                if step["from"] != level or abs(step["to"] - step["from"]) != 1 \
                        or not 0 <= step["to"] <= self.max_level:
                    out.append("level history step %r is not +-1 from %d" % (step, level))
                level = step["to"]
            if level != self.level or not 0 <= self.level <= self.max_level:
                out.append("final level %d does not end the history (%d)" % (self.level, level))
            if sum(self.steps_at_level.values()) != self.steps:
                out.append("steps at level do not add up")
        if self.geodesic:
            if self.d0_geo is None or not bool(__import__("torch").isfinite(self.d0_geo).all()):
                out.append("non-finite geodesic d0")
            for name in ("_potential", "_journal_write_geodesic"):
                if not getattr(getattr(self.base, name), WRAPPER_MARK, False):
                    out.append("%s is no longer the step-8 wrapper" % name)
            if self.geo_written != self.geo_rows - self.rows_before_install:
                out.append("%d geodesic fields written for %d reset rows" % (self.geo_written,
                                                                            self.geo_rows - self.rows_before_install))
        return out

    def summary(self):
        try:
            bad = self.problems()
        except Exception as exc:  # noqa: BLE001 - recorded; effective() then fails the completion check
            bad = ["%s: %s" % (type(exc).__name__, exc)]
        out = {"version": G77S8_VERSION, "rule": RULE, "task": self.task, "block": self.blk,
               "rows_started_before_install": self.rows_before_install, "resets": self.resets,
               "episodes_finished": self.episodes_done, "done_without_reset_seen": self.done_without_reset,
               "per_component": {k: dict(v) for k, v in sorted(self.per_component.items())},
               "reset_wrapper_wall_s": round(self.reset_wall_s, 6),
               "notes": ["the completed-episode records (scenario summary, hashes) describe the FULL scenario; "
                         "the curriculum only switches obstacle_active",
                         "render-only obstacle markers (_update_render_only_hazard_markers) still show every "
                         "layout slot (headless training: no effect)"],
               "curriculum": None, "geodesic_progress": None, "problems": bad, "consistent": not bad}
        if self.curriculum:
            total = max(1, self.steps)
            out["curriculum"] = {
                "window": self.window, "up_rate": UP_RATE, "down_rate": DOWN_RATE, "max_level": self.max_level,
                "ladder": list(LADDER[self.task]), "level_history": list(self.history), "final_level": self.level,
                "final_level_reached": self.level == self.max_level, "max_level_ever": self.max_level_ever,
                "decisions": self.decisions,
                "episodes_by_start_level": {str(k): v for k, v in sorted(self.episodes_by_start.items())},
                "successes_by_start_level": {str(k): v for k, v in sorted(self.successes_by_start.items())},
                "episodes_unknown_start": self.unknown_start, "episodes_started_at_another_level": self.other_level,
                "steps_at_level": {str(k): v for k, v in sorted(self.steps_at_level.items())},
                "fraction_steps_at_max_level": self.steps_at_level[self.max_level] / float(total),
                "resets_masked": self.resets_masked, "slots_masked_total": self.slots_masked,
                "masked_slot_counts": {str(k): v for k, v in sorted(self.masked_slot_counts.items())},
                "kept_slots_min_max_by_level": {str(k): list(v) for k, v in sorted(self.kept_range_by_level.items())}}
        if self.geodesic:
            out["geodesic_progress"] = {
                "rule": GEODESIC_RULE, "env_cfg_reward_progress_geodesic": bool(self.base.cfg.reward_progress_geodesic),
                "potential_calls": self.potential_calls, "rows_d0_moved": self.geo_rows,
                "fields_written": self.geo_written, "fields_on_masked_layout": self.geo_written_masked,
                "field_cpu_s_total": round(self.geo_write_s, 6),
                "field_cpu_s_per_row": (round(self.geo_write_s / self.geo_written, 6) if self.geo_written else None),
                "reset_wrapper_wall_s_incl_env_reset": round(self.reset_wall_s, 6),
                "geodesic_d0_min_m": self.geo_d0_min, "geodesic_d0_max_m": self.geo_d0_max,
                "observation_d0": "straight-line (base)"}
        return out


def install(base, plan, num_envs, timestep_getter):
    """None without the switches; else the Installed wrappers (raises G77S8Error on any mismatch)."""
    blk = plan.get("g77s8")
    if blk is None:
        return None
    if plan.get("task") != blk["task"] or plan.get("carrier") != CARRIER:
        raise G77S8Error("the plan's task / carrier differ from the step-8 block")
    return Installed(base, blk, num_envs, timestep_getter)


def extra(installed):
    """The StepMonitor extra of an install (None without one)."""
    return None if installed is None else Extra(installed)


def effective(fix):
    """Completion check: ppo_fix.json carries a consistent g77s8_curriculum entry (reaching the top level is NOT
    required; final_level_reached records it)."""
    entry = fix.get("g77s8_curriculum") or {}
    return entry.get("consistent") is True and not entry.get("problems")
