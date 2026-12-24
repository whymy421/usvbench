"""A11 easy-to-hard training starts (spec 10) with promotion on a separate validation arena (task card T20261201-17;
decisions D20261201-04 and its supplements 1 / 2; ledger DESIGN_ppo_per_task_ledger_20261201 section 4 item 1).

Pure Python (+ torch only where tensors are passed in); no simulator import. The families wire it:
tasks/hazard_nav/a11_hazard_nav.py (forced_crossing, ring, iceberg) and the trainer (scripts/ppo_vnext_a11.py
ValidationGate). Docking and station keeping keep their own curricula (task cards T-20 / T-18).

Rules:
  * Three start kinds on the task's reference route (the layout's certified witness polyline, start -> goal): 'easy',
    'middle', 'full' (= the formal start), the bow along the route. Where on the route: the per-task table START_RULES
    (decision D20261201-09; default = 25 % / 50 % of the route length still to go):
      iceberg          easy = 25 % to go (past the last berg), middle = 50 % to go (beside the first berg);
      forced_crossing  easy = 25 % to go (behind the gate), middle = GATE_BEFORE_L hull lengths before the gate's
                       midpoint along the route (in front of the gate, a straight run into it);
      ring             (spec 10, by geometry; no start outside the ring) easy = just inside the gap (GATE_INSIDE_L hull
                       lengths before the gap's midpoint along the route), middle = half way from the centre to the gap
                       (half the route length to the gap's midpoint: the route runs straight from the centre to the gap).
    A point that keeps less than the layout's planning margin from a static disk (hull polygon), or lies out of bounds,
    moves back toward the formal start by START_BACKOFF of the route (counted). The exam start never changes
    (training only; the evaluation refuses the switch).
  * Stage s = 0, 1, 2 (the kind being learned = kind s). Each new training episode draws its kind: mix (current,
    learned, formal) = (0.6, 0.2, 0.2) by default (spec 10): 60 % the current kind, 20 % the kinds learned before
    (shared evenly), 20 % the formal start; at stage 0 the 'learned' share is folded into the current kind (spec 10,
    大脑 2026-12-01); at stage 2 the current kind IS the formal start (80 % formal, 20 % the two learned kinds).
  * Promotion: a validation = the current policy, deterministic (mean action), 64 episodes on the validation arena
    (seed VALIDATION_SEED = 11003 = seed_registry selection-03; calm; no intruder / appearing hazard / training
    mixture; the task's static obstacles; every start = the CURRENT stage's kind). Two consecutive validations each
    with >= 48 successes promote (success = on time or late by default; 'on_time' configurable). No validation once
    the top stage is reached. The trainer decides WHEN (every 5 % of the budget by default, configurable).
  * D20261201-04 supplement 3 (all configurable, trainer flags): (1) pre-screen: at a validation point the current
    kind's last SCREEN_WINDOW training episodes must hold >= SCREEN_MIN (16) successes, else no validation (training
    goes on; the training episodes only screen, they never promote); (2) validation time limit: a validation episode
    passes only within TIME_FACTOR (1.5) x the standard time of the route still to go from its start (the formal
    standard time x (1 - p0)); over it = not passed (promotion only; the exam's lines are untouched); (3) early stop: the
    validation ends as soon as PROMOTE_MIN successes (passed) or more than VALIDATION_EPISODES - PROMOTE_MIN failures
    (not passed) are reached; the undecided rows are only counted.
  * Validation episodes never enter the training books (tier counts, curriculum counts); the in-flight training
    episodes cut by a validation pause are counted apart (CurriculumBook.cut_rows).
"""
from __future__ import annotations

import math

CURRICULUM_TASKS = ("forced_crossing", "ring", "iceberg")
KIND_NAMES = ("easy", "middle", "full")
REMAINING = (0.25, 0.50, 1.0)                 # the default rule: fraction of the route length still to go per kind
# decision D20261201-09: per-task start rules of the easy / middle kinds ('remaining' = fraction of the route still to
# go; 'gate_before' = hull lengths before the first compulsory gate's midpoint along the route; 'gate_half' = half the
# route length to that midpoint); a task not listed uses DEFAULT_RULES
DEFAULT_RULES = (("remaining", 0.25), ("remaining", 0.50))
GATE_BEFORE_L = 2.5                           # forced crossing middle: a straight run of 2-3 hull lengths into the gate
GATE_INSIDE_L = 1.0                           # ring easy: one hull length inside the gap
START_RULES = {"iceberg": DEFAULT_RULES,
               "forced_crossing": (("remaining", 0.25), ("gate_before", GATE_BEFORE_L)),
               "ring": (("gate_before", GATE_INSIDE_L), ("gate_half", 0.5))}
KIND_FULL = 2
MAX_STAGE = 2
DEFAULT_MIX = (0.6, 0.2, 0.2)                 # (current, learned, formal) shares, spec 10
MIX_FIELD = "curriculum_mix"                  # env cfg attribute (trainer --a11-curriculum-mix)
DEFAULT_VALIDATE_EVERY = 0.05                 # fraction of the PPO budget between validations (大脑 2026-12-01)
VALIDATION_SEED = 11003                       # seed_registry selection-03 (D20261201-04 supplement 2)
VALIDATION_EPISODES = 64
PROMOTE_MIN = 48                              # successes out of 64, per validation
PROMOTE_STREAK = 2                            # consecutive passing validations
PROMOTE_MODES = ("success", "on_time")        # = ppo_vnext_a11 SWITCHES curriculum_promote_on (first = default)
VALIDATION_CUT_CODE = 101                     # latched code of a training row cut by a validation pause (trainer)
SCREEN_WINDOW = 64                            # supplement 3 (1): the current kind's last training episodes
SCREEN_MIN = 16                               # ... successes needed to run a validation (trainer flag)
TIME_FACTOR = 1.5                             # supplement 3 (2): limit = factor x standard time of the remaining route
EARLY_STOP = True                             # supplement 3 (3)
START_BACKOFF = 0.02                          # route fraction moved back toward the formal start per retry
# D20261202-03 (brain on the T-17 review): the iceberg easy start must be PAST the last berg first; from the 25 % point
# it moves toward the goal by START_FORWARD until no berg is left between it and the goal (the straight segment to the
# goal keeps half-beam + start clearance from every static disk); 'past' wins over the 25 %
PAST_LAST_TASKS = ("iceberg",)
START_FORWARD = 0.02                          # route fraction moved toward the goal per step (past-the-last rule)
START_MIN_CLEARANCE_M = 0.05                  # fallback clearance when a layout names no planning margin
RULE = ("spec 10 easy-to-hard starts on the task's reference route (witness polyline): kinds easy / middle / full "
        "placed by the per-task table START_RULES (D20261201-09: iceberg 25 / 50 % to go; forced crossing 25 % to go / "
        "2.5 hull lengths before the gate; ring 1 hull length inside the gap / half way centre -> gap); "
        "mix current / learned / formal (default 0.6 / 0.2 / 0.2, stage 0 folds learned into current); promotion: "
        "two consecutive deterministic validations of 64 episodes on seed 11003 (calm, current-stage starts) each "
        ">= 48 successes (on time or late; configurable on time only); no validation at the top stage; Phi shifted to "
        "0 at a curriculum start, priced on the formal route (spec 3)")


class CurriculumError(ValueError):
    pass


def check_mix(value):
    """(current, learned, formal) shares from a tuple / list / 'a,b,c' string: three finite numbers >= 0, sum 1."""
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",")]
    else:
        parts = list(value)
    if len(parts) != 3:
        raise CurriculumError("curriculum mix needs three shares current,learned,formal (got %r)" % (value,))
    try:
        mix = tuple(float(p) for p in parts)
    except (TypeError, ValueError):
        raise CurriculumError("curriculum mix shares must be numbers (got %r)" % (value,)) from None
    if any(not math.isfinite(m) or m < 0.0 for m in mix) or abs(sum(mix) - 1.0) > 1e-9:
        raise CurriculumError("curriculum mix shares must be >= 0 and sum to 1 (got %r)" % (mix,))
    if mix[0] <= 0.0:
        raise CurriculumError("the current-kind share must be > 0 (got %r)" % (mix,))
    return mix


def check_every(value):
    every = float(value)
    if not (math.isfinite(every) and 0.0 < every <= 1.0):
        raise CurriculumError("the validation interval must be a fraction of the budget in (0, 1] (got %r)" % (value,))
    return every


def kind_shares(stage, mix=DEFAULT_MIX):
    """[share of kind 0, 1, 2] at ``stage`` (rule in the module docstring)."""
    current, learned, formal = mix
    shares = [0.0, 0.0, 0.0]
    if stage <= 0:
        shares[0] += current + learned
    else:
        shares[stage] += current
        for k in range(stage):
            shares[k] += learned / stage
    shares[KIND_FULL] += formal
    return shares


def draw_kind(u, stage, mix=DEFAULT_MIX):
    """The start kind of a uniform draw u in [0, 1) at ``stage``."""
    acc = 0.0
    shares = kind_shares(stage, mix)
    for kind, share in enumerate(shares):
        acc += share
        if u < acc:
            return kind
    return KIND_FULL


def polyline_point(vertices, remaining):
    """(x, y, heading) on the polyline [(x, y), ...] (start -> goal) where ``remaining`` x its length is still to go;
    heading = the direction of the segment the point lies on (the next non-degenerate one at a vertex)."""
    pts = [(float(x), float(y)) for x, y in vertices]
    segs = []
    for a, b in zip(pts[:-1], pts[1:]):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length > 0.0:
            segs.append((a, b, length))
    if not segs:
        raise CurriculumError("degenerate route polyline")
    total = sum(s[2] for s in segs)
    target = (1.0 - float(remaining)) * total
    walked = 0.0
    for a, b, length in segs:
        if walked + length >= target - 1e-12 or (a, b, length) == segs[-1]:
            t = min(1.0, max(0.0, (target - walked) / length))
            x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
            return x, y, math.atan2(b[1] - a[1], b[0] - a[0])
        walked += length
    a, b, _ = segs[-1]
    return b[0], b[1], math.atan2(b[1] - a[1], b[0] - a[0])


def start_remaining(task, kind, route, gate_arc_m, hull_length_m):
    """The fraction of the route still to go at the start of ``kind`` (0 easy, 1 middle) of ``task`` (START_RULES).
    ``gate_arc_m``: arc length from the route's start to the first compulsory gate's midpoint (None: no gate)."""
    rule, value = START_RULES.get(task, DEFAULT_RULES)[kind]
    total = polyline_length(route)
    if rule == "remaining":
        return float(value)
    if gate_arc_m is None:
        raise CurriculumError("start rule %s of %s needs a compulsory gate" % (rule, task))
    if rule == "gate_before":
        arc = max(0.0, float(gate_arc_m) - float(value) * float(hull_length_m))
    elif rule == "gate_half":
        arc = float(value) * float(gate_arc_m)
    else:
        raise CurriculumError("unknown start rule %r" % (rule,))
    return min(1.0, max(0.0, 1.0 - arc / total))


def polyline_arc(vertices, xy):
    """Arc length from the polyline's start to the point of the polyline nearest to ``xy``."""
    pts = [(float(x), float(y)) for x, y in vertices]
    best, arc, walked = math.inf, 0.0, 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        ex, ey = b[0] - a[0], b[1] - a[1]
        ll = ex * ex + ey * ey
        if ll <= 0.0:
            continue
        t = min(1.0, max(0.0, ((xy[0] - a[0]) * ex + (xy[1] - a[1]) * ey) / ll))
        d = math.hypot(xy[0] - (a[0] + t * ex), xy[1] - (a[1] + t * ey))
        if d < best:
            best, arc = d, walked + t * math.sqrt(ll)
        walked += math.sqrt(ll)
    return arc


def polyline_length(vertices):
    pts = [(float(x), float(y)) for x, y in vertices]
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))


def is_success(outcome, mode):
    """A validation episode counts for promotion: success (on time or late) or, in mode 'on_time', on time only
    (an outcome the validation driver already judged carries 'promotion_success': the time limit is in it)."""
    if outcome and "promotion_success" in outcome:
        return bool(outcome["promotion_success"])
    tier = outcome.get("tier") if outcome else None
    if mode == "on_time":
        return tier == "on_time"
    return tier in ("on_time", "late")


class CurriculumBook:
    """Stage, training starts and outcomes per kind, validations and promotions (env-side, lives in the A11 state)."""

    def __init__(self, mix=DEFAULT_MIX, promote_on="success", kind_names=None, rule=None, record_only=False):
        """``kind_names`` (T-20 docking): the stages' own kinds in stage order (stage s promotes on kind s); None =
        the spec-10 three kinds KIND_NAMES. ``mix`` None only with ``kind_names`` (the caller draws its own mix).
        ``rule``: the summary's rule text (None = RULE, the spec-10 text)."""
        self.rule = RULE if rule is None else str(rule)
        if promote_on not in PROMOTE_MODES:
            raise CurriculumError("curriculum_promote_on must be one of %r (got %r)" % (PROMOTE_MODES, promote_on))
        if kind_names is None:
            self.kind_names = KIND_NAMES
            self.mix = check_mix(mix)
        else:
            self.kind_names = tuple(str(k) for k in kind_names)
            if len(self.kind_names) < 2:
                raise CurriculumError("a curriculum book needs at least two kinds (got %r)" % (kind_names,))
            self.mix = None if mix is None else check_mix(mix)
        self.max_stage = len(self.kind_names) - 1
        k = len(self.kind_names)
        self.promote_on = promote_on
        self.stage = 0
        self.starts = [0] * k
        self.tiers = [{} for _ in self.kind_names]
        self.validations = []
        self.promotions = []
        self.streak = 0
        # T20261203-02 (D20261203-03 section 2): the pass line per validation and the streak are per book (the trainer
        # sets them from the plan; defaults = the module constants, the rule before); record_only = validations are
        # recorded, never promote, and never stop at the top (the no-curriculum group's same timetable); stage_entered_at
        # = the timestep the current stage began (budget-forced promotions)
        self.promote_min_set = None              # None = the module constant at the time of use (the rule before)
        self.promote_streak_set = None
        self.record_only = bool(record_only)
        # T20261203-02 GPT round 1 (2): the trainer's 'validate always' (both 42r1 groups paused alike) also validates
        # at the top stage; such a validation is recorded and never promotes
        self.validate_at_top = False
        self.stage_entered_at = 0
        self.cut_rows = 0
        self.fallbacks = [0] * k                 # curriculum starts moved back toward the formal start (clearance)
        self.fallback_to_formal = [0] * k        # ... all the way (no valid point on the route at or after the kind)
        self.recent = [[] for _ in self.kind_names]   # supplement 3 (1): last SCREEN_WINDOW training successes / kind
        self.screens = []                        # every validation point: screen counts and whether it validated

    @property
    def promote_min(self):
        return PROMOTE_MIN if self.promote_min_set is None else int(self.promote_min_set)

    @promote_min.setter
    def promote_min(self, value):
        self.promote_min_set = None if value is None else int(value)

    @property
    def promote_streak(self):
        return PROMOTE_STREAK if self.promote_streak_set is None else int(self.promote_streak_set)

    @promote_streak.setter
    def promote_streak(self, value):
        self.promote_streak_set = None if value is None else int(value)

    @property
    def at_top(self):
        return (not self.record_only) and self.stage >= self.max_stage

    def force_to(self, stage, reason, timestep=None, budget=None):
        """D20261203-03 section 2: a promotion by the budget (not by a validation); the record keeps the switched-from
        stage's training tiers and recent successes at that moment, apart from the validation promotions."""
        stage = int(stage)
        if self.record_only or stage <= self.stage or stage > self.max_stage:
            raise CurriculumError("force_to %r from stage %d (max %d, record_only %r)"
                                  % (stage, self.stage, self.max_stage, self.record_only))
        rec = {"to_stage": stage, "from_stage": self.stage, "by": str(reason), "timestep": timestep,
               "progress": None if not timestep or not budget else round(float(timestep) / float(budget), 6),
               "starts": list(self.starts), "stage_entered_at": self.stage_entered_at,
               "from_kind_training_tiers": dict(sorted(self.tiers[self.stage].items())),
               "from_kind_recent_successes": int(sum(self.recent[self.stage])),
               "from_kind_recent_episodes": len(self.recent[self.stage]), "streak_dropped": self.streak}
        self.promotions.append(rec)
        self.stage = stage
        self.streak = 0
        self.stage_entered_at = timestep or 0
        return rec

    def record_start(self, kind):
        self.starts[kind] += 1

    def record_outcome(self, kind, tier):
        book = self.tiers[kind]
        book[tier] = book.get(tier, 0) + 1
        recent = self.recent[kind]
        recent.append(is_success({"tier": tier}, self.promote_on))
        if len(recent) > SCREEN_WINDOW:
            del recent[0]

    def screen(self, screen_min=SCREEN_MIN, timestep=None):
        """Supplement 3 (1): (run the validation?, record) from the current kind's last SCREEN_WINDOW training
        episodes; the record is kept in self.screens."""
        recent = self.recent[self.stage]
        successes = int(sum(recent))
        record = {"timestep": timestep, "stage": self.stage, "kind": self.kind_names[self.stage],
                  "training_episodes": len(recent), "training_successes": successes, "screen_min": int(screen_min),
                  "validate": successes >= int(screen_min)}
        self.screens.append(record)
        return record["validate"], record

    def record_validation(self, outcomes, *, timestep=None, budget=None, wall_s=None, seed=VALIDATION_SEED):
        """One validation (``outcomes`` = one outcome dict per row, the row's FIRST validation episode). Returns the
        record; promotes after PROMOTE_STREAK consecutive passing validations (stage + 1, streak reset)."""
        top = self.stage >= self.max_stage and not self.record_only
        if top and not self.validate_at_top:
            raise CurriculumError("no validation at the top stage")
        if self.record_only or top:
            passed_rule = "record only (no promotion)"
        else:
            passed_rule = "%d / %d, %d in a row" % (self.promote_min, VALIDATION_EPISODES, self.promote_streak)
        tiers = {}
        for out in outcomes:
            tier = out.get("tier") if out else "undecided"
            tiers[tier] = tiers.get(tier, 0) + 1
        successes = sum(1 for out in outcomes if is_success(out, self.promote_on))
        # exactly VALIDATION_EPISODES rows (T-20 review: 32 rows could never pass, 128 rows would pass on 48 / 128)
        passed = len(outcomes) == VALIDATION_EPISODES and successes >= self.promote_min
        self.streak = self.streak + 1 if passed else 0
        record = {"index": len(self.validations), "timestep": timestep, "budget": budget,
                  "progress": None if not timestep or not budget else round(float(timestep) / float(budget), 6),
                  "stage": self.stage, "kind": self.kind_names[self.stage], "episodes": len(outcomes),
                  "successes": successes, "count_rule": self.promote_on, "tiers": dict(sorted(tiers.items())),
                  "on_time": tiers.get("on_time", 0), "late": tiers.get("late", 0), "passed": passed,
                  # T-17 GPT review: 'tiers' / on_time / late are the REFEREE tiers as settled; a referee success
                  # after the validation time limit keeps its tier there but is no promotion success
                  "tiers_rule": "referee tier as settled; successes = promotion successes (within the time limit)",
                  "promotion_successes_by_tier": dict(sorted(
                      (t, sum(1 for out in outcomes if out and out.get("tier") == t and is_success(out, self.promote_on)))
                      for t in tiers)),
                  "referee_success_past_time_limit": sum(1 for out in outcomes if out and out.get("past_time_limit")),
                  "streak": self.streak, "promoted": False, "wall_s": wall_s, "seed": int(seed),
                  "pass_rule": passed_rule}
        if self.streak >= self.promote_streak and not self.record_only and not top:
            self.promotions.append({"to_stage": self.stage + 1, "after_validation": record["index"],
                                    "timestep": timestep, "starts": list(self.starts), "by": "validation"})
            self.stage += 1
            self.streak = 0
            self.stage_entered_at = timestep or 0
            record["promoted"] = True
        self.validations.append(record)
        return record

    def summary(self):
        return {"rule": self.rule, "stage": self.stage, "kind": self.kind_names[self.stage], "max_stage": self.max_stage,
                "at_top": self.at_top, "mix": None if self.mix is None else list(self.mix),
                "promote_on": self.promote_on,
                "promote_min": self.promote_min, "promote_streak": self.promote_streak, "record_only": self.record_only,
                "validation_seed": VALIDATION_SEED,
                "validation_episodes": VALIDATION_EPISODES,
                "starts_by_kind": dict(zip(self.kind_names, self.starts)),
                "tiers_by_kind": dict(zip(self.kind_names, [dict(sorted(t.items())) for t in self.tiers])),
                "validations": list(self.validations), "promotions": list(self.promotions),
                "screens": list(self.screens), "screen_window": SCREEN_WINDOW,
                "recent_training_successes_by_kind": dict(zip(self.kind_names, [int(sum(r)) for r in self.recent])),
                "cut_training_rows": self.cut_rows,
                "start_fallbacks_by_kind": dict(zip(self.kind_names, self.fallbacks)),
                "start_fallbacks_to_formal_by_kind": dict(zip(self.kind_names, self.fallback_to_formal))}


class CalmMixture:
    """The training mixture seen during a validation: every episode calm, every hazard dose 0, every suite gate off
    (a stand-in for TrainingMixture's per-episode reads; anything else is the real mixture's). T-17 GPT review: the
    layer does not count its episode starts in the training mixture counts (validation_stand_in)."""

    validation_stand_in = True

    def __init__(self, real):
        self._real = real

    def component(self, env, episode):
        return "calm"

    def components(self, env_ids, episodes):
        return ["calm"] * len(list(env_ids))

    def gates(self, env_ids, episodes):
        import numpy as np
        real = self._real.gates(env_ids, episodes)
        return {name: np.zeros(np.shape(value), dtype=np.bool_) for name, value in real.items()}

    def hazard_dose(self, suite, env, episode):
        return 0

    def component_level(self, env, episode):        # train_mix_d2: the per-episode dose reads are calm too
        return 0

    def gate_levels(self, env_ids, episodes):
        import numpy as np
        real = self._real.gate_levels(env_ids, episodes)
        return {name: np.zeros(np.shape(value), dtype=np.int64) for name, value in real.items()}

    def __getattr__(self, name):
        return getattr(self._real, name)


__all__ = ["CURRICULUM_TASKS", "KIND_NAMES", "REMAINING", "KIND_FULL", "MAX_STAGE", "DEFAULT_MIX", "MIX_FIELD",
           "DEFAULT_VALIDATE_EVERY", "VALIDATION_SEED", "VALIDATION_EPISODES", "PROMOTE_MIN", "PROMOTE_STREAK",
           "PROMOTE_MODES", "VALIDATION_CUT_CODE", "RULE", "SCREEN_WINDOW", "SCREEN_MIN", "TIME_FACTOR", "EARLY_STOP", "START_RULES", "DEFAULT_RULES", "GATE_BEFORE_L",
           "GATE_INSIDE_L", "start_remaining", "polyline_arc", "CurriculumError", "check_mix", "check_every",
           "kind_shares", "draw_kind", "polyline_point", "polyline_length", "is_success", "CurriculumBook",
           "CalmMixture"]
