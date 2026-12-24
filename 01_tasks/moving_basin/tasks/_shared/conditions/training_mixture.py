"""Training-only condition mixture for journal PPO training (G19 prototype, rebased on T-base v2.5 by G19b).

Owner decision T1.33 option 2 (2026-10-02): PPO training mixes MILD doses of
every suite into training, the obstacle suites included, so that every
disturbance type has been seen at a mild level; evaluation D2-D4 measures
robustness beyond the training range. This module defines exactly which
levels are in training and assigns ONE component to every training episode:

    calm                       (no suite active)
    waves | wind | current     (the suite at its D1 preset)
    actuator.<cap|gain|lag|resistance>       (one sub-axis at D1)
    perception.<noise|bias|latency|dropout>  (one sub-axis at D1)
    dynamic                    (D7 intruder at D1, admitted under the evaluation rules)
    appearing                  (appearing obstacle at D1, where the suite is wired)

Training doses (owner decision J10, 2026-10-06; v2.6 assembly G31): the light training dose of every suite is
its CURRENT D1 (TRAINING_LEVEL); the appearing D1 is 5.0 m for both boats. Where D1 does not exist by design
the hazard suite trains at D2 instead: BlueBoat station keeping, dynamic (G23e: the D1 intruder would have to
appear before the start) and appearing (G20d: the 10 m approach has no room for the 5.0 m gap). The table is
TRAINING_LEVEL_EXCEPTIONS; ``training_level(task, vessel, suite)`` / ``TrainingMixture.level(suite)`` is the
one place every caller reads the dose from (stack tokens, hazard gates, stamp).

No combinations: at most one component is active in an episode.

Mechanism (smallest change to the condition layer). The training env is built
with ONE resolved stack that holds every mixture suite at D1
(``required_tokens``; admissible on every journal task, CONTEXT_R4 D4). A
per-env, per-episode GATE then switches each axis on or off at reset:
``HydroV2ConditionLayer.attach_training_mixture`` makes the layer call
``gates(env_ids, episodes)`` at every reset and apply the gates in its
physics hooks (current, waves, wind), in ``configure_runtime`` (actuator
sub-axes) and in the perception degrader (perception sub-axes). A gated-off
axis contributes exactly what the disabled suite contributes. The hazard
suites (dynamic, appearing) are gated by the training hazard pools through
``hazard_dose`` (IMPLEMENTATION_PLAN.md item P3); the layer ignores them.

Assignment rule (block-balanced, deterministic). For env ``e`` the episodes
are cut into consecutive blocks of ``B = calm_slots + S`` episodes, S = the
number of mixture suites wired on the task (7 with appearing, else 6). Each
block holds every suite exactly once and ``calm`` exactly ``calm_slots``
times, in a keyed random order (Fisher-Yates over a SplitMix64 stream keyed by
``scenario_rng.stable_stream_seed(protocol, seed, env, block, "train.mix/1")``).
The sub-axis of the k-th actuator (perception) episode of an env cycles
through the four sub-axes in keyed random order per cycle of four. The
component of (seed, env, episode) is therefore a pure function of the key:
independent of the policy, of episode lengths, of reset order, of other envs
and of every global RNG; realised shares are exact per block.

Namespace rule. A mixture may only be built for a TRAINING seed (purpose
'training' or, for the training smoke, 'training_smoke' in the seed registry,
TRAINING_PURPOSES); a layer with a mixture attached refuses to produce a
certificate stamp (training never produces evaluation evidence).

D1 values (owner decision O2 pending: the D1 presets are not frozen here). The
mixture references every D1 preset BY NAME (``preset_names``) and stamps its
numeric values (``preset_records``: presets_v3.provenance for the layer suites;
the D7 TTC ratio and the appearing gap ratio of dose 1 for the hazard suites),
so the digest changes whenever a D1 value changes.

Calm share (owner decision O3 pending): ``calm_slots`` calm episodes per block,
default DEFAULT_CALM_SLOTS = 3 (30 % where appearing is wired, 3/9 elsewhere).

MODE "d1_d2" (train_mix_d2, OPT-IN; owner decision for all future training: calm 30 %, single-suite D1 35 %,
single-suite D2 35 %). ``TrainingMixture(..., mode="d1_d2")``; the default ``mode="d1"`` is everything above,
unchanged (same components, gates, doses, stamp and digest: tests/test_training_mixture_d1_d2.py checks it against
a golden snapshot of commit 463a64f and against the 463a64f code run side by side).
  * Block: ``calm_slots`` calm slots + one D1 SLOT and one D2 SLOT of every mixture suite, in a keyed random order
    (stream groups STREAM_GROUP_D1_D2 / AXIS_STREAM_GROUP_D1_D2, new names: no old key is reused). Default calm
    slots D1_D2_CALM_SLOTS: 7 suites -> 6 + 7 + 7 = 20 (30 / 35 / 35 % exactly); 6 suites -> 5 + 6 + 6 = 17
    (29.4 / 35.3 / 35.3 %, approved by the project lead). ``calm_slots`` stays configurable.
  * Dose of a slot: ``slot_dose(suite, k) = max(k, training_level(task, vessel, suite))``. D1 slot = the suite's
    training dose (D1, or the J10 exception D2 where D1 does not exist by design); D2 slot = the suite's EVALUATION
    D2 preset. A J10 exception suite therefore trains at D2 in both of its slots: it never trains above D2, so
    D3-D4 stay beyond the training range for every suite (the T1.33 option-2 rule), and no slot is dropped. With
    ``exceptions_calm`` the exception's D1 slot is calm and its D2 slot stays D2.
  * Sub-axes (actuator, perception): cycled exactly as in mode d1, separately per slot level (own keyed order per
    cycle of four blocks, stream AXIS_STREAM_GROUP_D1_D2 + ".<suite>.D<k>"), so every sub-axis gets exactly one D1
    and one D2 episode per four blocks.
  * ``component(env, episode)`` keeps its names; ``component_level`` / ``gate_levels`` / ``hazard_dose`` give the
    dose (0 off). The condition layer is built with the D1 stack (``required_tokens``, unchanged) and derives the
    D2 parameters of every layer suite (``layer_config_at(cfg, 2)``); ``slot_tokens(2)`` is the D2 stack the
    entry point also admits. The stamp adds ``mode`` and the per-slot doses / presets / weights (digest differs).
  * Hazard slots (GPT r1 item 2): served in training by the state-anchored rule at the row's dose; ``hazard_rule``
    (required in mode d1_d2, = the process's USVBENCH_SA_RULE, checked by the env at every reset) names it and the
    hazard slot records describe it (SA_HAZARD_RULES, core TTC / headway ratios), never the legacy D7 / appearing-gap
    ladders. A slot is ASSIGNED here; whether the SA bridge could serve it (unavailable keys) and released it is
    counted separately (stamp ``realised_hazard_delivery``; ``assigned_episode_starts_by_level`` = the assignments).

Pure Python / NumPy; imports no simulator package.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json

import numpy as np

try:
    from ..scenario_rng import SCENARIO_PROTOCOL_VERSION, stable_stream_seed
except ImportError:  # loaded outside the package (CPU tools)
    from scenario_rng import SCENARIO_PROTOCOL_VERSION, stable_stream_seed  # type: ignore

from .journal_config import MAIN_TABLE_HAZARD_EXCLUSIONS
from .presets_v3 import JOURNAL_PRESETS, provenance

MIXTURE_SCHEMA = "usvbench.training_mixture/1"
SAMPLER_PROTOCOL = "usvbench.training_mixture.block_balanced/1"
STREAM_GROUP = "train.mix/1"
AXIS_STREAM_GROUP = "train.mix.axis/1"
TRAINING_LEVEL = 1              # owner decision J10: each suite's current D1 ...
# ... except where D1 is NOT APPLICABLE BY DESIGN (owner decision J10, 2026-10-06): (task, vessel, suite) -> level
TRAINING_LEVEL_EXCEPTIONS = {
    ("station_keeping", "blueboat_v2", "dynamic"): 2,     # G23e: BlueBoat SK D7 offers D2-D4 only
    ("station_keeping", "blueboat_v2", "appearing"): 2,   # G20d: BlueBoat SK appearing offers D2-D4 only
    ("docking", "blueboat_v2", "appearing"): 2,           # G58: BlueBoat docking appearing D1 not applicable by
}                                                         # design (appearing/ladder.py NOT_APPLICABLE_DOSES, 2026-10-14)
TRAINING_LEVEL_DECISION = ("owner decision J10 (2026-10-06): PPO training light dose = each suite's current D1 "
                           "(appearing D1 = 5.0 m both boats); BlueBoat station keeping dynamic and appearing "
                           "have no D1 by design and train at D2")
DEFAULT_CALM_SLOTS = 3          # owner decision O3 (pending): calm episodes per block
TRAINING_PURPOSES = ("training", "training_smoke")     # seed-registry purposes a mixture may use (G19b, P7)
# train_mix_d2 (opt-in mode "d1_d2"; module docstring). Mode "d1" is the mixture above, unchanged.
DEFAULT_MODE = "d1"
MODE_SLOT_LEVELS = {"d1": (1,), "d1_d2": (1, 2)}
MIXTURE_MODES = tuple(MODE_SLOT_LEVELS)
SAMPLER_PROTOCOL_D1_D2 = "usvbench.training_mixture.block_balanced_d1_d2/1"
STREAM_GROUP_D1_D2 = "train.mix.d1d2/1"
AXIS_STREAM_GROUP_D1_D2 = "train.mix.d1d2.axis/1"
D1_D2_CALM_SLOTS = {7: 6, 6: 5, 5: 4}     # suites per block -> calm slots (20 = 6 + 7 + 7; 17 = 5 + 6 + 6, lead-approved)
D1_D2_DECISION = ("owner decision (train_mix_d2, 2026-12): all future training uses calm 30 %, single-suite D1 35 %, "
                  "single-suite D2 35 %; 6-suite tasks calm 5 of 17 (approved by the project lead)")
MW_P2_DECISION = ("MW-P2 (史进 12-11, share 总管 12-11): moving basin v2 ladder L1 = the dynamic D1 slot, L2 = the "
                  "dynamic D2 slot; each block 6 calm, 7 D1, 7 D2, one slot per category (6 suites + the ladder)")
D1_D2_SLOT_RULE = ("slot dose = max(slot level, J10 training level): D1 slot = the suite's training dose (D1, or D2 "
                   "where D1 does not exist by design), D2 slot = the evaluation D2 preset; nothing trains above D2")
# GPT r1 item 2: in training the hazard suites are served by the state-anchored (SA) rule at each row's dose
# (journal_env_mixin._journal_sa_reset); mode d1_d2 names that rule (hazard_rule, = sa_hazard/core.RULE_VERSIONS,
# pinned by the tests) and describes the hazard slots by it, not by the legacy D7 / appearing-gap ladders
SA_HAZARD_RULES = {
    "state_anchored_v3": ("dynamic: time to conflict to the hull edge T_k = ttc_ratio_k x t_avoid at the hardest "
                          "speed of the measured manoeuvring table (every encounter class); appearing: time headway "
                          "to the hull edge tau_k = headway_ratio_k x tau_app"),
    "state_anchored_v4": ("dynamic: T_k = ttc_ratio_k x the per-class basis (head-on / being-overtaken: reaction + "
                          "measured swerve at top speed; crossings: reaction + measured crash stop at the hardest "
                          "speed); appearing: tau_k = headway_ratio_k x tau_app (as in v3)"),
}
SA_HAZARD_AVAILABILITY = ("decided per key at the reset by the SA bridge (sa_hazard/bridge.py na_reason and "
                          "core.dose_window): an unavailable key runs no hazard on that channel; the training record "
                          "counts assigned, unavailable and released channels per suite and dose separately "
                          "(mixture stamp realised_hazard_delivery)")

ENVIRONMENT_SUITES = ("waves", "wind", "current")
AXIS_SUITES = {"actuator": ("cap", "gain", "lag", "resistance"),
               "perception": ("noise", "bias", "latency", "dropout")}
HAZARD_SUITES = ("dynamic", "appearing")
SUITE_ORDER = ("waves", "wind", "current", "actuator", "perception", "dynamic", "appearing")
# Gate names (one per axis the layer or a hazard pool switches)
GATES = ("waves", "wind", "current",
         "actuator.cap", "actuator.gain", "actuator.lag", "actuator.resistance",
         "perception.noise", "perception.bias", "perception.latency", "perception.dropout",
         "dynamic", "appearing")
COMPONENTS = ("calm",) + GATES

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)


class MixtureError(ValueError):
    """A training mixture was misconfigured or used outside training."""


def training_level(task, vessel, suite):
    """Training dose of ``suite`` on (task, vessel): TRAINING_LEVEL (D1) unless TRAINING_LEVEL_EXCEPTIONS
    names the combination (owner decision J10). Layer suites (waves .. perception) are always D1."""
    if suite not in SUITE_ORDER:
        raise MixtureError(f"{suite!r} is not a mixture suite")
    return int(TRAINING_LEVEL_EXCEPTIONS.get((str(task), str(vessel), str(suite)), TRAINING_LEVEL))


def default_calm_slots(mode=DEFAULT_MODE, appearing_wired=True):
    """Calm slots per block when none is given: DEFAULT_CALM_SLOTS (3) in mode d1; in mode d1_d2 the owner's
    30 % calm share, D1_D2_CALM_SLOTS[number of suites] (6 of 20 with appearing wired, 5 of 17 without)."""
    if mode not in MODE_SLOT_LEVELS:
        raise MixtureError(f"unknown mixture mode {mode!r} (modes: {', '.join(MIXTURE_MODES)})")
    if mode == DEFAULT_MODE:
        return DEFAULT_CALM_SLOTS
    return D1_D2_CALM_SLOTS[len(SUITE_ORDER) - (0 if appearing_wired else 1)]


def _splitmix(key, start, count):
    """Elements ``start .. start + count - 1`` of the SplitMix64 stream at ``key`` (keyed_rng.py protocol)."""
    with np.errstate(over="ignore"):
        counters = np.arange(start + 1, start + count + 1, dtype=np.uint64)
        x = np.uint64(key) + counters * _GOLDEN
        z = (x ^ (x >> np.uint64(30))) * _MIX1
        z = (z ^ (z >> np.uint64(27))) * _MIX2
        return z ^ (z >> np.uint64(31))


def keyed_permutation(items, key):
    """Fisher-Yates permutation of ``items`` driven by the SplitMix64 stream at ``key``.

    Index draws use an exact integer reduction (unbiased by rejection), so the
    result depends only on the key and the item order.
    """
    out = list(items)
    n = len(out)
    if n < 2:
        return out
    buffer, used = [], 0

    def next_u64():
        nonlocal buffer, used
        if used == len(buffer):
            buffer = buffer + [int(v) for v in _splitmix(key, len(buffer), 64)]
        value = buffer[used]
        used += 1
        return value

    for i in range(n - 1, 0, -1):
        bound = i + 1
        limit = (1 << 64) - ((1 << 64) % bound)
        while True:
            value = next_u64()
            if value < limit:
                break
        j = value % bound
        out[i], out[j] = out[j], out[i]
    return out


@dataclass(frozen=True)
class TrainingMixture:
    """Block-balanced D1 mixture of one training run (one task, one vessel, one training seed)."""

    seed: int
    task: str
    vessel: str
    appearing_wired: bool
    calm_slots: int = None          # None -> default_calm_slots(mode, appearing_wired) (mode d1: DEFAULT_CALM_SLOTS)
    purpose: str = "training"
    protocol_version: int = SCENARIO_PROTOCOL_VERSION
    # A11 mixture_exceptions = calm (owner answer 6, 2026-11-26): the J10 exception suites of (task, vessel)
    # (TRAINING_LEVEL_EXCEPTIONS, trained at D2) keep their block slot but the slot is CALM (block length, order and
    # stack unchanged; the D2 gate is never switched on). False (default): the mixture, its digest and every
    # component are exactly the old ones.
    exceptions_calm: bool = False
    # train_mix_d2: "d1" (default: the mixture above, unchanged) or "d1_d2" (one D1 and one D2 slot per suite)
    mode: str = DEFAULT_MODE
    # train_mix_d2 (GPT r1 item 2): the SA hazard rule of the run (mode d1_d2 only; None in mode d1)
    hazard_rule: str = None

    def __post_init__(self):
        if not isinstance(self.mode, str) or self.mode not in MODE_SLOT_LEVELS:
            raise MixtureError(f"unknown mixture mode {self.mode!r} (modes: {', '.join(MIXTURE_MODES)})")
        if self.mode == DEFAULT_MODE and self.hazard_rule is not None:
            raise MixtureError("hazard_rule is a field of mixture mode d1_d2 only")
        if self.mode != DEFAULT_MODE and self.hazard_rule not in SA_HAZARD_RULES:
            raise MixtureError(f"mixture mode {self.mode} needs hazard_rule = the run's state-anchored rule, one of "
                               f"{', '.join(SA_HAZARD_RULES)} (got {self.hazard_rule!r})")
        # 史进 12-10: apply exam exclusions only to the new tasks' D1/D2 schedule.
        task = "harbour_mission" if self.task == "harbor_mission" else self.task
        exclusions = (MAIN_TABLE_HAZARD_EXCLUSIONS.get(task, {})
                      if self.mode == "d1_d2" and task in ("fortress", "moving_basin", "harbour_mission",
                                                           "scatter", "station_keeping", "path_hazard") else {})
        if self.mode == "d1_d2" and task == "moving_basin":     # MW-P2 (史进 12-11): the v2 ladder is mixed in,
            exclusions = {k: v for k, v in exclusions.items() if k != "dynamic"}   # L1 = dynamic D1, L2 = dynamic D2
        if "appearing" in exclusions:
            object.__setattr__(self, "appearing_wired", False)
        object.__setattr__(self, "suites", tuple(s for s in SUITE_ORDER if s not in exclusions
                                                 and (s != "appearing" or self.appearing_wired)))
        if self.calm_slots is None:
            object.__setattr__(self, "calm_slots", self.default_calm_slots)
        if not isinstance(self.exceptions_calm, bool):
            raise MixtureError("exceptions_calm must be a bool")
        if self.purpose not in TRAINING_PURPOSES:
            raise MixtureError("a training mixture needs a TRAINING seed (registry purpose 'training' or "
                               f"'training_smoke'); got purpose {self.purpose!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise MixtureError("the mixture seed must be an integer training seed")
        if isinstance(self.calm_slots, bool) or not isinstance(self.calm_slots, int) or self.calm_slots < 0:
            raise MixtureError("calm_slots must be a nonnegative integer")
        if not isinstance(self.task, str) or not self.task or not isinstance(self.vessel, str) or not self.vessel:
            raise MixtureError("task and vessel are required")

    # ------------------------------------------------------------ structure --
    @property
    def default_calm_slots(self):
        if self.mode == DEFAULT_MODE:
            return DEFAULT_CALM_SLOTS
        return 6 if self.rotating_pair else D1_D2_CALM_SLOTS[len(self.suites)]

    @property
    def rotating_pair(self):
        return (self.mode == "d1_d2" and self.task == "moving_basin" and self.appearing_wired
                and "dynamic" not in self.suites)   # MW-P2: with the ladder in, 7 categories, no rotating pair

    def level(self, suite):
        """Training dose of ``suite`` in this run (owner decision J10; see training_level)."""
        return training_level(self.task, self.vessel, suite)

    def training_levels(self):
        """{suite: training dose} of every suite of this mixture (stamped in spec, so it enters the digest)."""
        return {suite: self.level(suite) for suite in self.suites}

    def calm_exceptions(self):
        """The suites whose slot is made calm (exceptions_calm; empty when off or when (task, vessel) has none)."""
        if not self.exceptions_calm:
            return ()
        return tuple(s for s in self.suites
                     if (str(self.task), str(self.vessel), str(s)) in TRAINING_LEVEL_EXCEPTIONS)

    @property
    def slot_levels(self):
        """Slot levels of a block per suite: (1,) in mode d1, (1, 2) in mode d1_d2."""
        return MODE_SLOT_LEVELS[self.mode]

    def slot_dose(self, suite, slot):
        """Dose of ``suite`` in its slot of level ``slot`` (mode d1_d2 rule D1_D2_SLOT_RULE): the J10 training dose
        for slot 1, the evaluation D2 preset for slot 2 (never above D2)."""
        if int(slot) not in self.slot_levels:
            raise MixtureError(f"slot level {slot!r} is not in mode {self.mode} (slot levels {self.slot_levels})")
        return max(int(slot), self.level(suite))

    @property
    def block_length(self):
        return self.calm_slots + (len(self.suites) + int(self.rotating_pair)) * len(self.slot_levels)

    def block_slots(self, block=0):
        if self.mode == DEFAULT_MODE:
            return ("calm",) * self.calm_slots + self.suites
        suites = self.suites
        if self.rotating_pair:
            suites += (suites[block % len(suites)],)
        return (("calm", 0),) * self.calm_slots + tuple((s, k) for k in self.slot_levels for s in suites)

    def weights(self):
        """Exact share of every component (Fractions; zero for absent components), all slot levels together."""
        b = self.block_length
        out = {name: Fraction(0) for name in COMPONENTS}
        out["calm"] = Fraction(self.calm_slots, b)
        per_slot = Fraction(1, b) * (1 + Fraction(int(self.rotating_pair), len(self.suites)))
        calm = self.calm_exceptions()
        for suite in self.suites:
            for slot in self.slot_levels:
                if suite in calm and slot == 1:
                    out["calm"] += per_slot
                elif suite in AXIS_SUITES:
                    for axis in AXIS_SUITES[suite]:
                        out[f"{suite}.{axis}"] += per_slot / len(AXIS_SUITES[suite])
                else:
                    out[suite] += per_slot
        return out

    def level_weights(self):
        """Mode d1_d2: exact share of every (component, dose), keys "<component>@D<dose>" (calm: "calm@D0")."""
        b = self.block_length
        out = {"calm@D0": Fraction(self.calm_slots, b)}
        per_slot = Fraction(1, b) * (1 + Fraction(int(self.rotating_pair), len(self.suites)))
        calm = self.calm_exceptions()
        for suite in self.suites:
            for slot in self.slot_levels:
                if suite in calm and slot == 1:
                    out["calm@D0"] += per_slot
                    continue
                dose = self.slot_dose(suite, slot)
                names = [f"{suite}.{a}" for a in AXIS_SUITES[suite]] if suite in AXIS_SUITES else [suite]
                for name in names:
                    key = f"{name}@D{dose}"
                    out[key] = out.get(key, Fraction(0)) + per_slot / len(names)
        return out

    def required_tokens(self):
        """The ONE condition stack the training env is built with (every mixture suite at its training dose:
        D1, or the J10 exception)."""
        tokens = [f"{suite}=D{self.level(suite)}" for suite in self.suites]
        return tokens

    def slot_tokens(self, slot):
        """Every mixture suite at its dose in the slots of level ``slot``: slot_tokens(1) == required_tokens();
        slot_tokens(2) (mode d1_d2) is the D2 stack the training entry point admits beside the D1 stack."""
        return [f"{suite}=D{self.slot_dose(suite, slot)}" for suite in self.suites]

    def required_levels(self):
        """Expanded level keys a resolved stack must carry (journal_config levels form)."""
        levels = {}
        for suite in self.suites:
            if suite in AXIS_SUITES:
                for axis in AXIS_SUITES[suite]:
                    levels[f"{suite}.{axis}"] = self.level(suite)
            else:
                levels[suite] = self.level(suite)
        return levels

    # ------------------------------------------------------------- sampling --
    def _key(self, env, index, group):
        return stable_stream_seed(int(self.protocol_version), int(self.seed), int(env), int(index), group)

    def component(self, env, episode):
        """Component name of (env, episode); a pure function of (seed, env, episode)."""
        env, episode = int(env), int(episode)
        if env < 0 or episode < 0:
            raise MixtureError("env and episode indices must be nonnegative")
        if self.mode != DEFAULT_MODE:
            return self._slot_d1_d2(env, episode)[0]
        block, position = divmod(episode, self.block_length)
        order = keyed_permutation(self.block_slots(), self._key(env, block, STREAM_GROUP))
        suite = order[position]
        if suite in self.calm_exceptions():
            return "calm"                       # A11 mixture_exceptions calm: the slot stays, the episode is calm
        if suite not in AXIS_SUITES:
            return suite
        axes = AXIS_SUITES[suite]
        cycle, slot = divmod(block, len(axes))      # each suite occurs exactly once per block
        axis_order = keyed_permutation(axes, self._key(env, cycle, AXIS_STREAM_GROUP + "." + suite))
        return f"{suite}.{axis_order[slot]}"

    def _slot_d1_d2(self, env, episode):
        """Mode d1_d2: (component, dose) of (env, episode); a pure function of (seed, env, episode)."""
        block, position = divmod(episode, self.block_length)
        order = keyed_permutation(self.block_slots(block), self._key(env, block, STREAM_GROUP_D1_D2))
        suite, slot = order[position]
        if suite == "calm" or (slot == 1 and suite in self.calm_exceptions()):
            return "calm", 0                    # exceptions_calm: the exception's D1 slot is calm, its D2 slot D2
        dose = self.slot_dose(suite, slot)
        if suite not in AXIS_SUITES:
            return suite, dose
        axes = AXIS_SUITES[suite]
        occurrence = block
        if self.rotating_pair:
            cycles, phase = divmod(block, len(self.suites))
            occurrence += cycles + int(self.suites.index(suite) < phase) + order[:position].count((suite, slot))
        cycle, index = divmod(occurrence, len(axes))
        group = f"{AXIS_STREAM_GROUP_D1_D2}.{suite}.D{slot}"
        return f"{suite}.{keyed_permutation(axes, self._key(env, cycle, group))[index]}", dose

    def component_level(self, env, episode):
        """Dose of the component of (env, episode): 0 for calm, else the dose of its suite in that slot (mode d1:
        the training dose level(suite), the value the referee labels a component with)."""
        if self.mode != DEFAULT_MODE:
            env, episode = int(env), int(episode)
            if env < 0 or episode < 0:
                raise MixtureError("env and episode indices must be nonnegative")
            return self._slot_d1_d2(env, episode)[1]
        name = self.component(env, episode)
        return 0 if name == "calm" else self.level(name.split(".")[0])

    def gate_levels(self, env_ids, episodes):
        """{gate: int64 ndarray [len(env_ids)]}: the dose of that axis for the episode (0 = off). Mode d1: the
        training dose where gates() is True."""
        ids = [int(i) for i in np.asarray(env_ids).reshape(-1)]
        eps = [int(e) for e in np.asarray(episodes).reshape(-1)]
        if len(ids) != len(eps):
            raise MixtureError("one episode index per env is required")
        out = {gate: np.zeros(len(ids), dtype=np.int64) for gate in GATES}
        for row, (i, e) in enumerate(zip(ids, eps)):
            name = self.component(i, e)
            if name != "calm":
                out[name][row] = self.component_level(i, e)
        return out

    def components(self, env_ids, episodes):
        ids = [int(i) for i in np.asarray(env_ids).reshape(-1)]
        eps = [int(e) for e in np.asarray(episodes).reshape(-1)]
        if len(ids) != len(eps):
            raise MixtureError("one episode index per env is required")
        return [self.component(i, e) for i, e in zip(ids, eps)]

    def gates(self, env_ids, episodes):
        """{gate: bool ndarray [len(env_ids)]}: True where that axis is ON for the episode (at any dose)."""
        if self.mode != DEFAULT_MODE:
            return {gate: levels > 0 for gate, levels in self.gate_levels(env_ids, episodes).items()}
        names = self.components(env_ids, episodes)
        out = {gate: np.zeros(len(names), dtype=bool) for gate in GATES}
        for row, name in enumerate(names):
            if name != "calm":
                out[name][row] = True
        return out

    def hazard_dose(self, suite, env, episode):
        """Dose the training hazard pool must serve for (env, episode): the suite's training dose (D1, or the
        J10 exception) on its component, else D0."""
        if suite not in HAZARD_SUITES:
            raise MixtureError(f"{suite!r} is not a hazard suite")
        if suite == "appearing" and not self.appearing_wired:
            return 0
        if self.mode != DEFAULT_MODE:
            name, dose = self._slot_d1_d2(int(env), int(episode))
            return dose if name == suite else 0
        return self.level(suite) if self.component(env, episode) == suite else 0

    # ---------------------------------------------------------------- stamp --
    def preset_records(self, slot=1):
        """Provenance (numeric values included) of every preset in the slots of level ``slot`` (default: the D1
        slot, the only one of mode d1)."""
        records = {}
        for suite in self.suites:
            if suite in AXIS_SUITES:
                for axis in AXIS_SUITES[suite]:
                    name = f"journal.{suite}.{axis}.D{self.slot_dose(suite, slot)}"
                    records[f"{suite}.{axis}"] = provenance(name)
            elif suite in ENVIRONMENT_SUITES:
                records[suite] = provenance(f"journal.{suite}.D{self.slot_dose(suite, slot)}")
            elif self.mode != DEFAULT_MODE and suite == "dynamic" and self.task == "moving_basin":   # MW-P2
                records[suite] = _mb2_ladder_record(self.vessel, self.slot_dose(suite, slot))
            elif self.mode != DEFAULT_MODE:         # train_mix_d2 (GPT r1 item 2): the SA rule serves the slot
                records[suite] = _sa_hazard_record(suite, self.slot_dose(suite, slot), self.hazard_rule)
            else:
                level = self.slot_dose(suite, slot)
                records[suite] = dict(_hazard_d1_values(suite, self.vessel, level), suite=suite, level=level,
                                      rule=("admitted under the evaluation admission rules of the suite at D%d; "
                                            "a not-admitted key runs D0 (CONTEXT_R4 D16)" % level))
        return records

    def preset_names(self, slot=1):
        """Names of the presets in the slots of level ``slot`` (default D1; layer suites; the hazard suites are
        named by their dose)."""
        names = []
        for suite in self.suites:
            dose = self.slot_dose(suite, slot)
            if suite in AXIS_SUITES:
                names += [f"journal.{suite}.{axis}.D{dose}" for axis in AXIS_SUITES[suite]]
            else:
                names.append(f"journal.{suite}.D{dose}" if suite in ENVIRONMENT_SUITES else f"{suite}=D{dose}")
        return names

    def spec(self):
        out = self._spec_v1()
        if self.exceptions_calm:                 # absent when off: the old digest is unchanged
            out["exceptions_calm"] = {"suites": list(self.calm_exceptions()),
                                      "rule": "A11 mixture_exceptions calm (owner answer 6, 2026-11-26): the J10 "
                                              "exception suite keeps its block slot, the slot is calm"}
        if self.mode != DEFAULT_MODE:            # train_mix_d2; absent in mode d1: the old digest is unchanged
            out["mode"] = self.mode
            out["hazard_rule"] = self.hazard_rule
            out["sampler"] = SAMPLER_PROTOCOL_D1_D2
            out["stream_groups"] = [STREAM_GROUP_D1_D2, AXIS_STREAM_GROUP_D1_D2]
            out["mixture_mode"] = {
                "decision": D1_D2_DECISION, "slot_rule": D1_D2_SLOT_RULE,
                "slot_levels": list(self.slot_levels),
                "slot_doses": {s: [self.slot_dose(s, k) for k in self.slot_levels] for s in self.suites},
                "slot_tokens": {f"D{k}": self.slot_tokens(k) for k in self.slot_levels},
                "slot_preset_names": {f"D{k}": self.preset_names(k) for k in self.slot_levels},
                "slot_presets": {f"D{k}": self.preset_records(k) for k in self.slot_levels if k != 1},
                "level_weights": {k: str(v) for k, v in sorted(self.level_weights().items())},
                "default_calm_slots": self.default_calm_slots,
                "exceptions_calm_rule": ("with exceptions_calm the J10 exception suite's D1 slot is calm and its D2 "
                                         "slot stays D2" if self.exceptions_calm else None)}
            if self.rotating_pair:
                out["mixture_mode"]["decision"] = "6 calm, 7 D1, 7 D2; one extra pair rotates in suite order"
            if self.task == "moving_basin" and "dynamic" in self.suites:
                out["mixture_mode"]["decision"] = MW_P2_DECISION
        return out

    def _spec_v1(self):
        return {"schema": MIXTURE_SCHEMA, "sampler": SAMPLER_PROTOCOL,
                "stream_groups": [STREAM_GROUP, AXIS_STREAM_GROUP],
                "scenario_protocol_version": int(self.protocol_version),
                "seed": int(self.seed), "purpose": self.purpose, "task": self.task, "vessel": self.vessel,
                "training_level": TRAINING_LEVEL, "training_levels": self.training_levels(),
                "training_level_decision": TRAINING_LEVEL_DECISION, "calm_slots": self.calm_slots,
                "block_length": self.block_length, "suites": list(self.suites),
                "appearing_wired": bool(self.appearing_wired),
                "combinations": "none (at most one component per episode)",
                "weights": {k: str(v) for k, v in self.weights().items()},
                "required_tokens": self.required_tokens(),
                "preset_names": self.preset_names(),
                "presets": self.preset_records()}

    def digest(self):
        text = json.dumps(self.spec(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(text.encode("ascii")).hexdigest()

    def stamp(self, counts=None, level_counts=None, hazard_delivery=None):
        """spec + digest; ``counts`` = realised episode starts per component. Mode d1_d2 (each carried only when
        given): ``level_counts`` = episode starts ASSIGNED by the mixture per "<component>@D<dose>"
        (assigned_episode_starts_by_level); ``hazard_delivery`` = what the SA bridge delivered per "<suite>@D<dose>"
        (realised_hazard_delivery: assigned / unavailable / available / released / not_released / aborted / open,
        journal_env_mixin.journal_sa_delivery)."""
        out = deepcopy(self.spec())
        out["mixture_sha256"] = self.digest()
        if counts is not None:
            out["realised_episode_starts"] = {k: int(v) for k, v in sorted(counts.items())}
        if level_counts is not None:
            out["assigned_episode_starts_by_level"] = {k: int(v) for k, v in sorted(level_counts.items())}
        if hazard_delivery is not None:
            out["realised_hazard_delivery"] = json.loads(json.dumps(hazard_delivery, sort_keys=True))
        return out


_T_AVOID = {}


def _t_avoid_s(vessel):
    """D7 envelope t_avoid of a vessel, built exactly as journal_env_mixin.journal_setup builds the envelope."""
    if vessel not in _T_AVOID:
        from .. import journal_cfg_v2
        from ..journal_vehicle import envelope_spec, resolve_journal_vehicle
        from .dynamic import envelope_from_spec_v2
        record = journal_cfg_v2.vessel_record(vessel)
        envelope, _ = envelope_from_spec_v2(envelope_spec(resolve_journal_vehicle(vessel)),
                                            reference_speed_mps=record.cruise_speed_m_s,
                                            turning_radius_m=record.turning_radius_design_m)
        _T_AVOID[vessel] = float(envelope.t_avoid_s)
    return _T_AVOID[vessel]


def _appearing_ladder_identity():
    """The active appearing ladder of THIS tree (suite version, option, kind, witnessed doses, gap table)."""
    from .appearing import config as ac
    summary = ac.ladder_summary() if callable(getattr(ac, "ladder_summary", None)) else {
        "ladder_option": None, "ladder_kind": "k", "gap_ratios": list(ac.GAP_RATIOS), "gaps_m": None}
    return {"suite_version": ac.APPEARING_SUITE_VERSION,
            "ladder_option": getattr(ac, "LADDER_OPTION", None), "ladder_kind": getattr(ac, "LADDER_KIND", "k"),
            "witnessed_doses": [int(d) for d in getattr(ac, "WITNESSED_DOSES", (1, 2, 3, 4))],
            "ladder": json.loads(json.dumps(summary, sort_keys=True))}


_VESSEL_PARAMETERS = ("vessel_id", "vessel", "vehicle")


def _trigger_gap_d1(ac, t_avoid, vessel, level=TRAINING_LEVEL):
    """trigger_gap_m(level, ...) (D1 unless the J10 exception) under the signature of THIS tree, detected by
    parameter names (no exception fallback): v2.5 trigger_gap_m(dose, t_avoid_s); G20b trigger_gap_m(dose,
    t_avoid_s, vessel_id=None)."""
    import inspect
    names = list(inspect.signature(ac.trigger_gap_m).parameters)
    if names[:2] != ["dose", "t_avoid_s"]:
        raise MixtureError("appearing trigger_gap_m%s: unknown signature (want dose, t_avoid_s[, vessel_id])"
                           % (tuple(names),))
    extra = names[2:]
    if not extra:
        return ac.trigger_gap_m(int(level), t_avoid)
    if len(extra) == 1 and extra[0] in _VESSEL_PARAMETERS:
        return ac.trigger_gap_m(int(level), t_avoid, **{extra[0]: vessel})
    raise MixtureError("appearing trigger_gap_m%s: unknown signature (want dose, t_avoid_s[, vessel_id])"
                       % (tuple(names),))


def _hazard_d1_values(suite, vessel, level=TRAINING_LEVEL):
    """Numeric definition of the training dose of a hazard suite (G19b, O2 stamp, follow-up M3; ``level`` = D1
    or the J10 exception, G31).

    dynamic: the D7 TTC ratio of dose 1 (dynamic/model.py DOSE_TTC_RATIOS[1]).
    appearing: the trigger gap of dose 1 in metres for this vessel from conditions/appearing/config.trigger_gap_m
    (k ladder: k_1 x t_avoid x u_ref; G20b metre ladder: the vessel's table), its equivalent k, and the identity of
    the active ladder with the witnessed doses (the training admission is joint over them), so the mixture digest
    changes whenever the appearing ladder or its D1 value changes."""
    if suite == "dynamic":
        try:
            from .dynamic.model import DOSE_TTC_RATIOS
        except ImportError:  # loaded outside the package (CPU tools)
            from dynamic.model import DOSE_TTC_RATIOS  # type: ignore
        return {"values": {"ttc_over_t_avoid": float(DOSE_TTC_RATIOS[int(level)])},
                "source": "tasks/_shared/conditions/dynamic/model.py DOSE_TTC_RATIOS[%d]" % int(level)}
    from .appearing import config as ac
    t_avoid = _t_avoid_s(vessel)
    gap = _trigger_gap_d1(ac, t_avoid, vessel, level)
    u_ref = float(ac.REFERENCE_SPEED_MPS)
    return {"values": {"trigger_gap_m": float(gap), "k_equivalent": float(gap) / (t_avoid * u_ref),
                       "t_avoid_s": t_avoid, "u_ref_mps": u_ref},
            "ladder": _appearing_ladder_identity(),
            "source": "tasks/_shared/conditions/appearing/config.py trigger_gap_m(%d, t_avoid, vessel) of this tree"
                      % int(level)}


def _sa_hazard_record(suite, level, rule):
    """train_mix_d2 (GPT r1 item 2): the hazard slot of ``suite`` at ``level`` as the state-anchored rule ``rule``
    serves it in training (the dose ratio from sa_hazard/core.py; the seconds depend on the vessel's measured
    manoeuvring table and, for the v4 dynamic basis, on the encounter class drawn per key: the SA stamp of every
    episode carries them)."""
    from .sa_hazard import core as sa_core
    ratios = sa_core.TTC_RATIOS if suite == "dynamic" else sa_core.HEADWAY_RATIOS
    return {"suite": suite, "level": int(level), "rule": rule, "definition": SA_HAZARD_RULES[rule],
            "values": {("ttc_ratio" if suite == "dynamic" else "headway_ratio"): float(ratios[int(level)])},
            "release_rule": sa_core.RELEASE_RULE, "placement": "predict2s_v1 (training: online 2 s predictor)",
            "availability": SA_HAZARD_AVAILABILITY,
            "source": "tasks/_shared/conditions/sa_hazard/core.py %s[%d]"
                      % ("TTC_RATIOS" if suite == "dynamic" else "HEADWAY_RATIOS", int(level))}


def _mb2_ladder_record(vessel, level):
    """MW-P2: the moving basin's dynamic slot at ``level`` = ladder L<level> (journal_config MOVING_BASIN_LADDER_NOTE):
    the task's own movers at the pinned v2 speed ratio, served by the route-anchored training D7 pool."""
    from ..moving_basin_v2 import LADDER_VERSION, native_ratio
    try:
        native_ratio(int(level), vessel)
    except ValueError as exc:                     # MW-P2 review 2 (a): a clean refusal, not a bare ValueError
        raise MixtureError("MW-P2: no moving basin v2 ladder L%d for vessel %r (%s)" % (int(level), vessel, exc)) from None
    return {"suite": "dynamic", "level": int(level), "rule": "moving_basin_v2 ladder L%d" % int(level),
            "values": {"mu": float(native_ratio(int(level), vessel))}, "ladder_version": LADDER_VERSION,
            "source": "tasks/_shared/moving_basin_v2.py PINNED_LADDER[%r][%d]" % (vessel, int(level))}


def check_stack(mixture, resolved):
    """Fail closed unless ``resolved`` (journal_config.JournalConditions) is the mixture's stack."""
    levels = dict(getattr(resolved, "levels", ()))
    want = mixture.required_levels()
    have = {k: v for k, v in levels.items() if k not in ("dynamic", "appearing")}
    want_layer = {k: v for k, v in want.items() if k not in ("dynamic", "appearing")}
    if have != want_layer:
        raise MixtureError(f"training stack levels {sorted(have.items())} differ from the mixture's "
                           f"{sorted(want_layer.items())}")
    dyn_level = mixture.level("dynamic") if "dynamic" in mixture.suites else 0
    if bool(getattr(resolved, "dynamic_enabled", False)) != ("dynamic" in mixture.suites) or \
            int(getattr(resolved, "dynamic_dose", 0)) != dyn_level:
        raise MixtureError("the training stack must carry dynamic=D%d (owner decision J10)" % dyn_level)
    if bool(getattr(resolved, "appearing_enabled", False)) != mixture.appearing_wired:
        raise MixtureError("the training stack carries appearing=D%d exactly when the suite is wired"
                           % mixture.level("appearing"))
    if mixture.appearing_wired and int(getattr(resolved, "appearing_dose", 0)) != mixture.level("appearing"):
        raise MixtureError("the training stack must carry appearing=D%d (owner decision J10)"
                           % mixture.level("appearing"))
    if getattr(resolved, "overrides", ()):
        raise MixtureError("the training stack takes no parameter overrides")
    if int(resolved.seed) != int(mixture.seed):
        raise MixtureError("the training stack seed differs from the mixture seed")
    return True


def check_layer_config(mixture, conditions_cfg):
    """Fail closed unless a schema-3 config holds every mixture layer suite at its D1 preset."""
    for suite in ENVIRONMENT_SUITES:
        values = JOURNAL_PRESETS[f"journal.{suite}.D{TRAINING_LEVEL}"]["values"][suite]
        block = getattr(conditions_cfg, suite)
        for field, value in values.items():
            if field in ("direction_mode",):
                continue
            if getattr(block, field) != value:
                raise MixtureError(f"training layer {suite}.{field}={getattr(block, field)!r} is not the D1 "
                                   f"preset value {value!r}")
    for suite, axes in AXIS_SUITES.items():
        block = getattr(conditions_cfg, suite)
        if not block.enabled:
            raise MixtureError(f"training layer {suite} is not enabled")
        for axis in axes:
            values = JOURNAL_PRESETS[f"journal.{suite}.{axis}.D{TRAINING_LEVEL}"]["values"][suite]
            for field, value in values.items():
                if field == "enabled":
                    continue
                if getattr(block, field) != value:
                    raise MixtureError(f"training layer {suite}.{field}={getattr(block, field)!r} is not the "
                                       f"D1 preset value {value!r}")
    for field in ("vel_noise_sigma_mps", "yaw_rate_noise_sigma_rad_s", "ray_noise_sigma_m"):
        if getattr(conditions_cfg.perception, field) != 0.0:
            raise MixtureError("the sensor bundle is not a training component (perception." + field + ")")
    return True


def layer_config_at(mixture, conditions_cfg, slot):
    """train_mix_d2: the layer config (built with the D1 stack, check_layer_config) with every mixture LAYER suite
    at its dose in the slots of level ``slot``: each preset-owned field replaced by the value of the suite's
    ``journal.<suite>[.<axis>].D<dose>`` preset, every other field (offsets, G64 switches, seed) kept. Slot 1
    returns ``conditions_cfg`` itself. Validated by config_v3.resolve_v3 (fail closed)."""
    from dataclasses import replace
    from .config_v3 import resolve_v3
    check_layer_config(mixture, conditions_cfg)
    if int(slot) == 1:
        return conditions_cfg
    changes, names = {}, []
    for suite in ENVIRONMENT_SUITES + tuple(AXIS_SUITES):
        presets = ([f"journal.{suite}.D{mixture.slot_dose(suite, slot)}"] if suite in ENVIRONMENT_SUITES else
                   [f"journal.{suite}.{a}.D{mixture.slot_dose(suite, slot)}" for a in AXIS_SUITES[suite]])
        values = {}
        for name in presets:
            values.update(JOURNAL_PRESETS[name]["values"][suite])
        names += presets
        changes[suite] = replace(getattr(conditions_cfg, suite), **values)
    return resolve_v3(overrides=replace(conditions_cfg, presets=tuple(names), **changes))


__all__ = ["TrainingMixture", "MixtureError", "MIXTURE_SCHEMA", "SAMPLER_PROTOCOL", "GATES", "COMPONENTS",
           "TRAINING_LEVEL", "TRAINING_LEVEL_EXCEPTIONS", "TRAINING_LEVEL_DECISION", "training_level",
           "DEFAULT_CALM_SLOTS", "TRAINING_PURPOSES", "check_stack", "check_layer_config",
           "keyed_permutation", "DEFAULT_MODE", "MIXTURE_MODES", "MODE_SLOT_LEVELS", "default_calm_slots",
           "layer_config_at", "SAMPLER_PROTOCOL_D1_D2", "STREAM_GROUP_D1_D2", "AXIS_STREAM_GROUP_D1_D2",
           "D1_D2_CALM_SLOTS", "SA_HAZARD_RULES"]
