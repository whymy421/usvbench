"""Referee v-next (todo A02; owner rules 1.1 / 1.2 / 1.3 of 总待办_USVBench_20261125).

Pure CPU, no simulator import. This module JUDGES a finished episode and gives the env its v-next
runtime cap (runtime_deadline_s / episode_cap_s).

  direct-run time  t_d = L / U_top(vessel)
  standard time        = k_std  x t_d + dwell     (k_std 1.5; fortress 3.6)
  extreme time         = k_ext  x t_d + dwell     (k_ext looked up per suite x dose, max over
                                                   the stacked components; hashed data file)
  on time  = success and t <= standard;  late = success and standard < t <= extreme;
  anything else (including a success after the extreme) is a failure.
  time score = 1 inside standard, else standard / t, 0 on failure.

Owner decision 2026-11-26 (deadline uncap, RESULT_deadline_uncap_128_20261126): the extreme time is NOT
capped at the frozen admitted deadline any more (the interim option 甲 is removed). Under the v-next
referee the env runs every episode to max(frozen deadline, first control tick at or after the extreme
time) (runtime_deadline_s); the env cfg's episode cap is max(the plan's longest frozen deadline, the
largest extreme time the k table allows on that route budget) (episode_cap_s). judge() records
``extreme_cap_applied = False`` (and ``extreme_capped = False``, the older name) plus
``extreme_exceeds_frozen_deadline``. ``cap_at_frozen_deadline=True`` keeps the old option-甲 lines; it is
used ONLY by the A11 trainer pieces when the referee is v1 (that env still ends at the frozen deadline,
ppo_vnext_a11.episode_lines), so a v1 run stays byte-identical.

Route length L follows rescore_a03.py (todo A02 step 2 note): L = (frozen deadline - dwell) / 2
(the admitted witness-route equivalent length, the deadline being 2 L / 1.0 m/s + dwell);
when the episode has no frozen deadline (fortress) L = the route geodesic length.
path_hazard (fix 2026-11-26, RESULT_path_hazard_route_length_20261126): the same frozen-deadline rule as
path_following. A03 used ``out_ref_s`` (= conditions.runtime.perception.outage_reference_duration_s = the layout's
L_nom, the time-equivalent length of the D4 witness route AROUND the pillars, journal_layouts_v2.py:918-921), which
equals frozen deadline / 2 to 0.0083 m (A03_independent 2.1); the k table was fitted with it. There is NO route
geodesic fallback for path_hazard: the geodesic is the bare 4 x 16 s polyline, 1.3-37 m shorter than L_nom.
path_hazard runs the deadline uncap too since RESULT_path_hazard_uncap_a11_20261126 (its env reset takes
JournalEnvMixin.journal_runtime_deadline_s like the other families), so RUNTIME_CAP_FROZEN_TASKS is empty now: its
runtime / episode cap follow runtime_deadline_s / episode_cap_s. This referee route (the witness-route length L_nom)
is NOT the A11 PPO progress route of path_hazard (spec 11: the 45-degree trapezoid detour around each designated
blocker, tasks/path_hazard/a11_path_hazard.py); the two are kept separate by design (the referee times stay the ones
the k table was fitted on; the progress route only shapes the training reward).

The legacy referee ("v1") is the default everywhere; nothing here runs unless a cfg sets
``referee_version = "vnext"``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Iterable, Mapping

REFEREE_VERSIONS = ("v1", "vnext")
REFEREE_VNEXT_ID = "referee-vnext-1"
KEXT_TABLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "referee_vnext_kext_v1.json")
KEXT_TABLE_SHA256 = "d696b50e82aa3324b0ec62ccde16e33e27d5c232416cf58ce6b25943c180cf36"

# top speeds (m/s) as used by rescore_a03.py (U_TOP); vessel keys normalised by vessel_key()
U_TOP_MPS = {"blueboat": 3.000326502719915, "wamv": 2.2589523496083515}
DWELL_S = {"station_keeping": 80.0, "docking": 5.0, "harbour_mission": 5.0}
CONTROL_DT_S = 1.0 / 60.0          # = journal_cfg_v2.CONTROL_DT_S (the contract twins' tick; checked by a test)
SK_SETTLE_S = 20.0
SK_HOLD_S = 60.0

_SHORTHAND = {"actuator": ("actuator.cap", "actuator.gain", "actuator.lag", "actuator.resistance"),
              "perception": ("perception.noise", "perception.bias", "perception.latency", "perception.dropout")}
_ALIASES = {"waves.A": "waves", "waves.B": "waves"}


REFEREE_ENV = "USVBENCH_REFEREE"


def selected_referee(cfg=None):
    """The referee of this run: cfg.referee_version if set, else $USVBENCH_REFEREE, else "v1" (validated)."""
    value = getattr(cfg, "referee_version", None) if cfg is not None else None
    if not value:
        value = os.environ.get(REFEREE_ENV, "").strip() or "v1"
    return check_version(str(value))


def check_version(version):
    if version not in REFEREE_VERSIONS:
        raise ValueError("referee_version must be one of %r, got %r" % (REFEREE_VERSIONS, version))
    return version


def vessel_key(name):
    text = str(name or "").lower().replace("-", "").replace("_", "")
    if "wamv" in text:
        return "wamv"
    if "blueboat" in text or text in ("bb",):
        return "blueboat"
    raise ValueError("unknown vessel %r for the referee top-speed table" % (name,))


def task_key(name):
    text = str(name or "").lower()
    return "harbour_mission" if text in ("harbor_mission", "harbour_mission") else text


def load_table(path=KEXT_TABLE_FILE, expected_sha256=None):
    """Load the k table; refuses a file whose sha256 differs from the pinned one."""
    with open(path, "rb") as handle:
        raw = handle.read()
    digest = hashlib.sha256(raw).hexdigest()
    pinned = KEXT_TABLE_SHA256 if expected_sha256 is None else expected_sha256
    if digest != pinned:
        raise ValueError("referee k table %s has sha256 %s, pinned %s" % (path, digest, pinned))
    table = json.loads(raw.decode("utf-8"))
    table["_sha256"] = digest
    return table


def level_components(levels: Mapping[str, int]) -> list:
    """Condition stamp ``levels`` {key: dose} -> sorted [(axis, dose)] with dose >= 1.

    Shorthands (actuator, perception) expand to their four primary axes; waves.A / waves.B
    count as waves. An axis with no table column (e.g. perception.bundle) is kept and makes
    k_extreme() refuse, never silently ignored."""
    out = {}
    for key, dose in dict(levels or {}).items():
        dose = int(dose)
        if dose <= 0:
            continue
        for axis in _SHORTHAND.get(key, (key,)):
            axis = _ALIASES.get(axis, axis)
            out[axis] = max(dose, out.get(axis, 0))
    return sorted(out.items())


def k_standard(task, table):
    return float(table["k_standard_fortress"] if task_key(task) == "fortress" else table["k_standard"])


def k_extreme(components: Iterable, *, task, table, combinations: Iterable[str] = ()):
    """Max over the stacked components (rule 1.1); a named, separately measured combination
    entry (e.g. allsuites) also enters the max. Calm (no component) -> the calm value.
    Fortress: its own (temporary) calm column enters the max."""
    columns = table["k_extreme"]
    values = [float(columns["calm"]["0"])]
    sources = ["calm"]
    for axis, dose in components:
        if axis not in columns:
            raise ValueError("no referee k_extreme column for condition axis %r" % (axis,))
        if str(int(dose)) not in columns[axis]:
            raise ValueError("no referee k_extreme value for %s D%d" % (axis, int(dose)))
        values.append(float(columns[axis][str(int(dose))]))
        sources.append("%s_D%d" % (axis, int(dose)))
    named = table.get("k_extreme_named_combinations", {})
    for name in combinations or ():
        short = str(name).split(".")[-1]
        if short in named:
            values.append(float(named[short]))
            sources.append("combination:" + short)
    if task_key(task) == "fortress":
        values.append(float(table["k_extreme_fortress_calm"]))
        sources.append("fortress_temporary")
    best = max(values)
    return best, sources[values.index(best)]


NO_GEODESIC_FALLBACK = ("path_hazard",)      # L_nom (witness around the pillars) > the polyline geodesic
# tasks whose env keeps the frozen deadline under v-next (no uncap wired). Empty since 2026-11-26
# (RESULT_path_hazard_uncap_a11_20261126: path_hazard was the last one; its env now takes the runtime cap).
RUNTIME_CAP_FROZEN_TASKS = ()


def route_length(*, task, frozen_deadline_s=None, route_geodesic_m=None):
    """(L metres, source) per the rescore_a03.py convention (path_hazard: frozen deadline only, module docstring)."""
    task = task_key(task)
    dwell = DWELL_S.get(task, 0.0)
    if frozen_deadline_s is not None and math.isfinite(float(frozen_deadline_s)):
        return (float(frozen_deadline_s) - dwell) / 2.0, "frozen_deadline"
    if task in NO_GEODESIC_FALLBACK:
        return None, "missing"
    if route_geodesic_m is not None and math.isfinite(float(route_geodesic_m)):
        return float(route_geodesic_m), "route_geodesic"
    return None, "missing"


EXTREME_CAP_RULE = "not applied: the episode runs to the extreme time (owner decision 2026-11-26)"


class RefereeInputError(ValueError):
    """A finished episode the referee cannot judge from its inputs (e.g. a success with no readable time).

    Fix 2026-11-26 (RESULT_realsea_normal_day_20261126 item 1): judge() used to call such an episode a failure
    silently (every hazard_nav PID success of the RSN cells, 640/640); it now refuses."""


def _finite_time(value):
    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def judge(*, task, vessel, route_length_m, k_std, k_ext, frozen_deadline_s, success, time_to_success_s,
          episode_elapsed_s=None, cap_at_frozen_deadline=False):
    """Per-episode v-next verdict (all times in seconds from reset).

    ``success`` / ``time_to_success_s`` are the episode's clean success under the task's own
    success rule (for station keeping: the v-next 1.2 rule, settled at a + 80 s).
    ``cap_at_frozen_deadline`` (default False, owner decision 2026-11-26): True only for the A11 trainer
    pieces under the v1 referee (module docstring); the referee itself never caps.
    A success without a finite ``time_to_success_s`` raises RefereeInputError (never judged a failure)."""
    if bool(success) and not _finite_time(time_to_success_s):
        raise RefereeInputError("referee v-next: a successful episode with no finite time to success (%r); the "
                                "caller read the wrong field" % (time_to_success_s,))
    task = task_key(task)
    dwell = DWELL_S.get(task, 0.0)
    out = dict(referee_version=REFEREE_VNEXT_ID, direct_run_time_s=None, standard_time_s=None,
               extreme_time_s=None, extreme_time_table_s=None, extreme_capped=None,
               actual_time_s=None, on_time=None, late=None, success_vnext=None, time_score=None,
               time_ratio_k=None, k_standard=float(k_std), k_extreme=float(k_ext))
    if not cap_at_frozen_deadline:
        # deadline uncap: recorded fields (the cap is not applied; whether the table extreme passes the frozen deadline)
        frozen = (float(frozen_deadline_s) if frozen_deadline_s is not None and math.isfinite(float(frozen_deadline_s))
                  else None)
        out.update(extreme_cap_applied=False, extreme_cap_rule=EXTREME_CAP_RULE, frozen_deadline_s=frozen,
                   extreme_exceeds_frozen_deadline=None)
    end = time_to_success_s if success else episode_elapsed_s
    out["actual_time_s"] = None if end is None or not math.isfinite(float(end)) else float(end)
    if route_length_m is None or not math.isfinite(float(route_length_m)) or float(route_length_m) <= 0.0:
        return out
    t_d = float(route_length_m) / U_TOP_MPS[vessel_key(vessel)]
    standard = k_std * t_d + dwell
    extreme_table = k_ext * t_d + dwell
    extreme = extreme_table
    capped = False
    exceeds = (frozen_deadline_s is not None and math.isfinite(float(frozen_deadline_s))
               and extreme_table > float(frozen_deadline_s))
    if cap_at_frozen_deadline and exceeds:
        extreme, capped = float(frozen_deadline_s), True
    out.update(direct_run_time_s=t_d, standard_time_s=standard, extreme_time_s=extreme,
               extreme_time_table_s=extreme_table, extreme_capped=capped)
    if not cap_at_frozen_deadline:
        out["extreme_exceeds_frozen_deadline"] = bool(exceeds)
    if bool(success):                   # a finite time is guaranteed by the check at the top
        t = float(time_to_success_s)
        out["time_ratio_k"] = (t - dwell) / t_d
        on_time = t <= standard + 1.0e-9
        late = (not on_time) and t <= extreme + 1.0e-9
        out.update(on_time=on_time, late=late, success_vnext=on_time or late,
                   time_score=1.0 if on_time else (standard / t if late else 0.0))
    else:
        out.update(on_time=False, late=False, success_vnext=False, time_score=0.0)
    return out


# ------------------------------------------------------------------ runtime cap (owner decision 2026-11-26)
# D01 (总待办_USVBench_20261125 D01: "重跑时极限时间先用 1.1 的临时表再乘 1.2 的余量（因为表要用这批数据重算）"): the
# episode runs to RUNTIME_MARGIN x the extreme time, so an episode slightly over the (interim) extreme time is observed
# as "late beyond extreme" instead of being cut exactly at the limit; E01 refits the table on those times. The verdict
# is unchanged: judge() still fails every success after the extreme time (never after the runtime cap). Referee v-next
# only (journal_env_mixin.journal_runtime_deadline_s returns the frozen deadline under v1, untouched). An episode with
# a live intruder keeps the frozen-deadline rule: the D7 adapter still refuses a clock past its frozen encounter
# deadline (adapters.TaskAdapter.update); no re-admission, no bypass.
RUNTIME_MARGIN = 1.2
RUNTIME_MARGIN_RULE = ("runtime cap = max(frozen deadline, first control tick >= %.1f x extreme time); verdict still "
                       "fails beyond the extreme time (todo D01, 2026-11-27)" % RUNTIME_MARGIN)


def tick_ceil_s(time_s, control_dt_s):
    """The first control tick at or after ``time_s`` (the contract twins need a sample exactly at their deadline)."""
    ticks = int(math.ceil(float(time_s) / float(control_dt_s) - 1.0e-9))
    return ticks * float(control_dt_s)


def episode_components(levels=None, combinations=(), mixture=None, env_id=None, episode=None):
    """([(axis, dose)], [combination names]) of one episode, the same inputs the certificate hook reads:
    a training mixture's ONE component at its training dose when a mixture is attached (as
    ppo_vnext_a11.components_for), else the resolved stack's levels {key: dose} (all stacked) and its
    combination preset names."""
    if mixture is not None:
        name = mixture.component(int(env_id), int(episode))
        if name == "calm":
            return [], []
        return level_components({name: int(mixture.component_level(int(env_id), int(episode)))}), []
    return level_components(dict(levels or {})), [str(c) for c in (combinations or ())]


def runtime_deadline_s(*, task, vessel, frozen_deadline_s, components, combinations=(), table, control_dt_s):
    """The v-next runtime cap of one episode and its record.

    cap = max(frozen deadline, first control tick at or after RUNTIME_MARGIN x the extreme time); no cap is ever applied
    to the extreme time (the record's extreme_time_s is the table extreme = the verdict's line). A task whose env does
    not run the uncap (RUNTIME_CAP_FROZEN_TASKS, empty now) would keep its frozen deadline (the record says so)."""
    frozen = float(frozen_deadline_s)
    task = task_key(task)
    record = {"rule": "max(frozen deadline, first control tick >= %.1f x extreme time); extreme not capped "
                      "(owner decision 2026-11-26; margin todo D01)" % RUNTIME_MARGIN,
              "frozen_deadline_s": frozen, "extreme_time_s": None, "runtime_cap_s": frozen,
              "extended": False, "k_extreme": None, "k_extreme_source": None,
              "runtime_margin": RUNTIME_MARGIN, "runtime_margin_time_s": None}
    length, source = route_length(task=task, frozen_deadline_s=frozen)
    record["route_length_source"] = source
    if task in RUNTIME_CAP_FROZEN_TASKS:
        record["rule"] = "frozen deadline: the %s env does not run the v-next uncap" % task
        return frozen, record
    if length is None or not length > 0.0:
        return frozen, record
    k_ext, k_src = k_extreme(components, task=task, table=table, combinations=combinations)
    extreme = k_ext * (length / U_TOP_MPS[vessel_key(vessel)]) + DWELL_S.get(task, 0.0)
    observed = RUNTIME_MARGIN * extreme
    cap = max(frozen, tick_ceil_s(observed, control_dt_s))
    record.update(extreme_time_s=extreme, runtime_cap_s=cap, extended=cap > frozen + 1.0e-9,
                  k_extreme=k_ext, k_extreme_source=k_src, runtime_margin_time_s=observed)
    return cap, record


def k_extreme_max(task, table):
    """The largest extreme multiple the task can get from the table (every column value, the named combinations,
    and the fortress column for fortress) -- the same set as ppo_vnext_a11.k_extreme_max."""
    values = [float(v) for column in table["k_extreme"].values() for v in column.values()]
    values += [float(v) for v in table.get("k_extreme_named_combinations", {}).values()]
    if task_key(task) == "fortress":
        values.append(float(table["k_extreme_fortress_calm"]))
    return max(values)


def episode_cap_s(*, task, vessel, max_deadline_s, table, control_dt_s):
    """The env cfg's episode cap under v-next: max(the plan's longest frozen deadline, the first control tick at or
    after RUNTIME_MARGIN x the largest extreme time the table allows on that longest route budget).
    RUNTIME_CAP_FROZEN_TASKS (empty now): unchanged."""
    frozen = float(max_deadline_s)
    task = task_key(task)
    length, _ = route_length(task=task, frozen_deadline_s=frozen)
    if task in RUNTIME_CAP_FROZEN_TASKS or length is None or not length > 0.0:
        return frozen
    extreme = k_extreme_max(task, table) * (length / U_TOP_MPS[vessel_key(vessel)]) + DWELL_S.get(task, 0.0)
    return max(frozen, tick_ceil_s(RUNTIME_MARGIN * extreme, control_dt_s))


__all__ = ["REFEREE_VERSIONS", "REFEREE_VNEXT_ID", "KEXT_TABLE_FILE", "KEXT_TABLE_SHA256", "U_TOP_MPS",
           "DWELL_S", "SK_SETTLE_S", "SK_HOLD_S", "check_version", "vessel_key", "task_key", "load_table",
           "level_components", "k_standard", "k_extreme", "route_length", "judge", "EXTREME_CAP_RULE",
           "RefereeInputError", "NO_GEODESIC_FALLBACK", "RUNTIME_CAP_FROZEN_TASKS",
           "tick_ceil_s", "episode_components", "runtime_deadline_s", "k_extreme_max", "episode_cap_s",
           "RUNTIME_MARGIN", "RUNTIME_MARGIN_RULE"]
