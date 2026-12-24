"""train_mix_d2 GPU smoke checker (GPT r2 / r3 / r4): reads the evidence that ``train_journal_ppo.py
--mix-d2-evidence`` wrote (scripts/mix_d2_evidence.py) and prints PASS / FAIL per item. Exit 0 only if every item
passes.

    python -B scripts/check_mix_d2_smoke.py --task <task> --expect-tree <code_tree_sha256>
        --deadline-rule {a11_tiers5,runtime_cap} <OUT_DIR or file> [...]

``--expect-tree`` is the code-tree digest intended for signing (the ``code_tree_sha256`` of the smoke runs'
preflight.json / training record); every input must have been written by that tree (GPT r4 item 2).
Give all run directories of ONE task (e.g. the training smoke and the park / seek probes). Every item is evidenced
INSIDE one file (a release and its episode end are matched in the same file, by run id, env, episode, family and
dose; GPT r3 item 3); an item passes when some file evidences it and no file contradicts it. Items:
  E0 integrity     every file: one header first, schema SCHEMA, one run id on every line and different from the other
                   files', code_tree_sha256 = --expect-tree, vessel blueboat_v2, SA rule = hazard_rule =
                   state_anchored_v4 (GPT r4 item 2), mode d1_d2, the task asked for, the task's hazard families
                   declared (path_following, iceberg, forced_crossing: dynamic AND appearing), no episode or release
                   recorded twice;
  E1 spawn_d2      >= 1 wave-following spawn on the D2 sea, and >= 1 of them DISCRIMINATING (|filtered elevation|
                   >= SPAWN_DISCRIMINATE_M, so a spawn PhysX never received would be told apart from it); each: every
                   reading finite; the realised Hs (from the row's own wave components) within HS_REL_TOL of the D2
                   preset; written - calm height = the footprint-filtered elevation the recorder sampled itself
                   (SPAWN_FILTER_TOL_M); GPT r5: the root-link height read from PhysX (physx_source one of
                   PHYSX_SOURCES: root_physx_view.get_transforms for a RigidObject's RigidBodyView, the boat;
                   root_physx_view.get_root_transforms for an Articulation's ArticulationView; RUN20261210-01)
                   after the physics steps of the first control step (1 <= ticks <= physics steps per control step)
                   within SPAWN_STEP_TOL_M of the written height moved on at the written vertical speed for those
                   ticks; hull clearance (that PhysX height moved back by the same, minus the calm height, minus the
                   sampled point elevation) within max(CLEARANCE_MIN_M, CLEARANCE_HS_FRACTION x realised Hs);
  E2 health_d2     >= 1 complete early window (HEALTH window, first control steps; it includes the last step's
                   termination) of a D2-wave episode; every D2 window: finite readings, no non_finite_state /
                   capsize, max |heave deviation from the wave-following equilibrium| <= HEAVE_DEV_LIMIT_M, max tilt
                   <= TILT_LIMIT_DEG;
  E3 timeout_d2    (referee vnext) per class: the PROBE files (park; seek optional; header meta.probe = its driver)
                   carry >= 1 calm, >= 1 D1 and >= 1 D2 episode ending by timeout at ITS OWN DEADLINE, and NO timeout in
                   any file is off its own deadline, mislabelled or non-finite. RUN20261210-02 finding A: the deadline
                   is the one the real training uses, --deadline-rule (expected_deadline): a11_tiers5 (the D02
                   path_following trainings: A11 rw_terminal tiers5, tasks/_shared/a11_family.py reset_rows) = the first
                   control tick at or after the episode's extreme time; runtime_cap = the v-next runtime cap max(frozen
                   deadline, first tick >= RUNTIME_MARGIN x extreme time). GPT r8 item 1: the extreme time is derived
                   HERE, independently of the env's lookup: k from the pinned k table (KEXT_TABLE_SHA256, read from the
                   tree) at the episode's own class (component, dose; calm the calm column), L = (frozen deadline -
                   dwell) / 2, U_top and dwell pinned here (U_TOP_MPS, DWELL_S); the runtime-cap record, A11's lines
                   (tiers5) and the twin must all equal it, and the record's cap must equal the cap formula. Iceberg
                   mix_d2 (schema /7): with A11 route_starts on (header switch) an episode may start part-way along
                   the route with the clock set forward; the twin's deadline and the elapsed time then count from the
                   start, deadline = first tick >= extreme - the recorded clock offset (clock_offset: finite, >= 0, on
                   the tick grid, <= CLOCK_FACTOR_MAX x T_direct; exactly 0 without route starts). Every class
                   (calm, D1, D2) is checked against its own label and deadline, |elapsed - deadline| <= one control
                   period; the header's A11 state and referee inputs (table shas, U_top, dwell, margin) must be the
                   pinned ones. A path_following episode the recorder marks line_short (the line rule
                   USVBENCH_PATH_LINE_RULE=line90_2m: every gate passed, < 90 % of the way on the line -> a
                   TIMEOUT-coded failure at that tick, tasks/path_following/journal_path_following.py _finish) is no
                   deadline timeout: 0 < elapsed <= its deadline + 1e-6 (GPT r8 item 2: no one-period tolerance) and not
                   counted as a class's deadline end; line_short on another task fails E3. GPT r8 notes, coordinator
                   decision (a) of 2026-12-10: park / seek ends alone never pass E3; the TRAINING file (header
                   meta.probe null; the PPO wrapper ran) must carry >= 1 TIMEOUT-coded end (line_short ends count; each
                   passes its rule above; a deadline-driven training timeout is NOT required: training episodes end by
                   success / collision / line_short long before their 55-67 s tiers5 deadlines, so no budget can
                   guarantee one) and, under a11_tiers5, its ppo_fix.json (same folder) the A11 trainer parts: StepHold
                   moved >= 1 TIMEOUT row to terminated, the tiers5 terminal guard saw the same number of extreme-time
                   rows with 0 mismatches and the time-limit bootstrap off, no episode started and ended inside one
                   hold, the hold = the header's decision rate, the A11 summary consistent, and both counts = the
                   TIMEOUT ends in the training evidence; under runtime_cap its ppo_fix.json must not run tiers5;
  E4 release_<fam> per required / declared SA hazard family (missing declarations FAIL, never drop the item): >= 1
                   live release at dose 2 whose placement nominal TTC (dynamic) / headway (appearing) equals the value
                   recomputed from core (ratio_2 x basis), ratio = core's level-2 ratio, a visible sample handed to
                   the family publisher at the release step, and, in THE SAME file and episode (env, episode), a
                   finished episode whose channel (family, dose 2) released and stayed live: the bridge tracked >= 1
                   interval after the release (swept_intervals, GPT r4 item 1; an episode ending on the release tick
                   has 0) with a finite minimum gap, and a dynamic mover was re-published on >= 1 LATER tick and
                   moved between its first and last publication (the later update); an appearing cylinder is handed
                   over once by design (sa_hazard/bridge.py _consume).
                   Tree 39 new tasks (MAIN_TABLE_HAZARD_EXCLUSIONS): scatter / path_hazard require both families,
                   moving_basin appearing only, fortress / station_keeping none; an excluded family's releases (any
                   dose) fail E4 excluded_<fam>; a task with no family gets E4 release_none (no release at all).
                   Station keeping (E3): its in-circle starts carry a clock offset 0 or in SK_OFFSET_RANGE (off the tick
                   grid); A11's deadline moves back by it and the twin runs the first tick at or after (deadline - S).
The limits are smoke limits (catch spawn bugs and blow-ups), stated in the output; they are not benchmark values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

FILE_NAME = "mix_d2_evidence.jsonl"
SCHEMA = "usvbench.mix_d2_evidence/7"     # /5 (RUN20261210-02): header a11, episode line_short + deadline;
#                                           /6 (GPT r8): header referee_inputs, A11 lines route_length_m;
#                                           /7 (iceberg mix_d2): deadline clock_offset_s + route_starts
# iceberg mix_d2: the largest clock factor of an A11 route start (= tasks/hazard_nav/a11_route.py CLOCK_FACTOR[1])
CLOCK_FACTOR_MAX = 1.4
# RUN20261210-02 finding A: what ends an episode by time in the run under check (--deadline-rule, required)
DEADLINE_RULES = {"a11_tiers5": "A11 rw_terminal tiers5: the first control tick at or after the episode's extreme "
                                "time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)",
                  "runtime_cap": "no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x "
                                 "extreme time)"}
PHYSX_SOURCE = "root_physx_view.get_root_transforms"   # articulation (physx ArticulationView)
PHYSX_SOURCE_RIGID = "root_physx_view.get_transforms"    # single rigid body (physx RigidBodyView), RUN20261210-01 fix
PHYSX_SOURCES = (PHYSX_SOURCE, PHYSX_SOURCE_RIGID)
PROBE_DRIVERS = ("park", "seek")          # = mix_d2_evidence.PROBE_DRIVERS: the files that give the per-class ends
# GPT r9 item 1: the campaign's A11 rates, pinned (not read from the run): 10 Hz decisions, 60 Hz control, a StepHold of
# 6 ticks (the control trainings 42L2-44L2: --a11-decision-hz 10; ppo_vnext_a11.py block hold_ticks / control_hz)
CAMPAIGN_DECISION_HZ = 10
CAMPAIGN_CONTROL_HZ = 60
CAMPAIGN_HOLD_TICKS = 6
LINE_RULE_TASK = "path_following"         # the only task whose referee has the line rule (line_short), RUN20261210-02
# GPT r8 item 1: the checker's OWN reference for the extreme time (not the env's lookup). The table is read from the
# tree the checker runs in and must have the pinned sha256 (= tasks/_shared/journal_referee_vnext.py KEXT_TABLE_SHA256,
# the table the env and A11 load); U_top / dwell / margin = journal_referee_vnext.U_TOP_MPS["blueboat"] / DWELL_S
# (none of the smoke tasks has a dwell) / RUNTIME_MARGIN, pinned here (the pack build checks both copies agree)
KEXT_TABLE_PATH = Path(__file__).resolve().parents[1] / "tasks" / "_shared" / "referee_vnext_kext_v1.json"
KEXT_TABLE_SHA256 = "d696b50e82aa3324b0ec62ccde16e33e27d5c232416cf58ce6b25943c180cf36"
U_TOP_MPS = {"blueboat_v2": 3.000326502719915}
# WAM-V conversion (2026-12-21): a run with the A11 switch kext_table wamv takes EVERY A11 line from the WAM-V table
# (tasks/_shared/referee_kext_wamv_v2.json, pinned here as in ppo_vnext_a11.KEXT_WAMV_TABLE_SHA256); the env's referee
# (runtime cap, kext_table_sha256) stays on v1. Wired for the scatter task and for vessel names starting "wamv" only;
# U_top = journal_referee_vnext.U_TOP_MPS["wamv"], pinned here.
KEXT_WAMV_TABLE_PATH = Path(__file__).resolve().parents[1] / "tasks" / "_shared" / "referee_kext_wamv_v2.json"
KEXT_WAMV_TABLE_SHA256 = "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5"
U_TOP_WAMV_MPS = 2.2589523496083515
KEXT_A11_TABLES = {"v1": (KEXT_TABLE_PATH, KEXT_TABLE_SHA256),
                   "wamv": (KEXT_WAMV_TABLE_PATH, KEXT_WAMV_TABLE_SHA256)}
KEXT_A11_TASKS = {"v1": None, "wamv": ("scatter",)}
WAMV_VESSEL_PREFIX = "wamv"
DWELL_S = {"path_following": 0.0, "iceberg": 0.0, "forced_crossing": 0.0,
           # new tasks (tree 39, RUN20261211-1x smokes): = journal_referee_vnext.DWELL_S (station keeping 80 s, the
           # others none); test_check_mix_d2_smoke pins this table to the referee's
           "scatter": 0.0, "fortress": 0.0, "path_hazard": 0.0, "moving_basin": 0.0, "station_keeping": 80.0}
RUNTIME_MARGIN = 1.2
SHORTHAND_AXES = ("actuator", "perception")          # a shorthand component stacks every <name>.* column (max)
WAVE_ALIASES = ("waves.A", "waves.B")                 # the waves column
EXPECT_VESSEL = "blueboat_v2"              # what --vessel blueboat runs as (the header's cfg.vehicle)
EXPECT_SA_RULE = "state_anchored_v4"
# the train_mix_d2 smoke tasks and their SA hazard families (sa_hazard/core.py DYNAMIC_TASKS / APPEARING_TASKS both
# contain all three); required whatever the evidence header declares, so empty declarations cannot drop E4
REQUIRED_FAMILIES = {"path_following": ("appearing", "dynamic"), "iceberg": ("appearing", "dynamic"),
                     "forced_crossing": ("appearing", "dynamic"),
                     # new tasks (tree 39): the training mix follows MAIN_TABLE_HAZARD_EXCLUSIONS
                     # (tasks/_shared/conditions/journal_config.py, 00_shared rule 4): scatter / path_hazard mix both,
                     # moving water appearing only, fortress / station keeping neither
                     "scatter": ("appearing", "dynamic"), "path_hazard": ("appearing", "dynamic"),
                     "moving_basin": ("appearing",), "fortress": (), "station_keeping": ()}
# new tasks (tree 39): families the training mix must NOT contain (same exclusion table): any release of one, at any
# dose, fails E4 excluded_<fam>; such a family is never checked as a release_<fam> item even when the env declares its
# channel; a task with no required family gets E4 release_none, which passes only with no release at all
EXCLUDED_FAMILIES = {"moving_basin": ("dynamic",), "fortress": ("appearing", "dynamic"),
                     "station_keeping": ("appearing", "dynamic")}
# station keeping in-circle starts (tasks/station_keeping/a11_station_keeping.py draw_starts / reset_rows, 史进 12-10
# item 27): clock offset S = 0 (formal / just entered) or SK_GRACE_S + U[20, 50] s (already holding), NOT on the tick
# grid; A11's own deadline moves back by S and the twin gets the first control tick at or after (deadline - S - TOL)
SK_TASK = "station_keeping"
SK_OFFSET_RANGE = (40.0, 70.0)
SK_TOL = 1.0e-9
# GPT r5: |z_physx - (z_written + vz_written x t)| <= SPAWN_STEP_TOL_M, t = physics ticks x physics dt (one control
# period, 1/60 s): the constant-velocity prediction misses only the acceleration term a t^2 / 2, and 0.01 m allows a
# mean vertical acceleration of 72 m/s^2 (~7 g) over that period, far above a hull spawned on its wave-following
# equilibrium; it is 1/3 of SPAWN_DISCRIMINATE_M, so a height PhysX never received (the calm height) fails it
SPAWN_STEP_TOL_M = 0.01
SPAWN_DISCRIMINATE_M = 0.03
SPAWN_FILTER_TOL_M = 1e-4
CLEARANCE_MIN_M = 0.05
CLEARANCE_HS_FRACTION = 0.5
HS_REL_TOL = 0.25
HEAVE_DEV_LIMIT_M = 0.5
TILT_LIMIT_DEG = 35.0
BAD_WINDOW_ENDS = ("non_finite_state", "capsize")
REL_TOL = 1e-9


def load(paths):
    files = []
    for p in paths:
        p = Path(p)
        f = p / FILE_NAME if p.is_dir() else p
        lines = [json.loads(line) for line in f.read_text(encoding="ascii").splitlines() if line.strip()]
        if not lines or lines[0].get("kind") != "header":
            raise SystemExit("%s: no evidence header" % f)
        files.append((f, lines))
    return files


def fin(*values):
    """Every value a real finite number (not a bool, not a 'nan' / 'inf' string, not None)."""
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)


def tree_digest(value):
    """A code-tree digest: 64 lowercase hex characters."""
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _integrity(f, lines, task, required, seen_runs, expect_tree):
    head, problems = lines[0], []
    run = head.get("run")
    if head.get("schema") != SCHEMA:
        problems.append("schema %r" % head.get("schema"))
    if not isinstance(run, str) or not run:
        problems.append("no run id")
    elif run in seen_runs:
        problems.append("run id also in %s" % seen_runs[run])
    else:
        seen_runs[run] = f.name if hasattr(f, "name") else str(f)
    if any(x.get("kind") == "header" for x in lines[1:]):
        problems.append("more than one header")
    if any(x.get("run") != run for x in lines):
        problems.append("lines of another run")
    if head.get("mode") != "d1_d2" or head.get("task") != task:
        problems.append("header mode %r / task %r" % (head.get("mode"), head.get("task")))
    # GPT r4 item 2: the campaign's configuration, not just self-consistency
    if head.get("sa_rule") != EXPECT_SA_RULE or head.get("hazard_rule") != EXPECT_SA_RULE:
        problems.append("SA rule %r / hazard rule %r, need %s" % (head.get("sa_rule"), head.get("hazard_rule"),
                                                                 EXPECT_SA_RULE))
    if a11_kext_name(head) == "wamv":            # WAM-V conversion: a wamv* vessel, only with kext_table wamv
        if not str(head.get("vessel")).startswith(WAMV_VESSEL_PREFIX):
            problems.append("vessel %r, kext_table wamv needs a %s* vessel" % (head.get("vessel"), WAMV_VESSEL_PREFIX))
    elif head.get("vessel") != EXPECT_VESSEL:
        problems.append("vessel %r, need %s" % (head.get("vessel"), EXPECT_VESSEL))
    if head.get("code_tree_sha256") != expect_tree:
        problems.append("code tree %r, expected %s" % (head.get("code_tree_sha256"), expect_tree))
    declared = {c[0] for c in head.get("sa_channels") or ()}
    if not set(required) <= declared:
        problems.append("hazard families declared %s, required %s" % (sorted(declared), list(required)))
    episodes = [(x.get("env"), x.get("episode")) for x in lines if x.get("kind") == "episode"]
    releases = [(x.get("env"), x.get("episode"), x.get("family")) for x in lines if x.get("kind") == "release"]
    if len(set(episodes)) != len(episodes) or len(set(releases)) != len(releases) \
            or any(e is None for key in episodes + releases for e in key):
        problems.append("an episode or release recorded twice or without its episode")
    return problems


def _spawn_ok(x, hs2, physics_dt, ticks_per_control):
    keys = ("z_calm_m", "z_written_m", "vz_written_mps", "z_physx_m", "eta_point_m", "eta_filtered_m",
            "hs_realised_m", "hs_preset_m")
    if not fin(*(x.get(k) for k in keys)) or not fin(hs2, physics_dt) or x.get("physx_source") not in PHYSX_SOURCES:
        return False
    ticks = x.get("physx_ticks")
    if not (isinstance(ticks, int) and not isinstance(ticks, bool) and 1 <= ticks <= ticks_per_control):
        return False
    hs = x["hs_realised_m"]
    moved = x["vz_written_mps"] * ticks * physics_dt               # the written vertical speed over those ticks
    clearance = (x["z_physx_m"] - moved - x["z_calm_m"]) - x["eta_point_m"]
    return (x["hs_preset_m"] == hs2 and hs > 0 and abs(hs - hs2) <= HS_REL_TOL * hs2
            and abs((x["z_written_m"] - x["z_calm_m"]) - x["eta_filtered_m"]) <= SPAWN_FILTER_TOL_M
            and abs(x["z_physx_m"] - (x["z_written_m"] + moved)) <= SPAWN_STEP_TOL_M
            and abs(clearance) <= max(CLEARANCE_MIN_M, CLEARANCE_HS_FRACTION * hs))


def _window_ok(x):
    return (x.get("finite") is True and fin(x.get("max_heave_dev_m"), x.get("max_tilt_deg"), x.get("max_abs_vz_mps"))
            and x.get("termination_in_window") not in BAD_WINDOW_ENDS
            and x["max_heave_dev_m"] <= HEAVE_DEV_LIMIT_M and x["max_tilt_deg"] <= TILT_LIMIT_DEG)


def _count(ch, key):
    value = ch.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _live_after(fam, ch):
    # GPT r4 item 1: min_gap_m is already set AT the release (sa_hazard/bridge.py:550); only an interval the bridge
    # tracked after the release (swept_intervals, counted from the release tick on, bridge.py:226-233) shows it live
    tracked = _count(ch, "swept_intervals") >= 1 and _count(ch, "published_ticks") >= 1 and fin(ch.get("min_gap_m"))
    if fam == "dynamic":
        return (tracked and _count(ch, "published_after_release_ticks") >= 1
                and fin(ch.get("travel_m")) and ch["travel_m"] > 0)
    return tracked


def _a11_header_ok(a11, rule):
    """The header's A11 state runs ``rule``: a11_tiers5 needs A11 with tiers5, uncapped (referee v-next) and the
    referee lines; runtime_cap needs no tiers5 (no A11, or A11 without rw_terminal tiers5)."""
    if rule == "a11_tiers5":
        return (isinstance(a11, dict) and a11.get("tiers5") is True and a11.get("uncapped") is True
                and a11.get("has_lines") is True and (a11.get("switches") or {}).get("rw_terminal") == "tiers5")
    return a11 is None or (isinstance(a11, dict) and a11.get("tiers5") is False)


def tick_ceil(time_s, control_dt):
    """The first control tick at or after ``time_s`` (journal_referee_vnext.tick_ceil_s,
    ppo_vnext_a11.extreme_deadline)."""
    return math.ceil(time_s / control_dt - 1.0e-9) * control_dt


def _pinned_table(path, pinned):
    """(table, sha256, None) of the k table at ``path`` with the ``pinned`` sha256, or (None, None, why)."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        return None, None, "k table %s unreadable (%s)" % (path, exc)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != pinned:
        return None, None, "k table %s has sha256 %s, pinned %s" % (path, digest, pinned)
    return json.loads(raw.decode("utf-8")), digest, None


def a11_kext_name(head):
    """The run's A11 k table name from the header's A11 switches (kext_table; absent = v1)."""
    a11 = head.get("a11") if isinstance(head, dict) else None
    switches = (a11.get("switches") or {}) if isinstance(a11, dict) else {}
    return switches.get("kext_table", "v1")


def _u_top(vessel, a11_kext):
    """The pinned U_top of ``vessel`` under the run's A11 table, or None: the BlueBoat as before; a vessel named
    wamv* only with kext_table wamv (and kext_table wamv only on such a vessel)."""
    is_wamv = isinstance(vessel, str) and vessel.startswith(WAMV_VESSEL_PREFIX)
    if a11_kext == "wamv":
        return U_TOP_WAMV_MPS if is_wamv else None
    return None if is_wamv else U_TOP_MPS.get(vessel)


def reference(task, vessel, path=KEXT_TABLE_PATH, a11_kext="v1"):
    """(ref, None) = the checker's own inputs for the extreme time of ``task`` / ``vessel`` (GPT r8 item 1), or
    (None, why): the k table read from ``path`` with the pinned sha256, U_top, dwell and the runtime margin.
    ``a11_kext`` (WAM-V conversion 12-21): the table of the A11 lines (a11_columns): v1 = the referee's own; wamv =
    the pinned WAM-V table, for KEXT_A11_TASKS["wamv"] and a wamv* vessel only."""
    if a11_kext not in KEXT_A11_TABLES:
        return None, "A11 kext_table %r is not one of %s" % (a11_kext, sorted(KEXT_A11_TABLES))
    if task not in DWELL_S or _u_top(vessel, a11_kext) is None:
        return None, "no pinned referee inputs for task %r / vessel %r (A11 kext_table %s)" % (task, vessel, a11_kext)
    if KEXT_A11_TASKS[a11_kext] is not None and task not in KEXT_A11_TASKS[a11_kext]:
        return None, "A11 kext_table %s is wired for %s only (got %r)" % (a11_kext, KEXT_A11_TASKS[a11_kext], task)
    table, digest, why = _pinned_table(path, KEXT_TABLE_SHA256)
    if why is not None:
        return None, why
    if a11_kext == "v1":
        a11_table, a11_digest = table, digest
    else:
        a11_table, a11_digest, why = _pinned_table(*KEXT_A11_TABLES[a11_kext])
        if why is not None:
            return None, why
    return {"columns": table["k_extreme"], "u_top": _u_top(vessel, a11_kext),
            "dwell": DWELL_S[task], "margin": RUNTIME_MARGIN, "table_sha256": digest,
            "a11_kext": a11_kext, "a11_columns": a11_table["k_extreme"], "a11_table_sha256": a11_digest}, None


def class_k(columns, component, level):
    """(k_extreme, source, None) of ONE class from the pinned table, or (None, None, why): calm -> the calm column;
    else the max over the calm column and the component's column(s) at ``level`` (a shorthand stacks its axes),
    the source the first maximum (calm first, then the columns in sorted order: journal_referee_vnext.k_extreme)."""
    calm = float(columns["calm"]["0"])
    if level == 0:
        return calm, "calm", None
    if component in columns:
        cols = [component]
    elif component in WAVE_ALIASES:
        cols = ["waves"]
    elif component in SHORTHAND_AXES:
        cols = sorted(c for c in columns if c.startswith(component + "."))
    else:
        return None, None, "no k column for component %r" % (component,)
    values, sources = [calm], ["calm"]
    for c in cols:
        cell = columns[c].get(str(int(level)))
        if cell is None:
            return None, None, "no k cell %s D%d" % (c, level)
        values.append(float(cell))
        sources.append("%s_D%d" % (c, int(level)))
    best = max(values)
    return best, sources[values.index(best)], None


def _close(a, b, rel=1e-9):
    return fin(a, b) and abs(a - b) <= rel * max(1.0, abs(b))


def expected_deadline(x, rule, control_dt, ref, route_starts=False, task=None):
    """(deadline_s, None) of a finished episode under ``rule``, or (None, why). RUN20261210-02 finding A, GPT r8 item 1.

    The extreme time is derived from ``ref`` (reference(): the pinned k table, U_top, dwell, margin) and the episode's
    own class and frozen deadline: k = class_k(component, level), L = (frozen - dwell) / 2, extreme = k L / U_top +
    dwell, runtime cap = max(frozen, tick_ceil(margin x extreme)). The runtime-cap record must be labelled with the
    class and carry exactly that k, source, extreme and cap. runtime_cap: the deadline is that cap. a11_tiers5: the
    first control tick at or after that extreme (ppo_vnext_a11.extreme_deadline, uncapped under referee v-next); A11's
    lines must carry the same frozen deadline, L, k, source and extreme, and A11 must have applied that deadline. Both
    rules: the referee twin's own deadline of the episode is that deadline minus the episode's clock offset
    (clock_offset: 0 unless A11 route_starts started the episode part-way along the route); the returned deadline,
    counted from the episode's start, is the one its elapsed time is compared with."""
    cap, dl = x.get("runtime_cap") or {}, x.get("deadline") or {}
    level, comp = x.get("level"), x.get("component")
    if not (isinstance(level, int) and not isinstance(level, bool) and level in (0, 1, 2)):
        return None, "level %r" % (level,)
    label = [] if level == 0 else ["%s_D%d" % (comp, level)]
    if cap.get("components") != label or (level == 0) != (comp == "calm"):
        return None, "runtime cap record labelled %r, episode %s level %s" % (cap.get("components"), comp, level)
    if dl.get("rule") != rule:
        return None, "the recorder names deadline rule %r" % (dl.get("rule"),)
    if not fin(control_dt) or control_dt <= 0:
        return None, "control period %r" % (control_dt,)
    if ref is None:
        return None, "no independent referee reference"
    k, src, why = class_k(ref["columns"], comp, level)
    if why is not None:
        return None, why
    frozen = cap.get("frozen_deadline_s")
    if not fin(frozen) or frozen <= ref["dwell"]:
        return None, "frozen deadline %r" % (frozen,)
    length = (frozen - ref["dwell"]) / 2.0
    extreme = k * length / ref["u_top"] + ref["dwell"]
    cap_s = max(frozen, tick_ceil(ref["margin"] * extreme, control_dt))
    if not (_close(cap.get("k_extreme"), k, 1e-12) and cap.get("k_extreme_source") == src
            and _close(cap.get("extreme_time_s"), extreme)):
        return None, "runtime-cap record extreme %r (k %r, %r) != the pinned table's %r (k %r, %r) for %s D%d" % (
            cap.get("extreme_time_s"), cap.get("k_extreme"), cap.get("k_extreme_source"), extreme, k, src, comp, level)
    if not (fin(cap.get("runtime_cap_s")) and abs(cap["runtime_cap_s"] - cap_s) <= 1e-6):
        return None, "runtime cap %r != max(frozen %r, first tick >= %.1f x extreme) %r" % (
            cap.get("runtime_cap_s"), frozen, ref["margin"], cap_s)
    if rule == "runtime_cap":
        limit = cap_s
    else:
        if ref.get("a11_columns") is not None:   # WAM-V conversion: the A11 lines' own table (wamv or v1)
            k, src, why = class_k(ref["a11_columns"], comp, level)
            if why is not None:
                return None, why
            extreme = k * length / ref["u_top"] + ref["dwell"]
        a = dl.get("a11_lines") or {}
        keys = ("extreme_time_s", "episode_deadline_s", "a11_deadline_s", "k_extreme", "frozen_deadline_s",
                "route_length_m")
        if not fin(*(a.get(k) for k in keys)):
            return None, "A11 lines %s not finite" % ({k: a.get(k) for k in keys},)
        if a.get("extreme_uncapped") is not True:
            return None, "A11 extreme capped at the frozen deadline (not referee v-next)"
        if not (_close(a["frozen_deadline_s"], frozen, 1e-12) and _close(a["route_length_m"], length)
                and _close(a["k_extreme"], k, 1e-12) and a.get("k_source") == src
                and _close(a["extreme_time_s"], extreme)):
            return None, ("A11 lines (frozen %r, L %r, k %r, %r, extreme %r) != the pinned table's "
                          "(%r, %r, %r, %r, %r)") % (a["frozen_deadline_s"], a["route_length_m"], a["k_extreme"],
                                                     a.get("k_source"), a["extreme_time_s"], frozen, length, k, src,
                                                     extreme)
        limit = tick_ceil(extreme, control_dt)
        if task == SK_TASK:                          # station keeping: A11's own deadline moves back by the offset
            sk_offset, why = sk_clock_offset(dl, route_starts, limit)
            if why is not None:
                return None, why
            if abs(a["episode_deadline_s"] - limit) > 1e-6 or abs(a["a11_deadline_s"] - (limit - sk_offset)) > 1e-6:
                return None, "A11 applied %r / %r, first tick after the extreme %r, clock offset %r" % (
                    a["episode_deadline_s"], a["a11_deadline_s"], limit, sk_offset)
            # a11_station_keeping.reset_rows: the twin's deadline is the first control tick at/after (deadline - S)
            limit = math.ceil((limit - sk_offset - SK_TOL) / control_dt) * control_dt
            twin = dl.get("twin_deadline_s")
            if not (fin(twin) and abs(twin - limit) <= 1e-6):
                return None, "the referee twin ran deadline %r, expected %r (clock offset %r)" % (twin, limit,
                                                                                                 sk_offset)
            return limit, None
        if abs(a["episode_deadline_s"] - limit) > 1e-6 or abs(a["a11_deadline_s"] - limit) > 1e-6:
            return None, "A11 applied %r / %r, first tick after the extreme %r" % (
                a["episode_deadline_s"], a["a11_deadline_s"], limit)
    offset, why = clock_offset(dl, rule, route_starts, control_dt, length, ref, limit)
    if why is not None:
        return None, why
    limit = limit - offset                           # the clock started at offset: the twin counts from the start
    twin = dl.get("twin_deadline_s")                 # every family's twin has a deadline row (TWIN_ATTRS): required
    if not (fin(twin) and abs(twin - limit) <= 1e-6):
        return None, "the referee twin ran deadline %r, expected %r (clock offset %r)" % (twin, limit, offset)
    return limit, None


def clock_offset(dl, rule, route_starts, control_dt, length, ref, limit):
    """(offset_s, None) of a finished episode, or (None, why). Iceberg mix_d2 (schema /7): A11 route_starts
    (tasks/hazard_nav/a11_hazard_nav.py route_reset) starts an episode part-way along the formal route with the clock
    set forward by offset = done share x T_direct x factor (factor in a11_route.CLOCK_FACTOR, at most
    CLOCK_FACTOR_MAX), rounded to the control tick, and hands the twin (extreme deadline - offset); A11's own lines stay
    unshifted. The recorder's offset must be finite, >= 0, on the control-tick grid, at most CLOCK_FACTOR_MAX x
    T_direct (+ half a tick of rounding; T_direct = L / U_top from the pinned inputs) and below the deadline; without
    route starts (header A11 switch route_starts off, or the runtime_cap rule) it must be exactly 0."""
    offset = dl.get("clock_offset_s")
    if rule == "runtime_cap" and not route_starts and offset is None and dl.get("route_starts") is None:
        return 0.0, None                             # no A11 in the env (header a11 null): no clock offset
    if dl.get("route_starts") is not bool(route_starts):
        return None, "the recorder says route_starts %r, the header's A11 switch %r" % (dl.get("route_starts"),
                                                                                      bool(route_starts))
    if not fin(offset):
        return None, "clock offset %r" % (offset,)
    if not route_starts or rule != "a11_tiers5":
        return (0.0, None) if offset == 0.0 else (None, "clock offset %r without A11 route starts" % (offset,))
    ticks = offset / control_dt
    bound = CLOCK_FACTOR_MAX * length / ref["u_top"] + 0.5 * control_dt
    if offset < 0.0 or abs(ticks - round(ticks)) > 1e-6 or offset > bound + 1e-9 or offset >= limit:
        return None, "clock offset %r not in [0, min(%r, deadline %r)) on the %r s tick grid" % (
            offset, bound, limit, control_dt)
    return offset, None


def sk_clock_offset(dl, route_starts, limit):
    """(offset_s, None) of a station-keeping episode under a11_tiers5, or (None, why): the recorder's route_starts must
    be the header's switch; without route starts the offset is exactly 0; with them it is 0 (formal start or just
    entered) or in SK_OFFSET_RANGE (already holding: SK_GRACE_S 20 + U[20, 50] s, any real value) and below the
    deadline (a11_station_keeping.draw_starts / reset_rows)."""
    offset = dl.get("clock_offset_s")
    if dl.get("route_starts") is not bool(route_starts):
        return None, "the recorder says route_starts %r, the header's A11 switch %r" % (dl.get("route_starts"),
                                                                                      bool(route_starts))
    if not fin(offset):
        return None, "clock offset %r" % (offset,)
    if not route_starts:
        return (0.0, None) if offset == 0.0 else (None, "clock offset %r without A11 route starts" % (offset,))
    lo, hi = SK_OFFSET_RANGE
    if not (offset == 0.0 or lo - 1e-9 <= offset <= hi + 1e-9) or offset >= limit:
        return None, "station-keeping clock offset %r not 0 or in [%r, %r] below the deadline %r" % (offset, lo, hi,
                                                                                                    limit)
    return float(offset), None


def _referee_inputs_ok(head, task, rule):
    """The header's referee inputs (what the env and A11 loaded) are the pinned ones (GPT r8 item 1)."""
    ri = head.get("referee_inputs")
    if not isinstance(ri, dict):
        return False
    name = a11_kext_name(head)                   # WAM-V conversion: A11's table is the run's kext_table
    if name not in KEXT_A11_TABLES:
        return False
    ok = (ri.get("kext_table_sha256") == KEXT_TABLE_SHA256 and ri.get("u_top_mps") == _u_top(head.get("vessel"), name)
          and ri.get("dwell_s") == DWELL_S.get(task) and ri.get("runtime_margin") == RUNTIME_MARGIN)
    return ok and (rule != "a11_tiers5" or ri.get("a11_kext_table_sha256") == KEXT_A11_TABLES[name][1])


def _route_starts(head):
    """The header's A11 switch route_starts is on (iceberg mix_d2: the control runs carry it)."""
    a11 = head.get("a11")
    return isinstance(a11, dict) and (a11.get("switches") or {}).get("route_starts") == "on"


def _is_train(head):
    """The training-smoke file: the trainer wrote meta.probe = null (a park / seek probe writes its driver)."""
    meta = head.get("meta")
    return isinstance(meta, dict) and "probe" in meta and meta["probe"] is None


def _probe_driver(head):
    """The probe driver of a park / seek probe file (header meta.probe = {"driver": ...}), else None."""
    meta = head.get("meta")
    probe = meta.get("probe") if isinstance(meta, dict) else None
    driver = probe.get("driver") if isinstance(probe, dict) else None
    return driver if driver in PROBE_DRIVERS else None


def _nat(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def train_wiring(f, head, rule, n_timeouts):
    """(problems, numbers) of the PPO-side evidence next to a training evidence file (GPT r8 notes): its ppo_fix.json
    (train_journal_ppo.py writes it into the same output folder). a11_tiers5: fix['a11_vnext'] (scripts/
    ppo_vnext_a11.py Installed.summary) must show StepHold's TIMEOUT -> terminated moves (StepHold.summary
    timeouts_moved_to_terminated) = the tiers5 terminal guard's extreme-time rows (TerminalGuard.summary
    extreme_time_end_rows) = the TIMEOUT ends in the evidence (>= 1), 0 guard mismatches, the time-limit bootstrap off,
    no episode started and ended inside one hold, the summary consistent. GPT r9 item 1: the rates are the campaign's
    pinned ones, not the run's: header a11 decision_hz = CAMPAIGN_DECISION_HZ and control period = 1 /
    CAMPAIGN_CONTROL_HZ; sidecar block decision_hz / hold_ticks / control_hz and StepHold hold_ticks = the same
    (CAMPAIGN_HOLD_TICKS); a header and sidecar that agree on another rate fail. runtime_cap: the run must not be a
    tiers5 run."""
    path = Path(f).parent / "ppo_fix.json"
    try:
        fix = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return ["no readable %s (%s)" % (path.name, type(exc).__name__)], {}
    a = fix.get("a11_vnext") if isinstance(fix, dict) else None
    block = (a.get("block") or {}) if isinstance(a, dict) else {}
    terminal = (block.get("switches") or {}).get("rw_terminal")
    if rule == "runtime_cap":
        return (["ppo_fix.json runs rw_terminal tiers5"] if terminal == "tiers5" else []), {}
    if not isinstance(a, dict):
        return ["ppo_fix.json has no a11_vnext summary"], {}
    step, guard = a.get("step") or {}, a.get("terminal_guard") or {}
    moved, rows = _nat(step.get("timeouts_moved_to_terminated")), _nat(guard.get("extreme_time_end_rows"))
    numbers = {"timeouts_moved_to_terminated": moved, "guard_extreme_time_rows": rows,
               "guard_mismatches": guard.get("mismatches"), "evidence_timeouts": n_timeouts,
               "hold_ticks": step.get("hold_ticks")}
    problems = []
    if a.get("consistent") is not True or a.get("problems"):
        problems.append("A11 summary not consistent: %s" % (a.get("problems"),))
    if terminal != "tiers5":
        problems.append("A11 block rw_terminal %r" % (terminal,))
    # GPT r9 item 1: pinned campaign rates; the run's own header / sidecar values are checked against them
    head_a11 = head.get("a11") or {}
    rates = {"header decision_hz": ((head_a11.get("switches") or {}).get("decision_hz"), CAMPAIGN_DECISION_HZ),
             "header control_dt_s": (head.get("control_dt_s"), 1.0 / CAMPAIGN_CONTROL_HZ),
             "header a11 control_dt_s": (head_a11.get("control_dt_s", 1.0 / CAMPAIGN_CONTROL_HZ),
                                         1.0 / CAMPAIGN_CONTROL_HZ),
             "sidecar block decision_hz": ((block.get("switches") or {}).get("decision_hz"), CAMPAIGN_DECISION_HZ),
             "sidecar block hold_ticks": (block.get("hold_ticks"), CAMPAIGN_HOLD_TICKS),
             "sidecar block control_hz": (block.get("control_hz"), CAMPAIGN_CONTROL_HZ),
             "StepHold hold_ticks": (step.get("hold_ticks"), CAMPAIGN_HOLD_TICKS)}
    off_rate = {name: got for name, (got, want) in rates.items()
                if isinstance(got, bool) or not fin(got) or abs(float(got) - want) > 1e-9}
    if off_rate:
        problems.append("not the campaign's rates (decision %d Hz, control %d Hz, hold %d ticks): %s"
                        % (CAMPAIGN_DECISION_HZ, CAMPAIGN_CONTROL_HZ, CAMPAIGN_HOLD_TICKS, off_rate))
    if _nat(step.get("episodes_started_and_ended_inside_one_hold")) != 0:
        problems.append("episodes started and ended inside one hold: %r"
                        % (step.get("episodes_started_and_ended_inside_one_hold"),))
    if _nat(guard.get("mismatches")) != 0 or guard.get("bootstrap_installed") is not False \
            or guard.get("flag_after_install") is not False:
        problems.append("tiers5 terminal guard mismatches %r, bootstrap installed %r / on %r" % (
            guard.get("mismatches"), guard.get("bootstrap_installed"), guard.get("flag_after_install")))
    if moved is None or rows is None or moved < 1 or not moved == rows == n_timeouts:
        problems.append("TIMEOUT -> terminated: StepHold moved %r, guard extreme-time rows %r, evidence TIMEOUT "
                        "ends %r (need equal, >= 1)" % (moved, rows, n_timeouts))
    return problems, numbers


def check(files, task, expect_tree, deadline_rule):
    if not tree_digest(expect_tree):
        raise SystemExit("--expect-tree must be a 64-hex code-tree digest (got %r)" % (expect_tree,))
    if deadline_rule not in DEADLINE_RULES:
        raise SystemExit("--deadline-rule must be one of %s (got %r)" % (sorted(DEADLINE_RULES), deadline_rule))
    results = []

    def item(name, ok, detail):
        results.append((name, bool(ok), detail))

    required = REQUIRED_FAMILIES.get(task, ())
    seen_runs, bad_files = {}, []
    for f, lines in files:
        problems = _integrity(f, lines, task, required, seen_runs, expect_tree)
        if problems:
            bad_files.append("%s: %s" % (Path(f).name, "; ".join(problems)))
    item("E0 integrity", not bad_files, "files %d; problems %s" % (len(files), bad_files))

    spawns, spawn_bad, windows, win_bad, timeouts_d2, off_cap, n_timeouts, miss = [], [], [], [], [], [], 0, []
    line_short = []
    train = []                                     # GPT r8 notes: per training file (deadline-driven, line_short, all)
    probe_ends = {}                                # decision (a): level -> deadline ends in park / seek files
    refs = {}
    for f, lines in files:
        head = lines[0]
        hs2 = (head.get("hs_m") or {}).get("2")
        control_dt, physics_dt = head.get("control_dt_s"), head.get("physics_dt_s")
        per_control = round(control_dt / physics_dt) if fin(control_dt, physics_dt) and physics_dt > 0 else 0
        key = (task, head.get("vessel"), a11_kext_name(head))
        if key not in refs:
            refs[key] = reference(key[0], key[1], a11_kext=key[2])
        ref = refs[key][0]
        tally = {"file": f, "head": head, "deadline": 0, "deadline_d2": 0, "line_short": 0, "timeouts": 0}
        if _is_train(head):
            train.append(tally)
        probe = _probe_driver(head)
        for x in lines[1:]:
            kind = x.get("kind")
            if kind == "spawn" and x.get("waves_level") == 2:
                spawns.append(x)
                if not _spawn_ok(x, hs2, physics_dt, per_control):
                    spawn_bad.append(x)
                else:
                    miss.append(abs(x["z_physx_m"] - x["z_written_m"]
                                    - x["vz_written_mps"] * x["physx_ticks"] * physics_dt))
            elif kind == "health" and x.get("waves_level") == 2:
                windows.append(x)
                if not _window_ok(x):
                    win_bad.append(x)
            elif kind == "episode" and x.get("termination") == "timeout":
                n_timeouts += 1
                tally["timeouts"] += 1
                limit, why = expected_deadline(x, deadline_rule, control_dt, ref,
                                               route_starts=_route_starts(head), task=task)
                why = why if ref is not None else refs[key][1]
                timed = limit is not None and fin(x.get("elapsed_s"))
                if x.get("line_short") is True:     # RUN20261210-02: the path line rule's TIMEOUT-coded failure
                    line_short.append(x)
                    # GPT r8 item 2: strictly inside the episode, never after its deadline (no one-period tolerance)
                    if task != LINE_RULE_TASK or not (timed and 0.0 < x["elapsed_s"] <= limit + 1e-6):
                        off_cap.append((x, limit, why or "line_short not in (0, deadline] or on another task"))
                    else:
                        tally["line_short"] += 1
                    continue                        # only path_following has it, and never after the deadline
                if not timed or abs(x["elapsed_s"] - limit) > control_dt + 1e-6:
                    off_cap.append((x, limit, why or "not at its own deadline"))
                else:
                    tally["deadline"] += 1
                    if x.get("level") == 2:         # expected_deadline checked the label <component>_D2
                        tally["deadline_d2"] += 1
                    if probe is not None:           # decision (a): the per-class ends come from the probes
                        probe_ends.setdefault(x["level"], []).append((x, limit, probe))
                        if x.get("level") == 2:
                            timeouts_d2.append((x, limit))
    eta = [abs(x["eta_filtered_m"]) for x in spawns if fin(x.get("eta_filtered_m"))]
    telling = [e for e in eta if e >= SPAWN_DISCRIMINATE_M]
    item("E1 spawn_d2", spawns and telling and not spawn_bad,
         "D2 spawns %d (|eta_f| >= %.2f m: %d), bad %d; max |eta_f| %s m; max |PhysX - predicted| %s m; realised Hs "
         "%s; tolerances: PhysX step %.3f m, filtered %.0e m, clearance max(%.2f m, %.1f x Hs), Hs +-%d %%"
         % (len(spawns), SPAWN_DISCRIMINATE_M, len(telling), len(spawn_bad), max(eta) if eta else None,
            max(miss) if miss else None,
            sorted({round(x["hs_realised_m"], 4) for x in spawns if fin(x.get("hs_realised_m"))})[:6],
            SPAWN_STEP_TOL_M, SPAWN_FILTER_TOL_M, CLEARANCE_MIN_M, CLEARANCE_HS_FRACTION, HS_REL_TOL * 100))
    complete = [x for x in windows if x not in win_bad and isinstance(x.get("steps"), int)
                and x["steps"] >= x.get("window_steps", math.inf)]
    item("E2 health_d2", complete and not win_bad,
         "D2 wave windows %d (complete good %d), bad %d; max heave dev %s m (limit %.2f), max tilt %s deg (limit %.0f)"
         % (len(windows), len(complete), len(win_bad),
            max((x["max_heave_dev_m"] for x in windows if fin(x.get("max_heave_dev_m"))), default=None),
            HEAVE_DEV_LIMIT_M, max((x["max_tilt_deg"] for x in windows if fin(x.get("max_tilt_deg"))), default=None),
            TILT_LIMIT_DEG))
    a11_bad = [Path(f).name for f, lines in files if not _a11_header_ok(lines[0].get("a11"), deadline_rule)]
    ref_bad = [Path(f).name for f, lines in files if not _referee_inputs_ok(lines[0], task, deadline_rule)]
    no_ref = sorted({why for r, why in refs.values() if r is None})
    if not all(lines[0].get("referee") == "vnext" for _, lines in files):
        item("E3 timeout_d2", False, "referee is not vnext in every file (run with USVBENCH_REFEREE=vnext)")
    elif a11_bad:
        item("E3 timeout_d2", False, "deadline rule %s, but the header's A11 state does not run it in %s (%s)"
             % (deadline_rule, a11_bad, DEADLINE_RULES[deadline_rule]))
    elif no_ref or ref_bad:
        item("E3 timeout_d2", False, "the checker's referee reference: %s; files whose referee inputs (k table "
             "sha256s, U_top, dwell, margin) are not the pinned ones (%s, %s, %s, %s): %s"
             % (no_ref or "ok", KEXT_TABLE_SHA256[:12], U_TOP_MPS, DWELL_S.get(task), RUNTIME_MARGIN, ref_bad))
    else:
        sample = None if not timeouts_d2 else {"component": timeouts_d2[0][0]["component"],
                                               "elapsed_s": timeouts_d2[0][0]["elapsed_s"],
                                               "deadline_s": timeouts_d2[0][1]}
        off = [dict({k: x.get(k) for k in ("env", "episode", "component", "level", "elapsed_s", "line_short")},
                    deadline_s=limit, why=why) for x, limit, why in off_cap[:3]]
        line_ok = sum(not any(x is y for y, _, _ in off_cap) for x in line_short)
        # GPT r8 notes / decision (a): the TRAINING file evidences the PPO-side TIMEOUT -> terminated conversion on
        # >= 1 TIMEOUT-coded end (line_short counts); the per-class deadlines come from the probes
        train_bad, train_numbers = [], []
        for t in train:
            problems, numbers = train_wiring(t["file"], t["head"], deadline_rule, t["timeouts"])
            if t["timeouts"] < 1:
                problems = ["no TIMEOUT-coded end in the training file"] + problems
            train_numbers.append(dict(numbers, timeouts=t["timeouts"], deadline_driven=t["deadline"],
                                      deadline_driven_d2=t["deadline_d2"], line_short=t["line_short"]))
            if problems:
                train_bad.append("%s: %s" % (Path(t["file"]).name, "; ".join(problems)))
        if not train:
            train_bad.append("no training-smoke file (header meta.probe null): park / seek ends alone do not count")
        per_class = {level: len(probe_ends.get(level, ())) for level in (0, 1, 2)}
        missing = [("calm", "D1", "D2")[level] for level, n in per_class.items() if n < 1]
        item("E3 timeout_d2", not missing and not off_cap and not train_bad,
             "deadline rule %s (%s); timeouts %d (path line rule, in (0, deadline]: %d), off their own deadline / "
             "mislabelled / non-finite %d; probe (park / seek) ends at their own deadline by class calm / D1 / D2 "
             "%s (missing %s); training files %d %s, problems %s; D2 e.g. %s; off e.g. %s"
             % (deadline_rule, DEADLINE_RULES[deadline_rule], n_timeouts, line_ok, len(off_cap),
                [per_class[0], per_class[1], per_class[2]], missing, len(train), train_numbers, train_bad, sample,
                off))

    excluded = tuple(EXCLUDED_FAMILIES.get(task, ()))
    families = sorted((set(required) | {c[0] for _, lines in files for c in lines[0].get("sa_channels") or ()})
                      - set(excluded))
    for fam in excluded:                               # new tasks: an excluded family is never released
        bad = [{k: x.get(k) for k in ("env", "episode", "dose", "component")} for _, lines in files for x in lines
               if x.get("kind") == "release" and x.get("family") == fam]
        item("E4 excluded_%s" % fam, not bad, "releases of the excluded family %d (must be 0); e.g. %s"
             % (len(bad), bad[:3]))
    if task in REQUIRED_FAMILIES and not REQUIRED_FAMILIES[task]:
        rel = [{k: x.get(k) for k in ("env", "episode", "family", "dose")} for _, lines in files for x in lines
               if x.get("kind") == "release"]
        item("E4 release_none", not rel, "task %r mixes no SA hazard family: releases %d (must be 0); e.g. %s"
             % (task, len(rel), rel[:3]))
        families = []
    elif not families:
        item("E4 release", False, "no SA hazard family required or declared for task %r" % task)
    for fam in families:
        n_rel, n_good, matched, sample = 0, 0, [], None
        for _, lines in files:
            head = lines[0]
            ratios = head.get("ttc_ratios" if fam == "dynamic" else "headway_ratios") or [None, None, None]
            ratio = ratios[2] if len(ratios) > 2 else None
            ends = {(x.get("env"), x.get("episode")): x for x in lines if x.get("kind") == "episode"}
            for x in lines:
                if x.get("kind") != "release" or x.get("family") != fam or x.get("dose") != 2:
                    continue
                n_rel += 1
                if not (x.get("sa_mode") == "live" and x.get("publisher") is True
                        and x.get("published_at_release") is True and isinstance(x.get("release_tick"), int)
                        and fin(x.get("nominal_s"), x.get("expected_nominal_s"), x.get("ratio"), ratio)
                        and abs(x["nominal_s"] - x["expected_nominal_s"]) <= REL_TOL * max(1.0, x["expected_nominal_s"])
                        and abs(x["ratio"] - ratio) <= REL_TOL):
                    continue
                n_good += 1
                end = ends.get((x["env"], x["episode"]))
                channels = [] if end is None else [c for c in end.get("sa_channels") or ()
                                                   if c.get("family") == fam and c.get("dose") == 2
                                                   and c.get("released") is True]
                if channels and _live_after(fam, channels[0]):
                    matched.append(x)
                    sample = sample or {k: x[k] for k in ("nominal_s", "expected_nominal_s", "ratio", "release_mode",
                                                          "component", "env", "episode")}
        item("E4 release_%s" % fam, matched,
             "dose-2 releases %d, nominal = ratio_2 x basis and handed to the publisher %d, same-episode end with "
             "the obstacle live after the release (%s) %d; e.g. %s"
             % (n_rel, n_good, "tracked >= 1 interval after the release, re-published on a later tick and moved"
                if fam == "dynamic" else "tracked >= 1 interval after the release", len(matched), sample))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--expect-tree", required=True, metavar="SHA256",
                        help="code_tree_sha256 every input must have been written by (GPT r4 item 2)")
    parser.add_argument("--deadline-rule", required=True, choices=sorted(DEADLINE_RULES),
                        help="what ends an episode by time in these runs: the rule of the real training they stand "
                             "for (RUN20261210-02 finding A)")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args(argv)
    results = check(load(args.paths), args.task, args.expect_tree, args.deadline_rule)
    for name, ok, detail in results:
        print("%s %s: %s" % ("PASS" if ok else "FAIL", name, detail))
    ok = all(r[1] for r in results)
    print("OVERALL %s (%s, tree %s)" % ("PASS" if ok else "FAIL", args.task, args.expect_tree))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
