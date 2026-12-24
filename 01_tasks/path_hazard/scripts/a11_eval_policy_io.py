"""A11 stage 2: the evaluation side of the A11 policy input / output switches (todo A11, B05 blocker of
RESULT_ppo_reward_impl_stage1_20261126 section 5 item 1).

A policy trained with ``--a11-obs-clock on`` takes 44 observation numbers (42 + the two clocks of spec 8) and one
trained with ``--a11-decision-hz 10`` commands once per 0.1 s, the command held for 6 control ticks (spec 7). The
frozen evaluator (scripts/eval_v6_frozen.py) knows neither. This module is the ONE place both are reproduced for an
evaluation, used by scripts/a11_eval_launch.py (the evaluator itself is run unchanged):

  configure_cfg(cfg, io)  before gymnasium.make: cfg.obs_clock = 'on' (the env builds its A11 state exactly as in
                          training, tasks/hazard_nav/a11_hazard_nav.py, with rw_terminal OLD: the episode still runs to
                          the frozen deadline and the reward / records are the old ones, only the observation gains the
                          two clocks), cfg.decision_hz = 10 (recorded; the env does not act on it) and the stamp
                          cfg.a11_eval_policy_io. The cfg object is the one the evaluator hands to cert_v3, so the stamp
                          and both switch values are in the certificate (header.resolved_config). A cfg carrying any
                          other A11 switch (rw_terminal tiers5, gamma_rule, rw_scale) is refused: an evaluation runs the
                          old episode end (stage-1 question 11).
  install(base, io)       after gymnasium.make, before the evaluator's skrl wrapper: the env's A11 state is checked
                          (clock on, same switches), the policy observation space is patched 42 -> 44 with the SAME
                          function the trainer uses (ppo_memory_g77s22.patch_spaces, via scripts/ppo_vnext_a11
                          Installed in training), and with a hold > 1 the DecisionHold below replaces base.step.
  DecisionHold            the env-side twin of the trainer's StepHold (scripts/ppo_vnext_a11.py): the evaluator still
                          steps the env once per control tick (so every certificate field that counts ticks - episode
                          time, path length, controller timing per tick - keeps its meaning) and still queries the
                          policy every tick, but the env applies the policy's command only on decision ticks 0, 6, 12,
                          ... of the run (the trainer's macro-step grid: both start at the first step after the
                          initial reset) and holds it for the next 5 ticks; a row whose episode ends inside the hold
                          gets the zero command for the rest of the hold (exactly StepHold's rule: those ticks belong to
                          the row's next episode). The 5 discarded policy outputs per hold have no side effect (eval
                          mode: the state normaliser is not updated, the action is the mean action).
  check_certificate(...)  the selection-side check (scripts/ppo_checkpoint_eval.py, B05 pack): a certificate of an A11
                          policy-IO run counts only with the matching stamp and its sidecar in status 'closed'.
With io = old (obs_clock off, 60 Hz) nothing is changed or installed (pass-through).

v6 (2026-12-01, taskbook B2): obs_dock_motion (docking; + [surge / U_top, sway / U_top, yaw rate / r_max] of the
own-state estimate AFTER the clock: base 44 + clock 2 + 3 = 49) is an evaluation input like obs_sk_timer (cfg switch,
stamp, sidecar, training-run check RUN_IO_KEYS: a run trained with it and an evaluation without it, or the reverse, is
refused). The docking training-only switches rw_dock_hold, dock_curriculum and dock_danger_by_stage are refused in an
evaluation (TRAINING_ONLY_SWITCHES).

v4 (2026-11-27, todo A11 eval side for every family; R/RESULT_eval_clock_all_families_20261127.md): the five families
that are not hazard_nav (path_following 43, station_keeping 42, docking 44 under reward versions 2/3, path_hazard 46,
harbour 49 base numbers) are evaluated with the clock too. The observation width follows the TRAINER's rule
(scripts/ppo_vnext_a11.Installed): base width = the env's own policy observation space before any patch (read with the
trainer's observation_width), + the A11 numbers (clock 2, station-keeping timer 1, obs_frames (frames - 1) x 36); the
patch is ppo_memory_g77s22.patch_spaces(..., before=<base width>), the trainer's call. hazard_nav keeps its fixed 42
(the trainer's preflight value; a different env width is refused). obs_sk_timer is an evaluation input now (it was
refused here before v4). read_training_run(run_dir): the run's preflight 'a11' switches, its training record and the
ppo_fix.json observation width (each hash-chained to the record) - the launcher refuses any difference between those
and what it builds, and checkpoint_input_widths reads the checkpoint's own input tensors (state normaliser, first
layers) so a checkpoint of another width is refused before the evaluator loads it.
Pure Python; torch / gymnasium only through the objects passed in (or imported when needed).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

VERSION = "a11-eval-policy-io-v8"          # v8 (2026-12-15, task 11 on the 02377f2 line; = the dock reward v2b v8): + kext_table v1 | bing
#                                            (path hazard: the exam's clock and the certificate verdict on the run's table); v7 (2026-12-07): + obs_line (path following, + 3 last); v6 (2026-12-01, taskbook B2): + obs_dock_motion (docking, + 3 after the
#                                            clock); rw_dock_hold / dock_curriculum / dock_danger_by_stage refused in an
#                                            evaluation (TRAINING_ONLY_SWITCHES); v2 (stage 3): + obs_speed_norm / obs_yawrate_norm (observation divisors)
#                                            v3: + obs_frames (spec 8, moving basin; the env builds the frames)
#                                            v4: every family (base width from the env, the trainer's rule),
#                                                + obs_sk_timer, training-run / checkpoint-width checks
#                                            v5 (2026-11-27, A11 v8): + obs_frames_reproject (interp_fill default;
#                                                the per-vessel frame offsets are built by the env and recorded in the
#                                                sidecar's env summary)
SCHEMA = "usvbench.a11_eval_policy_io/1"
SIDECAR_SCHEMA = "usvbench.a11_eval_sidecar/1"
SIDECAR_SUFFIX = ".a11_eval.json"
STAMP_FIELD = "a11_eval_policy_io"
MODULE_PATH = Path(__file__).resolve()
SCRIPTS = MODULE_PATH.parent
CONTROL_HZ = 60                   # = tasks/_shared/ppo_vnext_a11.CONTROL_HZ (test_a11_vnext_stage2 checks)
BASE_DIM = 42                     # = ppo_memory_g77s22.BASE_DIM (hazard_nav journal observation; the trainer's fixed
#                                   hazard_nav base, scripts/ppo_vnext_a11.block 'obs_base')
CLOCK_DIM = 2                     # = ppo_vnext_a11.CLOCK_DIM
SK_TIMER_DIM = 1                  # = scripts/ppo_vnext_a11.block (1 if obs_sk_timer on)
OBS_CLOCK = ("off", "on")
OBS_SK_TIMER = ("off", "on")      # = ppo_vnext_a11.SWITCHES obs_sk_timer (first = old)
DECISION_HZ = (60, 10)
# stage 3: the observation divisors (= ppo_vnext_a11.SWITCHES obs_speed_norm / obs_yawrate_norm; first = old)
OBS_NORMS = {"obs_speed_norm": ("fixed2", "vessel_top"), "obs_yawrate_norm": ("fixed", "vessel_rmax")}
TRAINING_ONLY_SWITCHES = {"rw_terminal": "old", "gamma_rule": "old", "rw_scale": "old",
                          # stage 3 reward / trainer switches: never in an evaluation
                          "rw_progress_amp": "old", "rw_progress_clawback": "off", "rw_time_cost": "old",
                          "rw_obstacle": "old", "rw_astern": "old", "rw_circle": "off", "rw_offline": "off",
                          "budget_rule": "old", "mixture_exceptions": "old",
                          # stage 3 part 2 en-route terms (station keeping / docking)
                          "rw_sk_window": "off", "rw_dock_entry": "off",
                          # A11 v6 spec 17 event penalty (en-route, tiers5 only: never in an evaluation)
                          "rw_astern_event": "off",
                          # docking pilot / B2 training-only switches (reward and training starts: the exam runs the
                          # formal starts and no reward; taskbook B8 'the curriculum never enters the exam')
                          "rw_dock_hold": "off", "dock_curriculum": "off", "dock_danger_by_stage": "off",
                          "dock_promote_on": "on_time",
                          # A11 v12 (T20261201-17): the spec-10 curriculum and its promotion rule (training starts
                          # only; the exam runs the formal starts)
                          "curriculum": "off", "curriculum_promote_on": "success",
                          # A11 v13 (T20261201-20): docking promotion count / validation promotion / bowl hold reward
                          "dock_promote_count": "journal", "dock_promote_by": "training", "rw_dock_bowl": "off",
                          # A11 v15 (D20261202-05): the docking circling record margin
                          "dock_circle_rule": "old",
                          # A11 v16 (T20261203-02): the 42r1 docking reward
                          "rw_dock_r1": "off", "dock_top_mix": "mixed",
                          # A11 v17 (2026-12-07): the path-following line reward
                          "rw_line": "off",
                          # A11 v19 (2026-12-09): iceberg / ring / forced crossing route reward and training starts
                          "rw_route": "off", "route_starts": "off",
                          # task 11 (12-15): the warning and the task-11 reward (training only)
                          "rw_pillar_warn": "off", "rw_task11": "off", "rw_task11_lag": "v2",
                          # WAM-V conversion (12-21): training-side conversion, never in an evaluation
                          "vessel_scale": "off"}
# kext_table (task 11, 史进 12-15; = dock reward v2b v8): the k table of the A11 lines. bing moves every line AND the
# clock, so a bing run is evaluated with bing (policy IO key kext_table; --a11-kext-table bing): the exam's clock
# observation and the certificate verdict (cert_v3.referee_vnext_fields reads this stamp) use the same table
KEXT_TABLES_EVAL = ("v1", "bing", "wamv")   # wamv (12-21): WAM-V only (ppo_vnext_a11.vessel_problems)
KEXT_TABLE_TASKS = ("path_hazard",)   # = ppo_vnext_a11.FAMILY_ONLY['kext_table'] on this line
# = tasks/_shared/ppo_vnext_a11.KEXT_TABLE_SHA256 (test_task11 checks)
KEXT_TABLE_SHA256_EVAL = {"v1": "d696b50e82aa3324b0ec62ccde16e33e27d5c232416cf58ce6b25943c180cf36",
                          "bing": "2397dd92547b63967a5e48c91682e87351aee39e6ff08e742bb437e34ae99a5a",
                          "wamv": "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5"}


def _pinned_kext_sha(name):
    return KEXT_TABLE_SHA256_EVAL[name]
# obs_frames (= ppo_vnext_a11.SWITCHES obs_frames; first = old): 3 adds (3 - 1) x 36 numbers after the 42 (+ 2 clock)
OBS_FRAMES = (1, 3)
FRAME_RAYS = 36                   # = ppo_vnext_a11.FRAMES_RAY_COUNT
IO_KEYS = ("obs_clock", "decision_hz", "hold_ticks", "obs_dim", "obs_speed_norm", "obs_yawrate_norm", "obs_frames",
           "obs_sk_timer", "obs_frames_reproject", "obs_frames_spacing", "obs_dock_motion", "obs_line", "kext_table")
IO_KEY_DEFAULTS = {"kext_table": "v1",                                       # absent in v1 - v7 (v8: task 11)
                   "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed",   # absent in v1 stamps / sidecars
                   "obs_frames_spacing": "vessel",  # MW-P3: historical three-frame checkpoints
                   "obs_frames": 1,                                           # absent in v1 / v2 stamps / sidecars
                   "obs_sk_timer": "off",                                     # absent in v1 - v3 stamps / sidecars
                   "obs_frames_reproject": "interp_fill",                     # absent in v1 - v4 (= ppo_vnext_a11 default)
                   "obs_line": "off",                                         # absent in v1 - v6
                   "obs_dock_motion": "off"}                                  # absent in v1 - v5 stamps / sidecars
OBS_DOCK_MOTION = ("off", "on")   # = ppo_vnext_a11.SWITCHES obs_dock_motion (first = old)
OBS_LINE = ("off", "on")          # = ppo_vnext_a11.SWITCHES obs_line (first = old)
LINE_OBS_DIM = 3                  # = ppo_vnext_a11.LINE_OBS_DIM
DOCK_MOTION_DIM = 3               # = ppo_vnext_a11.DOCK_MOTION_DIM (B2: after the clock)
OBS_FRAME_SPACING = ("vessel", "0p5_1p5")
OBS_REPROJECT = ("interp_fill", "interp", "nearest")   # = ppo_vnext_a11.SWITCHES obs_frames_reproject (first = default)
# the journal tasks and their carriers (= tasks/_shared/ppo_vnext_a11.CARRIED; checked by the v4 eval tests) and the
# OBSERVATION switches each carrier carries (= ppo_vnext_a11.CARRIES restricted to OBS_SWITCHES; obs_frames on
# FRAMES_TASKS only). Used for a refusal before anything starts; the env refuses the same (family_problems) anyway.
TASK_CARRIER = {"reach": "hazard_nav", "scatter": "hazard_nav", "forced_crossing": "hazard_nav",
                "moving_basin": "hazard_nav", "ring": "hazard_nav", "iceberg": "hazard_nav", "fortress": "hazard_nav",
                "path_following": "path_following", "path_hazard": "path_hazard",
                "station_keeping": "station_keeping", "docking": "docking", "harbour_mission": "harbor_mission"}
HAZARD_NAV = "hazard_nav"         # = ppo_vnext_a11.STAGE1_CARRIER (fixed base width 42 in the trainer)
OBS_CARRIES = {"hazard_nav": ("obs_clock", "obs_speed_norm", "obs_yawrate_norm", "obs_frames", "obs_frames_reproject", "obs_frames_spacing"),
               "path_following": ("obs_clock", "obs_line"),
               "path_hazard": ("obs_clock", "obs_speed_norm", "obs_yawrate_norm"),
               "station_keeping": ("obs_clock", "obs_speed_norm", "obs_yawrate_norm", "obs_sk_timer"),
               "docking": ("obs_clock", "obs_speed_norm", "obs_dock_motion"),
               "harbor_mission": ("obs_clock", "obs_speed_norm", "obs_yawrate_norm")}
FRAMES_TASKS = ("moving_basin",)  # = ppo_vnext_a11.FRAMES_TASKS
OBS_DEFAULTS = {"obs_clock": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed", "obs_frames": 1,
                "obs_sk_timer": "off", "obs_frames_spacing": "vessel", "obs_frames_reproject": "interp_fill", "obs_dock_motion": "off",
                "obs_line": "off"}
HISTORY_CAP = 16                  # per-row episodes whose A11 outcome the sidecar lists (evaluator quota <= 16)
EPISODE_KEYS = ("tier", "code", "success", "time_to_success_s", "on_time", "late", "longest_astern_s", "circling",
                "max_same_direction_turns", "standard_time_s", "extreme_time_s")
HOLD_RULE = ("env-side decision hold (= scripts/ppo_vnext_a11.StepHold): the command of decision tick 6k of the run is "
             "applied for ticks 6k..6k+5; a row whose episode ends at tick j inside the hold gets the zero command for "
             "ticks j+1..6k+5; the evaluator steps and records every control tick")


class A11EvalError(ValueError):
    """An A11 evaluation setting / certificate is refused."""


def _finite_or_none(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ the policy IO of a run
def task_key(task):
    """'journal:<task>' / '<task>' -> the journal task key, or None for anything else (e.g. a gym id)."""
    if task is None:
        return None
    text = str(task)
    if text.startswith("journal:"):
        text = text.split(":", 1)[1]
    return text if text in TASK_CARRIER else None


def obs_extra(io):
    """The A11 observation numbers the trainer appends to the family's base width (scripts/ppo_vnext_a11.block:
    clock 2 + station-keeping timer 1 + obs_frames (frames - 1) x 36)."""
    return ((CLOCK_DIM if io["obs_clock"] == "on" else 0)
            + (SK_TIMER_DIM if io.get("obs_sk_timer", "off") == "on" else 0)
            + (int(io.get("obs_frames", 1)) - 1) * FRAME_RAYS
            + (DOCK_MOTION_DIM if io.get("obs_dock_motion", "off") == "on" else 0)
            + (LINE_OBS_DIM if io.get("obs_line", "off") == "on" else 0))


def policy_io(obs_clock="off", decision_hz=60, obs_speed_norm="fixed2", obs_yawrate_norm="fixed", obs_frames=1,
              obs_sk_timer="off", task=None, obs_frames_reproject="interp_fill", obs_dock_motion="off",
              obs_line="off", obs_frames_spacing="vessel", kext_table="v1"):
    """Validated {obs_clock, decision_hz, hold_ticks, obs_dim, obs_speed_norm, obs_yawrate_norm, obs_frames,
    obs_sk_timer, obs_dock_motion, obs_extra, obs_base, carrier, active, env_state}. ``task`` (journal task key or
    'journal:<task>', optional): its carrier. obs_dim = 42 + the A11 numbers for hazard_nav or an unknown task (the
    trainer's fixed hazard_nav base; checked against the env at install), None for the other families (read from the
    env at install = the trainer's rule)."""
    if obs_sk_timer not in OBS_SK_TIMER:
        raise A11EvalError("obs_sk_timer must be one of %r (got %r)" % (OBS_SK_TIMER, obs_sk_timer))
    if obs_dock_motion not in OBS_DOCK_MOTION:
        raise A11EvalError("obs_dock_motion must be one of %r (got %r)" % (OBS_DOCK_MOTION, obs_dock_motion))
    if obs_line not in OBS_LINE:
        raise A11EvalError("obs_line must be one of %r (got %r)" % (OBS_LINE, obs_line))
    if kext_table not in KEXT_TABLES_EVAL:           # v8
        raise A11EvalError("kext_table must be one of %r in an evaluation (got %r)" % (KEXT_TABLES_EVAL, kext_table))
    if kext_table != "v1" and obs_clock != "on":
        raise A11EvalError("kext_table=%s needs obs_clock on (it is the table of the clock the policy observes)"
                           % kext_table)
    if kext_table != "v1" and task is not None and task_key(task) not in KEXT_TABLE_TASKS:
        raise A11EvalError("kext_table=%s is wired for %s only (got %r)" % (kext_table, ", ".join(KEXT_TABLE_TASKS),
                                                                             task))
    carrier = None
    if task is not None:
        key = task_key(task)
        if key is None:
            raise A11EvalError("unknown journal task %r (known: %s)" % (task, ", ".join(sorted(TASK_CARRIER))))
        carrier = TASK_CARRIER[key]
    if isinstance(obs_frames, bool):
        raise A11EvalError("obs_frames must be one of %r (got %r)" % (OBS_FRAMES, obs_frames))
    try:
        frames = int(obs_frames)
        exact = float(obs_frames) == float(frames)
    except (TypeError, ValueError):
        raise A11EvalError("obs_frames must be one of %r (got %r)" % (OBS_FRAMES, obs_frames)) from None
    if frames not in OBS_FRAMES or not exact:
        raise A11EvalError("obs_frames must be one of %r (got %r)" % (OBS_FRAMES, obs_frames))
    for name, value in (("obs_speed_norm", obs_speed_norm), ("obs_yawrate_norm", obs_yawrate_norm)):
        if value not in OBS_NORMS[name]:
            raise A11EvalError("%s must be one of %r (got %r)" % (name, OBS_NORMS[name], value))
    norms = {"obs_speed_norm": obs_speed_norm, "obs_yawrate_norm": obs_yawrate_norm}
    norms_on = any(norms[k] != OBS_NORMS[k][0] for k in OBS_NORMS)
    if obs_clock not in OBS_CLOCK:
        raise A11EvalError("obs_clock must be one of %r (got %r)" % (OBS_CLOCK, obs_clock))
    if isinstance(decision_hz, bool):
        raise A11EvalError("decision_hz must be one of %r (got %r)" % (DECISION_HZ, decision_hz))
    try:
        hz = int(decision_hz)
    except (TypeError, ValueError):
        raise A11EvalError("decision_hz must be one of %r (got %r)" % (DECISION_HZ, decision_hz)) from None
    if hz not in DECISION_HZ or float(decision_hz) != float(hz):
        raise A11EvalError("decision_hz must be one of %r (got %r)" % (DECISION_HZ, decision_hz))
    frames_on = frames != OBS_FRAMES[0]
    sk_on = obs_sk_timer != OBS_SK_TIMER[0]
    line_on = obs_line != OBS_LINE[0]                           # v7: the env builds the 3 numbers
    motion_on = obs_dock_motion != OBS_DOCK_MOTION[0]           # v6 (B2): the env builds the 3 numbers
    if obs_frames_spacing not in OBS_FRAME_SPACING:
        raise A11EvalError("unknown obs_frames_spacing %r" % obs_frames_spacing)
    if obs_frames_spacing != "vessel" and (not frames_on or task_key(task) not in FRAMES_TASKS):
        raise A11EvalError("obs_frames_spacing=%s requires moving_basin with obs_frames 3" % obs_frames_spacing)
    if obs_frames_reproject not in OBS_REPROJECT:                # v5 (A11 v8): only with obs_frames 3 when not default
        raise A11EvalError("obs_frames_reproject must be one of %r (got %r)" % (OBS_REPROJECT, obs_frames_reproject))
    if obs_frames_reproject != OBS_REPROJECT[0] and not frames_on:
        raise A11EvalError("obs_frames_reproject=%s only together with obs_frames 3" % obs_frames_reproject)
    io = dict({"obs_clock": obs_clock, "decision_hz": hz, "hold_ticks": CONTROL_HZ // hz,
               "obs_frames": frames, "obs_sk_timer": obs_sk_timer, "obs_frames_reproject": obs_frames_reproject,
               "obs_frames_spacing": obs_frames_spacing, "obs_dock_motion": obs_dock_motion, "obs_line": obs_line,
               "kext_table": kext_table,
               "active": obs_clock != "off" or hz != CONTROL_HZ or norms_on or frames_on or sk_on or motion_on or line_on,
               "env_state": obs_clock != "off" or norms_on or frames_on or sk_on or motion_on or line_on}, **norms)
    io["obs_extra"] = obs_extra(io)
    io["carrier"] = carrier
    io["obs_base"] = BASE_DIM if carrier in (None, HAZARD_NAV) else None
    io["obs_dim"] = None if io["obs_base"] is None else io["obs_base"] + io["obs_extra"]
    return io


def task_problems(io, task):
    """Refusal texts of an evaluation IO on a journal task (empty = acceptable): an observation switch the task's family
    does not carry (= ppo_vnext_a11.family_problems for the observation switches; the env refuses the same)."""
    key = task_key(task)
    if key is None:
        return []
    carrier = TASK_CARRIER[key]
    out = []
    for name, old in OBS_DEFAULTS.items():
        if io.get(name, old) == old:
            continue
        if name not in OBS_CARRIES[carrier]:
            out.append("%s=%s is not carried by the %s family (task %s)" % (name, io[name], carrier, key))
        elif name == "obs_frames" and key not in FRAMES_TASKS:
            out.append("obs_frames=%s is wired for %s only (task %s)" % (io[name], ", ".join(FRAMES_TASKS), key))
    return out


def policy_io_of_plan(a11_block):
    """The policy IO a training run's preflight 'a11' block implies (old IO without the block). obs_dim = the block's
    (None for a family whose width the trainer reads from the env at install: read_training_run then takes it from the
    run's ppo_fix.json)."""
    if a11_block is None:
        return policy_io()
    switches = a11_block["switches"]
    task = a11_block.get("task")
    io = policy_io(switches["obs_clock"], switches["decision_hz"],
                   switches.get("obs_speed_norm", "fixed2"), switches.get("obs_yawrate_norm", "fixed"),
                   switches.get("obs_frames", 1), switches.get("obs_sk_timer", "off"),
                   task=task if task_key(task) is not None else None,
                   obs_frames_spacing=switches.get("obs_frames_spacing", "vessel"),
                   obs_frames_reproject=switches.get("obs_frames_reproject", OBS_REPROJECT[0]),
                   obs_dock_motion=switches.get("obs_dock_motion", OBS_DOCK_MOTION[0]),
                   obs_line=switches.get("obs_line", OBS_LINE[0]),
                   kext_table=switches.get("kext_table", "v1"))          # v8: a bing run is evaluated on bing
    planned = a11_block.get("obs_dim")
    if planned is not None and io["obs_dim"] is not None and int(planned) != int(io["obs_dim"]):
        raise A11EvalError("the plan's obs_dim %r is not the base %r + the A11 numbers %r"
                           % (planned, io["obs_base"], io["obs_extra"]))
    io["obs_dim"] = None if planned is None else int(planned)
    if planned is None:
        io["obs_base"] = None
    return io


def stamp(io):
    """The certificate stamp (cfg.a11_eval_policy_io -> header.resolved_config). obs_dim / obs_base are completed at
    install (finalize_stamp) when the base width is read from the env."""
    out = _stamp_v7(io)
    if io.get("kext_table", "v1") != "v1":                  # v8: listed only off the default (old stamps unchanged)
        out["kext_table"] = io["kext_table"]
    return out


def _stamp_v7(io):
    return {"schema": SCHEMA, "version": VERSION, "obs_clock": io["obs_clock"], "decision_hz": io["decision_hz"],
            "hold_ticks": io["hold_ticks"], "obs_dim": io["obs_dim"], "rw_terminal": "old",
            "obs_speed_norm": io["obs_speed_norm"], "obs_yawrate_norm": io["obs_yawrate_norm"],
            "obs_frames": io["obs_frames"], "obs_sk_timer": io.get("obs_sk_timer", "off"),
            "obs_frames_spacing": io.get("obs_frames_spacing", "vessel"),
            "obs_frames_reproject": io.get("obs_frames_reproject", OBS_REPROJECT[0]),
            "obs_dock_motion": io.get("obs_dock_motion", OBS_DOCK_MOTION[0]),
            "obs_line": io.get("obs_line", OBS_LINE[0]),
            "obs_base": io.get("obs_base"), "obs_extra": io.get("obs_extra", obs_extra(io)),
            "hold_rule": HOLD_RULE if io["hold_ticks"] > 1 else None,
            "module_sha256": sha256_file(MODULE_PATH)}


def finalize_stamp(cfg, io):
    """After install: the cfg's stamp (the same dict object the certificate will read) gets the width the launcher
    built (base read from the env + the A11 numbers). No-op without a stamp (old IO)."""
    found = getattr(cfg, STAMP_FIELD, None)
    if isinstance(found, dict):
        found["obs_dim"] = io.get("obs_dim")
        found["obs_base"] = io.get("obs_base")
    return found


# ------------------------------------------------------------------ before gymnasium.make
def configure_cfg(cfg, io):
    """Set the env cfg for an evaluation of this policy IO (no-op for the old IO); refuses training-only switches."""
    for name, old in TRAINING_ONLY_SWITCHES.items():
        value = getattr(cfg, name, old)
        if value != old:
            raise A11EvalError("an evaluation never runs A11 %s=%r (the episode end, reward and discount are the "
                               "old ones in evaluation; stage-1 question 11)" % (name, value))
    if getattr(cfg, "kext_table", "v1") != "v1":            # v8: only this module sets it (from the IO)
        raise A11EvalError("an evaluation never starts with A11 kext_table=%r on the cfg (the IO sets it)"
                           % getattr(cfg, "kext_table"))
    if getattr(cfg, STAMP_FIELD, None) is not None:
        raise A11EvalError("the cfg already carries %s (installed twice?)" % STAMP_FIELD)
    if not io["active"]:
        return cfg
    if io["obs_clock"] == "on":
        cfg.obs_clock = "on"
    if io["decision_hz"] != CONTROL_HZ:
        cfg.decision_hz = io["decision_hz"]
    for name, values in OBS_NORMS.items():                 # stage 3: observation divisors
        if io[name] != values[0]:
            setattr(cfg, name, io[name])
    if io["obs_frames"] != OBS_FRAMES[0]:                   # obs_frames (the env builds the frames)
        cfg.obs_frames = io["obs_frames"]
        cfg.obs_frames_spacing = io.get("obs_frames_spacing", "vessel")
    if io.get("obs_frames_reproject", OBS_REPROJECT[0]) != OBS_REPROJECT[0]:     # v5: the re-projection mode
        cfg.obs_frames_reproject = io["obs_frames_reproject"]
    if io.get("obs_sk_timer", "off") != OBS_SK_TIMER[0]:     # v4: the station-keeping timer (the env builds it)
        cfg.obs_sk_timer = io["obs_sk_timer"]
    if io.get("obs_dock_motion", "off") != OBS_DOCK_MOTION[0]:   # v6 (B2): the docking motion numbers (env-built)
        cfg.obs_dock_motion = io["obs_dock_motion"]
    if io.get("obs_line", "off") != OBS_LINE[0]:                 # v7: the path-following line numbers (env-built)
        cfg.obs_line = io["obs_line"]
    if io.get("kext_table", "v1") != "v1":                       # v8 (task 11): the run's table (bing)
        cfg.kext_table = io["kext_table"]
    setattr(cfg, STAMP_FIELD, stamp(io))
    return cfg


# ------------------------------------------------------------------ after gymnasium.make
class DecisionHold:
    """Replaces base.step (instance attribute; every wrapper above it resolves .step to this)."""

    def __init__(self, base, hold_ticks):
        self.base = base
        self.hold = int(hold_ticks)
        if self.hold < 2:
            raise A11EvalError("a decision hold needs >= 2 ticks (got %d)" % self.hold)
        self.original = base.step
        self.ticks = self.decisions = self.held_ticks = 0
        self.mid_hold_ends = self.zeroed_row_ticks = self.second_end_in_hold = 0
        self.held = None
        self.done = None
        base.step = self.step

    def step(self, actions):
        import torch
        phase = self.ticks % self.hold
        if phase == 0:
            self.held = actions
            self.done = None
            applied = actions
            self.decisions += 1
        else:
            applied = self.held
            if self.done is not None and bool(self.done.any()):
                mask = self.done.to(self.held.device).reshape(-1, *([1] * (self.held.dim() - 1)))
                applied = torch.where(mask, torch.zeros_like(self.held), self.held)
                self.zeroed_row_ticks += int(self.done.sum())
            self.held_ticks += 1
        out = self.original(applied)
        ended = (out[2].reshape(-1).bool() | out[3].reshape(-1).bool())
        if self.done is None:
            self.done = torch.zeros_like(ended)
        self.second_end_in_hold += int((self.done & ended).sum())
        if phase + 1 < self.hold:
            self.mid_hold_ends += int((ended & ~self.done).sum())
        self.done = self.done | ended
        self.ticks += 1
        return out

    def summary(self):
        return {"hold_ticks": self.hold, "control_ticks": self.ticks, "decisions": self.decisions,
                "held_ticks": self.held_ticks, "mid_hold_ends": self.mid_hold_ends,
                "zeroed_row_ticks_after_mid_hold_end": self.zeroed_row_ticks,
                "episodes_started_and_ended_inside_one_hold": self.second_end_in_hold, "rule": HOLD_RULE}

    def problems(self):
        out = []
        if self.decisions <= 0:
            out.append("the decision hold never ran")
        if self.second_end_in_hold:
            out.append("%d episodes started and ended inside one hold (never commanded by the policy)"
                       % self.second_end_in_hold)
        return out


def load_space_patch():
    """ppo_memory_g77s22.patch_spaces of THIS folder (the function the trainer uses for the 44-number space)."""
    import sys
    name = "ppo_memory_g77s22"
    module = sys.modules.get(name)
    path = SCRIPTS / "ppo_memory_g77s22.py"
    if module is None or Path(getattr(module, "__file__", "")).resolve() != path:
        spec = importlib.util.spec_from_file_location(name, str(path))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module.patch_spaces


def load_trainer_width():
    """scripts/ppo_vnext_a11.observation_width of THIS folder (the trainer's base-width rule: the env's
    single_observation_space['policy'] before any patch)."""
    import sys
    load_space_patch()                                  # its `import ppo_memory_g77s22` resolves to this folder's
    name = "ppo_vnext_a11"
    module = sys.modules.get(name)
    path = SCRIPTS / "ppo_vnext_a11.py"
    if module is None or Path(getattr(module, "__file__", "") or "").resolve() != path:
        spec = importlib.util.spec_from_file_location(name, str(path))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module.observation_width, module.A11TrainerError


def env_base_width(base):
    """(width, None) of the env's policy observation space (the trainer's observation_width), or (None, reason)."""
    width_of, error = load_trainer_width()
    try:
        return int(width_of(base)), None
    except error as exc:
        return None, str(exc)


class Installed:
    def __init__(self, base, io, gym=None):
        self.base, self.io = base, dict(io)
        self.spaces = None
        self.hold = None
        self.width_note = None
        self.state = getattr(base, "_a11", "missing")
        if not io["active"]:
            if self.state not in (None, "missing"):
                raise A11EvalError("the env runs A11 switches the evaluation did not ask for")
            return
        self.io.setdefault("obs_sk_timer", "off")
        self.io.setdefault("obs_frames_spacing", "vessel")
        self.io.setdefault("obs_frames_reproject", OBS_REPROJECT[0])
        self.io.setdefault("obs_dock_motion", OBS_DOCK_MOTION[0])
        self.io.setdefault("obs_line", OBS_LINE[0])
        self.io.setdefault("kext_table", "v1")
        self.io.setdefault("obs_extra", obs_extra(self.io))
        if io.get("env_state", io["obs_clock"] == "on"):
            if self.state in (None, "missing") or bool(getattr(self.state, "clock", False)) != (io["obs_clock"] == "on"):
                raise A11EvalError("the env did not build its A11 state as asked (not an A11 journal env, or the "
                                   "cfg switch was not seen)")
            keys = ("rw_terminal", "obs_clock", "decision_hz", "obs_frames", "obs_sk_timer",
                    "obs_frames_reproject", "obs_frames_spacing", "obs_dock_motion", "obs_line") + tuple(OBS_NORMS) + tuple(
                k for k in TRAINING_ONLY_SWITCHES if k in self.state.switches and k != "rw_terminal") + tuple(
                k for k in ("kext_table",) if k in self.state.switches)          # v8
            seen = {k: self.state.switches.get(k, IO_KEY_DEFAULTS.get(k)) for k in keys}
            want = dict({k: TRAINING_ONLY_SWITCHES.get(k) for k in keys},
                        rw_terminal="old", obs_clock=io["obs_clock"], decision_hz=io["decision_hz"],
                        obs_frames=io["obs_frames"], obs_sk_timer=self.io["obs_sk_timer"],
                        obs_frames_spacing=self.io["obs_frames_spacing"],
                        obs_frames_reproject=self.io["obs_frames_reproject"],
                        obs_dock_motion=self.io["obs_dock_motion"], obs_line=self.io["obs_line"],
                        **{k: io[k] for k in OBS_NORMS})
            if "kext_table" in keys:
                want["kext_table"] = self.io["kext_table"]
            # v8: the env's A11 lines (clock) must be on the IO's table, checked by sha too
            if self.io["kext_table"] != "v1" and getattr(self.state, "table", {}).get("_sha256") != \
                    _pinned_kext_sha(self.io["kext_table"]):
                raise A11EvalError("the env's A11 table is %r, the evaluation wants %s (%s)"
                                   % (getattr(self.state, "table", {}).get("_sha256"), self.io["kext_table"],
                                      _pinned_kext_sha(self.io["kext_table"])))
            if seen != want:
                raise A11EvalError("the env runs A11 switches %r, the evaluation wants %r" % (seen, want))
            self.state.history_cap = HISTORY_CAP          # per-episode A11 outcome of each row's first episodes
        elif self.state not in (None, "missing"):
            raise A11EvalError("the env built an A11 state although no observation switch is on")
        # v4: the base width as the trainer reads it (scripts/ppo_vnext_a11.Installed), + the A11 numbers
        extra = int(self.io["obs_extra"])
        width, reason = env_base_width(base)
        if width is None:
            if extra:
                raise A11EvalError("the A11 numbers need the env's base observation width: %s" % reason)
            self.width_note = "base width not readable (%s); nothing is appended, the space is not patched" % reason
        else:
            built = width + extra
            if self.io.get("obs_base") is not None and int(self.io["obs_base"]) != width:
                raise A11EvalError("the %s env's policy observation has %d numbers, the trainer's fixed base for this "
                                   "family is %d" % (self.io.get("carrier") or "journal", width, self.io["obs_base"]))
            self.io["obs_base"], self.io["obs_dim"] = width, built
            self.width_note = "base = env single_observation_space['policy'] (%d) + A11 numbers %d" % (width, extra)
            if extra:
                patch = load_space_patch()
                patch(base, built, gym=gym, dry=True, before=width)
                self.spaces = patch(base, built, gym=gym, before=width)
        if io["hold_ticks"] > 1:
            self.hold = DecisionHold(base, io["hold_ticks"])

    def summary(self):
        env = None
        if self.state not in (None, "missing"):
            try:
                env = self.state.summary()
            except Exception as exc:  # noqa: BLE001 - recorded
                env = {"error": "%s: %s" % (type(exc).__name__, exc)}
        episodes = None
        if self.state not in (None, "missing") and getattr(self.state, "history_cap", 0) > 0:
            episodes = {str(i): [{k: _finite_or_none(rec.get(k)) for k in EPISODE_KEYS} for rec in rows]
                        for i, rows in enumerate(self.state.history)}
        return {"io": self.io, "spaces": self.spaces, "hold": None if self.hold is None else self.hold.summary(),
                "width": self.width_note,
                "referee": env_referee(self.base, self.state),
                "env_a11": env,
                "env_a11_note": ("outcome tiers the env counted on EVERY finished episode of the run (also those past "
                                 "the evaluator's per-env quota); the certificate records are the counted ones"),
                "episodes_by_env": episodes,
                "episodes_by_env_note": ("per env row, its first %d finished episodes in order = the evaluator's grid "
                                         "keys (env, ep = list index); tier by the A11 rule (spec 4 order, astern N, "
                                         "circling)" % HISTORY_CAP)}

    def problems(self):
        out = []
        if self.io["active"] and int(self.io.get("obs_extra", 0) or 0) > 0 and self.spaces is None:
            out.append("the observation space was not patched")
        stale = int(getattr(self.state, "frames_stale_reads", 0) or 0) if self.state not in (None, "missing") else 0
        if stale:
            out.append("obs_frames: %d stale frame reads (an observation tick was skipped)" % stale)
        if self.hold is not None:
            out.extend(self.hold.problems())
        if self.state not in (None, "missing") and getattr(self.state, "reward_calls", 0) <= 0:
            out.append("the env's A11 state never ran")
        return out


def install(base, io, gym=None):
    return Installed(base, io, gym=gym)


def env_referee(base, state=None):
    """The referee the env's A11 lines use (cfg.referee_version, else $USVBENCH_REFEREE, else v1 =
    journal_referee_vnext.selected_referee) and the A11 state's 'uncapped' flag: the clock's second number
    (T_ext - t) / T_ext depends on it (v1 caps the extreme line at the frozen deadline). Recorded only: the training
    record does not carry the referee."""
    import os
    cfg = getattr(base, "cfg", None)
    value = getattr(cfg, "referee_version", None) if cfg is not None else None
    return {"cfg_referee_version": value, "env_USVBENCH_REFEREE": os.environ.get("USVBENCH_REFEREE"),
            "a11_uncapped": (bool(getattr(state, "uncapped")) if state not in (None, "missing")
                             and hasattr(state, "uncapped") else None)}


# ------------------------------------------------------------------ the training run behind a checkpoint (v4)
RUN_IO_KEYS = ("obs_clock", "decision_hz", "hold_ticks", "obs_speed_norm", "obs_yawrate_norm", "obs_frames",
               "obs_sk_timer", "obs_frames_reproject", "obs_frames_spacing", "obs_dock_motion", "obs_line",
               "kext_table")                                                                        # v8: kext_table


def _vessel_key(name):
    text = str(name or "").lower().replace("-", "").replace("_", "")
    if "wamv" in text:
        return "wamv"
    if "blueboat" in text or text == "bb":
        return "blueboat"
    return text


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_training_run(run_dir):
    """What a training run says about its policy's input: {run_dir, preflight_sha256, record_present, task, vessel,
    carrier, io (policy_io_of_plan of the preflight 'a11' block, obs_dim completed from ppo_fix.json), obs_dim,
    obs_dim_source, checkpoint_sha256s (None while the training is running: no record yet)}. Hash chain: the record's
    preflight_sha256 and log_digests['ppo_fix.json']; every break raises A11EvalError."""
    run = Path(run_dir).resolve()
    pre = run / "preflight.json"
    if not pre.is_file():
        raise A11EvalError("training run %s has no preflight.json" % run)
    plan = _json(pre)
    pre_sha = sha256_file(pre)
    rec_path = run / "training_record.json"
    record = _json(rec_path) if rec_path.is_file() else None
    if record is not None and record.get("preflight_sha256") != pre_sha:
        raise A11EvalError("preflight.json of %s differs from the training record's preflight_sha256" % run)
    blk = plan.get("a11") if isinstance(plan, dict) else None
    io = policy_io_of_plan(blk)
    source = "preflight a11.obs_dim" if io["obs_dim"] is not None else None
    fix_dim = None
    if record is not None:
        digest = (record.get("log_digests") or {}).get("ppo_fix.json")
        fix_path = run / "ppo_fix.json"
        if digest is not None:
            if not fix_path.is_file() or sha256_file(fix_path) != digest:
                raise A11EvalError("ppo_fix.json of %s is missing or differs from the training record's log digest"
                                   % run)
            fix = _json(fix_path)
            a11 = fix.get("a11_vnext")
            if blk is not None:
                if not isinstance(a11, dict) or not isinstance(a11.get("block"), dict):
                    raise A11EvalError("ppo_fix.json of %s has no a11_vnext block although the plan has one" % run)
                if a11["block"].get("switches") != blk.get("switches"):
                    raise A11EvalError("ppo_fix.json a11_vnext switches %r differ from the preflight's %r"
                                       % (a11["block"].get("switches"), blk.get("switches")))
                fix_dim = a11["block"].get("obs_dim")
                agent_dim = (a11.get("agent") or {}).get("obs_dim")
                if fix_dim is not None and agent_dim is not None and int(agent_dim) != int(fix_dim):
                    raise A11EvalError("ppo_fix.json: the agent took %r numbers, the block says %r"
                                       % (agent_dim, fix_dim))
            elif a11 is not None:
                raise A11EvalError("ppo_fix.json of %s carries a11_vnext, the preflight has no a11 block" % run)
    if fix_dim is not None:
        if io["obs_dim"] is not None and int(io["obs_dim"]) != int(fix_dim):
            raise A11EvalError("the preflight obs_dim %r differs from the trained width %r (ppo_fix.json)"
                               % (io["obs_dim"], fix_dim))
        if io["obs_dim"] is None:
            source = "ppo_fix.json a11_vnext.block.obs_dim"
        io["obs_dim"] = int(fix_dim)
        base = (a11 or {}).get("block", {}).get("obs_base")
        io["obs_base"] = None if base is None else int(base)
    shas = None
    if record is not None:
        shas = sorted({str(c.get("sha256")).lower() for c in record.get("checkpoints") or [] if c.get("sha256")}
                      | {str(v).lower() for v in ((record.get("final_checkpoint") or {}).get("sha256"),
                                                   (record.get("final_checkpoint") or {}).get("source_sha256"))
                         if v})
    return {"run_dir": str(run), "preflight_sha256": pre_sha, "record_present": record is not None,
            "record_sha256": sha256_file(rec_path) if record is not None else None,
            "task": plan.get("task"), "vessel": plan.get("vessel"), "vehicle": plan.get("vehicle"),
            "carrier": plan.get("carrier"), "a11_block": blk is not None, "io": io, "obs_dim": io["obs_dim"],
            "obs_dim_source": source, "checkpoint_sha256s": shas}


def run_problems(io, run, task=None, vessel=None, checkpoint=None, checkpoint_sha256=None):
    """Refusal texts: the evaluation IO / task / vessel / checkpoint against the training run (read_training_run)."""
    out = []
    want = run["io"]
    for key in RUN_IO_KEYS:
        have, need = io.get(key, IO_KEY_DEFAULTS.get(key)), want.get(key, IO_KEY_DEFAULTS.get(key))
        if have != need:
            out.append("%s: the evaluation builds %r, the training run %r" % (key, have, need))
    if want.get("obs_dim") is not None and io.get("obs_dim") is not None and int(want["obs_dim"]) != int(io["obs_dim"]):
        out.append("obs_dim: the evaluation builds %r, the training run %r" % (io["obs_dim"], want["obs_dim"]))
    if task is not None and run.get("task") is not None:
        key = task_key(task)
        if key != run["task"]:
            out.append("task: the evaluation runs %r, the training run trained %r" % (task, run["task"]))
    if vessel is not None and run.get("vessel") is not None and _vessel_key(vessel) != _vessel_key(run["vessel"]):
        out.append("vessel: the evaluation runs %r, the training run trained %r" % (vessel, run["vessel"]))
    if checkpoint is not None:
        if run["checkpoint_sha256s"] is not None:
            if str(checkpoint_sha256 or "").lower() not in run["checkpoint_sha256s"]:
                out.append("checkpoint %s (sha256 %s) is not a checkpoint of the training record"
                           % (checkpoint, checkpoint_sha256))
        else:
            try:
                Path(checkpoint).resolve().relative_to(Path(run["run_dir"]))
            except ValueError:
                out.append("checkpoint %s is not inside the training run %s (no training record yet)"
                           % (checkpoint, run["run_dir"]))
    return out


def checkpoint_input_widths(path):
    """{'state_preprocessor': n, '<model>': in_features of its first 2-D weight, ...} of a skrl checkpoint (torch, CPU,
    weights only), or raises A11EvalError when it cannot be read."""
    import torch
    try:
        try:
            data = torch.load(str(path), map_location="cpu", weights_only=True)
        except TypeError:                                   # torch without weights_only
            data = torch.load(str(path), map_location="cpu")
    except Exception as exc:  # noqa: BLE001 - any unreadable file is one answer
        raise A11EvalError("checkpoint %s is not readable as a torch checkpoint (%s: %s)"
                           % (path, type(exc).__name__, str(exc)[:200])) from None
    if not isinstance(data, dict):
        raise A11EvalError("checkpoint %s is not a skrl checkpoint dict" % path)
    out = {}
    pre = data.get("state_preprocessor")
    if isinstance(pre, dict) and hasattr(pre.get("running_mean"), "numel"):
        out["state_preprocessor"] = int(pre["running_mean"].numel())
    for name in ("policy", "value"):
        state = data.get(name)
        if not isinstance(state, dict):
            continue
        for key, tensor in state.items():
            if str(key).endswith("weight") and getattr(tensor, "dim", lambda: 0)() == 2:
                out[name] = int(tensor.shape[1])
                break
    if not out:
        raise A11EvalError("checkpoint %s has no input-sized tensor (state_preprocessor / policy / value)" % path)
    return out


def width_problems(built, widths):
    """Refusal texts: every input width of the checkpoint must be the width the evaluation built."""
    if built is None:
        return ["the evaluation's observation width is unknown (base width not readable)"]
    return ["checkpoint %s takes %d observation numbers, the evaluation builds %d" % (name, width, built)
            for name, width in sorted(widths.items()) if int(width) != int(built)]


# ------------------------------------------------------------------ selection-side check
def sidecar_path(cert_path):
    return Path(str(cert_path) + SIDECAR_SUFFIX)


def header_stamp(document):
    header = document.get("header") or {}
    config = header.get("resolved_config") or {}
    return config.get(STAMP_FIELD) if isinstance(config, dict) else None


def check_certificate(document, cert_path, expected, checkpoint_sha256):
    """A certificate of a run with the policy IO ``expected`` (policy_io dict). Returns a small report; raises
    A11EvalError when it does not count. Old IO: the certificate must carry no stamp and have no sidecar."""
    found = header_stamp(document)
    side = sidecar_path(cert_path)
    if not expected["active"]:
        if found is not None or side.exists():
            raise A11EvalError("certificate %s was evaluated with an A11 policy IO, the run has none" % cert_path)
        return {"policy_io": "old", "sidecar": None}
    if found is not None:
        for key in IO_KEYS:
            if found.get(key, IO_KEY_DEFAULTS.get(key)) != expected.get(key, IO_KEY_DEFAULTS.get(key)):
                raise A11EvalError("certificate %s stamp %s=%r, the run needs %r" % (cert_path, key, found.get(key),
                                                                                    expected.get(key)))
    if not side.is_file():
        raise A11EvalError("certificate %s has no A11 evaluation sidecar %s" % (cert_path, side.name))
    doc = json.loads(side.read_text(encoding="utf-8"))
    if doc.get("schema") != SIDECAR_SCHEMA or doc.get("status") != "closed" or doc.get("problems"):
        raise A11EvalError("sidecar %s status %r problems %r (counts only 'closed' without problems)"
                           % (side, doc.get("status"), doc.get("problems")))
    io = doc.get("io") or {}
    for key in IO_KEYS:
        if io.get(key, IO_KEY_DEFAULTS.get(key)) != expected.get(key, IO_KEY_DEFAULTS.get(key)):
            raise A11EvalError("sidecar %s %s=%r, the run needs %r" % (side, key, io.get(key), expected.get(key)))
    if (doc.get("checkpoint") or {}).get("sha256") != checkpoint_sha256:
        raise A11EvalError("sidecar %s names checkpoint %s, the certificate %s"
                           % (side, (doc.get("checkpoint") or {}).get("sha256"), checkpoint_sha256))
    return {"policy_io": {k: expected.get(k, IO_KEY_DEFAULTS.get(k)) for k in IO_KEYS},
            "sidecar": str(side), "sidecar_sha256": sha256_file(side), "header_stamp": found is not None}


def expected_for_run(run_dir, record):
    """None for every run whose preflight.json carries no 'a11' block (old path: nothing is checked); else the
    policy IO the certificates must show (the preflight hash must be the training record's). v4: a family whose width
    the trainer read from the env (preflight obs_dim None) takes it from the run's ppo_fix.json (read_training_run;
    hash-checked against the record); a run whose width cannot be established is refused."""
    path = Path(run_dir) / "preflight.json"
    if not path.is_file():
        return None
    plan = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("a11") is None:
        return None
    if sha256_file(path) != record.get("preflight_sha256"):
        raise A11EvalError("preflight.json of %s differs from the training record's preflight_sha256" % run_dir)
    io = policy_io_of_plan(plan["a11"])
    if io["obs_dim"] is None:
        io = read_training_run(run_dir)["io"]
        if io["obs_dim"] is None:
            raise A11EvalError("training run %s: the trained observation width is not recorded (preflight obs_dim "
                               "None and no ppo_fix.json a11_vnext width)" % run_dir)
    return io


__all__ = ["VERSION", "SCHEMA", "SIDECAR_SCHEMA", "SIDECAR_SUFFIX", "STAMP_FIELD", "A11EvalError", "policy_io",
           "policy_io_of_plan", "stamp", "finalize_stamp", "configure_cfg", "DecisionHold", "Installed", "install",
           "sidecar_path", "header_stamp", "check_certificate", "expected_for_run", "task_key", "task_problems",
           "obs_extra", "read_training_run", "run_problems", "checkpoint_input_widths", "width_problems",
           "env_base_width", "env_referee"]
