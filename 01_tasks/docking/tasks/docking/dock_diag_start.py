"""B1 diagnostic start override for journal docking (taskbook B1, 2026-12-01). DIAGNOSTIC ONLY.

Question B1: can the existing classical docking controller dock the small boat in calm water from a close start?
The override replaces the admitted start pose of EVERY reset row; it is switched on only by the environment variable
USVBENCH_DOCK_DIAG_START (unset or empty = the env is unchanged; the evaluators refuse an ambient USVBENCH_* variable
unless it is named with --allow-env, and the certificate stamps it in header.scientific_environment and in
header.level_distance.diagnostic_start). A run with it set is a diagnostic, never a benchmark number, never in a table.

Kinds (berth frame: x along the berth heading, berth centre at 0, mouth line at opening_x < 0; s = vessel length scale):
  * easy   : a11_docking.curriculum_pose(kind=0): x = opening - 2 s, y ~ U[-0.25 s, 0.25 s], yaw = heading +- 10 deg
             (the dock_curriculum easy start; nothing else changes: the referee must see the boat enter the mouth).
  * inside : x = -1.5 s, y = 0, yaw = heading + 8 deg (even env index) / - 8 deg (odd), at rest. The start is already
             past the mouth line, so the referee's entry latch (journal_contract_torch.DockingEpisodeBatch.entered,
             set only by an inward crossing of the mouth line) could never latch and success would be impossible: the
             env sets the latch as a legal entry at t = 0 would (entered = has_entry = True, entry_time 0) on the
             referee and on the estimate-side memory twin. See docking_env._journal_reset_idx.
  * mid5   : (T20261201-20; D20261202-02 supplement 3) a11_docking.mid5_pose: x = opening - 4 s, y ~ U[-0.5 s,
             0.5 s], yaw = bearing to the alignment point +- 10 deg (the dock_curriculum inside5 middle start).
  * half   : (T20261201-20; D20261201-10 item 4) a11_docking.curriculum_pose(kind=1): x = -13 s, y ~ U[-1.5 s, 1.5 s],
             yaw = bearing to the mouth +- 25 deg (the curriculum half-way start).
  * full   : (T20261201-20) the admitted formal start of the key, unchanged (the env keeps it; stamped as a
             diagnostic like the others so a 'full' run is directly comparable with the close-start diagnostics).
The draws (y, yaw of 'easy' / 'mid5' / 'half') are a pure function of (seed, env index, task episode); no global RNG
is touched.
"""
from __future__ import annotations

import math
import os
import random

ENV_VAR = "USVBENCH_DOCK_DIAG_START"
KINDS = ("easy", "inside", "mid5", "half", "full")
INSIDE_X_REF_M = -1.5
INSIDE_YAW_DEG = 8.0
NOTE = ("DIAGNOSTIC (taskbook B1): start pose overridden by USVBENCH_DOCK_DIAG_START; not a benchmark result, "
        "never in any table")


def requested_kind(environ=None):
    """None when the switch is unset or empty, else one of KINDS; any other value is refused."""
    if environ is None:
        value = os.environ.get("USVBENCH_DOCK_DIAG_START", "")
    else:
        value = environ.get(ENV_VAR, "")
    value = str(value).strip()
    if not value:
        return None
    if value not in KINDS:
        raise ValueError("%s=%r: expected one of %s (or unset)" % (ENV_VAR, value, ", ".join(KINDS)))
    return value


def stamp(kind):
    """The certificate stamp (header.level_distance.diagnostic_start)."""
    return {"env": ENV_VAR, "kind": kind, "diagnostic": True, "note": NOTE,
            "inside_x_ref_m": INSIDE_X_REF_M, "inside_yaw_deg": INSIDE_YAW_DEG,
            "inside_entry_latch": "set at reset as a legal entry at t = 0 (referee and estimate memory)"}


def draws(seed, env_index, task_episode):
    """(u_y, u_yaw) in [0, 1): a pure function of the key."""
    rng = random.Random("usvb-b1-dock-diag:%d:%d:%d" % (int(seed), int(env_index), int(task_episode)))
    return rng.random(), rng.random()


def inside_pose(centre, heading, scale, env_index):
    xl = INSIDE_X_REF_M * float(scale)
    sign = 1.0 if int(env_index) % 2 == 0 else -1.0
    c, s = math.cos(heading), math.sin(heading)
    return (centre[0] + c * xl, centre[1] + s * xl), heading + sign * math.radians(INSIDE_YAW_DEG)


def pose(kind, centre, heading, opening, scale, seed, env_index, task_episode):
    """Env-local start (x, y) and yaw of a diagnostic start ('full' is the formal start: the env keeps it)."""
    if kind == "easy":
        from .a11_docking import curriculum_pose
        u_y, u_yaw = draws(seed, env_index, task_episode)
        return curriculum_pose(0, centre, heading, opening, scale, u_y, u_yaw)
    if kind == "half":
        from .a11_docking import curriculum_pose
        u_y, u_yaw = draws(seed, env_index, task_episode)
        return curriculum_pose(1, centre, heading, opening, scale, u_y, u_yaw)
    if kind == "mid5":
        from .a11_docking import mid5_pose
        u_y, u_yaw = draws(seed, env_index, task_episode)
        return mid5_pose(centre, heading, opening, scale, u_y, u_yaw)
    if kind == "full":
        raise ValueError("the 'full' diagnostic start is the formal start (the env keeps it; no pose to compute)")
    if kind == "inside":
        return inside_pose(centre, heading, scale, env_index)
    raise ValueError("unknown diagnostic start kind %r" % (kind,))
