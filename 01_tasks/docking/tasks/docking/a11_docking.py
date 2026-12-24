"""A11 stages 1-3 on the docking journal env (engine: tasks/_shared/a11_family.py; rules and switches:
tasks/_shared/ppo_vnext_a11.py; formulas: tasks/_shared/ppo_vnext_a11_terms.py). Built by DockingEnv._journal_init
only when an env-side A11 switch is not old (else env._a11 is None).

Spec 3 / 11 docking ('aim at the alignment point outside the berth mouth, then enter; a one-time charge when the bow
first crosses the mouth line; success unchanged'):
  * old reward (docking_reward_version 1 / 2 / 3; the class default is 3, ppo_task_versions_g77s26):
      shaping = v1, v2: -d / reference_reward_distance_scale_m; v3: progress scale x (d_prev - d) / scale
                + alignment x dock_dot x exp(-d / decay) + braking
      success = v1: success bonus x conjunction (every tick in the berth conjunction);
                v2, v3: hold pay B x (f - f_prev) + success payment on the success step
      contact = - entry penalty x contact entry - dwell penalty x contact now
    tiers5 takes back the success part and the contact charges (the one terminal settlement of spec 4); rw_progress_amp
    takes back the whole shaping (distance, alignment and braking: my reading of 'the old progress shaping'; spec 11
    names no switch for alignment / braking) and pays Phi = 20 p.
  * p (spec 3 docking): along the two-segment polyline start -> alignment point -> berth centre; the alignment point is
    on the berth axis 2 m x s outside the mouth line (spec 10 uses the same '2 m x s outside the mouth' as its first
    curriculum start; my choice of the point). The current segment latches from 1 to 2 when the boat's projection on
    segment 1 reaches its end; the nearest point on the current or previous segment gives the arc (owner answer 2's
    rule, ppo_vnext_a11_terms.line_progress), so the switch is continuous.
  * time cost h = 1 except in the berth conjunction (the dwell clock running: 'settled in the berth', spec 5.1);
    circling: the conjunction rows are excluded (spec 5.4).
  * rw_dock_entry (spec 11): once per episode, on the first control tick the bow point (COM + the hull's forward
    extent along the heading) crosses the mouth line inward: min(1, max(0, v / (0.25 U) - 1)^2), v = COM speed.
  * rw_obstacle: the berth walls (static; detected = first hit of one of the 36 fan rays from the COM), the appearing
    cylinder once visible (static), the D7 slot (point return: detected = visible; velocity from the intruder module).
    No old obstacle term in this reward.
  * obs_speed_norm: the speed channel |v| / observation_speed_scale_mps becomes |v| / U_top; no yaw-rate channel.

Taskbook B2 (owner 2026-12-01; R/RESULT_B2_dock_code_20261201.md), three switches, default = the behaviour before:
  * obs_dock_motion on (OBSERVATION switch): + [surge / U_top, sway / U_top, yaw rate / r_max] of the own-state ESTIMATE
    est.velocity (journal_estimates: the same numbers the classical PID / MPPI get), each clipped to [-1, 1]
    (ppo_vnext_a11_terms.body_motion_features, the hazard_nav ops); U_top = the referee top speed (A.top_speed_mps),
    r_max = vessel_constants r_max_rps; appended AFTER the clock (native 44, clock 2, motion 3 = 49). Independent of
    obs_speed_norm (which keeps acting on the native |v| channel only).
  * dock_curriculum inside: four start kinds (INSIDE the berth, EASY 2 m x s outside the mouth, HALF way, FULL) over
    four stages (CURR_MIX_INSIDE): 0 inside 80 / full 20; 1 easy 60 / inside 20 / full 20; 2 half 60 / easy 20 /
    full 20; 3 full 80 / half 20; promotion unchanged (the stage's own kind, last 2 x 64 each >= 48 on time). Inside
    start: berth frame x ~ U[-3 s, -1.5 s], y ~ U[-0.2 s, 0.2 s], yaw = heading +- 8 deg, inward surge U[0.3, 0.6]
    m/s along the bow (not scaled with s), and the referee's entry latch (and the estimate twin's) set as a legal
    entry at t = 0 (docking_env._journal_reset_idx; the B1 rule of commit 94bb67e). Its progress route is start ->
    centre (segment 2 from the reset). 'on' is the c25267d three-stage curriculum (same draws and poses).
  * EASY starts (both 'on' and 'inside', since the commit after 3557c6d; coordinator 2026-12-01: a bug fix, the
    c25267d behaviour is not kept): latched to the inner segment at the reset. Their first segment is the <= 0.25 s
    lateral offset to the alignment point, whose projection never reached 1 when the boat drove straight in, so the
    path progress stayed 0 all the way into the berth (42pc / 42pco ran with that).
  * dock_promote_on (owner 2026-12-01 evening): on_time (default, the rule before) | success: the promotion test (the
    stage's own start kind, last 2 x 64 each >= 48) counts on-time successes or every success (on time or late); the
    summary keeps on_time_by_kind and adds success_by_kind and the rule used.
  * dock_danger_by_stage on: the tiers5 dangerous tier by the episode's start kind, env cfg dock_danger_values =
    (inside AND easy, half, full), default (20, 40, 60) = DANGER_BY_KIND; trainer --a11-dock-danger-values A,B,C;
    needs tiers5, a curriculum and full = rw_terminal_dangerous. The referee is not touched.

T20261201-20 (A11 v13; D20261202-02 = 42q6, D20261201-04 / -06 / -10), every default = the behaviour before:
  * dock_curriculum inside5: 'inside' + KIND_MID5 (D20261202-02 supplement 3: x = opening - 4 s, y ~ U[-0.5 s, 0.5 s],
    yaw = bearing to the alignment point +- 10 deg, at rest; the name 'mid_5s_outside_mouth' / diag 'mid5' is kept) over five stages (CURR_MIX_INSIDE5); dangerous size = the near (first) value.
  * dock_promote_count referee: curr_history / curr_success (and so the promotion) read the referee tier settled for
    the episode (ref_pending, set in settle) instead of journal_episode_results['episode_success']. The two differ when
    the sim's success time falls after the extreme time T_ext but at or before the episode deadline (the first control
    tick at or after T_ext, ppo_vnext_a11.extreme_deadline): the sim says success, the referee says failure.
  * dock_promote_by validation: promotion only through the trainer's validation arena (scripts/ppo_vnext_a11.
    ValidationGate, shared with T-17; a11_curriculum.CurriculumBook with the stages' own kinds); the env's
    journal_validation_enter / _exit swap the seed (11003), the mixture (calm) and the D7 / appearing pools (D0).
  * rw_dock_bowl: Phi = 15 p_path + 5 f w(d), w = 1 - 0.6 (d / R)^2, and + 3 (1 - (d / R)^2) at an on-time / late
    settlement; d = the own-state estimate's distance to the centre, R = the referee's position tolerance.
"""
from __future__ import annotations

import json
import math
import os

import torch

from .._shared import a11_family as F
from .._shared import journal_cfg_v2 as plans
from .._shared import ppo_vnext_a11_terms as TM
from . import a11_dock_r1 as R1

ALIGN_OUTSIDE_REF_M = 2.0                # x s: the alignment point outside the mouth line
# docking pilot 2026-12-01 (owner; GPT_docking_reward_answer_20261201.md):
HOLD_WEIGHT = 0.25                       # rw_dock_hold: p = 0.75 p_path + 0.25 f -> Phi = 15 p_path + 5 f
# dock_curriculum (spec 10 + GPT section 3; berth frame, x along the berth heading, mouth at opening_x):
CURR_EASY_OUT_REF_M = 2.0                # easy: x = opening - 2 s, y ~ U[-0.25 s, 0.25 s], yaw = heading +- 10 deg
CURR_EASY_Y_REF_M = 0.25
CURR_EASY_YAW_DEG = 10.0
CURR_HALF_X_REF_M = -13.0                # half: x = -13 s, y ~ U[-1.5 s, 1.5 s], yaw = bearing to the mouth +- 25 deg
CURR_HALF_Y_REF_M = 1.5
CURR_HALF_YAW_DEG = 25.0
# start mix per stage (easy, half, full): stage 0 80/0/20, stage 1 20/60/20, stage 2 0/20/80
CURR_MIX = ((0.8, 0.0, 0.2), (0.2, 0.6, 0.2), (0.0, 0.2, 0.8))
CURR_BATCH = 64                          # promotion: the last two batches of 64 episodes started at the stage's own
CURR_PASS = 48                           # start each have >= 48 on-time successes (spec 10; training episodes, not a
                                         # separate validation set: a pilot simplification, stated in the summary)
# B2 (dock_curriculum inside): start kinds (0 / 1 / 2 keep their c25267d meaning) and the four-stage mix
KIND_EASY, KIND_HALF, KIND_FULL, KIND_INSIDE = 0, 1, 2, 3
KIND_NAMES = {KIND_EASY: "easy_2s_outside_mouth", KIND_HALF: "half", KIND_FULL: "full", KIND_INSIDE: "inside_berth"}
CURR_INSIDE_X_REF_M = (-3.0, -1.5)       # inside: x ~ U[-3 s, -1.5 s] (berth frame: centre 0, mouth at -7 s)
CURR_INSIDE_Y_REF_M = 0.2                # y ~ U[-0.2 s, 0.2 s]
CURR_INSIDE_YAW_DEG = 8.0                # yaw = berth heading +- 8 deg
CURR_INSIDE_SPEED_MPS = (0.3, 0.6)       # inward surge along the bow, m/s (owner value; NOT scaled with s)
# per stage ((kind, share), ...) in draw order; the stage's own kind (its promotion test) = CURR_OWN_INSIDE[stage]
CURR_MIX_INSIDE = (((KIND_INSIDE, 0.8), (KIND_FULL, 0.2)),
                   ((KIND_EASY, 0.6), (KIND_INSIDE, 0.2), (KIND_FULL, 0.2)),
                   ((KIND_HALF, 0.6), (KIND_EASY, 0.2), (KIND_FULL, 0.2)),
                   ((KIND_FULL, 0.8), (KIND_HALF, 0.2)))
CURR_OWN_INSIDE = (KIND_INSIDE, KIND_EASY, KIND_HALF, KIND_FULL)
# B2 dock_danger_by_stage: the dangerous tier's size by the episode's start kind (spec 12.2 'light first'); the
# DEFAULT of env cfg dock_danger_values (inside AND easy, half, full) = 20, 40, 60 (danger_by_kind below)
DANGER_BY_KIND = {KIND_INSIDE: 20.0, KIND_EASY: 20.0, KIND_HALF: 40.0, KIND_FULL: 60.0}
# T20261201-20 (D20261202-02 + its supplement 3): dock_curriculum 'inside5' = 'inside' + a middle start between the
# easy (2 s outside the mouth) and the half-way kind (x = -13 s = 6 s outside the mouth): ONLY the distance is new,
# halfway = 4 s outside the mouth; berth frame x = opening - 4 s, y ~ U[-0.5 s, 0.5 s], yaw = the bearing to the
# alignment point (on the axis 2 s outside the mouth: the reference route's next vertex, D-09 'bow toward the reference
# route') +- 10 deg (= the easy kind's yaw spread; both spreads within the half kind's +-1.5 s / +-25 deg); at rest.
# Its progress route is start -> alignment point -> centre (not latched at the reset). The kind keeps its first name
# 'mid_5s_outside_mouth' (and the switch value 'inside5' = five stages): records and tests name it so.
KIND_MID5 = 4
KIND_NAMES[KIND_MID5] = "mid_5s_outside_mouth"
CURR_MID5_OUT_REF_M = 4.0              # supplement 3: halfway between easy (2 s) and half (6 s outside the mouth)
CURR_MID5_Y_REF_M = 0.5                 # supplement 3 (suggested): within the half kind's 1.5 s
CURR_MID5_YAW_DEG = 10.0                # supplement 3 (suggested): within the half kind's 25 deg (= easy's 10)
CURR_MIX_INSIDE5 = (((KIND_INSIDE, 0.8), (KIND_FULL, 0.2)),
                    ((KIND_EASY, 0.6), (KIND_INSIDE, 0.2), (KIND_FULL, 0.2)),
                    ((KIND_MID5, 0.6), (KIND_EASY, 0.2), (KIND_FULL, 0.2)),
                    ((KIND_HALF, 0.6), (KIND_MID5, 0.2), (KIND_FULL, 0.2)),
                    ((KIND_FULL, 0.8), (KIND_HALF, 0.2)))
CURR_OWN_INSIDE5 = (KIND_INSIDE, KIND_EASY, KIND_MID5, KIND_HALF, KIND_FULL)
# START MIX (大脑 12-08 answer 3; 总管 / 史进 12-13): env USVBENCH_DOCK_START_MIX=near20 (unset / off = the behaviour
# before, bit-identical). With dock_curriculum formal, 20 % of the TRAINING starts, fixed for the whole run (never staged,
# never in validation or evaluation), start near the door: x = mouth - U[1, 3] s, y ~ U[-0.5 s, 0.5 s], yaw = berth
# heading +- 10 deg, inward surge U[0, 2] m/s along the bow. Own generator, so the formal rows' draws are unchanged.
KIND_NEAR = 5
KIND_NAMES[KIND_NEAR] = "near_door_mix"
START_MIX_ENV, START_MIX_SHARE, START_MIX_RNG_OFFSET = "USVBENCH_DOCK_START_MIX", 0.2, 120303
NEAR_OUT_REF_M, NEAR_Y_REF_M, NEAR_YAW_DEG, NEAR_SPEED_MPS = (1.0, 3.0), 0.5, 10.0, (0.0, 2.0)
PROGRESS_BY_S, SHARE_BINS = 18.0, 20   # dock reward v2c: route share by 18 s, in 20 bins of 0.05 (+ 1 for = 1.0)


def share_bin(share):
    """dock reward v2c: bin index of a route share in [0, 1]: floor(share x 20), 20 = the whole route."""
    return int(min(SHARE_BINS, max(0, math.floor(float(share) * SHARE_BINS + 1e-9))))


START_LOG_EVERY = 256                     # A11-START-OUTCOMES line (auto-stop v2 reads the 'formal' counts)
# DOCK REWARD V2 START MIX (大脑答_靠泊移动水域奖励_20261213 第 3 问; 史进 12-13 via 总管: approved EXCEPT the near-door
# start speed, kept 0-2 m/s): env USVBENCH_DOCK_START_MIX=f60n10i30 = formal 60 / near door 10 (the near20 pose and
# speed above) / inside the gate 30. Inside-gate start: berth frame x = mouth + U[0.5, 3] s (past the mouth line),
# y ~ U[-0.4 s, 0.4 s], yaw = berth heading +- 10 deg, inward surge U[0.3, 1.0] m/s along the bow (not scaled), and
# the referee's entry latch (and the estimate twin's) set as a legal entry at t = 0 (inside_positions ->
# docking_env._journal_reset_idx, the B2 inside-start rule); its route is start -> centre like the B2 inside kind, so
# A starts full and V pays nothing; B latches the start offset and the start F pays nothing (consume_fresh).
# Same generator and the same five draws per row as near20 (u0 picks the kind).
KIND_GATE_IN = 6
KIND_NAMES[KIND_GATE_IN] = "inside_gate_mix"
START_MIX_V2, START_MIX_V2_NEAR, START_MIX_V2_IN = "f60n10i30", 0.1, 0.3
GATE_IN_X_REF_M, GATE_IN_Y_REF_M, GATE_IN_YAW_DEG, GATE_IN_SPEED_MPS = (0.5, 3.0), 0.4, 10.0, (0.3, 1.0)
# DOCK REWARD V2B START MIX (史进 12-15 via 总管, final): env USVBENCH_DOCK_START_MIX=f70n30 = formal 70 / near door 30
# (the near20 kind: pose and inward speed 0-2 m/s unchanged), NO inside-the-gate starts. Same generator and draws as
# near20; only the near-door share differs (0.3 instead of 0.2).
START_MIX_V2B, START_MIX_V2B_NEAR = "f70n30", 0.3
# SPEED-HANDOVER START MIX (12-22; the harbour hands the boat over 12 m outside the mouth at 1.7-2.9 m/s, bow up to 85 deg
# off): env USVBENCH_DOCK_START_MIX=f<F>n<N>h<H> = formal F / near door N (the near20 kind) / speed handover H percent
# (F.A.dock_handover_shares; no default). Handover start: berth frame x = mouth - U[11, 13] s, y ~ U[-3 s, 3 s], yaw =
# berth heading +- 85 deg, surge U[1.5, 2.8] m/s along the bow (x the U_top ratio with vessel_scale on). Booked as its own
# class, never as formal; routed like a formal start (start -> alignment point -> centre). Same generator and draws.
KIND_HANDOVER = 7
KIND_NAMES[KIND_HANDOVER] = "speed_handover_mix"


def gate_in_pose(centre, heading, opening, scale, u_x, u_y, u_yaw):
    """Env-local start (x, y) and yaw of an inside-the-gate start-mix start (f60n10i30; pure Python)."""
    lo, hi = GATE_IN_X_REF_M
    xl = opening + (lo + (hi - lo) * u_x) * scale
    yl = (2.0 * u_y - 1.0) * GATE_IN_Y_REF_M * scale
    yaw_l = (2.0 * u_yaw - 1.0) * math.radians(GATE_IN_YAW_DEG)
    c, s = math.cos(heading), math.sin(heading)
    return (centre[0] + c * xl - s * yl, centre[1] + s * xl + c * yl), heading + yaw_l


def start_mix_kind(u, mode):
    """The start kind of the start-mix draw u (formal-curriculum training rows): near20 = near 20 / formal 80;
    f60n10i30 = near 10 / inside gate 30 / formal 60; f<F>n<N>h<H> = near N / speed handover H / formal F."""
    if mode == START_MIX_V2:
        if u < START_MIX_V2_NEAR:
            return KIND_NEAR
        if u < START_MIX_V2_NEAR + START_MIX_V2_IN:
            return KIND_GATE_IN
        return KIND_FULL
    if mode == START_MIX_V2B:                          # dock reward v2b: near 30 / formal 70
        return KIND_NEAR if u < START_MIX_V2B_NEAR else KIND_FULL
    shares = F.A.dock_handover_shares(mode)
    if shares is not None:
        _, near, handover = shares
        return KIND_NEAR if u < near / 100.0 else (KIND_HANDOVER if u < (near + handover) / 100.0 else KIND_FULL)
    return KIND_NEAR if u < START_MIX_SHARE else KIND_FULL


def near_pose(centre, heading, opening, scale, u_x, u_y, u_yaw):
    """Env-local start (x, y) and yaw of a near-door start-mix start (pure Python)."""
    lo, hi = NEAR_OUT_REF_M
    xl = opening - (lo + (hi - lo) * u_x) * scale
    yl = (2.0 * u_y - 1.0) * NEAR_Y_REF_M * scale
    yaw_l = (2.0 * u_yaw - 1.0) * math.radians(NEAR_YAW_DEG)
    c, s = math.cos(heading), math.sin(heading)
    return (centre[0] + c * xl - s * yl, centre[1] + s * xl + c * yl), heading + yaw_l


def handover_pose(centre, heading, opening, scale, u_x, u_y, u_yaw):
    """Env-local start (x, y) and yaw of a speed-handover start-mix start (pure Python)."""
    lo, hi = F.A.DOCK_HANDOVER_OUT_REF_M
    xl = opening - (lo + (hi - lo) * u_x) * scale
    yl = (2.0 * u_y - 1.0) * F.A.DOCK_HANDOVER_Y_REF_M * scale
    yaw_l = (2.0 * u_yaw - 1.0) * math.radians(F.A.DOCK_HANDOVER_YAW_DEG)
    c, s = math.cos(heading), math.sin(heading)
    return (centre[0] + c * xl - s * yl, centre[1] + s * xl + c * yl), heading + yaw_l


# T20261203-02 (D20261203-03 section 2, 42r1n): dock_curriculum 'formal' = no curriculum (every start formal), kept as a
# curriculum mode only so that dock_promote_by validation runs the SAME validation timetable as the curriculum group
# (record-only book: recorded, never promotes; GPT 5 'both groups interrupted alike')
CURR_MIX_FORMAL = (((KIND_FULL, 1.0),),)
CURR_OWN_FORMAL = (KIND_FULL,)
# the validation book's rule text (dock_promote_by validation; the shared CurriculumBook's default text is T-17's)
BOOK_RULE = ("T-20 docking curriculum (dock_curriculum on / inside / inside5): stage s draws its own start kind 60 / "
             "80 % (a11_docking.mix_table); promotion by the validation arena: 64 deterministic rows from the "
             "stage's own start kind, success = the referee's on time or late within time_factor (the plan's "
             "a11.curriculum.time_factor, default 1.5) x the scenario's FULL route standard time (every stage), two "
             "consecutive validations >= 48 / 64")
CURR_OWN_ON = (KIND_EASY, KIND_HALF, KIND_FULL)            # 'on' (c25267d): stage s promotes on kind s
# T-20 rw_dock_bowl (D20261201-06): Phi = 15 p_path + 5 f w(d), w = 1 - BOWL_DEPTH (d / R)^2; success + BOWL_BONUS x
# (1 - (d / R)^2); d = the own-state ESTIMATE's distance to the berth centre (the observation's channel 2 source), R =
# the referee's success circle (berth position tolerance, 2.5 m x s); d / R clipped to [0, 1]
BOWL_DEPTH = 0.6
BOWL_BONUS = 3.0
# T-20 dock_promote_by validation: the validation starts' own generator (the training draws are never consumed by a
# validation), seeded from the validation seed
VALIDATION_RNG_OFFSET = 120101


def danger_by_kind(values):
    """{kind: size} of the three dock_danger_values (inside and easy share the first; T-20: the 5 m kind too)."""
    a, b, c = (float(v) for v in values)
    return {KIND_INSIDE: a, KIND_EASY: a, KIND_MID5: a, KIND_HALF: b, KIND_FULL: c}


def mix_table(mode, top_full=False):
    """The stage mixes ((kind, share), ...) and the stages' own kinds of a dock_curriculum mode; ``top_full``
    (dock_top_mix full, T20261203-02 owner 12-03 20:05): the top stage draws every start full."""
    if mode == "inside":
        mix, own = CURR_MIX_INSIDE, CURR_OWN_INSIDE
    elif mode == "inside5":
        mix, own = CURR_MIX_INSIDE5, CURR_OWN_INSIDE5
    elif mode == "formal":                     # T20261203-02 (42r1n): one stage, every start formal
        return CURR_MIX_FORMAL, CURR_OWN_FORMAL
    else:
        mix, own = tuple(tuple((k, s) for k, s in enumerate(row)) for row in CURR_MIX), CURR_OWN_ON
    if top_full:
        mix = tuple(mix[:-1]) + (((KIND_FULL, 1.0),),)
    return mix, own


def draw_kind_from(mix, u, stage):
    """The start kind of a uniform draw u in [0, 1) at ``stage`` of the ((kind, share), ...) table ``mix``."""
    acc = 0.0
    for kind, share in mix[stage]:
        acc += share
        if u < acc:
            return kind
    return mix[stage][-1][0]


def mid5_pose(centre, heading, opening, scale, u_y, u_yaw):
    """Env-local start (x, y) and yaw of the middle start, 4 s outside the mouth (inside5; pure Python)."""
    xl = opening - CURR_MID5_OUT_REF_M * scale
    yl = (2.0 * u_y - 1.0) * CURR_MID5_Y_REF_M * scale
    ax = opening - ALIGN_OUTSIDE_REF_M * scale                          # the alignment point (berth axis)
    yaw_l = math.atan2(-yl, ax - xl) + (2.0 * u_yaw - 1.0) * math.radians(CURR_MID5_YAW_DEG)
    c, s = math.cos(heading), math.sin(heading)
    return (centre[0] + c * xl - s * yl, centre[1] + s * xl + c * yl), heading + yaw_l


def bowl_weight(d, radius):
    """w(d) = 1 - 0.6 (d / R)^2 with d / R clipped to [0, 1] (tensors or floats)."""
    q = torch.clamp(torch.as_tensor(d, dtype=torch.float64) / radius, 0.0, 1.0)
    return 1.0 - BOWL_DEPTH * q * q


def bowl_bonus(d, radius):
    """The success settlement bonus 3 (1 - (d / R)^2), d / R clipped to [0, 1] (float)."""
    q = min(1.0, max(0.0, float(d) / float(radius)))
    return BOWL_BONUS * (1.0 - q * q)


def curriculum_kind_inside(u, stage):
    """dock_curriculum inside: the start kind of a uniform draw u in [0, 1) at stage 0..3 (CURR_MIX_INSIDE)."""
    acc = 0.0
    mix = CURR_MIX_INSIDE[stage]
    for kind, share in mix:
        acc += share
        if u < acc:
            return kind
    return mix[-1][0]                    # float round-off of the shares' sum


def inside_pose(centre, heading, scale, u_x, u_y, u_yaw):
    """Env-local start (x, y) and yaw of an inside-the-berth start (pure Python)."""
    lo, hi = CURR_INSIDE_X_REF_M
    xl = (lo + (hi - lo) * u_x) * scale
    yl = (2.0 * u_y - 1.0) * CURR_INSIDE_Y_REF_M * scale
    yaw_l = (2.0 * u_yaw - 1.0) * math.radians(CURR_INSIDE_YAW_DEG)
    c, s = math.cos(heading), math.sin(heading)
    return (centre[0] + c * xl - s * yl, centre[1] + s * xl + c * yl), heading + yaw_l


def inside_speed(u, limits=CURR_INSIDE_SPEED_MPS):
    """Inward surge (m/s) of an inside start for a uniform draw u."""
    lo, hi = limits
    return lo + (hi - lo) * u


def curriculum_kind(u, stage):
    """0 easy / 1 half / 2 full for a uniform draw u in [0, 1) at curriculum stage 0..2."""
    a, b, _ = CURR_MIX[stage]
    return 0 if u < a else (1 if u < a + b else 2)


def promote(history, stage_kind):
    """True when the last 2 x CURR_BATCH outcomes (bools, on-time success) of starts of ``stage_kind`` both pass."""
    if len(history) < 2 * CURR_BATCH:
        return False
    last = history[-2 * CURR_BATCH:]
    return sum(last[:CURR_BATCH]) >= CURR_PASS and sum(last[CURR_BATCH:]) >= CURR_PASS


def curriculum_pose(kind, centre, heading, opening, scale, u_y, u_yaw):
    """Env-local start (x, y) and yaw of an easy (0) or half (1) start; pure Python (testable)."""
    if kind == 0:
        xl, yl = opening - CURR_EASY_OUT_REF_M * scale, (2.0 * u_y - 1.0) * CURR_EASY_Y_REF_M * scale
        yaw_l = (2.0 * u_yaw - 1.0) * math.radians(CURR_EASY_YAW_DEG)
    else:
        xl, yl = CURR_HALF_X_REF_M * scale, (2.0 * u_y - 1.0) * CURR_HALF_Y_REF_M * scale
        yaw_l = math.atan2(-yl, opening - xl) + (2.0 * u_yaw - 1.0) * math.radians(CURR_HALF_YAW_DEG)
    c, s = math.cos(heading), math.sin(heading)
    return (centre[0] + c * xl - s * yl, centre[1] + s * xl + c * yl), heading + yaw_l


class A11Docking(F.A11Family):
    carrier = "docking"
    d7_slot_offset = int(plans.STATIC_CAPACITY["docking"])

    def __init__(self, env, switches):
        super().__init__(env, switches)
        self.hold_on = switches["rw_dock_hold"] == "on"
        self.curriculum_mode = switches["dock_curriculum"]           # off / on (c25267d) / inside (B2) / inside5
        self.curriculum_on = self.curriculum_mode != "off"
        self.inside5_mode = self.curriculum_mode == "inside5"         # T-20: 'inside' + the 5 m kind
        self.inside_mode = self.curriculum_mode in ("inside", "inside5")   # the inside-berth kind and 5 draws per row
        self.danger_by_stage = switches.get("dock_danger_by_stage", "off") == "on"
        self.danger_values = F.A.read_dock_danger_values(env.cfg)           # (inside and easy, half, full)
        self.danger_table = danger_by_kind(self.danger_values)
        if self.hold_on and not self.progress_on:
            raise F.A.A11Error("rw_dock_hold on needs rw_progress_amp vnext (it acts on Phi = 20 p)")
        # T-20 (A11 v13): promotion count source, promotion route, bowl hold reward
        self.count_mode = switches.get("dock_promote_count", "journal")
        self.promote_by = switches.get("dock_promote_by", "training")
        self.bowl_on = switches.get("rw_dock_bowl", "off") == "on"
        if self.bowl_on and not self.hold_on:
            raise F.A.A11Error("rw_dock_bowl on needs rw_dock_hold on (it weights the hold part of Phi)")
        if self.count_mode != "journal" or self.promote_by != "training":
            if not self.curriculum_on:
                raise F.A.A11Error("dock_promote_count / dock_promote_by need a dock curriculum")
            if not (self.tiers5 and self.has_lines):
                raise F.A.A11Error("dock_promote_count / dock_promote_by need tiers5 (the referee tiers)")
        if self.promote_by == "validation" and self.count_mode != "referee":
            raise F.A.A11Error("dock_promote_by validation needs dock_promote_count referee")
        if self.promote_by == "validation" and switches.get("dock_promote_on", "on_time") != "success":
            raise F.A.A11Error("dock_promote_by validation needs dock_promote_on success (a validation success is the "
                               "referee's on time or late; D20261202-02 supplement 2)")
        # T20261203-02 (owner 12-03 20:05): dock_top_mix full = the top stage starts every episode full
        self.top_full = switches.get("dock_top_mix", "mixed") == "full"
        if self.top_full and self.curriculum_mode in ("off", "formal"):
            raise F.A.A11Error("dock_top_mix full needs dock_curriculum on / inside / inside5")
        mix_env = os.environ.get(START_MIX_ENV, "off") or "off"
        shares = F.A.dock_handover_shares(mix_env)              # refuses an unknown value; None for the fixed values
        if mix_env != "off" and (self.curriculum_mode not in ("off", "formal") or self.danger_by_stage):
            raise F.A.A11Error("%s %s needs dock_curriculum formal and dock_danger_by_stage off"
                               % (START_MIX_ENV, mix_env))
        self.start_mix = mix_env != "off" and self.curriculum_mode == "formal"   # 'off' (evaluation): no effect
        self.start_mix_mode = mix_env if self.start_mix else "off"
        self.handover_shares = shares if self.start_mix else None
        if self.start_mix:
            bad = F.A.dock_handover_problems(mix_env, switches, self.vessel)
            if bad:
                raise F.A.A11Error("; ".join(bad))
        self.mix_table, self.own_kinds = mix_table(self.curriculum_mode, self.top_full)
        kinds = 5 if self.inside5_mode else (4 if self.inside_mode else 3)
        if self.start_mix:
            kinds = (KIND_GATE_IN if self.start_mix_mode == START_MIX_V2 else KIND_NEAR) + 1
            if self.handover_shares is not None:
                kinds = KIND_HANDOVER + 1
            self.mix_rng = torch.Generator(device="cpu")
            self.mix_rng.manual_seed(int(getattr(env.cfg, "seed", 0) or 0) + START_MIX_RNG_OFFSET)
            classes = ("formal", "near_door") + (("inside_gate",) if self.start_mix_mode == START_MIX_V2 else ())
            if self.handover_shares is not None:
                classes += ("speed_handover",)
            self.start_code_book = {c: {"success": 0, "collision": 0, "timeout": 0, "other": 0}
                                    for c in classes}
            if self.start_mix_mode == START_MIX_V2:      # the brain's stop table: legal entries per start class
                for c in classes:
                    self.start_code_book[c]["entered"] = 0
            self.start_code_logged = 0
        self.curr_max_stage = len(self.mix_table) - 1
        self.ref_pending = [None] * self.n          # referee count: (on_time, success) of the row's settled episode
        self.bowl_paid = 0.0                        # rw_dock_bowl: settlement bonus paid (training episodes)
        self.bowl_paid_episodes = 0
        # validation arena (dock_promote_by validation): the shared T-17 book, kinds in stage order
        self.book = None
        self.validation_first = [None] * self.n
        self.val_rng = None
        if self.promote_by == "validation":
            from .._shared import a11_curriculum as CUR
            names = [KIND_NAMES[k] for k in self.own_kinds]
            formal = self.curriculum_mode == "formal"
            if formal:                               # a book needs two names; stage 0 is never left (record only)
                names = names + [KIND_NAMES[KIND_FULL] + "_record_only"]
            self.book = CUR.CurriculumBook(mix=None, promote_on="success", kind_names=names, rule=BOOK_RULE,
                                           record_only=formal)
            self.val_rng = torch.Generator(device="cpu")
            self.val_rng.manual_seed(int(CUR.VALIDATION_SEED) + VALIDATION_RNG_OFFSET)
        self.curr_stage = 0
        self.curr_history = {k: [] for k in range(kinds)}            # on-time success per finished episode
        self.curr_success = {k: [] for k in range(kinds)}            # success (on time or late) per finished episode
        # owner 2026-12-01 evening: dock_promote_on on_time (default, the rule before) | success
        self.promote_on = switches.get("dock_promote_on", "on_time")
        self.curr_promotions = []
        self.curr_starts = [0] * kinds
        self.curr_finished = 0                     # finished episodes counted by the curriculum (every kind)
        self.curr_logged = False
        self.curr_tiers = {k: {t: 0 for t in F.A.TIER_NAMES} for k in range(kinds)}   # settled tiers by start kind
        self.row_kind = [None] * self.n            # kind of the row's current episode start (None = not drawn)
        self.curr_rng = torch.Generator(device="cpu")
        self.curr_rng.manual_seed(int(getattr(env.cfg, "seed", 0) or 0) + 120101)
        n, f64 = self.n, dict(dtype=torch.float64, device=self.device)
        self.waypoints = torch.zeros((n, 3, 2), **f64)
        self.segment = torch.ones(n, dtype=torch.long, device=self.device)
        self.bow_prev = torch.zeros(n, **f64)
        self.entry_charged = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.entry_speed = torch.full((n,), math.nan, **f64)
        self.berth_centre = torch.zeros((n, 2), **f64)
        self.berth_heading = torch.zeros(n, **f64)
        self.berth_opening = torch.zeros(n, **f64)
        self.berth_half_width = torch.full((n,), float("inf"), **f64)
        self.price = torch.ones(n, **f64)            # actual route / full-start route (curriculum close starts)
        # dock reward v2c (总管 12-15): the behind-schedule charge's inputs (dock_r1_params lag_rate > 0)
        self.lag_full_total = torch.ones(n, **f64)   # the FORMAL full-start route length of the row's scenario
        self.lag_paid = torch.zeros(n, **f64)        # this episode's lag charge so far
        self.lag_paid_total, self.lag_episodes, self.lag_charged_episodes = 0.0, 0, 0
        verts = self.vertices
        self.bow_offset = float(verts[:, 0].max())
        self.scale = float(env._jd_scale)
        # WAM-V conversion (史进 12-21; tasks/_shared/dock_vessel_scale.py): None on the BlueBoat and with the switch off
        self.vscale, self.run_ratio, self.dwell_s = None, 1.0, 0.0
        self.near_speed, self.gate_in_speed, self.inside_speed_range = (NEAR_SPEED_MPS, GATE_IN_SPEED_MPS,
                                                                        CURR_INSIDE_SPEED_MPS)
        self.handover_speed = F.A.DOCK_HANDOVER_SPEED_MPS
        self.progress_by_s = PROGRESS_BY_S
        if switches.get("vessel_scale", "off") == "on" and not F.A.vessel_scale.is_reference(self.vessel):
            if switches.get("rw_dock_r1", "off") != "on":
                raise F.A.A11Error("vessel_scale on (docking) needs rw_dock_r1 on (its numbers are the converted ones)")
            DVS, self.dwell_s = F.A.dock_vessel_scale, float(F.A.referee.DWELL_S["docking"])
            self.vscale, self.run_ratio = DVS.dock_ratios(TM, F.A.referee, self.vessel, F.A.REFERENCE_VEHICLE,
                                                          self.dwell_s)
            self.near_speed = DVS.speed_range(NEAR_SPEED_MPS, self.vscale)
            self.gate_in_speed = DVS.speed_range(GATE_IN_SPEED_MPS, self.vscale)
            self.handover_speed = DVS.speed_range(F.A.DOCK_HANDOVER_SPEED_MPS, self.vscale)
            self.inside_speed_range = DVS.speed_range(CURR_INSIDE_SPEED_MPS, self.vscale)
            self.progress_by_s = PROGRESS_BY_S * self.run_ratio
        # T20261203-02 (D20261203-03 + D20261203-06): the 42r1 reward (tasks/docking/a11_dock_r1.py)
        self.r1 = None
        if switches.get("rw_dock_r1", "off") == "on":
            need = []
            if not self.progress_on:
                need.append("rw_progress_amp vnext (F replaces Phi)")
            if self.clawback:
                need.append("rw_progress_clawback off (F is kept at the end)")
            if self.hold_on or self.bowl_on:
                need.append("rw_dock_hold off and rw_dock_bowl off (H replaces them)")
            if not (self.tiers5 and self.has_lines):
                need.append("rw_terminal tiers5 (the outcome table)")
            if not self.astern_event_on:
                need.append("rw_astern_event vnext (success cap)")
            if self.dock_entry_on:
                need.append("rw_dock_entry off (D20261203-03 switch table)")
            if self.danger_by_stage:
                need.append("dock_danger_by_stage off (crash = -2 at every stage)")
            if need:
                raise F.A.A11Error("rw_dock_r1 on needs " + "; ".join(need))
            self.r1 = R1.DockR1(self, R1.check_params(getattr(env.cfg, R1.FIELD, None)),
                                vscale=self.vscale, run_ratio=self.run_ratio)
            # a non-finite (code 9) row is booked by the trainer as -rw_terminal_dangerous: it must be the 42r1 crash
            if abs(self.dangerous + float(self.r1.p["crash"])) > 1.0e-9:
                raise F.A.A11Error("rw_dock_r1 on needs rw_terminal_dangerous = -crash (%r; got %r): a code-9 row is "
                                   "a crash" % (-float(self.r1.p["crash"]), self.dangerous))
        self.r1_rows = []
        # dock reward v2c (总管 12-15, auto-stop v3 for 43): per start class, legal entries (the referee latch at the
        # end) and the route share reached by PROGRESS_BY_S, in SHARE_BINS bins, on the A11-START-OUTCOMES line
        self.lag_best_share = torch.zeros(self.n, dtype=torch.float64, device=self.device)
        if self.lag_on() and self.curriculum_on and getattr(self, "start_mix", False):
            for c in self.start_code_book:
                self.start_code_book[c].setdefault("entered", 0)
                self.start_code_book[c]["share%d" % SHARE_BINS] = [0] * (SHARE_BINS + 1)

    # ------------------------------------------------------------ geometry
    def _berth_local_x(self, xy, rows=None):
        c, h = self.berth_centre, self.berth_heading
        if rows is not None:
            c, h = c[rows], h[rows]
        return torch.cos(h) * (xy[:, 0] - c[:, 0]) + torch.sin(h) * (xy[:, 1] - c[:, 1])

    def _berth_local_y(self, xy):
        c, h = self.berth_centre, self.berth_heading
        return -torch.sin(h) * (xy[:, 0] - c[:, 0]) + torch.cos(h) * (xy[:, 1] - c[:, 1])

    # ------------------------------------------------------------ curriculum (training starts)
    def own_kind(self, stage):
        """The start kind whose on-time record promotes ``stage`` (c25267d: kind = stage)."""
        return self.own_kinds[stage]

    def curriculum_starts(self, host, start, yaw, berths, headings):
        """dock_curriculum: record the finished episodes' on-time outcome per start kind, promote, then draw this
        reset's start kinds; returns (start [n,2], yaw [n], inward speed [n] m/s) with the easy / half / inside rows
        replaced (full rows unchanged; speed 0 except inside starts). Mode 'on' draws and places exactly as c25267d
        (3 draws per row); 'inside' / 'inside5' draw 5 per row (kind, x, y, yaw, speed).
        T-20: dock_promote_count referee reads the referee tier settled for the row (ref_pending) instead of the sim
        result; dock_promote_by validation promotes only through the validation book (record_validation) and, while
        validating, starts every row at the current stage's own kind (draws from val_rng, never curr_rng)."""
        env = self.env
        if self.book is not None:
            self.curr_stage = self.book.stage                # the validation book promotes (dock_promote_by validation)
        for i in host:
            kind = self.row_kind[i]
            pending, self.ref_pending[i] = self.ref_pending[i], None
            if kind is None or self.validating:
                continue
            if self.count_mode == "referee":
                if pending is None:
                    continue                     # no settled episode (a reset without an episode end)
                ok, success = pending
            else:
                res = env.journal_episode_results[i] if i < len(env.journal_episode_results) else None
                if not res or int(res.get("task_episode", -1)) != int(env._jd_task_episode[i]) - 1:
                    continue                     # no result of the episode that just ended (never count one twice)
                success = bool(res.get("episode_success")) and res.get("time_to_success") is not None
                ok = success and float(res["time_to_success"]) <= float(self.standard[i])
            self.curr_history[kind].append(ok)
            self.curr_success[kind].append(success)          # owner 12-01 evening: on time OR late
            self.curr_finished += 1
            own = self.own_kind(self.curr_stage)
            passed = self.curr_success if self.promote_on == "success" else self.curr_history
            if (self.promote_by == "training" and kind == own and self.curr_stage < self.curr_max_stage
                    and promote(passed[kind], kind)):
                # B2: where each promotion happened (finished curriculum episodes, the own kind's count)
                self.curr_promotions.append({"to_stage": self.curr_stage + 1, "starts": list(self.curr_starts),
                                             "finished_episodes": self.curr_finished, "own_kind": KIND_NAMES[own],
                                             "own_kind_episodes": len(self.curr_history[kind]),
                                             "promote_on": self.promote_on})
                self.curr_stage += 1
                print("[DOCK-CURR] promotion %s" % (self.curr_promotions[-1],), flush=True)
        start = start.clone()
        yaw = yaw.clone()
        speed = torch.zeros(len(host), dtype=start.dtype, device=start.device)
        gen = self.val_rng if self.validating else self.curr_rng
        draws = torch.rand((len(host), 5 if self.inside_mode else 3), generator=gen).tolist()
        mix_draws = (torch.rand((len(host), 5), generator=self.mix_rng).tolist()
                     if self.start_mix and not self.validating else None)
        for k, i in enumerate(host):
            if self.validating:
                kind = self.own_kind(self.curr_stage)          # T-20 validation: the stage's own kind on every row
            elif self.curriculum_mode == "formal":
                kind = start_mix_kind(mix_draws[k][0], self.start_mix_mode) if mix_draws is not None else KIND_FULL
            elif self.top_full and self.curr_stage == self.curr_max_stage:
                kind = KIND_FULL                               # dock_top_mix full (the draw is still consumed)
            elif self.inside5_mode:
                kind = draw_kind_from(CURR_MIX_INSIDE5, draws[k][0], self.curr_stage)
            elif self.inside_mode:
                kind = curriculum_kind_inside(draws[k][0], self.curr_stage)
            else:
                kind = curriculum_kind(draws[k][0], self.curr_stage)
            self.row_kind[i] = kind
            if not self.validating:
                self.curr_starts[kind] += 1
                if self.book is not None and kind in self.own_kinds:     # start mix: near-door starts not booked
                    self.book.record_start(self.own_kinds.index(kind))
            if kind == KIND_FULL:
                continue
            b = berths[k]
            if kind == KIND_INSIDE:
                (x, y), a = inside_pose(b["center_xy"], float(headings[k]), self.scale, draws[k][1], draws[k][2],
                                        draws[k][3])
                speed[k] = inside_speed(draws[k][4], self.inside_speed_range)
            elif kind == KIND_NEAR:
                (x, y), a = near_pose(b["center_xy"], float(headings[k]), float(b["opening_x_m"]), self.scale,
                                      mix_draws[k][1], mix_draws[k][2], mix_draws[k][3])
                speed[k] = self.near_speed[0] + (self.near_speed[1] - self.near_speed[0]) * mix_draws[k][4]
            elif kind == KIND_GATE_IN:                         # dock reward v2 start mix: inside the gate
                (x, y), a = gate_in_pose(b["center_xy"], float(headings[k]), float(b["opening_x_m"]), self.scale,
                                         mix_draws[k][1], mix_draws[k][2], mix_draws[k][3])
                speed[k] = self.gate_in_speed[0] + (self.gate_in_speed[1] - self.gate_in_speed[0]) * mix_draws[k][4]
            elif kind == KIND_HANDOVER:
                (x, y), a = handover_pose(b["center_xy"], float(headings[k]), float(b["opening_x_m"]), self.scale,
                                          mix_draws[k][1], mix_draws[k][2], mix_draws[k][3])
                speed[k] = self.handover_speed[0] + (self.handover_speed[1] - self.handover_speed[0]) * mix_draws[k][4]
            elif kind == KIND_MID5:
                (x, y), a = mid5_pose(b["center_xy"], float(headings[k]), float(b["opening_x_m"]), self.scale,
                                      draws[k][2], draws[k][3])
            else:
                u_y, u_yaw = (draws[k][2], draws[k][3]) if self.inside_mode else (draws[k][1], draws[k][2])
                (x, y), a = curriculum_pose(kind, b["center_xy"], float(headings[k]), float(b["opening_x_m"]),
                                            self.scale, u_y, u_yaw)
            start[k, 0], start[k, 1], yaw[k] = x, y, a
        if not self.curr_logged:                 # one log line at the first draw (the run's log shows the mode)
            self.curr_logged = True
            print("[DOCK-CURR] mode %s stage %d first draw %d rows, starts by kind %s"
                  % (self.curriculum_mode, self.curr_stage, len(host),
                     {KIND_NAMES[k]: v for k, v in enumerate(self.curr_starts)}), flush=True)
        return start, yaw, speed

    def inside_positions(self, host):
        """Positions k in ``host`` whose new episode starts inside the berth (dock_curriculum inside): the env sets the
        referee's entry latch on them (a legal entry at t = 0)."""
        if self.start_mix_mode == START_MIX_V2:
            # dock reward v2 start mix (formal curriculum): the inside-the-gate starts get the same legal-entry latch
            return [k for k, i in enumerate(host) if self.row_kind[i] == KIND_GATE_IN]
        if not self.inside_mode:
            return []
        return [k for k, i in enumerate(host) if self.row_kind[i] == KIND_INSIDE]

    # ------------------------------------------------------------ B2: dangerous tier by start kind
    def ledger_kind(self, i):
        kind = self.row_kind[i]
        return KIND_NAMES.get(kind) if kind is not None else None

    def danger_value(self, i):
        if not self.danger_by_stage:
            return self.dangerous
        kind = self.row_kind[i]
        return self.danger_table[KIND_FULL if kind is None else kind]

    def settle(self, rows):
        super().settle(rows)
        if self.lag_on():                                       # dock reward v2c: record the episode's lag charge
            paid = self.lag_paid.detach().to("cpu").tolist()
            for i in rows:
                if self.last_outcome[i] is not None:
                    self.last_outcome[i]["lag_paid"] = float(paid[i])
                if not self.validating:
                    self.lag_paid_total += float(paid[i])
                    self.lag_episodes += 1
                    self.lag_charged_episodes += int(paid[i] > 0.0)
        if self.r1 is not None:
            # D20261203-03 outcome table: success score 60 -> 35 (standard -> extreme), crash -2, other 0
            for i in rows:
                out = self.last_outcome[i]
                if out is None:
                    continue
                value = self.r1.terminal_value(out["tier"], out.get("time_to_success_s"), self.lines[i])
                if self.tiers5:
                    self.terminal_now[i] = value
                out["value"] = value
                if self.history[i] and not self.validating and self.history[i][-1].get("tier") == out["tier"]:
                    self.history[i][-1]["value"] = value
        if self.bowl_on:
            # T-20 rw_dock_bowl: + 3 (1 - (d / R)^2) on an on-time / late settlement (d at the settling step)
            d = self.estimate_distance()
            radius = self.success_radius()
            for i in rows:
                out = self.last_outcome[i]
                if out is None or out["tier"] not in ("on_time", "late"):
                    continue
                bonus = bowl_bonus(float(d[i]), float(radius[i]))
                if self.tiers5:
                    self.terminal_now[i] += bonus
                out["value"] = float(out["value"]) + bonus
                out["bowl"] = {"d_m": float(d[i]), "radius_m": float(radius[i]), "bonus": bonus}
                if not self.validating:
                    self.bowl_paid += bonus
                    self.bowl_paid_episodes += 1
        if not self.curriculum_on:
            return
        for i in rows:
            kind = self.row_kind[i]
            out = self.last_outcome[i]
            if kind is None or out is None:
                continue
            out["start_kind"] = KIND_NAMES[kind]
            if self.validating:
                # T-20 validation arena: the row's FIRST validation episode, out of every training book
                if self.validation_first[i] is None:
                    self.validation_first[i] = dict(out)
                continue
            if self.start_mix:                                  # auto-stop v2: success counted on formal starts only
                end = {1: "success", 2: "collision", 3: "timeout"}.get(int(out.get("code", 0) or 0), "other")
                # dock reward v2b (GPT dockv2 review): with kext_table bing the auto-stop counts a success only when
                # the referee says on_time / late (the 丙 limit); a success event judged past the limit (the last
                # tick's window, T_ext < t <= the first tick >= T_ext) counts as 'other'. v1 / v2 unchanged
                if getattr(self, "kext_table", "v1") in F.A.KEXT_TABLES_ALL and end == "success" and \
                        out.get("tier") not in ("on_time", "late"):
                    end = "other"
                cls = "near_door" if kind == KIND_NEAR else ("inside_gate" if kind == KIND_GATE_IN else "formal")
                if kind == KIND_HANDOVER:
                    cls = "speed_handover"
                self.start_code_book[cls][end] += 1
                if self.start_mix_mode == START_MIX_V2:      # record: the referee's legal-entry latch at the end
                    self.start_code_book[cls]["entered"] += int(bool(self.env._jd_oracle.entered[i]))
                elif self.lag_on():                          # dock reward v2c: entries + route share by 18 s
                    book = self.start_code_book[cls]
                    book["entered"] += int(bool(self.env._jd_oracle.entered[i]))
                    book["share%d" % SHARE_BINS][share_bin(float(self.lag_best_share[i]))] += 1
                self.start_code_logged += 1
                if self.start_code_logged % START_LOG_EVERY == 0:
                    print("A11-START-OUTCOMES episodes=%d %s" % (self.start_code_logged,
                                                                 json.dumps(self.start_code_book, sort_keys=True)), flush=True)
            self.curr_tiers[kind][out["tier"]] += 1
            if self.count_mode == "referee":
                # T-20 (D20261202-02): the curriculum counts the referee tier of this settled episode
                self.ref_pending[i] = (out["tier"] == "on_time", out["tier"] in ("on_time", "late"))
            if self.book is not None and kind in self.own_kinds:
                self.book.record_outcome(self.own_kinds.index(kind), out["tier"])     # the validation pre-screen

    # ------------------------------------------------------------ T-20: bowl inputs
    def estimate_distance(self):
        """d per row (float64): the own-state ESTIMATE's distance to the berth centre (env origin), the source of the
        observation's channel 2 (env.journal_estimate, written by the last observation); the true COM before any
        observation."""
        est = getattr(self.env, "journal_estimate", None)
        if est is None:
            xy = self._com()
        else:
            xy = torch.as_tensor(est.position).to(device=self.device, dtype=torch.float64)
        return torch.linalg.vector_norm(xy, dim=-1)

    def success_radius(self):
        """R per row: the referee's position tolerance (the success circle, 2.5 m x s)."""
        return self.env._jd_oracle.pos_tol.to(device=self.device, dtype=torch.float64)

    # ------------------------------------------------------------ T-20: validation arena (dock_promote_by)
    def validation_limits(self, factor):
        """D20261202-02 supplement 2: per row, factor (default 1.5) x the FULL route's standard time (the referee's
        on-time line of the scenario, the same at every stage: NOT shortened by the remaining route); success inside the
        validation = the referee's success (on time or late) AND time to success <= this limit."""
        return (float(factor) * self.standard).detach().to("cpu").tolist()

    def begin_validation(self):
        if self.book is None:
            raise F.A.A11Error("a validation needs dock_promote_by validation")
        if self.validating:
            raise F.A.A11Error("a validation is already running")
        self.validating = True
        self.validation_first = [None] * self.n

    def end_validation(self):
        if not self.validating:
            raise F.A.A11Error("no validation is running")
        self.validating = False
        out = list(self.validation_first)
        self.validation_first = [None] * self.n
        self.ref_pending = [None] * self.n
        return out

    def reset_geometry(self, ids, geometry):
        """The berth frame of the new episodes (the scenario's berth record, the one the oracle is reset with)."""
        f64 = dict(dtype=torch.float64, device=self.device)
        start = torch.as_tensor(geometry["start"], **f64).reshape(-1, 2)
        yaw = torch.as_tensor(geometry["yaw"], **f64).reshape(-1)
        centre = torch.as_tensor(geometry["centre"], **f64).reshape(-1, 2)
        h = torch.as_tensor(geometry["heading"], **f64).reshape(-1)
        opening = torch.as_tensor(geometry["opening"], **f64).reshape(-1)
        self.berth_centre[ids] = centre
        self.berth_heading[ids] = h
        self.berth_opening[ids] = opening
        if "half_width" in geometry:
            self.berth_half_width[ids] = torch.as_tensor(geometry["half_width"], **f64).reshape(-1)
        u = torch.stack((torch.cos(h), torch.sin(h)), -1)
        align = centre + (opening - ALIGN_OUTSIDE_REF_M * self.scale).unsqueeze(-1) * u
        pts = torch.stack((start, align, centre), 1)
        latch_now = []
        if self.curriculum_on:
            # B2: an inside start's route is start -> centre (zero-length first segment, inner segment from the
            # reset); an easy start's first segment is only its lateral offset to the alignment point (its projection
            # never reaches 1 when the boat drives straight in: path progress stayed 0), so it is latched to the inner
            # segment at the reset as well. Fix in BOTH modes ('on' too since the commit after 3557c6d; coordinator
            # 2026-12-01: a bug, not a design; the c25267d 'on' behaviour of 42pc / 42pco is not kept)
            host = [int(v) for v in torch.as_tensor(ids).reshape(-1).tolist()]
            # dock reward v2: the inside-the-gate start-mix kind is routed as the B2 inside kind (start -> centre)
            inside = [k for k, i in enumerate(host) if self.row_kind[i] in (KIND_INSIDE, KIND_GATE_IN)]
            latch_now = [k for k, i in enumerate(host) if self.row_kind[i] in (KIND_INSIDE, KIND_EASY, KIND_NEAR,
                                                                                 KIND_GATE_IN)]
            if inside:
                pts[inside, 1] = start[inside]
        self.waypoints[ids] = pts
        total = torch.linalg.vector_norm(pts[:, 1:] - pts[:, :-1], dim=-1).sum(-1).clamp_min(1e-9)
        self.route_total[ids] = total
        # pilot: a curriculum close start is priced by the FULL-start route (spec 3: the denominator is always the
        # complete formal route), so the last metres are not over-paid; full starts: price 1
        full = torch.as_tensor(geometry.get("full_start", start), **f64).reshape(-1, 2)
        full_total = (torch.linalg.vector_norm(align - full, dim=-1)
                      + torch.linalg.vector_norm(centre - align, dim=-1)).clamp_min(1e-9)
        self.price[ids] = torch.clamp(total / full_total, max=1.0)
        self.lag_full_total[ids] = full_total                 # dock reward v2c: the reference pace's route
        self.lag_paid[ids] = 0.0
        self.lag_best_share[ids] = 0.0
        self.segment[ids] = 1
        if latch_now:
            rows = torch.as_tensor(ids, dtype=torch.long, device=self.device).reshape(-1)[latch_now]
            self.segment[rows] = 2
        bow = start + self.bow_offset * torch.stack((torch.cos(yaw), torch.sin(yaw)), -1)
        self.bow_prev[ids] = self._berth_local_x(bow, rows=ids)
        if self.r1 is not None:
            self.r1.reset(ids, full_total)
        self.entry_charged[ids] = False
        self.entry_speed[ids] = math.nan

    # ------------------------------------------------------------ outcome
    def outcome(self, i):
        result = self.env.journal_episode_results[i]
        success = bool(result["episode_success"])
        return success, (float(result["time_to_success"]) if success else None)

    # ------------------------------------------------------------ old terms (the bound reward's formulas)
    def before_inner(self):
        env = self.env
        return {"hold_prev": env._jd_hold_prev.clone(), "contact_prev": env._jd_contact_prev.clone(),
                "dist_prev": env._jd_dist_prev.clone()}

    def _shaping_inputs(self):
        from .journal_kernels import yaw_from_quat
        env = self.env
        pose = env.robot.data.root_link_pose_w.to(torch.float64)
        xy = pose[:, :2] - env.scene.env_origins[:, :2].to(torch.float64)
        distance = torch.linalg.vector_norm(xy, dim=-1)
        dock_dot = torch.cos(yaw_from_quat(pose[:, 3:7]) - env._jd_heading)
        speed = torch.linalg.vector_norm(env.robot.data.root_com_vel_w[:, :2].to(torch.float64), dim=-1)
        return distance, dock_dot, speed

    def old_terminal(self, snap):
        env, cfg = self.env, self.env.cfg
        oracle = env._jd_oracle
        if env._jd_reward_version == 1:
            success = cfg.reference_reward_success_bonus * oracle.conjunction.to(torch.float64)
        else:
            won = oracle.success & oracle.done
            hold = torch.where(won, torch.ones_like(oracle.dwell_s), env._journal_hold_fraction())
            success = (env._jd_hold_pay * (hold - snap["hold_prev"])
                       + float(cfg.docking_reward_success_payment) * won.to(torch.float64))
        contact_now = (env._jd_last_clear <= 0.0) | env._jd_d7_contact
        entry = contact_now & ~snap["contact_prev"]
        contact = (-cfg.reward_contact_entry_penalty * entry.to(torch.float64)
                   - cfg.reward_contact_dwell_penalty * contact_now.to(torch.float64))
        return success + contact

    def old_progress(self, snap):
        env, cfg = self.env, self.env.cfg
        distance, dock_dot, speed = self._shaping_inputs()
        braking = (cfg.reference_reward_braking_scale * torch.exp(-distance / cfg.reference_reward_braking_decay_m)
                   * torch.clamp(1.0 - speed / cfg.reference_reward_braking_speed_scale_mps, 0.0, 1.0))
        if env._jd_reward_version >= 3:
            dist_term = (float(cfg.docking_reward_progress_scale) * (snap["dist_prev"] - distance)
                         / cfg.reference_reward_distance_scale_m)
        else:
            dist_term = -distance / cfg.reference_reward_distance_scale_m
        return (dist_term + cfg.reference_reward_alignment_scale * dock_dot
                * torch.exp(-distance / cfg.reference_reward_alignment_decay_m) + braking)

    # ------------------------------------------------------------ new terms
    def _com(self):
        env = self.env
        return (env.robot.data.root_link_pose_w[:, :2] - env.scene.env_origins[:, :2]).to(torch.float64)

    def progress_now(self):
        com = self._com()
        a, b = self.waypoints[:, 0], self.waypoints[:, 1]
        e = b - a
        ll = (e * e).sum(-1)
        t = torch.where(ll > 0.0, ((com - a) * e).sum(-1) / ll.clamp_min(1e-30), torch.ones_like(ll))
        # pilot (GPT 12-01): the approach latches to the inner segment only inside the mouth aperture's lateral band,
        # so a boat beside the OUTER side wall is held at the alignment point's credit (no credit through the wall)
        inside_band = self._berth_local_y(com).abs() <= self.berth_half_width
        self.segment = torch.where((t >= 1.0) & inside_band, torch.full_like(self.segment, 2), self.segment)
        p, arc, _, _ = TM.line_progress(com, self.waypoints, self.segment)
        if self.r1 is not None:
            self.r1.potential(com, arc, self.route_total)
        p = p * self.price
        if self.hold_on:
            f = self.env._journal_hold_fraction().to(self.device, torch.float64)
            if self.bowl_on:                    # T-20 rw_dock_bowl: Phi = 15 p_path + 5 f w(d)
                f = f * bowl_weight(self.estimate_distance(), self.success_radius())
            p = (1.0 - HOLD_WEIGHT) * p + HOLD_WEIGHT * f
        # 42r4n (dock_r1_params circle_excl_s > 0): only a conjunction held that long restarts the circling sum
        excluded = (self.r1.circling_excluded() if self.r1 is not None
                    else self.env._jd_oracle.conjunction.to(self.device))
        return {"p": p, "progressed_m": arc, "excluded": excluded}

    def navigating(self):
        return ~self.env._jd_oracle.conjunction.to(self.device)

    def lag_on(self):
        return self.r1 is not None and float(self.r1.p["lag_rate"]) > 0.0

    def stage3_delta(self, snap, progress, done):
        delta = super().stage3_delta(snap, progress, done)
        if self.lag_on():
            # dock reward v2c (总管 12-15): the behind-schedule charge (a11_dock_r1.lag_step), not on hold ticks
            p = self.r1.p
            t = self.env.episode_length_buf.to(device=self.device, dtype=torch.float64) * self.control_dt
            standard = self.standard.to(device=self.device, dtype=torch.float64)
            if self.vscale is not None:           # WAM-V conversion: the pace covers the route in T_std - the 5 s dwell
                standard = standard - self.dwell_s
            charge = R1.lag_step(progress["progressed_m"], self.route_total, self.lag_full_total, standard, t,
                                 self.navigating(), self.lag_paid, float(p["lag_rate"]),
                                 float(p["lag_allow_m"]) * self.scale, float(p["lag_cap"]), float(self.control_dt))
            self.lag_paid = self.lag_paid + charge
            delta = delta - charge
            self.ep_terms["time"] += charge                    # booked with the time cost (record)
            share = (progress["progressed_m"].to(torch.float64) / self.route_total.clamp_min(1e-9)).clamp(0.0, 1.0)
            share = torch.where(t <= self.progress_by_s + 1e-9, share, torch.zeros_like(share))
            self.lag_best_share = torch.maximum(self.lag_best_share, share)
        return delta

    # ------------------------------------------------------------ 42r1 hooks (a11_family)
    def progress_potential(self, progress):
        if self.r1 is None:
            return super().progress_potential(progress)
        return self.r1.F

    def potential_fresh(self, phi_prev):
        if self.r1 is None:
            return phi_prev
        return self.r1.consume_fresh(phi_prev, float(self.gamma_tick))

    def post_settle(self, adjust, done):
        if self.r1 is None:
            return adjust
        t_now = self.env.episode_length_buf.to(device=self.device, dtype=torch.float64) * self.control_dt
        adjust = self.r1.after_settle(adjust, done.to(self.device), self.last_outcome, t_now)
        for i in done.nonzero().flatten().tolist():
            out = self.last_outcome[i]
            if out is not None and "dock_r1" in out and not self.validating:
                # D20261203-03 section 2 last item: one compact row per settled TRAINING episode (record only)
                self.r1_rows.append(R1.episode_row(out, KIND_NAMES.get(self.row_kind[i]) if self.row_kind[i] is not None
                                                   else None))
            if out is not None and "dock_r1" in out and self.history[i] and not self.validating:
                last = self.history[i][-1]
                if last.get("tier") == out.get("tier") and "dock_r1" not in last:
                    last["dock_r1"] = out["dock_r1"]
        return adjust

    def dock_entry_charge(self):
        env = self.env
        forward, _ = self.forward_and_yaw()
        bow = self._com() + self.bow_offset * forward
        lx = self._berth_local_x(bow)
        opening = self.berth_opening
        # pilot (GPT 12-01): only an inward crossing THROUGH the mouth aperture (lateral |y| <= half width)
        crossing = (~self.entry_charged & (self.bow_prev < opening) & (opening <= lx)
                    & (self._berth_local_y(bow).abs() <= self.berth_half_width))
        self.bow_prev = lx
        speed = torch.linalg.vector_norm(env.robot.data.root_com_vel_w[:, :2].to(torch.float64), dim=-1)
        charge = torch.where(crossing, TM.dock_entry_charge(speed, self.top_speed), torch.zeros_like(speed))
        self.entry_speed = torch.where(crossing, speed, self.entry_speed)
        self.entry_charged = self.entry_charged | crossing
        return charge

    def obstacle_h(self):
        from .journal_kernels import fan_angles
        env = self.env
        pose = env.robot.data.root_link_pose_w
        yaw = F.yaw_of(pose[:, 3:7])
        com = self._com()
        static_c, static_r = env._jd_wall_centers, env._jd_wall_radii
        static_on = torch.ones(static_r.shape, dtype=torch.bool, device=self.device)
        if getattr(env, "_appearing_bridge", None) is not None:
            static_c = torch.cat((static_c, env._appearing_centers), 1)
            static_r = torch.cat((static_r, env._appearing_radii), 1)
            static_on = torch.cat((static_on, env._appearing_visible), 1)
        angles = fan_angles(yaw, int(env.cfg.ray_count))
        directions = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
        hit = TM.first_hit_mask(com, directions, static_c.to(torch.float64), static_r.to(torch.float64),
                                float(env.cfg.ray_max_range_m), static_on)
        d7_vel = torch.zeros(env._d7_centers.shape, dtype=torch.float64, device=self.device)
        rows = env._d7_visible.any(dim=-1).nonzero().flatten().tolist()
        d7_vel = self.d7_velocities(d7_vel, rows, env._d7_visible.shape[1])
        centers = torch.cat((static_c.to(torch.float64), env._d7_centers.to(torch.float64)), 1)
        radii = torch.cat((static_r.to(torch.float64), env._d7_radii.to(torch.float64)), 1)
        velocity = torch.cat((torch.zeros(static_c.shape, dtype=torch.float64, device=self.device), d7_vel), 1)
        detected = torch.cat((hit, env._d7_visible), 1)
        return self.obstacle_intensity(com, yaw, centers, radii, velocity, detected)

    # ------------------------------------------------------------ B2: observation
    def dock_motion_obs(self, velocity):
        """obs_dock_motion: [surge / U_top, sway / U_top, yaw rate / r_max] of the own-state estimate, clipped to
        [-1, 1] (ppo_vnext_a11_terms.body_motion_features); [n, 3] float64."""
        if velocity is None:
            raise F.A.A11Error("obs_dock_motion needs the observation's own-state estimate est.velocity")
        v = torch.as_tensor(velocity).to(torch.float64)
        surge, sway, yaw_rate = TM.body_motion_features(v, self.top_speed, float(self.constants["r_max_rps"]))
        return torch.cat((surge, sway, yaw_rate), dim=-1)

    def summary(self):
        out = super().summary()
        curriculum = None
        if self.curriculum_on:
            kinds = sorted(self.curr_history)
            curriculum = {
                "mode": self.curriculum_mode, "stage": self.curr_stage, "max_stage": self.curr_max_stage,
                "kind_names": {k: KIND_NAMES[k] for k in kinds},
                "starts_by_kind": list(self.curr_starts),
                "promotions": list(self.curr_promotions),
                "finished_episodes_counted": self.curr_finished,
                "on_time_by_kind": {k: [sum(v), len(v)] for k, v in self.curr_history.items()},
                "success_by_kind": {k: [sum(v), len(v)] for k, v in self.curr_success.items()},
                "tiers_by_kind": {k: dict(v) for k, v in self.curr_tiers.items()},
                "promote_on": self.promote_on,
                "rule": "training episodes of the stage's own start kind, 2 x 64 each >= 48 %s "
                        "(pilot: no separate validation set)"
                        % ("on time" if self.promote_on == "on_time" else "successes (on time or late)")}
            if self.inside_mode:
                curriculum.update(
                    mix=[[[KIND_NAMES[k], s] for k, s in stage] for stage in self.mix_table],
                    own_kind_by_stage=[KIND_NAMES[k] for k in CURR_OWN_INSIDE],
                    inside_start={"x_ref_m": list(CURR_INSIDE_X_REF_M), "y_ref_m": CURR_INSIDE_Y_REF_M,
                                  "yaw_deg": CURR_INSIDE_YAW_DEG, "inward_speed_mps": list(self.inside_speed_range),
                                  "entry_latch": "set at the reset as a legal entry at t = 0 (referee and estimate "
                                                 "twin)", "progress_route": "start -> berth centre"})
            if self.top_full:
                curriculum["top_mix"] = "full (dock_top_mix: every top-stage training start is full)"
            if self.start_mix:
                curriculum["start_mix"] = {"env": START_MIX_ENV + "=near20", "share": START_MIX_SHARE,
                                           "out_m": list(NEAR_OUT_REF_M), "y_m": NEAR_Y_REF_M, "yaw_deg": NEAR_YAW_DEG,
                                           "speed_mps": list(self.near_speed), "start_outcomes": self.start_code_book}
                if self.start_mix_mode == START_MIX_V2:          # dock reward v2: 60 / 10 / 30
                    curriculum["start_mix"].update(
                        env=START_MIX_ENV + "=" + START_MIX_V2, share=START_MIX_V2_NEAR,
                        inside_gate={"share": START_MIX_V2_IN, "in_m": list(GATE_IN_X_REF_M), "y_m": GATE_IN_Y_REF_M,
                                     "yaw_deg": GATE_IN_YAW_DEG, "speed_mps": list(self.gate_in_speed),
                                     "entry_latch": "set at the reset as a legal entry at t = 0 (referee and "
                                                    "estimate twin)", "progress_route": "start -> berth centre"})
                if self.start_mix_mode == START_MIX_V2B:         # dock reward v2b: 70 / 30, no inside-gate
                    curriculum["start_mix"].update(env=START_MIX_ENV + "=" + START_MIX_V2B, share=START_MIX_V2B_NEAR)
                if self.handover_shares is not None:             # formal / near door / speed handover
                    curriculum["start_mix"].update(
                        env=START_MIX_ENV + "=" + self.start_mix_mode, share=self.handover_shares[1] / 100.0,
                        speed_handover={"share": self.handover_shares[2] / 100.0,
                                        "out_m": list(F.A.DOCK_HANDOVER_OUT_REF_M), "y_m": F.A.DOCK_HANDOVER_Y_REF_M,
                                        "yaw_deg": F.A.DOCK_HANDOVER_YAW_DEG, "speed_mps": list(self.handover_speed),
                                        "progress_route": "start -> alignment point -> centre"})
            curriculum["easy_start_progress"] = ("latched to the inner segment at the reset (both modes, since the "
                                                 "commit after 3557c6d)")
            if self.inside5_mode:
                curriculum.update(
                    mix=[[[KIND_NAMES[k], s] for k, s in stage] for stage in self.mix_table],
                    own_kind_by_stage=[KIND_NAMES[k] for k in CURR_OWN_INSIDE5],
                    mid5_start={"x": "opening - %.1f m x s" % CURR_MID5_OUT_REF_M, "y_ref_m": CURR_MID5_Y_REF_M,
                                "yaw": "bearing to the alignment point +- %.0f deg" % CURR_MID5_YAW_DEG,
                                "speed": "at rest", "progress_route": "start -> alignment point -> centre",
                                "danger_kind": "the first dock_danger_values number (inside / easy)"})
            if self.count_mode != "journal" or self.promote_by != "training":
                # T-20: record the counting source and the promotion route (absent = the rule before)
                curriculum["count"] = self.count_mode
                curriculum["promote_by"] = self.promote_by
                if self.count_mode == "referee":
                    curriculum["count_rule"] = ("on_time_by_kind / success_by_kind from the referee tier of each "
                                                "settled training episode (on_time; on_time or late)")
            if self.book is not None:
                # the numbers this run used (GPT round 2: the text follows the book, not the defaults)
                curriculum["rule"] = ("validation arena (T-20, DOCK_VALIDATION_RULE): %s at the stage's own start kind"
                                      % ("recorded only, never promotes (dock_curriculum formal)" if self.book.record_only
                                         else "%d consecutive validation(s) each >= %d / 64 %s" % (
                                             self.book.promote_streak, self.book.promote_min,
                                             "successes (on time or late)" if self.book.promote_on == "success"
                                             else "on time"))
                                      + ("; a validation at every interval (validate always; top stage recorded only)"
                                         if self.book.validate_at_top else ""))
                curriculum["validation"] = dict(self.book.summary(),
                                                validation_episodes_started=self.validation_started)
        out["docking"] = {"alignment_point": "berth axis, %.1f m x s outside the mouth line" % ALIGN_OUTSIDE_REF_M,
                          "reward_version": int(self.env._jd_reward_version), "bow_offset_m": self.bow_offset,
                          "entries_charged": int(self.entry_charged.sum()),
                          "hold_in_potential": self.hold_on, "hold_weight": HOLD_WEIGHT if self.hold_on else 0.0,
                          **({} if not self.bowl_on else {"bowl": {
                              "phi": "15 p_path + 5 f w(d), w = 1 - %.1f (d / R)^2" % BOWL_DEPTH,
                              "bonus": "+%.0f (1 - (d / R)^2) at an on-time / late settlement" % BOWL_BONUS,
                              "d": "own-state estimate distance to the berth centre (observation channel 2 source; "
                                   "the last observation's estimate)",
                              "radius": "referee position tolerance (success circle)", "d_over_r_clip": [0.0, 1.0],
                              "bonus_paid_total": round(self.bowl_paid, 6),
                              "bonus_paid_episodes": self.bowl_paid_episodes}}),
                          "curriculum": curriculum,
                          "obs_dock_motion": None if not self.dock_motion else {
                              "numbers": ["surge / U_top", "sway / U_top", "yaw rate / r_max"],
                              "source": "own-state estimate est.velocity (journal_estimates)", "clip": [-1.0, 1.0],
                              "u_top_mps": self.top_speed, "r_max_rps": float(self.constants["r_max_rps"]),
                              "order": "after the clock"},
                          "danger_by_stage": None if not self.danger_by_stage else {
                              "values": list(self.danger_values),
                              "by_kind": {KIND_NAMES[k]: v for k, v in self.danger_table.items()},
                              "code9_replacement": "-rw_terminal_dangerous (= -%g, the trainer's; every start kind)"
                                                   % self.dangerous}}
        out["dock_r1"] = None if self.r1 is None else {"version": R1.R1_VERSION, "params": dict(self.r1.p),
                                                       "module": "tasks/docking/a11_dock_r1.py",
                                                       "episode_columns": list(R1.ROW_COLUMNS),
                                                       "episodes": list(self.r1_rows),
                                                       # D20261203-06 2: each part's V paid at most once per episode
                                                       # (v_back keep): episodes breaking it (must be 0)
                                                       "v_paid_more_than_once": sum(
                                                           1 for r in self.r1_rows if r[12] > 1),
                                                       # the same check per tick, every row incl. validation-cut ones
                                                       "v_double_paid_ticks": int(self.r1.v_double_paid_ticks)}
        if self.lag_on():                                       # dock reward v2c: the behind-schedule charge (record)
            out["dock_r1"]["lag"] = {"paid_total": self.lag_paid_total, "training_episodes": self.lag_episodes,
                                     "charged_episodes": self.lag_charged_episodes,
                                     "reference": "min(own route, formal full-start route / T_std x t); not on hold "
                                                  "ticks; > lag_allow_m x scale behind pays lag_rate x dt, cap lag_cap"}
        if self.vscale is not None:                             # WAM-V conversion 12-21: every number before / after
            hw = [float(v) for v in self.berth_half_width.tolist() if math.isfinite(float(v))]
            out["vessel_scale"] = dict(
                self.vscale.summary(), run_time_ratio=self.run_ratio, dwell_s=self.dwell_s,
                dock_r1={k: dict(v) for k, v in self.r1.scale_record.items()},
                gate_soft_m_now=[F.A.dock_vessel_scale.GATE_SOFT_HALF_WIDTHS * f(hw) for f in (min, max)] if hw else None,
                near_speed_mps={"small": list(NEAR_SPEED_MPS), "value": list(self.near_speed)},
                progress_by_s={"small": PROGRESS_BY_S, "value": self.progress_by_s},
                lag_pace="formal full-start route / (T_std - dwell) (small boat: / T_std)")
            if self.handover_shares is not None:
                out["vessel_scale"]["handover_speed_mps"] = {"small": list(F.A.DOCK_HANDOVER_SPEED_MPS),
                                                             "value": list(self.handover_speed)}
            if self.lag_on():
                out["dock_r1"]["lag"]["reference"] = ("min(own route, formal full-start route / (T_std - %g s) x t); not on "
                                                      "hold ticks" % self.dwell_s)
        return out


def build(env):
    return F.build(env, A11Docking)
