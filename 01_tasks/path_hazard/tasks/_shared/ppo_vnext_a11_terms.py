"""A11 stage 3: the per-step reward terms and observation normalisers of the PPO reward v-next, as pure functions
(spec reward_audit_20261112/SPEC_ppo_reward_v_next_20261125.md sections 3, 5, 8, 11, 15, 16; todo A11 steps 2 and 4).

This module is the formula layer. Stage 3 wiring (RESULT_ppo_reward_impl_stage3_wiring_20261126.md): SWITCHES3 is
merged into the switch table of tasks/_shared/ppo_vnext_a11.py (default = old, first value), the hazard_nav reward
wrapper / observation hook (tasks/hazard_nav/a11_hazard_nav.py) call these functions; the line-task progress
(line_progress, owner answer 2: nearest point on the current or the previous segment) and the path-hazard detour
(trapezoid_detour, answer 11: A12's 45-degree trapezoid) are formula-only (no line-task carrier is wired yet).

Every per-step penalty follows spec 5: charge = cap x h x dt / T_ext with h in [0, 1], dt the physical time of the step
(one 60 Hz control tick) and T_ext the episode's applied extreme time, so a term never exceeds its cap over an episode
that ends by T_ext (tiers5). Units: metres, seconds, radians, m/s, rad/s. Raw reward units (before the trainer's scale).

Tensor functions take ``torch`` tensors (float64 recommended) and are shape-generic over a leading batch dimension;
scalar references (suffix _ref) exist for the tests. No simulator import; torch is imported lazily by the tensor code.
"""
from __future__ import annotations

import math

TERMS_VERSION = "a11-vnext-stage3-terms-v8"     # v8 (2026-12-03, T20261203-02): rw_dock_r1, dock_top_mix switch values only; v7 (2026-12-02, D20261202-05): rw_progress_clawback safe_half
# (earlier:      # v6 (2026-12-01, B2): docking switch values only (SWITCHES3:
#                                                 dock_curriculum 'inside', obs_dock_motion, dock_danger_by_stage);
#                                                 no formula changed; v2: spec 17 long-astern event (AsternEvent); v3: spec 17 item 8
#                                                 failure-tier refund (AsternEvent.carry / refund) + obs_frames
#                                                 interpolating re-projection (reproject_ray_frame mode 'interp');
#                                                 v4 (2026-11-27): spec 19 rw_obstacle hint1 (ObstacleHint) + obs_frames
#                                                 per-vessel frame offsets (FRAME_OFFSETS_S) + default re-projection
#                                                 'interp_fill'; v5 (2026-11-27): spec 21 rw_obstacle hint2 (the
#                                                 calibration's candidate S0.5: hint1's distance zone max-combined
#                                                 with an own-speed time zone; hint2_* functions)

# switches the wiring will add (spec 2 table, 8, 15); first value = old (default)
SWITCHES3 = {
    "rw_progress_amp": ("old", "vnext"),        # spec 3 + 16.1: Phi = 20 p, p clipped to [0, 1]
    # spec 3: Phi(next) = 0 on the step a TRUE episode end happens; safe_half (D20261202-05, 42q7, docking only):
    # as on, but a SAFE FAILURE gets gamma x Phi(end) / 2 back on its settlement tick (it keeps half its progress)
    "rw_progress_clawback": ("off", "on", "safe_half"),
    "rw_time_cost": ("old", "vnext"),           # spec 5.1: old slow fee + early-arrival bonus out, cap 2 in
    # spec 5.2: old ray-log proximity term out, time-to-contact term in (vnext) or the spec-19 distance hint (hint1,
    # owner 2026-11-27; R/RESULT_obstacle_hint_calibration_20261127.md) or hint1 + the own-speed time zone (hint2,
    # spec 21, controller 2026-11-27: the calibration's S0.5, for the B11 contrast training)
    "rw_obstacle": ("old", "vnext", "hint1", "hint2"),
    "rw_astern": ("old", "vnext"),              # spec 5.3: old 0.05 x negative throttle^2 out, astern distance term in
    "rw_circle": ("off", "on"),                 # spec 5.4: circling term (cap 1)
    "rw_offline": ("off", "on"),                # spec 5.5: off-the-line term (cap 1; path following / path hazard)
    "obs_sk_timer": ("off", "on"),              # spec 8: station keeping, seconds since the first entry / 80
    "obs_speed_norm": ("fixed2", "vessel_top"),     # spec 8 (11-26): surge / sway divided by U_top instead of 2.0
    "obs_yawrate_norm": ("fixed", "vessel_rmax"),   # spec 15: yaw rate divided by the measured r_max
    # stage 3 wiring part 2 (not in the spec-2 table; spec 5 lists the caps, spec 11 the rules): default old
    "rw_sk_window": ("off", "on"),              # spec 11 station keeping: a+20 .. a+80 window charge (cap 2)
    "rw_dock_entry": ("off", "on"),             # spec 11 docking: first berth-mouth crossing speed charge (cap 1)
    # spec 17 (owner 2026-11-26 evening, option 丙): long-astern EVENT penalty (15 at the first crossing, then 0.3 per
    # 1 % of the direct-run time, cap 30 per episode); the spec-5.3 small astern term (rw_astern) stays separate
    "rw_astern_event": ("off", "vnext"),
    # docking pilot (owner 2026-12-01; GPT_docking_reward_answer_20261201.md): the hold fraction f = referee dwell / 5 s
    # joins the progress potential, Phi = 20 (0.75 p_path + 0.25 f) = 15 p_path + 5 f (needs rw_progress_amp vnext)
    "rw_dock_hold": ("off", "on"),
    # docking pilot: spec 10 easy-to-hard TRAINING starts (easy 2 m x s outside the mouth, half way, full); the
    # evaluator never sets it (not an observation switch), so exam starts are the formal ones.
    # B2 (owner 2026-12-01, taskbook B2 item 2): 'inside' = four start kinds / four stages, inside-the-berth first
    # (tasks/docking/a11_docking.py CURR_MIX_INSIDE); 'on' stays the three-stage c25267d curriculum bit for bit
    # 'formal' (T20261203-02, 42r1n): every start the formal one; with dock_promote_by validation the validation pauses
    # run on the curriculum group's timetable and are only recorded (record-only book, no promotion)
    "dock_curriculum": ("off", "on", "inside", "inside5", "formal"),
    # B2 item 1: docking observation + [surge / U_top, sway / U_top, yaw rate / r_max] of the own-state ESTIMATE (the
    # same est.velocity the classical controllers get), appended after the clock (OBSERVATION switch: the evaluator
    # reproduces it, scripts/a11_eval_policy_io.py)
    "obs_dock_motion": ("off", "on"),
    # path following line reward / observation (owner 2026-12-07; tasks/path_following/a11_path_following.py)
    "rw_line": ("off", "on"),
    # iceberg / ring / forced crossing (owner 2026-12-09; tasks/hazard_nav/a11_route.py); training only.
    # max (2026-12-10, 总管, ledger 14 GPT item 2): as on, but progress pays only a new running maximum, the gate pays once
    # and is never taken back, and the filled route field seals the gaps narrower than the beam (fortress item 5)
    "rw_route": ("off", "on", "max"),
    "route_starts": ("off", "on"),
    "obs_line": ("off", "on"),
    # B2 item 3 (spec 12.2 'light first, then heavy'): the dangerous tier by the episode's curriculum start kind,
    # inside / outside the mouth 20, half way 40, full 60 (training reward only; needs dock_curriculum and tiers5)
    "dock_danger_by_stage": ("off", "on"),
    # owner 2026-12-01 evening: what passes the curriculum promotion test (the stage's own start kind, last 2 x 64
    # each >= 48): on_time (default, the rule before) or success (on time OR late); training only
    "dock_promote_on": ("on_time", "success"),
    # T20261201-17 (spec 10; D20261201-04 + supplements): easy-to-hard TRAINING starts on the reference route (rem25 /
    # rem50 / full) promoted by a deterministic validation on seed 11003 (tasks/_shared/a11_curriculum.py); forced
    # crossing, ring and iceberg only (ppo_vnext_a11.CURRICULUM_TASKS); needs tiers5 and rw_progress_amp vnext;
    # training only (the evaluation refuses it)
    "curriculum": ("off", "on"),
    # what a validation episode counts as for the promotion: success (on time OR late; default, owner 12-01 evening)
    # or on_time; only with curriculum on
    "curriculum_promote_on": ("success", "on_time"),
    # T20261201-20 (D20261202-02; docking 42q6), training only, defaults = the behaviour before:
    # dock_curriculum 'inside5' = 'inside' + a start 4 s outside the mouth, halfway between '2 s outside' and 'half way'
    # dock_promote_count: what the curriculum's success / on-time counts read: the sim's own episode result (journal,
    # the rule before) or the referee tier of the settled episode (referee: on_time / late only)
    "dock_promote_count": ("journal", "referee"),
    # dock_promote_by: promotion by the training episodes (the rule before) or by the trainer's deterministic
    # validation arena (T-17's ValidationGate: seed 11003, calm, D7 / appearing at D0, two consecutive >= 48 / 64)
    "dock_promote_by": ("training", "validation"),
    # rw_dock_bowl (D20261201-06; R/RESULT_dock_bowl_ledger_20261201.md): the hold part of Phi weighted by depth
    # w(d) = 1 - 0.6 (d / R)^2 and a success settlement bonus + 3 (1 - (d / R)^2) (on time / late only)
    "rw_dock_bowl": ("off", "on"),
    # dock_circle_rule (D20261202-05 supplement 2, 42q7): the circling rule's progress record (the event that restarts
    # the same-direction turn sum) needs a new episode high by 0.5 hull lengths (old) or 1.5 (record_1p5L: a boat
    # spinning while it creeps forward is no longer reset once per turn); training only
    "dock_circle_rule": ("old", "record_1p5L"),
    # rw_dock_r1 (T20261203-02; D20261203-03 + D20261203-06): the 42r1 docking reward, F = A + B + C + D + E + H
    # (0..50) replaces Phi, + the speed parts V, the hold heading pay, the outcome table (tasks/docking/a11_dock_r1.py);
    # its numbers from env cfg dock_r1_params (trainer --a11-dock-r1-params); training only
    "rw_dock_r1": ("off", "on"),
    # dock_top_mix (T20261203-02, owner 2026-12-03 20:05): the docking curriculum's top stage draws its table mix (mixed;
    # inside5 = 80 % full / 20 % half) or every start full (full); training only
    "dock_top_mix": ("mixed", "full"),
    # kext_table (task 11, 史进 12-15 via 总管; = the dock reward v2b switch 70c559a without its training-only v2): the k
    # table of EVERY A11 line of the run. v1 (default) = the referee's pinned table (d696b50e, the rule before); bing =
    # the 丙 table referee_kext_bing_v1.json (2397dd92): the tiers5 episode end, the verdict, the success score, the
    # per-second charges AND the clock observation; the evaluation carries it too (scripts/a11_eval_policy_io v8:
    # --a11-kext-table bing; the exam's clock and the certificate verdict on the same table), so training and exam see
    # the identical observation. path_hazard only on this line
    # WAM-V conversion (史进 12-21 via 总管): wamv = referee_kext_wamv_v2.json (65e58fe1, WAM-V only). vessel_scale on =
    # the per-vessel conversion (tasks/_shared/vessel_scale.py); a no-op on the BlueBoat; training only
    "kext_table": ("v1", "bing", "wamv"),
    "vessel_scale": ("off", "on"),
    # rw_pillar_warn (task 11 = the harbour obs57 rule, harbour line 85ec18a / 8321afe, cap 4): the rw_obstacle vnext term
    # becomes the warning: -WARN_RATE x h per second, at most WARN_CAP per episode, h = max(contact (spec 5.2,
    # unchanged), edge WARN_EDGE_WEIGHT x (1 - clip(d / WARN_EDGE_BAND_M))^2) over the family's detected disks (path
    # hazard: every column its rays can see, as rw_obstacle vnext); training only; needs rw_obstacle vnext
    "rw_pillar_warn": ("off", "on"),
    # rw_task11 (第 11 题奖励 v2 page 44a5bf05, 史进 12-15 via 总管): path hazard's task-11 reward. Progress = the plain
    # difference of Phi = -c x (route left) on the detour route, c = 20 / route length (no discount, no claw-back, Phi
    # not reset at the end); 4 gates + 3 once each; arrival 65 at T_direct + dwell -> 60 at T_std -> 50 at T_ext, linear
    # (past T_ext = failure: the referee's verdict); safe failure -15; behind-schedule charge TASK11_LAG_RATE per second
    # while the boat is more than TASK11_LAG_MARGIN_M behind L x clip((t - TASK11_GRACE_S) / (T_ext - TASK11_GRACE_S),
    # 0, 1) on the SAME route, at most TASK11_LAG_CAP per episode; rw_circle cap TASK11_CIRCLE_CAP. Every charge is kept
    # in a success too. Needs tiers5, rw_progress_amp vnext, claw-back off, rw_route off, kext_table bing; training only
    "rw_task11": ("off", "on"),
    # rw_task11_lag (task 11 v3, 12-15 via 总管, = the narrow gate's rw_fc_lag std1): which behind-schedule charge rw_task11
    # uses. v2 = the TASK11_LAG_* rule above (against T_ext, 4 m, 0.3 / s, cap 10); std1 = against T_std: the schedule wants
    # (route - goal radius) x clip((t - 2 s) / (T_std - 2 s), 0, 1) metres, behind by more than 3 m costs 1.5 / s, at most
    # 40 per episode, kept in a success; t = the clock the policy observes (a route start's offset included)
    "rw_task11_lag": ("v2", "std1"),
}
DEFAULTS3 ={name: values[0] for name, values in SWITCHES3.items()}
WARN_RATE_PER_S = 0.2                           # rw_pillar_warn: charge per second at h = 1 (raw units)
WARN_CAP = 4.0                                  # rw_pillar_warn: per-episode cap (raw units; 史进 12-13 option 戊 / task 11)
WARN_EDGE_BAND_M = 0.5                          # rw_pillar_warn: edge term starts at hull-to-pillar clearance 0.5 m
WARN_EDGE_WEIGHT = 0.5                          # rw_pillar_warn: edge term = 0.5 at clearance 0
# rw_task11 (第 11 题奖励 v2 page, 史进 12-15)
TASK11_PROGRESS = 20.0                          # start -> goal along the route
TASK11_GATE = 3.0                               # each of the 4 gates (the 4th = the goal), once
TASK11_LATE_DROP = 15.0                         # segment 3 (12-16): a success judged late gets this much less (45 just past T_std, 35 at T_ext)
TASK11_ARRIVE = (65.0, 60.0, 50.0)              # at T_direct + dwell, T_std, T_ext (linear between; 65 before)
TASK11_SAFE_FAILURE = -15.0
TASK11_GRACE_S = 5.0                            # schedule: still for the first 5 s
TASK11_LAG_MARGIN_M = 4.0                       # schedule: behind by more than 4 m counts
TASK11_LAG_RATE = 0.3                           # per second behind
TASK11_LAG_CAP = 10.0                           # per episode
TASK11_STD_START_S = 2.0                        # rw_task11_lag std1: schedule still for the first 2 s
TASK11_STD_MARGIN_M = 3.0                       # std1: behind by more than 3 m counts
TASK11_STD_RATE = 1.5                           # std1: per second behind (12-16: 0.5 -> 1.5, for the continuation run)
TASK11_STD_CAP = 40.0                           # std1: per episode (12-16: 15 -> 40; at 1.5 / s the old cap was full after 10 s; a timeout, 15 + 40, stays below a crash, 60)
TASK11_CIRCLE_CAP = 6.0                         # the rw_circle cap under rw_task11 (spec-5 formula, cap 1 -> 6)

PROGRESS_AMPLITUDE = 20.0                       # spec 3: Phi = 20 p (whole route = 20)
CAPS = {"time": 2.0, "obstacle": 2.0, "astern": 2.0, "circle": 1.0, "offline": 1.0,     # spec 5 table
        "sk_window": 2.0, "dock_entry": 1.0}
CAP_TOTAL = 11.0                                # spec 5: sum of the caps
TTC_STOP_MULTIPLE = 2.0                         # spec 5.2: h_contact = clip(1 - tau / (2 t_stop), 0, 1)^2
EDGE_WEIGHT = 0.1                               # spec 5.2: h_edge = 0.1 (1 - clip(d / (0.20 m x s), 0, 1))^2
EDGE_BAND_REF_M = 0.20
ASTERN_SPEED_FRACTION = 0.03                    # spec 5.3 / 总待办 1.7: astern below -0.03 U
ASTERN_FREE_L = 0.5                             # spec 5.3: the first 0.5 L of astern distance is free
CIRCLE_PROGRESS_L = 0.5                         # spec 5.4: a progress record 0.5 L beyond the previous one
FULL_TURN = 2.0 * math.pi
SK_GRACE_S = 20.0                               # spec 11 station keeping: a .. a+20 not penalised
SK_HOLD_END_S = 80.0                            # spec 11: success settled at a+80
SK_WINDOW_S = SK_HOLD_END_S - SK_GRACE_S        # 60 s window, charge 2 x min(1, (r / R)^2) x dt / 60
DOCK_ENTRY_SPEED_FRACTION = 0.25                # spec 11 docking: one-time min(1, max(0, v / (0.25 U) - 1)^2)
SPEED_SCALE_FIXED_MPS = 2.0                     # the current divisor (tasks/_shared/obs_superset.SPEED_SCALE_MPS)


class TermsError(ValueError):
    """A stage-3 term was called with inputs outside its definition."""


def check_switch3(name, value):
    if name not in SWITCHES3:
        raise TermsError("unknown A11 stage-3 switch %r" % (name,))
    if value not in SWITCHES3[name]:
        raise TermsError("%s must be one of %r (got %r)" % (name, SWITCHES3[name], value))
    return value


def _torch():
    import torch
    return torch


# ------------------------------------------------------------------ spec 5: the common charge
def step_charge(cap, h, dt_s, extreme_time_s):
    """Spec 5: cap x h x dt / T_ext (works on floats and on tensors)."""
    return cap * h * dt_s / extreme_time_s


# ------------------------------------------------------------------ spec 3 + 16.1: progress potential
def progress_fraction(remaining_m, start_remaining_m):
    """Spec 3 / 16.1 obstacle class: p = 1 - remaining / start_remaining, clipped to [0, 1] (tensor).
    ``remaining`` = the obstacle-avoiding shortest-path length to the goal from the current position (the straight
    line where there is no obstacle), ``start_remaining`` = the same at the official start. A non-finite remaining
    (geodesic field fallback) gives NaN: the caller must hold Phi there (spec 3, no jump)."""
    torch = _torch()
    remaining = torch.as_tensor(remaining_m, dtype=torch.float64)
    start = torch.as_tensor(start_remaining_m, dtype=torch.float64, device=remaining.device)
    p = torch.clamp(1.0 - remaining / start.clamp_min(1.0e-9), min=0.0, max=1.0)
    return torch.where(torch.isfinite(remaining), p, torch.full_like(p, math.nan))


def progress_fraction_ref(remaining_m, start_remaining_m):
    if not math.isfinite(remaining_m):
        return math.nan
    return min(1.0, max(0.0, 1.0 - remaining_m / max(start_remaining_m, 1.0e-9)))


def potential(p, amplitude=PROGRESS_AMPLITUDE):
    """Spec 3: Phi = 20 p."""
    return amplitude * p


def progress_reward(phi_prev, phi_next, gamma_tick, true_end, clawback):
    """Spec 3: gamma Phi(s') - Phi(s) per control tick, gamma = the tick discount (the PPO discount ** (1 / hold
    ticks); spec 6: the hold's ticks merged with physical-time discounting, so the merged sum telescopes to
    gamma_ppo Phi(end of hold) - Phi(start of hold)). With ``clawback`` on, Phi(s') = 0 on rows where ``true_end``
    (success, collision, out of bounds, the extreme time under tiers5). NaN phi_next (geodesic fallback) holds Phi
    (Phi(s') = Phi(s), so the row pays (gamma - 1) Phi(s), the ordinary potential drift, and no jump). Returns
    (reward, phi_after) with phi_after the value to store for the next tick."""
    torch = _torch()
    prev = torch.as_tensor(phi_prev, dtype=torch.float64)
    nxt = torch.as_tensor(phi_next, dtype=torch.float64, device=prev.device)
    end = torch.as_tensor(true_end, dtype=torch.bool, device=prev.device)
    held = ~torch.isfinite(nxt)
    nxt = torch.where(held, prev, nxt)
    if clawback:
        target = torch.where(end, torch.zeros_like(nxt), nxt)
    else:
        target = nxt
    reward = float(gamma_tick) * target - prev
    return reward, nxt


def progress_reward_ref(phi_prev, phi_next, gamma_tick, true_end, clawback):
    if not math.isfinite(phi_next):
        phi_next = phi_prev
    target = 0.0 if (clawback and true_end) else phi_next
    return gamma_tick * target - phi_prev, phi_next


# ------------------------------------------------------------------ spec 5.1: time cost
def time_cost_h(navigating):
    """Spec 5.1: h = 1 while navigating (not in the station-keeping hold, not settled in the berth), else 0."""
    torch = _torch()
    return torch.as_tensor(navigating, dtype=torch.bool).to(torch.float64)


# ------------------------------------------------------------------ spec 5.2: obstacle (time to contact + edge)
def to_body(xy, origin_xy, yaw):
    """World points [..., M, 2] into the hull frame of pose (origin [..., 2], yaw [...]) (tensor)."""
    torch = _torch()
    c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
    rel = xy - origin_xy.unsqueeze(-2)
    return torch.stack((c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1]), dim=-1)


def rotate_to_body(vec, yaw):
    """World vectors [..., M, 2] into the hull frame (rotation only)."""
    torch = _torch()
    c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
    return torch.stack((c * vec[..., 0] + s * vec[..., 1], -s * vec[..., 0] + c * vec[..., 1]), dim=-1)


def polygon_disk_clearance(points_body, vertices, radii):
    """Signed separation between the convex hull polygon (vertices [V, 2] CCW, hull frame) and disks centred at
    points_body [..., M, 2] of radii [..., M] (= journal_hazard_nav.polygon_clearance per disk; 0 = contact,
    negative = overlap)."""
    torch = _torch()
    p = points_body.unsqueeze(-2)                                   # [..., M, 1, 2]
    a = vertices
    b = torch.roll(vertices, -1, 0)
    e = b - a
    w = p - a
    den = (e * e).sum(-1).clamp_min(1.0e-30)
    t = ((w * e).sum(-1) / den).clamp(0.0, 1.0)
    closest = a + t.unsqueeze(-1) * e
    dist = torch.linalg.vector_norm(p - closest, dim=-1).amin(-1)  # [..., M]
    cross = e[..., 0] * w[..., 1] - e[..., 1] * w[..., 0]
    inside = (cross >= 0.0).all(-1)
    return torch.where(inside, -dist, dist) - radii


def _circle_entry_time(p, v, centre, r):
    """First t >= 0 with |p + v t - centre| <= r ([..., 2] tensors; r [...]); +inf when never; 0 when inside."""
    torch = _torch()
    q = p - centre
    a = (v * v).sum(-1)
    b = 2.0 * (q * v).sum(-1)
    c = (q * q).sum(-1) - r * r
    disc = b * b - 4.0 * a * c
    inf = torch.full_like(c, math.inf)
    safe_a = torch.where(a > 0.0, a, torch.ones_like(a))
    root = (-b - torch.sqrt(torch.clamp(disc, min=0.0))) / (2.0 * safe_a)
    hit = (a > 0.0) & (disc >= 0.0) & (root >= 0.0)
    t = torch.where(hit, root, inf)
    return torch.where(c <= 0.0, torch.zeros_like(t), t)


def _capsule_entry_time(p, v, a, b, r):
    """First t >= 0 with dist(p + v t, segment ab) <= r (the capsule a-b of radius r); [..., 2] / r [...]."""
    torch = _torch()
    t_a = _circle_entry_time(p, v, a, r)
    t_b = _circle_entry_time(p, v, b, r)
    e = b - a
    length = torch.linalg.vector_norm(e, dim=-1).clamp_min(1.0e-30)
    u = e / length.unsqueeze(-1)
    n = torch.stack((u[..., 1], -u[..., 0]), dim=-1)                # one normal; both sides tested below
    off = ((p - a) * n).sum(-1)
    vn = (v * n).sum(-1)
    inf = torch.full_like(off, math.inf)
    best = torch.minimum(t_a, t_b)
    for side in (1.0, -1.0):
        # line n . (x - a) = side r reached from the outer side
        gap = side * off - r                                      # > 0: outside that side's offset line
        rate = side * vn                                          # < 0: approaching it
        safe = torch.where(rate < 0.0, rate, -torch.ones_like(rate))
        t = torch.where((gap >= 0.0) & (rate < 0.0), gap / (-safe), inf)
        q = p + v * torch.where(torch.isfinite(t), t, torch.zeros_like(t)).unsqueeze(-1) - a
        along = (q * u).sum(-1)
        ok = torch.isfinite(t) & (along >= 0.0) & (along <= length)
        best = torch.minimum(best, torch.where(ok, t, inf))
    # already inside the strip part of the capsule
    along0 = ((p - a) * u).sum(-1)
    inside = (off.abs() <= r) & (along0 >= 0.0) & (along0 <= length)
    return torch.where(inside, torch.zeros_like(best), best)


def hull_disk_contact_time(points_body, rel_vel_body, vertices, radii):
    """Spec 5.2 tau: the first time the hull polygon touches each disk under constant-velocity extrapolation of the
    disk's velocity RELATIVE to the hull (translation only, the hull's turning is not extrapolated). points_body
    [..., M, 2], rel_vel_body [..., M, 2] (disk velocity minus hull velocity, hull frame), vertices [V, 2] CCW,
    radii [..., M] -> tau [..., M] (+inf = never, 0 = already in contact). Exact for a convex polygon: the disk centre
    enters the polygon inflated by r = the union of the edge capsules (the polygon itself is reached through them)."""
    torch = _torch()
    p = points_body.unsqueeze(-2)                                   # [..., M, 1, 2]
    v = rel_vel_body.unsqueeze(-2)
    a = vertices
    b = torch.roll(vertices, -1, 0)
    shape = p.shape[:-1][:-1] + (vertices.shape[0],)
    r = radii.unsqueeze(-1).expand(shape)
    pa = p.expand(shape + (2,))
    va = v.expand(shape + (2,))
    times = _capsule_entry_time(pa, va, a.expand(shape + (2,)), b.expand(shape + (2,)), r)
    tau = times.amin(-1)
    inside = polygon_disk_clearance(points_body, vertices, radii) <= 0.0
    return torch.where(inside, torch.zeros_like(tau), tau)


def contact_intensity(tau_s, stop_time_s):
    """Spec 5.2: h_contact = clip(1 - tau / (2 t_stop), 0, 1)^2 (tau = +inf -> 0)."""
    torch = _torch()
    x = 1.0 - torch.as_tensor(tau_s, dtype=torch.float64) / (TTC_STOP_MULTIPLE * float(stop_time_s))
    return torch.clamp(torch.nan_to_num(x, neginf=0.0), min=0.0, max=1.0).square()


def edge_intensity(clearance_m, length_scale):
    """Spec 5.2: h_edge = 0.1 (1 - clip(d / (0.20 m x s), 0, 1))^2, d = hull-to-surface clearance."""
    torch = _torch()
    band = EDGE_BAND_REF_M * float(length_scale)
    x = torch.clamp(torch.as_tensor(clearance_m, dtype=torch.float64) / band, min=0.0, max=1.0)
    return EDGE_WEIGHT * (1.0 - x).square()


def first_hit_mask(origins, directions, centers, radii, max_range_m, active):
    """[N, M] True where disk m is the FIRST hit of at least one ray within max range (spec 5.2: only obstacles the
    current rays see). origins [N, 2], directions [N, R, 2] unit, centers [N, M, 2], radii [N, M], active [N, M].
    Same hit rule as the analytic rays (journal_kernels.ray_circle_ranges): forward hits only, an origin inside a
    disk hits it at range 0; an exact tie marks one of the tied disks."""
    torch = _torch()
    to = centers.unsqueeze(1) - origins.unsqueeze(1).unsqueeze(1)          # [N, 1, M, 2]
    proj = (directions.unsqueeze(2) * to).sum(-1)                          # [N, R, M]
    dist2 = (to * to).sum(-1).expand_as(proj)
    r2 = radii.unsqueeze(1).square().expand_as(proj)
    disc = proj * proj - dist2 + r2
    inside = dist2 <= r2
    root = proj - torch.sqrt(torch.clamp(disc, min=0.0))
    hit = (disc >= 0.0) & (root >= 0.0)
    rng = torch.where(inside, torch.zeros_like(proj), torch.where(hit, root, torch.full_like(proj, math.inf)))
    rng = torch.where(active.unsqueeze(1).expand_as(rng), rng, torch.full_like(rng, math.inf))
    best, index = rng.min(dim=-1)                                          # [N, R]
    seen = best <= float(max_range_m)
    out = torch.zeros(centers.shape[:-1], dtype=torch.bool, device=centers.device)
    rows = torch.arange(centers.shape[0], device=centers.device).unsqueeze(-1).expand_as(index)
    out[rows[seen], index[seen]] = True
    return out


def warn_edge_intensity(clearance_m, band_m=WARN_EDGE_BAND_M):
    """rw_pillar_warn: h_edge = WARN_EDGE_WEIGHT (1 - clip(d / WARN_EDGE_BAND_M, 0, 1))^2 (0.5 at contact, 0 from 0.5 m)."""
    torch = _torch()
    x = torch.clamp(torch.as_tensor(clearance_m, dtype=torch.float64) / float(band_m), min=0.0, max=1.0)
    return WARN_EDGE_WEIGHT * (1.0 - x).square()


def warn_step(h, dt_s, charged, rate_per_s=WARN_RATE_PER_S):
    """rw_pillar_warn: this tick's charge min(WARN_RATE x h x dt, WARN_CAP - charged so far) (tensors, float64)."""
    torch = _torch()
    h = torch.as_tensor(h, dtype=torch.float64)
    return torch.minimum(rate_per_s * h * float(dt_s), torch.clamp(WARN_CAP - charged, min=0.0))


def task11_arrival(time_s, direct_s, standard_s, extreme_s):
    """rw_task11 arrival value: 65 up to T_direct (+ dwell), 60 at T_std, 50 at T_ext, linear between. Only a success
    (time <= T_ext, the referee's verdict) is ever paid; beyond T_ext np.interp would hold 50, never reached."""
    import numpy as np
    return float(np.interp(float(time_s), (float(direct_s), float(standard_s), float(extreme_s)), TASK11_ARRIVE))


def task11_schedule_m(time_s, route_m, extreme_s):
    """rw_task11 schedule: the route metres due at episode time t, L x clip((t - 5 s) / (T_ext - 5 s), 0, 1) (works on
    floats and tensors; T_ext <= 5 s would make the whole route due at once after 5 s)."""
    span = extreme_s - TASK11_GRACE_S
    x = (time_s - TASK11_GRACE_S) / span
    if hasattr(x, "clamp"):
        return route_m * x.clamp(0.0, 1.0)
    return route_m * min(1.0, max(0.0, x))


def task11_lag_step(time_s, progressed_m, route_m, extreme_s, dt_s, charged):
    """rw_task11 behind-schedule charge of one control tick (tensors, float64): TASK11_LAG_RATE x dt while
    schedule(t) - progressed > TASK11_LAG_MARGIN_M (strict), at most TASK11_LAG_CAP - charged. Returns (charge, behind)."""
    torch = _torch()
    behind = (task11_schedule_m(time_s, route_m, extreme_s) - progressed_m) > TASK11_LAG_MARGIN_M
    want = torch.where(behind, torch.full_like(progressed_m, TASK11_LAG_RATE * float(dt_s)),
                       torch.zeros_like(progressed_m))
    return torch.minimum(want, torch.clamp(TASK11_LAG_CAP - charged, min=0.0)), behind


def task11_std_schedule_m(clock_s, total_m, standard_s, start_s=TASK11_STD_START_S):
    """rw_task11_lag std1 schedule (= hazard_nav/a11_route.fc_schedule of the narrow gate): the metres due at clock time t,
    total x clip((t - 2 s) / (T_std - 2 s), 0, 1), total = the route length - the goal radius (floats and tensors)."""
    x = (clock_s - start_s) / (standard_s - start_s)
    if hasattr(x, "clamp"):
        return total_m * x.clamp(0.0, 1.0)
    return total_m * min(1.0, max(0.0, x))


def task11_std_lag_step(clock_s, progressed_m, total_m, standard_s, dt_s, charged, start_s=TASK11_STD_START_S,
                        margin_m=TASK11_STD_MARGIN_M, rate_per_s=TASK11_STD_RATE):
    """rw_task11_lag std1 charge of one control tick (tensors, float64): (charge, behind), as task11_lag_step."""
    torch = _torch()
    behind = (task11_std_schedule_m(clock_s, total_m, standard_s, start_s) - progressed_m) > margin_m
    want = torch.where(behind, torch.full_like(progressed_m, rate_per_s * float(dt_s)),
                       torch.zeros_like(progressed_m))
    return torch.minimum(want, torch.clamp(TASK11_STD_CAP - charged, min=0.0)), behind


def obstacle_intensity(com_xy, yaw, hull_vel_xy, vertices, centers, radii, obstacle_vel_xy, detected,
                       stop_time_s, length_scale, warn=False, warn_band_m=WARN_EDGE_BAND_M):
    """Spec 5.2 h of every row: max over the DETECTED disks of max(h_contact, h_edge) (max, never a sum, so the two
    sides of a narrow gate do not add). com_xy [N, 2], yaw [N], hull_vel_xy [N, 2] (world), vertices [V, 2] (CCW,
    COM frame), centers [N, M, 2] (world), radii [N, M], obstacle_vel_xy [N, M, 2] (world; 0 for static), detected
    [N, M] bool. ``warn`` (rw_pillar_warn): the edge term is warn_edge_intensity (contact term unchanged). Returns
    (h [N], detail dict of [N, M] tensors)."""
    torch = _torch()
    pts = to_body(centers.to(torch.float64), com_xy.to(torch.float64), yaw.to(torch.float64))
    rel = rotate_to_body((obstacle_vel_xy.to(torch.float64) - hull_vel_xy.to(torch.float64).unsqueeze(-2)),
                         yaw.to(torch.float64))
    verts = vertices.to(torch.float64)
    rad = radii.to(torch.float64)
    tau = hull_disk_contact_time(pts, rel, verts, rad)
    clearance = polygon_disk_clearance(pts, verts, rad)
    h_c = contact_intensity(tau, stop_time_s)
    h_e = warn_edge_intensity(clearance, warn_band_m) if warn else edge_intensity(clearance, length_scale)
    per = torch.where(detected, torch.maximum(h_c, h_e), torch.zeros_like(h_c))
    h = per.amax(-1) if per.shape[-1] else torch.zeros(per.shape[:-1], dtype=torch.float64, device=per.device)
    return h, {"tau_s": tau, "clearance_m": clearance, "h_contact": h_c, "h_edge": h_e, "h_per_obstacle": per}


# ------------------------------------------------------------------ spec 19: rw_obstacle hint1 (owner 2026-11-27)
# Chosen by the pre-registered rule of R/RESULT_obstacle_hint_calibration_20261127.md (GPT's 11-27 proposal, no tuning):
# distance only, the hull clearance to the nearest DETECTED obstacle (spec-5.2 detection), paid per encounter.
HINT_ZONE_L = 0.5                               # h = [max(0, 1 - d / (0.5 L))]^2, L = hull length
HINT_PAY = 0.75                                 # each rise of the encounter's peak h pays 0.75 x the rise
HINT_RESET_L = 1.0                              # the encounter ends once d > 1 L (h is 0 there)
HINT_CAP = CAPS["obstacle"]                     # at most 2 per episode (spec 5 cap: the spec-4 tier proof is unchanged)
HINT_RULE = ("rw_obstacle hint1 (spec 19, owner 2026-11-27): every control tick h = [max(0, 1 - d / (%.1f L))]^2, d = "
             "the hull-polygon clearance to the nearest obstacle the current rays detect (spec-5.2 detection), L = the "
             "hull length; per encounter the peak of h is kept and every rise of the peak pays %.2f x the rise; the "
             "encounter ends when d > %.1f L and h = 0; at most %.0f per episode; no velocity"
             % (HINT_ZONE_L, HINT_PAY, HINT_RESET_L, HINT_CAP))


def hint_intensity(clearance_m, hull_length_m):
    """Spec 19: h = [max(0, 1 - d / (0.5 L))]^2 clipped to [0, 1] (d <= 0, contact: 1; d = +inf, nothing seen: 0)."""
    torch = _torch()
    d = torch.as_tensor(clearance_m, dtype=torch.float64)
    return torch.clamp(1.0 - d / (HINT_ZONE_L * float(hull_length_m)), min=0.0, max=1.0).square()


def hint_intensity_ref(clearance_m, hull_length_m):
    return min(1.0, max(0.0, 1.0 - float(clearance_m) / (HINT_ZONE_L * float(hull_length_m)))) ** 2


def min_detected_clearance(clearance_m, detected):
    """[..., M] clearances, [..., M] detected -> [...] the smallest detected clearance (+inf where none)."""
    torch = _torch()
    c = torch.as_tensor(clearance_m, dtype=torch.float64)
    if c.shape[-1] == 0:
        return torch.full(c.shape[:-1], math.inf, dtype=torch.float64, device=c.device)
    seen = torch.as_tensor(detected, dtype=torch.bool, device=c.device)
    return torch.where(seen, c, torch.full_like(c, math.inf)).amin(-1)


class ObstacleHint:
    """Spec 19 per control tick, tensor state over N rows: step(h, d) returns the charge [N] (>= 0, subtract it).
    An encounter keeps the peak of h; a tick with d > 1 L and h = 0 ends it (peak back to 0); every rise of the peak
    pays HINT_PAY x the rise; the episode total is capped at HINT_CAP. Rows reset per episode (reset)."""

    def __init__(self, n, hull_length_m, device=None):
        torch = _torch()
        f64 = dict(dtype=torch.float64, device=device)
        self.length = float(hull_length_m)
        self.peak = torch.zeros(n, **f64)
        self.total = torch.zeros(n, **f64)
        self.peak_max = torch.zeros(n, **f64)                       # record: the episode's largest h
        self.encounters = torch.zeros(n, dtype=torch.long, device=device)   # record: encounters that paid

    def reset(self, index):
        self.peak[index] = 0.0
        self.total[index] = 0.0
        self.peak_max[index] = 0.0
        self.encounters[index] = 0

    def step(self, h, clearance_m):
        torch = _torch()
        h = torch.as_tensor(h, dtype=torch.float64, device=self.peak.device)
        d = torch.as_tensor(clearance_m, dtype=torch.float64, device=self.peak.device)
        ended = (d > HINT_RESET_L * self.length) & (h == 0.0)
        self.peak = torch.where(ended, torch.zeros_like(self.peak), self.peak)
        rise = torch.clamp(h - self.peak, min=0.0)
        self.encounters = self.encounters + ((self.peak == 0.0) & (rise > 0.0)).to(torch.long)
        self.peak = torch.maximum(self.peak, h)
        self.peak_max = torch.maximum(self.peak_max, h)
        charge = torch.minimum(HINT_PAY * rise, torch.clamp(HINT_CAP - self.total, min=0.0))
        self.total = self.total + charge
        return charge

    def record(self, i):
        return {"charged": float(self.total[i]), "encounters": int(self.encounters[i]),
                "peak_h": float(self.peak_max[i])}


def obstacle_hint_ref(clearances_m, hull_length_m):
    """Scalar reference of ObstacleHint over one episode: per-tick clearances (ticks after the spawn) -> charges."""
    out, peak, total = [], 0.0, 0.0
    for d in clearances_m:
        h = hint_intensity_ref(d, hull_length_m)
        if d > HINT_RESET_L * hull_length_m and h == 0.0:
            peak = 0.0
        rise = max(0.0, h - peak)
        peak = max(peak, h)
        charge = min(HINT_PAY * rise, max(0.0, HINT_CAP - total))
        total += charge
        out.append(charge)
    return out


# ------------------------------------------------------------------ spec 21: rw_obstacle hint2 (controller 2026-11-27)
# The calibration's candidate S0.5 (R/RESULT_obstacle_hint_calibration_20261127.md section 0.2, code
# R/OH_hint_calib_20261127/oh_lib.py obstacle_geometry / candidate_h / pay), implemented as analysed there, for the
# B11 three-arm contrast training (controller: do not retune offline, let training decide):
#   h = max(h_D, h_tau), h_D = hint1's [max(0, 1 - d_min / (0.5 L))]^2 (same detection, same d_min),
#   h_tau = max over the DETECTED disks j of [max(0, 1 - tau_j / tau0)]^2, tau0 = t_stop (crash-stop time at top speed
#   without reaction, the spec-5.2 t_stop: BlueBoat 0.808 s, WAM-V 1.930 s),
#   tau_j = d_j / v_j, v_j = the velocity of the hull's closest boundary point to disk j (own COM ground velocity + own
#   yaw rate x that point) along the unit vector from that point to the disk centre; the disk is treated as FIXED (the
#   policy does not see obstacle velocities; NOT the true relative velocity); v_j <= 1e-9 m/s -> tau_j = +inf;
#   d_j <= 0 -> tau_j = 0;
#   payment: hint1's ObstacleHint unchanged (0.75 x each rise of the encounter's peak h, new encounter once d_min > 1 L
#   and h = 0, cap 2). P = 0.75 equals hint1's on purpose (spec 21: the arms differ only in the zone), although it is
#   below S0.5's own pre-registered lower bound 2.52.
HINT2_TAU_STOP_MULTIPLE = 1.0                   # tau0 = 1 x t_stop (S0.5; the W candidates used the swerve time)
HINT2_CLOSING_EPS_MPS = 1.0e-9                  # closing speed at or below this: not closing (oh_lib: vt > 1e-9)
HINT2_RULE = ("rw_obstacle hint2 (spec 21, controller 2026-11-27; calibration candidate S0.5): every control tick "
              "h = max([max(0, 1 - d / (%.1f L))]^2, max over the detected disks j of [max(0, 1 - tau_j / t_stop)]^2), "
              "d = the hull-polygon clearance to the nearest obstacle the current rays detect (spec-5.2 detection), "
              "tau_j = d_j / (velocity of the hull's closest boundary point to j - own COM ground velocity + own yaw "
              "rate x that point - along the direction to j's centre; obstacles treated as fixed; not closing = +inf); "
              "per encounter the peak of h is kept and every rise of the peak pays %.2f x the rise; the encounter ends "
              "when d > %.1f L and h = 0; at most %.0f per episode"
              % (HINT_ZONE_L, HINT_PAY, HINT_RESET_L, HINT_CAP))


def polygon_closest_boundary_point(points_body, vertices):
    """[..., M, 2] disk centres (hull frame), vertices [V, 2] CCW (hull frame) -> [..., M, 2]: the closest point of
    the polygon BOUNDARY to each centre (the first edge wins an exact tie, as oh_lib.poly_disc). Same edge projection
    as polygon_disk_clearance."""
    torch = _torch()
    p = points_body.unsqueeze(-2)                                   # [..., M, 1, 2]
    a = vertices
    b = torch.roll(vertices, -1, 0)
    e = b - a
    w = p - a
    den = (e * e).sum(-1).clamp_min(1.0e-30)
    t = ((w * e).sum(-1) / den).clamp(0.0, 1.0)
    closest = a + t.unsqueeze(-1) * e                               # [..., M, V, 2]
    dist = torch.linalg.vector_norm(p - closest, dim=-1)            # [..., M, V]
    index = dist.argmin(-1, keepdim=True)                           # first minimum
    return torch.gather(closest, -2, index.unsqueeze(-1).expand(index.shape + (2,))).squeeze(-2)


def hint2_closing_time(points_body, vertices, clearance_m, hull_vel_body, yaw_rate):
    """Spec 21 tau [..., M] (s): d_j / v_j as in the module comment above. points_body [..., M, 2] (disk centres in the
    hull frame), vertices [V, 2], clearance_m [..., M] (polygon_disk_clearance), hull_vel_body [..., 2] (own COM ground
    velocity in hull axes: surge, sway), yaw_rate [...] (rad/s)."""
    torch = _torch()
    pts = torch.as_tensor(points_body, dtype=torch.float64)
    d = torch.as_tensor(clearance_m, dtype=torch.float64)
    vel = torch.as_tensor(hull_vel_body, dtype=torch.float64)
    r = torch.as_tensor(yaw_rate, dtype=torch.float64).unsqueeze(-1)
    q = polygon_closest_boundary_point(pts, torch.as_tensor(vertices, dtype=torch.float64))
    n = pts - q
    norm = torch.linalg.vector_norm(n, dim=-1)
    n = n / torch.where(norm > 1.0e-12, norm, torch.ones_like(norm)).unsqueeze(-1)
    vpx = vel[..., 0].unsqueeze(-1) - r * q[..., 1]
    vpy = vel[..., 1].unsqueeze(-1) + r * q[..., 0]
    vt = vpx * n[..., 0] + vpy * n[..., 1]
    closing = vt > HINT2_CLOSING_EPS_MPS
    tau = torch.where(closing, torch.clamp(d, min=0.0) / torch.where(closing, vt, torch.ones_like(vt)),
                      torch.full_like(d, math.inf))
    return torch.where(d <= 0.0, torch.zeros_like(tau), tau)


def hint2_time_intensity(tau_s, stop_time_s):
    """Spec 21: [max(0, 1 - tau / tau0)]^2, tau0 = HINT2_TAU_STOP_MULTIPLE x t_stop (tau = +inf -> 0, 0 -> 1)."""
    torch = _torch()
    x = 1.0 - torch.as_tensor(tau_s, dtype=torch.float64) / (HINT2_TAU_STOP_MULTIPLE * float(stop_time_s))
    return torch.clamp(torch.nan_to_num(x, neginf=0.0), min=0.0, max=1.0).square()


def hint2_intensity(dmin_m, tau_s, detected, hull_length_m, stop_time_s):
    """Spec 21 h [...] = max(hint_intensity(d_min), max over the detected disks of hint2_time_intensity(tau)); also
    returns the time part [...] (0 where no disk is detected). tau_s / detected [..., M]."""
    torch = _torch()
    h_d = hint_intensity(dmin_m, hull_length_m)
    h_t = hint2_time_intensity(tau_s, stop_time_s)
    seen = torch.as_tensor(detected, dtype=torch.bool, device=h_t.device)
    per = torch.where(seen, h_t, torch.zeros_like(h_t))
    if per.shape[-1]:
        h_tau = per.amax(-1)
    else:
        h_tau = torch.zeros(per.shape[:-1], dtype=torch.float64, device=per.device)
    return torch.maximum(h_d, h_tau), h_tau


def hint2_geometry_ref(point_body, vertices, radius, u, v, r):
    """Scalar reference of one disk: (clearance d, tau) from the disk centre (hull frame), the CCW polygon, the
    radius and the own surge / sway / yaw rate (plain Python; oh_lib.poly_disc + obstacle_geometry, one disk)."""
    bx, by = float(point_body[0]), float(point_body[1])
    best, px, py, inside = math.inf, 0.0, 0.0, True
    nv = len(vertices)
    for i in range(nv):
        ax, ay = float(vertices[i][0]), float(vertices[i][1])
        ex, ey = float(vertices[(i + 1) % nv][0]) - ax, float(vertices[(i + 1) % nv][1]) - ay
        den = max(ex * ex + ey * ey, 1.0e-30)
        t = min(1.0, max(0.0, ((bx - ax) * ex + (by - ay) * ey) / den))
        cx, cy = ax + t * ex, ay + t * ey
        dist = math.hypot(bx - cx, by - cy)
        if dist < best:
            best, px, py = dist, cx, cy
        inside = inside and (ex * (by - ay) - ey * (bx - ax)) >= 0.0
    d = (-best if inside else best) - float(radius)
    nx, ny = bx - px, by - py
    nn = math.hypot(nx, ny)
    nn = nn if nn > 1.0e-12 else 1.0
    vt = (u - r * py) * (nx / nn) + (v + r * px) * (ny / nn)
    if d <= 0.0:
        return d, 0.0
    return d, (d / vt if vt > HINT2_CLOSING_EPS_MPS else math.inf)


def hint2_intensity_ref(clearances_m, taus_s, hull_length_m, stop_time_s):
    """Scalar h of one tick from the detected disks' clearances and taus (empty lists: 0)."""
    dmin = min(clearances_m) if clearances_m else math.inf
    h = hint_intensity_ref(dmin, hull_length_m)
    for tau in taus_s:
        x = 1.0 - tau / (HINT2_TAU_STOP_MULTIPLE * float(stop_time_s)) if math.isfinite(tau) else 0.0
        h = max(h, min(1.0, max(0.0, x)) ** 2)
    return h


def obstacle_hint_pay_ref(h_series, clearances_m, hull_length_m):
    """Scalar reference of ObstacleHint on a given per-tick (h, d_min) series (hint1 or hint2): the charges."""
    out, peak, total = [], 0.0, 0.0
    for h, d in zip(h_series, clearances_m):
        if d > HINT_RESET_L * hull_length_m and h == 0.0:
            peak = 0.0
        rise = max(0.0, h - peak)
        peak = max(peak, h)
        charge = min(HINT_PAY * rise, max(0.0, HINT_CAP - total))
        total += charge
        out.append(charge)
    return out


# ------------------------------------------------------------------ spec 5.3: astern distance
def astern_step(distance_m, u_ground_mps, u_water_mps, top_speed_mps, hull_length_m, dt_s):
    """Spec 5.3, one control tick: u = max(u_water, u_ground) (both must be astern to count), astern rate
    a = max(0, -u - 0.03 U); D += a dt (never decreases); h = 0 while D <= 0.5 L, else clip(a / U, 0, 1). The
    updated D is the one compared with 0.5 L. Returns (D_new, h) (tensors)."""
    torch = _torch()
    u = torch.maximum(torch.as_tensor(u_ground_mps, dtype=torch.float64),
                      torch.as_tensor(u_water_mps, dtype=torch.float64))
    rate = torch.clamp(-u - ASTERN_SPEED_FRACTION * float(top_speed_mps), min=0.0)
    d_new = torch.as_tensor(distance_m, dtype=torch.float64) + rate * float(dt_s)
    h = torch.where(d_new > ASTERN_FREE_L * float(hull_length_m),
                    torch.clamp(rate / float(top_speed_mps), min=0.0, max=1.0), torch.zeros_like(rate))
    return d_new, h


def astern_step_ref(distance_m, u_ground, u_water, top_speed, hull_length, dt_s):
    u = max(u_ground, u_water)
    rate = max(0.0, -u - ASTERN_SPEED_FRACTION * top_speed)
    d_new = distance_m + rate * dt_s
    h = min(1.0, max(0.0, rate / top_speed)) if d_new > ASTERN_FREE_L * hull_length else 0.0
    return d_new, h


# ------------------------------------------------------------------ spec 17: long-astern event (option 丙)
ASTERN_EVENT_FIRST = 15.0                       # spec 17.2: once, on the first crossing tick of the episode
ASTERN_EVENT_RATE = 0.3                         # spec 17.3: per 1 % of the direct-run time astern beyond the line
ASTERN_EVENT_RATE_UNIT = 0.01                   # (normalised by T_direct = route length / U, not by seconds)
ASTERN_EVENT_CAP = 30.0                         # spec 17.4: at most 30 per episode
ASTERN_EVENT_GAP_S = 1.0                        # spec 17.1: two astern runs less than 1 s apart are ONE run
GAP_TOL_S = 1.0e-6                              # float sums of 1/60 s ticks: 60 ticks = 1 s = NOT bridged


class AsternEvent:
    """Spec 17 long-astern event, per control tick, tensor state over N rows.

    Input per tick: ``astern`` = the referee's astern sample (总待办 1.7, the SAME mask as the abnormal-tier rule of the
    A11 engines: max(u_ground, u_water) < -0.03 U; being carried backwards by the current is not astern, braking while
    still gliding ahead is not astern). Hysteresis (spec 17.1): a forward gap (non-astern ticks) SHORTER than 1 s
    between two astern runs joins them into one run; the joined run's length counts from the first run's start to the
    last run's end, the bridged gap included (= R/FAILMODE failmode.longest_bridged_s; there the gap is 'at most
    gap_s', here strictly 'less than 1 s', spec 17.1 '不足 1 秒'). Once a (joined) run exceeds the vessel's limit N
    (BlueBoat 3 s, WAM-V 7 s; strictly greater, as the tier rule), the episode's FIRST such tick pays 15; after it every
    ASTERN tick whose (joined) run is beyond the limit pays 0.3 x dt / (0.01 T_direct) (a later run pays only once it is
    beyond the limit again; a new run never pays the 15 again); the episode total is capped at 30. Gap ticks pay
    nothing. Rows reset per episode (reset)."""

    def __init__(self, n, device=None):
        torch = _torch()
        f64 = dict(dtype=torch.float64, device=device)
        self.span = torch.zeros(n, **f64)            # joined run length (s) as of the last astern tick
        self.gap = torch.full((n,), math.inf, **f64)  # non-astern seconds since the last astern tick
        self.fired = torch.zeros(n, dtype=torch.bool, device=device)
        self.total = torch.zeros(n, **f64)
        self.first_tick_time = torch.full((n,), math.nan, **f64)   # episode time of the first crossing (record)
        self.longest = torch.zeros(n, **f64)         # longest joined run (record)
        # spec 17 item 8 (controller 2026-11-26): the failure-tier refund. ``owed`` = the episode's charges carried
        # forward to the current tick at the PPO discount: owed_k = owed_(k-1) / gamma_tick + charge_k, so paying owed_T
        # back on the terminal tick T cancels sum_k gamma_tick^k charge_k EXACTLY in the discounted return
        self.owed = torch.zeros(n, **f64)
        self.refunded = torch.zeros(n, dtype=torch.bool, device=device)   # record of the settled episode
        self.refund_paid = torch.zeros(n, **f64)

    def reset(self, index):
        self.span[index] = 0.0
        self.gap[index] = math.inf
        self.fired[index] = False
        self.total[index] = 0.0
        self.first_tick_time[index] = math.nan
        self.longest[index] = 0.0
        self.owed[index] = 0.0
        self.refunded[index] = False
        self.refund_paid[index] = 0.0

    def carry(self, charge, gamma_tick):
        """Spec 17 item 8: after step(), carry this tick's charge into the discount-compensated balance."""
        self.owed = self.owed / float(gamma_tick) + charge

    def refund(self, rows):
        """Spec 17 item 8: the amount paid back on the terminal tick of a NON-success tier, rows = list of row ids
        settled this tick with a failure tier (safe failure, abnormal timeout, dangerous). Returns float64 [N] (0 on
        other rows; add it to the reward)."""
        torch = _torch()
        out = torch.zeros_like(self.owed)
        if rows:
            index = torch.as_tensor(list(rows), dtype=torch.long, device=self.owed.device)
            out[index] = self.owed[index]
            self.refund_paid[index] = self.owed[index]
            self.refunded[index] = True
            self.owed[index] = 0.0
        return out

    def step(self, astern, dt_s, limit_s, direct_time_s, time_s=None):
        """One control tick: returns the charge [N] (raw reward units, >= 0; subtract it)."""
        torch = _torch()
        a = torch.as_tensor(astern, dtype=torch.bool, device=self.span.device)
        dt = float(dt_s)
        limit = torch.as_tensor(limit_s, dtype=torch.float64, device=self.span.device)
        direct = torch.as_tensor(direct_time_s, dtype=torch.float64, device=self.span.device)
        bridged = self.gap < ASTERN_EVENT_GAP_S - GAP_TOL_S
        span = torch.where(bridged, self.span + self.gap + dt, torch.full_like(self.span, dt))
        self.span = torch.where(a, span, self.span)
        self.gap = torch.where(a, torch.zeros_like(self.gap), self.gap + dt)
        beyond = a & (self.span > limit + 1.0e-9)
        self.longest = torch.where(a, torch.maximum(self.longest, self.span), self.longest)
        first = beyond & ~self.fired
        cont = beyond & self.fired
        # tensor / tensor (a float / tensor is reciprocal x float in torch: 1 ulp off the scalar reference)
        rate = torch.full_like(direct, ASTERN_EVENT_RATE * dt) / (ASTERN_EVENT_RATE_UNIT * direct.clamp_min(1.0e-9))
        charge = torch.where(first, torch.full_like(self.total, ASTERN_EVENT_FIRST),
                             torch.where(cont, rate.expand_as(self.total), torch.zeros_like(self.total)))
        charge = torch.minimum(charge, (ASTERN_EVENT_CAP - self.total).clamp_min(0.0))
        self.total = self.total + charge
        if time_s is not None:
            t = torch.as_tensor(time_s, dtype=torch.float64, device=self.span.device).expand_as(self.total)
            self.first_tick_time = torch.where(first, t, self.first_tick_time)
        self.fired = self.fired | first
        return charge


def astern_event_ref(astern, dt_s, limit_s, direct_time_s):
    """Scalar reference of AsternEvent over one episode: ``astern`` = per-tick bools. Returns the per-tick charges."""
    out = []
    span, gap, fired, total = 0.0, math.inf, False, 0.0
    for a in astern:
        if a:
            span = span + gap + dt_s if gap < ASTERN_EVENT_GAP_S - GAP_TOL_S else dt_s
            gap = 0.0
        else:
            gap += dt_s
        charge = 0.0
        if a and span > limit_s + 1.0e-9:
            if not fired:
                charge, fired = ASTERN_EVENT_FIRST, True
            else:
                charge = ASTERN_EVENT_RATE * dt_s / (ASTERN_EVENT_RATE_UNIT * direct_time_s)
        charge = min(charge, max(0.0, ASTERN_EVENT_CAP - total))
        total += charge
        out.append(charge)
    return out


# ------------------------------------------------------------------ spec 5.4: circling term
class CircleTerm:
    """Spec 5.4 per-tick h (tensor state over N rows). A progress record = the progressed route length p x D0 (the
    same p as the progress potential) exceeding the previous record by 0.5 L; each record restarts the NET signed yaw
    sum (the tick's yaw change is added after the restart, as the stage-2 referee rule / failmode.py run 2 do). h = 1
    on a tick where |sum| > 2 pi and the tick still turns the same way, else 0 (not latched: a per-step term).
    ``excluded`` rows (station-keeping hold, docking settled) get h = 0."""

    def __init__(self, n, hull_length_m, device=None):
        torch = _torch()
        self.length = float(hull_length_m)
        self.fresh = torch.ones(n, dtype=torch.bool, device=device)
        self.record = torch.zeros(n, dtype=torch.float64, device=device)
        self.acc = torch.zeros(n, dtype=torch.float64, device=device)
        self.prev_yaw = torch.zeros(n, dtype=torch.float64, device=device)

    def reset(self, index, spawn_yaw):
        self.fresh[index] = True
        self.acc[index] = 0.0
        self.prev_yaw[index] = spawn_yaw

    def step(self, progressed_m, yaw, excluded=None):
        torch = _torch()
        prog = torch.as_tensor(progressed_m, dtype=torch.float64, device=self.acc.device)
        yaw = torch.as_tensor(yaw, dtype=torch.float64, device=self.acc.device)
        dpsi = torch.atan2(torch.sin(yaw - self.prev_yaw), torch.cos(yaw - self.prev_yaw))
        new = self.fresh | (prog > self.record + CIRCLE_PROGRESS_L * self.length)
        self.record = torch.where(new, prog, self.record)
        self.acc = torch.where(new, torch.zeros_like(self.acc), self.acc) + dpsi
        same_way = (dpsi != 0.0) & ((dpsi > 0) == (self.acc > 0))
        h = ((self.acc.abs() > FULL_TURN) & same_way).to(torch.float64)
        if excluded is not None:
            h = torch.where(torch.as_tensor(excluded, dtype=torch.bool, device=h.device), torch.zeros_like(h), h)
        self.prev_yaw = yaw
        self.fresh = torch.zeros_like(self.fresh)
        return h


def circle_h_ref(yaws, progressed, hull_length, spawn_yaw=None):
    """Scalar reference of CircleTerm over one episode: samples i = 0..n-1 (sample 0 = the spawn when spawn_yaw is
    None, else every sample is a tick after the spawn). Returns the per-tick h list."""
    out = []
    record = None
    acc = 0.0
    prev = yaws[0] if spawn_yaw is None else spawn_yaw
    start = 1 if spawn_yaw is None else 0
    for i in range(start, len(yaws)):
        p = float(progressed[i])
        if record is None or p > record + CIRCLE_PROGRESS_L * hull_length:
            record = p
            acc = 0.0
        d = math.atan2(math.sin(yaws[i] - prev), math.cos(yaws[i] - prev))
        acc += d
        out.append(1.0 if (abs(acc) > FULL_TURN and d != 0.0 and (d > 0) == (acc > 0)) else 0.0)
        prev = yaws[i]
    return out


# ------------------------------------------------------------------ spec 5.5: off the line (line tasks)
def offline_h(lateral_error_m, gate_radius_m, in_corridor=None):
    """Spec 5.5: h = min(1, (e / R)^2), R = the referee's gate radius; 0 inside a detour corridor (spec 11)."""
    torch = _torch()
    e = torch.as_tensor(lateral_error_m, dtype=torch.float64)
    h = torch.clamp((e / float(gate_radius_m)).square(), max=1.0)
    if in_corridor is not None:
        h = torch.where(torch.as_tensor(in_corridor, dtype=torch.bool, device=h.device), torch.zeros_like(h), h)
    return h


# ------------------------------------------------------------------ spec 3 line tasks (owner answer 2): progress
def line_progress(xy, waypoints, current):
    """Line-task progress (spec 3 'line tasks'; owner answer 2, 2026-11-26, a CONTROLLER-CHOSEN change of spec 16.2):
    the arc parameter of the point NEAREST to the boat on the current required segment OR the previous one, divided
    by the whole polyline length. At a segment switch (the referee advances when the boat centre touches the gate
    circle) the previous segment stays a candidate, so the nearest point does not move and Phi is continuous (16.2's
    'finished lengths + projection on the current segment' jumps by about R at the switch).

    xy [N, 2]; waypoints [N, K+1, 2] (segment k = waypoints k-1 -> k, k = 1..K); current [N] long in 1..K (the
    referee's required segment). Returns (p [N] in [0, 1], arc_m [N], distance_m [N] to the nearest point, segment
    [N] the segment that point lies on). Ties go to the current segment."""
    torch = _torch()
    pts = torch.as_tensor(waypoints, dtype=torch.float64)
    p = torch.as_tensor(xy, dtype=torch.float64, device=pts.device)
    cur = torch.as_tensor(current, dtype=torch.long, device=pts.device)
    k_count = pts.shape[1] - 1
    if bool(((cur < 1) | (cur > k_count)).any()):
        raise TermsError("current segment index outside 1..%d" % k_count)
    seg = pts[:, 1:] - pts[:, :-1]                                   # [N, K, 2]
    lengths = torch.linalg.vector_norm(seg, dim=-1)                  # [N, K]
    cum = torch.cat((torch.zeros_like(lengths[:, :1]), torch.cumsum(lengths, dim=-1)), dim=-1)   # [N, K+1]
    rows = torch.arange(pts.shape[0], device=pts.device)

    def on(k):                                                       # k [N] 1-based
        a = pts[rows, k - 1]
        e = seg[rows, k - 1]
        ll = lengths[rows, k - 1].clamp_min(1.0e-12)
        t = (((p - a) * e).sum(-1) / (ll * ll)).clamp(0.0, 1.0)
        near = a + t.unsqueeze(-1) * e
        return torch.linalg.vector_norm(p - near, dim=-1), cum[rows, k - 1] + t * lengths[rows, k - 1]

    d_cur, arc_cur = on(cur)
    prev = torch.clamp(cur - 1, min=1)
    d_prev, arc_prev = on(prev)
    use_prev = d_prev < d_cur
    arc = torch.where(use_prev, arc_prev, arc_cur)
    dist = torch.where(use_prev, d_prev, d_cur)
    total = cum[:, -1].clamp_min(1.0e-12)
    return torch.clamp(arc / total, 0.0, 1.0), arc, dist, torch.where(use_prev, prev, cur)


def trapezoid_detour(a, b, centre, radius_m, clearance_m):
    """Path-hazard detour (spec 11; owner answer 11: A12's 45-degree trapezoid, A12_reward_dryrun_20261126/a12_core.py
    LineRoute): for a pillar (centre, radius) blocking segment a -> b, rho = radius + clearance (clearance = half beam +
    0.20 m x s), along / lateral coordinates (sc, lc) of the centre; for each side sgn = +1 / -1 the parallel leg sits at
    lateral yo = lc + sgn rho, entered and left at 45 degrees: s1 = max(0, sc - rho - |yo|), s4 = min(len, sc + rho +
    |yo|), polyline (s1, 0) -> (sc - rho, yo) -> (sc + rho, yo) -> (s4, 0) in segment coordinates. Returns {+1: side,
    -1: side, 'nominal_m': the shorter side length, 's1', 's4' (the common entry / exit = the wider of the two)} with
    side = {'poly' [(x, y)] world, 'length_m', 's1', 's4', 'yo'}. Pure Python (no line-task carrier is wired)."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    length = math.hypot(bx - ax, by - ay)
    if not length > 0.0:
        raise TermsError("degenerate segment")
    tx, ty = (bx - ax) / length, (by - ay) / length
    nx, ny = -ty, tx
    cx, cy = float(centre[0]) - ax, float(centre[1]) - ay
    sc, lc = cx * tx + cy * ty, cx * nx + cy * ny
    rho = float(radius_m) + float(clearance_m)

    def world(s, y):
        return (ax + s * tx + y * nx, ay + s * ty + y * ny)

    out = {}
    for sgn in (1, -1):
        yo = lc + sgn * rho
        s1 = max(0.0, sc - rho - abs(yo))
        s4 = min(length, sc + rho + abs(yo))
        poly = [world(s1, 0.0), world(sc - rho, yo), world(sc + rho, yo), world(s4, 0.0)]
        plen = sum(math.hypot(poly[i + 1][0] - poly[i][0], poly[i + 1][1] - poly[i][1]) for i in range(3))
        out[sgn] = {"poly": poly, "length_m": plen, "s1": s1, "s4": s4, "yo": yo}
    out["nominal_m"] = min(out[1]["length_m"], out[-1]["length_m"])
    out["s1"] = min(out[1]["s1"], out[-1]["s1"])
    out["s4"] = max(out[1]["s4"], out[-1]["s4"])
    return out


# ------------------------------------------------------------------ spec 11: station keeping window, docking entry
def sk_window_step(t_s, first_entry_s, centre_distance_m, circle_radius_m, dt_s):
    """Spec 11 station keeping (after the first entry a, locked once): a .. a+20 no charge and leaving is allowed;
    a+20 .. a+80 charge 2 x min(1, (r / R)^2) x dt / 60 and leaving the circle = failure; t >= a+80 = success.
    Returns (charge, failed, succeeded) tensors; rows with no entry yet (a = NaN) get (0, False, False)."""
    torch = _torch()
    t = torch.as_tensor(t_s, dtype=torch.float64)
    a = torch.as_tensor(first_entry_s, dtype=torch.float64, device=t.device)
    r = torch.as_tensor(centre_distance_m, dtype=torch.float64, device=t.device)
    entered = torch.isfinite(a)
    since = torch.where(entered, t - a, torch.full_like(t, -math.inf))
    window = entered & (since >= SK_GRACE_S) & (since < SK_HOLD_END_S)
    ratio = torch.clamp((r / float(circle_radius_m)).square(), max=1.0)
    charge = torch.where(window, CAPS["sk_window"] * ratio * float(dt_s) / SK_WINDOW_S, torch.zeros_like(ratio))
    failed = window & (r > float(circle_radius_m))
    succeeded = entered & (since >= SK_HOLD_END_S) & ~failed
    return charge, failed, succeeded


def dock_entry_charge(speed_mps, top_speed_mps):
    """Spec 11 docking: charged ONCE, on the first tick the bow crosses the berth mouth line:
    min(1, max(0, v / (0.25 U) - 1)^2) (cap 1)."""
    torch = _torch()
    x = torch.clamp(torch.as_tensor(speed_mps, dtype=torch.float64) / (DOCK_ENTRY_SPEED_FRACTION *
                                                                        float(top_speed_mps)) - 1.0, min=0.0)
    return CAPS["dock_entry"] * torch.clamp(x.square(), max=1.0)


# ------------------------------------------------------------------ spec 8 / 15: observations
def speed_divisor(mode, top_speed_mps):
    """Spec 8 obs_speed_norm: fixed2 -> 2.0 m/s (the current constant), vessel_top -> the vessel's U_top."""
    check_switch3("obs_speed_norm", mode)
    return SPEED_SCALE_FIXED_MPS if mode == "fixed2" else float(top_speed_mps)


def yaw_rate_divisor(mode, cfg_scale_rad_s, r_max_rps):
    """Spec 15 obs_yawrate_norm: fixed -> the cfg's yaw_rate_obs_scale_rad_s (1.0 on hazard_nav), vessel_rmax -> the
    vessel's measured r_max (sa_hazard manoeuvre table, ManoeuvreTable.r_max_rps)."""
    check_switch3("obs_yawrate_norm", mode)
    return float(cfg_scale_rad_s) if mode == "fixed" else float(r_max_rps)


def body_motion_features(measurement, speed_div, yaw_div):
    """[surge / speed_div, sway / speed_div, yaw rate / yaw_div] each clipped to [-1, 1] ([N, 3] -> 3 x [N, 1]),
    the same ops as HazardNavEnv._body_motion_observation with the divisors as arguments."""
    torch = _torch()
    surge = torch.clamp(measurement[:, 0:1] / speed_div, min=-1.0, max=1.0)
    sway = torch.clamp(measurement[:, 1:2] / speed_div, min=-1.0, max=1.0)
    yaw = torch.clamp(measurement[:, 2:3] / yaw_div, min=-1.0, max=1.0)
    return surge, sway, yaw


def sk_timer_feature(t_s, first_entry_s):
    """Spec 8 station keeping: (t - a) / 80 after the first entry a, -1 before (not clipped: the episode is settled
    at a+80)."""
    torch = _torch()
    t = torch.as_tensor(t_s, dtype=torch.float64)
    a = torch.as_tensor(first_entry_s, dtype=torch.float64, device=t.device)
    return torch.where(torch.isfinite(a), (t - a) / SK_HOLD_END_S, torch.full_like(t, -1.0))


# ------------------------------------------------------------------ obs_frames (spec 8, moving basin; owner 2026-11-25)
FRAME_INTERVAL_STOP_FRACTION = 0.25             # spec 8: the frames are 0.25 x t_stop apart


def frame_interval_ticks(stop_time_s, control_dt_s):
    """SUPERSEDED for the env by FRAME_OFFSETS_S (2026-11-27); kept as the reference of the old rule. Spec 8 interval
    0.25 x t_stop in control ticks: the NEAREST tick (controller choice 2026-11-26: BlueBoat 0.25 x 0.808 s = 0.202 s
    -> 12 ticks of 1/60 s, WAM-V 0.25 x 1.930 s = 0.4825 s -> 29 ticks); at least 1."""
    ticks = FRAME_INTERVAL_STOP_FRACTION * float(stop_time_s) / float(control_dt_s)
    return max(1, int(math.floor(ticks + 0.5)))


# obs_frames unequal spacing (GPT 2026-11-27 second recommendation, adopted by the controller; R/GPT_obstacle_penalty_
# frame_spacing_opinion_20261127.txt item 2): the frames are t, t - K1, t - K2 with per-vessel constants (seconds), the
# short gap keeps the current avoidance timing, the long gap gives a lateral shift above the alignment error
FRAME_OFFSETS_S = {"blueboat": (0.2, 0.6), "wamv": (0.5, 1.4)}
# 史进 12-10 (MW-P3): both vessels can use the same longer history.
FRAME_SPACINGS = {"vessel": FRAME_OFFSETS_S, "0p5_1p5": dict.fromkeys(FRAME_OFFSETS_S, (0.5, 1.5))}
FRAME_OFFSETS_RULE = ("obs_frames 3 vessel-default frame offsets (2026-11-27, GPT item 2 adopted): BlueBoat t - 0.2 s, t - 0.6 s; WAM-V "
                      "t - 0.5 s, t - 1.4 s; nearest control tick (1/60 s: 12 / 36 and 30 / 84 ticks). With 0p5_1p5 both use 0.5 s / 1.5 s.")


def frame_vessel_key(vehicle):
    text = str(vehicle).lower().replace("-", "").replace("_", "")
    if "wamv" in text:
        return "wamv"
    if "blueboat" in text:
        return "blueboat"
    raise TermsError("obs_frames: no frame offsets for vehicle %r" % (vehicle,))


def frame_offset_ticks(vehicle, control_dt_s, spacing="vessel"):
    """The obs_frames offsets of a vehicle in control ticks (nearest tick, at least 1, strictly increasing)."""
    out = tuple(max(1, int(math.floor(float(s) / float(control_dt_s) + 0.5)))
                for s in FRAME_SPACINGS[spacing][frame_vessel_key(vehicle)])
    if any(b <= a for a, b in zip(out, out[1:])):
        raise TermsError("obs_frames offsets %r are not strictly increasing" % (out,))
    return out


REPROJECT_MODES = ("interp_fill", "interp", "nearest")   # obs_frames re-projection, default first: 'interp_fill'
#                                                          (2026-11-27, controller; R/RESULT_astern_refund_obsframes_
#                                                          interp_20261126.md); 'interp' was the default 11-26 late,
#                                                          'nearest' = 800ceea (comparison only)
REPROJECT_PARALLEL_EPS = 1.0e-12
REPROJECT_U_TOL = 1.0e-9


def reproject_ray_frame(rays_m, xy, yaw, now_xy, now_yaw, angles, max_range_m, mode="interp", jump_m=None):
    """Spec 8 'aligned to the current estimated pose': an OLDER ray frame's hit points re-expressed in the CURRENT
    body frame, then turned back into ranges along the fan's rays.

    rays_m [N, R] (metres, the frame's own ranges; >= max_range_m = no hit), xy [N, 2] / yaw [N] the pose the frame was
    taken at, now_xy [N, 2] / now_yaw [N] the current pose, angles [R] the fan's angles from the bow (counter-clockwise,
    evenly spaced over a full turn). Returns [N, R] float64 metres.

    (This function's own keyword default stays 'interp'; the ENV default is REPROJECT_MODES[0] = 'interp_fill' since
    2026-11-27, the obs_frames_reproject switch.)
    mode 'interp' (env default 2026-11-26 late .. 11-27, controller; RESULT_astern_refund_obsframes_interp_20261126): each
    pair of hit points from ADJACENT source rays (j, j+1 mod R; both hit, |range_j - range_(j+1)| <= jump_m [N], the
    largest pillar diameter: no bridge across a no-hit ray or a range jump) is a segment in the current body frame; the
    range of target ray i = the nearest intersection (t > 0) of the ray with any such segment (linear interpolation in
    the plane between the two neighbours); no supporting segment -> max range; an intersection at or beyond max range
    -> max range. An isolated hit (no neighbour qualifies) supports nothing.
    mode 'nearest' (the 800ceea rule, kept for comparison): each hit point -> the ray whose angle is NEAREST to its
    bearing; two points in one ray -> the nearer; a ray with no point (or only points at or beyond max range) -> max
    range.
    mode 'interp_fill' (the env default since 2026-11-27, controller): 'interp' where it finds a segment, the
    'nearest' value on the rays where it finds none (isolated hits and the pillar edges a sub-ray shift uncovers keep
    a point instead of vanishing)."""
    if mode not in REPROJECT_MODES:
        raise TermsError("reproject mode %r is not one of %r" % (mode, REPROJECT_MODES))
    if mode == "interp":
        return _reproject_interp(rays_m, xy, yaw, now_xy, now_yaw, angles, max_range_m, jump_m)
    if mode == "interp_fill":
        torch = _torch()
        lin = _reproject_interp(rays_m, xy, yaw, now_xy, now_yaw, angles, max_range_m, jump_m)
        near = reproject_ray_frame(rays_m, xy, yaw, now_xy, now_yaw, angles, max_range_m, mode="nearest")
        return torch.where(lin < float(max_range_m), lin, near)
    torch = _torch()
    rays = torch.as_tensor(rays_m, dtype=torch.float64)
    dev = rays.device
    xy = torch.as_tensor(xy, dtype=torch.float64, device=dev)
    yaw = torch.as_tensor(yaw, dtype=torch.float64, device=dev)
    now_xy = torch.as_tensor(now_xy, dtype=torch.float64, device=dev)
    now_yaw = torch.as_tensor(now_yaw, dtype=torch.float64, device=dev)
    ang = torch.as_tensor(angles, dtype=torch.float64, device=dev).reshape(1, -1)
    count = int(ang.shape[-1])
    max_range = float(max_range_m)
    hit = rays < max_range
    bearing = yaw.unsqueeze(-1) + ang
    px = xy[:, 0:1] + rays * torch.cos(bearing) - now_xy[:, 0:1]
    py = xy[:, 1:2] + rays * torch.sin(bearing) - now_xy[:, 1:2]
    c, s = torch.cos(now_yaw).unsqueeze(-1), torch.sin(now_yaw).unsqueeze(-1)
    bx, by = c * px + s * py, -s * px + c * py
    rng = torch.sqrt(bx * bx + by * by)
    step = 2.0 * math.pi / count
    rel = torch.remainder(torch.atan2(by, bx) - ang[:, :1], 2.0 * math.pi)
    index = torch.remainder(torch.floor(rel / step + 0.5).to(torch.long), count)
    valid = hit & (rng < max_range)
    values = torch.where(valid, rng, torch.full_like(rng, max_range))
    out = torch.full_like(rays, max_range)
    return out.scatter_reduce(-1, index, values, reduce="amin", include_self=True)


def _reproject_interp(rays_m, xy, yaw, now_xy, now_yaw, angles, max_range_m, jump_m):
    """reproject_ray_frame mode 'interp' (see there)."""
    torch = _torch()
    rays = torch.as_tensor(rays_m, dtype=torch.float64)
    dev = rays.device
    if jump_m is None:
        raise TermsError("reproject mode 'interp' needs jump_m (the largest pillar diameter, metres)")
    xy = torch.as_tensor(xy, dtype=torch.float64, device=dev)
    yaw = torch.as_tensor(yaw, dtype=torch.float64, device=dev)
    now_xy = torch.as_tensor(now_xy, dtype=torch.float64, device=dev)
    now_yaw = torch.as_tensor(now_yaw, dtype=torch.float64, device=dev)
    ang = torch.as_tensor(angles, dtype=torch.float64, device=dev).reshape(-1)
    jump = torch.as_tensor(jump_m, dtype=torch.float64, device=dev).reshape(-1, 1).expand(rays.shape[0], 1)
    max_range = float(max_range_m)
    hit = rays < max_range
    # the source hit points -> world -> current body frame
    bearing = yaw.unsqueeze(-1) + ang.unsqueeze(0)
    px = xy[:, 0:1] + rays * torch.cos(bearing) - now_xy[:, 0:1]
    py = xy[:, 1:2] + rays * torch.sin(bearing) - now_xy[:, 1:2]
    c, s = torch.cos(now_yaw).unsqueeze(-1), torch.sin(now_yaw).unsqueeze(-1)
    bx, by = c * px + s * py, -s * px + c * py                       # [N, R]
    # segments between source-adjacent rays j -> j+1 (wrap), both hit, no range jump beyond a pillar diameter
    nx, ny = torch.roll(bx, -1, dims=-1), torch.roll(by, -1, dims=-1)
    nr, nh = torch.roll(rays, -1, dims=-1), torch.roll(hit, -1, dims=-1)
    seg_ok = hit & nh & ((rays - nr).abs() <= jump)                  # [N, S] (S = R segments)
    ex, ey = nx - bx, ny - by
    # target rays d_i = (cos a_i, sin a_i) in the body frame; t d = A + s E  ->  t = (A x E) / (d x E),
    # s = (A x d) / (d x E)
    dx, dy = torch.cos(ang).view(1, -1, 1), torch.sin(ang).view(1, -1, 1)            # [1, R, 1]
    ax_, ay_ = bx.unsqueeze(1), by.unsqueeze(1)                                       # [N, 1, S]
    ex_, ey_ = ex.unsqueeze(1), ey.unsqueeze(1)
    denom = dx * ey_ - dy * ex_                                                       # [N, R, S]
    a_cross_e = ax_ * ey_ - ay_ * ex_
    a_cross_d = ax_ * dy - ay_ * dx
    ok = seg_ok.unsqueeze(1) & (denom.abs() > REPROJECT_PARALLEL_EPS)
    safe = torch.where(ok, denom, torch.ones_like(denom))
    t = a_cross_e / safe
    u = a_cross_d / safe
    # (a target ray through a segment END is inside: float tolerance on the segment parameter)
    ok = ok & (t > 0.0) & (u >= -REPROJECT_U_TOL) & (u <= 1.0 + REPROJECT_U_TOL)
    t = torch.where(ok, t, torch.full_like(t, math.inf))
    out = t.amin(dim=-1)                                                              # [N, R]
    return torch.where(out < max_range, out, torch.full_like(out, max_range))


# ------------------------------------------------------------------ vessel constants
def vessel_constants(vehicle):
    """{top_speed_mps, stop_time_s, r_max_rps, length_scale, hull_length_m, vertices_com} of a journal vehicle.
    t_stop = the measured crash-stop time at top speed WITHOUT the reaction time (manoeuvre_table_v1.json stop_s at
    U_top: BlueBoat 0.808 s, WAM-V 1.930 s = spec 1's 0.81 / 1.93); r_max = ManoeuvreTable.r_max_rps (largest measured
    yaw rate in the operating range); U_top = the referee's / registry's top speed; s = journal_cfg_v2 length_scale;
    L = the bow-to-stern extent of the collision polygon (= ppo_vnext_a11.hull_length_m)."""
    from . import journal_cfg_v2
    from .conditions.sa_hazard import tables
    record = journal_cfg_v2.vessel_record(vehicle)
    table = tables.load_manoeuvre_table(vehicle)
    poly = [(float(x), float(y)) for x, y in record.polygon_com_xy_m]
    xs = [p[0] for p in poly]
    return {"vehicle": vehicle, "top_speed_mps": float(table.top_speed_mps), "stop_time_s": float(table.stop[-1]),
            "r_max_rps": float(table.r_max_rps), "r_max_speed_mps": float(table.r_max_speed_mps),
            "length_scale": float(record.length_scale), "hull_length_m": max(xs) - min(xs),
            "vertices_com": poly, "manoeuvre_table_sha256": table.payload_sha256}


__all__ = ["TERMS_VERSION", "SWITCHES3", "DEFAULTS3", "PROGRESS_AMPLITUDE", "CAPS", "CAP_TOTAL", "TermsError",
           "check_switch3", "step_charge", "progress_fraction", "progress_fraction_ref", "potential",
           "progress_reward", "progress_reward_ref", "time_cost_h", "to_body", "rotate_to_body",
           "polygon_disk_clearance", "hull_disk_contact_time", "contact_intensity", "edge_intensity",
           "warn_edge_intensity", "warn_step", "WARN_RATE_PER_S", "WARN_CAP", "WARN_EDGE_BAND_M", "WARN_EDGE_WEIGHT",
           "task11_arrival", "task11_schedule_m", "task11_lag_step", "TASK11_PROGRESS", "TASK11_GATE", "TASK11_ARRIVE", "TASK11_LATE_DROP",
           "TASK11_SAFE_FAILURE", "TASK11_GRACE_S", "TASK11_LAG_MARGIN_M", "TASK11_LAG_RATE", "TASK11_LAG_CAP",
           "TASK11_CIRCLE_CAP",
           "first_hit_mask", "obstacle_intensity", "astern_step", "astern_step_ref", "CircleTerm", "circle_h_ref",
           "offline_h", "sk_window_step", "dock_entry_charge", "speed_divisor", "yaw_rate_divisor",
           "body_motion_features", "sk_timer_feature", "vessel_constants", "line_progress", "trapezoid_detour",
           "FRAME_INTERVAL_STOP_FRACTION", "frame_interval_ticks", "reproject_ray_frame", "AsternEvent",
           "astern_event_ref", "ASTERN_EVENT_FIRST", "ASTERN_EVENT_RATE", "ASTERN_EVENT_RATE_UNIT", "ASTERN_EVENT_CAP",
           "ASTERN_EVENT_GAP_S", "REPROJECT_MODES", "HINT_ZONE_L", "HINT_PAY", "HINT_RESET_L", "HINT_CAP", "HINT_RULE",
           "hint_intensity", "hint_intensity_ref", "min_detected_clearance", "ObstacleHint", "obstacle_hint_ref",
           "FRAME_OFFSETS_S", "FRAME_OFFSETS_RULE", "frame_vessel_key", "frame_offset_ticks",
           "HINT2_TAU_STOP_MULTIPLE", "HINT2_CLOSING_EPS_MPS", "HINT2_RULE", "polygon_closest_boundary_point",
           "hint2_closing_time", "hint2_time_intensity", "hint2_intensity", "hint2_geometry_ref", "hint2_intensity_ref",
           "obstacle_hint_pay_ref"]
