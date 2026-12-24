"""A11 stage 3 on the path-hazard journal env (engine: tasks/_shared/a11_family.py). Built by PathHazardEnv._journal_init
only when an env-side A11 switch is not old (else env._a11 is None).

TWO ROUTES, kept separate by design (RESULT_path_hazard_uncap_a11_20261126):
  * the REFEREE route: route length L = frozen deadline / 2 = the layout's L_nom, the time-equivalent length of the D4
    witness route around the pillars (journal_referee_vnext.route_length, commit 678dac1; the k table was fitted on
    it). It gives the standard / extreme times of the tiers5 terminal tier and of the clock observation
    (a11_family.reset_rows -> ppo_vnext_a11.episode_lines from the FROZEN layout deadline).
  * the PPO PROGRESS route: the spec-11 trapezoid detour below (owner answer 11). It only shapes the progress
    potential Phi = 20 p (and the circling record); it never sets a time.

rw_terminal tiers5 (spec 4, as the other families): the OLD terminal terms of the bound reward are taken back, as the
bound reward computed them on the step the episode ends:
  * the goal bonus (cfg.terminate_on_outcome): clean last gate x (reward_goal_entry_bonus + reward_goal_time_bonus x
    remaining fraction of max_episode_length), path_hazard_env._get_rewards;
  * the collision charge: reward version 1 = the current-pose contact entry (-reward_contact_entry_penalty) and dwell
    (-reward_contact_dwell_penalty) terms of the same reward (as a11_hazard_nav under its version 1); version 2 = the
    task-side failure charge -25 (journal_failure_charge mode "contact": it already replaced entry / dwell);
then the spec-4 tier is paid once (a11_family.settle; outcome = the oracle's episode_success / time_to_success).
Under tiers5 the contract twin's deadline is the applied extreme time (first control tick at or after T_ext; under the
v-next referee not capped at the frozen deadline: the env runs the deadline uncap, path_hazard_env._journal_reset_idx).
obs_clock: + 2 numbers (ppo_vnext_a11.clock_features over the referee lines), 46 -> 48.
gamma_rule / budget_rule vnext (trainer side): accepted (referee lines exist; scripts/ppo_vnext_a11.frozen_deadline_of).
What else runs:
  * rw_progress_amp vnext (spec 3, 11; owner 11-26 'progress 20 over the whole line, no gate bonus'): the old reward's
    reference_reward_progress_scale x (distance to the active gate before - after) (raw metres, 20 per metre) and the
    gate bonus (the ThreadingPassage payment) are taken back; Phi = 20 p is paid with p on the DETOUR ROUTE:
      - the line start -> gate 1 .. gate G; each segment that carries a designated line blocker (the layout's
        designated_blocker_segments; blocker j = static obstacle j, placed in sorted segment order by
        journal_layouts_v2._cand_path_hazard) is replaced by A12's 45-degree trapezoid around it on BOTH sides (owner
        answer 11; ppo_vnext_a11_terms.trapezoid_detour, clearance = lateral half extent + 0.20 m x s);
      - the boat's point is projected on both side polylines and the nearer one counts ('whichever side the boat is
        nearer to', spec 11); the side's arc is mapped onto the segment's effective arc (A12 LineRoute: the detour
        region [s1, s4] counts as the shorter side's length);
      - owner answer 2: the nearest point on the referee's current required segment (oracle next_gate) OR the
        previous one, p = effective arc / effective total, clipped to [0, 1].
  * rw_progress_clawback (with tiers5, answer 8): the engine's rule (Phi target 0 on the ending step).
  * The five en-route terms (task card T20261201-05, taskbook B4; each a switch, default = the old reward; each needs
    tiers5, answer 8). Each 'old' term below is the bound reward's own term (path_hazard_env._get_rewards), recomputed
    on the same state right after it ran, and taken back when the new term is on (a11_family.stage3_delta):
      - rw_time_cost vnext (spec 5.1, h = 1 every tick, no hold phase on this task): takes back the 'swift' tax
        -reward_swift_scale x dt x (1 - min(1, |v_COM| / SPEED_SCALE_MPS)) (the old low-speed fee; spec 5.1 'old slow
        fee out'). The goal time bonus is a terminal term (tiers5 takes it back), not this one.
      - rw_obstacle vnext / hint1 / hint2 (spec 5.2 / 19 / 21): takes back the clearance barrier
        -reward_clearance_scale x dt x proximity^2 and the per-ray log field -prox_cost (both obstacle terms of the old
        reward). The disks = every storage column the rays can see (static pillars, the appearing cylinder: both in
        obstacle_active; the visible D7 intruder), env-local exact centres / radii; 'detected' = the first hit of at
        least one of the 36 rays within ray_max_range_m (the observation's own ray rule, _journal_ray_ranges: the
        static mask through the analytic rays, the visible D7 slot through its point-return proxy = visible).
        The contact entry / dwell charges are the collision's (tiers5 takes them back), not this term.
      - rw_astern vnext (spec 5.3): takes back the reverse-action tax -reward_reverse_action_scale x dt x relu(-a0)^2.
      - rw_circle on (spec 5.4): no old term; the circling record = the detour-route progressed arc, then (past the
        route's end) the distance to the last gate circle (A04 Q1, a11_family.circling_step 'goal_gap').
      - rw_offline on (spec 5.5 + 11): no old term; e = min(the referee's cross-track error to its current required
        segment (oracle prev_xte), the distance to either side polyline of that segment's detour), and e = 0 inside
        either side's trapezoid (the region between the line and the detour leg: the 'corridor' of spec 11);
        R = the referee's gate radius; h = min(1, (e / R)^2). On a segment without a blocker this is the referee's
        cross-track error (the same rule as path following).
    The astern and circling RULES of the tier (abnormal tier) run whatever these switches are (engine).
  * obs_speed_norm / obs_yawrate_norm: the three kinematic numbers at the end of the 46-number observation.
  * rw_task11 on (task 11 'gate-to-point obstacle avoidance', 第 11 题奖励_新设计和账本_20261215_v2.md 44a5bf05, 史进
    12-15 via 总管; needs tiers5, rw_progress_amp vnext, claw-back off, rw_route off, kext_table bing):
      - progress: Phi = 20 p on the DETOUR route above (= -c x route left with c = 20 / its length, up to a constant), paid
        as the plain difference Phi' - Phi every tick (no discount, no running max, no claw-back: back = minus, the
        ending tick keeps its true Phi);
      - gates: + 3 the first time the referee records each of the 4 gates (the 4th = the goal), never taken back;
      - settlement: a success (the referee on 丙: t <= T_ext) pays 65 / 60 / 50 at T_direct / T_std / T_ext, linear
        (T_direct = referee route length / U_top, dwell 0); safe failure - 15; abnormal - 25 and dangerous as tiers5;
      - behind schedule: the schedule wants L x clip((t - 5 s) / (T_ext - 5 s), 0, 1) metres of the SAME detour route
        (L = its length, the done metres = p x L); while the boat is more than 4 m behind it: 0.3 per second, at most 10
        per episode, kept in a success;
      - rw_circle (if on): cap 6 instead of 1 (spec-5 formula cap x h x dt / T_ext), kept in a success.
    The time cost, the warning (rw_pillar_warn), the long-astern event and the crash value are their own switches.
  * rw_task11_lag std1 (task 11 v3, 12-15 via 总管; with rw_task11; default v2 = the rule above): the narrow gate's charge:
    the schedule wants (L - goal radius) x clip((t - 2 s) / (T_std - 2 s), 0, 1) metres; more than 3 m behind costs 1.5
    per second, at most 40 per episode, kept in a success; t = the clock the policy observes.
  * route_starts on (with rw_task11; training only; the rule of the narrow gate / iceberg, hazard_nav/a11_route.py): 40 % of
    all training episodes start part-way, evenly over the four gate legs (start -> gate 1, .., gate 3 -> gate 4). Episodes
    of the components with an intruder (dynamic, appearing: their encounters are planned from the formal start) always
    start formally; the other components make up the 40 %.
      - the point: uniform along the leg of the layout's WITNESS route (collision-free, through every gate; not the straight
        line, which runs through the blockers), then +- 2 m sideways, the leg's heading +- 30 deg, 0 .. 2 m/s ahead; refused
        and redrawn (TRIES) unless the hull is inside the bounds, hull and centre stay 1.5 m from every pillar, the hull at any
        heading clears every pillar on the way from the route point to the start, and the centre is 1 m outside the NEXT gate's circle (it must not pay
        at once); no point after TRIES = the formal start, counted;
      - the gates behind it are already passed (the referee's gate list, the observation's stage and target, the passage
        twin); they pay nothing;
      - progress: the same Phi = 20 p on the same detour route, phi_prev = Phi(start): only the rest of the way pays;
      - the clock (observation, schedule, arrival, verdict, deadline) starts at p x T_direct x U(1.1, 1.4), on the tick grid.
"""
from __future__ import annotations

import importlib
import math

import numpy as np
import torch

from .._shared import a11_family as F
from .._shared import journal_cfg_v2 as plans
from .._shared import ppo_vnext_a11_terms as TM

EDGE_CLEAR_REF_M = 0.20                  # spec 11: clearance >= half beam + 0.20 m x s
SIDE_POINTS = 6                          # a, entry, corner, corner, exit, b
START_SEED = 20261215                    # route_starts: the draws' own stream [cfg.seed, START_SEED, env, episode]


def witness_legs(layout):
    """route_starts: (witness polyline [V, 2] env-local, [(arc from, arc to) of leg 0 .. G - 1]): leg k runs from gate k (0 =
    the start) to gate k + 1. Every journal gate is a vertex of the witness polyline (path_hazard_journal.d7_nominal_route)."""
    line = np.asarray([(float(v[0]), float(v[1])) for v in layout.witness.vertices_m], dtype=np.float64)
    arcs = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))))
    tol = 1.0e-6 * float(layout.params["length_scale"])
    cuts, j = [0.0], 0
    if math.hypot(*(line[0] - np.asarray(layout.start, dtype=np.float64))) > tol:
        raise F.A.A11Error("route_starts: the witness route does not begin at the start")
    for g in np.asarray(layout.waypoints, dtype=np.float64):
        j += 1
        while j < len(line) and math.hypot(*(line[j] - g)) > tol:
            j += 1
        if j >= len(line):
            raise F.A.A11Error("route_starts: a gate is not a vertex of the witness route")
        cuts.append(float(arcs[j]))
    return line, list(zip(cuts, cuts[1:]))


def draw_start(rng, layout, vertices, leg, numbers=None):
    """(x, y, yaw, speed, tries) on gate leg ``leg`` (0-based) or None after TRIES draws (module docstring route_starts)."""
    from ..hazard_nav import a11_route as ROUTE
    n = ROUTE.start_numbers(None) if numbers is None else numbers       # WAM-V conversion 12-21; None = small boat
    line, legs = witness_legs(layout)
    lo, hi = legs[leg]
    centers = np.asarray(layout.centers, dtype=np.float64).reshape(-1, 2)
    radii = np.asarray(layout.radii, dtype=np.float64).reshape(-1)
    parts = np.diff(line, axis=0)
    lens = np.hypot(parts[:, 0], parts[:, 1])
    ends = np.cumsum(lens)
    gate = np.asarray(layout.waypoints, dtype=np.float64)[leg]
    keep = float(layout.params["gate_radius_m"]) + n["goal_margin_m"]
    b = [float(v) for v in layout.bounds_m]
    reach = float(np.hypot(*np.asarray(vertices, dtype=np.float64).T).max())      # the whole hull at any heading
    for tries in range(1, ROUTE.TRIES + 1):
        s, jit, turn, speed = rng.random(), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.random()
        s = lo + s * (hi - lo)
        i = min(int(np.searchsorted(ends, s)), len(lens) - 1)
        if lens[i] <= 0.0:
            continue
        d = parts[i] / lens[i]
        p = line[i] + d * (s - (ends[i] - lens[i]))
        q = p + n["jitter_m"] * jit * np.array((-d[1], d[0]))
        yaw = math.atan2(d[1], d[0]) + ROUTE.HEADING_RAD * turn
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        hull = ROUTE.hull_at(vertices, q[0], q[1], yaw)
        if not (b[0] < hull[:, 0].min() and hull[:, 0].max() < b[1] and b[2] < hull[:, 1].min()
                and hull[:, 1].max() < b[3]):
            continue
        if math.hypot(*(q - gate)) < keep:
            continue
        if len(centers) and float((np.hypot(*(centers - q).T) - radii).min()) < n["clearance_m"]:
            continue
        if ROUTE.hull_clearance(hull, centers, radii) < n["clearance_m"] or \
                not ROUTE.segment_clear(p, q, centers, radii, reach):
            continue
        return float(q[0]), float(q[1]), yaw, n["speed_mps"] * speed, tries
    return None


def detour_tables(route, blockers, clearance):
    """Per row (numpy): route [K+1, 2], blockers {segment k (0-based): (cx, cy, r)}, clearance (m) ->
    dict(sides [K, 2, 6, 2], start A [K], span B [K, 2], nominal [K], eff [K], cum [K+1], blocked [K] (1.0 = the
    segment carries a detour))."""
    route = np.asarray(route, dtype=np.float64)
    k_count = route.shape[0] - 1
    blocked = np.zeros(k_count)
    sides = np.zeros((k_count, 2, SIDE_POINTS, 2))
    start = np.zeros(k_count)
    span = np.zeros((k_count, 2))
    nominal = np.zeros(k_count)
    eff = np.zeros(k_count)
    for k in range(k_count):
        a, b = route[k], route[k + 1]
        length = float(np.hypot(*(b - a)))
        if k not in blockers:
            for s in range(2):
                sides[k, s] = [a, a, a, b, b, b]
            start[k], span[k], nominal[k], eff[k] = length, 0.0, 0.0, length
            continue
        cx, cy, r = blockers[k]
        blocked[k] = 1.0
        det = TM.trapezoid_detour(a, b, (cx, cy), r, clearance)
        for s, sgn in enumerate((1, -1)):
            side = det[sgn]
            poly = [tuple(a)] + [tuple(q) for q in side["poly"]] + [tuple(b)]
            sides[k, s] = poly
            pre = side["s1"] - det["s1"]
            post = det["s4"] - side["s4"]
            span[k, s] = pre + side["length_m"] + post
        start[k] = det["s1"]
        nominal[k] = det["nominal_m"]
        eff[k] = length - (det["s4"] - det["s1"]) + det["nominal_m"]
    cum = np.concatenate([[0.0], np.cumsum(eff)])
    return dict(sides=sides, start=start, span=span, nominal=nominal, eff=eff, cum=cum, blocked=blocked)


def _polyline_nearest(p, pts):
    """p [N, 2], pts [N, V, 2] -> (distance [N], arc of the nearest point from pts[:, 0] [N])."""
    a, b = pts[:, :-1], pts[:, 1:]
    e = b - a
    ll = (e * e).sum(-1)
    t = torch.where(ll > 0.0, (((p.unsqueeze(1) - a) * e).sum(-1) / ll.clamp_min(1e-30)).clamp(0.0, 1.0),
                    torch.zeros_like(ll))
    near = a + t.unsqueeze(-1) * e
    dist = torch.linalg.vector_norm(p.unsqueeze(1) - near, dim=-1)               # [N, V-1]
    lengths = torch.sqrt(ll)
    cum = torch.cat((torch.zeros_like(lengths[:, :1]), torch.cumsum(lengths, -1)[:, :-1]), -1)
    best, index = dist.min(dim=-1)
    rows = torch.arange(p.shape[0], device=p.device)
    arc = cum[rows, index] + t[rows, index] * lengths[rows, index]
    return best, arc


def segment_progress(p, sides, start, span, nominal, k):
    """(distance, effective arc within segment k, side index) of points p on the nearer side of segment k (0-based
    per row tensor). sides [N, K, 2, 6, 2] etc."""
    rows = torch.arange(p.shape[0], device=p.device)
    out_d, out_arc = [], []
    for s in range(2):
        d, u = _polyline_nearest(p, sides[rows, k, s])
        a = start[rows, k]
        b = span[rows, k, s]
        nom = nominal[rows, k]
        inside = u <= a + b
        mapped = torch.where(b > 0.0, a + (u - a) * nom / b.clamp_min(1e-30), a)
        arc = torch.where(u <= a, u, torch.where(inside, mapped, a + nom + (u - a - b)))
        out_d.append(d)
        out_arc.append(arc)
    d = torch.stack(out_d, -1)
    arc = torch.stack(out_arc, -1)
    side = d.argmin(-1)
    return d.gather(-1, side.unsqueeze(-1)).squeeze(-1), arc.gather(-1, side.unsqueeze(-1)).squeeze(-1), side


def detour_progress(p, tables, current):
    """Owner answers 2 + 11: p [N, 2] env-local, current [N] long 1..K (the referee's required segment). Returns
    (fraction [N] in [0, 1], effective arc [N], distance [N], segment [N] 1-based)."""
    sides, start, span, nominal, cum = (tables[k] for k in ("sides", "start", "span", "nominal", "cum"))
    rows = torch.arange(p.shape[0], device=p.device)
    k_cur = current - 1
    k_prev = (current - 2).clamp(min=0)
    d_cur, a_cur, _ = segment_progress(p, sides, start, span, nominal, k_cur)
    d_prev, a_prev, _ = segment_progress(p, sides, start, span, nominal, k_prev)
    use_prev = d_prev < d_cur
    arc = torch.where(use_prev, cum[rows, k_prev] + a_prev, cum[rows, k_cur] + a_cur)
    dist = torch.where(use_prev, d_prev, d_cur)
    total = cum[:, -1].clamp_min(1e-12)
    return torch.clamp(arc / total, 0.0, 1.0), arc, dist, torch.where(use_prev, k_prev, k_cur) + 1


def in_quad(p, quad):
    """p [N, 2], quad [N, 4, 2] (convex, either orientation) -> [N] True inside or on the edge; a quad of zero area
    (an unblocked segment's collapsed side) contains nothing."""
    v = quad
    w = torch.roll(v, -1, dims=1)
    edge = w - v
    rel = p.unsqueeze(1) - v
    cross = edge[..., 0] * rel[..., 1] - edge[..., 1] * rel[..., 0]                 # [N, 4]
    area2 = (v[..., 0] * w[..., 1] - w[..., 0] * v[..., 1]).sum(-1)                 # 2 x signed area
    scale = torch.linalg.vector_norm(edge, dim=-1).amax(-1).clamp_min(1e-30)
    tol = 1e-12 * scale * scale                                                     # [N]
    inside = torch.where((area2 > 0.0).unsqueeze(-1), cross >= -tol.unsqueeze(-1), cross <= tol.unsqueeze(-1)).all(-1)
    return inside & (area2.abs() > tol)


def detour_offline(p, tables, current, e_ref):
    """Spec 5.5 + 11 on the detour route: (e [N], in_corridor [N]). p [N, 2] env-local, current [N] long 1..K (the
    referee's required segment), e_ref [N] the referee's cross-track error to that segment. e = min(e_ref, distance
    to either side polyline of segment ``current``); in_corridor = the segment carries a detour and p lies inside either
    side's trapezoid (line entry, the two leg corners, line exit = side points 1..4)."""
    sides = tables["sides"]
    rows = torch.arange(p.shape[0], device=p.device)
    k = current - 1
    e = e_ref.to(torch.float64)
    inside = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
    blocked = tables["blocked"][rows, k] > 0.5
    for s in range(2):
        poly = sides[rows, k, s]                                                    # [N, 6, 2]
        d, _ = _polyline_nearest(p, poly)
        e = torch.minimum(e, d)
        inside = inside | in_quad(p, poly[:, 1:5])
    return e, inside & blocked


class A11PathHazard(F.A11Family):
    carrier = "path_hazard"

    def __init__(self, env, switches):
        super().__init__(env, switches)
        k = int(env.cfg.num_waypoints)
        f64 = dict(dtype=torch.float64, device=self.device)
        self.tables = {"sides": torch.zeros((self.n, k, 2, SIDE_POINTS, 2), **f64),
                       "start": torch.zeros((self.n, k), **f64), "span": torch.zeros((self.n, k, 2), **f64),
                       "nominal": torch.zeros((self.n, k), **f64), "cum": torch.zeros((self.n, k + 1), **f64),
                       "blocked": torch.zeros((self.n, k), **f64)}
        self.route_max = switches.get("rw_route") == "max"
        if self.route_max:
            from ..hazard_nav import a11_route
            self.route_rules = a11_route
            self.gate_paid = torch.zeros((self.n, self.route_rules.GATE_COUNT[self.task]), dtype=torch.bool, device=self.device)
            self.arrival_v2 = self._zeros()
        # rw_task11 (第 11 题奖励 v2 page 44a5bf05, 史进 12-15; module docstring 'rw_task11')
        self.task11 = switches.get("rw_task11", "off") == "on"
        if self.task11:
            self.progress_plain = True                          # Phi' - Phi, no discount, Phi never reset
            self.route_gates = True                             # route_gate_delta below, without rw_route max
            self.lag_on = True                                  # lag_charge below
            self.circle_cap = TM.TASK11_CIRCLE_CAP              # rw_circle cap 1 -> 6 (spec-5 formula)
            self.gate_paid = torch.zeros((self.n, k), dtype=torch.bool, device=self.device)
            self.lag_charged = self._zeros()
            self.lag_seconds = self._zeros()
            self.lag_book = {"charged": 0.0, "capped_rows": 0}
        self.lag_std = self.task11 and switches.get("rw_task11_lag", "v2") == "std1"
        # WAM-V conversion 12-21: the std1 charge's start / margin / rate and the route-start numbers of this vessel
        from ..hazard_nav import a11_route as ROUTE
        self.lag_start_s, self.lag_margin_m, self.lag_rate = (TM.TASK11_STD_START_S, TM.TASK11_STD_MARGIN_M,
                                                              TM.TASK11_STD_RATE)
        self.start_numbers = ROUTE.start_numbers(self.vscale)
        if self.vscale is not None:
            self.lag_start_s = self.vscale.start_grace_s(TM.TASK11_STD_START_S, ROUTE.WAMV_START_GRACE_S)
            self.lag_margin_m = self.vscale.metres(TM.TASK11_STD_MARGIN_M)
            self.lag_rate = self.vscale.rate_per_s(TM.TASK11_STD_RATE, self.vscale_run_ratio)
        self.route_starts_on = switches.get("route_starts", "off") == "on"
        if self.route_starts_on:
            if not self.task11:
                raise F.A.A11Error("route_starts on path_hazard needs rw_task11 on")
            self.hull_np = self.vertices.detach().to("cpu").numpy()
            self.start_override = {}                            # row -> (x, y, yaw, speed, gates passed, clock factor)
            self.start_kind = ["formal"] * self.n
            self.start_p = [0.0] * self.n
            self.start_share = None
            self.start_book = {"formal": 0, "intruder_formal": 0, "route": 0, "no_point": 0, "tries": 0, "tries_max": 0,
                               "legs": [0] * k}
            self.start_outcomes = {}
        record = plans.vessel_record(env.cfg.vehicle)
        self.clearance = (float(record.geometry.lateral_half_extent_m)
                          + EDGE_CLEAR_REF_M * float(env.cfg.journal_plan.params["length_scale"]))
        self.blocked_segments = 0
        self.offline_corridor_ticks = 0                         # rw_offline: row-ticks inside a detour corridor
        self.goal_xy = torch.zeros((self.n, 2), **f64)          # A04 Q1: the last gate (the route's end)

    def yaw_rate_obs_scale(self):
        return float(self.env._jph_yaw_rate_scale)

    def reset_geometry(self, ids, geometry):
        if self.route_max:
            # PH-P2: reset_rows runs before oracle.reset; clear only the new episodes.
            self.gate_paid[ids] = False
            for i in ids.tolist():
                self.arrival_v2[i] = self.route_rules.v2_line_s(self.task, self.lines[i], self.line_components[i])
        if self.task11:
            self.gate_paid[ids] = False
            self.lag_charged[ids] = 0.0
            self.lag_seconds[ids] = 0.0
        routes = geometry["routes"]
        centers, radii, layouts = geometry["centers"], geometry["radii"], geometry["layouts"]
        for row, i in enumerate(ids.tolist()):
            segs = sorted(int(s) for s in layouts[row].extras["designated_blocker_segments"])
            blockers = {k: (float(centers[row, j, 0]), float(centers[row, j, 1]), float(radii[row, j]))
                        for j, k in enumerate(segs)}
            self.blocked_segments += len(blockers)
            t = detour_tables(np.asarray(routes[row], dtype=np.float64), blockers, self.clearance)
            for key in self.tables:
                self.tables[key][i] = torch.as_tensor(t[key], dtype=torch.float64, device=self.device)
            self.route_total[i] = float(t["cum"][-1])
            end = np.asarray(routes[row], dtype=np.float64)[-1]
            self.goal_xy[i] = torch.as_tensor(end, dtype=torch.float64, device=self.device)

    # ------------------------------------------------------------ route_starts (module docstring)
    def route_draw_starts(self, ids, ordinals, layouts, starts, headings):
        """Draw every reset row's start into ``starts`` [k, 2] / ``headings`` [k] (float64 host tensors, in place); returns
        (gates already passed [k] list, speeds [k] float64 tensor)."""
        from ..hazard_nav import a11_route as ROUTE
        mixture = getattr(getattr(self.env, "_conditions", None), "training_mixture", None)
        book, legs = self.start_book, int(self.env.cfg.num_waypoints)
        if self.start_share is None:
            # the share of ALL episodes is 40 %: the other episodes make up for the intruder ones (as a11_hazard_nav)
            names = [] if mixture is None else [mixture.component(e, o).split(".")[0] for e in range(64)
                                                for o in range(60)]
            clean = sum(name not in ROUTE.INTRUDER_COMPONENTS for name in names)
            self.start_share = (1.0 - ROUTE.FORMAL_SHARE) * (len(names) / clean if clean else 1.0)
            book["share_without_intruders"] = round(self.start_share, 4)
        passed, speeds = [0] * len(ids), torch.zeros(len(ids), dtype=torch.float64)
        for row, (i, ordinal, layout) in enumerate(zip(ids, ordinals, layouts)):
            i = int(i)
            self.start_override.pop(i, None)
            if mixture is not None and mixture.component(i, int(ordinal)).split(".")[0] in ROUTE.INTRUDER_COMPONENTS:
                book["intruder_formal"] += 1
                continue
            rng = np.random.default_rng([int(getattr(self.env.cfg, "seed", 0) or 0), START_SEED, i, int(ordinal)])
            if float(rng.random()) >= self.start_share:
                book["formal"] += 1
                continue
            leg = int(rng.integers(legs))
            start = draw_start(rng, layout, self.hull_np, leg, self.start_numbers)
            if start is None:                                   # the formal start, counted
                book["no_point"] += 1
                book["tries"] += ROUTE.TRIES
                continue
            x, y, yaw, speed, tries = start
            book["route"] += 1
            book["legs"][leg] += 1
            book["tries"] += tries
            book["tries_max"] = max(book["tries_max"], tries)
            starts[row, 0], starts[row, 1], headings[row], speeds[row] = x, y, yaw, speed
            passed[row] = leg
            self.start_override[i] = (x, y, yaw, speed, leg, float(rng.uniform(*ROUTE.CLOCK_FACTOR)))
        return passed, speeds

    def reset_rows(self, ids, ordinals, frozen_deadlines, base_deadlines, spawn_yaws, geometry=None):
        deadlines = super().reset_rows(ids, ordinals, frozen_deadlines, base_deadlines, spawn_yaws, geometry)
        if not self.route_starts_on:
            return deadlines
        out = []
        for i, deadline in zip([int(i) for i in ids], deadlines):
            override = self.start_override.get(i)
            offset, p0, kind = 0.0, 0.0, "formal"
            if override is not None:
                x, y, _, _, done, factor = override
                row = {key: value[i:i + 1] for key, value in self.tables.items()}
                at = torch.tensor([[x, y]], dtype=torch.float64, device=self.device)
                p, _, _, _ = detour_progress(at, row, torch.tensor([done + 1], dtype=torch.long, device=self.device))
                p0 = float(p[0])
                offset = round(p0 * float(self.direct[i]) * factor / self.control_dt) * self.control_dt
                offset = min(offset, max(0.0, float(deadline) - self.control_dt))
                kind = "leg_%d" % (done + 1)
                self.gate_paid[i, :done] = True
                self.p_now[i] = p0
                self.phi_prev[i] = TM.TASK11_PROGRESS * p0
            self.clock_offset[i] = offset
            self.start_kind[i], self.start_p[i] = kind, p0
            out.append(float(deadline) - offset)
        return out

    def outcome(self, i):
        result = self.env._jph_oracle.result(i)
        success = bool(result.episode_success)
        if success and self.route_starts_on:                    # the time on the clock (offset 0 at a formal start)
            return success, float(result.time_to_success) + float(self.clock_offset[i])
        return success, (float(result.time_to_success) if success else None)

    def progress_potential(self, progress):
        if self.task11:
            # Phi = -c x (route left) = 20 p - 20 with c = 20 / route length; the engine pays Phi' - Phi, so the
            # constant -20 cancels and 20 p is used (Phi = 0 at the official start, as the engine's reset phi_prev = 0)
            return TM.TASK11_PROGRESS * progress["p"]
        if self.route_max:
            return self.route_rules.PROGRESS[self.task] * progress["p"]
        return super().progress_potential(progress)

    def route_gate_delta(self):
        # PH-P2 (12-10): the referee records all gates crossed before rewards run.
        passed = torch.isfinite(self.env._jph_oracle.gate_times).to(self.device)
        new = passed & ~self.gate_paid
        self.gate_paid |= passed
        price = TM.TASK11_GATE if self.task11 else self.route_rules.GATE[self.task]
        return price * new.sum(dim=1, dtype=torch.float64)

    def lag_charge(self, progress):
        """rw_task11 behind-schedule charge: the route metres done = p x route length (the detour route of the
        progress potential, the same route as the schedule), t = the episode time after this control tick."""
        t = self.env.episode_length_buf.to(device=self.device, dtype=torch.float64) * self.control_dt
        done_m = progress["p"].to(torch.float64) * self.route_total
        if self.route_starts_on:
            t = t + self.clock_offset                          # one clock for everything
        cap = TM.TASK11_LAG_CAP
        if self.lag_std:
            cap = TM.TASK11_STD_CAP
            radius = self.env._jph_oracle.gate_radius.to(device=self.device, dtype=torch.float64)
            charge, behind = TM.task11_std_lag_step(t, done_m, self.route_total - radius, self.standard, self.control_dt,
                                                    self.lag_charged, start_s=self.lag_start_s,
                                                    margin_m=self.lag_margin_m, rate_per_s=self.lag_rate)
        else:
            charge, behind = TM.task11_lag_step(t, done_m, self.route_total, self.extreme, self.control_dt,
                                                self.lag_charged)
        before = self.lag_charged
        self.lag_charged = self.lag_charged + charge
        self.lag_seconds = self.lag_seconds + behind.to(torch.float64) * self.control_dt
        if not self.validating:
            self.lag_book["charged"] += float(charge.sum())
            self.lag_book["capped_rows"] += int(((before < cap) & (self.lag_charged >= cap - 1.0e-12)).sum())
        return charge

    def settled(self, i, tier, value):
        if self.task11:
            if tier in F.SUCCESS_TIERS:
                value = TM.task11_arrival(self.outcome(i)[1], float(self.direct[i]), float(self.standard[i]),
                                          float(self.extreme[i]))
                if tier == "late":                                  # segment 3 (12-16)
                    value -= TM.TASK11_LATE_DROP
            elif tier == "safe_failure":
                value = TM.TASK11_SAFE_FAILURE
            return tier, value
        if self.route_max:
            if tier in F.SUCCESS_TIERS:
                value = self.route_rules.arrival_for(self.task, self.outcome(i)[1], float(self.direct[i]),
                                          float(self.standard[i]), float(self.extreme[i]), float(self.arrival_v2[i]))
            elif tier == "safe_failure":
                value = self.route_rules.SAFE_FAILURE
        return tier, value

    def settled_record(self, i):
        if self.task11:
            self.last_outcome[i].update(task11={"direct_time_s": float(self.direct[i]),
                                                "route_m": float(self.route_total[i]),
                                                "gate_sum": float(self.gate_sum[i]),
                                                "lag_charged": float(self.lag_charged[i]),
                                                "lag_seconds": float(self.lag_seconds[i]),
                                                "warn_charged": float(self.warn_charged[i]),
                                                "kext_table": self.kext_table})
            if self.lag_std:
                self.last_outcome[i]["task11"]["lag_rule"] = "std1"
            if self.route_starts_on:
                kind = self.start_kind[i]
                self.last_outcome[i]["task11"].update(route_start=kind, clock_offset_s=float(self.clock_offset[i]),
                                                      start_p=self.start_p[i])
                if not self.validating:
                    cell = self.start_outcomes.setdefault(kind, {})
                    tier = self.last_outcome[i]["tier"]
                    cell[tier] = cell.get(tier, 0) + 1
        if self.route_max:
            self.last_outcome[i].update(arrival_family=self.route_rules.arrival_family(self.task),
                                        direct_time_s=float(self.direct[i]), v2_line_s=float(self.arrival_v2[i]),
                                        gate_sum=float(self.gate_sum[i]))

    def before_inner(self):
        return {"prev_target": self.env._prev_target_distance.clone(),
                "contact_before": self.env._contact_prev.clone()}

    def old_terminal(self, snap):
        """float64 [n]: the bound reward's old terminal terms (module docstring), recomputed with its own formulas."""
        env, cfg = self.env, self.env.cfg
        goal = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        if cfg.terminate_on_outcome:
            remaining_fraction = torch.clamp(1.0 - env.episode_length_buf.float() / float(env.max_episode_length),
                                             min=0.0, max=1.0)
            goal = env._clean_last_gate_this_step.float() * (cfg.reward_goal_entry_bonus
                                                             + cfg.reward_goal_time_bonus * remaining_fraction)
        if getattr(env, "_jfail_version", 1) == 2:
            collision = F.failure_charge(env)
        else:
            now = env._contact_prev
            entry = (now & ~snap["contact_before"]).to(torch.float64)
            collision = (-float(cfg.reward_contact_entry_penalty) * entry
                         - float(cfg.reward_contact_dwell_penalty) * now.to(torch.float64))
        return goal.to(torch.float64).to(self.device) + collision.to(self.device)

    def old_progress(self, snap):
        env, cfg = self.env, self.env.cfg
        progress = snap["prev_target"] - env._pre_transition_target_distance
        term = (cfg.reference_reward_progress_scale * progress
                + env._gates_passed_this_step.float() * cfg.reference_reward_gate_bonus)
        return term.to(torch.float64)

    # ---- the old en-route terms (signed, as the bound reward adds them; path_hazard_env._get_rewards)
    def old_time(self, snap):
        """The old low-speed ('swift') tax: -reward_swift_scale x dt x (1 - min(1, |v| / SPEED_SCALE_MPS))."""
        env, cfg = self.env, self.env.cfg
        if not float(cfg.reward_swift_scale) > 0.0:
            return self._zeros()
        speed_scale = importlib.import_module(__package__ + ".path_hazard_env").SPEED_SCALE_MPS
        speed_norm = torch.norm(env.robot.data.root_com_vel_w[:, :2], dim=-1) / speed_scale
        term = -(cfg.reward_swift_scale * env.control_step_s * (1.0 - speed_norm.clamp(max=1.0)))
        return term.to(device=self.device, dtype=torch.float64)

    def old_obstacle(self, snap):
        """The old obstacle terms: -reward_clearance_scale x dt x proximity^2 - prox_cost (per-ray log field)."""
        env, cfg = self.env, self.env.cfg
        clearance = env._clearance()
        proximity = torch.clamp((cfg.safe_clearance_m - clearance) / cfg.safe_clearance_m, min=0.0, max=1.0)
        barrier = cfg.reward_clearance_scale * env.control_step_s * proximity.square()
        rays = env._ray_ranges_m()
        cap = cfg.safe_clearance_m + cfg.half_beam_m
        prox = (-cfg.reward_prox_scale * env.control_step_s
                * torch.log(rays.clamp(cfg.prox_ray_floor_m, cap) / cap).mean(dim=-1))
        return (-barrier - prox).to(device=self.device, dtype=torch.float64)

    def old_reverse(self, snap):
        """The old reverse-action tax: -reward_reverse_action_scale x dt x relu(-a0)^2."""
        env, cfg = self.env, self.env.cfg
        if not float(cfg.reward_reverse_action_scale) > 0.0:
            return self._zeros()
        reverse_action = torch.relu(-env.actions[:, 0])
        term = -(cfg.reward_reverse_action_scale * env.control_step_s * reverse_action.square())
        return term.to(device=self.device, dtype=torch.float64)

    # ---- the new en-route terms
    def obstacle_h(self):
        """Spec 5.2 (19 / 21 through the engine): every column the rays can see, env-local exact disks; detected =
        first hit of a ray within range (static mask) or visible (D7 point-return slot), as _journal_ray_ranges."""
        env = self.env
        _, _, _, _, planar = env._jph_state()
        com, yaw = planar[:, :2], planar[:, 2]
        angles = yaw.unsqueeze(-1) + env._ray_angles.to(device=self.device, dtype=torch.float64).view(1, -1)
        directions = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
        point = env._jd7_point_slots.view(1, -1).expand_as(env.obstacle_active)
        seen = env.obstacle_active | env._d7_visible
        centers, radii = env._jph_centers, env._jph_radii
        hit = TM.first_hit_mask(com, directions, centers, radii, float(env.cfg.ray_max_range_m), seen & ~point)
        detected = hit | (env._d7_visible & point)
        velocity = torch.zeros(centers.shape, dtype=torch.float64, device=self.device)
        rows = (env._d7_visible & detected & point).any(dim=-1).nonzero().flatten().tolist()
        velocity = self.d7_velocities(velocity, rows, centers.shape[1])
        return self.obstacle_intensity(com, yaw, centers, radii, velocity, detected)

    def offline_h(self):
        """Spec 5.5 + 11 (module docstring): h = min(1, (e / R)^2), 0 inside a detour corridor."""
        env = self.env
        oracle = env._jph_oracle
        com = (env.robot.data.root_link_pose_w[:, :2] - env.scene.env_origins[:, :2]).to(torch.float64)
        e_ref = oracle.prev_xte.to(device=self.device, dtype=torch.float64)
        e, corridor = detour_offline(com, self.tables, self.current_segment(), e_ref)
        radius = oracle.gate_radius.to(device=self.device, dtype=torch.float64)
        h = torch.clamp((e / radius).square(), max=1.0)
        self.offline_corridor_ticks += int(corridor.sum())
        return torch.where(corridor, torch.zeros_like(h), h)

    def current_segment(self):
        oracle = self.env._jph_oracle
        return oracle.next_gate.clamp(min=1, max=int(self.env.cfg.num_waypoints)).to(self.device)

    def progress_now(self):
        env = self.env
        com = (env.robot.data.root_link_pose_w[:, :2] - env.scene.env_origins[:, :2]).to(torch.float64)
        p, arc, _, _ = detour_progress(com, self.tables, self.current_segment())
        radius = self.env._jph_oracle.gate_radius.to(device=self.device, dtype=torch.float64)
        gap = torch.clamp(torch.linalg.vector_norm(com - self.goal_xy, dim=-1) - radius, min=0.0)
        return {"p": p, "progressed_m": arc, "excluded": torch.zeros(self.n, dtype=torch.bool, device=self.device),
                "goal_gap_m": gap}         # A04 Q1: distance to the last gate circle (a11_family.circling_step)

    def summary(self):
        out = super().summary()
        if self.vscale is not None:                             # WAM-V conversion 12-21: the numbers this run used
            out["vessel_scale"] = {"scale": self.vscale.summary(), "run_time_ratio": self.vscale_run_ratio,
                                   "task11_lag": {"start_s": self.lag_start_s, "margin_m": self.lag_margin_m,
                                                  "rate_per_s": self.lag_rate, "cap": TM.TASK11_STD_CAP},
                                   "pillar_warn": {"edge_band_m": self.warn_band_m, "rate_per_s": self.warn_rate,
                                                   "cap": TM.WARN_CAP},
                                   "route_starts": dict(self.start_numbers)}
        out["path_hazard"] = {"route": "detour route (answers 2 + 11)", "clearance_m": self.clearance,
                              "blocked_segments_built": self.blocked_segments,
                              "offline_corridor_row_ticks": self.offline_corridor_ticks,
                              "referee_lines": "frozen deadline / 2 = witness L_nom (journal_referee_vnext."
                                               "route_length); NOT the detour progress route (kept separate)"}
        if self.task11:
            out["path_hazard"]["task11"] = {
                "rule": TASK11_RULE, "lag_charged_total": round(self.lag_book["charged"], 6),
                "episodes_reaching_lag_cap": self.lag_book["capped_rows"], "circle_cap": self.circle_cap}
            if self.lag_std:
                out["path_hazard"]["task11"]["lag_rule"] = TASK11_STD_RULE
            if self.route_starts_on:
                out["path_hazard"]["task11"]["route_starts"] = {"draws": dict(self.start_book),
                                                                "outcomes_by_start": self.start_outcomes}
        return out

    def tier_counts(self):
        """Record only (scripts/train_journal_ppo.append_tier_counts, with route_starts on): episodes ended so far by tier,
        formal starts and part-way starts apart."""
        out = {"%s_%s" % (group, tier): 0 for group in ("formal", "part_way") for tier in F.A.TIER_NAMES}
        for kind, cell in self.start_outcomes.items():
            for tier, count in cell.items():
                out["%s_%s" % ("formal" if kind == "formal" else "part_way", tier)] += count
        return out


TASK11_RULE = ("rw_task11 (第 11 题奖励 v2, 史进 12-15): progress Phi' - Phi of Phi = 20 p on the detour route (= -c x "
               "route left, c = 20 / route length; no discount, no claw-back, not reset at the end); gates %.0f once each "
               "(4, the last = the goal); arrival %.0f / %.0f / %.0f at T_direct / T_std / T_ext, linear, judged late %.0f less (past T_ext = "
               "failure); safe failure %.0f; behind schedule L x clip((t - %.0f s) / (T_ext - %.0f s), 0, 1) by more than "
               "%.0f m on the same route: %.1f per second, cap %.0f; rw_circle cap %.0f; every charge kept in a success; "
               "all lines on the run's k table (kext_table bing)"
               % ((TM.TASK11_GATE,) + TM.TASK11_ARRIVE + (TM.TASK11_LATE_DROP, TM.TASK11_SAFE_FAILURE, TM.TASK11_GRACE_S, TM.TASK11_GRACE_S,
                                                           TM.TASK11_LAG_MARGIN_M, TM.TASK11_LAG_RATE, TM.TASK11_LAG_CAP,
                                                           TM.TASK11_CIRCLE_CAP)))


TASK11_STD_RULE = ("rw_task11_lag std1 (= the narrow gate's rw_fc_lag): (route - goal radius) x clip((t - %.0f s) / (T_std - "
                   "%.0f s), 0, 1), behind by more than %.0f m: %.1f per second, cap %.0f, on the observed clock"
                   % (TM.TASK11_STD_START_S, TM.TASK11_STD_START_S, TM.TASK11_STD_MARGIN_M, TM.TASK11_STD_RATE,
                      TM.TASK11_STD_CAP))


def build(env):
    return F.build(env, A11PathHazard)
