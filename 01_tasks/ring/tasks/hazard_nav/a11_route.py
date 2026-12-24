"""Route reward and route starts of iceberg / ring / forced_crossing (owner 2026-12-09; design
reward_audit_20261112/PPO_DESIGN_20261209/05). Used by a11_hazard_nav.py only with the A11 switches rw_route / route_starts
(default off: no line of this module runs). Training only; an exam never sets them.

rw_route on (needs tiers5, rw_progress_amp vnext, rw_progress_clawback off):
  progress  Phi = K (1 - R / R0), K = 30 (iceberg) or 22 (ring, forced crossing), R = the obstacle-avoiding remaining route
            length, R0 = R at the FORMAL start; the reward of a tick is the plain difference of Phi: one price per metre,
            not clipped, not taken back at the end.
  gate      ring / forced crossing: + 10 when the WHOLE hull is on the goal's side of the gate, - 10 when it is not any more
            (a state, not an event: in and out nets 0). Ring: every hull vertex farther from the ring's centre than the
            pillar-centre circle; forced crossing: every vertex past the bulkhead's centre line.
  terminal  success: 65 at T_direct or earlier, 60 at T_std, 35 at T_ext, linear between; safe failure - 15; abnormal - 25 and
            dangerous (- 60) as tiers5.
  R near an obstacle: the planning field has no value within half beam + planning margin of a disk. filled_field carries
            the values of the same side into the cells a hull centre can still reach (Dijkstra from the valid cells, never through
            a disk) and route_sample renormalises the bilinear weights over the corners that have a value, so R neither jumps nor
            stays frozen there.
route_starts on (needs rw_route): 60 % of the training episodes start formally, the others at a random point of the formal route
  (draw_start). Episodes of the mixture components with intruders (dynamic, appearing) always start formally (their
  encounters are planned from the formal start); the other episodes make up the 40 %. The clock (observation, outcome, deadline) is set forward by
  x T_direct U(1.1, 1.4), x = the fraction of the route already behind (1 - R / R0): the 1.5 T_direct line leaves at least 1.5 x
  the direct time of what remains."""
from __future__ import annotations

import heapq
import math

import numpy as np

TASKS = ("iceberg", "ring", "forced_crossing")
PROGRESS = {"iceberg": 30.0, "ring": 22.0, "forced_crossing": 22.0}
GATE = {"iceberg": 0.0, "ring": 10.0, "forced_crossing": 10.0}
ARRIVE = (65.0, 60.0, 35.0)              # at T_direct, T_std, T_ext
SAFE_FAILURE = -15.0
FORMAL_SHARE = 0.6
JITTER_M, CLEARANCE_M, HEADING_RAD, SPEED_MPS = 2.0, 1.5, math.radians(30.0), 2.0
GOAL_MARGIN_M = 1.0                      # a start keeps its centre this far outside the goal circle
CLOCK_FACTOR = (1.1, 1.4)
TRIES = 60
INTRUDER_COMPONENTS = ("dynamic", "appearing")


def arrival(time_s, direct_s, standard_s, extreme_s):
    return float(np.interp(time_s, (direct_s, standard_s, extreme_s), ARRIVE))


# narrow gate retrain (史进 12-15 via 总管): success on the 丙 table, and the behind-schedule charge against T_std
ARRIVE_BING = (65.0, 60.0, 50.0)         # at T_direct, T_std, T_ext (丙); past T_ext = a failure
FC_LAG_START_S = 2.0                     # the schedule starts moving 2 s into the (formal) episode
FC_LAG_MARGIN_M = 3.0                    # behind by more than this is charged
FC_LAG_RATE = 1.5                        # per second behind
FC_LAG_CAP = 15.0                        # per episode, not paid back
LAG_GRACE_S = {"ring": 2.0}              # ring (史进 12-16): nothing charged in the first 2 s of ANY episode, part-way
                                         # starts included (the opening may face any way: the boat turns first)


LATE_DROP = {"ring": 15.0}               # ring 43 segment 2 (12-16): a success judged late gets this much less (60 -> 45
                                         # just past T_std, 50 -> 35 at T_ext); on time unchanged; table bing only


# WAM-V conversion (史进 2026-12-21 via 总管; tasks/_shared/vessel_scale.py): with vessel_scale on, the small-boat numbers above
# are converted for the vessel; off, or the BlueBoat itself: the constants unchanged (identity, bit for bit).
#   FC_LAG_START_S, LAG_GRACE_S 2 s -> 9.76 s       (the opening turn: WAMV_START_GRACE_S)
#   FC_LAG_MARGIN_M 3 m             -> x s          (metres)
#   FC_LAG_RATE 1.5 / s             -> / run-time ratio of THIS task (computed, never a literal 5.95)
#   JITTER_M / CLEARANCE_M / GOAL_MARGIN_M -> x s;  SPEED_MPS -> x U_top ratio
#   CLOCK_FACTOR, HEADING_RAD, FC_LAG_CAP, LATE_DROP, the 65 / 60 / 50 arrival: fractions, angles and scores, unchanged
# The WAM-V worst-heading turn time, measured (theory pi / r_max = 9.10 s); recorded, not used as the grace.
WAMV_TURN_MEASURED_S = 12.83     # measured 2026-12-22 (turn_test, calm, journal PID, at rest, 179.5 deg off -> within 5 deg)
# The start grace given to the WAM-V: the SAME share of the measured turn as the small boat gets (大脑 12-22, item 1):
# small boat 2.0 s of its measured 2.63 s, so 12.83 x 2.0 / 2.63 = 9.76 s. Not a measured time.
WAMV_START_GRACE_S = 9.76


def fc_lag_numbers(scale=None, run_time_ratio=1.0):
    """(start_s, margin_m, rate_per_s) of the behind-schedule charge; ``scale`` None = the small boat numbers."""
    if scale is None:
        return FC_LAG_START_S, FC_LAG_MARGIN_M, FC_LAG_RATE
    return (scale.start_grace_s(FC_LAG_START_S, WAMV_START_GRACE_S), scale.metres(FC_LAG_MARGIN_M),
            scale.rate_per_s(FC_LAG_RATE, run_time_ratio))


def lag_grace(task, scale=None):
    """The seconds of an episode in which nothing is charged (LAG_GRACE_S; 0 = the task has none)."""
    grace = LAG_GRACE_S.get(task, 0.0)
    if scale is None or not grace:
        return grace
    return scale.start_grace_s(grace, WAMV_START_GRACE_S)


def start_numbers(scale=None):
    """The route-start numbers draw_start uses; ``scale`` None = the small boat numbers."""
    if scale is None:
        return {"jitter_m": JITTER_M, "clearance_m": CLEARANCE_M, "speed_mps": SPEED_MPS, "goal_margin_m": GOAL_MARGIN_M}
    return {"jitter_m": scale.metres(JITTER_M), "clearance_m": scale.metres(CLEARANCE_M),
            "speed_mps": scale.speed(SPEED_MPS), "goal_margin_m": scale.metres(GOAL_MARGIN_M)}


def arrival_bing(time_s, direct_s, standard_s, extreme_s):
    return float(np.interp(time_s, (direct_s, standard_s, extreme_s), ARRIVE_BING))


def fc_schedule(clock_s, standard_s, total_m, start_s=FC_LAG_START_S):
    """Metres that should be done at ``clock_s`` (tensors or floats through clip): total x clip((t - 2) / (T_std - 2), 0, 1);
    total = the formal start's remaining route - the goal radius. ``start_s``: the schedule's start (2 s; WAM-V
    conversion 12-21: pi / r_max of the vessel with vessel_scale on, fc_lag_numbers)."""
    part = (clock_s - start_s) / (standard_s - start_s)
    return total_m * (part.clamp(min=0.0, max=1.0) if hasattr(part, "clamp") else min(1.0, max(0.0, part)))


def inner_radius(vertices):
    """The smallest distance from the COM to the hull polygon's boundary."""
    v = np.asarray(vertices, dtype=np.float64)
    best = math.inf
    for a, b in zip(v, np.roll(v, -1, axis=0)):
        e = b - a
        t = min(1.0, max(0.0, float(-a @ e) / max(float(e @ e), 1.0e-12)))
        best = min(best, float(np.hypot(*(a + t * e))))
    return best


def filled_field(field, origin, cell, centers, radii, reach_m):
    """``field`` with the cells at least ``reach_m`` from every disk surface given value min over paths through such cells of
    (length + value of a valid cell). Valid cells keep their values."""
    out = np.array(field, dtype=np.float64)
    h, w = out.shape
    gx = origin[0] + cell * np.arange(w)
    gy = origin[1] + cell * np.arange(h)
    free = np.ones((h, w), dtype=bool)
    for (cx, cy), r in zip(np.asarray(centers, dtype=np.float64), np.asarray(radii, dtype=np.float64)):
        c0, c1 = np.searchsorted(gx, (cx - r - reach_m, cx + r + reach_m))
        r0, r1 = np.searchsorted(gy, (cy - r - reach_m, cy + r + reach_m))
        free[r0:r1, c0:c1] &= np.hypot(gx[None, c0:c1] - cx, gy[r0:r1, None] - cy) >= r + reach_m
    valid = np.isfinite(out)
    want = free & ~valid
    steps = [(dr, dc, cell * math.hypot(dr, dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    heap = []
    for r, c in zip(*np.nonzero(want)):
        for dr, dc, d in steps:
            a, b = r + dr, c + dc
            if 0 <= a < h and 0 <= b < w and valid[a, b] and (not (dr and dc) or (free[r, b] and free[a, c])):
                heapq.heappush(heap, (out[a, b] + d, int(r), int(c)))
    while heap:
        v, r, c = heapq.heappop(heap)
        if not v < out[r, c]:
            continue
        out[r, c] = v
        for dr, dc, d in steps:
            a, b = r + dr, c + dc
            if 0 <= a < h and 0 <= b < w and want[a, b] and v + d < out[a, b] and (
                    not (dr and dc) or (free[r, b] and free[a, c])):
                heapq.heappush(heap, (v + d, a, b))
    return out


def gate_of(task, scenario, turn):
    """None (iceberg) or the gate of one scenario, env-local: ("circle", radius) / ("plane", (x, y), (nx, ny)); ``turn`` = the
    layout -> env-local map (journal_hazard_nav.quarter_turn_xy)."""
    if task == "ring":
        norms = np.linalg.norm(np.asarray(scenario.centers, dtype=np.float64)[list(scenario.static_slots)], axis=1)
        if float(norms.max() - norms.min()) > 1.0e-6:
            raise RuntimeError("rw_route: the ring pillars are not one ring centred on the origin")
        return ("circle", float(norms.mean()))
    if task == "forced_crossing":
        g = [g for g in scenario.layout.gates if g.kind == "compulsory"][0]
        k = int(scenario.quarter_turns)
        p = turn(np.asarray(g.midpoint_m, dtype=np.float64), k)
        n = turn(np.asarray(g.through_m, dtype=np.float64), k)
        n = n / np.hypot(*n)
        goal = np.asarray(scenario.goal_xy, dtype=np.float64)
        if float((goal - p) @ n) < 0.0:
            n = -n
        return ("plane", (float(p[0]), float(p[1])), (float(n[0]), float(n[1])))
    return None


def past_gate(gate, points):
    """All of ``points`` [k, 2] on the goal's side (False without a gate)."""
    if gate is None:
        return False
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if gate[0] == "circle":
        return bool((np.hypot(p[:, 0], p[:, 1]) > gate[1]).all())
    return bool(((p - np.asarray(gate[1])) @ np.asarray(gate[2]) > 0.0).all())


def hull_at(vertices, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray(vertices, dtype=np.float64) @ np.array(((c, s), (-s, c))) + np.array((x, y))


def hull_clearance(hull, centers, radii):
    """Smallest distance from the hull polygon's boundary to a disk surface (negative: overlap; a disk centre inside the hull is
    not looked for: the caller also keeps the centre away)."""
    if not len(centers):
        return math.inf
    c = np.asarray(centers, dtype=np.float64)
    best = np.full(len(c), math.inf)
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        e = b - a
        t = np.clip(((c - a) @ e) / max(float(e @ e), 1.0e-12), 0.0, 1.0)
        best = np.minimum(best, np.hypot(*(c - a - t[:, None] * e).T))
    return float((best - np.asarray(radii, dtype=np.float64)).min())


def segment_clear(p, q, centers, radii, margin):
    c = np.asarray(centers, dtype=np.float64)
    if not len(c):
        return True
    e = np.subtract(q, p)
    t = np.clip(((c - p) @ e) / max(float(e @ e), 1.0e-12), 0.0, 1.0)
    return bool((np.hypot(*(c - np.asarray(p) - t[:, None] * e).T) >= np.asarray(radii) + margin).all())


def draw_start(rng, route, scenario, vertices, gate, remaining, numbers=None):
    """(x, y, yaw, speed, R, tries) or None after TRIES draws. ``route`` [k, 2] env-local formal route, ``remaining``(xy) = R (inf
    where the planning field has none). Conditions: module docstring / design 05. ``numbers`` (WAM-V conversion 12-21,
    start_numbers): the four small-boat numbers jitter / clearance / speed / goal margin; None = the module constants."""
    n = start_numbers(None) if numbers is None else numbers
    slots = list(scenario.static_slots)
    centers = np.asarray(scenario.centers, dtype=np.float64)[slots]
    radii = np.asarray(scenario.radii, dtype=np.float64)[slots]
    legs = np.diff(route, axis=0)
    lens = np.hypot(legs[:, 0], legs[:, 1])
    ends = np.cumsum(lens)
    goal = np.asarray(scenario.goal_xy, dtype=np.float64)
    b = scenario.bounds
    reach = inner_radius(vertices)
    for k in range(1, TRIES + 1):
        s, jit, turn, speed = rng.random(), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.random()
        s *= ends[-1]
        i = min(int(np.searchsorted(ends, s)), len(lens) - 1)
        if lens[i] <= 0.0:
            continue
        d = legs[i] / lens[i]
        p = route[i] + d * (s - (ends[i] - lens[i]))
        q = p + n["jitter_m"] * jit * np.array((-d[1], d[0]))
        yaw = math.atan2(d[1], d[0]) + HEADING_RAD * turn
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        hull = hull_at(vertices, q[0], q[1], yaw)
        if not (b[0] < hull[:, 0].min() and hull[:, 0].max() < b[1] and b[2] < hull[:, 1].min() and hull[:, 1].max() < b[3]):
            continue
        if float(np.hypot(*(q - goal))) < float(scenario.goal_radius_m) + n["goal_margin_m"]:
            continue
        if len(centers) and float((np.hypot(*(centers - q).T) - radii).min()) < n["clearance_m"]:
            continue
        if hull_clearance(hull, centers, radii) < n["clearance_m"] or not segment_clear(p, q, centers, radii, reach):
            continue
        if gate is not None and past_gate(gate, p) != past_gate(gate, q):
            continue
        r = float(remaining(q))
        if not math.isfinite(r) or r <= 0.0:
            continue
        return float(q[0]), float(q[1]), yaw, n["speed_mps"] * speed, r, k
    return None
