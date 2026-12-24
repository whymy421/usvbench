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
  terminal  success (old tasks; new tasks: arrival_new, below): 65 at T_direct or earlier, 60 at T_std, 35 at T_ext, linear between; safe failure - 15; abnormal - 25 and
            dangerous (- 60) as tiers5.
  R near an obstacle: the planning field has no value within half beam + planning margin of a disk. filled_field carries
            the values of the same side into the cells a hull centre can still reach (Dijkstra from the valid cells, never through
            a disk) and route_sample renormalises the bilinear weights over the corners that have a value, so R neither jumps nor
            stays frozen there.
rw_route max (2026-12-10, 总管; ledger reward_audit_20261112/PPO_DESIGN_20261210/14 GPT item 2, item 5): everything as on, except
  progress  pays only a new running maximum of Phi in the episode (Phi_best starts at Phi of the actual start): going back
            and forward again pays nothing twice, going back costs nothing;
  gate      + 10 the first time the whole hull is on the goal's side, never taken back, never paid again;
  field     filled_field(seal_gap_m = the beam): the gaps between two disk surfaces narrower than the beam are sealed, so the
            route never crosses a pillar gap a hull cannot pass (the fortress / ring walls), whatever the fill reach is.
route_starts on (needs rw_route on / max): 60 % of the training episodes start formally, the others at a random point of the formal route
  (draw_start). Episodes of the mixture components with intruders (dynamic, appearing) always start formally (their
  encounters are planned from the formal start); the other episodes make up the 40 %. The clock (observation, outcome, deadline) is set forward by
  x T_direct U(1.1, 1.4), x = the fraction of the route already behind (1 - R / R0): the 1.5 T_direct line leaves at least 1.5 x
  the direct time of what remains.
More tasks (2026-12-10, 总管 approved reward_audit_20261112/PPO_DESIGN_20261210/18 item 6 nos. 3, 6, 18, 19, 23; rw_route
max ONLY on them, MAX_ONLY):
  reach         progress on the straight line (no static disk), price 20 (= the old Phi = 20 p), no gate, no route
                starts (06: none);
  scatter       price 30, no gate; route starts as above (01: 'as iceberg');
  fortress      price 22, two gates 5 + 5 in passage order: outer, inner ('circle_in': every hull vertex INSIDE the
                pillar-centre circle of that wall); 60 % formal starts, 40 % split equally over the three regions;
  moving_basin  price 30 on the field of the STATIC slots (the walls; the movers are not in it), three gates 5 each:
                the whole hull past the far surface of row 1, of row 2 and of the disc's line (planes x > layer x +
                layer radius in the layout frame); version 2 only (item 16). Route starts (item 19): 50 % formal, the
                other 50 % evenly over [between the rows, row 2 - disc, after the disc] (STARTS_SEGMENTS); a start keeps
                CLEARANCE_M also from every mover's t = 0 position and its hull wholly on one side of every gate. The
                movers are NOT intruders: the dynamic component (the faster-pillar ladder) may start mid route, only the
                appearing component always starts formally (INTRUDER_COMPONENTS_BY_TASK).
Arrival by task family (2026-12-10, 总管): the old tasks (iceberg, ring, forced crossing) keep arrival() 65 / 60 / 35
  (their retrains are compared with the D1-only models); the new tasks (NEW_ARRIVAL_TASKS) take the 06 rule
  arrival_new(): 65 at T_direct (+ the required final dwell), 60 at T_std, 50 at the v2 limit line (k_ext of the v2 table
  KREFIT_20261209/fit_r4, pinned sha 922b0da6, over the episode's components), a smoothed fall to 10 after it (past_v2: the one function
  to swap for the smoothed 50 -> 10 shape)."""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import os

import numpy as np

TASKS = ("iceberg", "ring", "forced_crossing", "reach", "scatter", "fortress", "moving_basin", "station_keeping", "path_hazard")
MAX_ONLY = ("reach", "scatter", "fortress", "moving_basin", "station_keeping", "path_hazard")          # rw_route max only (2026-12-10)
STARTS_TASKS = ("fortress", "iceberg", "ring", "forced_crossing", "scatter", "moving_basin", "station_keeping")
PROGRESS = {"iceberg": 30.0, "ring": 22.0, "forced_crossing": 22.0, "reach": 20.0, "scatter": 30.0, "fortress": 22.0,
            "moving_basin": 30.0, "path_hazard": 20.0}
GATE = {"iceberg": 0.0, "ring": 10.0, "forced_crossing": 10.0, "reach": 0.0, "scatter": 0.0, "fortress": 5.0,
        "moving_basin": 5.0, "path_hazard": 3.0}                       # the price of EACH gate of the task
GATE_COUNT = {"iceberg": 0, "ring": 1, "forced_crossing": 1, "reach": 0, "scatter": 0, "fortress": 2, "moving_basin": 3, "path_hazard": 4}
ARRIVE = (65.0, 60.0, 35.0)              # at T_direct, T_std, T_ext
SAFE_FAILURE = -15.0
FORMAL_SHARE = 0.6
FORMAL_SHARE_BY_TASK = {"moving_basin": 0.5}
STARTS_SEGMENTS = {"moving_basin": 3, "fortress": 3}    # equal regional shares (史进 12-10)
JITTER_M, CLEARANCE_M, HEADING_RAD, SPEED_MPS = 2.0, 1.5, math.radians(30.0), 2.0
GOAL_MARGIN_M = 1.0                      # a start keeps its centre this far outside the goal circle
CLOCK_FACTOR = (1.1, 1.4)
TRIES = 60
# ---- moving water reward (史进 12-15 via 总管; ledger moving_water_reward_20261215/移动水域奖励_新设计和账本_20261215.md
# sha256 489c9177, approved as written): switches rw_route pot_once + rw_mw bing1 + kext_table bing (ppo_vnext_a11)
PROGRESS_POT = {"moving_basin": 20.0}    # rw_route pot_once: Phi = 20 (1 - R / R0), the plain difference (ledger 3.1)
MW_LAG_START_S = 2.0                     # v2 (12-15 evening): the schedule = the STANDARD-time line, moving from 2 s on
MW_LAG_MARGIN_M = 3.0                    # behind by more than 3 m counts
MW_LAG_RATE = 0.6                        # per second behind
MW_LATE_DROP = 15.0                      # segment 2 (12-16): a success judged late gets this much less (60 -> 45 just past T_std, 50 -> 35 at T_ext)
MW_LAG_CAP = 15.0                        # per episode
MW_CIRCLE_CAP = 6.0                      # rw_circle cap under rw_mw (ledger 3.3; spec 5 default 1)
MW_OBSTACLE_CAP = 4.0                    # rw_obstacle cap under rw_mw (史进; spec 5 default 2)
MW_GAP_A = 2.5                           # gap-alignment potential per row, two rows (ledger 3.4)
MW_GAP_D_M = 4.0                         # ramps in over the last 4 m (bow to the row's near face)
MW_GAP_WALL_MARGIN_M = 0.25              # a gap counts when its centre line keeps half a beam + 0.25 m inside the walls
MW_GAP_ROWS = 2                          # rows 1 and 2 (the disc is not a gap layer)
MW_GUIDE_A = 15.0                        # v2: goal guide, a potential over the last 10 m to the goal circle's edge, counted
MW_GUIDE_D_M = 10.0                      # once row 2 is passed; the plain difference (moving away pays it back)
# start kinds of rw_mw, segment 2 (12-16; v2 had 40 / 15 / 15 / 15 / 7.5 / 7.5): formal 70 %, before row 1 with speed 7.5 %, between
# the rows 7.5 %, row 2 - disc 7.5 %, after the disc 3.75 %, close to the goal 3.75 % (of the episodes without intruders; the intruder ones start formally, the others make
# up for them)
MW_START_KINDS = ("formal", "pre_row1", "seg0", "seg1", "seg2", "near_goal")
MW_START_SHARES = (0.70, 0.075, 0.075, 0.075, 0.0375, 0.0375)
MW_START_EDGES = (0.70, 0.775, 0.85, 0.925, 0.9625, 1.00)  # the cumulative shares, written out (no float sum at the edges)
MW_PRE_GAP_M = (1.0, 3.0)                # bow to row 1's near face, uniform
MW_PRE_SPEED_MPS = (0.5, 1.5)            # forward, uniform (stop distance at 1.5 m/s ~0.6 m < 1 m)
MW_PRE_HEADING_RAD = math.radians(20.0)
MW_PRE_ROW_CLEAR_M = 1.0                 # row 1's movers: kept off by the bow gap (>= 1 m), not by CLEARANCE_M
MW_NEAR_EDGE_M = (1.0, 5.0)              # near_goal: the centre this far outside the goal circle, the bow at the goal +-30 deg
MW_NEAR_SPEED_MPS = (0.5, 1.5)
INTRUDER_COMPONENTS = ("dynamic", "appearing")
INTRUDER_COMPONENTS_BY_TASK = {"moving_basin": ("appearing",)}     # item 19: the basin's movers are not intruders


# WAM-V conversion (史进 2026-12-21 via 总管; tasks/_shared/vessel_scale.py): with vessel_scale on, the small-boat numbers above
# are converted for the vessel; off, or the BlueBoat itself: the constants unchanged (identity, bit for bit).
#   MW_LAG_START_S 2 s              -> 9.76 s       (the opening turn: WAMV_START_GRACE_S)
#   MW_LAG_MARGIN_M 3 m             -> x s          (metres)
#   MW_LAG_RATE 0.6 / s             -> / run-time ratio of THIS task (computed, never a literal 5.95)
#   MW_GAP_D_M, MW_GAP_WALL_MARGIN_M, MW_GUIDE_D_M, MW_PRE_GAP_M, MW_NEAR_EDGE_M, JITTER_SLACK_M (the env's) -> x s
#   MW_PRE_SPEED_MPS / MW_NEAR_SPEED_MPS -> x U_top ratio
#   JITTER_M / CLEARANCE_M / GOAL_MARGIN_M -> x s;  SPEED_MPS -> x U_top ratio
#   scores, prices, caps (MW_LATE_DROP, MW_LAG_CAP, MW_CIRCLE_CAP, MW_OBSTACLE_CAP, MW_GAP_A, MW_GUIDE_A), shares,
#   angles and CLOCK_FACTOR: unchanged. MW_PRE_ROW_CLEAR_M: no code reads it. The movers' size and speed (ratio of the
#   vessel's top speed) come from the vessel's own layout (moving_basin_v2), nothing to convert here.
# The WAM-V worst-heading turn time, measured (theory pi / r_max = 9.10 s); recorded, not used as the grace.
WAMV_TURN_MEASURED_S = 12.83     # measured 2026-12-22 (turn_test, calm, journal PID, at rest, 179.5 deg off -> within 5 deg)
# The start grace given to the WAM-V: the SAME share of the measured turn as the small boat gets (大脑 12-22, item 1):
# small boat 2.0 s of its measured 2.63 s, so 12.83 x 2.0 / 2.63 = 9.76 s. Not a measured time.
WAMV_START_GRACE_S = 9.76


def mw_lag_numbers(scale=None, run_time_ratio=1.0):
    """(start_s, margin_m, rate_per_s) of the rw_mw lag charge; ``scale`` None = the small boat numbers."""
    if scale is None:
        return MW_LAG_START_S, MW_LAG_MARGIN_M, MW_LAG_RATE
    return (scale.start_grace_s(MW_LAG_START_S, WAMV_START_GRACE_S), scale.metres(MW_LAG_MARGIN_M),
            scale.rate_per_s(MW_LAG_RATE, run_time_ratio))


def mw_numbers(scale=None):
    """The rw_mw distances and start speeds; ``scale`` None = the small boat numbers."""
    m = (lambda x: x) if scale is None else scale.metres
    v = (lambda x: x) if scale is None else scale.speed
    return {"gap_d_m": m(MW_GAP_D_M), "gap_wall_margin_m": m(MW_GAP_WALL_MARGIN_M), "guide_d_m": m(MW_GUIDE_D_M),
            "pre_gap_m": tuple(m(x) for x in MW_PRE_GAP_M), "pre_speed_mps": tuple(v(x) for x in MW_PRE_SPEED_MPS),
            "near_edge_m": tuple(m(x) for x in MW_NEAR_EDGE_M),
            "near_speed_mps": tuple(v(x) for x in MW_NEAR_SPEED_MPS)}


def start_numbers(scale=None):
    """The route-start numbers draw_start uses; ``scale`` None = the small boat numbers."""
    if scale is None:
        return {"jitter_m": JITTER_M, "clearance_m": CLEARANCE_M, "speed_mps": SPEED_MPS, "goal_margin_m": GOAL_MARGIN_M}
    return {"jitter_m": scale.metres(JITTER_M), "clearance_m": scale.metres(CLEARANCE_M),
            "speed_mps": scale.speed(SPEED_MPS), "goal_margin_m": scale.metres(GOAL_MARGIN_M)}


def formal_share(task):
    return FORMAL_SHARE_BY_TASK.get(task, FORMAL_SHARE)


def intruder_components(task):
    return INTRUDER_COMPONENTS_BY_TASK.get(task, INTRUDER_COMPONENTS)


def arrival(time_s, direct_s, standard_s, extreme_s):
    """OLD-task arrival value (iceberg, ring, forced crossing): 65 / 60 / 35 at T_direct / T_std / T_ext (v1),
    linear between. Kept unchanged: the retrains are compared with the D1-only models on identical rewards."""
    return float(np.interp(time_s, (direct_s, standard_s, extreme_s), ARRIVE))


# ---- 2026-12-10 (总管): the 06 arrival rule for the NEW tasks (old tasks keep arrival() above)
NEW_ARRIVAL_TASKS = ("reach", "scatter", "fortress", "moving_basin", "harbour_mission", "station_keeping", "path_hazard")
ARRIVE_NEW = (65.0, 60.0, 50.0)          # at T_direct (dwell included), T_std, the v2 limit line
ARRIVE_PAST_V2 = 10.0                    # after the v2 line (to the episode end, the v1 line)
KEXT_V2_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "route_arrival_kext_v2_r4.json")
KEXT_V2_SHA256 = "922b0da69ff6d6bb6ed8049663a6572b5c18b734587c481ca3efc9a60e48a723"   # = KREFIT_20261209/fit_r4
_KEXT_V2 = []


def kext_v2_table():
    if not _KEXT_V2:
        with open(KEXT_V2_FILE, "rb") as handle:
            raw = handle.read().replace(b"\r\n", b"\n")      # an autocrlf checkout writes CRLF; pinned on LF bytes
        digest = hashlib.sha256(raw).hexdigest()
        if digest != KEXT_V2_SHA256:
            raise ValueError("v2 k table %s has sha256 %s, pinned %s" % (KEXT_V2_FILE, digest, KEXT_V2_SHA256))
        _KEXT_V2.append(json.loads(raw.decode("utf-8")))
    return _KEXT_V2[0]


def arrival_family(task):
    """'new' (06 rule, arrival_new) or 'old' (arrival, 65 / 60 / 35)."""
    return "new" if task in NEW_ARRIVAL_TASKS else "old"


def required_dwell_s(task):
    """The task's required final dwell (referee DWELL_S: harbour 5 s, docking 5 s, station keeping 80 s, else 0)."""
    from .._shared import journal_referee_vnext as referee
    return float(referee.DWELL_S.get(referee.task_key(task), 0.0))


def v2_line_s(task, lines, components, dwell_s=0.0):
    """The v2 limit line of one episode: dwell + k_ext(v2 table, the episode's components) x t_d, t_d from the
    episode's own referee lines (t_d = (T_std - dwell) / k_std)."""
    from .._shared import journal_referee_vnext as referee
    t_d = (float(lines["standard_time_s"]) - float(dwell_s)) / float(lines["k_standard"])
    k, _ = referee.k_extreme(components, task=task, table=kext_v2_table())
    return float(dwell_s) + k * t_d


def past_v2(time_s, v2_s, extreme_s):
    """史进 12-10: reach the floor halfway from the v2 line to the episode end."""
    width = 0.5 * (extreme_s - v2_s)
    if width <= 0:
        return ARRIVE_PAST_V2
    return float(np.interp(time_s - v2_s, (0.0, width), (ARRIVE_NEW[-1], ARRIVE_PAST_V2)))


def arrival_new(time_s, direct_s, standard_s, v2_s, extreme_s):
    """06 rule: 65 / 60 / 50 at T_direct / T_std / v2 line (linear between, 65 before T_direct); past_v2 after."""
    if time_s > v2_s:
        return float(past_v2(time_s, v2_s, extreme_s))
    return float(np.interp(time_s, (direct_s, standard_s, v2_s), ARRIVE_NEW))


def arrival_for(task, time_s, direct_s, standard_s, extreme_s, v2_s=None):
    """The arrival value of ``task``'s family (direct_s includes the task's required final dwell)."""
    if arrival_family(task) == "new":
        if v2_s is None:
            raise ValueError("arrival_for(%s): the new rule needs the v2 line" % task)
        return arrival_new(time_s, direct_s, standard_s, v2_s, extreme_s)
    return arrival(time_s, direct_s, standard_s, extreme_s)


def inner_radius(vertices):
    """The smallest distance from the COM to the hull polygon's boundary."""
    v = np.asarray(vertices, dtype=np.float64)
    best = math.inf
    for a, b in zip(v, np.roll(v, -1, axis=0)):
        e = b - a
        t = min(1.0, max(0.0, float(-a @ e) / max(float(e @ e), 1.0e-12)))
        best = min(best, float(np.hypot(*(a + t * e))))
    return best


def seal_mask(shape, origin, cell, centers, radii, seal_gap_m):
    """[h, w] bool: True on the cells that close every gap narrower than ``seal_gap_m`` between two disk SURFACES
    (rw_route max, 2026-12-10, fortress item 5): for each such pair, the cells within 1.5 cells of the segment joining
    the two centres. 1.5 > sqrt(2) cells: every 2 x 2 sampling square the segment passes through has all four corners
    sealed, so neither a fill step (filled_field, corner rule) nor the renormalised bilinear read (route_raw) can join
    the two sides. A hull cannot pass such a gap (seal_gap_m = the beam), so the route field must not either, whatever
    the fill reach is. The band only covers cells the planning inflation (lateral half extent + margin >= 0.6 m) already
    leaves without a geodesic value, so no valid value is removed."""
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    c = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    r = np.asarray(radii, dtype=np.float64).reshape(-1)
    if len(c) < 2:
        return mask
    gx = origin[0] + cell * np.arange(w)
    gy = origin[1] + cell * np.arange(h)
    band = 1.5 * cell
    for i in range(len(c)):
        d = np.hypot(*(c[i + 1:] - c[i]).T) - r[i] - r[i + 1:]
        for j in np.nonzero(d < seal_gap_m)[0] + i + 1:
            a, b = c[i], c[j]
            lo, hi = np.minimum(a, b) - band, np.maximum(a, b) + band
            c0, c1 = np.searchsorted(gx, (lo[0], hi[0]))
            r0, r1 = np.searchsorted(gy, (lo[1], hi[1]))
            if c1 <= c0 or r1 <= r0:
                continue
            px, py = gx[None, c0:c1], gy[r0:r1, None]
            e = b - a
            t = np.clip(((px - a[0]) * e[0] + (py - a[1]) * e[1]) / max(float(e @ e), 1.0e-12), 0.0, 1.0)
            mask[r0:r1, c0:c1] |= np.hypot(px - a[0] - t * e[0], py - a[1] - t * e[1]) <= band
    return mask


def filled_field(field, origin, cell, centers, radii, reach_m, seal_gap_m=None):
    """``field`` with the cells at least ``reach_m`` from every disk surface given value min over paths through such cells of
    (length + value of a valid cell). Valid cells keep their values. ``seal_gap_m`` (rw_route max; None = the old rule bit
    for bit): the cells of seal_mask are not free and lose any value (inf), so no route crosses a gap narrower than it."""
    out = np.array(field, dtype=np.float64)
    h, w = out.shape
    gx = origin[0] + cell * np.arange(w)
    gy = origin[1] + cell * np.arange(h)
    free = np.ones((h, w), dtype=bool)
    if seal_gap_m is not None:
        sealed = seal_mask((h, w), origin, cell, centers, radii, float(seal_gap_m))
        out[sealed] = np.inf
        free &= ~sealed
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


def _ring_radius(centers, what):
    norms = np.linalg.norm(np.asarray(centers, dtype=np.float64).reshape(-1, 2), axis=1)
    if not len(norms) or float(norms.max() - norms.min()) > 1.0e-6:
        raise RuntimeError("rw_route: the %s pillars are not one ring centred on the origin" % what)
    return float(norms.mean())


def moving_layers(layout):
    """[(x, radius), ...] of the moving basin's mover layers in the LAYOUT frame, sorted by x (version 2: row 1, row 2,
    the disc); every mover a translating one (version 1's orbit pillar is refused: rw_route needs version 2)."""
    m = layout.extras["moving"]
    if int(m.get("moving_basin_version", 1)) != 2:
        raise RuntimeError("rw_route on the moving basin needs version 2 (USVBENCH_MOVING_BASIN_VERSION=2; 18 item 16)")
    kinds = np.asarray(m["kind"])
    params = np.asarray(m["params"], dtype=np.float64)
    radii = np.asarray(layout.radii, dtype=np.float64)
    layers = {}
    for s in m["base_slots"]:
        if int(kinds[s]) != 1:
            raise RuntimeError("rw_route: moving basin slot %d is not a translating mover" % s)
        x = round(float(params[s, 0]), 9)
        layers[x] = max(layers.get(x, 0.0), float(radii[s]))
    if len(layers) != 3:
        raise RuntimeError("rw_route: the moving basin has %d mover layers, not 3" % len(layers))
    return sorted(layers.items())


def gates_of(task, scenario, turn):
    """The task's gates of one scenario in passage order, env-local: [("circle", r) (outside), ("circle_in", r) (inside),
    ("plane", (x, y), (nx, ny))]; [] without gates. ring / forced crossing: [gate_of(...)]."""
    if task in ("ring", "forced_crossing"):
        return [gate_of(task, scenario, turn)]
    if task == "fortress":
        n_in = int(scenario.layout.extras["inner_count"])
        c = np.asarray(scenario.centers, dtype=np.float64)
        r_in = _ring_radius(c[:n_in], "inner fortress")
        r_out = _ring_radius(c[n_in:len(scenario.layout.radii)], "outer fortress")
        if not r_out > r_in:
            raise RuntimeError("rw_route: fortress outer ring %.3f m not outside the inner %.3f m" % (r_out, r_in))
        return [("circle_in", r_out), ("circle_in", r_in)]
    if task == "moving_basin":
        k = int(scenario.quarter_turns)
        n = turn(np.array((1.0, 0.0)), k)
        n = n / np.hypot(*n)
        out = []
        for x, r in moving_layers(scenario.layout):
            p = turn(np.array((x + r, 0.0)), k)
            out.append(("plane", (float(p[0]), float(p[1])), (float(n[0]), float(n[1]))))
        return out
    return []


def past_gate(gate, points):
    """All of ``points`` [k, 2] on the goal's side (False without a gate)."""
    if gate is None:
        return False
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if gate[0] == "circle":
        return bool((np.hypot(p[:, 0], p[:, 1]) > gate[1]).all())
    if gate[0] == "circle_in":
        return bool((np.hypot(p[:, 0], p[:, 1]) < gate[1]).all())
    return bool(((p - np.asarray(gate[1])) @ np.asarray(gate[2]) > 0.0).all())


def before_gate(gate, points):
    """None of ``points`` on the goal's side (the hull has not started to cross the gate)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return not any(past_gate(gate, q) for q in p)


def segments_of(task, scenario, turn, route):
    """Arc ranges (lo, hi) in metres along the env-local ``route`` of the task's route-start segments (STARTS_SEGMENTS):
    Fortress = outside, between rings, inside. Moving basin = between the gates' planes: [past row 1 .. before row 2's near surface], [past row 2 .. before the disc's
    near surface], [past the disc .. the route end]."""
    if task == "fortress":
        # 史进 12-10 FO-P1: split at the first inward crossing of each ring.
        points = np.asarray(route, dtype=np.float64)
        legs = np.diff(points, axis=0)
        lengths = np.linalg.norm(legs, axis=1)
        ends = np.r_[0.0, np.cumsum(lengths)]
        cuts = [0.0]
        for _, radius in gates_of(task, scenario, turn):
            for i, (p, leg, length) in enumerate(zip(points, legs, lengths)):
                if length == 0.0:
                    continue
                direction = leg / length
                along = float(p @ direction)
                perpendicular = p - along * direction
                disc = radius**2 - float(perpendicular @ perpendicular)
                if disc <= 0.0:
                    continue
                distance = -along - math.sqrt(disc)
                arc = ends[i] + distance
                if -1e-9 <= distance <= length + 1e-9 and arc > cuts[-1]:
                    cuts.append(float(arc))
                    break
            else:
                raise RuntimeError("fortress route never enters ring of radius %.3f" % radius)
        return list(zip(cuts, cuts[1:] + [float(ends[-1])]))
    if task != "moving_basin":
        raise RuntimeError("no route-start segments for %s" % task)
    layers = moving_layers(scenario.layout)
    k = int(scenario.quarter_turns)
    n = turn(np.array((1.0, 0.0)), k)
    n = n / np.hypot(*n)
    origin = turn(np.zeros(2), k)

    def arc_at(x):          # first arc length where the route's layout-frame x reaches x
        along = (np.asarray(route, dtype=np.float64) - origin) @ n
        legs = np.hypot(*np.diff(route, axis=0).T)
        ends = np.concatenate(([0.0], np.cumsum(legs)))
        for i in range(len(legs)):
            a, b = along[i], along[i + 1]
            if (a - x) * (b - x) <= 0.0 and a != b:
                return float(ends[i] + legs[i] * (x - a) / (b - a))
        raise RuntimeError("the moving basin route never reaches x = %.3f" % x)
    total = float(np.hypot(*np.diff(route, axis=0).T).sum())
    (x1, r1), (x2, r2), (x3, r3) = layers
    return [(arc_at(x1 + r1), arc_at(x2 - r2)), (arc_at(x2 + r2), arc_at(x3 - r3)), (arc_at(x3 + r3), total)]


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


def draw_start(rng, route, scenario, vertices, gate, remaining, arc=None, avoid=None, region=None, heading_rad=None,
               speed_range=None, bow_gap=None, goal_edge=None, numbers=None):
    """(x, y, yaw, speed, R, tries) or None after TRIES draws. ``route`` [k, 2] env-local formal route, ``remaining``(xy) = R (inf
    where the planning field has none). Conditions: module docstring / design 05. ``gate``: one gate / None (the 12-09
    tasks) or a LIST of gates (2026-12-10: then the hull must also lie wholly on one side of every gate). ``arc`` (lo, hi):
    draw only between these arc lengths (route-start segments); ``avoid`` (centers, radii): more disks the start keeps
    CLEARANCE_M from (the moving basin's movers at t = 0). For fortress, region is the required count of passed gates.
    Without arc / avoid / a gate list: the 12-09 draws bit for bit.
    ``numbers`` (WAM-V conversion 12-21, start_numbers): jitter / clearance / speed / goal margin; None = the module
    constants.
    rw_mw 'pre_row1' (moving water 12-15): ``heading_rad`` (default HEADING_RAD), ``speed_range`` (lo, hi) (default
    (0, SPEED_MPS)) and ``bow_gap`` (plane point, unit normal, lo, hi): the hull's most forward point along the normal
    must lie lo..hi metres BEFORE the plane (row 1's near face). The random numbers drawn per try are the same four.
    rw_mw 'near_goal' (v2): ``goal_edge`` (lo, hi): the centre lies lo..hi metres outside the goal circle and the heading is
    taken from the direction to the goal centre instead of the route leg."""
    n = start_numbers(None) if numbers is None else numbers
    gates = gate if isinstance(gate, list) else ([] if gate is None else [gate])
    strict = isinstance(gate, list)
    slots = list(scenario.static_slots)
    centers = np.asarray(scenario.centers, dtype=np.float64)[slots]
    radii = np.asarray(scenario.radii, dtype=np.float64)[slots]
    if avoid is not None:
        centers = np.concatenate((centers.reshape(-1, 2), np.asarray(avoid[0], dtype=np.float64).reshape(-1, 2)))
        radii = np.concatenate((radii.reshape(-1), np.asarray(avoid[1], dtype=np.float64).reshape(-1)))
    legs = np.diff(route, axis=0)
    lens = np.hypot(legs[:, 0], legs[:, 1])
    ends = np.cumsum(lens)
    goal = np.asarray(scenario.goal_xy, dtype=np.float64)
    b = scenario.bounds
    reach = inner_radius(vertices)
    for k in range(1, TRIES + 1):
        s, jit, turn, speed = rng.random(), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.random()
        s = s * ends[-1] if arc is None else arc[0] + s * (arc[1] - arc[0])
        i = min(int(np.searchsorted(ends, s)), len(lens) - 1)
        if lens[i] <= 0.0:
            continue
        d = legs[i] / lens[i]
        p = route[i] + d * (s - (ends[i] - lens[i]))
        q = p + n["jitter_m"] * jit * np.array((-d[1], d[0]))
        aim = d if goal_edge is None else goal - q
        if goal_edge is not None and not goal_edge[0] <= float(np.hypot(*aim)) - float(scenario.goal_radius_m) <= goal_edge[1]:
            continue
        yaw = math.atan2(aim[1], aim[0]) + (HEADING_RAD if heading_rad is None else heading_rad) * turn
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        hull = hull_at(vertices, q[0], q[1], yaw)
        if bow_gap is not None:
            gap = -float(((hull - np.asarray(bow_gap[0])) @ np.asarray(bow_gap[1])).max())
            if not bow_gap[2] <= gap <= bow_gap[3]:
                continue
        if not (b[0] < hull[:, 0].min() and hull[:, 0].max() < b[1] and b[2] < hull[:, 1].min() and hull[:, 1].max() < b[3]):
            continue
        if float(np.hypot(*(q - goal))) < float(scenario.goal_radius_m) + n["goal_margin_m"]:
            continue
        if len(centers) and float((np.hypot(*(centers - q).T) - radii).min()) < n["clearance_m"]:
            continue
        if hull_clearance(hull, centers, radii) < n["clearance_m"] or not segment_clear(p, q, centers, radii, reach):
            continue
        if any(past_gate(g, p) != past_gate(g, q) for g in gates):
            continue
        if strict and not all(past_gate(g, hull) or before_gate(g, hull) for g in gates):
            continue
        if region is not None and sum(past_gate(g, hull) for g in gates) != region:
            continue
        r = float(remaining(q))
        if not math.isfinite(r) or r <= 0.0:
            continue
        v = n["speed_mps"] * speed if speed_range is None else speed_range[0] + (speed_range[1] - speed_range[0]) * speed
        return float(q[0]), float(q[1]), yaw, v, r, k
    return None


# ---- moving water reward: pure reference rules (ledger 489c9177; the env's tensors in a11_hazard_nav follow them)
def arrival_bing(time_s, direct_s, standard_s, extreme_s):
    """kext_table bing (史进 12-15): 65 at T_direct or earlier, 60 at T_std, 50 at T_ext (丙), linear between; None
    after T_ext (a failure: the training episode ends there)."""
    if time_s > extreme_s + 1.0e-9:
        return None
    return float(np.interp(time_s, (direct_s, standard_s, extreme_s), (65.0, 60.0, 50.0)))


def mw_schedule_m(clock_s, standard_s, total_m, start_s=MW_LAG_START_S):
    """Metres the schedule wants done at clock time ``clock_s``: total x clip((t - 2) / (T_std - 2), 0, 1); total = the
    formal start's remaining route - the goal radius (v2: the standard-time line)."""
    span = max(float(standard_s) - start_s, 1.0e-9)
    return float(total_m) * min(1.0, max(0.0, (float(clock_s) - start_s) / span))


def mw_guide_phi(edge_m, row2_passed, ramp_m=MW_GUIDE_D_M):
    """v2 goal guide: MW_GUIDE_A x (1 - edge distance / MW_GUIDE_D_M) within MW_GUIDE_D_M of the goal circle's edge (in the
    circle: MW_GUIDE_A), 0 before row 2 is passed."""
    return MW_GUIDE_A * min(1.0, max(0.0, 1.0 - max(0.0, float(edge_m)) / ramp_m)) if row2_passed else 0.0


def mw_lag_charge(clock_s, standard_s, total_m, done_m, dt_s, charged_so_far, numbers=None):
    """One tick's lag charge: MW_LAG_RATE x dt while schedule - done > MW_LAG_MARGIN_M (past T_std: > 0), the episode sum capped."""
    start_s, margin_m, rate = mw_lag_numbers() if numbers is None else numbers
    margin = margin_m if float(clock_s) <= float(standard_s) else 0.0     # past T_std every metre left counts
    if mw_schedule_m(clock_s, standard_s, total_m, start_s) - float(done_m) <= margin:
        return 0.0
    return max(0.0, min(rate * float(dt_s), MW_LAG_CAP - float(charged_so_far)))


def mw_gap_phi_row(bow_before_m, com_lateral_m, pillar_laterals_m, lateral_limit_m, period_m, passed, ramp_m=MW_GAP_D_M):
    """One row's gap-alignment potential: MW_GAP_A once the row is passed (latched); else MW_GAP_A x w x a with
    w = clip(1 - d / MW_GAP_D_M, 0, 1), d = the bow's distance before the row's near face (<= 0: inside the row, w 1),
    a = max(0, 1 - e / (P / 2)), e = the COM's lateral distance to the nearest gap centre line (the midpoint of two
    neighbouring pillars of the row, sorted laterally) whose |lateral| <= lateral_limit_m (none: a = 0)."""
    if passed:
        return MW_GAP_A
    w = min(1.0, max(0.0, 1.0 - float(bow_before_m) / ramp_m))
    ys = np.sort(np.asarray(pillar_laterals_m, dtype=np.float64).reshape(-1))
    mids = 0.5 * (ys[1:] + ys[:-1])
    mids = mids[np.abs(mids) <= float(lateral_limit_m)]
    if not len(mids):
        return 0.0
    e = float(np.abs(mids - float(com_lateral_m)).min())
    return MW_GAP_A * w * max(0.0, 1.0 - e / (0.5 * float(period_m)))


def mw_pick_kind(u):
    """The rw_mw start kind of a uniform draw u in [0, 1) (MW_START_SHARES, cumulative in MW_START_KINDS order)."""
    for kind, edge in zip(MW_START_KINDS, MW_START_EDGES):
        if u < edge:
            return kind
    return MW_START_KINDS[-1]
