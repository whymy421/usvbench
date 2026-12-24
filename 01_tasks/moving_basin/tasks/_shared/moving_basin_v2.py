"""Moving basin, task version 2 (todo A10; owner design 2026-11-25, rule 1.10 of 总待办_USVBench_20261125.md).

Version 1 (DEFAULT, unchanged, bit for bit): two translating rows + one orbiting pillar
(journal_layouts_v2._cand_moving); the movers only move when the dynamic suite runs at D1..D4
(native.NATIVE_RATIOS = 0 / 0.04 / 0.08 / 0.16 / 0.30); at D0 (still water and the 12 other suites)
every mover is frozen at its time-zero position.

Version 2 (this module, selected by USVBENCH_MOVING_BASIN_VERSION=2 or build_layout(moving_basin_version=2)):
  layer 1, layer 2: the v1 rows, unchanged (x = 6 s and 14 s, pillar radius 0.8 s, period P = g + 1.6 s,
          row 2 offset by P/2, triangle wave of span P, one common phase drawn uniform in [0, 2P));
  layer 3: the orbiting pillar is replaced by a disc (a "small boat", radius DISC_RADIUS_S x s) that
          runs sideways across the basin on a triangle wave at x = the old orbit centre (30 s); its centre
          sweeps y in [-A, +A], A = half width - wall pillar radius - disc radius - DISC_WALL_GAP_S x s, so
          its surface comes within 0.25 s of the wall surface (narrower than either hull beam: no lane
          beside the wall is ever permanently free); phase drawn uniform in [0, 4A) (the draw that v1
          spent on the orbit angle, so rows, start heading and draw order are the v1 ones);
  motion: EVERY dose moves. D0 (still water and every other suite) = the native speed
          NATIVE_MU x top speed (0.08, the original design value); D1..D4 (the dynamic-suite column of
          this task) = the four faster tiers from the owner's ruler (rule 1.10, 2026-11-25 evening):
             R = (time a gap stays in front of the boat) / (time the boat needs to pass the row) = 4, 3, 2, 1.25
          read STRAIGHT THROUGH (直着开; owner decision 2026-11-26, 总待办 1.10 / 1.11; question 2 of
          R/RESULT_moving_basin_v2_20261127.md section 6): the boat does not track the gap, it crosses the row
          on a straight line at top speed U:
             hull-fit window = (g - beam) / (mu U)          (a gap g wide moves sideways at mu U)
             row passage     = (2 r + L) / U                (straight, no crabbing)
             R(mu) = (g - beam) / (mu (2 r + L))   ->  mu(R) = (g - beam) / (R (2 r + L)).
          Both vessels are geometrically similar here, so they get the same ladder
          mu = 0.08 / 0.1785 / 0.2380 / 0.3570 / 0.5713 (D0..D4) = the "straight" reading, now a REFERENCE
          (PINNED_LADDER_STRAIGHT_V1): its D3 / D4 admitted only 28 / 128 (BlueBoat) and 70 / 128 (WAM-V) keys
          under the real D7 joint admission (seed 41041), whose witness boat is capped at 0.8 x top speed.
          RUNTIME LADDER (owner, final instruction 2026-11-26 night; reading "owner4", ruler RULER,
          LADDER_VERSION): four moving levels, pillars move at every level, both vessels the same mu:
             D0 = 0.08 (calm-level motion, unchanged)
             D1 = straight mu(R = 4)                          = 0.1785 (the old D1, unchanged)
             D2 = sqrt(D1 x D3)                                = 0.2061 (NEW, between the old D1 and D2)
             D3 = straight mu(R = 3)                          = 0.2380 (the old D2, unchanged)
             D4 = TOP_LEVEL_MU (measured, not a ruler value)  = 0.3198: the fastest pillar speed found by
                  bisection at which the real joint admission (0.8 cap, unchanged admission code) still admits
                  >= 120 / 128 keys of seed 41041 for BOTH vessels with this whole ladder
                  (R/RESULT_moving_basin_v2_20261127.md section 11).
          The earlier TRACKING reading (crab along with
          the gap; the v1 admission check journal_layouts_v2.py:627: R = P sqrt(1 - mu^2) / (mu (2 r + L)))
          is kept only as a reference (ladder_from_geometry(..., reading="tracking"), PINNED_LADDER_TRACKING);
          it is no longer a runtime ladder. The v1 tracking feasibility check stays in the admission as well
          (it is implied by the straight check at these mu).
          The disc is tied to the rows (same mu, the v1 "tied" policy). Its time-window check
          (replacing the v1 orbit bound journal_layouts_v2.py:620,629):
             (2A - 2 r_d - beam) / (mu U) > (2 r_d + L) / U   (free time of the centre lane > crossing time).
PINNED_LADDER holds the runtime tier-2 ladder (owner's four-level ladder, 2026-11-26 night).

Not wired in v2 yet (see R/RESULT_moving_basin_v2_20261127.md): the D16 / D24 not-admitted fallback of an
EVALUATION pool (journal_hazard_nav._frozen_natives still freezes the movers; in TRAINING, train_mbv2_fix 2026-12-10,
the not-admitted rows run the movers at D0: journal_hazard_nav.TRAINING_D0_MOVERS_RULE), the appearing view
(journal_hazard_nav.appearing_basin_context freezes the movers). dose_table.native_speeds_mps follows the switch
(2026-11-26). The v2 D7 pools have their own file name and pin table (journal_hazard_nav.pool_file_name_mb2,
MANIFEST_moving_basin2.json, 2026-11-26 night).

Pure python + numpy (no torch): the dynamic package (native.py) loads it by path.
"""

from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np

VERSIONS = (1, 2)
DEFAULT_VERSION = 1
ENV_VAR = "USVBENCH_MOVING_BASIN_VERSION"
RULE_NAME = "moving_basin_v2_rows_disc_native_moving/ladder2"   # /ladder2: owner's four-level ladder (11-26 night)
RULE_NAME_LADDER1 = "moving_basin_v2_rows_disc_native_moving"     # reference: the straight ladder of 2026-11-26
LADDER_VERSION = "owner_4level_v2_20261126"     # version string of the runtime ladder (bumped 2026-11-26 night)
RULER = "owner_4level_admission_capped_v2"      # runtime ruler name (owner, final instruction 2026-11-26 night)
RULER_STRAIGHT_V1 = "gap_window_over_row_passage_straight_v1"  # reference only (owner decision 2026-11-26, 直着开)
RULER_TRACKING = "gap_dwell_over_row_passage_tracking_v1"  # reference only (the A10 proposal of 2026-11-25)
READINGS = ("owner4", "straight", "tracking")
DEFAULT_READING = "owner4"

NATIVE_MU = 0.08                     # D0 of v2 = the original native design speed (owner, rule 1.10)
TIER_RATIOS = (4.0, 3.0, 2.0, 1.25)  # D1..D4 of the 2026-11-25 ruler (straight / tracking reference ladders)
OWNER4_RATIOS = (4.0, 3.0)           # owner4: D1 = straight mu(R=4), D3 = straight mu(R=3); D2 = their geometric mean
# owner4 D4: MEASURED, not a ruler value. Fastest pillar speed / own top speed at which the real D7 joint admission
# (witness speed cap 0.8 x top speed, admission code unchanged) still admits >= 120 / 128 keys of seed 41041 for
# BOTH vessels with the whole owner4 ladder (bisection; R/RESULT_moving_basin_v2_20261127.md section 11).
TOP_LEVEL_MU = 0.3198461391486648
DISC_RADIUS_S = 0.8                  # x length scale: the v1 orbit pillar radius (one change at a time)
DISC_WALL_GAP_S = 0.25               # x length scale: disc surface to wall-pillar surface at the sweep ends

# Tier-2 ladders (mu = speed / own top speed), D0..D4; recomputed from journal_cfg_v2 by
# ladder_from_geometry() in the tests (test_moving_basin_v2.LadderTests).
# Runtime ladder: owner4 (owner's four-level ladder, final instruction 2026-11-26 night).
PINNED_LADDER = {
    "blueboat_v2": (0.08, 0.17851877533878963, 0.20613572599450503, 0.2380250337850528, 0.3198461391486648),
    "wamv_vrx_v2_opt1": (0.08, 0.1785187753387896, 0.206135725994505, 0.2380250337850528, 0.3198461391486648),
}
# Reference only (NOT used at runtime): the straight-through ladder of commit cb4594f (owner decision 2026-11-26).
PINNED_LADDER_STRAIGHT_V1 = {
    "blueboat_v2": (0.08, 0.17851877533878963, 0.2380250337850528, 0.35703755067757925, 0.5712600810841268),
    "wamv_vrx_v2_opt1": (0.08, 0.1785187753387896, 0.2380250337850528, 0.3570375506775792, 0.5712600810841267),
}
# Reference only (NOT used at runtime): the tracking-reading proposal of commit d76dbb3 (2026-11-25).
PINNED_LADDER_TRACKING = {
    "blueboat_v2": (0.08, 0.37486065802218793, 0.4745536523363495, 0.6288065058774404, 0.7912361730846281),
    "wamv_vrx_v2_opt1": (0.08, 0.34853364286574057, 0.4442007719412568, 0.5967597629483671, 0.7655568316872402),
}
PINNED_TIER = 2


def resolve_version(explicit=None):
    """Task version of the moving basin: explicit argument, else $USVBENCH_MOVING_BASIN_VERSION, else 1."""
    raw = os.environ.get(ENV_VAR, str(DEFAULT_VERSION)) if explicit is None else explicit
    if isinstance(raw, bool):
        raise ValueError("moving basin version must be 1 or 2, got %r" % (raw,))
    try:
        version = int(str(raw).strip())
    except ValueError:
        raise ValueError("moving basin version must be 1 or 2, got %r" % (raw,)) from None
    if version not in VERSIONS or str(raw).strip() not in ("1", "2"):
        raise ValueError("moving basin version must be 1 or 2, got %r" % (raw,))
    return version


# --------------------------------------------------------------------------
# ruler and feasibility checks (closed form)
# --------------------------------------------------------------------------

def row_ratio(mu, period, depth):
    """R(mu) = gap dwell P/(mu U) over the tracking row passage depth/(U sqrt(1-mu^2)) (v1 check, LAY:627)."""
    return period * math.sqrt(1.0 - mu * mu) / (mu * depth)


def mu_for_row_ratio(ratio, period, depth):
    a = period / (ratio * depth)
    return a / math.sqrt(1.0 + a * a)


def row_ratio_straight(mu, gap, beam, depth):
    """Straight-through reading (owner 2026-11-26; no tracking): hull-fit window (g - beam)/(mu U) over the
    straight passage depth/U."""
    return (gap - beam) / (mu * depth)


def mu_for_row_ratio_straight(ratio, gap, beam, depth):
    """Inverse of row_ratio_straight: mu = (g - beam) / (R depth)."""
    return (gap - beam) / (ratio * depth)


def disc_ratio(mu, amplitude, disc_radius, beam, length):
    """Third-layer time window: centre-lane free time (2A - 2 r_d - beam)/(mu U) over the crossing (2 r_d + L)/U."""
    return (2.0 * amplitude - 2.0 * disc_radius - beam) / (mu * (2.0 * disc_radius + length))


def basin_geometry(p, vessel):
    """Ruler inputs of one resolved parameter set (journal_cfg_v2.resolve_task_geometry) and vessel geometry."""
    s = float(p["length_scale"])
    rr, gap = float(p["row_radius_m"]), float(p["row_gap_m"])
    disc_r = DISC_RADIUS_S * s
    amp = float(p["basin_half_width_m"]) - float(p["perimeter_radius_m"]) - disc_r - DISC_WALL_GAP_S * s
    x1 = float(p["approach_m"])
    x2 = x1 + float(p["row_separation_m"])
    return dict(length_scale=s, row_radius_m=rr, gap_m=gap, period_m=gap + 2.0 * rr,
                depth_m=2.0 * rr + float(vessel.length_m), beam_m=float(vessel.beam_m),
                length_m=float(vessel.length_m), top_speed_m_s=float(p["top_speed_m_s"]),
                disc_radius_m=disc_r, disc_amplitude_m=amp, disc_span_m=2.0 * amp,
                row1_x_m=x1, row2_x_m=x2, disc_x_m=x2 + float(p["buffer_m"]) + float(p["orbit_radius_m"]))


def ladder_from_geometry(p, vessel, reading=DEFAULT_READING):
    """D0..D4 mu ladder. reading="owner4" (default: the owner's four-level ladder, 2026-11-26 night), "straight"
    (reference: the straight-through ladder of 2026-11-26) or "tracking" (reference: the 2026-11-25 proposal)."""
    g = basin_geometry(p, vessel)
    if reading == "owner4":
        d1, d3 = (mu_for_row_ratio_straight(r, g["gap_m"], g["beam_m"], g["depth_m"]) for r in OWNER4_RATIOS)
        return (NATIVE_MU, d1, math.sqrt(d1 * d3), d3, TOP_LEVEL_MU)
    if reading == "straight":
        return (NATIVE_MU,) + tuple(mu_for_row_ratio_straight(r, g["gap_m"], g["beam_m"], g["depth_m"])
                                    for r in TIER_RATIOS)
    if reading == "tracking":
        return (NATIVE_MU,) + tuple(mu_for_row_ratio(r, g["period_m"], g["depth_m"]) for r in TIER_RATIOS)
    raise ValueError("moving basin v2 ruler reading must be one of %r, got %r" % (READINGS, reading))


def tier_table(p, vessel, ladder=None):
    """One row per dose D0..D4: mu, speeds, the three ratios and the two code checks."""
    g = basin_geometry(p, vessel)
    ladder = ladder_from_geometry(p, vessel) if ladder is None else tuple(ladder)
    top = g["top_speed_m_s"]
    rows = []
    for dose, mu in enumerate(ladder):
        r_row = row_ratio(mu, g["period_m"], g["depth_m"])
        r_str = row_ratio_straight(mu, g["gap_m"], g["beam_m"], g["depth_m"])
        r_disc = disc_ratio(mu, g["disc_amplitude_m"], g["disc_radius_m"], g["beam_m"], g["length_m"])
        rows.append(dict(
            dose=dose, mu=mu, speed_m_s=mu * top,
            gap_dwell_s=g["period_m"] / (mu * top),
            row_passage_tracking_s=g["depth_m"] / (top * math.sqrt(1.0 - mu * mu)),
            row_ratio=r_row, row_ratio_straight=r_str,
            disc_window_s=(2.0 * g["disc_amplitude_m"] - 2.0 * g["disc_radius_m"] - g["beam_m"]) / (mu * top),
            disc_crossing_s=(2.0 * g["disc_radius_m"] + g["length_m"]) / top,
            disc_ratio=r_disc,
            row_half_cycle_s=g["period_m"] / (mu * top),
            disc_half_cycle_s=g["disc_span_m"] / (mu * top),
            check_row_tracking=bool(0.0 < mu < 1.0 and r_row > 1.0),
            check_row_straight=bool(0.0 < mu < 1.0 and r_str > 1.0),
            check_disc_window=bool(r_disc > 1.0),
            feasible=bool(0.0 < mu < 1.0 and r_row > 1.0 and r_str > 1.0 and r_disc > 1.0)))
    return dict(geometry=g, ladder=ladder, rows=rows)


def native_ratio(dose, vessel_id):
    """v2 runtime mu of dose D0..D4 for one vessel (pinned tier-2 owner4 ladder, owner 2026-11-26 night)."""
    if type(dose) is not int or not 0 <= dose <= 4:
        raise ValueError("dose must be D0..D4")
    if vessel_id not in PINNED_LADDER:
        raise ValueError("moving basin v2 has no pinned speed ladder for vessel %r" % (vessel_id,))
    return PINNED_LADDER[vessel_id][dose]


# --------------------------------------------------------------------------
# layout candidate (called by journal_layouts_v2.build_layout when version 2)
# --------------------------------------------------------------------------

def _tri_offset(phase, span):
    s = math.fmod(phase, 2.0 * span)
    return (s if s <= span else 2.0 * span - s) - 0.5 * span


SNAPSHOT_MEMO = True       # MB fast path (12-12); False = the unmemoised loop (the bit-identity test's reference)
SNAPSHOT_MEMO_TRACE = None  # tests only: a list that receives 'cand', ('hit', feasible), ('screen', feasible) events


def cand_moving_v2(rng, p, vessel, mu, L, vessel_key):
    """v2 candidate in the task-local frame; same return contract as journal_layouts_v2._cand_moving.

    L: the journal_layouts_v2 module (wall_cylinders, moving_positions, geo, KIND_*).
    Admission is JOINT over the vessel's whole v2 ladder (plus the requested mu): the two closed-form checks
    and, at sampled times of every dose, clear endpoints and an unsealed static snapshot (as v1)."""
    geo = L.geo
    g = basin_geometry(p, vessel)
    hw, em, rp, ov = p["basin_half_width_m"], p["end_margin_m"], p["perimeter_radius_m"], p["wall_surface_overlap_m"]
    rr, period, top = g["row_radius_m"], g["period_m"], g["top_speed_m_s"]
    x1, x2, x3 = g["row1_x_m"], g["row2_x_m"], g["disc_x_m"]
    amp, span3, rd = g["disc_amplitude_m"], g["disc_span_m"], g["disc_radius_m"]
    goal_x = p["goal_distance_m"]
    ladder = list(ladder_from_geometry(p, vessel))
    if mu not in ladder:
        ladder.append(mu)
    for m in ladder:
        if not 0.0 < m < 1.0:
            return "invalid_motion_dose"
        if not g["depth_m"] / (top * math.sqrt(1.0 - m * m)) < period / (m * top):
            return "row_tracking_infeasible"
        if not row_ratio_straight(m, g["gap_m"], g["beam_m"], g["depth_m"]) > 1.0:
            return "row_straight_infeasible"
        if not disc_ratio(m, amp, rd, g["beam_m"], g["length_m"]) > 1.0:
            return "disc_window_infeasible"
    x_back, x_front = -em, goal_x + em
    cs, rs = [], []
    for a, b in (((x_back, -hw), (x_front, -hw)), ((x_back, hw), (x_front, hw)),
                 ((x_back, -hw), (x_back, hw)), ((x_front, -hw), (x_front, hw))):
        for q in L.wall_cylinders(a, b, rp, ov):
            cs.append(q)
            rs.append(rp)
    n_static = len(rs)
    phase = float(rng.uniform(0.0, 2.0 * period))           # v1 draw 1 (rows)
    rows = []
    for x, centre_y in ((x1, 0.0), (x2, 0.5 * period)):     # v1 rows, unchanged
        reach = hw + 1.5 * period
        k_lo = int(math.floor((-reach - centre_y) / period))
        k_hi = int(math.ceil((reach - centre_y) / period))
        offset0 = _tri_offset(phase, period)
        for k in range(k_lo, k_hi + 1):
            base_y = centre_y + k * period
            cs.append(np.array((x, base_y + offset0)))
            rs.append(rr)
            rows.append((x, base_y, phase, period))
    dphase = float(rng.uniform(0.0, 2.0 * span3))           # v1 draw 2 (was the orbit angle)
    cs.append(np.array((x3, _tri_offset(dphase, span3))))
    rs.append(rd)
    movers = rows + [(x3, 0.0, dphase, span3)]
    centers = np.asarray(cs, dtype=np.float64)
    radii = np.asarray(rs, dtype=np.float64)
    start, goal = np.zeros(2), np.array((goal_x, 0.0))
    bounds = (x_back, x_front, -hw, hw)
    margin = p["planning_margin_m"]
    n_s = p["admission_samples_per_period"]

    def kinds_params(m):
        speed = m * top
        k = [L.KIND_TRANSLATE] * len(movers)
        q = [(x, by, 0.0, 1.0, ph, speed, sp) for (x, by, ph, sp) in movers]
        kinds = np.asarray([L.KIND_STATIC] * n_static + k, dtype=np.int64)
        params = np.asarray([(0.0,) * 7] * n_static + q, dtype=np.float64)
        return kinds, params

    sampled = {}
    # MB fast path (12-12): within this candidate every input of the snapshot screen except the mover positions is
    # fixed (start, goal, radii, inflation, cell, bounds), and all movers share the speed m * top, so the sampled
    # positions repeat across the ladder doses. The screen of a position array is memoised on its exact bytes: the
    # same bytes give the same weighted_geodesic answer, the evaluation and early-return order is unchanged, and an
    # array that differs in any bit is screened anew (bit-identical to the unmemoised loop; tested).
    screened = {}
    trace = SNAPSHOT_MEMO_TRACE
    if trace is not None:
        trace.append("cand")
    for m in ladder:
        kinds, params = kinds_params(m)
        speed = m * top
        times = [0.0] + [2.0 * period / speed * i / n_s for i in range(1, n_s)] \
            + [2.0 * span3 / speed * i / n_s for i in range(1, n_s)]
        sampled[m] = tuple(times)
        for t in times:
            moved = L.moving_positions(centers, kinds, params, t)
            for q in (start, goal):
                if np.any(np.linalg.norm(moved - q, axis=1) - radii < p["endpoint_clear_m"]):
                    return "endpoint_not_clear_at_sampled_time"
            if t > 0.0:
                memo_key = moved.tobytes() if SNAPSHOT_MEMO else None
                feasible = screened.get(memo_key) if SNAPSHOT_MEMO else None
                if feasible is None:
                    screen = geo.weighted_geodesic(start, goal, moved, radii,
                                                   inflation_m=vessel.lateral_half_extent_m + margin,
                                                   cell_m=p["grid_cell_m"], bounds_m=bounds)
                    feasible = bool(screen.feasible)
                    if SNAPSHOT_MEMO:
                        screened[memo_key] = feasible
                    if trace is not None:
                        trace.append(("screen", feasible))
                elif trace is not None:
                    trace.append(("hit", feasible))
                if not feasible:
                    return "static_snapshot_sealed_at_sampled_time"
    kinds, params = kinds_params(mu)
    moving_ids = tuple(range(n_static, len(radii)))
    motion_digest = geo.geometry_digest(kind=[int(k) for k in kinds], params=params, mu=mu, nu=mu,
                                        moving_basin_version=2)
    return dict(start=start, goal=goal, heading=float(rng.uniform(-math.pi, math.pi)), centers=centers,
                radii=radii, field=(), structural=tuple(range(len(radii))), bounds=bounds, vias=(),
                gates=(), waypoints=(tuple(goal),),
                moving=dict(kind=tuple(int(k) for k in kinds), params=tuple(map(tuple, params)), mu=mu,
                            nu=mu, nu_tied_to_mu=True, top_speed_m_s=top, row_period_m=period,
                            base_slots=moving_ids, admitted_doses=tuple((m, m) for m in ladder),
                            sampled_times_s=sampled[mu], motion_digest=motion_digest,
                            moving_basin_version=2, v2_ladder_mu=tuple(ladder[:5]), ruler=RULER,
                            ladder_version=LADDER_VERSION,
                            disc_slot=int(len(radii) - 1), disc_x_m=x3, disc_amplitude_m=amp,
                            disc_radius_m=rd),
                extras=dict(timed_feasibility="moving_basin_v2.timed_passage (CPU, idealised disc boat)",
                            moving_basin_version=2))


# --------------------------------------------------------------------------
# timed passage witness (CPU feasibility test of A10 step 4)
# --------------------------------------------------------------------------
#
# Idealised own ship: a disc of the hull's circumscribed radius r_c (heading-free), any velocity of
# magnitude <= top speed U, no acceleration limit (the same idealisation as the v1 row check). The witness
# family: straight transits between the layers (only the walls matter there), a wait on the entry line of
# each layer (x distance >= r + r_c + m from that layer: always clear), and one straight crossing of the
# layer at a constant velocity (vx, vy), vy in VY_FRACTIONS x the layer speed, |v| = U. Earliest-arrival
# dynamic programme over lateral bins; every reported witness is then RE-SIMULATED independently against
# the layout's own motion law (journal_layouts_v2.moving_positions) and every obstacle (walls included) at a
# step whose relative displacement is <= the clearance margin. A key without a witness is "not found in
# this family", not proven infeasible.

VY_FRACTIONS = (0.0, 0.5, -0.5, 1.0, -1.0)
MARGIN_S = 0.02            # x length scale: sampled-clearance margin
BIN_S = 0.01               # x length scale: lateral bin
PHASES_PER_PERIOD = 400
HORIZON_K = 3.0            # x direct run (U): the dynamic column's extreme k of rule 1.1


def _tri(t, speed, phase, span):
    s = np.mod(speed * t + phase, 2.0 * span)
    return np.where(s <= span, s, 2.0 * span - s) - 0.5 * span


def _layers(lay, mu):
    m = lay.extras["moving"]
    kinds = np.asarray(m["kind"])
    params = np.asarray(m["params"], dtype=np.float64)
    top = float(m["top_speed_m_s"])
    ids = [i for i in m["base_slots"] if int(kinds[i]) == 1]
    xs = sorted({round(float(params[i, 0]), 9) for i in ids})
    layers = []
    for x in xs:
        sel = [i for i in ids if abs(float(params[i, 0]) - x) < 1e-6]
        span = float(params[sel[0], 6])
        layers.append(dict(x=float(params[sel[0], 0]), base_y=params[sel, 1].copy(), phase=params[sel, 4].copy(),
                           span=span, speed=mu * top, radius=float(np.max(lay.radii[sel])), slots=tuple(sel)))
    return layers


def _forbidden(layer, t0s, vy, vx, x_entry, depth, r_inf, ybins):
    """bool (len(t0s), len(ybins)): entry bins whose crossing starting at t0 hits the layer."""
    T = depth / vx
    u_rel = math.hypot(vx, vy) + layer["speed"]          # bound on the boat-to-pillar relative speed
    n_s = max(2, int(math.ceil(T * u_rel / (2.0 * layer["margin"]))) + 1)   # half step displacement <= margin
    tau = np.linspace(0.0, T, n_s)
    dx = x_entry + vx * tau - layer["x"]
    hit = np.abs(dx) < r_inf
    tau, dx = tau[hit], dx[hit]
    w = np.sqrt(r_inf * r_inf - dx * dx)                                    # (S,)
    out = np.zeros((len(t0s), len(ybins)), dtype=bool)
    if tau.size == 0:
        return out, T
    b0, db = ybins[0], ybins[1] - ybins[0]
    nb = len(ybins)
    for c0 in range(0, len(t0s), 64):
        t0c = t0s[c0:c0 + 64]
        tt = t0c[:, None] + tau[None, :]                                    # (C, S)
        yi = layer["base_y"][None, None, :] + _tri(tt[:, :, None], layer["speed"], layer["phase"][None, None, :],
                                                     layer["span"])          # (C, S, M)
        centre = yi - vy * tau[None, :, None]
        lo = np.ceil((centre - w[None, :, None] - b0) / db - 1e-9).astype(np.int64)
        hi = np.floor((centre + w[None, :, None] - b0) / db + 1e-9).astype(np.int64)
        lo = np.clip(lo, 0, nb)
        hi = np.clip(hi, -1, nb - 1)
        ok = hi >= lo
        rows = np.broadcast_to(np.arange(len(t0c))[:, None, None], lo.shape)
        size = len(t0c) * (nb + 1)
        diff = (np.bincount((rows[ok] * (nb + 1) + lo[ok]), minlength=size)
                - np.bincount((rows[ok] * (nb + 1) + hi[ok] + 1), minlength=size)).reshape(len(t0c), nb + 1)
        out[c0:c0 + 64] = np.cumsum(diff[:, :nb], axis=1) > 0
    return out, T


def timed_passage(lay, vessel, mu, horizon_s=None):
    """Earliest-arrival timed passage witness of one v2 layout at speed ratio mu (task-local frame).

    Returns dict(found, arrival_s, k_direct, trajectory=[(t, x, y)], verify_min_clearance_m, ...)."""
    p = lay.params
    s = float(p["length_scale"])
    top = float(lay.extras["moving"]["top_speed_m_s"])
    rc = float(vessel.circumscribed_radius_m)
    margin = MARGIN_S * s
    hw, rp = float(p["basin_half_width_m"]), float(p["perimeter_radius_m"])
    ylim = hw - rp - rc - margin
    nb = int(math.floor(2.0 * ylim / (BIN_S * s))) + 1
    ybins = np.linspace(-ylim, ylim, nb)
    goal = np.asarray(lay.goal, dtype=np.float64)
    goal_r = float(p["goal_radius_m"])
    direct = float(np.linalg.norm(goal - np.asarray(lay.start))) / top
    horizon = HORIZON_K * direct if horizon_s is None else float(horizon_s)
    layers = _layers(lay, mu)
    for ly in layers:
        ly["margin"] = margin
    # earliest arrival on the entry line of layer 0 (straight from the start, x clear of every layer)
    trace = []
    prev_pos = np.asarray(lay.start, dtype=np.float64)[None, :]
    prev_time = np.zeros(1)
    for li, ly in enumerate(layers):
        r_inf = ly["radius"] + rc + margin
        xe, xx = ly["x"] - r_inf - 1e-9, ly["x"] + r_inf + 1e-9
        depth = xx - xe
        # transit to the entry line
        arrive = np.full(nb, np.inf)
        src = np.zeros(nb, dtype=np.int64)
        for c0 in range(0, len(prev_time), 1024):
            pp, pt = prev_pos[c0:c0 + 1024], prev_time[c0:c0 + 1024]
            fin = np.isfinite(pt)
            if not fin.any():
                continue
            d = np.sqrt((xe - pp[fin, 0])[:, None] ** 2 + (ybins[None, :] - pp[fin, 1][:, None]) ** 2)
            tot = pt[fin][:, None] + d / top
            j = np.argmin(tot, axis=0)
            val = tot[j, np.arange(nb)]
            better = val < arrive
            arrive[better] = val[better]
            src[better] = (c0 + np.nonzero(fin)[0])[j[better]]
        tp = 2.0 * ly["span"] / ly["speed"]
        dt = min(tp / PHASES_PER_PERIOD, direct / 1000.0)
        n_ph = int(math.ceil(tp / dt))
        dt = tp / n_ph
        phases = np.arange(n_ph) * dt
        exits_pos, exits_time, exits_t0 = [], [], []
        if not np.isfinite(arrive).any() or float(np.min(arrive)) > horizon:
            return dict(mu=float(mu), direct_run_s=direct, horizon_s=horizon, found=False, arrival_s=None,
                        k_direct=None, trajectory=None, verify_min_clearance_m=None, verified=False,
                        stuck_before_layer=li)
        k_first = int(math.floor(float(np.min(arrive)) / dt))
        k_last = int(math.ceil(horizon / dt))
        for frac in VY_FRACTIONS:
            vy = frac * ly["speed"]
            if abs(vy) >= 0.95 * top:
                continue
            vx = math.sqrt(top * top - vy * vy)
            forb, T = _forbidden(ly, phases, vy, vx, xe, depth, r_inf, ybins)
            yexit = ybins + vy * T
            inside = np.abs(yexit) <= ylim
            t_exit = np.full(nb, np.inf)
            t_start = np.full(nb, np.nan)
            pending = inside & np.isfinite(arrive)
            for k in range(k_first, k_last + 1):
                if not pending.any():
                    break
                t0 = k * dt
                if t0 + T > horizon:
                    break
                new = pending & (arrive <= t0 + 1e-12) & ~forb[k % n_ph]
                if new.any():
                    t_exit[new] = t0 + T
                    t_start[new] = t0
                    pending &= ~new
            exits_pos.append(np.stack((np.full(nb, xx), yexit), 1))
            exits_time.append(t_exit)
            exits_t0.append((frac, vy, vx, T, t_start))
        trace.append(dict(layer=li, xe=xe, xx=xx, src=src, arrive=arrive, exits_t0=exits_t0,
                          prev_pos=prev_pos))
        prev_pos = np.concatenate(exits_pos, 0)
        prev_time = np.concatenate(exits_time, 0)
    # to the goal disc (centre path touches the goal circle)
    dist = np.maximum(np.linalg.norm(prev_pos - goal[None, :], axis=1) - goal_r, 0.0)
    total = prev_time + dist / top
    best = int(np.argmin(total))
    arrival = float(total[best])
    out = dict(mu=float(mu), direct_run_s=direct, horizon_s=horizon, found=bool(np.isfinite(arrival)
                                                                                 and arrival <= horizon))
    if not out["found"]:
        out.update(arrival_s=None, k_direct=None, trajectory=None, verify_min_clearance_m=None, verified=False)
        return out
    # backtrack
    pts = []
    idx = best
    end_pos = prev_pos[best]
    for tr in reversed(trace):
        v_i, b = divmod(idx, nb)
        frac, vy, vx, T, t_start = tr["exits_t0"][v_i]
        t0 = float(t_start[b])
        y0 = float(ybins[b])
        pts.append((t0 + T, tr["xx"], y0 + vy * T))
        pts.append((t0, tr["xe"], y0))
        pts.append((float(tr["arrive"][b]), tr["xe"], y0))
        idx = int(tr["src"][b])
    pts.append((0.0, float(lay.start[0]), float(lay.start[1])))
    pts.reverse()
    last_t, last_x, last_y = pts[-1]
    gvec = goal - np.array((last_x, last_y))
    gd = float(np.linalg.norm(gvec))
    travel = max(gd - goal_r, 0.0) + 1e-6 * s
    pts.append((last_t + travel / top, last_x + gvec[0] / gd * travel, last_y + gvec[1] / gd * travel))
    clearance, max_speed = verify_trajectory(lay, vessel, mu, pts)
    out.update(arrival_s=pts[-1][0], k_direct=pts[-1][0] / direct, trajectory=pts,
               verify_min_clearance_m=clearance, verify_max_speed_m_s=max_speed,
               verified=bool(clearance >= 0.0 and max_speed <= top * (1.0 + 1e-9)
                             and pts[-1][0] <= horizon + 1e-9))
    return out


def verify_trajectory(lay, vessel, mu, pts):
    """Independent re-simulation of a piecewise-linear (t, x, y) witness against every obstacle of the layout
    (walls static, movers by journal_layouts_v2.moving_positions semantics re-implemented here), the boat a disc
    of the circumscribed radius. Returns (min surface clearance minus the half sampling displacement, max speed)."""
    m = lay.extras["moving"]
    kinds = np.asarray(m["kind"])
    params = np.array(m["params"], dtype=np.float64)
    top = float(m["top_speed_m_s"])
    rows = np.nonzero(kinds == 1)[0]
    params[rows, 5] = mu * top
    centers0 = np.asarray(lay.centers, dtype=np.float64)
    radii = np.asarray(lay.radii, dtype=np.float64)
    rc = float(vessel.circumscribed_radius_m)
    step_len = 0.25 * MARGIN_S * float(lay.params["length_scale"])
    vmax = top + mu * top
    worst, max_speed = math.inf, 0.0
    for (t_a, x_a, y_a), (t_b, x_b, y_b) in zip(pts, pts[1:]):
        dur = t_b - t_a
        if dur < -1e-9:
            return -math.inf, math.inf
        seg = math.hypot(x_b - x_a, y_b - y_a)
        if dur > 1e-12:
            max_speed = max(max_speed, seg / dur)
        elif seg > 1e-9:
            return -math.inf, math.inf
        n = max(2, int(math.ceil(max(dur, 1e-12) * vmax / step_len)) + 1)
        tt = np.linspace(t_a, t_b, n)
        f = np.linspace(0.0, 1.0, n)
        bx, by = x_a + f * (x_b - x_a), y_a + f * (y_b - y_a)
        cy = np.broadcast_to(centers0[:, 1], (n, len(radii))).copy()
        cx = np.broadcast_to(centers0[:, 0], (n, len(radii))).copy()
        base, direction = params[rows, 0:2], params[rows, 2:4]
        ph, sp, span = params[rows, 4], params[rows, 5], params[rows, 6]
        sm = np.mod(sp[None, :] * tt[:, None] + ph[None, :], 2.0 * span[None, :])
        off = np.where(sm <= span[None, :], sm, 2.0 * span[None, :] - sm) - 0.5 * span[None, :]
        cx[:, rows] = base[None, :, 0] + direction[None, :, 0] * off
        cy[:, rows] = base[None, :, 1] + direction[None, :, 1] * off
        gap = np.hypot(cx - bx[:, None], cy - by[:, None]) - radii[None, :] - rc
        worst = min(worst, float(np.min(gap)) - 0.5 * (vmax * (tt[1] - tt[0]) if n > 1 else 0.0))
    return worst, max_speed


def layout_fingerprint(lay):
    """sha256 over every observable of a JournalLayout (geometry, motion, deadline, hook): bit-identity check."""
    def canon(x):
        if isinstance(x, float):
            return repr(x)
        if isinstance(x, np.floating):
            return repr(float(x))
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.ndarray):
            return [canon(v) for v in x.tolist()]
        if isinstance(x, (list, tuple)):
            return [canon(v) for v in x]
        if isinstance(x, dict) or hasattr(x, "items"):
            return {str(k): canon(v) for k, v in sorted(dict(x).items(), key=lambda kv: str(kv[0]))}
        if isinstance(x, (str, int, bool)) or x is None:
            return x
        return repr(x)

    doc = {"geometry_hash": lay.geometry_hash, "centers": lay.centers.tobytes().hex(),
           "radii": lay.radii.tobytes().hex(), "start": canon(lay.start), "goal": canon(lay.goal),
           "heading": repr(float(lay.start_heading_rad)), "deadline_steps": int(lay.deadline_steps),
           "deadline_s": repr(float(lay.deadline_s)), "L_nom": repr(float(lay.nominal_route_length_m)),
           "moving": canon(lay.extras["moving"]), "attempts": int(lay.attempts),
           "rejections": canon(dict(lay.rejections)), "hook": canon(lay.d7_hook)}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode("ascii")).hexdigest()
