"""Harbour rw_route max and route_starts (2026-12-10, 总管 approved reward_audit_20261112/PPO_DESIGN_20261210/18 item 6
nos. 3, 9, 10, 13; design 06_剩下三题_初版_总管.md section 二). Training only; default off (no line of this module runs).
Used by a11_harbour.A11Harbour with the A11 switch rw_route = max (needs rw_terminal tiers5, rw_progress_amp vnext,
rw_progress_clawback off, ppo_vnext_a11.combination_problems).

progress  Phi = 30 (1 - R / R0), paid only on a new running maximum of the episode (as hazard_nav rw_route max).
          R = the obstacle-avoiding remaining route start -> departure gate 1 -> departure gate 2 -> transit exit gate ->
          berth point: R = F_k(position) + C_k, F_k = the geodesic field to target k (the gate MIDPOINT, the berth point)
          around every static disk of the layout (the 12 field pillars and the berth walls, gate posts = the berth jambs;
          the virtual gates have no posts), built with the hazard_nav rule (hazard_geometry.geodesic_distance_field, cell =
          the layout's grid cell, inflation = lateral half extent + planning margin) and filled / sealed as rw_route max
          (a11_route.filled_field, reach 0.95 x the hull's inner radius, gaps narrower than the beam sealed); C_k = the sum of
          the legs after target k (F_{j+1} sampled at target j). k = the referee's number of valid passes among the three
          virtual gates (oracle.gate_passed, the same 'valid pass' as the gate pay), so a leg switches only on a valid pass.
          R0 = R at the formal spawn. Where the field has no value R is held at its last value.
gates     + 4 the first tick the referee latches each virtual gate's valid pass (oracle gate times / transit time: forward,
          inside +-half width, normal speed above the gate minimum); + 5 the first tick the berth entry is latched AND the
          whole hull is inside the slip (every vertex past the mouth line, before the back face, inside the side faces);
          each paid once, never taken back. A gate already passed at the start is never paid.
terminal  (2026-12-10 总管) a success tier pays the new-task 06 rule a11_route.arrival_new(time on the clock) = 65 / 60 /
          50 at T_direct + 5 s hold / T_std / the v2 limit line (linear between, 65 before), 10 after the v2 line; a safe
          failure a11_route.SAFE_FAILURE; the time is the referee's time to success (it holds the 5 s berth dwell) + the
          start's clock offset. The arrival anchor is T_direct (referee route length / U_top) + the required hold
          (referee DWELL_S), the paper's "standard time plus the required dwell", so a direct arrival scores 65.
starts    (route_starts on) 40 % formal; 60 % evenly over four segments (SEGMENTS, in the layout frame = env-local, the
          harbour is never rotated): before the obstacle field (past gate 2), the field's middle third (past gate 2),
          after the transit exit gate (up to the berth approach run-up), before the berth mouth (the run-up). Episodes of
          an intruder component (dynamic, appearing) always start formally, the others make up the share (as 12-09). A
          start: on the witness route +- 2 m sideways, bow toward the next target +- 30 deg, speed 0, the hull 1.5 m from
          every static disk and wholly on one side of every gate line (past exactly the passed gates, before the mouth),
          at least the gate approach distance before the next virtual gate (so its pass can arm). The passed gates are
          latched in the oracle at the reset (gate times / transit time = 0: oracle.reset_rows(passed=...)); the clock
          (observation, outcome, deadline) is set forward by x T_direct U(1.1, 1.4), x = 1 - R / R0 (as 12-09; it is added
          to a11_family.clock_obs).
"""
from __future__ import annotations

import math

import numpy as np

from ..hazard_nav import a11_route as ROUTE
from ..hazard_nav.hazard_geometry import geodesic_distance_field

PROGRESS = 30.0
GATE_PRICE = 4.0                     # each of the three virtual gates
BERTH_PRICE = 5.0                    # berth entry, whole hull in the slip
FORMAL_SHARE = 0.4
SEGMENTS = ("before_field", "mid_field", "after_exit", "before_mouth")
SEGMENT_PASSED = (2, 2, 3, 3)        # virtual gates already passed in each segment
INTRUDER_COMPONENTS = ("dynamic", "appearing")
TARGETS = 4                          # gate 1, gate 2, exit gate, berth point


def targets(layout):
    """[4, 2] env-local: the three virtual gate midpoints in order and the berth point."""
    by = {g.name: g for g in layout.gates}
    mids = [np.asarray(by[n].midpoint_m, dtype=np.float64) for n in ("departure_1", "departure_2", "transit_exit")]
    return np.stack(mids + [np.asarray(layout.extras["berth"]["center_xy"], dtype=np.float64)])


def build_fields(layout, lateral_half_extent_m, seal_gap_m, reach_m):
    """(fields [4, h, w] float64, origin [2], cell, consts [4]) of one layout (module docstring)."""
    p = layout.params
    cell = float(p["grid_cell_m"])
    inflation = float(lateral_half_extent_m) + float(p["planning_margin_m"])
    b = layout.bounds_m
    box = (b[0] - 2.0 * cell, b[1] + 2.0 * cell, b[2] - 2.0 * cell, b[3] + 2.0 * cell)
    origin = cell * np.floor(np.asarray((box[0], box[2])) / cell)
    centers = np.asarray(layout.centers, dtype=np.float64)
    radii = np.asarray(layout.radii, dtype=np.float64)
    tg = targets(layout)
    out = []
    for k in range(TARGETS):
        raw = np.asarray(geodesic_distance_field(centers, radii, tg[k], box, cell_m=cell, half_beam_m=inflation),
                         dtype=np.float64)
        out.append(ROUTE.filled_field(raw, origin, cell, centers, radii, reach_m, seal_gap_m=seal_gap_m))
    fields = np.stack(out)
    consts = np.zeros(TARGETS, dtype=np.float64)
    for k in range(TARGETS - 2, -1, -1):
        leg = sample(fields[k + 1], origin, cell, tg[k])
        if not math.isfinite(leg):
            raise RuntimeError("harbour route: target %d has no value in the field of target %d" % (k, k + 1))
        consts[k] = consts[k + 1] + leg
    return fields, origin, cell, consts


def sample(field, origin, cell, xy):
    """rw_route's bilinear rule (corners without a value left out, weights renormalised); nan off the field / no value."""
    h, w = field.shape
    c, r = (float(xy[0]) - origin[0]) / cell, (float(xy[1]) - origin[1]) / cell
    if c < 0 or r < 0 or c > w - 1 or r > h - 1:
        return math.nan
    c0, r0 = int(math.floor(c)), int(math.floor(r))
    c1, r1 = min(c0 + 1, w - 1), min(r0 + 1, h - 1)
    ct, rt = c - c0, r - r0
    num = den = 0.0
    for rr, cc, wg in ((r0, c0, (1 - rt) * (1 - ct)), (r0, c1, (1 - rt) * ct), (r1, c0, rt * (1 - ct)), (r1, c1, rt * ct)):
        v = field[rr, cc]
        if wg > 0 and math.isfinite(v):
            num += v * wg
            den += wg
    return num / den if den > 1.0e-6 else math.nan


def remaining(built, xy, leg):
    fields, origin, cell, consts = built
    v = sample(fields[leg], origin, cell, xy)
    return v + consts[leg] if math.isfinite(v) else math.nan


def gate_lines(layout):
    """[(x of the line, kind)] in passage order: three virtual gates, then the berth mouth (all normal +x)."""
    by = {g.name: g for g in layout.gates}
    xs = [float(by[n].midpoint_m[0]) for n in ("departure_1", "departure_2", "transit_exit", "berth_mouth")]
    for n in ("departure_1", "departure_2", "transit_exit", "berth_mouth"):
        nrm = np.asarray(by[n].through_m, dtype=np.float64)
        if abs(nrm[0] - 1.0) > 1.0e-9 or abs(nrm[1]) > 1.0e-9:
            raise RuntimeError("harbour route: gate %s is not along +x" % n)
    return xs


def segment_ranges(layout, vessel_approach_runup_m):
    """x ranges (lo, hi) of the four start segments (layout frame)."""
    p = layout.params
    fs, fl = float(p["field_start_x_m"]), float(p["field_length_m"])
    _, g2, ge, mouth = gate_lines(layout)
    run = float(vessel_approach_runup_m)
    return [(g2, fs), (fs + fl / 3.0, fs + 2.0 * fl / 3.0), (ge, mouth - run), (mouth - run, mouth)]


def _arc_range(route, lo, hi):
    """Arc lengths along ``route`` where its x first reaches lo and hi."""
    legs = np.hypot(*np.diff(route, axis=0).T)
    ends = np.concatenate(([0.0], np.cumsum(legs)))

    def at(x):
        for i in range(len(legs)):
            a, b = route[i, 0], route[i + 1, 0]
            if (a - x) * (b - x) <= 0.0 and a != b:
                return float(ends[i] + legs[i] * (x - a) / (b - a))
        raise RuntimeError("the harbour witness never reaches x = %.3f" % x)
    return at(lo), at(hi)


def draw_start(rng, layout, hull, built, segment, approach_runup_m, gate_approach_m):
    """(x, y, yaw, passed, R, tries) or None after ROUTE.TRIES draws; conditions: module docstring."""
    route = np.asarray(layout.witness.vertices_m, dtype=np.float64)
    lo, hi = segment_ranges(layout, approach_runup_m)[segment]
    if not hi > lo:
        return None
    a0, a1 = _arc_range(route, lo, hi)
    legs = np.diff(route, axis=0)
    lens = np.hypot(legs[:, 0], legs[:, 1])
    ends = np.cumsum(lens)
    centers = np.asarray(layout.centers, dtype=np.float64)
    radii = np.asarray(layout.radii, dtype=np.float64)
    b = layout.bounds_m
    reach = ROUTE.inner_radius(hull)
    passed = SEGMENT_PASSED[segment]
    lines = gate_lines(layout)
    tg = targets(layout)
    nxt = tg[passed]                               # the next target: exit gate midpoint or the berth point
    for k in range(1, ROUTE.TRIES + 1):
        s, jit, turn = rng.random(), rng.uniform(-1, 1), rng.uniform(-1, 1)
        s = a0 + s * (a1 - a0)
        i = min(int(np.searchsorted(ends, s)), len(lens) - 1)
        if lens[i] <= 0.0:
            continue
        d = legs[i] / lens[i]
        p = route[i] + d * (s - (ends[i] - lens[i]))
        q = p + ROUTE.JITTER_M * jit * np.array((-d[1], d[0]))
        if not lo <= q[0] <= hi:
            continue
        yaw = math.atan2(nxt[1] - q[1], nxt[0] - q[0]) + ROUTE.HEADING_RAD * turn
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        h = ROUTE.hull_at(hull, q[0], q[1], yaw)
        if not (b[0] < h[:, 0].min() and h[:, 0].max() < b[1] and b[2] < h[:, 1].min() and h[:, 1].max() < b[3]):
            continue
        if float((np.hypot(*(centers - q).T) - radii).min()) < ROUTE.CLEARANCE_M:
            continue
        if ROUTE.hull_clearance(h, centers, radii) < ROUTE.CLEARANCE_M or not ROUTE.segment_clear(p, q, centers, radii,
                                                                                                    reach):
            continue
        sides = [(h[:, 0] > x).all() for x in lines]
        before = [(h[:, 0] <= x).all() for x in lines]
        if sides != [j < passed for j in range(4)] or not all(sv or bv for sv, bv in zip(sides, before)):
            continue
        if passed < 3 and float(q[0]) > lines[passed] - float(gate_approach_m):
            continue                                # the next gate must still be able to arm
        r = remaining(built, q, passed)
        if not math.isfinite(r) or r <= 0.0:
            continue
        return float(q[0]), float(q[1]), yaw, passed, r, k
    return None


def hull_in_berth(vertices, pose, berth):
    """[n] bool (torch): every hull vertex inside the slip (berth [n, 8] oracle rows: x, y, heading, cos, sin, opening,
    back, half width; pose [n, 3] env-local x, y, yaw)."""
    import torch
    v = vertices.to(pose)
    c, s = torch.cos(pose[:, 2:3]), torch.sin(pose[:, 2:3])
    x = pose[:, 0:1] + c * v[:, 0] - s * v[:, 1] - berth[:, 0:1]
    y = pose[:, 1:2] + s * v[:, 0] + c * v[:, 1] - berth[:, 1:2]
    lx = berth[:, 3:4] * x + berth[:, 4:5] * y
    ly = -berth[:, 4:5] * x + berth[:, 3:4] * y
    return ((lx >= berth[:, 5:6]) & (lx <= berth[:, 6:7]) & (ly.abs() <= berth[:, 7:8])).all(-1)
