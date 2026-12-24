"""G39: two generic fixes of the journal MPPI stalls (release candidates on top of v2.6.1).

Diagnosis (G39 FINAL_REPORT): the journal MPPI cost charges the STRAIGHT-LINE distance to the target
(mppi_controller.MPPIController.rollout, route potential with G = 1) and sees obstacles only through a
memoryless ray map with a clearance margin. Two stationary points follow, both on the CPU replica and in
the v2.6 / v2.6.1 certificates:

  S1 "yaw to shorten" (BlueBoat docking). The dock point is closer to the back wall than the bow reach +
     clearance margin allows, so the position term keeps pressing forward against the margin barrier;
     turning the hull shortens its projection on the berth axis, and the per-rollout position gain of that
     ((H w_goal + w_terminal) x capsule half segment = 26.4 per unit (1 - cos psi)) exceeds the ungated
     heading cost (H w_dock_heading = 9.0). The hull settles at the yaw where its side reach meets the
     side-wall margin (closed form 0.50 rad, certificates 0.48 rad median), above the 15 degree tolerance.
  S2 "wall across the line" (forced crossing both vessels, WAM-V docking beside the slip, the scatter
     appearing cylinder that merges with a field cylinder into one barrier). Every rollout of the 1 s
     (BlueBoat) / 4.5 s (WAM-V) horizon that goes round the barrier ends farther from the target in
     straight-line distance than staying put, so the controller parks at the clearance margin until the
     deadline.

Fix F1 (S1): DOCK POSITION DEAD ZONE. On the berth leg (dock mode, mission berth leg) the position potential
     is relu(potential - f x tol) with tol = the success position tolerance (the radius the success
     predicate tests; eval_mppi passes it as goal_radius) and f = DOCK_DEADZONE_FRACTION = 0.5: position
     error the task does not score is not charged, keeping half the tolerance as a buffer. The heading term
     stays ungated (the module docstring's rim argument is about gating the HEADING term; this gates
     nothing, it only flattens the position term inside a disc that lies wholly inside the scored disc),
     the speed term is unchanged. Stationary-point check (closed form, no seed): the aligned stall points
     (BlueBoat x = -0.79 m, WAM-V x = -3.10 m from the dock point) lie inside the dead zones (1.25 m,
     5.60 m), so no position pressure reaches the back-wall margin and the yaw incentive disappears.

Fix F2 (S2): GEODESIC POTENTIAL. In goal and dock modes (G = 1) the straight-line distance in the stage and
     terminal potential is replaced by a geodesic cost-to-go on a local raster: the obstacles are the SAME
     ray evidence the journal memory planner uses (scripts/planner_memory.RayReturnMemory, rules M1/M2/S1/B/R
     unchanged: current + remembered returns, one disc of half a raster cell each), rasterised with
     classical_planner_pid.occupancy_grid_windowed at the variant's rungs (c2: the memory planner ladder;
     c3: collision capsule radius, B / 2 + 0.05 s) - the fattest that connects boat and target - and the
     cost-to-go is an 8-neighbour chamfer wavefront from the target (unit / sqrt 2 steps, metres).
     Information diet unchanged (the D5 estimate's position, rays, heading; no map, no truth). The obstacle
     COST of the rollout is unchanged (current-ray discs, margin, collision); only the potential changes.
     Cells inside the inflated map get a continuation of the field (second wavefront), so rollouts that
     graze the inflation are still guided; when no rung connects boat and target the env keeps the
     straight-line potential (the v2.6.1 behaviour) and the refresh is counted as a fallback.
     The field is rebuilt every planner_memory.REPLAN_EVERY_STEPS control steps (1 s, the planner's
     replan period), when the target moves by more than a cell, and after a reset; it reaches the
     rollout through MPPIController.set_potential (in-place copies into buffers the CUDA graph reads by
     address; GRAPH_TENSOR_INPUTS unchanged).

Variants (release candidates): "c1" = F1; "c2" = F1 + F2 with the raster inflated by the memory planner ladder
(C + 0.2 s, C, B / 2 + 0.05 s); "c3" = F1 + F2 with the raster inflated by (collision capsule radius,
B / 2 + 0.05 s); "base" = v2.6.1. F1 is inert outside the berth leg, so c2 / c3 differ from c1 in goal tasks only by
F2. The two raster rules are kept as separate candidates because neither dominated on the CPU replica. Nothing here was fitted
to an evaluation seed: f = 0.5 and the raster constants are declared rules; the CPU replica used only the
development keys (eval seed 42) of the v2.6 smoke and the v2.6.1 sweep.
"""
from __future__ import annotations

import math

import numpy as np

FIX_FORMAT = "usvbench-mppi-g39-fix-v1"
VARIANTS = ("base", "c1", "c2", "c3", "v3", "v3h", "v3c", "v3b", "v3k",
            "v3kn", "v3kr", "v3kd", "c3d", "v3kb2")   # v3h / v3c: diagnostic halves of v3 (heading / connect)
# B15 (controller 2026-11-29, after RESULT_B14_mppi_ph_stall_diag_20261129 and RESULT_mppi_v3kg_impl_20261129):
# "v3kb2" = v3kd whose heading term in GATES mode (path_hazard, path_following) has v3b's shape relu(|psi| - pi/2)
# (MPPIParams.gate_heading_shape "behind"): the reference stays the straight bearing to the active gate and the
# weights / fade stay v3kd's (w = U / r, gate = U pi / r of the vessel model, fade on the c3 potential dist + remaining
# route). Reason: under the position-only gates cost (c3) reversing beats going ahead exactly when the route is behind
# the beam (RESULT_mppi_v3_20261127 section 7), so only that is charged; a 30-40 deg detour round a pillar on the
# gate line costs nothing (c3 passes those pillars; every turnloss variant parked in front of them, B14). Every other
# mode (goal / dock / hold / mission) is v3kd bit for bit (fortress keeps turnloss + the geodesic guide).
GATE_SHAPE_OF = {"v3kb2": ("v3kd", "behind")}     # variant -> (the variant it is built on, gates-mode shape)
# MPPI docking fix (owner approval 2026-11-27, RESULT_wamv_mppi_docking_slow_20261127): "v3kd" = v3k and "c3d" = c3
# whose berth-leg speed weight w_dock_speed includes the terminal potential term (DOCK_SPEED_RULE_V2 below; the
# caller, mppi_controller.journal_mppi_params, passes the value). Everything else is the base variant's, bit for bit.
DOCK_SPEED_TERMINAL_OF = {"v3kd": "v3k", "c3d": "c3"}      # fixed variant -> the variant it is built on
# Version of the w_dock_speed closed form. Absent from the stamp of every other variant (their stamps unchanged), i.e.
# those run the v1 form w_goal (H - 1) dt / (2 v_tol) of the mppi_controller module docstring.
DOCK_SPEED_RULE_V2 = "usvbench-mppi-dock-speed-v2"
DOCK_SPEED_RULE_TEXT = ("w_dock_speed = dt * (w_goal * (H - 1) / 2 + w_terminal) / v_tol: v_tol is the break-even "
                        "speed inside the berth disc with the terminal potential counted (v1 omitted w_terminal)")
# A07 WAM-V fortress detour (diagnostic): "v3kn" = v3k WITHOUT the connected scan, i.e. the v3k heading term on
# the c3 raster (RESULT_mppi_wamv_fortress_detour_20261126). Isolates the connected scan from the heading term.
# "v3kr" = v3k whose heading term steers by the RESOLVED evidence only (MPPIParams.heading_reference "resolved";
# GeodesicGuide(resolved_reference=True) supplies the reference; resolution_radius_m below). Both DIAGNOSTIC only:
# on the development keys (seed 42, WAM-V fortress envs 0-11) the far-side detour occurred with c3 2 / 12, v3k
# 2 / 12, v3kn 1 / 6, v3kr 1 / 12 (+ 1 parked); it is decided by where the boat reaches the outer wall, not by the
# connected scan or the heading term as such.
# A07 v3b / v3k = v3 with another bow-error shape of the heading term (MPPIParams.heading_shape): v3's
# (pi/2)(1 - cos psi) pinned the bow to the chamfer-quantised reference direction and parked the boat against
# fortress walls (RESULT_mppi_v3_20261127). v3b: relu(|psi| - pi/2) (route behind the beam only); v3k:
# |psi| - sin|psi| (ground lost while turning at r). Same weights (U / r, U pi / r), same connected scan.
HEADING_SHAPE_OF = {"v3b": "behind", "v3k": "turnloss", "v3kn": "turnloss", "v3kr": "turnloss"}
HEADING_REFERENCE_OF = {"v3kr": "resolved"}
# The switch this release candidate ships (journal_mppi_params applies it to every journal MPPI run).
RELEASE_VARIANT = "c3"
# A07: "v3" = c3 + connected scan in the geodesic raster + the time-to-go heading term (MPPI v3). Selected
# per process by the environment variable below (default RELEASE_VARIANT); the certificate stamp records the
# variant that ran (journal_mppi_params stamp "g39_variant").
VARIANT_ENV = "USVBENCH_MPPI_VARIANT"


def selected_variant():
    import os
    value = os.environ.get(VARIANT_ENV, "").strip() or RELEASE_VARIANT
    if value not in VARIANTS:
        raise ValueError("%s=%r is not one of %s" % (VARIANT_ENV, value, ", ".join(VARIANTS)))
    return value
DOCK_DEADZONE_FRACTION = 0.5
GRID_CELLS = 160                     # raster side (cells); BlueBoat 0.25 m -> 40 m, WAM-V 1.12 m -> 179 m
WAVEFRONT_CHECK_EVERY = 8            # convergence test period of the wavefront (iterations)
# Step-cost multiplier inside the inflated map for the continuation wavefront: a path THROUGH an obstacle
# must never undercut the way round it (G39 replica, scatter: with multiplier 1 the near face of a cylinder
# took its value from the far side and the field pointed into the cylinder; 17 parked keys). With 10 the
# continuation inside the inflation is ~ (nearest free value + 10 x depth): it slopes out of the obstacle.
CONTINUATION_STEP_FACTOR = 10.0
RULE_TEXT = {
    "dock_deadzone": "berth-leg potential relu(P - f * tol), f = %.2f, tol = success position tolerance" % DOCK_DEADZONE_FRACTION,
    "geodesic": ("goal/dock potential = 8-neighbour chamfer cost-to-go from the target on a %d x %d raster of "
                 "planner_memory cells (0.25 m x s) centred between boat and target; obstacles = current + "
                 "remembered ray returns (planner_memory M1/M2/S1/B/R), inflation = the variant field rule "
                 "(fattest connecting rung); continuation inside the inflation at 10x step cost; straight line when no rung "
                 "connects; refresh every planner_memory.REPLAN_EVERY_STEPS steps, on target move > 1 cell, "
                 "after reset" % (GRID_CELLS, GRID_CELLS)),
}


def variant_flags(variant):
    if variant not in VARIANTS:
        raise ValueError("unknown G39 variant %r (one of %s)" % (variant, ", ".join(VARIANTS)))
    if variant in GATE_SHAPE_OF:            # B15 v3kb2: v3kd's flags + one key (absent elsewhere)
        built_on, shape = GATE_SHAPE_OF[variant]
        return dict(variant_flags(built_on), gate_heading_shape=shape)
    if variant in DOCK_SPEED_TERMINAL_OF:   # docking fix: the base variant's flags + one key (absent elsewhere)
        return dict(variant_flags(DOCK_SPEED_TERMINAL_OF[variant]), dock_speed_terminal=True)
    # c1 = F1; c2 = F1 + F2 with the planner-ladder raster; c3 = F1 + F2 with the capsule raster. F1 acts on the
    # berth leg only (bit-identical goal-mode cost), so pairing F2 with F1 loses no information in goal tasks.
    v3_family = ("v3", "v3h", "v3c", "v3b", "v3k", "v3kn", "v3kr")
    flags = {"dock_deadzone": variant in ("c1", "c2", "c3") + v3_family,
             "geodesic": variant in ("c2", "c3") + v3_family,
             "field_rule": {"c2": "planner_ladder", "c3": "capsule", "v3": "capsule", "v3h": "capsule",
                            "v3c": "capsule", "v3b": "capsule", "v3k": "capsule", "v3kn": "capsule",
                            "v3kr": "capsule"}.get(variant)}
    if variant in v3_family:            # A07: absent keys for the older variants (their dicts unchanged)
        flags.update(connect_scan=variant in ("v3", "v3c", "v3b", "v3k", "v3kr"),
                     heading=variant in ("v3", "v3h", "v3b", "v3k", "v3kn", "v3kr"))
    if variant in HEADING_SHAPE_OF:     # A07 v3b / v3k: key absent for every other variant (their dicts unchanged)
        flags["heading_shape"] = HEADING_SHAPE_OF[variant]
    if variant in HEADING_REFERENCE_OF:   # A07 v3kr: key absent for every other variant
        flags["heading_reference"] = HEADING_REFERENCE_OF[variant]
    return flags


FIELD_RULES = ("planner_ladder", "capsule")
FIELD_RULE_TEXT = {
    "planner_ladder": "planner_memory.memory_ladder (C + 0.2 s, C, B / 2 + 0.05 s), fattest connecting rung",
    "capsule": "(collision capsule radius, B / 2 + 0.05 s), fattest connecting rung",
}


def variant_uses_geodesic(variant):
    return variant_flags(variant)["geodesic"]


def params_for_variant(params, variant, heading_terms=None, dock_speed_terms=None):
    """MPPIParams with the variant's switches set (everything else unchanged).

    v3 also sets the heading-term weights; the caller passes them (mppi_controller.mppi_v3_heading_terms of
    the vessel's own model) as ``heading_terms``. v3kd / c3d also set w_dock_speed; the caller passes it
    (mppi_controller.dock_speed_terms of the scaled parameters, rule DOCK_SPEED_RULE_V2) as ``dock_speed_terms``."""
    from dataclasses import replace
    flags = variant_flags(variant)
    if flags.get("dock_speed_terminal"):
        if dock_speed_terms is None:
            raise ValueError("variant %r needs the w_dock_speed of rule %s" % (variant, DOCK_SPEED_RULE_V2))
        if dock_speed_terms.get("rule") != DOCK_SPEED_RULE_V2:
            raise ValueError("variant %r: dock_speed_terms of rule %r, not %s"
                             % (variant, dock_speed_terms.get("rule"), DOCK_SPEED_RULE_V2))
        params = replace(params, w_dock_speed=float(dock_speed_terms["w_dock_speed"]))
    out = replace(params, dock_deadzone_fraction=DOCK_DEADZONE_FRACTION if flags["dock_deadzone"] else 0.0,
                  geodesic_potential=bool(flags["geodesic"]))
    if flags.get("heading"):
        if heading_terms is None:
            raise ValueError("variant %r needs the vessel's heading-term weights" % (variant,))
        out = replace(out, w_heading_m_per_rad=float(heading_terms["w_heading_m_per_rad"]),
                      heading_gate_m=float(heading_terms["heading_gate_m"]))
    if flags.get("heading_shape"):
        out = replace(out, heading_shape=flags["heading_shape"])
    if flags.get("heading_reference"):
        out = replace(out, heading_reference=flags["heading_reference"])
    if flags.get("gate_heading_shape"):   # B15 v3kb2
        out = replace(out, gate_heading_shape=flags["gate_heading_shape"])
    out.validate()
    return out


# ------------------------------------------------------------------ wavefront --
_NEIGHBOURS = ((0, 1, 1.0), (0, -1, 1.0), (1, 0, 1.0), (-1, 0, 1.0),
               (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)))


def wavefront(passable, seeds, *, max_iterations=None, step_factor=None):
    """Chamfer cost-to-go (cells) of [B, n, n] grids: passable bool, seeds float (inf except seed values).

    Value iteration d <- min(d, d[neighbour] + w * f) on passable cells (seed cells keep their seed if lower);
    f = step_factor (a [B, n, n] multiplier of the cell being entered, default 1).
    stops when an iteration changes nothing (tested every WAVEFRONT_CHECK_EVERY iterations).
    """
    import torch
    import torch.nn.functional as F
    d = seeds.clone()
    b, n, m = d.shape
    inf = torch.tensor(float("inf"), dtype=d.dtype, device=d.device)
    limit = int(max_iterations if max_iterations is not None else 4 * (n + m))
    for it in range(limit):
        pad = F.pad(d, (1, 1, 1, 1), value=float("inf"))
        best = d
        for dy, dx, w in _NEIGHBOURS:
            step = w if step_factor is None else w * step_factor
            best = torch.minimum(best, pad[:, 1 + dy:1 + dy + n, 1 + dx:1 + dx + m] + step)
        best = torch.where(passable, best, torch.where(torch.isfinite(seeds), seeds, inf))
        best = torch.minimum(best, seeds)
        if (it + 1) % WAVEFRONT_CHECK_EVERY == 0 and bool(torch.equal(best, d)):
            d = best
            break
        d = best
    return d


def _nearest_free(occupied, index, max_ring):
    """Closest free cell to index (row, col) within a square ring search (classical_planner_pid rule)."""
    if not occupied[index]:
        return index
    height, width = occupied.shape
    best, best_d2 = None, math.inf
    for ring in range(1, max_ring + 1):
        for dr in range(-ring, ring + 1):
            for dc in range(-ring, ring + 1):
                if max(abs(dr), abs(dc)) != ring:
                    continue
                r, c = index[0] + dr, index[1] + dc
                if 0 <= r < height and 0 <= c < width and not occupied[r, c]:
                    d2 = dr * dr + dc * dc
                    if d2 < best_d2:
                        best, best_d2 = (r, c), d2
        if best is not None:
            return best
    return None


# A07 (MPPI v3) scan breakpoint rule: adjacent returns i, i+1 (both hits) are one surface when the range jump
# |r_i - r_i+1| <= min(r) * dtheta / tan(lambda), i.e. the surface between them meets the line of sight at
# >= lambda. Declared, not fitted: lambda = 30 deg. A real opening shows as a range jump (a ray passes through)
# once the boat is close enough for the opening to span a ray; until then it is treated as closed (pessimistic
# far away) instead of open (the c3 raster opened channels through continuous walls beyond ~9.5 m BlueBoat /
# ~28 m WAM-V with 36 rays; RESULT_mppi_v3).
SCAN_BREAK_INCIDENCE_DEG = 30.0


def connected_scan_points(points, ranges, hit, spacing):
    """Extra disc centres every <= ``spacing`` metres on the segments joining adjacent same-surface hits.

    points [C, 2] world ray end points, ranges [C], hit [C] bool; rays are equally spaced over 360 deg and
    adjacent cyclically (ray C-1 next to ray 0). Returns [P, 2] (P may be 0)."""
    count = len(ranges)
    if count < 2 or spacing <= 0.0:
        return np.zeros((0, 2))
    dtheta = 2.0 * math.pi / count
    slope = dtheta / math.tan(math.radians(SCAN_BREAK_INCIDENCE_DEG))
    out = []
    for k in range(count):
        j = (k + 1) % count
        if not (hit[k] and hit[j]):
            continue
        if abs(ranges[k] - ranges[j]) > min(ranges[k], ranges[j]) * slope:
            continue
        a, b = points[k], points[j]
        length = float(np.hypot(*(b - a)))
        steps = int(math.ceil(length / spacing))
        if steps < 2:
            continue
        f = np.arange(1, steps)[:, None] / steps
        out.append(a[None, :] + f * (b - a)[None, :])
    return np.vstack(out) if out else np.zeros((0, 2))


class GeodesicGuide:
    """Per-env ray memory + geodesic cost-to-go raster for MPPIController.set_potential (fix F2)."""

    COUNTERS = ("refreshes", "fallbacks", "snapped_targets", "snapped_starts")

    def __init__(self, num_envs, *, vessel, ray_max_range_m, device="cpu", grid_cells=GRID_CELLS,
                 field_rule="capsule", connect_scan=False, resolved_reference=False):
        import planner_memory as pm
        # A07 v3kr: also compute the heading-term reference from the RESOLVED evidence (resolution_radius_m);
        # False = nothing extra is computed or copied (every older variant bit for bit).
        self.resolved_reference = bool(resolved_reference)
        # A07 (MPPI v3): join adjacent CURRENT ray returns that lie on one surface (scan breakpoint rule,
        # SCAN_BREAK_INCIDENCE_DEG) so a wall far away is not rasterised as a row of separate discs with
        # free channels between them. False = the c3 raster, bit for bit.
        self.connect_scan = bool(connect_scan)
        terms = pm.vessel_terms(vessel)
        self.num_envs = int(num_envs)
        self.vessel = str(vessel)
        self.scale = float(terms["length_scale"])
        self.cell = pm.PLAN_CELL_REF_M * self.scale
        self.refresh_every = int(pm.REPLAN_EVERY_STEPS)
        self.ray_max_range_m = float(ray_max_range_m)
        self.memory = pm.RayReturnMemory(self.num_envs, plan_cell_m=self.cell, replan_every=self.refresh_every,
                                         length_scale=self.scale, ray_max_range_m=self.ray_max_range_m,
                                         reference_speed_mps=terms["reference_speed_mps"],
                                         control_dt_s=terms["control_dt_s"])
        # Field inflation (G39 iteration 3): the vessel's collision CAPSULE radius - the footprint MPPI itself
        # scores (VesselDynamicsV2.hull_clearance) - then the planner ladder's narrow rung (B / 2 + 0.05 s).
        # The field must not be narrower than what MPPI may legally traverse: with the memory planner's fattest
        # rung (circumscribed radius + 0.2 s) the BlueBoat slip left a 0.3 m wide free band and one replica
        # key parked at the mouth. Clearance itself stays the job of MPPI's margin / collision terms.
        # G39 keeps both rules as separate release candidates (c2 planner ladder, c3 capsule): on the CPU replica
        # the planner ladder was better in scatter, the capsule better in the slips (FINAL_REPORT section 4).
        if field_rule not in FIELD_RULES:
            raise ValueError("unknown field rule %r" % (field_rule,))
        self.field_rule = field_rule
        if field_rule == "planner_ladder":
            self.ladder = tuple(pm.memory_ladder(pm.ladder_terms(vessel)))
        else:
            from mppi_controller import vessel_params_v2
            terms_l = pm.ladder_terms(vessel)
            rungs = (float(vessel_params_v2(vessel)["capsule_radius_m"]),
                     terms_l["half_beam_m"] + terms_l["narrow_margin_lengths"] * terms_l["length_scale"])
            self.ladder = tuple(sorted({round(r, 12) for r in rungs if r > 0.0}, reverse=True))
        self.snap_m = pm.SNAP_START_REF_M * self.scale
        self.n = int(grid_cells)
        self.device = device
        self.field = np.zeros((self.num_envs, self.n, self.n), dtype=np.float32)
        self.origin = np.zeros((self.num_envs, 2), dtype=np.float32)
        self.valid = np.zeros(self.num_envs, dtype=bool)
        self.age = np.full(self.num_envs, 1 << 30, dtype=np.int64)
        self.target = np.full((self.num_envs, 2), np.nan)
        self.counts = {k: 0 for k in self.COUNTERS}
        self.rung_hist = [0] * len(self.ladder)
        self._dirty = True
        if self.resolved_reference:
            self.heading_ref = np.zeros((self.num_envs, 2), dtype=np.float32)
            self.heading_ref_valid = np.zeros(self.num_envs, dtype=bool)
            self.reference_counts = {"refreshes": 0, "bearing_no_evidence": 0, "resolved_field": 0,
                                     "bearing_flat": 0, "invalid": 0}

    def resolution_radius_m(self, rung, ray_count):
        """A07 v3kr: the range within which two returns of one continuous surface seen by adjacent rays
        (spacing 2 R sin(pi / rays)) overlap on this raster, i.e. leave no free cell between their inflated discs
        (2 (disc radius + rung) + one cell): R = (2 (disc + rung) + cell) / (2 sin(pi / rays)). Beyond it a
        continuous wall can show false channels (c3 raster) and a real opening need not be told apart from them.
        Derived from the raster's own constants; nothing fitted. (BlueBoat capsule rung 9.5 m, WAM-V 29.7 m.)"""
        return (2.0 * (float(self.memory.disc_radius) + float(rung)) + self.cell) / (
            2.0 * math.sin(math.pi / float(ray_count)))

    def _resolved_reference(self, i, pos, tg, centers, radii, rung, ray_count, xs, ys, ox, oy):
        """A07 v3kr: unit descent direction at the boat of the cost-to-go raster holding only the evidence
        within resolution_radius_m (same rung, same two-phase wavefront as the guide field); the bearing to the
        target when no evidence lies within that radius. Returns (direction [2], valid)."""
        import torch
        from classical_planner_pid import occupancy_grid_windowed
        n, cell = self.n, self.cell
        to_target = tg[i] - pos[i]
        if len(centers):
            near = np.hypot(centers[:, 0] - pos[i][0], centers[:, 1] - pos[i][1]) <= self.resolution_radius_m(
                rung, ray_count)
        else:
            near = np.zeros(0, dtype=bool)
        if not near.any():
            norm = float(np.hypot(*to_target))
            self.reference_counts["bearing_no_evidence"] += 1
            return (to_target / norm, True) if norm > 0.0 else (np.zeros(2), False)

        def index(p):
            return (int(np.clip(round((p[1] - oy) / cell), 0, n - 1)), int(np.clip(round((p[0] - ox) / cell), 0, n - 1)))
        occ = occupancy_grid_windowed(centers[near], radii[near], xs, ys, rung)
        ring = int(math.ceil(self.snap_m / cell))
        t_idx = _nearest_free(occ, index(tg[i]), ring)
        s_idx = _nearest_free(occ, index(pos[i]), ring)
        if t_idx is None or s_idx is None:
            self.reference_counts["invalid"] += 1
            return np.zeros(2), False
        passable = torch.as_tensor(~occ, device=self.device)[None]
        seeds = torch.full(passable.shape, float("inf"), dtype=torch.float32, device=self.device)
        seeds[0, t_idx[0], t_idx[1]] = 0.0
        d1 = wavefront(passable, seeds)
        if not bool(torch.isfinite(d1[0, s_idx[0], s_idx[1]])):
            self.reference_counts["invalid"] += 1
            return np.zeros(2), False
        unreached = ~torch.isfinite(d1)
        d2 = wavefront(unreached, d1, step_factor=torch.where(
            unreached, torch.full_like(d1, CONTINUATION_STEP_FACTOR), torch.ones_like(d1)),
            max_iterations=int(4 * n * CONTINUATION_STEP_FACTOR))
        field = (d2[0] * cell).cpu().numpy().astype(np.float64)

        def bilinear(p):
            gx = min(max((p[0] - ox) / cell, 0.0), n - 1.0)
            gy = min(max((p[1] - oy) / cell, 0.0), n - 1.0)
            x0, y0 = min(math.floor(gx), n - 2), min(math.floor(gy), n - 2)
            fx, fy = gx - x0, gy - y0
            return (field[y0, x0] * (1 - fx) * (1 - fy) + field[y0, x0 + 1] * fx * (1 - fy)
                    + field[y0 + 1, x0] * (1 - fx) * fy + field[y0 + 1, x0 + 1] * fx * fy)
        p = pos[i]
        grad = np.array((bilinear(p + (cell, 0.0)) - bilinear(p - (cell, 0.0)),
                         bilinear(p + (0.0, cell)) - bilinear(p - (0.0, cell))))
        norm = float(np.hypot(*grad))
        if not (math.isfinite(norm) and norm > 0.0):
            norm_t = float(np.hypot(*to_target))
            self.reference_counts["bearing_flat"] += 1
            return (to_target / norm_t, True) if norm_t > 0.0 else (np.zeros(2), False)
        self.reference_counts["resolved_field"] += 1
        return -grad / norm, True

    # ------------------------------------------------------------ episode --
    def reset(self, done):
        ids = [int(i) for i in np.nonzero(np.asarray(done, dtype=bool).reshape(-1))[0]]
        if ids:
            self.memory.reset(ids)
            self.valid[ids] = False
            self.age[ids] = 1 << 30
            self.target[ids] = np.nan
            self._dirty = True

    # ------------------------------------------------------------- update --
    def observe(self, position_world, yaw, rays, target_world):
        """One control step: memory update for every env, raster refresh for the envs that are due."""
        pos = _np(position_world).astype(np.float64).reshape(self.num_envs, 2)
        yw = _np(yaw).astype(np.float64).reshape(self.num_envs)
        rg = _np(rays).astype(np.float64).reshape(self.num_envs, -1)
        tg = _np(target_world).astype(np.float64).reshape(self.num_envs, 2)
        for i in range(self.num_envs):
            self.memory.update(i, pos[i], yw[i], rg[i], self.ray_max_range_m)
        self.age += 1
        moved = ~np.isfinite(self.target).all(axis=1) | (np.linalg.norm(np.nan_to_num(self.target) - tg, axis=1) > self.cell)
        due = np.nonzero((self.age >= self.refresh_every) | moved)[0]
        if len(due):
            self._refresh([int(i) for i in due], pos, yw, rg, tg)

    def _obstacles(self, i, pos, yw, rg):
        count = rg.shape[1]
        ang = yw[i] + np.arange(count) * (2.0 * math.pi / count)
        r = np.clip(rg[i], 0.0, self.ray_max_range_m)
        hit = r < self.ray_max_range_m * (1.0 - 1.0e-6)
        points = pos[i][None, :] + (r[:, None] * np.stack((np.cos(ang), np.sin(ang)), -1))
        current = points[hit]
        if self.connect_scan:
            current = np.vstack((current.reshape(-1, 2), connected_scan_points(points, r, hit, self.memory.disc_radius)))
        remembered, remembered_r = self.memory.discs(i)
        centers = np.vstack((current.reshape(-1, 2), np.asarray(remembered, dtype=np.float64).reshape(-1, 2)))
        radii = np.concatenate((np.full(len(current), self.memory.disc_radius), np.asarray(remembered_r, dtype=np.float64)))
        return centers, radii

    def _refresh(self, ids, pos, yw, rg, tg):
        import torch
        from classical_planner_pid import occupancy_grid_windowed
        n, cell = self.n, self.cell
        jobs = []                          # (env, rung index, passable, start idx, target idx)
        geometry = {}
        evidence = {}                      # A07 v3kr only
        for i in ids:
            mid = 0.5 * (pos[i] + tg[i])
            ox = math.floor(mid[0] / cell) * cell - 0.5 * (n - 1) * cell
            oy = math.floor(mid[1] / cell) * cell - 0.5 * (n - 1) * cell
            xs = ox + cell * np.arange(n)
            ys = oy + cell * np.arange(n)
            centers, radii = self._obstacles(i, pos, yw, rg)

            def index(p):
                return (int(np.clip(round((p[1] - oy) / cell), 0, n - 1)), int(np.clip(round((p[0] - ox) / cell), 0, n - 1)))
            geometry[i] = (ox, oy)
            if self.resolved_reference:
                evidence[i] = (centers, radii, xs, ys)
            ring = int(math.ceil(self.snap_m / cell))
            for k, rung in enumerate(self.ladder):
                occ = occupancy_grid_windowed(centers, radii, xs, ys, rung) if len(centers) else np.zeros((n, n), bool)
                t_idx = _nearest_free(occ, index(tg[i]), ring)
                s_idx = _nearest_free(occ, index(pos[i]), ring)
                if t_idx is None or s_idx is None:
                    continue
                jobs.append((i, k, ~occ, s_idx, t_idx, t_idx != index(tg[i]), s_idx != index(pos[i])))
        chosen = {}
        if jobs:
            passable = torch.as_tensor(np.stack([j[2] for j in jobs]), device=self.device)
            seeds = torch.full(passable.shape, float("inf"), dtype=torch.float32, device=self.device)
            for b, j in enumerate(jobs):
                seeds[b, j[4][0], j[4][1]] = 0.0
            d1 = wavefront(passable, seeds)
            reach = [bool(torch.isfinite(d1[b, j[3][0], j[3][1]])) for b, j in enumerate(jobs)]
            for b, j in enumerate(jobs):
                if reach[b] and j[0] not in chosen:
                    chosen[j[0]] = b
            if chosen:
                sel = sorted(chosen.items())
                # continuation: reached cells keep their phase-1 value (they are not passable for the
                # second wavefront, so nothing can shortcut through the inflation); the cells phase 1
                # did not reach (inflated obstacles, enclosed pockets) are filled from their neighbours.
                seeds2 = torch.stack([d1[b] for _, b in sel])
                unreached = ~torch.isfinite(seeds2)
                d2 = wavefront(unreached, seeds2, step_factor=torch.where(
                    unreached, torch.full_like(seeds2, CONTINUATION_STEP_FACTOR), torch.ones_like(seeds2)),
                    max_iterations=int(4 * n * CONTINUATION_STEP_FACTOR))
                for (i, b), field in zip(sel, d2):
                    self.field[i] = (field * cell).cpu().numpy().astype(np.float32)
                    self.origin[i] = geometry[i]
                    self.valid[i] = True
                    self.rung_hist[jobs[b][1]] += 1
                    self.counts["snapped_targets"] += int(jobs[b][5])
                    self.counts["snapped_starts"] += int(jobs[b][6])
        for i in ids:
            self.counts["refreshes"] += 1
            if i not in chosen:
                self.valid[i] = False
                self.counts["fallbacks"] += 1
            self.age[i] = 0
            self.target[i] = tg[i]
        if self.resolved_reference:        # A07 v3kr: the heading reference from the resolved evidence
            for i in ids:
                self.reference_counts["refreshes"] += 1
                if i not in chosen:
                    self.heading_ref_valid[i] = False
                    self.reference_counts["invalid"] += 1
                    continue
                centers, radii, xs, ys = evidence[i]
                direction, ok = self._resolved_reference(i, pos, tg, centers, radii, self.ladder[jobs[chosen[i]][1]],
                                                         rg.shape[1], xs, ys, *geometry[i])
                self.heading_ref[i] = direction
                self.heading_ref_valid[i] = bool(ok)
        self._dirty = True

    # -------------------------------------------------------------- output --
    def apply(self, controller):
        """Copy the rasters into the controller's potential buffers (in place; graph-safe)."""
        if not self._dirty:
            return
        import torch
        c = getattr(controller, "controller", controller)       # CudaGraphMPPI wraps the controller
        c.set_potential(torch.as_tensor(self.field.reshape(self.num_envs, -1)),
                        torch.as_tensor(self.origin), torch.full((self.num_envs,), float(self.cell)),
                        torch.as_tensor(self.valid))
        if self.resolved_reference:        # A07 v3kr
            c.set_heading_reference(torch.as_tensor(self.heading_ref), torch.as_tensor(self.heading_ref_valid))
        self._dirty = False

    def stamp(self):
        import planner_memory as pm
        return {"format": FIX_FORMAT, "rule": RULE_TEXT["geodesic"], "field_rule": self.field_rule,
                "field_rule_text": FIELD_RULE_TEXT[self.field_rule], "grid_cells": self.n, "cell_m": self.cell,
                "ladder_m": list(self.ladder), "refresh_every_steps": self.refresh_every, "snap_m": self.snap_m,
                "memory_version": pm.MEMORY_VERSION, "memory_constants": dict(self.memory.constants)}

    def telemetry(self):
        out = {"counts": dict(self.counts), "rung_histogram": list(self.rung_hist),
               "memory": {"counts": dict(self.memory.counts), "peak_entries": int(self.memory.peak_entries)}}
        if self.resolved_reference:        # A07 v3kr only (older telemetry dicts unchanged)
            out["heading_reference"] = dict(self.reference_counts)
        return out


def _np(value):
    try:
        import torch
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(value)


__all__ = ["FIX_FORMAT", "VARIANTS", "DOCK_SPEED_TERMINAL_OF", "DOCK_SPEED_RULE_V2", "DOCK_SPEED_RULE_TEXT",
           "GATE_SHAPE_OF",
           "DOCK_DEADZONE_FRACTION", "GRID_CELLS", "RULE_TEXT", "variant_flags",
           "variant_uses_geodesic", "params_for_variant", "wavefront", "GeodesicGuide"]
