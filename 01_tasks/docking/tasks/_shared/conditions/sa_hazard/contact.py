"""Exact contact of a delivered SA hazard (commit 12, owner decision 2026-11-21, correction A; rule CONTACT_RULE).

ONE definition of collision (the same as the families' static-obstacle contract, e.g. hazard_nav
journal_hazard_nav.swept_polygon_clearance, path_hazard path_hazard_journal.swept_clearance and
journal_geometry_v2.swept_clearance): between two consecutive physics samples (1/120 s) the own ship moves LINEARLY
in x, y and along the SHORTEST ARC in yaw; the hull is the vessel's collision rectangle (the D7 footprint = the
registry collision polygon); the obstacle is a disc (the SA intruder moves on its constant-velocity line, held at
its stop time; the appearing cylinder is fixed). A collision is any instant of that interpolated motion at which the
signed hull-to-disc clearance is <= 0 (touching counts). Nothing else (no speed inflation, no guard band).

Decision procedure (this module): the families' certified lower bound "clearance at the midpoint minus the largest
rigid displacement of any hull point relative to the disc" (1-Lipschitz signed distance), evaluated in the frame
translating with the disc (relative displacement |d_own - d_disc|, exact for two linear motions; the triangle bound
|d_own| + |d_disc| when the intruder stops inside the sub-interval) plus the rotation term reach x |d_yaw|; where it
does not settle a sub-interval, a second-order bound (the disc centre in hull axes deviates from its chord by at
most K w^2 / 8; the box signed distance is convex, minimised along the chord: exact without rotation); refined by
adaptive bisection until the verdict is certain:
  * a sample point with clearance <= 0 -> contact (certain);
  * every sub-interval has a lower bound > 0 -> no contact (certain);
  * a sub-interval whose bound has shrunk below RESOLUTION_M (1e-9 m) while it still straddles zero -> counted as
    contact (a touch within 1 nm; stamped basis "within_resolution");
  * more than MAX_NODES evaluations -> counted as contact (fail closed; basis "node_budget").
The family contracts stop at bisection depth 0 (hazard_nav, harbour) or 2 (path_hazard): their verdict on a static
obstacle is the same definition decided with a coarser (conservative) bound; this module decides it to 1 nm.

The minimum gap over the interval is located to MIN_GAP_RESOLUTION_M (1 micrometre) whenever it can lower the
channel's running minimum; the stamped evidence (the two samples around the contact / closest approach, the
interpolated instant, the gap) lets a reader re-judge the verdict from the certificate alone (the validator does).

The stage-1c guard (dynamic/geometry.swept_interval_safe with a speed inflation, GUARD_RULE) is still evaluated on
every interval but only stamped: a latched guard without an exact contact is a "near miss within the guard".
Pure Python (math only).
"""
import math

from ..dynamic.geometry import point_clearance
from ..dynamic.kinematics import wrap

CONTACT_RULE = "sa_exact_swept_v1"
INTERPOLATION = "linear_xy_shortest_arc_yaw_between_physics_samples"
RESOLUTION_M = 1.0e-9
MIN_GAP_RESOLUTION_M = 1.0e-6
MAX_NODES = 20000
EARLIEST_FRACTION_TOL = 1.0e-9
GUARD_RULE = "swept_interval_guard_v1"
GUARD_TEXT = ("dynamic/geometry.swept_interval_safe (stage 1c): whole-interval rounded-box test with the disc radius "
              "inflated by 2 reach sin(|d_yaw|/2) + (U_top + intruder speed) x interval / 2 (appearing: U_top x "
              "interval / 2); 'False includes uncertainty'; stamped only (near miss within the guard), never a "
              "collision")
TEXT = ("collision = some instant of the own ship's motion between two consecutive physics samples (linear x, y; "
        "shortest-arc yaw) at which the hull rectangle and the obstacle disc (intruder on its line, cylinder fixed) "
        "have signed clearance <= 0; decided by adaptive bisection of the midpoint-minus-rigid-displacement lower "
        "bound (relative frame) to %.0e m; the families' static contract uses the same definition with a coarser "
        "bound" % RESOLUTION_M)


class _P:
    __slots__ = ("x", "y", "yaw")

    def __init__(self, x, y, yaw):
        self.x, self.y, self.yaw = x, y, yaw


class Segment:
    """One check interval [t0, t1] between two physics samples. pose0 / pose1 carry x, y, yaw (COM, env-local);
    centre(t) is the hazard centre at absolute time t (exact); stop_s (absolute) is where a moving hazard stops
    (None / inf: never inside)."""

    def __init__(self, footprint, t0, pose0, t1, pose1, centre, radius, stop_s=None):
        self.fp, self.reach = footprint, float(footprint.reach_m)
        self.t0, self.t1 = float(t0), float(t1)
        self.x0, self.y0, self.yaw0 = float(pose0.x), float(pose0.y), float(pose0.yaw)
        self.dx, self.dy = float(pose1.x) - self.x0, float(pose1.y) - self.y0
        self.dyaw = wrap(float(pose1.yaw) - self.yaw0)
        self.centre, self.radius = centre, float(radius)
        self.stop_s = None if stop_s is None or not math.isfinite(stop_s) else float(stop_s)
        self.evaluations = 0

    def time(self, f):
        return self.t0 + f * (self.t1 - self.t0)

    def own(self, f):
        return self.x0 + f * self.dx, self.y0 + f * self.dy, self.yaw0 + f * self.dyaw

    def hazard(self, f):
        return self.centre(self.time(f))

    def gap(self, f):
        self.evaluations += 1
        x, y, yaw = self.own(f)
        hx, hy = self.hazard(f)
        return point_clearance(hx, hy, _P(x, y, yaw), self.fp) - self.radius

    def bound(self, a, b):
        """Largest change of the clearance between the midpoint of [a, b] and any instant of [a, b]."""
        w = b - a
        ca, cb = self.hazard(a), self.hazard(b)
        cdx, cdy = cb[0] - ca[0], cb[1] - ca[1]
        if self.stop_s is not None and self.time(a) < self.stop_s < self.time(b):
            trans = math.hypot(self.dx * w, self.dy * w) + math.hypot(cdx, cdy)   # piecewise: triangle bound
        else:
            trans = math.hypot(self.dx * w - cdx, self.dy * w - cdy)              # both linear: relative motion
        return 0.5 * (trans + self.reach * abs(self.dyaw) * w)

    def stop_fraction(self):
        if self.stop_s is None or not (self.t0 < self.stop_s < self.t1):
            return None
        return (self.stop_s - self.t0) / (self.t1 - self.t0)

    def _rel(self, f):
        x, y, yaw = self.own(f)
        hx, hy = self.hazard(f)
        return hx - x, hy - y, yaw

    def _body(self, f):
        dx, dy, yaw = self._rel(f)
        c, s = math.cos(yaw), math.sin(yaw)
        return c * dx + s * dy, -s * dx + c * dy

    def chord_lower(self, a, b):
        """Second-order certified lower bound on [a, b] (no stop of the hazard strictly inside): the disc centre in
        hull axes, c(f) = R(-yaw(f)) D(f) with D = hazard - own (linear), deviates from its chord by at most
        E = K (b - a)^2 / 8, K = d_yaw^2 max|D| + 2 |d_yaw| |D'| (|c''| bound); the box signed distance is convex and
        1-Lipschitz, so min over [a, b] >= (minimum along the chord, golden section) - E. Exact when d_yaw = 0.
        Returns (lower, fraction of the chord minimum, E)."""
        w = b - a
        pa, pb = self._body(a), self._body(b)
        ra, rb = self._rel(a), self._rel(b)
        if w > 0.0:
            dD = math.hypot(rb[0] - ra[0], rb[1] - ra[1]) / w
            K = self.dyaw * self.dyaw * max(math.hypot(ra[0], ra[1]), math.hypot(rb[0], rb[1])) + \
                2.0 * abs(self.dyaw) * dD
            E = K * w * w / 8.0
        else:
            E = 0.0
        (cx, cy), (hx, hy) = self.fp.center, self.fp.half_extents
        ux, uy = pb[0] - pa[0], pb[1] - pa[1]
        self.evaluations += 2

        def h(s):
            qx = abs(pa[0] + s * ux - cx) - hx
            qy = abs(pa[1] + s * uy - cy) - hy
            return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0)

        lo_s, hi_s = 0.0, 1.0
        x1, x2 = hi_s - _INVPHI * (hi_s - lo_s), lo_s + _INVPHI * (hi_s - lo_s)
        f1, f2 = h(x1), h(x2)
        for _ in range(GOLDEN_ITERATIONS):
            if f1 <= f2:
                hi_s, x2, f2 = x2, x1, f1
                x1 = hi_s - _INVPHI * (hi_s - lo_s)
                f1 = h(x1)
            else:
                lo_s, x1, f1 = x1, x2, f2
                x2 = lo_s + _INVPHI * (hi_s - lo_s)
                f2 = h(x2)
        self.evaluations += GOLDEN_ITERATIONS + 2
        best_s, best = (x1, f1) if f1 <= f2 else (x2, f2)
        h0, h1 = h(0.0), h(1.0)
        slack = math.hypot(ux, uy) * (hi_s - lo_s)
        lower = min(best - slack, h0, h1) - self.radius - E
        return lower, a + best_s * w, E


_INVPHI = (math.sqrt(5.0) - 1.0) / 2.0
GOLDEN_ITERATIONS = 56          # bracket (0.618)^56 ~ 2e-12 of the chord


def refine(seg, g0, g1, target=math.inf, resolution=RESOLUTION_M, min_res=MIN_GAP_RESOLUTION_M,
           max_nodes=MAX_NODES):
    """Exact verdict and minimum of one interval. g0 / g1: the clearances at the two samples (already computed by the
    caller with the same formula). target: the channel's running minimum (sub-intervals that cannot lower it by more
    than min_res are not refined once the contact verdict is settled there). Per node: the cheap first-order bound
    (midpoint minus rigid displacement); if that does not settle the node, the second-order chord bound.
    Returns dict: contact (bool), basis ('certain' | 'within_resolution' | 'node_budget' | None), hi (smallest
    evaluated clearance), f_hi, lo (certified lower bound of the interval minimum), f_contact (an evaluated fraction
    with clearance <= 0, or None), nodes, unresolved."""
    hi, f_hi = (g0, 0.0) if g0 <= g1 else (g1, 1.0)
    f_contact = 0.0 if g0 <= 0.0 else (1.0 if g1 <= 0.0 else None)
    lo = math.inf
    unresolved = 0
    nodes = 0
    exhausted = False
    fs = seg.stop_fraction()
    stack = [(0.0, 1.0, -math.inf)] if fs is None else [(fs, 1.0, -math.inf), (0.0, fs, -math.inf)]
    while stack:
        a, b, parent_lower = stack.pop()
        if nodes >= max_nodes:
            exhausted = True
            lo = min([lo, parent_lower] + [s[2] for s in stack])
            break
        nodes += 1
        m = 0.5 * (a + b)
        gm = seg.gap(m)
        if gm < hi:
            hi, f_hi = gm, m
        if gm <= 0.0 and (f_contact is None or m < f_contact):
            f_contact = m
        lower = gm - seg.bound(a, b)
        if lower > 0.0 and lower > min(hi, target) - min_res:      # first order settles both questions
            lo = min(lo, lower)
            continue
        lower_c, fstar, E = seg.chord_lower(a, b)
        gs = seg.gap(fstar)
        if gs < hi:
            hi, f_hi = gs, fstar
        if gs <= 0.0 and (f_contact is None or fstar < f_contact):
            f_contact = fstar
        lower = max(lower, lower_c)
        if lower > 0.0 or hi <= 0.0:                    # the contact verdict is settled on [a, b]
            if lower > min(hi, target) - min_res or E <= 0.5 * min_res:
                lo = min(lo, lower)
                continue
        elif E <= resolution:                           # straddles zero within 1 nm: a touch
            lo = min(lo, lower)
            unresolved += 1
            continue
        stack.append((m, b, lower))
        stack.append((a, m, lower))
    lo = min(lo, hi)
    if hi <= 0.0:
        contact, basis = True, "certain"
    elif exhausted and lo <= 0.0:
        contact, basis = True, "node_budget"
    elif unresolved:
        contact, basis = True, "within_resolution"
    else:
        contact, basis = False, None
    return {"contact": contact, "basis": basis, "hi": hi, "f_hi": f_hi, "lo": lo, "f_contact": f_contact,
            "nodes": nodes, "unresolved": unresolved, "exhausted": exhausted}


def earliest_contact(seg, f_hint, resolution=RESOLUTION_M, tol=EARLIEST_FRACTION_TOL, max_nodes=MAX_NODES):
    """Smallest fraction in [0, f_hint] at which contact is possible (certified: no contact before it, to tol of the
    interval or the 1 nm resolution); f_hint is a fraction with clearance <= 0 (or the unresolved touch)."""
    fs = seg.stop_fraction()
    stack = [(0.0, float(f_hint))] if fs is None or fs >= f_hint else [(fs, float(f_hint)), (0.0, fs)]
    nodes = 0
    while stack and nodes < max_nodes:
        a, b = stack.pop()
        nodes += 1
        m = 0.5 * (a + b)
        gm = seg.gap(m)
        B = seg.bound(a, b)
        if gm - B > 0.0:
            continue
        if b - a <= tol or B <= resolution:
            return a
        lower_c, _, E = seg.chord_lower(a, b)
        if lower_c > 0.0:
            continue
        stack.append((m, b))
        stack.append((a, m))
    return 0.0 if stack else float(f_hint)


def sample(seg, f):
    """Stamp form of an instant of the interval (time, own x, y, yaw, hazard x, y, radius)."""
    x, y, yaw = seg.own(f)
    hx, hy = seg.hazard(f)
    return {"t_s": seg.time(f), "x": x, "y": y, "yaw": yaw, "hazard_x": hx, "hazard_y": hy,
            "radius_m": seg.radius}


def evidence(seg, f, gap, lower, kind, hazard_velocity, hazard_stop_s):
    """Per-interval evidence: the samples before / after (the two physics checks), the interpolated instant, the
    exact gap there and the certified lower bound of the interval minimum."""
    return {"kind": kind, "interpolation": INTERPOLATION, "before": sample(seg, 0.0), "after": sample(seg, 1.0),
            "fraction": f, "at": sample(seg, f), "gap_m": gap, "interval_lower_bound_m": lower,
            "hazard_velocity_xy": [float(hazard_velocity[0]), float(hazard_velocity[1])],
            "hazard_stop_t_s": hazard_stop_s}


def guard_inflation_m(footprint, angular_travel_rad, center_deviation_m):
    """The inflation swept_interval_safe adds to the disc radius (rotation bound + centre deviation; clearance 0)."""
    return 2.0 * float(footprint.reach_m) * math.sin(min(angular_travel_rad, math.pi) / 2.0) + center_deviation_m


def header_block():
    return {"rule": CONTACT_RULE, "text": TEXT, "interpolation": INTERPOLATION, "resolution_m": RESOLUTION_M,
            "min_gap_resolution_m": MIN_GAP_RESOLUTION_M, "max_nodes": MAX_NODES, "guard_rule": GUARD_RULE,
            "guard_text": GUARD_TEXT}


__all__ = ["CONTACT_RULE", "INTERPOLATION", "RESOLUTION_M", "MIN_GAP_RESOLUTION_M", "MAX_NODES", "GUARD_RULE",
           "Segment", "refine", "earliest_contact", "sample", "evidence", "guard_inflation_m", "header_block", "TEXT"]
