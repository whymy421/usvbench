"""The line the lead point runs on in the follow-the-point short test (FOPOINT). Pure numpy, no simulator; made from the tree's own lead line.
The tree's line (a11_relay.Scene.lead_line, kind axis) has a sharp corner at each turn. Here every corner is an arc and every piece is tangent
to the next:
  lane  on the outer gate's axis at the handover point -> arc IN_R -> circle of radius LAP_R -> arc OUT_R -> the inner gate's axis, straight from
        radius OUT_AT on, through the gate to the handover point. The circle's centre is moved a little (about a metre) so that it touches both arcs:
        the way in cuts towards the inner wall, the way out swings towards the outer wall; that is what leaves room for wide arcs.
  gate  formal start -> straight -> arc GATE_R -> the outer gate's axis -> handover point. The corner is moved out along
        the axis for that; where GATE_R does not fit the widest arc is taken (never below MIN_R, else refused).
Beside the line both give its narrow arcs: (from, to, side) in metres along the line, side +1 = the arc turns left.
After the handover point the line goes straight on for TAIL_M, only so that the lead point stays ahead of the boat; the way left counts to the
handover point."""
import math

import numpy as np

STEP_M, TAIL_M, MIN_R = 0.2, 4.0, 2.5
IN_R, OUT_R, LAP_R, OUT_AT = 4.0, 4.0, 13.2, 9.9            # metres; paper_check/geometry.out.txt
GATE_R, GATE_STRAIGHT_M, GATE_FAR_M, OUTER_FACE_M = 4.0, 1.0, 25.5, 18.6


def unit(a):
    return np.array((math.cos(a), math.sin(a)))


def arc(centre, start, angle):
    """Points of the arc about ``centre`` from ``start`` over ``angle`` (signed), without the start point."""
    d = start - centre
    r, a = float(np.hypot(*d)), math.atan2(d[1], d[0])
    k = max(1, int(math.ceil(abs(angle) * r / STEP_M)))
    t = a + angle * np.arange(1, k + 1) / k
    return centre + r * np.stack((np.cos(t), np.sin(t)), -1)


def lane(line, in_r=None, out_r=None, lap_r=None, out_at=None):
    """(rounded line of segment 2, its two narrow arcs) from the tree's own line (k, 2), without the tail."""
    in_r, out_r, lap_r, out_at = in_r or IN_R, out_r or OUT_R, lap_r or LAP_R, out_at or OUT_AT
    line = np.asarray(line, dtype=np.float64)
    a = np.unwrap(np.arctan2(line[1:-1, 1], line[1:-1, 0]))
    turn = 1.0 if a[-1] > a[0] else -1.0                                   # + = anticlockwise round the inner wall
    u0, u1 = line[0] / np.hypot(*line[0]), line[-1] / np.hypot(*line[-1])
    t0, t1 = turn * np.array((-u0[1], u0[0])), turn * np.array((-u1[1], u1[0]))        # the way round, at each gate
    p, q = line[0], out_at * u1
    c1, c2 = p + in_r * t0, q - out_r * t1
    r1, r2 = lap_r + in_r, lap_r - out_r                                   # the lap circle: outside c1's arc, round c2's arc
    gap = c2 - c1
    d = float(np.hypot(*gap))
    along = (d * d + r1 * r1 - r2 * r2) / (2.0 * d)
    high = r1 * r1 - along * along
    if high <= 0.0:
        raise ValueError("no lap circle touches both arcs")
    foot, side = c1 + gap * along / d, np.array((-gap[1], gap[0])) / d * math.sqrt(high)
    c = min((foot + side, foot - side), key=lambda v: float(np.hypot(*v)))
    k1, k2 = c + (c1 - c) * lap_r / r1, c + (c2 - c) * lap_r / r2           # where the arcs meet the lap circle

    def over(centre, frm, to, sense):
        f, t = frm - centre, to - centre
        return sense * (sense * math.atan2(f[0] * t[1] - f[1] * t[0], float(f @ t)) % (2.0 * math.pi))
    b1, b, b2 = over(c1, p, k1, -turn), over(c, k1, k2, turn), over(c2, k2, q, turn)
    parts = [p[None], arc(c1, p, b1), arc(c, k1, b), arc(c2, k2, b2), straight(q, line[-1])]
    s1, s2 = in_r * abs(b1), in_r * abs(b1) + lap_r * abs(b)
    return np.concatenate(parts), [(0.0, s1, -turn), (s2, s2 + out_r * abs(b2), turn)]


def straight(a, b):
    k = max(1, int(math.ceil(float(np.hypot(*(b - a))) / STEP_M)))
    return a + (b - a) * (np.arange(1, k + 1) / k)[:, None]


def gate(line, radius=None):
    """(rounded line of segment 1, its arc in a list, the arc's radius) from the tree's own three points: start, corner on the axis, handover point. The corner is moved
    out along the axis, no further than needed for an arc of GATE_R; where that is never reached, to the place with the widest arc."""
    s, corner, end = np.asarray(line, dtype=np.float64)
    want, out, best = radius or GATE_R, corner / np.hypot(*corner), None
    for far in np.arange(float(np.hypot(*corner)), GATE_FAR_M + 0.01, 0.1):
        at = far * out
        d1, d2 = at - s, end - at
        n1 = float(np.hypot(*d1))
        d1, d2 = d1 / n1, d2 / np.hypot(*d2)
        bend = math.atan2(d1[0] * d2[1] - d1[1] * d2[0], float(d1 @ d2))
        if abs(bend) < 1.0e-3:
            return np.concatenate((s[None], straight(s, at), straight(at, end))), [], math.inf
        tan = math.tan(abs(bend) / 2.0)
        r = min(want, min(n1, far - OUTER_FACE_M - GATE_STRAIGHT_M) / tan)     # straight again GATE_STRAIGHT_M before the outer wall's face
        if best is None or r > best[0] + 1.0e-9:
            best = (r, at, d1, d2, bend, tan)
        if r >= want:
            break
    r, at, d1, d2, bend, tan = best
    if r < MIN_R:
        raise ValueError("arc of %.2f m before the outer gate" % r)
    a, b = at - d1 * r * tan, at + d2 * r * tan
    centre = a + math.copysign(r, bend) * np.array((-d1[1], d1[0]))
    head = straight(s, a) if float(np.hypot(*(a - s))) > 1.0e-6 else np.zeros((0, 2))
    first = float(np.hypot(*(a - s)))
    return np.concatenate((s[None], head, arc(centre, a, bend), straight(b, end))), [(first, first + r * abs(bend), math.copysign(1.0, bend))], r

def with_tail(line):
    """(line + the straight piece behind its end, length up to its end)"""
    d = line[-1] - line[-2]
    n = float(np.hypot(*np.diff(line, axis=0).T).sum())
    return np.concatenate((line, straight(line[-1], line[-1] + TAIL_M * d / np.hypot(*d)))), n


def lengths(line):
    return np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))))


def bends(line):
    """(largest change of direction between two neighbours in degrees, smallest radius) of a line of short pieces."""
    d = np.diff(line, axis=0)
    n = np.hypot(*d.T)
    a = np.abs(np.arctan2(d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0], (d[:-1] * d[1:]).sum(1)))
    curved = a > 1.0e-6
    return float(np.degrees(a).max()), float((0.5 * (n[:-1] + n[1:]) / np.maximum(a, 1.0e-9))[curved].min()) if curved.any() else math.inf


def gaps(xy, yaw, hull, centres, radii):
    """Distance between the hull (its edges, not only its corners) and every pillar: [pose, pillar], negative inside a pillar's edge."""
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    v = np.stack((xy[:, :1] + c * hull[:, 0] - s * hull[:, 1], xy[:, 1:] + s * hull[:, 0] + c * hull[:, 1]), -1)      # pose, corner, 2
    a, b = v[:, :, None], np.roll(v, -1, axis=1)[:, :, None]                                                         # against pillar
    p = np.asarray(centres, dtype=np.float64)[None, None]
    e = b - a
    t = np.clip(((p - a) * e).sum(-1) / np.maximum((e * e).sum(-1), 1.0e-12), 0.0, 1.0)
    return np.hypot(*np.moveaxis(a + t[..., None] * e - p, -1, 0)).min(axis=1) - np.asarray(radii, dtype=np.float64)


def hull_clearance(xy, yaw, hull, centres, radii):
    """Smallest distance between the hull and any pillar, one number per pose (0 = touching or inside)."""
    return np.maximum(gaps(xy, yaw, hull, centres, radii).min(axis=1), 0.0)
