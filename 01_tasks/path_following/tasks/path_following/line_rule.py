"""Path-following LINE RULE (owner Shi Jin 2026-12-07): success also needs >= 90 % of the travelled distance within 2 m
of the line. One torch float64 tracker used by the referee twin (journal_path_following.OrderedPathTensorOracle.line),
by the training reward / observation (a11_path_following rw_line / obs_line) and, with n = 1, by the offline rejudge of
recorded PID / MPPI traces (judge_track), so every controller is judged by the same code.

Selected per run by the environment variable USVBENCH_PATH_LINE_RULE ("" / "off" = the released rule, bit-identical;
"line90_2m" = this rule). Tolerance by VESSEL only, never by a training switch, so training, exam and offline rejudge
read the same number (tolerance_m): BlueBoat 2 m; WAM-V 2 m x its length scale 4.478 = 8.96 m (WAM-V conversion
2026-12-21); any other vessel is refused. The share (90 % by distance) is the same on both.

Geometry. The segment is LOCKED by the referee's gate order (segment k ends at gate k = the referee's next gate), never
the nearest one. A point is compared with that FINITE segment: s = arc of the clamped projection, e = distance to it.
One control tick moves the COM straight p0 -> p1. When the referee counts a gate on the tick, the move is split at its
first point inside the gate circle: the first part belongs to the old segment, the rest to the next one (nothing after
the last gate), whose farthest arc starts at that point's projection, so the metres skipped at a corner are never paid.
  * distance: the length of every part; the share of it with e > tol (linear e along the part) is off-line distance;
  * off-line time: the same split of the tick;
  * new metres: only the arc beyond the segment's farthest arc so far; the farthest arc also grows off the line (a metre
    passed off the line is never paid later). Weight (1 - e / tol)+, mean over the new stretch.
e and s are taken as linear inside one tick part (a tick moves centimetres; the clamped ends are not split further).
Training only (A11 v18, rw_line numbers back_* / start_off; nothing here changes a judged run): tick_back / tick_away =
metres this tick got closer to / farther from the 2 m band outside it (x = min(e - tol, BACK)+, per tick part); a row
set to wait after its reset (an off-line training start) counts no distance until its first point inside the band.
Judgement at the last gate: ok = on-line distance / distance >= share (exactly 90 % passes).
"""
from __future__ import annotations

import os

import torch

RULE = "line90_2m"
TOL_M = 2.0
SHARE = 0.9
EPS = 1.0e-9
VESSELS = ("blueboat",)                     # tolerance TOL_M as it is
SCALED_VESSELS = ("wamv_vrx_v2",)           # tolerance TOL_M x the vessel's length scale
F64 = torch.float64


def selected():
    """The line rule of this run: None (released rule) or RULE."""
    value = os.environ.get("USVBENCH_PATH_LINE_RULE", "").strip()
    if value in ("", "off"):
        return None
    if value != RULE:
        raise ValueError("USVBENCH_PATH_LINE_RULE must be 'off' or %r, got %r" % (RULE, value))
    return value


def check_vessel(vehicle):
    if not str(vehicle).lower().startswith(VESSELS + SCALED_VESSELS):
        raise ValueError("the line rule %s has a tolerance for the BlueBoat and the WAM-V (wamv_vrx_v2*) only; got %r"
                         % (RULE, vehicle))


def tolerance_m(vehicle):
    """The referee's line tolerance of ``vehicle`` (training, exam, certificate, rejudge): TOL_M, WAM-V x length scale."""
    check_vessel(vehicle)
    if str(vehicle).lower().startswith(VESSELS):
        return TOL_M
    from .._shared import journal_cfg_v2
    return TOL_M * float(journal_cfg_v2.vessel_record(vehicle).length_scale)


def first_inside(p0, p1, center, radius):
    """[n] smallest u in [0, 1] with p0 + u (p1 - p0) inside the closed disk (rows known to touch it)."""
    d, f = p1 - p0, p0 - center
    a = (d * d).sum(-1)
    b = (f * d).sum(-1)
    c = (f * f).sum(-1) - radius * radius
    root = torch.sqrt(torch.clamp(b * b - a * c, min=0.0))
    u = (-b - root) / torch.where(a > 0.0, a, torch.ones_like(a))
    u = torch.where((c <= 0.0) | (a <= 0.0), torch.zeros_like(u), u)
    return torch.clamp(u, 0.0, 1.0)


def project(p, a, b):
    """(arc, distance) of p on the finite segment a -> b."""
    d = b - a
    ll = torch.clamp((d * d).sum(-1), min=1.0e-18)
    t = torch.clamp(((p - a) * d).sum(-1) / ll, 0.0, 1.0)
    return t * torch.sqrt(ll), torch.linalg.vector_norm(p - a - t.unsqueeze(-1) * d, dim=-1)


class LineTracker:
    def __init__(self, n, gates, device="cpu", tol=TOL_M):
        self.n, self.gates, self.device = int(n), int(gates), torch.device(device)
        self.tol = float(tol)       # metres: tolerance_m(vehicle)

        def z():
            return torch.zeros(self.n, dtype=F64, device=self.device)
        self.route = torch.zeros((self.n, self.gates + 1, 2), dtype=F64, device=self.device)
        self.radius = torch.ones(self.n, dtype=F64, device=self.device)
        self.best = z()             # farthest arc on the current segment
        self.distance = z()         # travelled distance judged (up to the last gate)
        self.off_distance = z()
        self.off_time = z()
        self.paid = z()             # weighted new metres so far
        self.tick_paid = z()        # this tick: weighted new metres / off-line seconds
        self.tick_off = z()
        self.tick_back = z()        # this tick, outside the band: metres closer / farther (distance capped at back_max)
        self.tick_away = z()
        self.back_max = 0.0         # 0 = not computed (every judged run)
        self.wait = torch.zeros(self.n, dtype=torch.bool, device=self.device)   # off-line start, band not reached yet

    def reset(self, ids, route, radius, com):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device).flatten()
        route = torch.as_tensor(route, dtype=F64, device=self.device)
        com = torch.as_tensor(com, dtype=F64, device=self.device).reshape(-1, 2)
        self.route[ids] = route
        self.radius[ids] = torch.as_tensor(radius, dtype=F64, device=self.device)
        self.best[ids] = project(com, route[:, 0], route[:, 1])[0]
        for v in (self.distance, self.off_distance, self.off_time, self.paid, self.tick_paid, self.tick_off,
                  self.tick_back, self.tick_away):
            v[ids] = 0.0
        self.wait[ids] = False                  # the env sets it after the reset (off-line training starts)

    def ends(self, segment):
        """(start, end) of segment k (1-based, clamped to 1..gates)."""
        index = torch.arange(self.n, device=self.device)
        k = segment.clamp(1, self.gates)
        return self.route[index, k - 1], self.route[index, k]

    def _part(self, rows, p0, p1, segment, dt):
        a, b = self.ends(segment)
        s0, e0 = project(p0, a, b)
        s1, e1 = project(p1, a, b)
        length = torch.linalg.vector_norm(p1 - p0, dim=-1)
        off0, off1 = e0 > self.tol + EPS, e1 > self.tol + EPS
        de = torch.where(e1 == e0, torch.ones_like(e0), e1 - e0)
        cross = torch.clamp((self.tol - e0) / de, 0.0, 1.0)
        part = torch.where(off0 & off1, torch.ones_like(e0), torch.zeros_like(e0))
        part = torch.where(~off0 & off1, 1.0 - cross, part)
        part = torch.where(off0 & ~off1, cross, part)
        # new metres: the stretch of the move whose arc lies beyond the farthest one
        new = torch.clamp(s1 - torch.maximum(self.best, s0), min=0.0)
        u = torch.clamp(1.0 - new / torch.clamp(s1 - s0, min=1.0e-18), 0.0, 1.0)
        eu = e0 + u * (e1 - e0)
        # mean of (1 - e / tol)+ for e linear from eu to e1: the part beyond tol is cut off (GPT review r1)
        wu, w1 = 1.0 - eu / self.tol, 1.0 - e1 / self.tol
        hi, lo = torch.maximum(wu, w1), torch.minimum(wu, w1)
        w = torch.where(lo >= 0.0, 0.5 * (hi + lo),
                        0.5 * hi.clamp(min=0.0) ** 2 / torch.where(lo < 0.0, hi - lo, torch.ones_like(lo)).clamp(min=1.0e-12))
        zero = torch.zeros_like(e0)
        pay = torch.where(rows, new * w, zero)
        off_s = torch.where(rows, part * dt, zero)
        self.best = torch.where(rows, torch.maximum(self.best, torch.maximum(s0, s1)), self.best)
        # an off-line start (training only): nothing is counted before the band, the crossing tick counts its inside part
        length_off = torch.where(self.wait, zero, part * length)
        length = torch.where(self.wait, (1.0 - part) * length, length)
        self.wait = self.wait & ~(rows & ~(off0 & off1))
        if self.back_max > 0.0:
            x0 = torch.clamp(e0 - self.tol, 0.0, self.back_max)
            x1 = torch.clamp(e1 - self.tol, 0.0, self.back_max)
            self.tick_back = self.tick_back + torch.where(rows, torch.clamp(x0 - x1, min=0.0), zero)
            self.tick_away = self.tick_away + torch.where(rows, torch.clamp(x1 - x0, min=0.0), zero)
        self.distance = self.distance + torch.where(rows, length, zero)
        self.off_distance = self.off_distance + torch.where(rows, length_off, zero)
        self.off_time = self.off_time + off_s
        self.paid = self.paid + pay
        self.tick_paid = self.tick_paid + pay
        self.tick_off = self.tick_off + off_s

    def step(self, rows, p0, p1, segment, hit, dt):
        """One control tick: ``rows`` [n] bool (valid active rows), the COM move p0 -> p1 [n, 2], ``segment`` [n] long =
        the referee's next gate BEFORE this tick's gate test, ``hit`` [n] bool = the gate was counted, ``dt`` [n] s."""
        self.tick_paid = torch.zeros_like(self.tick_paid)
        self.tick_off = torch.zeros_like(self.tick_off)
        self.tick_back = torch.zeros_like(self.tick_back)
        self.tick_away = torch.zeros_like(self.tick_away)
        rows = rows & (segment <= self.gates)
        hit = hit & rows
        _, gate = self.ends(segment)
        u = torch.where(hit, first_inside(p0, p1, gate, self.radius), torch.ones_like(dt))
        q = torch.where(hit.unsqueeze(-1), p0 + u.unsqueeze(-1) * (p1 - p0), p1)
        self._part(rows, p0, q, segment, u * dt)
        rest = hit & (segment < self.gates)
        if bool(rest.any()):
            a, b = self.ends(segment + 1)
            self.best = torch.where(rest, project(q, a, b)[0], self.best)
            self._part(rest, q, p1, segment + 1, (1.0 - u) * dt)

    def off_share(self):
        return self.off_distance / torch.clamp(self.distance, min=1.0e-12)

    def ok(self):
        return self.distance - self.off_distance >= SHARE * self.distance - EPS

    def record(self, i):
        d, off = float(self.distance[i]), float(self.off_distance[i])
        return {"rule": RULE, "tolerance_m": self.tol, "required_share": SHARE, "distance_m": d,
                "on_line_distance_m": d - off, "on_line_share": (d - off) / d if d > 0.0 else None,
                "off_line_time_s": float(self.off_time[i]), "weighted_new_m": float(self.paid[i]),
                "line_ok": bool(self.ok()[i])}


def signed_offset_and_direction(position, forward, a, b):
    """(signed perpendicular offset from the line a -> b, + = the boat is left of it; angle of the line direction
    relative to the bow in (-pi, pi], + = the line points to port)."""
    d = b - a
    d = d / torch.clamp(torch.linalg.vector_norm(d, dim=-1, keepdim=True), min=1.0e-9)
    r = position - a
    signed = d[:, 0] * r[:, 1] - d[:, 1] * r[:, 0]
    angle = torch.atan2(forward[:, 0] * d[:, 1] - forward[:, 1] * d[:, 0], (forward * d).sum(-1))
    return signed, angle


def judge_track(xy, times, route, radius, vehicle="blueboat_v2"):
    """Offline (recorded COM xy at the control ticks, first row = the start): {gates, record, finish_time_s}. The gate
    test is the referee's swept test; the walk stops at the last gate. ``vehicle``: whose tolerance (a WAM-V track must
    name its vessel; the record says which tolerance was used)."""
    xy = torch.as_tensor(xy, dtype=F64)
    route = torch.as_tensor(route, dtype=F64)
    gates = route.shape[0] - 1
    tr = LineTracker(1, gates, tol=tolerance_m(vehicle))
    tr.reset([0], route.unsqueeze(0), radius, xy[:1])
    seg, finish, gate_times = 1, None, []
    rows = torch.ones(1, dtype=torch.bool)
    for k in range(1, xy.shape[0]):
        p0, p1 = xy[k - 1:k], xy[k:k + 1]
        g, d = route[seg], (p1 - p0)[0]
        n = float((d * d).sum())
        t = 0.0 if n == 0.0 else max(0.0, min(1.0, float(((g - p0[0]) * d).sum()) / n))
        hit = float(torch.linalg.vector_norm(p0[0] + t * d - g)) <= float(radius)
        tr.step(rows, p0, p1, torch.tensor([seg]), torch.tensor([hit]),
                torch.tensor([float(times[k]) - float(times[k - 1])], dtype=F64))
        if hit:
            seg += 1
            gate_times.append(float(times[k]))
            if seg > gates:
                finish = float(times[k])
                break
    return {"gates": seg - 1, "gate_times_s": gate_times, "finish_time_s": finish, "record": tr.record(0)}
