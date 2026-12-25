"""Fortress in three segments (relay_seg; 史进 2026-12-22, brain's plan 大脑回复_堡垒三段接力_20261222.md, revised section).

One policy per segment, each trained as its own episode; default relay_seg = off and then nothing here runs. TRAINING /
DIAGNOSIS ONLY: the evaluation refuses it (scripts/a11_eval_policy_io.TRAINING_ONLY_SWITCHES).

  relay_seg     gate = formal start -> through the outer gate; lane = between the walls -> through the inner gate;
                centre = inside the inner wall -> the goal.
  relay_starts  train = the segment's own mix (MIX below); handover = every row from the segment's formal start (gate: the
                formal start; lane / centre: just handed over, bow within 45 deg of the gate axis); wide = the handover with
                the bow 45 .. 90 deg off the axis (lane / centre).
  relay_line    which line the lead point runs on: axis = the gate axes joined by the middle of the corridor (outside: by the
                circle halfway between the wall and the start circle); witness = the layout's own reference route. The
                witness route keeps the hull centre 0.8 m from the inner wall's pillars, so the straight way to a point 4 m
                ahead on it cuts the wall; hence axis is the default.

Arrival of gate / lane: every hull vertex at least ONE HULL LENGTH inside the pillar-centre circle of the segment's gate
(line radius = ring radius - hull length); the episode ends there and pays the full arrival value. The contract twin does the
rest unchanged: its goal circle is "everywhere" on such a tick and "nowhere" before (mark()), so a crash on the same tick is
still a crash. centre keeps the 2 m goal.
Observation of gate / lane (three numbers): cos / sin towards the lead point LEAD_M ahead of the ESTIMATED position on the line
(the last lead point = the handover point), and the way left along the line / the segment's full way from its formal start.
centre: as the whole course (towards the goal, distance / start distance, clocks of the whole course).
Lines (standard, extreme, v2, direct) of gate / lane: the whole course's times x the segment's share of the reference route;
the charges per second (time, obstacle) and the astern event keep the WHOLE course's times. Progress price per metre, gate
price and every other term are the whole course's."""
from __future__ import annotations

import math

import numpy as np
import torch

from . import a11_route as ROUTE

VERSION = "fortress-relay-v1"
SEGMENTS = ("gate", "lane", "centre")
LEAD_M = 4.0
HANDOVER_LATERAL_M = 0.5            # the handed-over hull centre within this of the gate axis
HANDOVER_DEPTH_M = 0.3              # and at most this much deeper than the line
HANDOVER_DEG = {"train": (0.0, 45.0), "handover": (0.0, 45.0), "wide": (45.0, 90.0)}
LAP_RADIUS_M, LAP_JITTER_M = 21.8, 0.5
NEAR_GATE_M = {"gate": (3.0, 5.0), "lane": (2.0, 5.0)}      # metres of the reference route before the gate
MID_LANE_DEG = (90.0, 30.0)         # bearing left to the inner gate
MIX = {"gate": (("near_gate", 0.3), ("lap", 0.3), ("formal", 0.4)),
       "lane": (("near_gate", 0.4), ("mid_lane", 0.3), ("handover", 0.3)),
       "centre": (("handover", 0.7), ("inside", 0.3))}
WINDOW_M = (3.0, 6.0)               # the lead point's search along the line, behind / ahead of the last place
EARLY_CRASH_S = 3.0
STREAM = 20261223


def _arc_points(line):
    return np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))))


def first_inward(line, radius, after=0.0):
    """Arc length of the first inward crossing of the circle ``radius`` (centre 0) beyond ``after``."""
    ends = _arc_points(line)
    for i in range(len(line) - 1):
        leg, length = line[i + 1] - line[i], ends[i + 1] - ends[i]
        if length <= 0.0:
            continue
        d = leg / length
        along = float(line[i] @ d)
        disc = radius ** 2 - float(line[i] @ line[i]) + along ** 2
        if disc <= 0.0:
            continue
        x = -along - math.sqrt(disc)
        if -1.0e-9 <= x <= length + 1.0e-9 and ends[i] + x > after:
            return float(ends[i] + x)
    raise RuntimeError("the line never enters the circle of radius %.3f" % radius)


def cut(line, lo, hi):
    """The part of ``line`` between the arc lengths lo < hi."""
    ends = _arc_points(line)
    at = lambda s: np.array([np.interp(s, ends, line[:, k]) for k in (0, 1)])  # noqa: E731
    inner = [p for p, e in zip(line, ends) if lo + 1.0e-9 < e < hi - 1.0e-9]
    return np.stack([at(lo)] + inner + [at(hi)])


def circle_to(start_angle, radius, sweep):
    """Points on the circle from start_angle over ``sweep`` rad (signed), every 5 deg."""
    k = max(1, int(math.ceil(abs(sweep) / math.radians(5.0))))
    a = start_angle + sweep * np.arange(k + 1) / k
    return radius * np.stack((np.cos(a), np.sin(a)), -1)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Scene:
    """The relay geometry of one scenario (env-local; both walls and the goal are centred on 0)."""

    def __init__(self, scenario, witness, vertices, hull_length, turn):
        self.line = np.asarray(witness, dtype=np.float64)
        if float(np.hypot(*np.asarray(scenario.goal_xy, dtype=np.float64))) > 1.0e-6:
            raise RuntimeError("relay: the goal is not the centre of the walls")
        self.rings = [g[1] for g in ROUTE.gates_of("fortress", scenario, turn)]                       # outer, inner
        self.reach = float(np.hypot(*np.asarray(vertices, dtype=np.float64).T).max())
        self.lines = [r - hull_length for r in self.rings]      # handover: every vertex inside
        self.ends = [r - self.reach for r in self.lines]        # the hull centre there, whatever the bow
        self.length = float(_arc_points(self.line)[-1])
        k = int(scenario.quarter_turns)
        self.axes = []                                          # (point, inward unit) of each gate
        gates = sorted((g for g in scenario.layout.gates if g.kind == "compulsory"),
                       key=lambda g: -float(np.hypot(*g.midpoint_m)))
        if len(gates) != 2:
            raise RuntimeError("relay: %d compulsory gates, not 2" % len(gates))
        for g in gates:
            p = turn(np.asarray(g.midpoint_m, dtype=np.float64), k)
            n = turn(np.asarray(g.through_m, dtype=np.float64), k)
            n = n / np.hypot(*n)
            self.axes.append((p, n if float(n @ p) < 0.0 else -n))
        s1 = first_inward(self.line, self.ends[0])
        self.arcs = (0.0, s1, first_inward(self.line, self.ends[1], s1))
        self.crossings = [first_inward(self.line, r) for r in self.rings]
        # the way the reference route turns in the corridor
        part = cut(self.line, self.arcs[1], self.arcs[2])
        a = np.unwrap(np.arctan2(part[:, 1], part[:, 0]))
        self.sweep_sign = 1.0 if a[-1] >= a[0] else -1.0

    def on_axis(self, gate, radius):
        """The point of the gate's axis (before / behind the gate) at ``radius`` from the centre, on the gate's side."""
        p, n = self.axes[gate]
        along = float(p @ n)
        return p + n * (-along - math.sqrt(radius ** 2 - float(p @ p) + along ** 2))

    def lead_line(self, seg, kind, start=None):
        """The line of the segment from its formal start (``start``: from this point on the lap) to the handover point."""
        if start is None and kind == "witness":
            return cut(self.line, self.arcs[seg], self.arcs[seg + 1])
        end = self.on_axis(seg, self.ends[seg])
        if seg == 0:
            if start is None:
                return np.stack((self.line[0], self.on_axis(0, LAP_RADIUS_M), end))
            r = float(np.hypot(*start))
            foot = self.on_axis(0, r)
            a, b = math.atan2(start[1], start[0]), math.atan2(foot[1], foot[0])
            return np.concatenate((circle_to(a, r, wrap(b - a)), end[None]))
        r = 0.5 * (self.rings[0] + self.rings[1])               # the middle of the corridor
        p, q = self.on_axis(0, r), self.on_axis(1, r)
        a, b = math.atan2(p[1], p[0]), math.atan2(q[1], q[0])
        sweep = wrap(b - a)
        if sweep * self.sweep_sign < 0.0 and abs(sweep) > math.radians(1.0):
            sweep += self.sweep_sign * 2.0 * math.pi
        return np.concatenate((self.on_axis(0, self.ends[0])[None], circle_to(a, r, sweep), end[None]))

    def mid_lane(self):
        """Arc range of the reference route with MID_LANE_DEG of bearing left to the inner gate."""
        s = np.arange(self.arcs[1], self.crossings[1], 0.05)
        ends = _arc_points(self.line)
        a = np.unwrap(np.arctan2(np.interp(s, ends, self.line[:, 1]), np.interp(s, ends, self.line[:, 0])))
        left = np.degrees(np.abs(a[-1] - a))
        inside = np.nonzero((left <= MID_LANE_DEG[0]) & (left >= MID_LANE_DEG[1]))[0]
        return (float(s[inside[0]]), float(s[inside[-1]])) if len(inside) else None


def draw_handover(rng, scene, gate, vertices, centers, radii, degrees, top_speed):
    """(x, y, yaw, speed) of a hull that has just crossed the handover line of ``gate``."""
    p, n = scene.axes[gate]
    left = np.array((-n[1], n[0]))
    for _ in range(ROUTE.TRIES):
        yaw = math.atan2(n[1], n[0]) + (1.0 if rng.random() < 0.5 else -1.0) * math.radians(rng.uniform(*degrees))
        foot = p + left * HANDOVER_LATERAL_M * rng.uniform(-1.0, 1.0)
        line = scene.lines[gate] - HANDOVER_DEPTH_M * rng.random()
        speed = top_speed * rng.random()
        lo, hi = 0.0, float(-foot @ n)                          # deeper along the axis = nearer to the centre
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            hull = ROUTE.hull_at(vertices, *(foot + mid * n), yaw)
            lo, hi = (mid, hi) if float(np.hypot(*hull.T).max()) > line else (lo, mid)
        q = foot + hi * n
        hull = ROUTE.hull_at(vertices, q[0], q[1], yaw)
        if ROUTE.hull_clearance(hull, centers, radii) > 0.2:
            return float(q[0]), float(q[1]), wrap(yaw), float(speed)
    raise RuntimeError("relay: no clear handover start behind gate %d" % gate)


class Relay:
    """The per-row relay state of a11_hazard_nav.A11HazardNav (a11.relay; None with relay_seg off)."""

    def __init__(self, a11):
        sw = a11.switches
        self.a11, self.name = a11, sw["relay_seg"]
        self.seg = SEGMENTS.index(self.name)
        self.starts, self.kind = sw["relay_starts"], sw["relay_line"]
        self.short = self.name != "centre"                     # gate / lane: own target, lines and arrival
        n, device = a11.env.num_envs, a11.env.device
        f = lambda: torch.ones(n, dtype=torch.float64, device=device)  # noqa: E731
        self.full_extreme, self.full_direct, self.line_radius = f(), f(), f()
        self.way, self.place, self.end = f(), torch.zeros(n, dtype=torch.float64, device=device), f()
        self.points = torch.zeros((n, 2, 2), dtype=torch.float64, device=device)
        self.lead = torch.zeros((n, 2), dtype=torch.float64, device=device)
        self.speed, self.course, self.bow = f(), f(), f()
        self.rows = [None] * n
        self.book = {"zones": {}, "components": {}, "outcomes": {}, "crash_within_3s": {}, "fallback_to_handover": 0}
        self.handovers = []                                     # [zone, speed m/s, bow deg off axis, course deg off axis]

    # ------------------------------------------------------------ starts
    def draw_starts(self, ids, ordinals, scenarios, starts, yaws):
        """= A11HazardNav.route_draw_starts with the segment's own mix (writes starts / yaws in place; returns speeds)."""
        from .a11_hazard_nav import _bilinear_np
        from .journal_hazard_nav import quarter_turn_xy
        a11 = self.a11
        mixture = getattr(getattr(a11.env, "_conditions", None), "training_mixture", None)
        speeds = np.zeros(len(ids), dtype=np.float64)
        for row, (i, ordinal, scenario) in enumerate(zip(ids, ordinals, scenarios)):
            i = int(i)
            a11.start_override.pop(i, None)
            a11.field_cache.pop(i, None)
            component = "calm" if mixture is None else mixture.component(i, int(ordinal))
            self.book["components"][component] = self.book["components"].get(component, 0) + 1
            rng = np.random.default_rng([int(getattr(a11.env.cfg, "seed", 0) or 0), STREAM, i, int(ordinal)])
            scene = Scene(scenario, a11.route_polyline(scenario), a11.hull_np, a11.hull_length, quarter_turn_xy)
            zone = "formal" if self.name == "gate" else "handover"
            if self.starts == "train":
                u, zone = float(rng.random()), MIX[self.name][-1][0]
                for name, share in MIX[self.name]:
                    if u < share:
                        zone = name
                        break
                    u -= share
            start = None
            slots = list(scenario.static_slots)
            centers, radii = np.asarray(scenario.centers)[slots], np.asarray(scenario.radii)[slots]
            if zone in ("near_gate", "mid_lane", "inside"):
                built = a11.scenario_field(scenario)
                a11.field_cache[i] = (id(scenario),) + built
                if zone == "near_gate":
                    lo, hi = NEAR_GATE_M[self.name]
                    arc = (scene.crossings[self.seg] - hi, scene.crossings[self.seg] - lo)
                elif zone == "mid_lane":
                    arc = scene.mid_lane()
                else:
                    arc = ROUTE.segments_of("fortress", scenario, quarter_turn_xy, scene.line)[2]
                got = None if arc is None else ROUTE.draw_start(
                    rng, scene.line, scenario, a11.hull_np, ROUTE.gates_of("fortress", scenario, quarter_turn_xy),
                    lambda xy: _bilinear_np(*built, xy), arc=arc, region=self.seg)
                if got is None:                                # counted; the segment's formal start instead
                    self.book["fallback_to_handover"] += 1
                    zone = "formal" if self.name == "gate" else "handover"
                else:
                    start = got[:5]
            if zone == "handover":
                x, y, yaw, speed = draw_handover(rng, scene, self.seg - 1, a11.hull_np, centers, radii,
                                                 HANDOVER_DEG[self.starts], a11.top_speed)
                start = (x, y, yaw, speed, math.nan)           # the way left: from the filled field (route_reset)
            elif zone == "lap":
                b = 2.0 * math.pi * rng.random()
                r = LAP_RADIUS_M + LAP_JITTER_M * rng.uniform(-1.0, 1.0)
                q = r * np.array((math.cos(b), math.sin(b)))
                line = scene.lead_line(0, self.kind, start=q)
                d = line[1] - line[0]
                yaw = wrap(math.atan2(d[1], d[0]) + ROUTE.HEADING_RAD * rng.uniform(-1.0, 1.0))
                start = (float(q[0]), float(q[1]), yaw, ROUTE.SPEED_MPS * rng.random(), math.nan)
            if start is not None:
                starts[row], yaws[row], speeds[row] = start[:2], start[2], start[3]
                a11.start_override[i] = start + (float(rng.uniform(*ROUTE.CLOCK_FACTOR)),)
            self.book["zones"][zone] = self.book["zones"].get(zone, 0) + 1
            self.place_row(i, scene, zone, np.asarray(scenario.start_xy if start is None else start[:2], dtype=np.float64))
        return speeds

    def place_row(self, i, scene, zone, xy):
        """The row's line, its share of the whole course and where the start lies on it."""
        self.rows[i] = {"zone": zone, "share": 1.0, "stretch": 1.0, "done": None, "axis": None}
        if not self.short:
            return
        formal = scene.lead_line(self.seg, self.kind)
        line = scene.lead_line(0, self.kind, start=xy) if zone == "lap" else formal
        ends = _arc_points(line)
        length = float(_arc_points(formal)[-1])
        if len(line) > self.points.shape[1]:
            grown = self.points[:, -1:].repeat(1, len(line), 1)
            grown[:, :self.points.shape[1]] = self.points
            self.points = grown
        self.points[i] = torch.as_tensor(line[-1], dtype=torch.float64)          # the tail: legs of length 0 at the end
        self.points[i, :len(line)] = torch.as_tensor(line, dtype=torch.float64)
        self.end[i] = float(ends[-1])
        self.line_radius[i] = scene.lines[self.seg]
        stretch = max(1.0, float(ends[-1]) / length) if zone == "lap" else 1.0
        self.way[i] = length * stretch
        legs = np.diff(line, axis=0)
        t = np.clip(((xy - line[:-1]) * legs).sum(-1) / np.maximum((legs ** 2).sum(-1), 1.0e-12), 0.0, 1.0)
        k = int(np.argmin(np.hypot(*(line[:-1] + t[:, None] * legs - xy).T)))
        place = float(ends[k] + t[k] * (ends[k + 1] - ends[k]))
        self.place[i] = place
        fresh = zone in ("lap", "formal", "handover")          # both clocks of these start at 1
        self.rows[i].update(share=(scene.arcs[self.seg + 1] - scene.arcs[self.seg]) / scene.length, stretch=stretch,
                            done=0.0 if fresh else min(1.0, place / float(ends[-1])), axis=scene.axes[self.seg][1])

    # ------------------------------------------------------------ lines and clock
    def own_lines(self, i, lines):
        """The episode's lines: the whole course's kept for the charges, the segment's returned."""
        self.full_extreme[i] = float(lines["extreme_time_s"])
        self.full_direct[i] = float(lines["route_length_m"]) / self.a11.top_speed
        if not self.short:
            return lines
        k = self.rows[i]["share"] * self.rows[i]["stretch"]
        out = dict(lines, relay_share=k)
        for name in ("route_length_m", "standard_time_s", "extreme_time_s", "extreme_time_table_s"):
            out[name] = float(lines[name]) * k
        return out

    def offset_s(self, i, done_course, direct_s, factor):
        """Seconds already on the clock: the original rule on the segment's own way (centre: on the whole course)."""
        return (self.rows[i]["done"] if self.short else done_course) * direct_s * factor

    # ------------------------------------------------------------ observation
    def look(self, position):
        """(lead point [n, 2] env-local, way left / full way [n]) at the estimated positions [n, 2]."""
        p = position.to(torch.float64)
        a, b = self.points[:, :-1], self.points[:, 1:]
        leg = b - a
        size = torch.linalg.vector_norm(leg, dim=-1)
        ends = torch.cumsum(size, -1)
        begin = ends - size
        lo = torch.maximum(begin, (self.place - WINDOW_M[0]).unsqueeze(-1))
        hi = torch.minimum(ends, (self.place + WINDOW_M[1]).unsqueeze(-1))
        unit = leg / size.clamp_min(1.0e-12).unsqueeze(-1)
        s = begin + ((p.unsqueeze(1) - a) * unit).sum(-1)
        s = torch.minimum(torch.maximum(s, lo), hi)
        gap = torch.linalg.vector_norm(a + (s - begin).unsqueeze(-1) * unit - p.unsqueeze(1), dim=-1)
        gap = torch.where((lo <= hi) & (size > 0.0), gap, torch.full_like(gap, math.inf))
        best = gap.argmin(-1, keepdim=True)
        self.place = s.gather(-1, best).squeeze(-1)
        ahead = torch.minimum(self.place + LEAD_M, self.end)
        leg_of = ((ends < ahead.unsqueeze(-1) - 1.0e-9).sum(-1)).clamp_max(ends.shape[1] - 1)
        rows = torch.arange(len(p), device=p.device)
        self.lead = a[rows, leg_of] + (ahead - begin[rows, leg_of]).unsqueeze(-1) * unit[rows, leg_of]
        return self.lead, ((self.end - self.place) / self.way).clamp(0.0, 1.0)

    # ------------------------------------------------------------ arrival
    def mark(self, pose, velocity):
        """Before the contract twin's step: its goal circle is everywhere for a hull past the handover line, else nowhere."""
        if not self.short:
            return
        v = torch.as_tensor(self.a11.hull_np, dtype=torch.float64, device=pose.device)
        c, s = torch.cos(pose[:, 2:3]), torch.sin(pose[:, 2:3])
        x, y = pose[:, 0:1] + c * v[:, 0] - s * v[:, 1], pose[:, 1:2] + s * v[:, 0] + c * v[:, 1]
        inside = (torch.hypot(x, y) < self.line_radius.to(pose.device).unsqueeze(-1)).all(-1)
        radius = self.a11.env._journal_twin.goal_radius
        radius[:] = torch.where(inside, 1.0e9, 1.0e-9).to(radius)
        self.speed = torch.linalg.vector_norm(velocity[:, :2].to(torch.float64), dim=-1)
        self.course = torch.atan2(velocity[:, 1], velocity[:, 0]).to(torch.float64)
        self.bow = pose[:, 2].to(torch.float64)

    # ------------------------------------------------------------ records
    def record(self, i, tier, code, elapsed_s):
        """The finished episode of row i: its zone's outcome, a crash within EARLY_CRASH_S, the gate speed and angles."""
        zone = self.rows[i]["zone"]
        cell = self.book["outcomes"].setdefault(zone, {})
        cell[tier] = cell.get(tier, 0) + 1
        out = {"relay_zone": zone, "relay_elapsed_s": elapsed_s}
        if tier == "dangerous" and elapsed_s <= EARLY_CRASH_S + 1.0e-9:
            self.book["crash_within_3s"][zone] = self.book["crash_within_3s"].get(zone, 0) + 1
            out["relay_early_crash"] = True
        if self.short and tier in ("on_time", "late"):
            axis = math.atan2(self.rows[i]["axis"][1], self.rows[i]["axis"][0])
            speed = float(self.speed[i])
            bow = math.degrees(wrap(float(self.bow[i]) - axis))
            course = math.degrees(wrap(float(self.course[i]) - axis))
            self.handovers.append([zone, round(speed, 3), round(bow, 1), round(course, 1)])
            out.update(relay_gate_speed_mps=speed, relay_gate_bow_deg=bow, relay_gate_course_deg=course)
        return out

    def summary(self):
        return {"version": VERSION, "segment": self.name, "starts": self.starts, "line": self.kind,
                "mix": [list(m) for m in MIX[self.name]] if self.starts == "train" else None, "lead_m": LEAD_M,
                "handover_deg": list(HANDOVER_DEG[self.starts]), "book": {k: (dict(v) if isinstance(v, dict) else v)
                                                                          for k, v in self.book.items()},
                "intruder_episodes": sum(v for k, v in self.book["components"].items()
                                         if k.split(".")[0] in ("dynamic", "appearing")),
                "handover_columns": ["zone", "speed_mps", "bow_deg_off_axis", "course_deg_off_axis"],
                "handovers": list(self.handovers)}
