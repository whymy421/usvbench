"""Per-episode logic of the trials of 2026-12-21 (no simulator imports: testable on synthetic states).

A    harbour: reach -> scatter -> docking; segment 2 is told to reach (53, 0); SpliceController as before.
F1   fortress "jia": the ring policy all the way, goal = circle centre.
F2   fortress "yi":  forced_crossing (goal centre) -> scatter (goal = lead point) -> reach (goal centre).
F3   fortress "bing": scatter chasing the lead point from start to end.

What the fortress policies are given: the circle centre, their own rays, their own pose / speed, and (F2 lap, F3) a
lead point taken from the classical planner's route, which is built from the ray memory only.  No obstacle table, no
gate position.

Distance denominator d0 and clock route length L at each takeover (choice of 2026-12-21; recorded here):
  F1 ring      d0 = straight distance to the centre;   L = L_FULL (public nominal route, ~57.7 m)
  F2 seg 0     d0 = straight distance to the centre;   L = the same
  F2 lap       d0 = distance to the first lead point;  L = L_LAP (~31.1 m)
  F2 seg 2     d0 = straight distance to the centre;   L = the same
  F3           d0 = distance to the first lead point;  L = L_FULL
Every takeover restarts the clock at t = 0 (as in the harbour splice).
"""
from __future__ import annotations

import math

import numpy as np

from . import config as C
from .handover import SpliceController, wrap

# fortress, small boat (journal_cfg_v2: inner pillar-centre radius 9, pillar radius 1.2, lane 6, start = outer + 1.2 + 8)
R_INNER_RING_M, R_PILLAR_M, LANE_M = 9.0, 1.2, 6.0
R_OUTER_RING_M = R_INNER_RING_M + 2.0 * R_PILLAR_M + LANE_M            # 17.4
R_IN_OUTER_M = R_OUTER_RING_M - R_PILLAR_M                             # 16.2  inner side of the outer ring
R_IN_INNER_M = R_INNER_RING_M - R_PILLAR_M                             # 7.8   inner side of the inner ring
START_M = R_OUTER_RING_M + R_PILLAR_M + 8.0                            # 26.6
R_LANE_MID_M = 0.5 * (R_INNER_RING_M + R_OUTER_RING_M)                 # 13.2
MEAN_STAGGER_RAD = 0.75 * math.pi                                      # gate stagger is drawn from 90 .. 180 deg
L_LAP_M = R_LANE_MID_M * MEAN_STAGGER_RAD
L_FULL_M = (START_M - R_LANE_MID_M) + L_LAP_M + R_LANE_MID_M
LEAD_AHEAD_M = 7.0                                                     # "about 6-8 m ahead on the planned route"
METHODS = {"F1": ("ring",), "F2": ("forced_crossing", "scatter", "reach"), "F3": ("scatter",)}
TRIALS = ("A", "F1", "F2", "F3")
TRAJ_EVERY = 6


# ---------------------------------------------------------------------------------------------- geometry helpers
def hull_inside(pos_xy, yaw, hull, radius, centre=(0.0, 0.0)):
    """True when every hull vertex is within `radius` of the centre."""
    c, s = math.cos(yaw), math.sin(yaw)
    v = np.asarray(hull, dtype=np.float64).reshape(-1, 2)
    x = pos_xy[0] + c * v[:, 0] - s * v[:, 1] - centre[0]
    y = pos_xy[1] + s * v[:, 0] + c * v[:, 1] - centre[1]
    return bool(np.all(np.hypot(x, y) <= radius))


def _project(a, b, p):
    d = b - a
    n = float(d @ d)
    t = 0.0 if n < 1.0e-12 else min(1.0, max(0.0, float((p - a) @ d) / n))
    q = a + t * d
    return q, float(np.hypot(*(p - q)))


def polyline_distance(plan, pos):
    plan, pos = np.asarray(plan, np.float64).reshape(-1, 2), np.asarray(pos, np.float64)
    if len(plan) < 2:
        return float(np.hypot(*(plan[0] - pos)))
    return min(_project(a, b, pos)[1] for a, b in zip(plan[:-1], plan[1:]))


def lead_point(plan, pos, ahead=LEAD_AHEAD_M, wp_index=0):
    """The point `ahead` metres (along the route) past the route point nearest to the boat; the route's end when less is
    left.  Only the legs from two waypoints behind the tracker's index on are searched (a lane that bends back must not
    capture the projection).  None when the plan has no leg (the planner found no route and holds)."""
    if plan is None:
        return None
    plan, pos = np.asarray(plan, np.float64).reshape(-1, 2), np.asarray(pos, np.float64)
    if len(plan) < 2:
        return None
    first = min(max(int(wp_index) - 2, 0), len(plan) - 2)
    best = None
    for i in range(first, len(plan) - 1):
        q, d = _project(plan[i], plan[i + 1], pos)
        if best is None or d < best[0] - 1.0e-9:
            best = (d, i, q)
    _, i, q = best
    left = float(ahead)
    while i < len(plan) - 1:
        end = plan[i + 1]
        step = float(np.hypot(*(end - q)))
        if step >= left and step > 0.0:
            return q + (end - q) * (left / step)
        left -= step
        q = end
        i += 1
    return plan[-1].copy()


class LapTracker:
    """Signed angle swept around the centre while in the lane.  The boat enters heading inward, so a LEFT turn is a
    clockwise motion (negative angle) and a RIGHT turn counter-clockwise.  Long way = more than 180 degrees."""

    def __init__(self):
        self.prev, self.swept = None, 0.0

    def add(self, pos_xy):
        th = math.atan2(pos_xy[1], pos_xy[0])
        if self.prev is not None:
            self.swept += wrap(th - self.prev)
        self.prev = th

    def record(self):
        if self.prev is None:
            return None
        deg = math.degrees(self.swept)
        return {"signed_deg": deg, "turned": "left" if deg < 0 else "right", "deg": abs(deg), "long_way": abs(deg) > 180.0}


class GateCounter:
    """Forward crossing of a gate line x = gate_x inside |y - gate_y| <= half_width."""

    def __init__(self, gate_x=50.0, gate_y=0.0, half_width=3.0):
        self.gx, self.gy, self.half = float(gate_x), float(gate_y), float(half_width)
        self.prev, self.passed, self.cross_y = None, False, None

    def add(self, pos_xy):
        p = np.asarray(pos_xy, np.float64).copy()
        q, self.prev = self.prev, p
        if q is not None and q[0] < self.gx <= p[0]:
            y = q[1] + (self.gx - q[0]) / (p[0] - q[0]) * (p[1] - q[1])
            self.cross_y = float(y)
            if abs(y - self.gy) <= self.half:
                self.passed = True


def _handover_record(label, state, goal_next, time_s, cross_track_m, extra=None):
    pos = np.asarray(state.pos_xy, np.float64)
    bearing = math.atan2(goal_next[1] - pos[1], goal_next[0] - pos[0])
    rec = {"label": label, "time_s": float(time_s), "x": float(pos[0]), "y": float(pos[1]), "yaw_rad": float(state.yaw),
           "speed_mps": state.speed(), "cross_track_m": None if cross_track_m is None else float(cross_track_m),
           "heading_error_deg": abs(math.degrees(wrap(state.yaw - bearing)))}
    rec.update(extra or {})
    return rec


# ---------------------------------------------------------------------------------------------- episodes
class _Episode:
    def __init__(self):
        self.ticks = 0
        self.traj = []
        self.handovers = []

    def _log(self, state):
        if state.tick % TRAJ_EVERY == 0:
            self.traj.append([round(float(state.pos_xy[0]), 3), round(float(state.pos_xy[1]), 3)])
        self.ticks = int(state.tick)


class HarbourEpisode(_Episode):
    names = ("exit", "field", "dock")

    def __init__(self, geom, adapters):
        super().__init__()
        self.geom = geom
        self.ctl = SpliceController(geom, adapters)
        self.gate = GateCounter(geom.gate_x[2], geom.gate_y[2], geom.gate_half_width_m)
        self.oracle_gate = False

    def step(self, state, oracle_gate=None, **_):
        n = len(self.ctl.tracker.events)
        action = self.ctl.step(state)
        self.gate.add(state.pos_xy)
        self.oracle_gate = self.oracle_gate or bool(oracle_gate)
        for ev in self.ctl.tracker.events[n:]:
            y_axis = self.geom.berth_xy[1]
            goal = self.ctl.adapters[ev.seg_to].end_xy
            self.handovers.append(_handover_record(
                "%s->%s" % (self.names[ev.seg_from], self.names[ev.seg_to]), state, goal, ev.time_s,
                state.pos_xy[1] - y_axis,
                {"heading_vs_axis_deg": abs(math.degrees(wrap(state.yaw - self.geom.berth_heading))),
                 "out_of_training_range": ev.out_of_range}))
        self._log(state)
        return action

    def result(self):
        reached_53 = self.ctl.segment >= 2
        return {"segment": self.ctl.segment, "segment_name": self.names[self.ctl.segment], "reached_x53": reached_53,
                "passed_gate_x50": self.gate.passed, "gate_cross_y": self.gate.cross_y,
                "referee_gate_flag": self.oracle_gate,
                "went_around_gate": bool(reached_53 and not self.gate.passed)}


class FortressEpisode(_Episode):
    """method in F1 / F2 / F3; adapters in the order of METHODS[method].  `stage` = 0 outside the outer ring, 1 in the
    lane, 2 inside the inner ring (whole hull inside that ring's inner side; one way)."""
    names = ("enter_outer", "lap", "to_centre")

    def __init__(self, method, adapters, hull):
        super().__init__()
        if len(adapters) != len(METHODS[method]):
            raise ValueError("method %s needs %d adapters" % (method, len(METHODS[method])))
        self.method, self.adapters, self.hull = method, list(adapters), hull
        self.stage = 0
        self.started = False
        self.lap = LapTracker()
        self.lead = None
        self.lead_fallback_ticks = 0
        self.plan = None
        self.leg_start = None
        self.centre = np.zeros(2)

    @property
    def active(self):
        return self.adapters[self.stage if self.method == "F2" else 0]

    def _uses_lead(self):
        return self.method == "F3" or (self.method == "F2" and self.stage == 1)

    def _update_lead(self, state, plan, wp_index):
        point = lead_point(plan, state.pos_xy, wp_index=wp_index)
        if point is None:
            self.lead_fallback_ticks += 1
            point = self.lead if self.lead is not None else self.centre
        self.lead = np.asarray(point, np.float64)

    def _takeover(self, state):
        ad = self.active
        straight = float(np.hypot(*(self.centre - np.asarray(state.pos_xy))))
        if self._uses_lead():
            d0 = float(np.hypot(*(self.lead - np.asarray(state.pos_xy))))
            ad.takeover(state, end_xy=self.lead, clock_route_m=L_FULL_M if self.method == "F3" else L_LAP_M,
                        d0_m=max(d0, 1.0))
        else:
            ad.takeover(state, end_xy=self.centre, clock_route_m=L_FULL_M if self.method == "F1" else straight,
                        d0_m=straight)
        self.leg_start = np.asarray(state.pos_xy, np.float64).copy()

    def step(self, state, plan=None, wp_index=0, **_):
        """plan: the classical planner's current route (env-local polyline) or None."""
        if plan is not None:
            self.plan = np.asarray(plan, np.float64).reshape(-1, 2)
        new_stage = self.stage
        if new_stage == 0 and hull_inside(state.pos_xy, state.yaw, self.hull, R_IN_OUTER_M):
            new_stage = 1
        if new_stage == 1 and hull_inside(state.pos_xy, state.yaw, self.hull, R_IN_INNER_M):
            new_stage = 2
        changed, old_stage, old_start = new_stage != self.stage, self.stage, self.leg_start
        self.stage = new_stage
        if self._uses_lead():
            self._update_lead(state, self.plan, wp_index)
        if not self.started or (changed and self.method == "F2"):
            self._takeover(state)
        self.started = True
        if changed:
            cross = None
            if self.method == "F2" and old_stage == 1 and self.plan is not None:
                cross = polyline_distance(self.plan, state.pos_xy)
            elif old_start is not None and old_stage == 0:
                a = old_start
                d = self.centre - a
                p = np.asarray(state.pos_xy) - a
                cross = (d[0] * p[1] - d[1] * p[0]) / max(float(np.hypot(*d)), 1.0e-9)
            goal = self.lead if self._uses_lead() else self.centre
            self.handovers.append(_handover_record(
                "%s->%s" % (self.names[old_stage], self.names[self.stage]), state, goal,
                state.tick * C.CONTROL_DT_S, cross,
                {"radius_m": float(np.hypot(*state.pos_xy)), "policy_changed": self.method == "F2"}))
        if self.stage == 1:
            self.lap.add(state.pos_xy)
        ad = self.active
        if self._uses_lead():
            ad.end_xy = self.lead
        action = ad.step(state)
        self._log(state)
        return action

    def result(self):
        return {"segment": self.stage, "segment_name": self.names[self.stage], "lap": self.lap.record(),
                "lead_fallback_ticks": self.lead_fallback_ticks}


def episode_record(trial, env_index, episode, outcome):
    """outcome: the evaluator's own record of this episode (the original referee's verdict)."""
    res = episode.result()
    success = bool(outcome.get("success"))
    rec = {"trial": trial, "env": int(env_index), "ep": outcome.get("ep", 0), "success": success,
           "outcome": outcome.get("outcome"), "termination_reason": outcome.get("termination_reason"),
           "time_s": episode.ticks * C.CONTROL_DT_S,
           "died_segment": None if success else res["segment_name"]}
    rec.update(res)
    rec["handovers"] = episode.handovers
    rec["traj"] = episode.traj
    return rec
