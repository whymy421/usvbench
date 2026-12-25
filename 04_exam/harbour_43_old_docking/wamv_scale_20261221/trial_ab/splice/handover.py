"""Handover between the three segments (one way, never back) and the controller that strings the adapters together.

0 -> 1 : the COM crosses the gate-2 line x = 15 forward.  The harbour's own stage flag (phase 0 -> 1) is set by
         harbor_journal.step in exactly that tick when the pass is valid (clean, inside the gate width, normal speed >
         vmin): the flag cannot flip anywhere else.  So the trigger is "geometry crossing OR flag flip, whichever is seen
         first"; the event records which one fired and whether both fired in the same tick.
1 -> 2 : the COM crosses x = x_h forward (geometry.dock_handover_x; must lie in 50 .. 65, else GeometryError stops).
Speed and heading are recorded at every handover, never a condition.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

from . import config as C
from . import geometry as G
from .adapter import HarbourState, SegmentAdapter


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ---------------------------------------------------------------------------------------------- training ranges
# Envelope per axis of the starts the receiving policy was trained on (核对结果 s2 / s5; docs in 说明.md).
TRAINING_RANGES = {
    1: {"speed_mps": (0.0, 2.0),                # route starts: inward speed U[0, 2] (a11_route.py / NEAR_SPEED_MPS)
        "route_length_m": (0.0, 51.775)},       # scatter plan gamma_vnext.route_length_max_m (frozen deadline 103.55 s)
    2: {"speed_mps": (0.0, 2.0),                # formal starts at rest, gate-near starts 0 .. 2 m/s
        "abs_lateral_m": (0.0, 3.0),            # formal: U(+-3 s); gate-near: +-0.5 s
        "heading_to_mouth_deg": (0.0, 45.0),    # formal: +-45 deg around the bearing to the mouth; near: +-10 deg
        "dist_to_mouth_line_m": (1.0, 12.0)},   # formal: exactly 12 s in front of the mouth line; near: 1 .. 3 s
}


def handover_features(state: HarbourState, end_xy, geom: G.HarbourGeometry):
    pos = np.asarray(state.pos_xy, dtype=np.float64)
    end = np.asarray(end_xy, dtype=np.float64)
    bearing = math.atan2(end[1] - pos[1], end[0] - pos[0])
    return {"speed_mps": state.speed(), "abs_lateral_m": abs(float(pos[1] - geom.mouth_xy[1])),
            "heading_to_mouth_deg": abs(math.degrees(wrap(state.yaw - bearing))),
            "dist_to_mouth_line_m": float(geom.x_open - pos[0]),
            "route_length_m": float(np.hypot(*(end - pos)))}


def out_of_range(segment_to, features, tol=1.0e-9):
    ranges = TRAINING_RANGES.get(int(segment_to), {})
    bad = {}
    for axis, (lo, hi) in ranges.items():
        v = features.get(axis)
        if v is not None and not (lo - tol <= v <= hi + tol):
            bad[axis] = {"value": v, "range": (lo, hi)}
    return bad


@dataclass
class HandoverEvent:
    seg_from: int
    seg_to: int
    tick: int
    time_s: float
    x: float
    y: float
    yaw_rad: float
    speed_mps: float
    source: str                      # geometry | stage_flag | geometry+stage_flag
    stage_flag_before: int
    stage_flag_after: int
    features: dict = field(default_factory=dict)
    out_of_range: dict = field(default_factory=dict)

    def as_record(self):
        d = asdict(self)
        d["in_training_range"] = not self.out_of_range
        d["heading_error_deg"] = self.features.get("heading_to_mouth_deg")
        return d


class HandoverTracker:
    """Detects the two forward line crossings once each, in order."""

    def __init__(self, geom: G.HarbourGeometry):
        lines = G.handover_lines(geom)
        self.geom = geom
        self.line_x = (lines["exit_to_field_x"], lines["field_to_dock_x"])
        self.segment = 0
        self.prev = None
        self.events = []

    def reset(self):
        self.segment, self.prev, self.events = 0, None, []

    def update(self, state: HarbourState) -> Optional[HandoverEvent]:
        """Call once per control tick with that tick's state; returns the event when a handover fires."""
        prev, self.prev = self.prev, state
        if self.segment >= 2:
            return None
        line = self.line_x[self.segment]
        x_now = float(state.pos_xy[0])
        geometry = x_now >= line                         # monotone: once past the line, always past it
        flag_before = int(prev.stage_flag) if prev is not None else 0
        flag_flip = self.segment == 0 and int(state.stage_flag) >= 1 and flag_before < 1
        if not (geometry or flag_flip):
            return None
        source = "geometry+stage_flag" if (geometry and flag_flip) else ("stage_flag" if flag_flip else "geometry")
        to = self.segment + 1
        end = G.virtual_end(to, self.geom)
        feats = handover_features(state, end, self.geom)
        ev = HandoverEvent(self.segment, to, int(state.tick), int(state.tick) * C.CONTROL_DT_S, x_now,
                           float(state.pos_xy[1]), float(state.yaw), state.speed(), source, flag_before,
                           int(state.stage_flag), feats, out_of_range(to, feats))
        self.segment = to
        self.events.append(ev)
        return ev


class SpliceController:
    """adapters[0..2] driven by the tracker.  step(state) -> action; the first call takes segment 0 over."""

    def __init__(self, geom: G.HarbourGeometry, adapters):
        if len(adapters) != 3:
            raise ValueError("a splice has three segments")
        self.geom, self.adapters = geom, list(adapters)
        self.tracker = HandoverTracker(geom)
        self.started = False

    @property
    def segment(self):
        return self.tracker.segment

    def reset(self):
        self.tracker.reset()
        self.started = False

    def step(self, state: HarbourState):
        if not self.started:
            self.adapters[0].takeover(state)
            self.started = True
        ev = self.tracker.update(state)
        while ev is not None:                           # chained (a state past both lines) -> take over in order
            self.adapters[ev.seg_to].takeover(state)
            ev = self.tracker.update(state)
        return self.adapters[self.tracker.segment].step(state)

    def events(self):
        return [e.as_record() for e in self.tracker.events]
