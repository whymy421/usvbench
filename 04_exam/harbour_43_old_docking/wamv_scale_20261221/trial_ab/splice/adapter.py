"""One adapter per sub-policy: harbour state in -> that policy's own observation -> frozen normaliser -> frozen policy ->
action, held for the policy's own hold ticks.

Per takeover (task sheet "每段接手时重起"): the distance denominator (hazard_nav d0), the clock (T_std / T_ext from the
small task's own formula and its calm k, on THIS segment's route length, t = 0), the "reached" latch (0), the docking
memory (entered / hold = 0), the ray-frame buffer (filled with the first frame) and the hold phase are all started at
the takeover tick.  The observation is built from the harbour state with the small task's own formulas (obs.py), never
converted from the harbour's 51-number vector.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from . import config as C
from . import geometry as G
from . import obs as O
from .policy_io import FrozenNormalizer


# ---------------------------------------------------------------------------------------------- state
@dataclass(frozen=True)
class RayFan:
    count: int = C.RAY_COUNT
    max_range_m: float = C.RAY_MAX_RANGE_M
    angle0: float = 0.0                     # angle of ray 0 relative to the bow


@dataclass
class HarbourState:
    """What the harbour env (or a replay) hands the adapters at one control tick; env-local frame."""
    tick: int                               # control tick of the harbour episode this state belongs to
    pos_xy: np.ndarray                      # estimated COM position
    yaw: float                              # true heading
    body_vel: np.ndarray                    # (surge, sway, yaw rate) estimate
    rays: np.ndarray                        # estimated ray ranges (m)
    ray_fan: RayFan = field(default_factory=RayFan)
    obstacle_centers: Optional[np.ndarray] = None   # for re-computing rays when the fan differs
    obstacle_radii: Optional[np.ndarray] = None
    stage_flag: int = 0                     # harbour phase flag: 0 departure, 1 transit, 2 docking, 3 complete

    def speed(self):
        return float(np.hypot(self.body_vel[0], self.body_vel[1]))


class RayFanMismatch(ValueError):
    pass


def check_ray_fan(harbour_fan: RayFan, spec: C.PolicySpec, tol=1.0e-9):
    """Task sheet: "36 根测距线先核角度和量程是否一致" -> (ok, differences)."""
    diffs = {}
    if int(harbour_fan.count) != int(spec.ray_count):
        diffs["count"] = (harbour_fan.count, spec.ray_count)
    if abs(float(harbour_fan.max_range_m) - float(spec.ray_max_range_m)) > tol:
        diffs["max_range_m"] = (harbour_fan.max_range_m, spec.ray_max_range_m)
    if abs(float(harbour_fan.angle0)) > tol:
        diffs["angle0"] = (harbour_fan.angle0, 0.0)
    return not diffs, diffs


# ---------------------------------------------------------------------------------------------- ray frames
class FrameBuffer:
    """obs_frames > 1 (moving basin only; every policy of the record has obs_frames 1): the policy's own older ray
    frames, `frames - 1` extra blocks of 36 numbers after the 42 (+ clock).  Filled with the first frame at takeover.
    SIMPLIFIED: older frames are the raw older ranges, not re-projected into the current pose (the env's RayFrames
    re-projects; not needed while obs_frames is 1)."""

    def __init__(self, frames, offset_ticks, ray_count, max_range_m):
        if int(frames) not in (1, 3):
            raise ValueError("obs_frames must be 1 or 3 (got %r)" % (frames,))
        self.frames, self.offset, self.n, self.max_range = int(frames), int(offset_ticks), int(ray_count), float(max_range_m)
        self.hist = []                      # [(tick, rays)]
        self.first = None

    def reset(self, tick, rays):
        self.first = np.asarray(rays, dtype=np.float64).copy()
        self.hist = [(tick, self.first)]

    def push(self, tick, rays):
        if self.first is None:
            self.reset(tick, rays)
        elif not self.hist or self.hist[-1][0] != tick:
            self.hist.append((tick, np.asarray(rays, dtype=np.float64).copy()))
        keep = tick - (self.frames - 1) * self.offset - 1
        while len(self.hist) > 1 and self.hist[1][0] <= keep:
            self.hist.pop(0)

    def observe(self, tick):
        if self.frames == 1:
            return np.zeros(0)
        out = []
        for k in range(1, self.frames):
            want = tick - k * self.offset
            frame = self.first
            for t, r in self.hist:
                if t <= want:
                    frame = r
            out.append(frame / self.max_range)
        return np.concatenate(out)


# ---------------------------------------------------------------------------------------------- the adapter
@dataclass
class Takeover:
    segment: int
    tick: int
    pos_xy: tuple
    yaw: float
    speed_mps: float
    end_xy: tuple
    route_length_m: float
    d0_m: float
    lines: dict
    reached: float = 0.0
    n_frames_filled: int = 0


class SegmentAdapter:
    """Frozen sub-policy `spec` driving harbour segment `segment` (0 exit, 1 field, 2 dock)."""

    def __init__(self, spec: C.PolicySpec, segment: int, geom: G.HarbourGeometry, *, normalizer=None, policy=None,
                 kext=None, hull_vertices=None, u_top=C.U_TOP_MPS, r_max=C.R_MAX_RPS, tree_dir=None,
                 frame_offset_ticks=12, hide_rays_behind_x=None,
                 hide_rays_ahead_x=None):
        self.spec, self.segment, self.geom = spec, int(segment), geom
        self.normalizer = normalizer
        self.policy = policy
        tree_dir = tree_dir or C.TREE_DIRS[spec.tree_key]
        self.kext = kext or G.kext_table(spec.kext_table, tree_dir)
        self.u_top, self.r_max = float(u_top), float(r_max)
        self.speed_div, self.yaw_div = O.divisors(spec.speed_norm, spec.yawrate_norm, self.u_top, self.r_max)
        # docking only, off (None) by default: a ray whose hit point lies at harbour x <= this value reads maximum range.
        # The docking task has open water behind the boat; the harbour has the field pillars there.
        self.hide_rays_behind_x = None if hide_rays_behind_x is None else float(hide_rays_behind_x)
        if self.hide_rays_behind_x is not None and spec.carrier != "docking":
            raise ValueError("hide_rays_behind_x is for the docking adapter only")
        # reach only, off (None) by default: a ray whose hit point lies at harbour x > this value reads maximum range.
        # The reach task has no obstacles at all; on the exit leg the field pillars already show ahead.
        self.hide_rays_ahead_x = None if hide_rays_ahead_x is None else float(hide_rays_ahead_x)
        if self.hide_rays_ahead_x is not None and (spec.key != "reach" or self.segment != 0):
            raise ValueError("hide_rays_ahead_x is for the reach adapter on the exit leg only")
        self.hold = int(spec.hold_ticks)
        if C.CONTROL_HZ % int(spec.decision_hz) or C.CONTROL_HZ // int(spec.decision_hz) != self.hold:
            raise ValueError("decision_hz %r and hold_ticks %r of %s do not agree" % (spec.decision_hz, spec.hold_ticks, spec.key))
        self.memory = None
        if spec.carrier == "docking":
            if hull_vertices is None:
                raise ValueError("a docking adapter needs the hull polygon (journal vessel footprint)")
            self.memory = O.BerthMemory(geom, hull_vertices)
        self.frames = FrameBuffer(spec.obs_frames, frame_offset_ticks, spec.ray_count, spec.ray_max_range_m)
        self.takeover_record: Optional[Takeover] = None
        self.end_xy = None
        self.lines = None
        self.d0 = None
        self.t0_tick = None
        self.reached = 0.0
        self.held = None
        self.log = []
        self._last_obs = None

    # ---------------------------------------------------------------- takeover
    def takeover(self, state: HarbourState, end_xy=None, clock_route_m=None, d0_m=None):
        """Restart everything the small task restarts at its episode start, on THIS segment's route."""
        self.end_xy = np.asarray(end_xy if end_xy is not None else G.virtual_end(self.segment, self.geom), dtype=np.float64)
        pos = np.asarray(state.pos_xy, dtype=np.float64)
        route = float(np.hypot(*(self.end_xy - pos)))
        if not route > 1.0e-6:
            raise ValueError("takeover at the segment end point (route length %r)" % route)
        route = float(clock_route_m) if clock_route_m is not None else route       # fortress: route the clock is built on
        self.lines = O.episode_lines(route, k_standard=self.kext["k_standard"], k_extreme=self.kext["k_extreme"],
                                     u_top_mps=self.u_top, dwell_s=self.spec.dwell_s)
        self.d0 = float(d0_m) if d0_m is not None else float(np.hypot(*(self.end_xy - pos)))   # remaining-distance denominator
        self.t0_tick = int(state.tick)
        self.reached = 0.0                  # "已到达" latch
        self.held = None
        self.log = []
        rays = self._rays(state)
        self.frames.reset(self.t0_tick, rays)
        if self.memory is not None:
            self.memory.reset(pos)
        self.takeover_record = Takeover(self.segment, self.t0_tick, tuple(pos), float(state.yaw), state.speed(),
                                        tuple(self.end_xy), route, self.d0, dict(self.lines), 0.0,
                                        self.spec.obs_frames - 1)
        return self.takeover_record

    # ---------------------------------------------------------------- rays
    def _rays(self, state: HarbourState):
        ok, diffs = check_ray_fan(state.ray_fan, self.spec)
        if ok:
            rays = np.clip(np.asarray(state.rays, dtype=np.float64), 0.0, self.spec.ray_max_range_m)
            if self.hide_rays_behind_x is not None:
                hit_x = float(state.pos_xy[0]) + rays * np.cos(O.fan_angles(state.yaw, self.spec.ray_count))
                rays = np.where(hit_x <= self.hide_rays_behind_x, self.spec.ray_max_range_m, rays)
            if self.hide_rays_ahead_x is not None:
                hit_x = float(state.pos_xy[0]) + rays * np.cos(O.fan_angles(state.yaw, self.spec.ray_count))
                rays = np.where(hit_x > self.hide_rays_ahead_x, self.spec.ray_max_range_m, rays)
            return rays
        if state.obstacle_centers is None:
            raise RayFanMismatch("harbour ray fan differs from %s's (%r) and the state carries no obstacle table to "
                                 "recompute from" % (self.spec.key, diffs))
        return O.ray_ranges(state.pos_xy, state.yaw, state.obstacle_centers, state.obstacle_radii,
                            self.spec.ray_max_range_m, self.spec.ray_count)

    # ---------------------------------------------------------------- observation
    def clock(self, tick):
        t = (int(tick) - self.t0_tick) * C.CONTROL_DT_S
        return O.clock_features(t, self.lines["standard_time_s"], self.lines["extreme_time_s"])

    def observe(self, state: HarbourState, advance_memory=True):
        """The policy's own raw observation (float32, spec.obs_dim numbers) and a small diagnostics dict."""
        if self.t0_tick is None:
            raise RuntimeError("observe() before takeover()")
        spec = self.spec
        rays = self._rays(state)
        t_s = (int(state.tick) - self.t0_tick) * C.CONTROL_DT_S
        extras = {}
        if spec.carrier == "hazard_nav":
            base = O.hazard_nav_obs(pos_xy=state.pos_xy, yaw=state.yaw, body_vel=state.body_vel, rays=rays,
                                    goal_xy=self.end_xy, d0_m=self.d0, speed_div=self.speed_div, yaw_div=self.yaw_div,
                                    ray_max_range_m=spec.ray_max_range_m)
            parts = [base]
        elif spec.carrier == "docking":
            base = O.docking_base_obs(pos_xy=state.pos_xy, yaw=state.yaw, body_vel=state.body_vel, rays=rays,
                                      berth_xy=self.end_xy, berth_heading=self.geom.berth_heading,
                                      speed_div=self.speed_div, ray_max_range_m=spec.ray_max_range_m)
            entered, hold = (self.memory.step(state.pos_xy, state.yaw, state.body_vel, t_s) if advance_memory
                             else (float(self.memory.entered), 0.0))
            parts = [base, np.array((entered, hold))]
            extras.update(self._rear_rays(state, rays))
        else:
            raise NotImplementedError("no harbour adapter for carrier %r (registered for the width table only)" % spec.carrier)
        if spec.clock:
            parts.append(self.clock(state.tick))
        if spec.dock_motion:
            parts.append(O.dock_motion_features(state.body_vel, self.u_top, self.r_max))
        if spec.obs_frames != 1:
            self.frames.push(int(state.tick), rays)
            parts.append(self.frames.observe(int(state.tick)))
        vec = O.to_float32(np.concatenate(parts))
        if vec.size != spec.obs_dim:
            raise AssertionError("%s observation has %d numbers, expected %d" % (spec.key, vec.size, spec.obs_dim))
        self._last_obs = vec
        return vec, extras

    @staticmethod
    def _rear_rays(state, rays):
        """The docking segment's rays see the field pillars behind the boat (the harbour has them, the dock task did not):
        fed as they are, only counted (rays pointing into the rear half-plane that hit something inside the range)."""
        n = len(rays)
        ang = np.arange(n) * (2.0 * math.pi / n)
        rear = np.cos(ang) < 0.0
        hit = rays < state.ray_fan.max_range_m - 1.0e-9
        k = int(np.count_nonzero(rear & hit))
        return {"rear_rays_hit": k, "rear_min_range_m": float(rays[rear].min()) if k else None}

    # ---------------------------------------------------------------- action
    def is_decision_tick(self, tick):
        return (int(tick) - self.t0_tick) % self.hold == 0

    def act_from_obs(self, vec):
        """raw observation -> action.  A policy object with `.act(raw)` (LoadedPolicy, TorchRunner) normalises itself; a
        plain callable gets the frozen normaliser's output (or the raw vector when no normaliser is set)."""
        if hasattr(self.policy, "act"):
            return self.policy.act(vec)
        return self.policy(self.normalizer(vec) if self.normalizer is not None else vec)

    def step(self, state: HarbourState):
        """One control tick: update the memories, and on this policy's own decision grid (ticks t0, t0 + 6, ...) compute a
        new action; in between the last action is held.  Returns the action (float32 [2])."""
        if self.t0_tick is None:
            raise RuntimeError("step() before takeover()")
        vec, extras = self.observe(state)
        if self.held is None or self.is_decision_tick(state.tick):
            if self.policy is None:
                raise RuntimeError("adapter %s has no policy (stub); pass policy=" % self.spec.key)
            action = np.asarray(self.act_from_obs(vec), dtype=np.float32).reshape(-1)
            if action.size != self.spec.action_dim:
                raise ValueError("policy returned %d action numbers, %s expects %d" % (action.size, self.spec.key, self.spec.action_dim))
            self.held = np.clip(action, -1.0, 1.0)
            entry = {"tick": int(state.tick), "action": self.held.tolist()}
            entry.update(extras)
            self.log.append(entry)
        return self.held.copy()
