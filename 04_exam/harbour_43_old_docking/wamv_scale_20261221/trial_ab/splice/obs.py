"""Observation builders of the sub-policies, in numpy, from a harbour-side state.  Each one mirrors the small task's own
`_journal_get_observations` (file and line in the docstring) so that the same relative geometry gives the same numbers;
splice/checks.py compares them against the real code of the trees (check 1).

All angles in radians, all lengths in metres, float64 internally; `build` results are cast to float32 like the env's.
"""
from __future__ import annotations

import math

import numpy as np

from . import config as C


# ---------------------------------------------------------------------------------------------- rays
def fan_angles(yaw, ray_count=C.RAY_COUNT, angle0=0.0):
    """World angle of ray k: yaw + angle0 + 2 pi k / n (bow = ray 0, counter-clockwise; hazard_nav_env.py:721-723,
    journal_kernels.fan_angles)."""
    return yaw + angle0 + np.arange(int(ray_count), dtype=np.float64) * (2.0 * math.pi / int(ray_count))


def ray_ranges(origin_xy, yaw, centers, radii, max_range_m=C.RAY_MAX_RANGE_M, ray_count=C.RAY_COUNT, angle0=0.0):
    """Nearest forward hit of each ray on the circles (0 inside a circle, max range if none): the numpy twin of
    hazard_geometry.ray_circle_ranges / journal_kernels.ray_circle_ranges (same algebra)."""
    ang = fan_angles(yaw, ray_count, angle0)
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    radii = np.asarray(radii, dtype=np.float64).reshape(-1)
    if centers.shape[0] == 0:
        return np.full(int(ray_count), float(max_range_m))
    ux, uy = np.cos(ang)[:, None], np.sin(ang)[:, None]
    to = centers[None, :, :] - np.asarray(origin_xy, dtype=np.float64)[None, None, :]
    proj = ux * to[..., 0] + uy * to[..., 1]
    csq = to[..., 0] ** 2 + to[..., 1] ** 2
    rsq = (radii ** 2)[None, :]
    disc = proj * proj - (csq - rsq)
    root = np.sqrt(np.clip(disc, 0.0, None))
    inside = csq <= rsq
    entry = np.where(inside, 0.0, proj - root)
    valid = inside | ((disc >= 0.0) & (entry >= 0.0))
    hits = np.where(valid, entry, float(max_range_m))
    return np.minimum(hits.min(axis=1), float(max_range_m))


# ---------------------------------------------------------------------------------------------- clock
def episode_lines(route_length_m, *, k_standard, k_extreme, u_top_mps=C.U_TOP_MPS, dwell_s=0.0):
    """Referee lines of an episode of route length L (journal_referee_vnext.judge, uncapped v-next rule):
    T_d = L / U_top, T_std = k_std T_d + dwell, T_ext = k_ext T_d + dwell."""
    if not (route_length_m > 0.0 and math.isfinite(route_length_m)):
        raise ValueError("route length must be positive and finite (got %r)" % (route_length_m,))
    t_d = float(route_length_m) / float(u_top_mps)
    return {"route_length_m": float(route_length_m), "direct_run_time_s": t_d,
            "standard_time_s": float(k_standard) * t_d + float(dwell_s),
            "extreme_time_s": float(k_extreme) * t_d + float(dwell_s),
            "k_standard": float(k_standard), "k_extreme": float(k_extreme), "dwell_s": float(dwell_s)}


def clock_features(t_s, standard_s, extreme_s):
    """Spec 8 (ppo_vnext_a11.clock_features): [(T_std - t) / T_std in [-1, 1], (T_ext - t) / T_ext in [0, 1]]."""
    first = min(1.0, max(-1.0, (standard_s - t_s) / standard_s))
    second = min(1.0, max(0.0, (extreme_s - t_s) / extreme_s))
    return np.array((first, second), dtype=np.float64)


# ---------------------------------------------------------------------------------------------- body motion
def divisors(speed_norm, yawrate_norm, u_top=C.U_TOP_MPS, r_max=C.R_MAX_RPS):
    """(speed divisor, yaw-rate divisor) of the switches (ppo_vnext_a11_terms.speed_divisor / yaw_rate_divisor)."""
    sd = C.SPEED_SCALE_FIXED_MPS if speed_norm == "fixed2" else float(u_top)
    if yawrate_norm == "fixed":
        yd = C.YAW_RATE_SCALE_FIXED_RPS
    elif yawrate_norm == "vessel_rmax":
        yd = float(r_max)
    else:
        raise ValueError("unknown obs_yawrate_norm %r" % (yawrate_norm,))
    if speed_norm not in ("fixed2", "vessel_top"):
        raise ValueError("unknown obs_speed_norm %r" % (speed_norm,))
    return sd, yd


def body_motion(body_vel, speed_div, yaw_div):
    """[surge / speed_div, sway / speed_div, yaw rate / yaw_div] clipped to [-1, 1] (body_motion_features)."""
    v = np.asarray(body_vel, dtype=np.float64)
    return np.clip(np.array((v[0] / speed_div, v[1] / speed_div, v[2] / yaw_div)), -1.0, 1.0)


# ---------------------------------------------------------------------------------------------- hazard_nav (reach /
# forced crossing / scatter / ring)
def hazard_nav_obs(*, pos_xy, yaw, body_vel, rays, goal_xy, d0_m, speed_div, yaw_div,
                   ray_max_range_m=C.RAY_MAX_RANGE_M):
    """HazardNav v3 layout, 42 numbers (hazard_nav_env.py:4067-4109):
        dot, cross, distance / d0 (clip 0..1), surge, sway, yaw rate (clip +-1), 36 rays / max range.
    dot / cross: bow unit vector against the unit vector to the goal; the position is the estimate, the bow is true."""
    pos = np.asarray(pos_xy, dtype=np.float64)
    to_goal = np.asarray(goal_xy, dtype=np.float64) - pos
    dist = float(np.hypot(to_goal[0], to_goal[1]))
    direction = to_goal / max(dist, 1.0e-6)
    fwd = np.array((math.cos(yaw), math.sin(yaw)))
    dot = float(fwd @ direction)
    cross = float(fwd[0] * direction[1] - fwd[1] * direction[0])
    dist_norm = min(1.0, max(0.0, dist / max(float(d0_m), 1.0e-6)))
    motion = body_motion(body_vel, speed_div, yaw_div)
    rays_norm = np.asarray(rays, dtype=np.float64) / float(ray_max_range_m)
    return np.concatenate(((dot, cross, dist_norm), motion, rays_norm))


# ---------------------------------------------------------------------------------------------- docking
def docking_base_obs(*, pos_xy, yaw, body_vel, rays, berth_xy, berth_heading, speed_div,
                     distance_scale_m=C.DOCK_DISTANCE_SCALE_M, ray_max_range_m=C.RAY_MAX_RANGE_M):
    """The 42 native docking numbers (docking_env.py:1745-1795), berth point and heading in the same frame as `pos_xy`:
        dot, cross (bow vs the direction to the berth point), distance / 25 m, dock_dot, dock_cross (bow vs berth
        heading), |v| / speed divisor (NOT clipped), 36 rays / max range."""
    pos = np.asarray(pos_xy, dtype=np.float64)
    rpos = np.asarray(berth_xy, dtype=np.float64) - pos
    dist = float(np.hypot(rpos[0], rpos[1]))
    direction = rpos / max(dist, 1.0e-6)
    heading = np.array((math.cos(yaw), math.sin(yaw)))
    dock = np.array((math.cos(berth_heading), math.sin(berth_heading)))
    dot = float(heading @ direction)
    cross = float(heading[0] * direction[1] - heading[1] * direction[0])
    dock_dot = float(heading @ dock)
    dock_cross = float(heading[0] * dock[1] - heading[1] * dock[0])
    v = np.asarray(body_vel, dtype=np.float64)
    speed_norm = float(np.hypot(v[0], v[1])) / float(speed_div)
    rays_norm = np.asarray(rays, dtype=np.float64) / float(ray_max_range_m)
    return np.concatenate(((dot, cross, dist / float(distance_scale_m), dock_dot, dock_cross, speed_norm), rays_norm))


def dock_motion_features(body_vel, u_top=C.U_TOP_MPS, r_max=C.R_MAX_RPS):
    """obs_dock_motion (a11_docking.dock_motion_obs): [surge / U_top, sway / U_top, yaw rate / r_max], clipped."""
    return body_motion(body_vel, float(u_top), float(r_max))


# ---------------------------------------------------------------------------------------------- berth memory
class BerthMemory:
    """The docking policy's two memory numbers (entered latch, hold fraction) -- the estimate-side contract instance
    `_jd_memory` of docking_env.py:1490-1524, here as the same rules the harbour oracle uses
    (harbor_journal.py:745-771): the latch sets when the COM crosses the mouth line inward with the hull inside the slip
    width, hold = clamp(dwell / hold_s, 0, 1) with dwell counted while latched AND contained AND within the position /
    heading / speed tolerances.  Starts at (0, 0) at every takeover."""

    def __init__(self, geom, hull_vertices):
        self.g = geom
        self.hull = np.asarray(hull_vertices, dtype=np.float64).reshape(-1, 2)
        self.entered = False
        self.hold_started = None
        self.prev_local = None
        self.dwell_s = 0.0

    def reset(self, pos_xy):
        self.entered, self.hold_started, self.dwell_s = False, None, 0.0
        self.prev_local = self._local(pos_xy)

    def _local(self, pos_xy):
        c, s = math.cos(self.g.berth_heading), math.sin(self.g.berth_heading)
        d = np.asarray(pos_xy, dtype=np.float64) - np.asarray(self.g.berth_xy, dtype=np.float64)
        return np.array((c * d[0] + s * d[1], -s * d[0] + c * d[1]))

    def _hull_local(self, local, yaw):
        rel = yaw - self.g.berth_heading
        c, s = math.cos(rel), math.sin(rel)
        v = self.hull
        return np.stack((local[0] + c * v[:, 0] - s * v[:, 1], local[1] + s * v[:, 0] + c * v[:, 1]), axis=1)

    def step(self, pos_xy, yaw, body_vel, t_s):
        local = self._local(pos_xy)
        prev = self.prev_local if self.prev_local is not None else local
        opening, half = self.g.slip_opening_x, self.g.slip_half_width
        rel = (yaw - self.g.berth_heading + math.pi) % (2.0 * math.pi) - math.pi
        sin_rel, cos_rel = math.sin(rel), math.cos(rel)
        dx = local[0] - prev[0]
        if (not self.entered) and prev[0] < opening <= local[0] and dx > 0.0:
            frac = (opening - prev[0]) / dx
            y_cross = prev[1] + frac * (local[1] - prev[1])
            half_ext = float(np.max(np.abs(sin_rel * self.hull[:, 0] + cos_rel * self.hull[:, 1])))
            lin_x = float(body_vel[0]) * math.cos(yaw) - float(body_vel[1]) * math.sin(yaw)
            lin_y = float(body_vel[0]) * math.sin(yaw) + float(body_vel[1]) * math.cos(yaw)
            inward = lin_x * math.cos(self.g.berth_heading) + lin_y * math.sin(self.g.berth_heading)
            if inward > 0.0 and cos_rel > 0.0 and abs(y_cross) + half_ext <= half:
                self.entered = True
        pts = self._hull_local(local, yaw)
        contained = bool(np.all((opening <= pts[:, 0]) & (pts[:, 0] <= self.g.slip_back_x) & (np.abs(pts[:, 1]) <= half)))
        dist = float(np.hypot(*(np.asarray(pos_xy, dtype=np.float64) - np.asarray(self.g.berth_xy))))
        lin_speed = float(np.hypot(body_vel[0], body_vel[1]))
        conj = (self.entered and contained and dist <= self.g.position_tolerance_m
                and abs(rel) <= self.g.heading_tolerance_rad and lin_speed <= self.g.speed_tolerance_mps)
        if conj:
            if self.hold_started is None:
                self.hold_started = t_s
            self.dwell_s = t_s - self.hold_started
        else:
            self.hold_started, self.dwell_s = None, 0.0
        self.prev_local = local
        return float(self.entered), float(min(1.0, max(0.0, self.dwell_s / self.g.hold_s)))


# ---------------------------------------------------------------------------------------------- path hazard (width only)
def path_hazard_obs(*, pos_xy, yaw, body_vel, rays, current_wp, next_wp, stage_norm, segment_length_max_m,
                    speed_div, yaw_div, ray_max_range_m=C.RAY_MAX_RANGE_M):
    """kinematic46 (path_hazard_env.py:1818-1859): [dot, cross, dist / segment_length_max] x current and next waypoint
    with the stage fraction between them, 36 rays, 3 body numbers = 46 (+ clock 2 = 48).  Registered for the width
    table; it is not a segment of scheme A / B."""
    pos = np.asarray(pos_xy, dtype=np.float64)
    fwd = np.array((math.cos(yaw), math.sin(yaw)))

    def channels(target):
        rel = np.asarray(target, dtype=np.float64) - pos
        d = float(np.hypot(rel[0], rel[1]))
        u = rel / max(d, 1.0e-6)
        return float(fwd @ u), float(fwd[0] * u[1] - fwd[1] * u[0]), d / float(segment_length_max_m)

    cur, nxt = channels(current_wp), channels(next_wp)
    return np.concatenate((cur, (float(stage_norm),), nxt, np.asarray(rays, dtype=np.float64) / float(ray_max_range_m),
                           body_motion(body_vel, speed_div, yaw_div)))


def to_float32(x):
    return np.asarray(x, dtype=np.float64).astype(np.float32)
