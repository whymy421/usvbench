"""Calm-twin placement (owner decision 15, 2026-11-18; placement rule ``calm_twin_v1``).

EVALUATION: the calm cell (same key, same controller, same release) records the vessel's 10 Hz trajectory and
writes it as a sidecar file (TwinRecorder + write_sidecar). The hazard cell loads it (load_sidecar, refusing a
missing file or any hash / key / controller / release / task / vessel / seed mismatch) and, at the trigger, places
the hazard on the controller's OWN calm path: dynamic - the intruder's disc first touches the twin hull exactly
T_k after the trigger (twin pose at t_trigger + T_k, the D7 class / speed construction at that pose, start back-
propagated on the intruder's straight line, first contact verified numerically on the moving twin hull);
appearing - the cylinder is placed so that the twin hull first touches it exactly tau_k after the trigger (centre
on the line of the twin's relative motion at t + tau_k, lateral offset delta, first contact verified numerically).
Trigger timing, per-dose window, hull edge, seconds dose, terrain validity, mirror fallback and NA rules are the
stage-1b ones. Before every release the live state is compared with the twin at every 10 Hz sample tick (tolerance
stamped); a mismatch, a refused sidecar or a missing row is a stamped class (4), never a silent fallback; a twin that
ends (goal / timeout / collision) before t_trigger + dose is "twin_ends_before_conflict" (not deliverable).
TRAINING keeps the online 2 s predictor (bridge placement "predict").

Sidecar file (JSON, ASCII, refuses to overwrite):
  {"schema": SCHEMA, "meta": {task, vessel_id, eval_seed, controller, release, physics_dt_s, decimation,
   every_control_steps}, "rows": {"<env>/<episode>": {"key": [seed, env, episode], "samples": [[tick, x, y, yaw,
   speed], ...], "end": {"reason", "tick"}}}, "row_sha256": {...}, "sha256": <over meta + row digests>}
Samples: the reset pose (tick 0) and the pose after every 6th control step (10 Hz), env-local COM, true state.
"""
import hashlib
import json
import math
from pathlib import Path

from ..dynamic.geometry import point_clearance, rounded_box_entry, to_body, to_world
from ..dynamic.kinematics import wrap
from ..dynamic.model import Pose
from . import core

SCHEMA = "usvbench.sa_calm_twin/1"
PLACEMENT_RULE = "calm_twin_v1"
EVERY_CONTROL_STEPS = core.SIDECAR_EVERY_CONTROL_STEPS          # 10 Hz at 60 Hz control
STATE_TOL_M = 1e-6                                              # live vs twin position tolerance (stamped)
STATE_TOL_RAD = 1e-6                                            # live vs twin heading tolerance (stamped)
META_FIELDS = ("task", "vessel_id", "eval_seed", "controller", "release", "physics_dt_s", "decimation",
               "every_control_steps")


class TwinRefused(ValueError):
    """The sidecar cannot be used (stamped reason)."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def row_sha256(row):
    return hashlib.sha256(_canon(row).encode("ascii")).hexdigest()


def file_sha256(meta, row_digests):
    return hashlib.sha256(_canon({"meta": meta, "row_sha256": row_digests}).encode("ascii")).hexdigest()


def row_id(env, episode):
    return "%d/%d" % (int(env), int(episode))


# ---------------------------------------------------------------------------------------------- recorder --
class TwinRecorder:
    """Records the calm cell's 10 Hz trajectory per row (call order as the SA bridge: reset_row, control after
    every control step, finish_row at the episode end)."""

    def __init__(self, meta):
        missing = [k for k in META_FIELDS if k not in meta]
        if missing:
            raise ValueError("twin meta lacks %s" % missing)
        self.meta = dict(meta)
        self.live = {}
        self.rows = {}

    def reset_row(self, env, key, pose0):
        self.live[int(env)] = {"key": [int(key[0]), int(key[1]), int(key[2])], "n": 0,
                               "samples": [[0, float(pose0.x), float(pose0.y), float(pose0.yaw),
                                            float(pose0.speed)]]}

    def control(self, env, tick, pose):
        r = self.live[int(env)]
        r["n"] += 1
        if r["n"] % EVERY_CONTROL_STEPS == 0:
            r["samples"].append([int(tick), float(pose.x), float(pose.y), float(pose.yaw), float(pose.speed)])

    def finish_row(self, env, reason, tick):
        r = self.live.pop(int(env))
        rid = row_id(r["key"][1], r["key"][2])
        if rid in self.rows:
            raise ValueError("twin row %s recorded twice" % rid)
        self.rows[rid] = {"key": r["key"], "samples": r["samples"], "end": {"reason": str(reason), "tick": int(tick)}}
        return self.rows[rid]


def sidecar_document(meta, rows):
    """(document, canonical ASCII text) of a sidecar; write_sidecar writes exactly this text (stage 1d: the
    evaluators publish the same text through their certificate exit guard)."""
    digests = {rid: row_sha256(row) for rid, row in sorted(rows.items())}
    doc = {"schema": SCHEMA, "meta": dict(meta), "rows": dict(sorted(rows.items())), "row_sha256": digests,
           "sha256": file_sha256(dict(meta), digests)}
    return doc, _canon(doc)


def write_sidecar(path, meta, rows):
    path = Path(path)
    doc, text = sidecar_document(meta, rows)
    with open(path, "x", encoding="ascii") as fo:
        fo.write(text)
    return doc["sha256"]


def load_sidecar(path, expect):
    """TwinBook of a sidecar; TwinRefused(reason) for a missing / unreadable file, a hash mismatch, or any meta
    field of ``expect`` that differs. Never falls back."""
    path = Path(path) if path is not None else None
    if path is None or not path.is_file():
        raise TwinRefused("sidecar_missing")
    try:
        doc = json.loads(path.read_text(encoding="ascii"))
    except (OSError, ValueError, UnicodeDecodeError):
        raise TwinRefused("sidecar_unreadable") from None
    if doc.get("schema") != SCHEMA:
        raise TwinRefused("sidecar_schema")
    meta, rows = doc.get("meta") or {}, doc.get("rows") or {}
    digests = {rid: row_sha256(row) for rid, row in sorted(rows.items())}
    if digests != doc.get("row_sha256") or file_sha256(meta, digests) != doc.get("sha256"):
        raise TwinRefused("sidecar_hash_mismatch")
    for k, v in expect.items():
        if meta.get(k) != v:
            raise TwinRefused("sidecar_meta_mismatch:%s" % k)
    return TwinBook(meta, rows, doc["sha256"])


class TwinBook:
    def __init__(self, meta, rows, sha256):
        self.meta, self.rows, self.sha256 = dict(meta), dict(rows), sha256

    def row(self, key):
        """(row, reason): the row of key (eval_seed, env, episode) or (None, stamped reason)."""
        r = self.rows.get(row_id(key[1], key[2]))
        if r is None:
            return None, "twin_row_missing"
        if list(r["key"]) != [int(key[0]), int(key[1]), int(key[2])]:
            return None, "twin_row_key_mismatch"
        return r, None


# -------------------------------------------------------------------------------------------- motion --
class TwinMotion:
    """The twin's path from a release tick on (t in seconds after the release; piecewise-linear interpolation of
    the 10 Hz samples, heading by the shortest arc). Interface of core.Motion: x, y, U, chi0, chi(t), pose(t),
    com(t), path_points(t_end), stamp(); omega None; end_s = the twin's last sample after the release."""

    omega = None

    def __init__(self, row, physics_dt_s, release_tick, x, y):
        self.samples = row["samples"]
        self.dt = float(physics_dt_s)
        self.t0_tick = int(release_tick)
        self.x, self.y = float(x), float(y)
        self.ticks = [s[0] for s in self.samples]
        self.end_s = (self.ticks[-1] - self.t0_tick) * self.dt
        self.U = self.speed(0.0)
        self.chi0 = self.chi(0.0)

    def _seg(self, t):
        tick = self.t0_tick + t / self.dt
        lo, hi = 0, len(self.ticks) - 1
        if tick <= self.ticks[0]:
            return 0, 0.0
        if tick >= self.ticks[-1]:
            return max(len(self.ticks) - 2, 0), 1.0
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.ticks[mid] <= tick:
                lo = mid
            else:
                hi = mid
        a, b = self.ticks[lo], self.ticks[lo + 1]
        return lo, (tick - a) / (b - a)

    def pose(self, t):
        i, f = self._seg(t)
        a = self.samples[i]
        b = self.samples[min(i + 1, len(self.samples) - 1)]
        return Pose(a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), wrap(a[3] + f * wrap(b[3] - a[3])),
                    a[4] + f * (b[4] - a[4]))

    def com(self, t):
        q = self.pose(t)
        return q.x, q.y

    def _segment(self, t):
        i, _ = self._seg(t)
        a = self.samples[i]
        b = self.samples[min(i + 1, len(self.samples) - 1)]
        span = (b[0] - a[0]) * self.dt
        return a, b, span

    def chi(self, t):
        a, b, _ = self._segment(t)
        dx, dy = b[1] - a[1], b[2] - a[2]
        if dx == 0.0 and dy == 0.0:
            return a[3]
        return math.atan2(dy, dx)

    def speed(self, t):
        a, b, span = self._segment(t)
        return math.hypot(b[1] - a[1], b[2] - a[2]) / span if span > 0.0 else 0.0

    def path_points(self, t_end, n=None):
        t_end = min(float(t_end), self.end_s)
        pts = [self.com(0.0)]
        for s in self.samples:
            ts = (s[0] - self.t0_tick) * self.dt
            if 0.0 < ts < t_end:
                pts.append((s[1], s[2]))
        pts.append(self.com(t_end))
        return pts

    def stamp(self):
        return {"model": PLACEMENT_RULE, "release_tick": self.t0_tick, "x": self.x, "y": self.y, "U": self.U,
                "chi0": self.chi0, "twin_end_s": self.end_s, "samples": len(self.samples)}


def twin_state_deviation(row_samples_by_tick, tick, pose):
    """(dpos_m, dyaw_rad) of the live pose against the twin sample at the same tick; None if no sample there."""
    s = row_samples_by_tick.get(int(tick))
    if s is None:
        return None
    return math.hypot(pose.x - s[1], pose.y - s[2]), abs(wrap(pose.yaw - s[3]))


# --------------------------------------------------------------------------------------------- placement --
def place_dynamic_twin(p, motion, klass, multiple, T):
    """Hull-first-contact at exactly T on the twin path (contact geometry of the D7 class at the twin pose at T,
    translational relative velocity at T; start back-propagated). residual_s None until self_check_dynamic."""
    if T > motion.end_s:
        return {"ok": False, "reason": "twin_ends_before_conflict"}
    pt = motion.pose(T)
    base = core.place_dynamic(p, pt.x, pt.y, pt.yaw, motion.chi(T), motion.speed(T), klass, multiple, T)
    if not base["ok"]:
        return base
    cx, cy = base["contact_xy"]
    vx, vy = base["velocity_xy"]
    sx, sy = cx - vx * T, cy - vy * T
    r = base["radius_m"]
    rng = math.hypot(sx - motion.x, sy - motion.y)
    out = dict(base)
    out.update({"model": PLACEMENT_RULE, "start_xy": [sx, sy], "self_check_tau_s": None, "residual_s": None,
                "dcpa_m": None, "range_com_m": rng, "range_edge_m": rng - r,
                "start_hull_xy": list(to_body(sx, sy, motion.pose(0.0))), "twin_pose_at_contact":
                [pt.x, pt.y, pt.yaw], "twin_speed_at_contact_mps": motion.speed(T)})
    return out


def place_appearing_twin(p, motion, psi_actual, tau, radius_m, delta_m):
    """Cylinder first touched by the twin hull exactly tau after the release: in the hull frame at tau the
    cylinder approaches with the relative velocity -v_twin(tau) on a line offset delta from the COM; its centre at
    touch = the rounded-box entry point; world centre via the twin pose at tau. residual_s None until
    self_check_appearing."""
    if tau > motion.end_s:
        return {"ok": False, "reason": "twin_ends_before_conflict"}
    pt = motion.pose(tau)
    u = motion.speed(tau)
    if not u > 1e-9:
        return {"ok": False, "reason": "not_closing"}
    beta = wrap(motion.chi(tau) - pt.yaw)
    wx, wy = -u * math.cos(beta), -u * math.sin(beta)              # cylinder velocity relative to the hull frame
    nx, ny = wx / u, wy / u
    f = p.footprint
    px, py = -ny * delta_m, nx * delta_m                             # line through COM + delta x normal
    back = f.reach_m + math.hypot(p.cx, p.cy) + radius_m + abs(delta_m) + 1.0
    entry = rounded_box_entry(px - nx * back - p.cx, py - ny * back - p.cy, nx, ny, p.hx, p.hy, radius_m)
    if not math.isfinite(entry):
        return {"ok": False, "reason": "geometry_residual"}
    qx, qy = px - nx * back + nx * entry, py - ny * back + ny * entry
    cxw, cyw = to_world(qx, qy, pt)
    own = Pose(motion.x, motion.y, float(psi_actual), motion.U)
    gap = point_clearance(cxw, cyw, own, f) - radius_m
    bxh, byh = to_body(cxw, cyw, own)
    return {"ok": True, "model": PLACEMENT_RULE, "center_xy": [cxw, cyw], "radius_m": float(radius_m),
            "delta_m": float(delta_m), "headway_nominal_s": float(tau), "gap_nominal_m": gap, "gap_realized_m": gap,
            "residual_m": 0.0, "self_check_tau_s": None, "residual_s": None, "along_cog_m": None,
            "bearing_rad": math.atan2(byh, bxh), "beta_rad": wrap(motion.chi0 - float(psi_actual)),
            "closing_speed_mps": motion.U * math.cos(wrap(math.atan2(byh, bxh))),
            "twin_pose_at_contact": [pt.x, pt.y, pt.yaw], "twin_speed_at_contact_mps": u}


def self_check(p, motion, placed, nominal_s):
    """Numeric first contact of the placement with the moving twin hull (moving disc for dynamic, static
    cylinder for appearing); fills self_check_tau_s / residual_s."""
    if placed.get("residual_s") is not None:
        return placed
    if "start_xy" in placed:
        start, vel = placed["start_xy"], placed["velocity_xy"]
    else:
        start, vel = placed["center_xy"], (0.0, 0.0)
    tau = core.first_contact_time(p, motion, start, vel, placed["radius_m"], 1.02 * nominal_s + 0.05)
    placed["self_check_tau_s"] = tau
    placed["residual_s"] = abs(tau - nominal_s) if math.isfinite(tau) else math.inf
    return placed


def validity_appearing_twin(p, terrain, motion, placed):
    """validity_appearing_v2 with the own path to contact = the twin path up to tau (no gap rule: the dose is
    the time to first contact on the twin path; residual_s checked by the caller after every other check)."""
    reasons, info = [], {}
    if not placed["ok"]:
        return [placed["reason"]], info
    (cx, cy), r = placed["center_xy"], placed["radius_m"]
    hw = 0.5 * p.beam_m
    if not core._inside(terrain.bounds, cx, cy, r):
        reasons.append("outside_domain")
    if any(math.hypot(cx - o.x, cy - o.y) - r - o.radius < hw for o in terrain.statics):
        reasons.append("static_clearance")
    reasons += core._region_reasons(p, terrain, cx, cy, r)
    if core.path_enters_goal(terrain, motion.path_points(placed["headway_nominal_s"])):
        reasons.append("conflict_after_goal")
    if terrain.natives:
        from ..appearing.placement import native_sweep_clearance
        if any(native_sweep_clearance(n, cx, cy, r) < hw for n in terrain.natives):
            reasons.append("native_sweep")
    y_esc = p.hy + r + max(core.ESCAPE_CLEARANCE_BEAMS * p.beam_m, core.ESCAPE_MIN_CLEARANCE_M)
    side = core.escape_side(p, terrain, motion.x, motion.y, motion.chi0, max(motion.U, core.U_FLOOR_MPS), (cx, cy),
                            y_esc)
    info["escape_side"] = side
    if side is None:
        info["brake_clear"] = core.brake_path_clear(p, terrain, motion.x, motion.y, motion.chi0, motion.U)
        if not info["brake_clear"]:
            reasons.append("escape_envelope")
    if not core._los_clear(terrain, motion.x, motion.y, cx, cy):
        reasons.append("no_line_of_sight")
    return reasons, info


__all__ = ["SCHEMA", "PLACEMENT_RULE", "TwinRefused", "TwinRecorder", "TwinBook", "TwinMotion", "write_sidecar",
           "sidecar_document",
           "load_sidecar", "place_dynamic_twin", "place_appearing_twin", "self_check", "validity_appearing_twin",
           "twin_state_deviation", "row_sha256"]
