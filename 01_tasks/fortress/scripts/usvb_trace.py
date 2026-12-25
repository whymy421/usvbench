"""A06 (g77dev_32): per-step episode traces recorded INSIDE the official evaluators (format usvb-episode-trace-v2).

Built on the stage-1d trace tool (tools_32_hazv3/stage1d/record/usvtrace_core.py, format v1). What v2 adds
(PROPOSAL_safety_and_10k_20261125.md section 10, FAILMODE_system_20261126/README_A04_20261126.md section 4):
  * the TERMINAL control step is sampled before the env resets (v1 missed it): the per-step sample is taken right
    after the family's journal_dones(codes) call (journal_env_mixin.py:877-915), i.e. after the referee step and the
    completed-episode latch and BEFORE DirectRLEnv.step calls _reset_idx; the termination code of that step is kept;
  * per step: the referee's own clearance input of that step (swept static clearance, family twin step kwarg), the
    exact current hull-polygon clearance to the static disks, to the PHYSICAL hazards (intruder, appearing cylinder)
    and to the SENSOR-ONLY ghost targets (D7 visible but not physical) as separate columns; ground velocity
    (surge, sway, yaw rate) and the water velocity at the hull (current + filtered wave orbital velocity,
    HydroWrench.water_velocity_world of the step's last substep), so the water-relative velocity is derivable;
    the clamped command (env.actions) and the per-motor requested / commanded / delivered thrust
    (ThrusterOutput of the last substep); the referee collision and out-of-bounds inputs;
  * contact events: object (static slot / wall / intruder / appearing / unidentified), first contact step, and the
    normal approach speed at the contact point (hull point velocity incl. yaw rate minus the object velocity,
    projected on the contact normal) on the last sample BEFORE first contact and on the contact sample;
  * hazards: per sample which kinds are present; first presence (= trigger / release seen by the physics) and
    exposure seconds; the certificate's SA channel stamp (delivered, release time / tick, swept contact);
  * A02 time fields when the v-next referee is on (route length, frozen deadline, direct-run / standard / extreme
    time, on time / late), copied from the certificate record (cert_v3.referee_vnext_fields);
  * the certificate record itself (minus the bulky condition stamp), so failmode.py needs no certificate file.

OBSERVE ONLY. Nothing here writes an env tensor or calls an env method that changes state. The hooks are
instance-attribute wrappers that call the original first and return its result unchanged:
  env:  journal_dones (fallback _get_dones), the family referee twin's step (to read its inputs),
        _journal_publish_d7 / _journal_publish_appearing (to read the published hazard samples; a capture-only hook
        is installed when the family has no D7 hook);
  cert: after_reset, after_step, finish_episode, discard_episode (CertificateRun instance; every evaluator calls
        them in the same order: env.reset -> after_reset; per control step env.step -> after_step -> for each
        done env finish_episode or discard_episode).
Any recorder error is caught, printed loudly and recording stops; the evaluation itself never sees it.

SWITCH. Default ON. Environment variable USVB_TRACE = 0 / off / false / no turns it off; USVB_TRACE_DIR = folder
overrides the output folder (default: <certificate --out without .json>.traces/). The names deliberately avoid the
USVBENCH_ / OBS_ / WAVE_ / SPAWN_ prefixes: eval_protocol refuses those unless --allow-env and stamps them into the
certificate header, which would make the certificate differ between recording on and off. Recording on vs off
therefore leaves the certificate byte-identical (scripts/test_usvb_trace.py). The evaluators import this module
unconditionally (before CertificateRun), so header.code.loaded_modules is the same either way.

No torch import at module level (house rule: no torch before AppLauncher); the decoder is pure Python.

Trace document (json.gz, one per counted episode, <dir>/e<k:03d>_j<j:03d>.trace.json.gz, never overwritten):
  sample i = 0: the episode's start pose (after the reset); i = 1..N: the state after control step i, the last one
  (i = N) the terminal step. Columns are "qdelta" encoded: integers of value/scale, each the difference to the
  previous non-null value (null = missing / not applicable); decode_trace() restores floats.
"""
from __future__ import annotations

import gzip
import hashlib
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

TRACE_FORMAT = "usvb-episode-trace-v2"
INDEX_FORMAT = "usvb-trace-index-v1"
SWITCH_ENV = "USVB_TRACE"
DIR_ENV = "USVB_TRACE_DIR"
OFF_VALUES = ("0", "off", "false", "no")
TRACE_SUFFIX = ".traces"

# column name -> (scale, unit / meaning); qdelta-encoded floats
FLOAT_COLUMNS = (
    ("x", 1e-3, "m world, COM"), ("y", 1e-3, "m world, COM"), ("yaw", 1e-4, "rad world"),
    ("u", 1e-3, "m/s surge, ground velocity in body axes"), ("v", 1e-3, "m/s sway (port +), ground, body axes"),
    ("r", 1e-4, "rad/s yaw rate"),
    ("wx", 1e-3, "m/s water velocity at the hull, world x (current + filtered wave orbital; last substep)"),
    ("wy", 1e-3, "m/s water velocity at the hull, world y"),
    ("act_surge", 1e-4, "clamped command env.actions[:, 0] applied in this step (null at sample 0)"),
    ("act_yaw", 1e-4, "clamped command env.actions[:, 1]"),
    ("thr_req_p", 1e-2, "N port motor requested thrust (allocation of the command, before limits)"),
    ("thr_req_s", 1e-2, "N starboard requested thrust"),
    ("thr_cmd_p", 1e-2, "N port commanded thrust (after saturation, cap and fault gain = lag target)"),
    ("thr_cmd_s", 1e-2, "N starboard commanded thrust"),
    ("thr_del_p", 1e-2, "N port delivered thrust (after the motor lag stages)"),
    ("thr_del_s", 1e-2, "N starboard delivered thrust"),
    ("goal_x", 1e-3, "m world, env.target_pos"), ("goal_y", 1e-3, "m world"),
    ("clr_ref", 1e-3, "m, the referee's clearance input of this step (family twin step clearance kwarg: swept "
                      "static/contract clearance; null when the family passes none)"),
    ("clr_static", 1e-3, "m, exact hull-polygon clearance at this pose to the static disks of the storage "
                         "(recorder geometry; null = no static disk)"),
    ("clr_haz", 1e-3, "m, exact hull-polygon clearance to the PHYSICAL hazards (intruder, appearing cylinder); "
                      "null = none present"),
    ("clr_ghost", 1e-3, "m, hull-polygon clearance to SENSOR-ONLY ghost targets (visible, not physical); "
                        "null = none present"),
)
INT_COLUMNS = (
    ("code", "termination code returned by the referee this step (0 running; nonzero only at the terminal sample)"),
    ("coll", "referee collision input of this step (1 = contact latch: D7 / SA / appearing swept contact)"),
    ("oob", "referee out-of-bounds input of this step"),
    ("haz", "bitmask of hazards present: 1 physical intruder, 2 ghost (sensor-only), 4 appearing cylinder"),
    ("near_static", "slot of the nearest static disk (-1 none); walls are 1000 + wall index"),
    ("near_haz", "slot of the nearest physical hazard (-1 none)"),
)
KIND_CODES = {"static": 0, "intruder": 1, "intruder_ghost": 2, "appearing": 3, "wall": 4}
KIND_NAMES = {v: k for k, v in KIND_CODES.items()}
HAZ_BITS = {"intruder": 1, "intruder_ghost": 2, "appearing": 4}
TWIN_ATTRS = ("_journal_twin", "_jph_oracle", "_journal_oracle", "_jtwin", "_jd_oracle", "_oracle")
EVALUATOR_FAMILY = {"classical_planner_pid.py": "PID", "classical_baseline.py": "PID", "classical_harbour.py": "PID",
                    "eval_mppi.py": "MPPI", "eval_v6_frozen.py": "PPO"}
BOUNDS_ATTRS = ("_journal_bounds", "_jph_bounds", "_jbounds")
RECORD_DROP = ("conditions",)


# ------------------------------------------------------------------------------------------- encoding --
def _finite(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def qenc(values, scale):
    out, acc = [], 0
    for v in values:
        if not _finite(v):
            out.append(None)
            continue
        q = int(round(float(v) / scale))
        out.append(q - acc)
        acc = q
    return {"enc": "qdelta", "scale": scale, "d": out}


def qdec(col):
    if not isinstance(col, dict) or col.get("enc") != "qdelta":
        return col
    s, acc, res = float(col["scale"]), 0, []
    digits = max(0, int(round(-math.log10(s)))) + 2
    for d in col["d"]:
        if d is None:
            res.append(None)
        else:
            acc += d
            res.append(round(acc * s, digits))
    return res


# ------------------------------------------------------------------------------------------- geometry --
def _yaw(q):
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _poly_point(poly, px, py):
    """(signed distance of body-frame point to the polygon boundary, negative inside; closest boundary point)."""
    best, bx, by = math.inf, None, None
    inside = False
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        cx, cy = poly[(i + 1) % n]
        ex, ey = cx - ax, cy - ay
        ll = ex * ex + ey * ey
        t = 0.0 if ll <= 0 else max(0.0, min(1.0, ((px - ax) * ex + (py - ay) * ey) / ll))
        qx, qy = ax + t * ex, ay + t * ey
        d = math.hypot(px - qx, py - qy)
        if d < best:
            best, bx, by = d, qx, qy
        if (ay > py) != (cy > py):
            xint = ax + (py - ay) * (cx - ax) / (cy - ay)
            if px < xint:
                inside = not inside
    return (-best if inside else best), bx, by


def circle_clearance(pose, poly, cx, cy, r):
    """Signed clearance hull polygon (body frame, COM origin) at pose (x, y, yaw) to the disk (cx, cy, r), world."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = cx - x, cy - y
    bx, by = c * dx + s * dy, -s * dx + c * dy
    d, _, _ = _poly_point(poly, bx, by)
    return d - r


def contact_kinematics(pose, vel, poly, cx, cy, ovx=0.0, ovy=0.0):
    """Contact point on the hull closest to the disk centre, the normal (hull point -> centre) and the normal approach
    speed (hull point velocity incl. yaw rate minus the object velocity, along the normal; > 0 = closing)."""
    x, y, yaw = pose
    u, v, r = vel
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = cx - x, cy - y
    bx, by = c * dx + s * dy, -s * dx + c * dy
    d, qx, qy = _poly_point(poly, bx, by)
    if qx is None:
        return None
    px, py = x + c * qx - s * qy, y + s * qx + c * qy           # contact point, world
    nx, ny = cx - px, cy - py
    norm = math.hypot(nx, ny)
    if d < 0 or norm < 1e-12:                                    # centre inside the hull: use the COM direction
        nx, ny = dx, dy
        norm = math.hypot(nx, ny)
    if norm < 1e-12:
        return None
    nx, ny = nx / norm, ny / norm
    vx, vy = u * c - v * s, u * s + v * c                        # COM ground velocity, world
    rx, ry = px - x, py - y
    pvx, pvy = vx - r * ry, vy + r * rx                          # + omega x r
    approach = (pvx - ovx) * nx + (pvy - ovy) * ny
    return {"contact_point_xy": [round(px, 4), round(py, 4)], "contact_point_body_xy": [round(qx, 4), round(qy, 4)],
            "normal_xy": [round(nx, 5), round(ny, 5)], "normal_approach_speed_mps": round(approach, 5),
            "hull_point_velocity_xy": [round(pvx, 5), round(pvy, 5)], "object_velocity_xy": [round(ovx, 5),
                                                                                             round(ovy, 5)]}


def _static_clearance_batch(torch, poses, verts, centers, radii, mask):
    """[N] exact signed polygon-disk clearance (min over mask, +inf none) and [N] argmin slot (-1), host float64.
    poses [N,3] world (x, y, yaw); verts [V,2] body (closed convex or not); centers [N,M,2]; radii [N,M]."""
    n, m = radii.shape
    if m == 0:
        return torch.full((n,), math.inf, dtype=torch.float64), torch.full((n,), -1, dtype=torch.long)
    c, s = torch.cos(poses[:, 2]), torch.sin(poses[:, 2])
    rel = centers - poses[:, None, :2]
    bx = c[:, None] * rel[..., 0] + s[:, None] * rel[..., 1]
    by = -s[:, None] * rel[..., 0] + c[:, None] * rel[..., 1]
    p = torch.stack((bx, by), -1)[..., None, :]                   # [N,M,1,2]
    a = verts[None, None]                                         # [1,1,V,2]
    b = torch.roll(verts, -1, 0)[None, None]
    e = b - a
    ll = (e * e).sum(-1).clamp(min=1e-300)
    t = (((p - a) * e).sum(-1) / ll).clamp(0.0, 1.0)
    q = a + t[..., None] * e
    dist = torch.linalg.norm(p - q, dim=-1).amin(-1)              # [N,M]
    ay, cy = a[..., 1], b[..., 1]
    py, px = p[..., 1], p[..., 0]
    crosses = (ay > py) != (cy > py)
    denom = torch.where(cy - ay == 0, torch.ones_like(cy), cy - ay)
    xint = a[..., 0] + (py - ay) * (b[..., 0] - a[..., 0]) / denom
    inside = ((crosses & (px < xint)).sum(-1) % 2) == 1
    signed = torch.where(inside, -dist, dist) - radii
    signed = torch.where(mask, signed, torch.full_like(signed, math.inf))
    best, idx = signed.min(-1)
    idx = torch.where(torch.isfinite(best), idx, torch.full_like(idx, -1))
    return best, idx


# ---------------------------------------------------------------------------------------- env reading --
def _module_by_suffix(suffix):
    for name, mod in list(sys.modules.items()):
        if name.endswith(suffix) and mod is not None:
            return mod
    return None


def hull_polygon(base):
    """(polygon [[x, y], ...] body/COM frame, bow +x, source) of the referee footprint."""
    for attr in ("_journal_vertices", "_jd_hull"):
        hull = getattr(base, attr, None)
        if hull is not None:
            try:
                rows = hull.detach().cpu().tolist() if hasattr(hull, "detach") else list(hull)
                return [[float(p[0]), float(p[1])] for p in rows], "env." + attr
            except Exception:  # noqa: BLE001
                pass
    vehicle = getattr(getattr(base, "cfg", None), "vehicle", None)
    if vehicle is not None:
        mods = [sys.modules.get(type(base.cfg).__module__), _module_by_suffix("journal_cfg_v2")]
        for mod in mods:
            fn = getattr(mod, "vessel_record", None)
            if fn is None:
                continue
            try:
                poly = fn(vehicle).polygon_com_xy_m
                return [[float(p[0]), float(p[1])] for p in poly], "journal_cfg_v2.vessel_record(%r)" % vehicle
            except Exception:  # noqa: BLE001
                continue
    return None, "no footprint found"


def _host(t):
    if t is None:
        return None
    if hasattr(t, "detach"):
        return t.detach().cpu().tolist()
    return t


def _robot_vel(data):
    for name in ("root_com_vel_w", "root_vel_w", "root_link_vel_w"):
        v = getattr(data, name, None)
        if v is not None:
            return v
    return None


def _robot_pose(data, torch):
    pose = getattr(data, "root_link_pose_w", None)
    if pose is not None:
        return pose
    pos, quat = getattr(data, "root_pos_w", None), getattr(data, "root_quat_w", None)
    if pos is not None and quat is not None:
        return torch.cat((pos, quat), -1)
    return None


def _scene_static(base, k):
    """Per-episode scene description of env k (world frame), read once at the episode's start sample."""
    out = {"origin_xy": None, "goal_radius_m": None, "route_xy": [], "bounds_xy": None, "bounds_source": None,
           "hold": None, "dock": None, "gates": []}
    try:
        origin = _host(base.scene.env_origins[k])
        ox, oy = float(origin[0]), float(origin[1])
        out["origin_xy"] = [ox, oy]
    except Exception:  # noqa: BLE001
        return out
    radius = getattr(base, "goal_radius", None)
    if not isinstance(radius, (int, float)):
        radius = getattr(getattr(base, "cfg", None), "goal_radius", None)
    if isinstance(radius, (int, float)):
        out["goal_radius_m"] = float(radius)
    wps = getattr(base, "waypoints", None)
    if wps is not None:
        try:
            out["route_xy"] = [[float(p[0]) + ox, float(p[1]) + oy] for p in _host(wps[k])]
        except Exception:  # noqa: BLE001
            pass
    for name in BOUNDS_ATTRS:
        b = getattr(base, name, None)
        if b is None:
            continue
        try:
            row = [float(v) for v in _host(b[k])]
        except Exception:  # noqa: BLE001
            continue
        if len(row) == 4 and any(v != 0.0 for v in row):
            out["bounds_xy"] = [row[0] + ox, row[1] + ox, row[2] + oy, row[3] + oy]
            out["bounds_source"] = "%s (env-local x0,x1,y0,y1) + env origin" % name
            break
    hp = getattr(base, "hold_point", None)
    if hp is not None:
        try:
            p = _host(hp[k])
            rad = getattr(base, "_jradius", None)
            rad = float(_host(rad[k])) if rad is not None else getattr(getattr(base, "cfg", None), "hold_radius", None)
            out["hold"] = {"xy": [float(p[0]), float(p[1])], "radius_m": None if rad is None else float(rad)}
        except Exception:  # noqa: BLE001
            pass
    for point_name in ("dock_point", "berth_point"):
        dp = getattr(base, point_name, None)
        if dp is not None:
            try:
                p = _host(dp[k])
                dh = getattr(base, "dock_heading", None)
                out["dock"] = {"xy": [float(p[0]), float(p[1])], "heading_vec": None if dh is None else _host(dh[k]),
                               "source": point_name}
                break
            except Exception:  # noqa: BLE001
                pass
    gm, gn = getattr(base, "gate_midpoints", None), getattr(base, "gate_normals", None)
    if gm is not None and gn is not None:
        try:
            gh = getattr(base, "_jgate_half", None)
            ghr = None if gh is None else _host(gh[k])
            for i, (m, nrm) in enumerate(zip(_host(gm[k]), _host(gn[k]))):
                out["gates"].append({"mid_xy": [float(m[0]), float(m[1])], "normal": [float(nrm[0]), float(nrm[1])],
                                     "half_width_m": None if ghr is None or i >= len(ghr) else float(ghr[i])})
        except Exception:  # noqa: BLE001
            pass
    return out


def _sa_summary(rec):
    """Channel summary of the certificate's state-anchored stamp (same reading as usvrec_requests.episode_summary)."""
    sa = rec.get("sa_hazard")
    if not isinstance(sa, dict):
        return None
    chans = []
    for c in sa.get("channels") or []:
        rel = c.get("release") or {}
        placed = rel.get("placement") or {}
        ra = c.get("realized_after_release") or {}
        arming = c.get("arming") or {}
        chans.append({"family": c.get("family"), "dose": c.get("dose"), "assigned": c.get("assigned"),
                      "armed_time_s": arming.get("time_s"), "armed_tick": arming.get("tick"),
                      "arming_condition": arming.get("condition"),
                      "delivered": bool(c.get("delivered")), "not_delivered_class": c.get("not_delivered_class"),
                      "sub_reason": c.get("sub_reason"),
                      "release_time_s": rel.get("time_s") if rel else None,
                      "release_tick": rel.get("tick") if rel else None,
                      "placement_residual_s": placed.get("residual_s"),
                      "live_swept_contact": bool(ra.get("swept_contact_latched")) if c.get("delivered") else None,
                      "first_swept_contact_s": ra.get("first_swept_contact_s"),
                      "min_sampled_gap_m": ra.get("min_sampled_gap_m")})
    tw = sa.get("twin") or {}
    return {"placement": sa.get("placement"), "mode": sa.get("mode"), "twin_refusal": tw.get("reason"),
            "channels": chans}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str,
                                     allow_nan=True).encode("utf-8")).hexdigest()


def write_json_gz_new(path, doc):
    """Write a NEW .json.gz (never overwrite): <path>.partial first, then rename. Returns (raw bytes, file bytes)."""
    path = Path(path)
    if os.path.lexists(str(path)):
        raise FileExistsError(str(path))
    part = Path(str(path) + ".partial")
    raw = json.dumps(doc, separators=(",", ":"), sort_keys=True, allow_nan=True).encode("utf-8")
    with open(part, "xb") as f:
        with gzip.GzipFile(fileobj=f, mode="wb", compresslevel=6, mtime=0) as gz:
            gz.write(raw)
        f.flush()
        os.fsync(f.fileno())
    if os.path.lexists(str(path)):
        raise FileExistsError(str(path))
    os.rename(part, path)
    return len(raw), path.stat().st_size


def read_trace(path):
    with gzip.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


# ----------------------------------------------------------------------------------- episode buffer --
class _Episode:
    def __init__(self, k):
        self.k = k
        self.cols = {name: [] for name, _, _ in FLOAT_COLUMNS}
        self.ints = {name: [] for name, _ in INT_COLUMNS}
        self.tracks = {}            # (slot, source) -> [(i, kind, x, y, r)]
        self.static = None          # [[slot, x, y, r, kind]] at the start sample
        self.static_key = {}
        self.scene = None
        self.ended = False
        self.start_missing = False
        self.notes = []

    @property
    def n(self):
        return len(self.cols["x"])


class CellTracer:
    """Records every counted episode of one evaluation cell; see the module docstring."""

    def __init__(self, base, cert, trace_dir, meta, torch):
        self.base, self.cert, self.dir, self.meta, self.torch = base, cert, Path(trace_dir), dict(meta), torch
        self.n = int(base.num_envs)
        self.dt = None
        try:
            self.dt = float(getattr(cert, "control_step_s", None) or base.step_dt)
        except Exception:  # noqa: BLE001
            self.dt = None
        self.poly, self.poly_source = hull_polygon(base)
        self.verts = None if self.poly is None else torch.tensor(self.poly, dtype=torch.float64)
        self.buf = [None] * self.n
        self.pending = {}
        self.written, self.discarded, self.errors, self.inconsistent = [], 0, [], 0
        self.bytes_raw = self.bytes_file = 0
        self.alive = True
        self._in_finish = False
        self._ref = {}              # referee inputs of the current control step
        self._published = [dict() for _ in range(self.n)]    # env -> {slot: (x_local, y_local, r, phys, vis, chan)}
        self._twin_obj = None
        self._twin_attr = None
        self._start_c = None        # [N,M,2] host: static disk centres at each env's episode start
        self._codes_host = None
        self._started = False
        self.wall_time_s = 0.0
        self.samples_taken = 0

    # ---------------------------------------------------------------- failure isolation --
    def _fail(self, where, exc):
        if self.alive:
            msg = "%s: %s: %s" % (where, type(exc).__name__, exc)
            self.errors.append(msg)
            print("!!!!! [TRACE] recorder error, recording STOPPED (evaluation unaffected): " + msg, flush=True)
        self.alive = False

    # ------------------------------------------------------------------------- installing --
    def install(self):
        b, cert = self.base, self.cert
        if callable(getattr(b, "journal_dones", None)):
            orig_dones = b.journal_dones

            def journal_dones(contract_codes, _orig=orig_dones):
                out = _orig(contract_codes)
                if self.alive:
                    try:
                        self._on_step(codes=contract_codes, done=None)
                    except Exception as exc:  # noqa: BLE001
                        self._fail("journal_dones sample", exc)
                return out
            b.journal_dones = journal_dones
            self.meta["step_hook"] = "env.journal_dones (after the referee step and latch, before the reset)"
        else:
            orig_get_dones = b._get_dones

            def _get_dones(_orig=orig_get_dones):
                out = _orig()
                if self.alive:
                    try:
                        self._on_step(codes=None, done=out)
                    except Exception as exc:  # noqa: BLE001
                        self._fail("_get_dones sample", exc)
                return out
            b._get_dones = _get_dones
            self.meta["step_hook"] = "env._get_dones (legacy env; no referee codes)"
        self._wrap_twin()
        for name in ("_journal_publish_d7", "_journal_publish_appearing"):
            orig = getattr(b, name, None)
            if orig is None and name == "_journal_publish_appearing":
                continue

            def hook(samples, _orig=orig, _chan=name):
                out = None if _orig is None else _orig(samples)
                if self.alive:
                    try:
                        self._on_publish(samples, _chan)
                    except Exception as exc:  # noqa: BLE001
                        self._fail("publish capture", exc)
                return out
            setattr(b, name, hook)
            if orig is None:
                self.meta["capture_only_hook"] = name
        orig_after_reset = cert.after_reset

        def after_reset(_orig=orig_after_reset):
            out = _orig()
            if self.alive:
                try:
                    self.start()
                except Exception as exc:  # noqa: BLE001
                    self._fail("after_reset", exc)
            return out
        cert.after_reset = after_reset
        orig_after_step = cert.after_step

        def after_step(_orig=orig_after_step):
            out = _orig()
            if self.alive:
                try:
                    self._on_after_step()
                except Exception as exc:  # noqa: BLE001
                    self._fail("after_step", exc)
            return out
        cert.after_step = after_step
        orig_finish = cert.finish_episode

        def finish_episode(env, record, _orig=orig_finish):
            self._in_finish = True
            try:
                result = _orig(env, record)
            finally:
                self._in_finish = False
            if self.alive:
                try:
                    self._on_finish(int(env), result)
                except Exception as exc:  # noqa: BLE001
                    self._fail("finish_episode", exc)
            return result
        cert.finish_episode = finish_episode
        orig_discard = cert.discard_episode

        def discard_episode(env, _orig=orig_discard):
            out = _orig(env)
            if self.alive and not self._in_finish:
                try:
                    if self.pending.pop(int(env), None) is not None:
                        self.discarded += 1
                except Exception as exc:  # noqa: BLE001
                    self._fail("discard_episode", exc)
            return out
        cert.discard_episode = discard_episode

    def _wrap_twin(self):
        for attr in TWIN_ATTRS:
            twin = getattr(self.base, attr, None)
            step = getattr(twin, "step", None)
            if twin is None or not callable(step):
                continue
            if twin is self._twin_obj:
                return
            try:
                sig = inspect.signature(step)
            except (TypeError, ValueError):
                sig = None

            def wrapped(*args, _orig=step, _sig=sig, **kwargs):
                if self.alive:
                    try:
                        bound = None if _sig is None else _sig.bind_partial(*args, **kwargs).arguments
                        self._ref = self._referee_inputs(bound or kwargs)
                    except Exception as exc:  # noqa: BLE001
                        self._fail("referee input capture", exc)
                return _orig(*args, **kwargs)
            try:
                twin.step = wrapped
            except Exception:  # noqa: BLE001  (slots / read-only: referee inputs unavailable)
                self.meta["referee_inputs"] = "unavailable (%s.step not wrappable)" % attr
                return
            self._twin_obj, self._twin_attr = twin, attr
            self.meta["referee_inputs"] = "env.%s.step kwargs" % attr
            return
        self.meta.setdefault("referee_inputs", "unavailable (no referee twin attribute found)")

    def _referee_inputs(self, args):
        def pick(*names):
            for nm in names:
                v = args.get(nm)
                if v is not None and hasattr(v, "detach"):
                    return v.detach().clone()
            return None
        return {"clearance": pick("clearance_m", "clearance"),
                "present": pick("clearance_present", "has_clearance", "clearance_mask"),
                "collision": pick("collision"), "oob": pick("out_of_bounds")}

    def _on_publish(self, samples, chan):
        if not samples or not isinstance(samples, dict):
            return
        for env, items in samples.items():
            try:
                e = int(env)
            except (TypeError, ValueError):
                continue
            if not 0 <= e < self.n:
                continue
            for it in items or ():
                slot = int(getattr(it, "slot", -1))
                self._published[e][slot] = (float(getattr(it, "x", 0.0)), float(getattr(it, "y", 0.0)),
                                            float(getattr(it, "radius_m", 0.0)), bool(getattr(it, "physical", False)),
                                            bool(getattr(it, "visible", False)),
                                            "appearing" if chan == "_journal_publish_appearing" else "d7")

    # ----------------------------------------------------------------------------- gather --
    def _gather(self, with_ref=True):
        """One device->host copy of everything a sample needs: (host float64 tensors by name, host lists by name)."""
        torch, b = self.torch, self.base
        data = b.robot.data
        parts, names = [], []

        def add(name, t, width):
            if t is None or not hasattr(t, "detach"):
                return
            t = t.detach().to(torch.float64).reshape(self.n, -1)
            if t.shape[1] != width:
                return
            parts.append(t)
            names.append((name, width))
        add("pose", _robot_pose(data, torch), 7)
        add("vel", _robot_vel(data), 6)
        add("origin", b.scene.env_origins[:, :2], 2)
        add("goal", getattr(b, "target_pos", None), 2)
        if with_ref:
            add("actions", getattr(b, "actions", None), 2)
            last = getattr(b, "journal_last_step", None)
            if last is not None:
                hydro, motors = getattr(last, "hydro", None), getattr(last, "motors", None)
                w = getattr(hydro, "water_velocity_world", None)
                add("water", None if w is None else w[:, :2], 2)
                for nm in ("requested_thrust", "commanded_thrust", "delivered_thrust"):
                    add(nm, getattr(motors, nm, None), 2)
            ref = self._ref
            add("clr_ref", ref.get("clearance"), 1)
            add("clr_present", ref.get("present"), 1)
            add("coll", ref.get("collision"), 1)
            add("oob", ref.get("oob"), 1)
        for nm, t, wdt in self._static_storage():
            add(nm, t, wdt)
        flat = torch.cat([p.to(parts[0].device) for p in parts], 1).cpu()
        tens, col = {}, 0
        for name, width in names:
            tens[name] = flat[:, col:col + width]
            col += width
        lists = {name: t.tolist() for name, t in tens.items() if not name.startswith(("st_", "wall_"))}
        return tens, lists

    def _static_storage(self):
        """Static disk storage tensors (hazard_nav, path_hazard, harbour obstacle slots; docking walls)."""
        b, torch = self.base, self.torch
        out = []
        centers, radii, active = (getattr(b, "obstacle_centers", None), getattr(b, "obstacle_radii", None),
                                  getattr(b, "obstacle_active", None))
        if centers is not None and radii is not None and active is not None:
            m = int(radii.shape[1])
            mask = active.clone()
            for nm in ("_d7_physical", "_d7_visible"):
                extra = getattr(b, nm, None)
                if extra is not None and tuple(extra.shape) == tuple(mask.shape):
                    mask = mask & ~extra
            app = getattr(b, "_appearing_slot", None)
            if isinstance(app, int) and 0 <= app < m:
                mask[:, app] = False
            out += [("st_c", centers[..., :2], 2 * m), ("st_r", radii, m), ("st_m", mask, m)]
        wc, wr = getattr(b, "_jd_wall_centers", None), getattr(b, "_jd_wall_radii", None)
        if wc is not None and wr is not None:
            m = int(wr.shape[1])
            out += [("wall_c", wc[..., :2], 2 * m), ("wall_r", wr, m)]
        return out

    def _statics(self, tens):
        """(centres [N,M,2] world, radii [N,M], mask [N,M] bool, slot ids [M]) of every static disk, or None."""
        torch = self.torch
        cs, rs, ms, ids = [], [], [], []
        if "st_c" in tens:
            r = tens["st_r"]
            cs.append(tens["st_c"].reshape(self.n, -1, 2))
            rs.append(r)
            ms.append((tens["st_m"] > 0.5) & (r > 0.0))
            ids += list(range(r.shape[1]))
        if "wall_c" in tens:
            r = tens["wall_r"]
            cs.append(tens["wall_c"].reshape(self.n, -1, 2) + tens["origin"][:, None, :])
            rs.append(r)
            ms.append(r > 0.0)
            ids += [1000 + s for s in range(r.shape[1])]
        if not cs:
            return None
        return torch.cat(cs, 1), torch.cat(rs, 1), torch.cat(ms, 1), ids

    # ------------------------------------------------------------------------------ samples --
    def _hazards_of(self, k, origin):
        """[(slot, x, y, r, kind)] published hazard items of env k (world)."""
        ox, oy = origin
        out = []
        for slot, (x, y, r, phys, vis, chan) in sorted(self._published[k].items()):
            if not r > 0.0:
                continue
            if chan == "appearing":
                if not phys:
                    continue
                kind = "appearing"
            elif phys:
                kind = "intruder"
            elif vis:
                kind = "intruder_ghost"
            else:
                continue
            out.append((slot, x + ox, y + oy, r, kind))
        return out

    def _sample(self, envs, start):
        """Append one sample to the episode buffer of every env in ``envs``."""
        torch = self.torch
        tens, g = self._gather(with_ref=not start)
        statics = self._statics(tens)
        poses = None
        yaws = [_yaw(row[3:7]) for row in g["pose"]]
        clr_s = idx_s = None
        moved = None
        if statics is not None:
            c, r, m, ids = statics
            if self.verts is not None:
                poses = torch.tensor([[row[0], row[1], yw] for row, yw in zip(g["pose"], yaws)], dtype=torch.float64)
                best, idx = _static_clearance_batch(torch, poses, self.verts, c, r, m)
                clr_s, idx_s = best.tolist(), idx.tolist()
            if self._start_c is None or self._start_c.shape != c.shape:
                self._start_c = c.clone()
            if start:
                for k in envs:
                    self._start_c[k] = c[k]
            else:
                moved = (((c - self._start_c).abs() > 5e-5).any(-1) & m)
        for k in envs:
            ep = self.buf[k]
            i = ep.n
            pose = g["pose"][k]
            x, y, yaw = pose[0], pose[1], yaws[k]
            if "vel" in g:
                vx, vy, _, _, _, wz = g["vel"][k]
                cy_, sy_ = math.cos(yaw), math.sin(yaw)
                u, v, r_ = vx * cy_ + vy * sy_, -vx * sy_ + vy * cy_, wz
            else:
                u = v = r_ = None
            cols = ep.cols
            cols["x"].append(x)
            cols["y"].append(y)
            cols["yaw"].append(yaw)
            cols["u"].append(u)
            cols["v"].append(v)
            cols["r"].append(r_)

            def put(col, key, j, _k=k):
                cols[col].append(g[key][_k][j] if key in g else None)
            for col, key, j in (("wx", "water", 0), ("wy", "water", 1), ("act_surge", "actions", 0),
                                ("act_yaw", "actions", 1), ("thr_req_p", "requested_thrust", 0),
                                ("thr_req_s", "requested_thrust", 1), ("thr_cmd_p", "commanded_thrust", 0),
                                ("thr_cmd_s", "commanded_thrust", 1), ("thr_del_p", "delivered_thrust", 0),
                                ("thr_del_s", "delivered_thrust", 1), ("goal_x", "goal", 0), ("goal_y", "goal", 1)):
                put(col, key, j)
            clr = None
            if "clr_ref" in g:
                clr = g["clr_ref"][k][0]
                if "clr_present" in g and g["clr_present"][k][0] < 0.5:
                    clr = None
            cols["clr_ref"].append(clr)
            near_s = -1
            if statics is not None:
                c, r, m, ids = statics
                if start:
                    rows = torch.nonzero(m[k]).flatten().tolist()
                    cl, rl = c[k].tolist(), r[k].tolist()
                    ep.static = [[ids[s], round(cl[s][0], 4), round(cl[s][1], 4), round(rl[s], 4),
                                  KIND_CODES["wall" if ids[s] >= 1000 else "static"]] for s in rows]
                elif moved is not None and bool(moved[k].any()):
                    cl, rl = c[k].tolist(), r[k].tolist()
                    for s in torch.nonzero(moved[k]).flatten().tolist():   # moved static disks (moving basin)
                        ep.tracks.setdefault((ids[s], "static"), []).append(
                            (i, KIND_CODES["wall" if ids[s] >= 1000 else "static"], cl[s][0], cl[s][1], rl[s]))
                if clr_s is not None and math.isfinite(clr_s[k]):
                    near_s = ids[idx_s[k]]
                    cols["clr_static"].append(clr_s[k])
                else:
                    cols["clr_static"].append(None)
            else:
                if start:
                    ep.static = []
                cols["clr_static"].append(None)
            pz = (x, y, yaw)
            haz_bits, best_h, best_hi, best_g = 0, None, -1, None
            for slot, hx, hy, hr, kind in self._hazards_of(k, g["origin"][k]):
                ep.tracks.setdefault((slot, "hazard"), []).append((i, KIND_CODES[kind], hx, hy, hr))
                haz_bits |= HAZ_BITS[kind]
                if self.poly is None:
                    continue
                d = circle_clearance(pz, self.poly, hx, hy, hr)
                if kind == "intruder_ghost":
                    best_g = d if best_g is None else min(best_g, d)
                elif best_h is None or d < best_h:
                    best_h, best_hi = d, slot
            cols["clr_haz"].append(best_h)
            cols["clr_ghost"].append(best_g)
            ints = ep.ints
            ints["code"].append(0 if start or self._codes_host is None else int(self._codes_host[k]))
            ints["coll"].append(0 if "coll" not in g else int(g["coll"][k][0] > 0.5))
            ints["oob"].append(0 if "oob" not in g else int(g["oob"][k][0] > 0.5))
            ints["haz"].append(haz_bits)
            ints["near_static"].append(near_s)
            ints["near_haz"].append(best_hi)

    def _start_episodes(self, envs):
        for k in envs:
            ep = _Episode(k)
            try:
                ep.scene = _scene_static(self.base, k)
            except Exception as exc:  # noqa: BLE001
                ep.scene = {"error": "%s: %s" % (type(exc).__name__, exc)}
            self.buf[k] = ep
        if envs:
            self._sample(envs, start=True)

    def _on_step(self, codes, done):
        t0 = time.perf_counter()
        if self._twin_obj is None or getattr(self.base, self._twin_attr or "", None) is not self._twin_obj:
            self._wrap_twin()
        if not self._started:
            self._ref = {}
            return
        if codes is not None:
            self._codes_host = [int(c) for c in codes.detach().to("cpu").reshape(-1).tolist()]
            ended = [i for i, c in enumerate(self._codes_host) if c != 0]
        else:
            term, trunc = done
            mask = (term | trunc).detach().to("cpu").reshape(-1).tolist()
            self._codes_host = [-1 if m else 0 for m in mask]
            ended = [i for i, m in enumerate(mask) if m]
        for k in range(self.n):
            ep = self.buf[k]
            if ep is not None and ep.ended:      # a second env step before the evaluator's after_step
                if k in self.pending:
                    self.errors.append("env %d: episode replaced before finish/discard" % k)
                self.pending[k] = ep
                ep = _Episode(k)
                ep.start_missing = True
                ep.static = []
                ep.notes.append("start pose missing: two env steps between evaluator after_step calls")
                self.buf[k] = ep
        self._sample([k for k in range(self.n) if self.buf[k] is not None], start=False)
        for k in ended:
            if self.buf[k] is not None:
                self.buf[k].ended = True
            self._published[k] = {}               # the reset publishes the next episode's hazard rows
        self._ref = {}
        self.samples_taken += 1
        self.wall_time_s += time.perf_counter() - t0

    def _on_after_step(self):
        if not self._started:
            return
        t0 = time.perf_counter()
        ended = [k for k in range(self.n) if self.buf[k] is not None and self.buf[k].ended]
        for k in ended:
            if k in self.pending:
                self.errors.append("env %d: episode replaced before finish/discard" % k)
            self.pending[k] = self.buf[k]
        self._start_episodes(ended)               # the env already holds the next episode's start state
        self.wall_time_s += time.perf_counter() - t0

    def start(self):
        """Wrapped cert.after_reset (right after the evaluator's env.reset()): every env's start pose."""
        t0 = time.perf_counter()
        self._started = True
        self._start_episodes(list(range(self.n)))
        self.wall_time_s += time.perf_counter() - t0

    # ------------------------------------------------------------------------------- finish --
    def _on_finish(self, k, result):
        ep = self.pending.pop(k, None)
        if ep is None:
            self.errors.append("env %d ep %s finished without a recorded episode" % (k, result.get("ep")))
            return
        completed = None
        rows = getattr(self.base, "journal_completed_records", None)     # latched before the reset (F1 export)
        try:
            row = rows[k] if rows is not None else None
            if isinstance(row, dict) and isinstance(row.get("contract"), dict):
                completed = {"contract": row["contract"], "termination_name": row.get("termination_name"),
                             "episode_ordinal": row.get("episode_ordinal"), "scenario_episode": row.get("scenario_episode")}
        except (IndexError, KeyError, TypeError):
            completed = None
        doc = self._document(ep, result, completed)
        name = "e%03d_j%03d.trace.json.gz" % (k, int(result.get("ep")))
        raw, size = write_json_gz_new(self.dir / name, doc)
        self.bytes_raw += raw
        self.bytes_file += size
        if not doc["consistency"]["ok"]:
            self.inconsistent += 1
        self.written.append({"env": k, "ep": result.get("ep"), "file": name, "samples": doc["samples"],
                             "bytes": size, "consistent": doc["consistency"]["ok"]})

    def _contacts(self, ep):
        """Contact events from the per-sample columns (see module docstring)."""
        cols, ints, dt = ep.cols, ep.ints, self.dt or 0.0
        events = []

        def kin(i, cx, cy, ovx, ovy):
            if i is None or i < 0 or self.poly is None or cols["u"][i] is None:
                return None
            return contact_kinematics((cols["x"][i], cols["y"][i], cols["yaw"][i]),
                                      (cols["u"][i], cols["v"][i], cols["r"][i]), self.poly, cx, cy, ovx, ovy)

        def obj_at(kind, slot, i):
            if kind == "static":
                for s in ep.tracks.get((slot, "static"), ()):
                    if s[0] == i:
                        return s[2], s[3]
                for s in ep.static or ():
                    if s[0] == slot:
                        return s[1], s[2]
                return None
            for s in ep.tracks.get((slot, "hazard"), ()):
                if s[0] == i:
                    return s[2], s[3]
            return None

        def first(pred):
            for i in range(1, ep.n):
                if pred(i):
                    return i
            return None
        static_i = first(lambda i: (cols["clr_ref"][i] is not None and cols["clr_ref"][i] <= 0.0) or
                         (cols["clr_static"][i] is not None and cols["clr_static"][i] <= 0.0))
        haz_i = first(lambda i: ints["coll"][i] == 1 or (cols["clr_haz"][i] is not None and cols["clr_haz"][i] <= 0.0))
        for kind, i in (("static", static_i), ("hazard", haz_i)):
            if i is None:
                continue
            slot = ints["near_static"][i] if kind == "static" else ints["near_haz"][i]
            src = kind
            if kind == "static":
                # the referee's static input also covers a route-anchored appearing cylinder (contract slot):
                # take whichever object is nearer on the contact sample
                cs, ch = cols["clr_static"][i], cols["clr_haz"][i]
                if ch is not None and ints["near_haz"][i] >= 0 and (cs is None or ch < cs):
                    slot, src = ints["near_haz"][i], "hazard"
            obj_kind = None
            if src == "static" and slot >= 0:
                obj_kind = "wall" if slot >= 1000 else "static"
            elif src == "hazard" and slot >= 0:
                tr = [s for s in ep.tracks.get((slot, "hazard"), ()) if s[0] == i]
                obj_kind = KIND_NAMES.get(tr[0][1]) if tr else "hazard"
            ev = {"channel": kind, "step": i, "t_s": round(i * dt, 6),
                  "object": {"kind": obj_kind or "unidentified", "slot": slot if slot >= 0 else None},
                  "clearance_ref_m": cols["clr_ref"][i], "clearance_static_m": cols["clr_static"][i],
                  "clearance_hazard_m": cols["clr_haz"][i], "referee_collision_input": ints["coll"][i]}
            pre, post = None, None
            if slot >= 0:
                sk = src
                p_now, p_pre, p_pp = obj_at(sk, slot, i), obj_at(sk, slot, i - 1), obj_at(sk, slot, i - 2)
                ov_pre = ((p_pre[0] - p_pp[0]) / dt, (p_pre[1] - p_pp[1]) / dt) if p_pre and p_pp and dt else (0., 0.)
                ov_now = ((p_now[0] - p_pre[0]) / dt, (p_now[1] - p_pre[1]) / dt) if p_now and p_pre and dt else (0., 0.)
                if p_pre is not None:
                    pre = kin(i - 1, p_pre[0], p_pre[1], *ov_pre)
                if p_now is not None:
                    post = kin(i, p_now[0], p_now[1], *ov_now)
            ev["before_contact"] = None if pre is None else dict(pre, step=i - 1)
            ev["at_contact"] = None if post is None else dict(post, step=i)
            ev["normal_approach_speed_mps"] = None if pre is None else pre["normal_approach_speed_mps"]
            ev["speed_basis"] = ("last sample before first contact (step %d); hull point velocity incl. yaw rate minus "
                                 "the object's finite-difference velocity, along the hull->object normal" % (i - 1))
            events.append(ev)
        return events

    def _document(self, ep, result, completed=None):
        dt = self.dt or 0.0
        cols, ints = ep.cols, ep.ints
        n = ep.n
        steps = n - 1
        # hazards seen by the physics
        first, present = {}, {}
        for kind, bit in HAZ_BITS.items():
            idx = [i for i in range(n) if ints["haz"][i] & bit]
            first[kind] = idx[0] if idx else None
            present[kind] = round(len(idx) * dt, 6)
        phys = [i for i in range(n) if ints["haz"][i] & (HAZ_BITS["intruder"] | HAZ_BITS["appearing"])]
        hazard = {"first_present_step": first,
                  "first_present_s": {k: (None if v is None else round(v * dt, 6)) for k, v in first.items()},
                  "present_s": present, "physical_hazard_present_s": round(len(phys) * dt, 6),
                  "triggered": bool(phys), "sa": _sa_summary(result),
                  "rule": "present = a published hazard sample with radius > 0 (D7 / SA: physical -> intruder, "
                          "visible only -> intruder_ghost; appearing cylinder once physical); 'triggered' = a "
                          "PHYSICAL hazard existed in this episode"}
        contract = ((result.get("journal_contract") or {}).get("journal_episode_results") or {})
        cc = (completed or {}).get("contract") or {}
        deadline, deadline_src = contract.get("deadline_s"), "record.journal_contract.journal_episode_results"
        if deadline is None and cc.get("deadline_s") is not None:
            deadline, deadline_src = cc.get("deadline_s"), "env.journal_completed_records[k].contract"
        vn = result.get("referee_vnext")
        if isinstance(vn, dict) and vn.get("frozen_deadline_s") is not None:
            # deadline uncap (2026-11-26): under v-next the contract twin may run past the frozen deadline (its
            # deadline_s is then the runtime cap); the referee record carries the frozen one
            deadline, deadline_src = vn["frozen_deadline_s"], "record.referee_vnext.frozen_deadline_s"
        times = {"referee": "vnext" if isinstance(vn, dict) else "v1",
                 "frozen_deadline_s": deadline, "frozen_deadline_source": None if deadline is None else deadline_src,
                 "resolved_deadline_s": (self.cert.header or {}).get("resolved_deadline_s"),
                 "route_geodesic_m": result.get("route_geodesic_m"), "time_to_success_s": result.get("tts_s"),
                 "episode_elapsed_s": result.get("episode_elapsed_s")}
        if isinstance(vn, dict):
            for key in ("route_length_m", "route_length_source", "direct_run_time_s", "standard_time_s",
                        "extreme_time_s", "extreme_time_table_s", "extreme_capped", "on_time", "late",
                        "success_vnext", "time_score", "components", "k_extreme_source"):
                times[key] = vn.get(key)
            for key in ("extreme_cap_applied", "extreme_exceeds_frozen_deadline", "episode_runtime_cap_s"):
                if key in vn:                          # deadline uncap fields (absent in older records)
                    times[key] = vn[key]
        # consistency checks (record vs trace)
        notes, ok = list(ep.notes), True
        elapsed = result.get("episode_elapsed_s")
        if elapsed is not None and dt:
            if steps != int(round(float(elapsed) / dt)):
                ok = False
                notes.append("trace has %d control steps, the record %d" % (steps, int(round(float(elapsed) / dt))))
        term_code = ints["code"][-1] if n else 0
        if term_code == 0:
            ok = False
            notes.append("terminal sample carries no termination code")
        names = None
        mod = _module_by_suffix("termination_reason")
        fn = getattr(mod, "termination_code_name", None)
        if callable(fn) and term_code > 0:
            try:
                names = fn(term_code)
            except Exception:  # noqa: BLE001
                names = None
        if names is not None and result.get("termination_reason") not in (None, "unknown") and \
                names != result.get("termination_reason"):
            ok = False
            notes.append("terminal code %s (%s) differs from the record's %s" % (term_code, names,
                                                                                result.get("termination_reason")))
        refs = [c for c in cols["clr_ref"] if c is not None]
        rec_min = result.get("min_clearance_m")
        trace_min = min(refs) if refs else None
        if trace_min is not None and _finite(rec_min) and trace_min < float(rec_min) - 1e-4:
            ok = False
            notes.append("trace referee clearance %.6f below the record's running minimum %.6f" % (trace_min, rec_min))
        if hazard["sa"]:
            for ch in hazard["sa"]["channels"]:
                if ch["delivered"] and ch["release_time_s"] is not None:
                    kind = "intruder" if ch["family"] == "dynamic" else "appearing"
                    f = first.get(kind)
                    if f is None or not (ch["release_time_s"] - dt - 1e-9 <= f * dt <= ch["release_time_s"] + 2 * dt
                                         + 1e-9):
                        ok = False
                        notes.append("SA %s released at %s s, first physical in the trace at %s" % (
                            ch["family"], ch["release_time_s"], None if f is None else f * dt))
        record = {k: v for k, v in result.items() if k not in RECORD_DROP}
        stamp = result.get("conditions")
        if isinstance(stamp, dict):
            record["conditions_summary"] = {"levels": stamp.get("levels"), "combinations": stamp.get("combinations"),
                                            "sha256": _digest(stamp)}
        tracks = []
        for (slot, src), rows in sorted(ep.tracks.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            kind = [None] * n
            xs, ys, rs = [None] * n, [None] * n, [None] * n
            for i, kc, x, y, r in rows:
                kind[i], xs[i], ys[i], rs[i] = kc, x, y, r
            tracks.append({"slot": slot, "source": src, "kind": kind, "x": qenc(xs, 1e-3), "y": qenc(ys, 1e-3),
                           "r": qenc(rs, 1e-3)})
        return {
            "format": TRACE_FORMAT, "env": ep.k, "episode": result.get("ep"), "control_step_s": dt,
            "samples": n, "control_steps": steps, "start_pose_missing": ep.start_missing,
            "sample_rule": "sample 0 = start pose after the reset; sample i >= 1 = state after control step i, sampled "
                           "after the referee step and BEFORE the reset; the last sample is the terminal step "
                           "(int column code != 0). Per-step inputs (actions, thrust, water velocity, referee "
                           "inputs) are null at sample 0.",
            "cell": dict(self.meta.get("cell") or {}),
            "certificate": self.meta.get("certificate"),
            "certificate_record": {"env": result.get("env"), "ep": result.get("ep")},
            "outcome": {"success": result.get("success"), "termination_reason": result.get("termination_reason"),
                        "outcome": result.get("outcome"), "time_to_finish_s": result.get("tts_s"),
                        "episode_elapsed_s": elapsed, "min_clearance_m": rec_min,
                        "terminal_code": term_code, "terminal_code_name": names},
            "times": times, "hazard": hazard, "contacts": self._contacts(ep),
            "hull_polygon_body_m": self.poly, "hull_source": self.poly_source,
            "scene": ep.scene, "static_obstacles": ep.static, "static_fields": ["slot", "x", "y", "r", "kind"],
            "columns": {name: qenc(cols[name], scale) for name, scale, _ in FLOAT_COLUMNS},
            "columns_units": {name: unit for name, _, unit in FLOAT_COLUMNS},
            "int_columns": {name: list(ints[name]) for name, _ in INT_COLUMNS},
            "int_columns_units": {name: unit for name, unit in INT_COLUMNS},
            "tracks": tracks, "track_kinds": {str(k): v for k, v in KIND_NAMES.items()},
            "tracks_note": "per published hazard slot (source hazard) and per static disk that moved from its start "
                           "position (source static): kind code per sample (null = absent), x / y / r qdelta",
            "consistency": {"ok": ok, "notes": notes},
            "record": record, "env_completed_record": completed,
            "provenance": {"recorder": "scripts/usvb_trace.py", "format": TRACE_FORMAT,
                           "step_hook": self.meta.get("step_hook"), "referee_inputs": self.meta.get("referee_inputs"),
                           "capture_only_hook": self.meta.get("capture_only_hook"), "observe_only": True},
        }

    # -------------------------------------------------------------------------------- close --
    def close(self):
        """Write the cell index (never overwritten) and print one summary line. Safe to call once."""
        try:
            left = sorted(self.pending)
            if self._started and self.samples_taken == 0 and any("finished without a recorded episode" in e
                                                                 for e in self.errors):
                # B13 (2026-11-28): the step hook never fired while episodes finished -> name the hooked object
                self.errors.append("step hook never fired: %s on %s is not called by the env's step"
                                   % (self.meta.get("step_hook"), self.meta.get("attached_env")))
            index = {"format": INDEX_FORMAT, "trace_format": TRACE_FORMAT, "cell": self.meta.get("cell"),
                     "certificate": self.meta.get("certificate"), "alive": self.alive, "errors": self.errors,
                     "written": self.written, "count": len(self.written), "discarded_past_quota": self.discarded,
                     "unfinished_envs": left, "inconsistent": self.inconsistent, "bytes_json": self.bytes_raw,
                     "bytes_gz": self.bytes_file, "recorder_wall_time_s": round(self.wall_time_s, 3),
                     "samples_steps": self.samples_taken, "switch": {SWITCH_ENV: os.environ.get(SWITCH_ENV),
                                                                     DIR_ENV: os.environ.get(DIR_ENV)},
                     "hooks": {k: self.meta.get(k) for k in ("step_hook", "referee_inputs", "capture_only_hook",
                                                              "attached_env")}}
            path = self.dir / "index.json"
            with open(path, "x", encoding="utf-8") as fh:
                json.dump(index, fh, indent=1, default=str)
            print("[TRACE] %d episode traces -> %s (%.1f MB gz, %d inconsistent, %s)" % (
                len(self.written), self.dir, self.bytes_file / 1e6, self.inconsistent,
                ("OK" if not self.errors else "ERRORS %d: %s" % (len(self.errors), "; ".join(self.errors[-2:])))
                if self.alive else "RECORDER STOPPED: " + "; ".join(self.errors[:2])), flush=True)
            return index
        except Exception as exc:  # noqa: BLE001
            print("!!!!! [TRACE] index not written: %s: %s" % (type(exc).__name__, exc), flush=True)
            return None


# -------------------------------------------------------------------------------------------- entry --
def trace_dir_for(out):
    p = Path(out)
    stem = p.name[:-5] if p.name.endswith(".json") else p.name
    return p.with_name(stem + TRACE_SUFFIX)


def enabled(environ=None):
    value = (os.environ if environ is None else environ).get(SWITCH_ENV)
    return value is None or str(value).strip().lower() not in OFF_VALUES


def stepping_env(obj):
    """The env object whose own methods run inside step() (coordinator 2026-11-28, B13: classical_baseline.py passes
    _base_env(SkrlVecEnvWrapper(env)), which returns skrl's attribute-forwarding wrapper; an instance-attribute hook on
    the wrapper is never called by the env). Follows .unwrapped (gymnasium wrappers, the env itself returns self),
    else a wrapper's own _unwrapped / _env / env attribute (instance dict only: a forwarding __getattr__ is not
    consulted). Observe-only: nothing is set or called."""
    seen = set()
    for _ in range(16):
        seen.add(id(obj))
        nxt = None
        try:
            u = getattr(obj, "unwrapped", None)
        except Exception:  # noqa: BLE001
            u = None
        if u is not None and u is not obj:
            nxt = u
        elif u is None:
            d = getattr(obj, "__dict__", None) or {}
            for name in ("_unwrapped", "_env", "env"):
                if d.get(name) is not None and d[name] is not obj:
                    nxt = d[name]
                    break
        if nxt is None or id(nxt) in seen:
            return obj
        obj = nxt
    return obj


def attach(base, cert, *, out=None, evaluator=None, environ=None):
    """Install the observe-only hooks on the env and the CertificateRun; returns the CellTracer or None (off, no
    output path, or an error while attaching -- printed, never raised). Call after CertificateRun(...) and BEFORE
    cert.after_reset() (the start poses are taken in the wrapped after_reset, right after the evaluator's
    env.reset())."""
    environ = os.environ if environ is None else environ
    if cert is None:
        return None
    if not enabled(environ):
        print("[TRACE] off (%s=%s)" % (SWITCH_ENV, environ.get(SWITCH_ENV)), flush=True)
        return None
    try:
        torch = sys.modules.get("torch")
        if torch is None:
            import torch  # noqa: F811  (the evaluator has imported it by now)
        target = environ.get(DIR_ENV)
        if target:
            folder = Path(target)
        elif out:
            folder = trace_dir_for(out)
        else:
            print("[TRACE] off (no --out and no %s)" % DIR_ENV, flush=True)
            return None
        base_folder, n = folder, 1
        while os.path.lexists(str(folder)):          # never reuse / overwrite an existing trace folder
            n += 1
            folder = base_folder.with_name(base_folder.name + ".%d" % n)
        folder.mkdir(parents=True, exist_ok=False)
        header = getattr(cert, "header", {}) or {}
        cfg = getattr(base, "cfg", None)
        ev_name = None if evaluator is None else Path(evaluator).name
        suite = (header.get("suite_presets") or {}).get("suite")
        meta = {"certificate": None if out is None else str(Path(out).resolve()),
                "cell": {"task": getattr(cfg, "journal_task", None) or header.get("task_id"),
                         "task_id": header.get("task_id"), "vessel": header.get("vessel"),
                         "vehicle": getattr(cfg, "vehicle", None),
                         "controller": (header.get("controller") or {}).get("name"),
                         "controller_family": EVALUATOR_FAMILY.get(ev_name), "evaluator": ev_name,
                         "eval_seed": header.get("eval_seed"), "num_envs": header.get("num_envs"),
                         "episodes_per_env": header.get("episodes_per_env"), "suite": list(suite or []),
                         "seed_namespace": (header.get("seed_namespace") or {}).get("namespace")}}
        given = base
        base = stepping_env(base)            # hooks go on the env that steps, never on a forwarding wrapper (B13)
        meta["attached_env"] = type(base).__name__ + ("" if base is given else " (given %s)" % type(given).__name__)
        tracer = CellTracer(base, cert, folder, meta, torch)
        tracer.install()
        print("[TRACE] on -> %s (off: %s=0)" % (folder, SWITCH_ENV), flush=True)
        return tracer
    except Exception as exc:  # noqa: BLE001
        print("!!!!! [TRACE] not attached (evaluation continues WITHOUT traces): %s: %s" % (type(exc).__name__, exc),
              flush=True)
        return None


def close(tracer):
    return None if tracer is None else tracer.close()


# ------------------------------------------------------------------------------------------- decoding --
def decode_trace(doc):
    """v2 document -> plain per-sample lists in doc['columns'] (+ t, step, vx, vy, u_water, v_water) and
    doc['items'] (v1 form [[slot, x, y, r, kind], ...] per sample). v1 documents are returned unchanged."""
    if doc.get("format") != TRACE_FORMAT:
        return doc
    out = dict(doc)
    cols = {name: qdec(col) for name, col in doc["columns"].items()}
    n = int(doc["samples"])
    dt = float(doc.get("control_step_s") or 0.0)
    cols["step"] = list(range(n))
    cols["t"] = [round(i * dt, 9) for i in range(n)]
    vx, vy, uw, vw = [], [], [], []
    for i in range(n):
        u, v, yaw = cols["u"][i], cols["v"][i], cols["yaw"][i]
        if u is None or v is None or yaw is None:
            vx.append(None)
            vy.append(None)
            uw.append(None)
            vw.append(None)
            continue
        c, s = math.cos(yaw), math.sin(yaw)
        vx.append(u * c - v * s)
        vy.append(u * s + v * c)
        wx, wy = cols["wx"][i], cols["wy"][i]
        if wx is None or wy is None:
            uw.append(None)
            vw.append(None)
        else:
            uw.append(u - (wx * c + wy * s))                 # water-relative surge / sway (body axes)
            vw.append(v - (-wx * s + wy * c))
    cols.update(vx=vx, vy=vy, u_water=uw, v_water=vw)
    for name, values in doc.get("int_columns", {}).items():
        cols[name] = list(values)
    items = [[] for _ in range(n)]
    for tr in doc.get("tracks", []):
        xs, ys, rs = qdec(tr["x"]), qdec(tr["y"]), qdec(tr["r"])
        for i, kc in enumerate(tr["kind"]):
            if kc is not None:
                items[i].append([tr["slot"], xs[i], ys[i], rs[i], kc])
    out["columns"] = cols
    out["items"] = items
    out["decoded"] = True
    return out
