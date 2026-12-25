"""G77 D22 (DEV CANDIDATE, owner decision 2026-11-13): "PPO with memory" - the PPO policy additionally observes the
classical controller's per-episode RAY MEMORY MAP (arm m) and, as a second arm, a route hint planned on that map by
the classical memory planner (arm mr). A METHOD-side observation wrapper: tasks/ is not edited (byte-identical to
g77dev_20); the SAME hook runs in the trainer and at evaluation (scripts/g77s22_eval_launch.py, sidecar per
certificate). It is reported as its own method row "PPO with memory", next to plain PPO.

TWO switches of train_journal_ppo.py (CLI only, no environment variable), every hazard_nav journal task (no per-task
constant anywhere in this file):
  --g77s22-memory-obs                       arm m : 72 memory numbers APPENDED to the 42-number observation (114)
  --g77s22-memory-obs --g77s22-memory-route arm mr: arm m PLUS channels 0-2 = the route hint (the route switch alone
                                                     is refused)
Without the switches NOTHING here runs: no preflight block 'g77s22', no ppo_fix.json 'g77s22_memory', no wrapper,
no worker, the 42-number observation (bit-identical to g77dev_20).

LEGITIMACY (binding rule of the owner decision): the added inputs are built ONLY from what the boat itself has in
this episode - the D5 estimate the env's own observation is built from (env.journal_estimate: estimated COM xy and
the 36 noisy / delayed / dropped-out ray ranges), the root-link heading (the one truth channel every journal
controller and the env's own channels 0-1 read, journal_controllers.py:16-18) and the task's goal - exactly the
information the journal classical controller (classical_planner_pid.JournalMemoryPlannerController,
planner_los_pid_mem_v2) and MPPI (mppi_g39_fix.GeodesicGuide) already use. Every env read goes through EnvView, an
allow-list that counts each read, refuses (and counts) everything else, and hands the planner a robot whose
root_link_pose_w carries NaN in the position columns (only the attitude is real). No obstacle list, no geodesic
field, no scenario, no D7 object, no true position.

THE MAP (literally the classical one). The memory is planner_memory.RayReturnMemory - the UNMODIFIED class - updated
by the calls of JournalMemoryPlannerController._pose (classical_planner_pid.py:870-878) with the same inputs
(journal_controllers.read_journal_inputs: estimate + env origin, root-link yaw, estimated rays, float64), cleared per
env at its reset (rule R), in G77S22 worker processes (scripts/g77s22_memory_worker.py; rows split over WORKERS
processes, every row independent: the result does not depend on the split). The map = rule M2 of the classical
planner: one disc of radius memory.disc_radius per CURRENT return (journal_controllers.ray_obstacles, as the planner
computes it) and per remembered return.

ENCODING (72 numbers, appended after channel 41; sector k is centred on live ray k = heading + k x 10 deg, ccw):
  42 + k   NEAREST REMEMBERED SURFACE in sector k: min over the map points q whose bearing from the estimated
           position rounds to sector k of (|q - p| - disc radius), clipped at R_mem = 2 x the ray range (60 m x s),
           / R_mem; 1 = nothing in the map there.
  78 + k   HULL CLEARANCE along ray k on the planner's map: the distance a ray from p along bearing k travels before it
           enters any map disc inflated by the planner's narrowest admissible clearance (radius = disc radius +
           min(journal_memory_ladder) = B/2 + 0.05 s), hits ahead only, / R_mem, clipped at 1.
  Why this and not a copy of the rays: (a) sector minima cover every bearing (the live rays are 36 thin lines that
  slip between pillars and miss returns seen from other poses), reach twice the live range, and keep what was seen
  earlier but is now out of range, behind the boat or missing from this scan (dropout / noise); (b) the clearance
  layer turns the map into "can this hull pass in this direction" - a sealed ring of pillars reads as a wall, a gate
  as a long free ray - which no single live ray carries. Unknown space counts as free, as the classical planner treats
  it (the classical map stores returns only, no free space; a free / unknown channel would need data it does not
  keep).
ROUTE HINT (arm mr; channels 0-2 replaced, D12 form): a JournalMemoryPlannerController instance (the classical class,
  planning core = classical_planner_pid.plan_with_ladder on the M2 map with the journal memory ladder, replan every
  planner_memory.REPLAN_EVERY_STEPS, its hold-escape rule; plan_grid_path executed by an EXACT, bit-identical fast
  re-implementation, checked by test) runs on the same estimate, its memory being the worker memory (MemoryAdapter:
  every memory.update call of its _pose is checked to carry exactly the inputs the workers consumed). Its action is
  discarded. 0 = forward . u, 1 = forward x u (u = unit vector from the estimated position to a carrot
  LOOKAHEAD_REF_M x s ahead along its current plan, projected from the plan's waypoint index; the goal when less
  remains), 2 = clamp(remaining route length / straight spawn-goal distance d0, 0, ROUTE_FRACTION_MAX). Where the
  planner has no complete route on the map (truncated plan: the classical controller would hold) the row keeps the
  env's own straight-line channels 0-2 (counted).
Pure Python at import (numpy / torch only inside the functions).
"""
from __future__ import annotations

import atexit
import hashlib
import importlib
import importlib.util
import math
import os
import pickle
import struct
import subprocess
import sys
import time
from pathlib import Path

G77S22_VERSION = "g77s22-memory-observation-v1"
HOOK_VERSION = "g77s22-memory-hook-v1"
METHOD_NAME = "PPO with memory"
CLI_MEMORY = "--g77s22-memory-obs"
CLI_ROUTE = "--g77s22-memory-route"
CARRIER = "hazard_nav"
TASKS = ("reach", "scatter", "ring", "fortress", "forced_crossing", "iceberg", "moving_basin")
ARMS = ("m", "mr")
BASE_DIM = 42
RAY_COUNT = 36
SECTORS = 36
MEM_DIM = 2 * SECTORS
OBS_DIM = BASE_DIM + MEM_DIM
MEMORY_SLICE = (BASE_DIM, OBS_DIM)
ROUTE_SLICE = (0, 3)
MEMORY_RANGE_FACTOR = 2.0
LOOKAHEAD_REF_M = 4.0
ROUTE_FRACTION_MAX = 3.0
WORKERS = 4
WAYPOINT_SPACING_REF_M = 2.0          # classical_planner_pid.py:1354 CLI default, x s for journal ids (:1451)
ACCEPT_RADIUS_REF_M = 1.0             # :1355
POINT_CHUNK = 65536                   # clearance layer evaluated in blocks of map points (bounded memory)
WRAPPER_MARK = "g77s22_wrapper"
MODULE_PATH = Path(__file__).resolve()
SCRIPTS = MODULE_PATH.parent
WORKER_PATH = SCRIPTS / "g77s22_memory_worker.py"
HELPERS = ("planner_memory", "mppi_controller", "journal_controllers", "classical_planner_pid")

# --------------------------------------------------------------------------------------------- the read allow-list
ALLOWED_READS = {
    "journal_estimate": "D5 own-state estimate the env's observation is built from (position, velocity, 36 rays)",
    "robot": "root-link ATTITUDE only (data.root_link_pose_w with NaN position columns): the heading",
    "scene": "env_origins only (frame offset between env-local and world)",
    "target_pos": "the task goal (task definition; the env's own channels 0-2 use it)",
    "d0_per_env": "straight spawn-goal distance (the env's own channel-2 denominator; arm mr only)",
    "num_envs": "scalar", "device": "scalar", "control_step_s": "scalar (control period)",
    "_forward_2d": "heading unit vector (the env's own channels 0-1 use it)",
    "cfg": "journal_task, vehicle, journal_plan (ray sensor range), ray_max_range_m, ray_count only",
}
CFG_FIELDS = ("journal_task", "vehicle", "journal_plan", "ray_max_range_m", "ray_count")
# PlannerLOSPIDController.__init__ (classical_planner_pid.py:503-507) probes these two to pick gate mode; the
# hazard_nav env has no gate chain and the view refuses them, so the planner runs in goal mode (as classically)
EXPECTED_PROBES = ("waypoints", "gates_passed")
PRIVILEGED_NAMES = ("obstacle_centers", "obstacle_radii", "obstacle_active", "_d7_visible", "_journal_scenarios",
                    "_geodesic_fields", "_geodesic_field_origin", "_geodesic_field_cell", "_geodesic_field_shape",
                    "_geodesic_field_max", "_progress_d0_per_env", "_d7_bridge", "_journal_d7_samples", "_d7_pool",
                    "journal_last_step", "_conditions", "_hydro_v2", "sea_state", "wave_field", "current_velocity",
                    "wind", "_gate_radius", "_gate_geodesic", "_com_xy")

RULE = ("G77 D22 PPO with memory: arm m appends 72 numbers (36 sector minima of the classical ray memory map + 36 hull "
        "clearances along the live-ray bearings on that map, range 2 x the ray range) to the 42-number observation; "
        "arm mr also replaces channels 0-2 by the carrot direction (%.1f m x s ahead) and remaining-route fraction of "
        "the classical memory planner's route on that map; the map is planner_memory.RayReturnMemory fed with the "
        "D5 estimate, as JournalMemoryPlannerController; training AND evaluation (scripts/g77s22_eval_launch.py)"
        % LOOKAHEAD_REF_M)
LEGITIMACY = ("inputs = the episode's own estimate (env.journal_estimate position + 36 rays), the root-link heading and "
              "the goal; every env read passes the EnvView allow-list (counted; refused names counted); the planner's "
              "robot view has NaN true-position columns; no obstacle list, geodesic field, scenario, D7 object or "
              "true position is read")
DISCLOSURE = ("method 'PPO with memory' (not plain PPO): the policy observes the classical controller's per-episode "
              "ray memory map (72 extra numbers) and, in arm mr, the classical memory planner's route hint in channels "
              "0-2; the wrapper is part of the method, the task and its certificate code are unchanged")


class G77S22Error(ValueError):
    """A D22 switch, env, worker or book-keeping problem (refused at preflight / fails the run closed)."""


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module_sha256():
    return _sha(MODULE_PATH)


# --------------------------------------------------------------------------------------------- preflight
def block(memory, route, info):
    """The preflight 'g77s22' block, or None without the switches."""
    for flag, value in ((CLI_MEMORY, memory), (CLI_ROUTE, route)):
        if value not in (True, False, None):
            raise G77S22Error("%s is a flag (got %r)" % (flag, value))
    if not memory and not route:
        return None
    if route and not memory:
        raise G77S22Error("%s needs %s (arm mr = the memory map + the route hint)" % (CLI_ROUTE, CLI_MEMORY))
    task = info.get("journal_task") if isinstance(info, dict) else None
    carrier = info.get("carrier") if isinstance(info, dict) else None
    if carrier != CARRIER or task not in TASKS:
        raise G77S22Error("G77 D22 is defined for the %s journal tasks %s (got task %r, carrier %r)"
                          % (CARRIER, ", ".join(TASKS), task, carrier))
    arm = "mr" if route else "m"
    return {"version": G77S22_VERSION, "hook_version": HOOK_VERSION, "method": METHOD_NAME, "arm": arm,
            "switches": [CLI_MEMORY] + ([CLI_ROUTE] if route else []), "task": task, "carrier": carrier,
            "vessel": info.get("vessel"), "base_obs_dim": BASE_DIM, "obs_dim": OBS_DIM,
            "memory_slice": list(MEMORY_SLICE), "route_slice": list(ROUTE_SLICE) if route else None,
            "sectors": SECTORS, "memory_range_factor": MEMORY_RANGE_FACTOR,
            "lookahead_ref_m": LOOKAHEAD_REF_M if route else None,
            "route_fraction_max": ROUTE_FRACTION_MAX if route else None, "workers": WORKERS,
            "allowed_reads": sorted(ALLOWED_READS), "rule": RULE, "legitimacy": LEGITIMACY,
            "evaluation": "scripts/g77s22_eval_launch.py --g77s22-arm %s (same hook; sidecar <cert>.g77s22_hook.json)"
                          % arm, "disclosure": DISCLOSURE}


# --------------------------------------------------------------------------------------------- the env view
class _HeadingData:
    __slots__ = ("_view",)

    def __init__(self, view):
        self._view = view

    @property
    def root_link_pose_w(self):
        import torch
        self._view._count("robot.data.root_link_pose_w")
        pose = self._view._base.robot.data.root_link_pose_w
        return torch.cat((torch.full_like(pose[:, :3], float("nan")), pose[:, 3:7]), dim=-1)

    def __getattr__(self, name):
        self._view._deny("robot.data." + name)
        raise AttributeError("G77 D22 env view: robot.data.%s is not readable by the memory method" % name)


class _HeadingRobot:
    __slots__ = ("data", "_view")

    def __init__(self, view):
        self._view = view
        self.data = _HeadingData(view)

    def __getattr__(self, name):
        self._view._deny("robot." + name)
        raise AttributeError("G77 D22 env view: robot.%s is not readable by the memory method" % name)


class _SceneView:
    __slots__ = ("_view",)

    def __init__(self, view):
        self._view = view

    @property
    def env_origins(self):
        self._view._count("scene.env_origins")
        return self._view._base.scene.env_origins

    def __getattr__(self, name):
        self._view._deny("scene." + name)
        raise AttributeError("G77 D22 env view: scene.%s is not readable by the memory method" % name)


class _CfgView:
    __slots__ = ("_view",)

    def __init__(self, view):
        self._view = view

    def __getattr__(self, name):
        if name in CFG_FIELDS:
            self._view._count("cfg." + name)
            return getattr(self._view._base.cfg, name)
        self._view._deny("cfg." + name)
        raise AttributeError("G77 D22 env view: cfg.%s is not readable by the memory method" % name)


class EnvView:
    """The only door from the memory method to the env (see ALLOWED_READS). Every read is counted; any other name is
    refused with AttributeError and counted in 'denied'."""

    __slots__ = ("_base", "_reads", "_denied", "_robot", "_scene", "_cfg")

    def __init__(self, base):
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_reads", {})
        object.__setattr__(self, "_denied", {})
        object.__setattr__(self, "_robot", _HeadingRobot(self))
        object.__setattr__(self, "_scene", _SceneView(self))
        object.__setattr__(self, "_cfg", _CfgView(self))

    def _count(self, name):
        self._reads[name] = self._reads.get(name, 0) + 1

    def _deny(self, name):
        self._denied[name] = self._denied.get(name, 0) + 1

    def __getattr__(self, name):
        if name in ALLOWED_READS:
            self._count(name)
            if name == "robot":
                return self._robot
            if name == "scene":
                return self._scene
            if name == "cfg":
                return self._cfg
            return getattr(self._base, name)
        self._deny(name)
        raise AttributeError("G77 D22 env view: %r is not readable by the memory method" % name)

    def __setattr__(self, name, value):
        raise AttributeError("G77 D22 env view is read-only (%s)" % name)

    def reads(self):
        return dict(sorted(self._reads.items())), dict(sorted(self._denied.items()))


# --------------------------------------------------------------------------------------------- classical helpers
def load_helpers():
    """planner_memory, mppi_controller, journal_controllers, classical_planner_pid of THIS folder (the dev tree; at
    evaluation the release scripts folder is first on sys.path, so this folder is put first while they import). A
    module of that name already loaded from another file must be byte-identical to this folder's copy (fail closed).
    Returns (namespace of the modules, file record)."""
    import types
    entry = str(SCRIPTS)
    sys.path.insert(0, entry)
    try:
        mods = {name: importlib.import_module(name) for name in HELPERS}
    finally:
        if sys.path and sys.path[0] == entry:
            del sys.path[0]
        elif entry in sys.path:
            sys.path.remove(entry)
    files = {}
    for name, mod in mods.items():
        path = Path(mod.__file__).resolve()
        own = SCRIPTS / (name + ".py")
        digest = _sha(path)
        if path != own and digest != _sha(own):
            raise G77S22Error("module %s was loaded from %s, which differs from the dev tree copy %s" % (name, path, own))
        files[name] = {"path": str(path), "sha256": digest, "dev_tree_copy": path == own}
    fast = private_classical(SCRIPTS / "classical_planner_pid.py")
    files["classical_planner_pid(private, exact fast plan_grid_path)"] = {
        "path": fast.__file__, "sha256": _sha(fast.__file__), "dev_tree_copy": Path(fast.__file__).resolve() ==
        (SCRIPTS / "classical_planner_pid.py")}
    ns = types.SimpleNamespace(pm=mods["planner_memory"], jc=mods["journal_controllers"],
                               cp=mods["classical_planner_pid"], cpf=fast)
    return ns, files


NEIGHBOURS = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))   # classical_planner_pid.py:234-243


def occupancy_grid_fast(hg, centers, radii, xs, ys, inflation_m):
    """Bit-identical classical_planner_pid.occupancy_grid_windowed (same windows, same float64 expression
    (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r per cell), all discs in one vectorised pass."""
    import numpy as np
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    radii_i = hg.inflated_radii(np.asarray(radii, dtype=np.float64), inflation_m)
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    occupied = np.zeros((len(ys), len(xs)), dtype=np.bool_)
    if not len(centers):
        return occupied
    x_lo = np.searchsorted(xs, centers[:, 0] - radii_i, side="left") - 1
    x_hi = np.searchsorted(xs, centers[:, 0] + radii_i, side="right") + 1
    y_lo = np.searchsorted(ys, centers[:, 1] - radii_i, side="left") - 1
    y_hi = np.searchsorted(ys, centers[:, 1] + radii_i, side="right") + 1
    c0, c1 = np.maximum(x_lo, 0), np.minimum(x_hi, len(xs))
    r0, r1 = np.maximum(y_lo, 0), np.minimum(y_hi, len(ys))
    width, height = c1 - c0, r1 - r0
    keep = np.nonzero((width > 0) & (height > 0))[0]
    if not len(keep):
        return occupied
    c0, r0, width, height = c0[keep], r0[keep], width[keep], height[keep]
    cx, cy, rr = centers[keep, 0], centers[keep, 1], radii_i[keep] * radii_i[keep]
    span_c, span_r = int(width.max()), int(height.max())
    step = max(1, (1 << 22) // max(span_c * span_r, 1))           # bounded temporaries
    flat = occupied.reshape(-1)
    for lo in range(0, len(keep), step):
        sl = slice(lo, lo + step)
        cols = c0[sl, None] + np.arange(span_c)[None, :]            # [K, C]
        rows = r0[sl, None] + np.arange(span_r)[None, :]            # [K, R]
        col_ok = np.arange(span_c)[None, :] < width[sl, None]
        row_ok = np.arange(span_r)[None, :] < height[sl, None]
        cols_c = np.minimum(cols, len(xs) - 1)
        rows_c = np.minimum(rows, len(ys) - 1)
        dx = xs[cols_c] - cx[sl, None]
        dy = ys[rows_c] - cy[sl, None]
        # the classical expression per cell: (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r
        hit = (dx * dx)[:, None, :] + (dy * dy)[:, :, None] <= rr[sl, None, None]
        hit &= row_ok[:, :, None] & col_ok[:, None, :]
        index = rows_c[:, :, None] * len(xs) + cols_c[:, None, :]
        flat[index[hit]] = True
    return occupied


def make_fast_plan_grid_path(cp):
    """An exact, faster classical_planner_pid.plan_grid_path for module ``cp``: the same prologue (verbatim), the
    occupancy of occupancy_grid_fast, and the same FIFO breadth-first search (same neighbour order, same visit and
    parent rule) on a flat, border-padded byte grid; returns the same array (bit for bit, test_d22_units)."""
    import numpy as np
    from collections import deque

    def plan_grid_path(start_xy, goal_xy, centers, radii, *, cell_m, inflation_m, padding_m=6.0, snap_start_m=0.0):
        hg = cp.hazard_geometry()
        if cell_m <= 0.0 or padding_m <= 0.0:
            raise ValueError("cell_m and padding_m must be positive")
        start = np.asarray(start_xy, dtype=np.float64).reshape(2)
        goal = np.asarray(goal_xy, dtype=np.float64).reshape(2)
        centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
        radii = np.asarray(radii, dtype=np.float64).reshape(-1)
        radii_i = hg.inflated_radii(radii, inflation_m)
        if float(np.linalg.norm(goal - start)) <= cell_m:
            return np.vstack((start, goal))
        if len(centers):
            x_min = min(float(start[0]), float(goal[0]), float(np.min(centers[:, 0] - radii_i)))
            x_max = max(float(start[0]), float(goal[0]), float(np.max(centers[:, 0] + radii_i)))
            y_min = min(float(start[1]), float(goal[1]), float(np.min(centers[:, 1] - radii_i)))
            y_max = max(float(start[1]), float(goal[1]), float(np.max(centers[:, 1] + radii_i)))
        else:
            x_min = min(float(start[0]), float(goal[0]))
            x_max = max(float(start[0]), float(goal[0]))
            y_min = min(float(start[1]), float(goal[1]))
            y_max = max(float(start[1]), float(goal[1]))
        x_min = math.floor((x_min - padding_m) / cell_m) * cell_m
        x_max = math.ceil((x_max + padding_m) / cell_m) * cell_m
        y_min = math.floor((y_min - padding_m) / cell_m) * cell_m
        y_max = math.ceil((y_max + padding_m) / cell_m) * cell_m
        xs = np.arange(x_min, x_max + 0.5 * cell_m, cell_m)
        ys = np.arange(y_min, y_max + 0.5 * cell_m, cell_m)
        occupied = occupancy_grid_fast(hg, centers, radii, xs, ys, inflation_m)

        def nearest_index(point):
            col = int(np.clip(round((float(point[0]) - x_min) / cell_m), 0, len(xs) - 1))
            row = int(np.clip(round((float(point[1]) - y_min) / cell_m), 0, len(ys) - 1))
            return row, col

        start_idx = nearest_index(start)
        goal_idx = nearest_index(goal)
        if occupied[start_idx] and snap_start_m > 0.0:
            snapped = cp._nearest_free_cell(occupied, start_idx, int(math.ceil(snap_start_m / cell_m)))
            if snapped is not None:
                start_idx = snapped
        if occupied[start_idx] or occupied[goal_idx]:
            return None
        height, width = occupied.shape
        stride = width + 2
        padded = np.ones((height + 2, stride), dtype=np.uint8)
        padded[1:-1, 1:-1] = occupied
        blocked = bytearray(padded.tobytes())
        offsets = tuple(d_row * stride + d_col for d_row, d_col in NEIGHBOURS)
        source = (start_idx[0] + 1) * stride + start_idx[1] + 1
        target = (goal_idx[0] + 1) * stride + goal_idx[1] + 1
        parent = [0] * len(blocked)
        blocked[source] = 1
        queue = deque([source])
        popleft, append = queue.popleft, queue.append
        found = False
        while queue:
            u = popleft()
            if u == target:
                found = True
                break
            for off in offsets:
                v = u + off
                if blocked[v]:
                    continue
                blocked[v] = 1
                parent[v] = u
                append(v)
        if not found:
            return None
        cells = []
        v = target
        while v != source:
            cells.append(v)
            v = parent[v]
        cells.append(source)
        cells.reverse()
        points = np.array([(xs[c % stride - 1], ys[c // stride - 1]) for c in cells], dtype=np.float64)
        return np.vstack((start, points, goal))

    plan_grid_path.g77s22_exact_fast = True
    return plan_grid_path


def private_classical(path):
    """A private instance of classical_planner_pid.py (NOT registered in sys.modules; the shared copy is untouched)
    whose module-level plan_grid_path is the exact fast one; its controller classes are the classical code."""
    spec = importlib.util.spec_from_file_location("_g77s22_classical_planner_pid_fast", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.g77s22_original_plan_grid_path = module.plan_grid_path
    module.plan_grid_path = make_fast_plan_grid_path(module)
    return module


# --------------------------------------------------------------------------------------------- worker pool
def _write_frame(stream, obj):
    data = pickle.dumps(obj, protocol=4)
    stream.write(struct.pack("<Q", len(data)))
    stream.write(data)
    stream.flush()


def _read_frame(stream):
    head = stream.read(8)
    if len(head) != 8:
        return None
    (size,) = struct.unpack("<Q", head)
    data = stream.read(size)
    if len(data) != size:
        return None
    return pickle.loads(data)


class WorkerPool:
    """K worker processes (scripts/g77s22_memory_worker.py), each holding planner_memory.RayReturnMemory for a
    contiguous block of env rows."""

    def __init__(self, num_envs, workers, memory_kwargs, rules, planner_memory_sha256, python=None):
        import numpy as np
        self.n = int(num_envs)
        k = max(1, min(int(workers), self.n))
        bounds = np.linspace(0, self.n, k + 1).round().astype(int)
        self.blocks = [(int(bounds[i]), int(bounds[i + 1])) for i in range(k) if bounds[i + 1] > bounds[i]]
        env = dict(os.environ)
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[name] = "1"
        env.pop("LD_PRELOAD", None)                   # a numpy-only child needs no simulator preload
        self.python = python or sys.executable
        self.procs, self.info, self.closed = [], [], False
        self.worker_sha = _sha(WORKER_PATH)
        for lo, hi in self.blocks:
            proc = subprocess.Popen([self.python, "-I", "-B", str(WORKER_PATH)], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, env=env, cwd=str(SCRIPTS))
            self.procs.append(proc)
        for (lo, hi), proc in zip(self.blocks, self.procs):
            _write_frame(proc.stdin, {"op": "init", "num_envs": hi - lo, "memory_kwargs": dict(memory_kwargs),
                                      "rules": None if rules is None else dict(rules),
                                      "planner_memory_sha256": planner_memory_sha256})
        for proc in self.procs:
            self.info.append(self._reply(proc))
        atexit.register(self.close)
        self.counts = {}
        self.peak = 0
        self.cpu_s = [0.0] * len(self.procs)

    def _reply(self, proc):
        reply = _read_frame(proc.stdout)
        if reply is None:
            raise G77S22Error("memory worker pid %s ended (rc %s)" % (proc.pid, proc.poll()))
        if not reply.get("ok"):
            raise G77S22Error("memory worker pid %s failed: %s" % (proc.pid, reply.get("error")))
        return reply

    def step(self, origins, yaws, rays, max_range, reset_rows):
        """One control step of every row (reset first); returns (sizes [N] int64, points [S, 2] float64 in row
        order)."""
        import numpy as np
        if self.closed:
            raise G77S22Error("the memory workers are closed")
        reset_rows = sorted(int(i) for i in reset_rows)
        for (lo, hi), proc in zip(self.blocks, self.procs):
            _write_frame(proc.stdin, {"op": "step", "reset": [i - lo for i in reset_rows if lo <= i < hi],
                                      "origins": origins[lo:hi], "yaws": yaws[lo:hi], "rays": rays[lo:hi],
                                      "max_range": max_range})
        sizes, points, counts, peak = [], [], {}, 0
        for w, proc in enumerate(self.procs):
            reply = self._reply(proc)
            sizes.append(reply["sizes"])
            points.append(reply["points"])
            for key, value in reply["counts"].items():
                counts[key] = counts.get(key, 0) + int(value)
            peak = max(peak, int(reply["peak"]))
            self.cpu_s[w] = float(reply["cpu_s"])
        self.counts, self.peak = counts, peak
        return np.concatenate(sizes), np.concatenate(points, axis=0)

    def dump(self):
        """Every row's (keys, points, seen, side) and step counter (tests)."""
        out = {"keys": [], "points": [], "seen": [], "side": [], "step": []}
        for proc in self.procs:
            _write_frame(proc.stdin, {"op": "dump"})
        for proc in self.procs:
            reply = self._reply(proc)
            for key in ("keys", "points", "seen", "side"):
                out[key].extend(reply[key])
            out["step"].extend(int(s) for s in reply["step"])
        return out

    def alive(self):
        return not self.closed and all(proc.poll() is None for proc in self.procs)

    def close(self):
        if self.closed:
            return
        self.closed = True
        for proc in self.procs:
            try:
                _write_frame(proc.stdin, {"op": "close"})
                proc.stdin.close()
            except (OSError, ValueError):
                pass
        for proc in self.procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    def record(self):
        return {"workers": len(self.procs), "blocks": [list(b) for b in self.blocks], "python": self.python,
                "worker_path": str(WORKER_PATH), "worker_sha256": self.worker_sha,
                "worker_init": [{k: v for k, v in i.items() if k != "ok"} for i in self.info],
                "worker_cpu_s": [round(c, 3) for c in self.cpu_s]}


class MemoryAdapter:
    """The memory object of the route planner (arm mr): replaces the controller's own RayReturnMemory. update() is
    the controller's _pose call (classical_planner_pid.py:877) and is CHECKED to carry exactly the inputs the workers
    consumed this step; discs() returns the worker memory; reset() is checked against the env resets."""

    def __init__(self, own, hook):
        self.rules = dict(own.rules)
        self.constants = dict(own.constants)
        self.disc_radius = own.disc_radius
        self.num_envs = own.num_envs
        self.hook = hook
        self.expected = None
        self.points = None
        self.update_calls = 0
        self.update_mismatches = 0
        self.reset_calls = 0
        self._own_stamp = own.stamp()

    def arm(self, origins, yaws, rays, max_range, rows_points):
        self.expected = (origins, yaws, rays, float(max_range))
        self.points = rows_points

    def update(self, env_index, origin_xy, yaw, ranges, max_range_m):
        import numpy as np
        i = int(env_index)
        o, y, r, m = self.expected
        self.update_calls += 1
        same = (np.array_equal(np.asarray(origin_xy, dtype=np.float64).reshape(2), o[i])
                and float(yaw) == float(y[i]) and np.array_equal(np.asarray(ranges, dtype=np.float64).reshape(-1), r[i])
                and float(max_range_m) == m)
        if not same:
            self.update_mismatches += 1

    def discs(self, env_index):
        import numpy as np
        points = self.points[int(env_index)]
        return points.copy(), np.full(points.shape[0], self.disc_radius, dtype=np.float64)

    def reset(self, env_ids):
        self.reset_calls += len(list(env_ids))

    def size(self, env_index):
        return int(self.points[int(env_index)].shape[0]) if self.points is not None else 0

    def telemetry(self):
        pool = self.hook.pool
        return {**{k: int(v) for k, v in pool.counts.items()}, "peak_entries": int(pool.peak)}

    def stamp(self):
        return dict(self._own_stamp)


# --------------------------------------------------------------------------------------------- the hook
def _bound(base, name):
    fn = vars(base).get(name) if hasattr(base, "__dict__") else None
    if not callable(fn):
        raise G77S22Error("the env has no instance-bound %s (not a journal hazard_nav env)" % name)
    if getattr(fn, WRAPPER_MARK, False):
        raise G77S22Error("%s is already wrapped by G77 D22 (installed twice?)" % name)
    return fn


class MemoryHook:
    """Wraps the env's instance-bound _reset_idx (memory reset of the reset rows, rule R) and _get_observations (memory
    update from the fresh estimate, then the 72 / 75 extra numbers)."""

    def __init__(self, base, arm, workers=None, python=None):
        import numpy as np
        import torch
        if arm not in ARMS:
            raise G77S22Error("arm must be one of %s (got %r)" % (ARMS, arm))
        reset_fn = _bound(base, "_reset_idx")                  # checked before any worker starts
        obs_fn = _bound(base, "_get_observations")
        self.arm = arm
        self.view = view = EnvView(base)
        task = view.cfg.journal_task
        if task not in TASKS:
            raise G77S22Error("the env's journal task %r is not a hazard_nav journal task %s" % (task, TASKS))
        if int(view.cfg.ray_count) != RAY_COUNT:
            raise G77S22Error("the env has %r rays, not %d" % (view.cfg.ray_count, RAY_COUNT))
        self.task = task
        self.H, self.helper_files = load_helpers()
        pm, jc, cpf = self.H.pm, self.H.jc, self.H.cpf
        self.vessel = vessel = str(view.cfg.vehicle)
        terms = pm.vessel_terms(vessel)
        self.scale = float(terms["length_scale"])
        self.max_range = float(jc.ray_max_range(view.cfg))
        self.cell = pm.PLAN_CELL_REF_M * self.scale
        self.dt = float(view.control_step_s)
        self.n = int(view.num_envs)
        self.device = view.device
        self.memory_kwargs = dict(plan_cell_m=self.cell, replan_every=int(pm.REPLAN_EVERY_STEPS),
                                  length_scale=self.scale, ray_max_range_m=self.max_range,
                                  reference_speed_mps=float(terms["reference_speed_mps"]), control_dt_s=self.dt)
        reference = pm.RayReturnMemory(1, **self.memory_kwargs)
        self.memory_constants = dict(reference.constants)
        self.disc_radius = float(reference.disc_radius)
        self.ladder = tuple(float(r) for r in self.H.cp.journal_memory_ladder(vessel))
        self.clear_width = min(self.ladder)
        self.range_mem = MEMORY_RANGE_FACTOR * self.max_range
        self.pool = WorkerPool(self.n, WORKERS if workers is None else workers, self.memory_kwargs, None,
                               _sha(Path(pm.__file__)), python=python)
        self.ctl = self.adapter = None
        if arm == "mr":
            try:
                gains = jc.load_gains(vessel)
                self.ctl = cpf.JournalMemoryPlannerController(
                    view, replan_every=int(pm.REPLAN_EVERY_STEPS),
                    waypoint_spacing_m=WAYPOINT_SPACING_REF_M * self.scale,
                    accept_radius_m=ACCEPT_RADIUS_REF_M * self.scale, plan_cell_m=self.cell, ladder=self.ladder,
                    gains=gains, max_range_m=self.max_range, vessel=vessel)
                if dict(self.ctl.memory.constants) != self.memory_constants:
                    raise G77S22Error("the planner's memory constants differ from the workers'")
            except Exception:
                self.pool.close()
                raise
            self.adapter = MemoryAdapter(self.ctl.memory, self)
            self.ctl.memory = self.adapter
            self.lookahead = LOOKAHEAD_REF_M * self.scale
            self.gains_file = gains.get("file_sha256")
        self.pending = set()
        self.calls = self.rows = self.resets = 0
        self.t = {"inputs": 0.0, "workers": 0.0, "encode": 0.0, "route": 0.0, "total": 0.0}
        self.route_stats = {"route_rows": 0, "fallback_rows": 0, "carrot_is_goal_rows": 0, "dist_sum": 0.0}
        self.nonfinite = 0
        self.last_sizes = None
        self.base = base
        self.module_sha = module_sha256()
        self.env_module = {"name": type(base).__module__,
                           "path": str(getattr(sys.modules.get(type(base).__module__), "__file__", None))}
        self._np, self._torch = np, torch
        me = self

        def reset_idx(env_ids=None, *args, **kwargs):
            out = reset_fn(env_ids, *args, **kwargs)
            me.on_reset(env_ids)
            return out

        def get_observations(*args, **kwargs):
            before = me.view.journal_estimate
            out = obs_fn(*args, **kwargs)
            est = me.view.journal_estimate
            if est is None or est is before:
                raise G77S22Error("the env's observation did not produce a fresh journal_estimate this step "
                                  "(journal_env_mixin.py:690); the memory hook never estimates again")
            out = dict(out)
            out["policy"] = me.apply(out["policy"])
            return out

        reset_idx.__dict__.update(dict(getattr(reset_fn, "__dict__", None) or {}))
        get_observations.__dict__.update(dict(getattr(obs_fn, "__dict__", None) or {}))
        setattr(reset_idx, WRAPPER_MARK, True)
        setattr(get_observations, WRAPPER_MARK, True)
        base._reset_idx = reset_idx
        base._get_observations = get_observations

    # -- reset side
    def on_reset(self, env_ids):
        torch = self._torch
        if env_ids is None:
            ids = list(range(self.n))
        else:
            ids = [int(i) for i in torch.as_tensor(env_ids).detach().to("cpu").reshape(-1).tolist()]
        if not ids:
            return
        self.pending.update(ids)
        self.resets += len(ids)
        if self.ctl is not None:
            mask = torch.zeros(self.n, dtype=torch.bool)
            mask[ids] = True
            self.ctl.reset(mask)

    # -- step side
    def apply(self, observation):
        np, torch = self._np, self._torch
        if observation.dim() != 2 or tuple(observation.shape) != (self.n, BASE_DIM):
            raise G77S22Error("the hazard_nav policy observation must be [%d, %d] (got %s)"
                              % (self.n, BASE_DIM, tuple(observation.shape)))
        t0 = time.perf_counter()
        jc = self.H.jc
        inputs = jc.read_journal_inputs(self.view)
        origins = inputs.position_world.detach().cpu().numpy().astype(np.float64)
        yaws = inputs.yaw.detach().cpu().numpy().astype(np.float64)
        rays = inputs.rays.detach().cpu().numpy().astype(np.float64)
        if not (np.isfinite(origins).all() and np.isfinite(yaws).all() and np.isfinite(rays).all()):
            raise G77S22Error("non-finite estimate / heading read by the memory hook")
        reset = sorted(self.pending)
        self.pending.clear()
        t1 = time.perf_counter()
        sizes, points = self.pool.step(origins, yaws, rays, self.max_range, reset)
        self.last_sizes = sizes
        t2 = time.perf_counter()
        centers, _radii, active = jc.ray_obstacles(inputs.position_world, inputs.yaw, inputs.rays, self.max_range)
        memory = self.encode(origins, inputs.yaw, centers, active, sizes, points, observation)
        t3 = time.perf_counter()
        if self.arm == "mr":
            offsets = np.concatenate(([0], np.cumsum(sizes)))
            rows_points = [points[offsets[i]:offsets[i + 1]] for i in range(self.n)]
            self.adapter.arm(origins, yaws, rays, self.max_range, rows_points)
            self.ctl.act()
            route = self.route_channels(observation, origins)
            head = torch.cat((route, observation[:, ROUTE_SLICE[1]:]), dim=-1)
        else:
            head = observation
        t4 = time.perf_counter()
        out = torch.cat((head, memory.to(observation.dtype)), dim=-1)
        if not bool(torch.isfinite(out).all()):
            self.nonfinite += 1
            raise G77S22Error("non-finite G77 D22 observation")
        self.calls += 1
        self.rows += self.n
        for key, value in (("inputs", t1 - t0), ("workers", t2 - t1), ("encode", t3 - t2), ("route", t4 - t3),
                           ("total", time.perf_counter() - t0)):
            self.t[key] += value
        return out

    def encode(self, origins, yaw_t, centers, active, sizes, points, observation):
        """[N, 72] float32 on the observation's device (module docstring ENCODING)."""
        np, torch = self._np, self._torch
        dev = observation.device
        n = self.n
        pos = torch.as_tensor(origins, dtype=torch.float64, device=dev)
        rem_env = torch.repeat_interleave(torch.arange(n, device=dev), torch.as_tensor(sizes, device=dev))
        rem = torch.as_tensor(points, dtype=torch.float64, device=dev).reshape(-1, 2)
        act = active.to(dev)
        cur = centers.to(device=dev, dtype=torch.float64)[act]
        cur_env = torch.nonzero(act, as_tuple=False)[:, 0]
        pts = torch.cat((rem, cur), dim=0)
        env = torch.cat((rem_env, cur_env), dim=0)
        yaw = yaw_t.to(device=dev, dtype=torch.float32)
        r_mem = float(self.range_mem)
        step = 2.0 * math.pi / SECTORS
        layer_a = torch.full((n * SECTORS,), r_mem, dtype=torch.float32, device=dev)
        layer_b = torch.full((n * SECTORS,), r_mem, dtype=torch.float32, device=dev)
        if pts.shape[0]:
            rel = (pts - pos[env]).to(torch.float32)
            dist = torch.linalg.vector_norm(rel, dim=-1)
            bearing = torch.atan2(rel[:, 1], rel[:, 0]) - yaw[env]
            sector = torch.remainder(torch.round(bearing / step).to(torch.long), SECTORS)
            near = torch.clamp(dist - float(self.disc_radius), min=0.0)
            layer_a.scatter_reduce_(0, env * SECTORS + sector, near, reduce="amin", include_self=True)
            angles = yaw.unsqueeze(-1) + torch.arange(SECTORS, device=dev, dtype=torch.float32) * step
            dirs = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)          # [N, 36, 2]
            radius = float(self.disc_radius + self.clear_width)
            cols = torch.arange(SECTORS, device=dev)
            for lo in range(0, pts.shape[0], POINT_CHUNK):
                hi = min(lo + POINT_CHUNK, pts.shape[0])
                r = rel[lo:hi]
                e = env[lo:hi]
                de = dirs[e]                                                              # [P, 36, 2]
                along = r[:, 0:1] * de[..., 0] + r[:, 1:2] * de[..., 1]                   # [P, 36]
                cross = r[:, 1:2] * de[..., 0] - r[:, 0:1] * de[..., 1]
                inside = radius * radius - cross * cross
                hit = (along > 0.0) & (inside > 0.0)
                entry = torch.clamp(along - torch.sqrt(torch.clamp(inside, min=0.0)), min=0.0)
                entry = torch.where(hit, entry, torch.full_like(entry, r_mem))
                layer_b.scatter_reduce_(0, (e.unsqueeze(1) * SECTORS + cols).reshape(-1), entry.reshape(-1),
                                        reduce="amin", include_self=True)
        out = torch.cat((layer_a.view(n, SECTORS), layer_b.view(n, SECTORS)), dim=-1) / r_mem
        return torch.clamp(out, 0.0, 1.0)

    def route_channels(self, observation, origins):
        """[N, 3] channels 0-2 of arm mr (module docstring ROUTE HINT)."""
        np, torch = self._np, self._torch
        ctl = self.ctl
        forward = self.view._forward_2d().detach().cpu().numpy().astype(np.float64)
        d0 = self.view.d0_per_env.detach().cpu().numpy().astype(np.float64).reshape(-1)
        out = observation[:, ROUTE_SLICE[0]:ROUTE_SLICE[1]].detach().cpu().numpy().astype(np.float64).copy()
        for i in range(self.n):
            plan = ctl.plans[i]
            if plan is None or bool(ctl.truncated[i]) or len(plan) < 2:
                self.route_stats["fallback_rows"] += 1
                continue
            carrot, remaining, at_goal = carrot_on(plan, max(int(ctl.wp_index[i]) - 1, 0), origins[i],
                                                   self.lookahead)
            u = carrot - origins[i]
            norm = float(np.hypot(u[0], u[1]))
            if norm < 1.0e-6:
                self.route_stats["fallback_rows"] += 1
                continue
            u = u / norm
            f = forward[i]
            out[i, 0] = f[0] * u[0] + f[1] * u[1]
            out[i, 1] = f[0] * u[1] - f[1] * u[0]
            out[i, 2] = min(max(remaining / max(float(d0[i]), 1.0e-6), 0.0), ROUTE_FRACTION_MAX)
            self.route_stats["route_rows"] += 1
            self.route_stats["carrot_is_goal_rows"] += int(at_goal)
            self.route_stats["dist_sum"] += float(out[i, 2])
        return torch.as_tensor(out, dtype=observation.dtype, device=observation.device)

    # -- record
    def problems(self):
        out = []
        if self.calls < 1:
            out.append("the memory hook was installed but never called")
        _reads, denied = self.view.reads()
        unexpected = sorted(k for k in denied if k not in EXPECTED_PROBES)
        if unexpected:
            out.append("the memory method tried to read env members outside the allow-list: %s" % unexpected)
        reads, _ = self.view.reads()
        privileged = sorted(k for k in reads if k.split(".")[0] in PRIVILEGED_NAMES)
        if privileged:
            out.append("privileged env members were read: %s" % privileged)
        if self.adapter is not None and self.adapter.update_mismatches:
            out.append("%d planner memory updates differ from the worker inputs" % self.adapter.update_mismatches)
        if self.nonfinite:
            out.append("non-finite observations: %d" % self.nonfinite)
        for name in ("_reset_idx", "_get_observations"):
            if not getattr(getattr(self.base, name, None), WRAPPER_MARK, False):
                out.append("%s is no longer the D22 wrapper" % name)
        return out

    def summary(self):
        np = self._np
        reads, denied = self.view.reads()
        per_call = (lambda key: round(1.0e3 * self.t[key] / self.calls, 3) if self.calls else None)
        sizes = self.last_sizes
        out = {"installed": True, "version": G77S22_VERSION, "hook_version": HOOK_VERSION, "method": METHOD_NAME,
               "arm": self.arm, "task": self.task, "vessel": self.vessel, "num_envs": self.n,
               "base_obs_dim": BASE_DIM, "obs_dim": OBS_DIM, "memory_slice": list(MEMORY_SLICE),
               "route_slice": list(ROUTE_SLICE) if self.arm == "mr" else None,
               "calls": self.calls, "rows": self.rows, "reset_rows": self.resets,
               "ms_per_call": {k: per_call(k) for k in self.t},
               "memory": {"constants": self.memory_constants, "counts": dict(self.pool.counts),
                          "peak_entries": int(self.pool.peak),
                          "entries_now_max": None if sizes is None else int(np.max(sizes)),
                          "entries_now_mean": None if sizes is None else round(float(np.mean(sizes)), 1)},
               "encoding": {"sectors": SECTORS, "range_m": self.range_mem, "disc_radius_m": self.disc_radius,
                            "clearance_width_m": self.clear_width, "ladder_m": list(self.ladder)},
               "workers": self.pool.record(),
               "env_reads": reads, "env_reads_denied": denied, "expected_probes": list(EXPECTED_PROBES),
               "privileged_reads": sum(v for k, v in reads.items() if k.split(".")[0] in PRIVILEGED_NAMES),
               "helper_files": self.helper_files, "module_sha256": self.module_sha, "env_module": dict(self.env_module),
               "rule": RULE, "legitimacy": LEGITIMACY, "disclosure": DISCLOSURE}
        if self.arm == "mr":
            tele = self.ctl.telemetry()
            rs = dict(self.route_stats)
            rows = rs.pop("dist_sum")
            out["route"] = {**rs, "route_fraction_channel_mean": (rows / rs["route_rows"]) if rs["route_rows"] else None,
                            "lookahead_m": self.lookahead, "replan_every": int(self.ctl.replan_every),
                            "waypoint_spacing_m": self.ctl.spacing, "accept_radius_m": self.ctl.accept,
                            "planner_core": "classical_planner_pid.plan_with_ladder with the exact fast plan_grid_path",
                            "planner": {k: tele[k] for k in ("legs_planned", "unplannable_legs", "hold_steps",
                                                             "escape_plans", "escape_failures", "legs_by_rung")},
                            "adapter": {"update_calls": self.adapter.update_calls,
                                        "update_mismatches": self.adapter.update_mismatches,
                                        "reset_calls": self.adapter.reset_calls},
                            "gains_file_sha256": self.gains_file}
        return out

    def close(self):
        self.pool.close()


def carrot_on(plan, first, position, lookahead):
    """(carrot [2], remaining polyline length from the projection of ``position``, carrot is the plan end) on the
    polyline ``plan`` [M >= 2, 2], projecting onto the segments from index ``first`` on."""
    import numpy as np
    plan = np.asarray(plan, dtype=np.float64)
    first = min(int(first), len(plan) - 2)
    a, b = plan[first:-1], plan[first + 1:]
    ab = b - a
    length2 = np.einsum("ij,ij->i", ab, ab)
    t = np.clip(np.einsum("ij,ij->i", position - a, ab) / np.maximum(length2, 1.0e-18), 0.0, 1.0)
    foot = a + t[:, None] * ab
    m = int(np.argmin(np.einsum("ij,ij->i", foot - position, foot - position)))
    lengths = np.sqrt(length2)
    head = float(np.hypot(*(b[m] - foot[m])))
    remaining = head + float(lengths[m + 1:].sum())
    if remaining <= lookahead:
        return plan[-1].copy(), remaining, True
    budget, cursor = lookahead, foot[m]
    for k in range(m, len(b)):
        left = float(np.hypot(*(b[k] - cursor)))
        if budget <= left and left > 0.0:
            return cursor + (b[k] - cursor) * (budget / left), remaining, False
        budget -= left
        cursor = b[k]
    return plan[-1].copy(), remaining, True


# --------------------------------------------------------------------------------------------- spaces / installer
def patch_spaces(base, dim=OBS_DIM, gym=None, dry=False, before=BASE_DIM):
    """After make_env, BEFORE the skrl wrapper and the runner are built: the env's policy observation space becomes a
    Box of ``dim`` (isaaclab DirectRLEnv._configure_gym_env_spaces builds single_observation_space['policy'] from the
    cfg's 42 and batches it into observation_space; skrl's IsaacLabWrapper reads single_observation_space['policy'],
    so the networks and the RunningStandardScaler get ``dim`` inputs). The cfg is not touched. ``before``: the width
    the space must have now (42 = the hazard_nav journal observation; A11 stage 3 part 2 passes the other families'
    widths)."""
    BASE_DIM = int(before)  # noqa: N806 - the checks below read the expected width under its old name
    if gym is None:
        gym = importlib.import_module("gymnasium")
    batch_space = _batch_space(gym)
    single = getattr(base, "single_observation_space", None)
    table = space_table(single)          # NOT `"policy" in single`: on a gymnasium Dict that tests sample membership
    if table is None or "policy" not in table:
        raise G77S22Error("the env has no single_observation_space['policy'] (got %s; not an isaaclab DirectRLEnv?)"
                          % (type(single).__name__,))
    old = table["policy"]
    if tuple(old.shape) != (BASE_DIM,):
        raise G77S22Error("the policy observation space is %s, not (%d,)" % (tuple(old.shape), BASE_DIM))
    if dry:
        return {"before": [BASE_DIM], "single_type": type(single).__name__}
    new = gym.spaces.Box(low=-math.inf, high=math.inf, shape=(int(dim),), dtype=old.dtype)
    table["policy"] = new
    batched = batch_space(new, int(base.num_envs))
    space = getattr(base, "observation_space", None)
    space_policy = space_table(space) if isinstance(space, gym.spaces.Dict) else None
    if space_policy is not None:
        space_policy["policy"] = batch_space(new, int(base.num_envs))
        kind = "Dict['policy']"
    else:
        base.observation_space = batched
        kind = type(batched).__name__
    after = space_table(base.single_observation_space)["policy"]
    if tuple(after.shape) != (int(dim),):
        raise G77S22Error("the observation-space patch did not take (single policy space %s)" % (tuple(after.shape),))
    return {"before": [BASE_DIM], "after": [int(dim)], "single_type": type(single).__name__,
            "single_policy": type(new).__name__, "observation_space": kind,
            "batched_shape": list(getattr(batched, "shape", ()) or [])}


def space_table(space):
    """The key -> sub-space mapping of an observation space: gymnasium.spaces.Dict keeps it in ``.spaces`` (its own
    ``in`` / ``__contains__`` asks whether a SAMPLE belongs to the space, so ``"policy" in dict_space`` is False even
    when the key exists - the D22 smoke failure of 2026-11-13); a plain dict is its own table; anything else None."""
    table = getattr(space, "spaces", None)
    if isinstance(table, dict):
        return table
    if isinstance(space, dict):
        return space
    return None


def _batch_space(gym):
    utils = getattr(getattr(gym, "vector", None), "utils", None)
    fn = getattr(utils, "batch_space", None)
    if fn is None:
        fn = importlib.import_module(gym.__name__ + ".vector.utils").batch_space
    return fn


def install_memory(base, arm, workers=None, python=None, gym=None):
    """The ONE installer (trainer and scripts/g77s22_eval_launch.py): the hook + the observation-space patch. The
    space is checked BEFORE any worker starts or any env method is wrapped (fail closed, nothing left behind)."""
    patch_spaces(base, OBS_DIM, gym=gym, dry=True)
    hook = MemoryHook(base, arm, workers=workers, python=python)
    try:
        hook.spaces = patch_spaces(base, OBS_DIM, gym=gym)
    except Exception:
        hook.close()
        raise
    return hook


def agent_check(agent):
    """The networks and the state normaliser of the built skrl agent take OBS_DIM inputs (fail closed)."""
    found = {}
    for name, model in sorted((getattr(agent, "models", None) or {}).items()):
        first = None
        for module in getattr(model, "modules", lambda: [])():
            if hasattr(module, "in_features"):
                first = int(module.in_features)
                break
        found[name] = first
    pre = getattr(agent, "_state_preprocessor", None)
    scaler = getattr(pre, "running_mean", None)
    found["state_preprocessor"] = None if scaler is None else int(scaler.numel())
    bad = {k: v for k, v in found.items() if v is not None and v != OBS_DIM}
    if bad or not any(v == OBS_DIM for k, v in found.items() if k != "state_preprocessor") \
            or found["state_preprocessor"] != OBS_DIM:
        raise G77S22Error("the agent does not take %d observation numbers: %s" % (OBS_DIM, found))
    return {"input_features": found, "obs_dim": OBS_DIM, "consistent": True}


# --------------------------------------------------------------------------------------------- trainer side
class Installed:
    """The installed D22 hook of a training run."""

    def __init__(self, blk, base):
        self.blk = blk
        self.hook = install_memory(base, blk["arm"])
        if self.hook.task != blk["task"]:
            raise G77S22Error("the env task %r differs from the D22 block %r" % (self.hook.task, blk["task"]))
        self.agent = None

    def check_agent(self, agent):
        self.agent = agent_check(agent)
        return self.agent

    def summary(self):
        try:
            bad = self.hook.problems()
            if self.agent is None:
                bad.append("the agent's input size was never checked")
            hook = self.hook.summary()
            hook["spaces"] = getattr(self.hook, "spaces", None)
            hook["agent"] = self.agent
        except Exception as exc:  # noqa: BLE001 - recorded; effective() then fails the completion check
            bad, hook = ["%s: %s" % (type(exc).__name__, exc)], None
        finally:
            self.hook.close()
        return {"version": G77S22_VERSION, "block": self.blk, "hook": hook, "problems": bad, "consistent": not bad}


def install(base, plan):
    """None without the switches; else the installed hook (raises G77S22Error). Install right after make_env, BEFORE
    the skrl wrapper / runner (the observation size), before any reset."""
    blk = plan.get("g77s22")
    if blk is None:
        return None
    if plan.get("task") != blk["task"] or plan.get("carrier") != CARRIER:
        raise G77S22Error("the plan's task / carrier differ from the D22 block")
    return Installed(blk, base)


def effective(fix):
    """Completion check: ppo_fix.json carries a consistent g77s22_memory entry."""
    entry = fix.get("g77s22_memory") or {}
    return entry.get("consistent") is True and not entry.get("problems")
