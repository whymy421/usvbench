"""Harbour / docking geometry read from the code trees (no simulation), the virtual end points and x_h.

`tree_context(tree_dir)` makes `import tasks._shared...` resolve to ONE tree for the length of a with-block and puts
sys.modules back afterwards (the six trees all call their packages `tasks` / `scripts`).
"""
from __future__ import annotations

import contextlib
import math
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config as C


# ---------------------------------------------------------------------------------------------- tree import helpers
@contextlib.contextmanager
def tree_context(tree_dir):
    """sys.path / sys.modules scoped to one code tree (the `tasks` and `scripts` packages of that tree only)."""
    tree_dir = str(Path(tree_dir))
    saved_modules = {k: v for k, v in sys.modules.items() if k == "tasks" or k.startswith("tasks.")
                     or k == "scripts" or k.startswith("scripts.")}
    for k in saved_modules:
        del sys.modules[k]
    saved_path = list(sys.path)
    sys.path.insert(0, tree_dir)
    sys.dont_write_bytecode, saved_flag = True, sys.dont_write_bytecode
    try:
        yield tree_dir
    finally:
        sys.dont_write_bytecode = saved_flag
        for k in [k for k in sys.modules if k == "tasks" or k.startswith("tasks.")
                  or k == "scripts" or k.startswith("scripts.")]:
            del sys.modules[k]
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


def stub_package(name, directory):
    """Register `name` as a package whose submodules load from `directory` WITHOUT running its __init__ (the task
    packages' __init__ files register gym envs and import isaaclab)."""
    module = types.ModuleType(name)
    module.__path__ = [str(directory)]
    module.__package__ = name
    sys.modules[name] = module
    return module


def code_tree_sha(tree_dir):
    """sha256 of the code tree = scripts/code_tree.manifest_from_tree(root)[2] of that tree (what the training records
    call code_tree_sha256)."""
    import importlib.util
    path = Path(tree_dir) / "scripts" / "code_tree.py"
    spec = importlib.util.spec_from_file_location("_splice_code_tree_%s" % abs(hash(str(path))), str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        return module.manifest_from_tree(str(tree_dir))[2]
    finally:
        sys.modules.pop(spec.name, None)


def tree_ids(keys=None):
    """{tree key: {sha256, id8, known_id8, matches}} for the code trees (slow: hashes every file once)."""
    out = {}
    for key, d in C.TREE_DIRS.items():
        if keys is not None and key not in keys:
            continue
        sha = code_tree_sha(d)
        known = C.KNOWN_TREE_IDS.get(key)
        out[key] = {"dir": str(d), "sha256": sha, "id8": sha[:8], "known_id8": known,
                    "matches": None if known is None else sha[:8] == known}
    return out


# ---------------------------------------------------------------------------------------------- vessel constants
def vessel_constants(tree_dir=None, vessel=C.VESSEL):
    """(u_top, r_max, source): the numbers the trainer divides the speed / yaw rate by."""
    tree_dir = tree_dir or C.TREE_DIRS["reach"]
    try:
        with tree_context(tree_dir):
            import tasks._shared.ppo_vnext_a11_terms as TM
            import tasks._shared.journal_referee_vnext as R
            consts = TM.vessel_constants(vessel)
            return float(R.U_TOP_MPS["blueboat"]), float(consts["r_max_rps"]), "tree"
    except Exception as exc:  # noqa: BLE001 - the literals are the same numbers (a test pins them)
        return C.U_TOP_MPS, C.R_MAX_RPS, "fallback (%s: %s)" % (type(exc).__name__, str(exc)[:80])


def kext_table(name, tree_dir):
    """The k table `name` ('v1' / 'v2' / 'bing') of a tree, read as plain JSON (no import): dict with k_standard, calm
    k_extreme and the sha256."""
    import hashlib
    import json
    path = Path(tree_dir) / "tasks" / "_shared" / C.KEXT_FILES[name]
    raw = path.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    return {"name": name, "file": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
            "k_standard": float(doc["k_standard"]), "k_extreme": float(doc["k_extreme"]["calm"]["0"])}


# ---------------------------------------------------------------------------------------------- harbour layout
@dataclass(frozen=True)
class HarbourGeometry:
    gate_x: tuple                   # departure_1, departure_2, transit_exit
    gate_y: tuple                   # their centre y
    gate_half_width_m: float
    x_open: float                   # berth mouth line x
    berth_xy: tuple                 # berth point (the success circle centre)
    berth_heading: float
    slip_opening_x: float           # berth frame
    slip_back_x: float
    slip_half_width: float
    wall_radius: float
    position_tolerance_m: float
    heading_tolerance_rad: float
    speed_tolerance_mps: float
    hold_s: float
    dock_approach_m: float          # docking start: this far in front of the mouth line
    dock_lateral_max_m: float
    dock_heading_offset_max_rad: float
    source: str

    @property
    def mouth_xy(self):
        return (self.x_open, self.berth_xy[1])


def _fallback_geometry():
    return HarbourGeometry((5.0, 15.0, 50.0), (0.0, 0.0, 0.0), 3.0, 65.0, (72.0, 0.0), 0.0, -7.0, 0.856825846247375,
                           2.93 / 2.0, 0.35, 2.5, math.radians(15.0), 0.3, 5.0, 12.0, 3.0, math.radians(45.0),
                           "fallback literals (journal_cfg_v2 tier 2)")


def harbour_geometry(tree_dir=None, tier=C.TIER, vessel=C.VESSEL, check_layout=True):
    """Harbour + docking geometry from journal_cfg_v2.resolve_task_geometry; with `check_layout` the gate midpoints and
    the berth point are also read from a real journal_layouts_v2.build_layout('harbour_mission', ...) (seed 0..2) and
    must agree with the parameter derivation (gate centres at y = 0)."""
    tree_dir = tree_dir or C.TREE_DIRS["reach"]
    try:
        with tree_context(tree_dir):
            import tasks._shared.journal_cfg_v2 as J
            hp = dict(J.resolve_task_geometry("harbour_mission", tier, vessel))
            dp = dict(J.resolve_task_geometry("docking", tier, vessel))
            fs, fl = float(hp["field_start_x_m"]), float(hp["field_length_m"])
            x_open = fs + fl + float(hp["berth_offset_m"])
            berth_x = x_open - float(hp["slip_opening_x_m"])
            gate_x = tuple(float(g) for g in hp["departure_gate_x_m"]) + (fs + fl,)
            geom = HarbourGeometry(
                gate_x, (0.0, 0.0, 0.0), 0.5 * float(hp["virtual_gate_width_m"]), x_open, (berth_x, 0.0), 0.0,
                float(hp["slip_opening_x_m"]), float(hp["slip_back_face_x_m"]), 0.5 * float(hp["slip_free_width_m"]),
                float(hp["wall_radius_m"]), float(hp["position_tolerance_m"]), float(hp["heading_tolerance_rad"]),
                float(hp["speed_tolerance_m_s"]), float(hp["hold_s"]), float(dp["approach_distance_m"]),
                float(dp["lateral_offset_max_m"]), float(dp["heading_offset_max_rad"]), "tree journal_cfg_v2")
            if check_layout:
                import tasks._shared.journal_layouts_v2 as L
                for seed in (0, 1, 2):
                    lay = L.build_layout("harbour_mission", tier, vessel, np.random.default_rng(seed))
                    names = [g.name for g in lay.gates]
                    mids = {g.name: tuple(float(v) for v in g.midpoint_m) for g in lay.gates}
                    for name, x in zip(("departure_1", "departure_2", "transit_exit"), gate_x):
                        if mids[name] != (x, 0.0):
                            raise ValueError("layout gate %s at %r, parameters say (%r, 0)" % (name, mids[name], x))
                    if mids["berth_mouth"] != (x_open, 0.0) or tuple(float(v) for v in lay.goal) != (berth_x, 0.0):
                        raise ValueError("layout mouth %r / berth %r disagree with the parameters"
                                         % (mids["berth_mouth"], tuple(lay.goal)))
                    if names[:3] != ["departure_1", "departure_2", "transit_exit"]:
                        raise ValueError("unexpected gate order %r" % (names,))
            return geom
    except Exception as exc:  # noqa: BLE001
        geom = _fallback_geometry()
        return HarbourGeometry(**{**geom.__dict__, "source": "fallback literals (%s: %s)"
                                  % (type(exc).__name__, str(exc)[:100])})


# ---------------------------------------------------------------------------------------------- virtual end points
def virtual_end(segment, geom: HarbourGeometry):
    """The end point each segment's policy is told to reach (task sheet "虚拟终点")."""
    if segment == 0:                                        # 8 m behind gate 2 -> (23, 0)
        return np.array((geom.gate_x[1] + C.VIRTUAL_END_1_AFTER_GATE_M, geom.gate_y[1]), dtype=np.float64)
    if segment == 1:                                        # trial A (2026-12-21): the docking handover point (53, 0),
        return np.array((C.X_H_M, geom.gate_y[2]), dtype=np.float64)   # no longer the berth mouth (65, berth y)
    if segment == 2:                                        # the harbour's own berth point
        return np.array(geom.berth_xy, dtype=np.float64)
    raise ValueError("segment must be 0, 1 or 2 (got %r)" % (segment,))


def gates_centred_on_y0(geom: HarbourGeometry, tol=1.0e-9):
    """Task sheet: "先核两道门是否以 y=0 为中心" -> (True/False, [centre y of gate 1, gate 2])."""
    ys = [float(y) for y in geom.gate_y[:2]]
    return all(abs(y) <= tol for y in ys), ys


# ---------------------------------------------------------------------------------------------- x_h
class HandoverGeometryError(ValueError):
    """x_h is outside the allowed 50 .. 65 window (or the docking start cannot be placed): stop."""


def dock_handover_x(geom: HarbourGeometry, window=C.X_H_RANGE):
    """x_h of the harbour = C.X_H_M = 53.0 m (总管 12-19 的决定): the docking policy's formal start is `dock_approach_m`
    (12 m) in front of the berth-mouth line (journal_cfg_v2 approach_distance_m = 12), measured along the gate line, so
    x_h = x_open - approach = 65 - 12 = 53.  The default is the constant; the value derived from the geometry must agree
    with it (else the harbour geometry changed: stop).  The other reading (52.765, the axis point as far from the berth
    point as the farthest formal start) is NOT used and not reported as an option."""
    derived = geom.x_open - geom.dock_approach_m
    if abs(derived - C.X_H_M) > 1.0e-9:
        raise HandoverGeometryError("x_h = %.4f derived from the geometry (x_open %.3f - approach %.3f) is not the fixed %.1f"
                                    % (derived, geom.x_open, geom.dock_approach_m, C.X_H_M))
    x_h = C.X_H_M
    out = {"x_h": x_h, "x_h_rule": "离门 12 m，按门线量 (x_open - approach)", "approach_m": geom.dock_approach_m,
           "lateral_max_m": geom.dock_lateral_max_m, "x_open": geom.x_open, "berth_x": geom.berth_xy[0],
           "window": tuple(window)}
    if not (window[0] <= x_h <= window[1]):
        raise HandoverGeometryError("x_h = %.4f is outside the allowed window %r (x_open %.3f, approach %.3f)"
                                    % (x_h, window, geom.x_open, geom.dock_approach_m))
    return out


def handover_lines(geom: HarbourGeometry):
    """x of the two handover lines: segment 0 -> 1 at gate 2 (x = 15), segment 1 -> 2 at x_h."""
    return {"exit_to_field_x": geom.gate_x[1], "field_to_dock_x": dock_handover_x(geom)["x_h"]}
