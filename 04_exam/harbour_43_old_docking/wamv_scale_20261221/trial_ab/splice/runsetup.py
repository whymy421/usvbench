"""What each trial needs, and the CPU checks 1 / 3 / 4 for it (no simulator).  build_setup() writes the numbers the
simulator process needs (harbour geometry, hull polygon) so that process never imports a second code tree."""
from __future__ import annotations

import dataclasses

import numpy as np

from . import artifacts as ART
from . import checks
from . import config as C
from . import geometry as G
from . import policy_io as P
from . import trial as T
from .adapter import HarbourState, SegmentAdapter

SEEDS = {}                              # empty until use_chain(): no chain, no run. One training seed for all three segments
CHAIN = None
POLICIES = {"A": ("reach", "scatter", "docking"), **T.METHODS}


def use_chain(seed):
    """Seed 43 -> 43-43-43, seed 42 -> 42-42-42. There is no way to name a mixed chain here."""
    global CHAIN
    facts = ART.check_chain(seed)                                   # the files belong together, or ChainRefused
    CHAIN = int(seed)
    SEEDS.clear()
    SEEDS.update({t: CHAIN for t in POLICIES["A"]})
    return facts


def resolve(task):
    if task not in SEEDS:
        raise checks.PreflightError("no chain chosen (use_chain), or %s is not a segment of it" % task)
    res = ART.resolve(task, SEEDS[task])
    if res["checkpoint"] is None or not res["checkpoint_matches_exam"] or res["exam_sha256"] is None:
        raise checks.PreflightError("%s s%d: %s" % (task, SEEDS[task], "; ".join(res["stubs"])))
    return res


def build_setup(trial, dock_hide_rays_behind_x=None, exit_hide_rays_ahead_x=None):
    """{geometry, hull, checkpoints} of one trial (+ the ray switches, trial A only, when they are on)."""
    if (dock_hide_rays_behind_x, exit_hide_rays_ahead_x) != (None, None) and trial != "A":
        raise checks.PreflightError("the ray switches are for trial A only")
    geom = G.harbour_geometry()
    if trial == "A" and geom.source != "tree journal_cfg_v2":
        raise checks.PreflightError("harbour geometry not read from the tree: %s" % geom.source)
    out = {"trial": trial, "geometry": dataclasses.asdict(geom), "hull": checks._hull_vertices().tolist(),
           "checkpoints": {t: resolve(t)["checkpoint"] for t in POLICIES[trial]}}
    facts = ART.check_chain(CHAIN)
    out.update(chain=CHAIN, chain_sha256={t: f["sha256"] for t, f in facts.items()}, policies=facts,
               docking_policy=dict(facts["docking"]))               # which policies drove; drive.py checks all three
    if dock_hide_rays_behind_x is not None:
        out["dock_hide_rays_behind_x"] = float(dock_hide_rays_behind_x)
    if exit_hide_rays_ahead_x is not None:
        out["exit_hide_rays_ahead_x"] = float(exit_hide_rays_ahead_x)
    return out


def geometry_from(setup):
    return G.HarbourGeometry(**{k: tuple(v) if isinstance(v, list) else v for k, v in setup["geometry"].items()})


def make_adapters(trial, geom, hull, policies, dock_hide_rays_behind_x=None, exit_hide_rays_ahead_x=None):
    """policies: {task: object with .act(raw)}.  Harbour segments 0, 1, 2; fortress adapters in method order."""
    return [SegmentAdapter(C.SPECS[t], i if trial == "A" else 0, geom, policy=policies[t],
                           hull_vertices=hull if C.SPECS[t].carrier == "docking" else None,
                           hide_rays_behind_x=dock_hide_rays_behind_x if C.SPECS[t].carrier == "docking" else None,
                           hide_rays_ahead_x=exit_hide_rays_ahead_x if i == 0 else None)
            for i, t in enumerate(POLICIES[trial])]


def preflight_checks(trial):
    """Check 1 (adapter parity), 3 (k read-back), 4 (training configuration).  Check 2 needs the recorded observations
    and runs after them (replay.py)."""
    geom = G.harbour_geometry()
    tasks = POLICIES[trial]
    results = [checks.check_adapter_parity(keys=tasks, n_cases=24, geom=geom)]
    adapters = {}
    for i, task in enumerate(tasks):
        spec = C.SPECS[task]
        ad = SegmentAdapter(spec, i if trial == "A" else 0, geom,
                            hull_vertices=checks._hull_vertices() if spec.carrier == "docking" else None)
        if trial == "A":
            pos = {0: (0.0, 0.0), 1: (geom.gate_x[1] + 0.5, 0.0), 2: (C.X_H_M, 0.0)}[i]
            end = None
        else:
            pos, end = (-T.START_M, 0.0), np.zeros(2)
        ad.takeover(HarbourState(tick=0, pos_xy=np.array(pos), yaw=0.0, body_vel=np.zeros(3),
                                 rays=np.full(spec.ray_count, spec.ray_max_range_m)), end_xy=end)
        adapters[i] = ad
    results.append(checks.check_k_readback(adapters))
    for task in tasks:
        res = resolve(task)
        ck = P.load_checkpoint(res["checkpoint"])
        r = checks.check_training_config(C.SPECS[task], res.get("ppo_fix"), ck, ck.normalizer,
                                         plan_path=ART.lookup(task, SEEDS[task]).get("plan"))
        r.name = "training_config[%s]" % task
        results.append(r)
    if trial == "A":
        ok, fan = checks.harbour_ray_fan_matches_small_tasks()
        results.append(checks.CheckResult("ray_fan", "pass" if ok else "fail", "harbour vs hazard_nav ray fan", fan))
    return results
