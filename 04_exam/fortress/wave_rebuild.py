"""Rebuilds what the certificates keep only as a fingerprint, for this cell and for PID, and compares the numbers.  No simulator.
Started by run_fortress_formal.py:  wave_rebuild.py REQUEST.json RESULT.json  (= the harbour pack's; changed: tree and places).  The request holds parameters and
fingerprints only, no outcome.  Two parts, each only when its fingerprints differ:
waves   both seas with the pack's own sea_state.py on this PC's GPU.  The only difference between Linux (PID) and Windows (this PC):
        torch.linspace rounds the wave frequencies once there and twice here.  (Method of the controller's wave_check.py, 2026-12-23.)
places  layout, quarter turn, start pose with the tree's own layout code, on the processor.  A fingerprint that does not come out at once
        is looked for by moving the last digits: one number by up to 4 steps, or two numbers by one step each.  Not found: not found."""
import copy
import hashlib
import importlib
import itertools
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
TREE = Path(__file__).resolve().parent / "tree"
N, LIMIT = 64, 1e-6
MARKED = ("amplitude", "phase", "direction", "freqs")             # what realisation_sha256 covers (hydro_v2_layer.py), in this order
PARTS = MARKED + ("k", "omega")


def load(*packages):
    """The tree's packages without their __init__ (they start the simulator)."""
    for name, path in (("tk", "tasks"), ("tk._shared", "tasks/_shared")) + packages:
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(TREE / path)]
            sys.modules[name] = m


def digest(sea, e):
    h = hashlib.sha256()
    for q in MARKED:
        h.update(np.ascontiguousarray(sea[q][e]).astype("<f4").tobytes())
    return h.hexdigest()


def difference(x, y, angle=False):
    """x = this cell, y = PID. A value is over when it differs by more than 1e-6 of itself AND by more than 1e-6 (or is not a number)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    d = np.abs(x - y)
    if angle:
        d = np.minimum(d % (2 * math.pi), 2 * math.pi - d % (2 * math.pi))
    rel = d / np.maximum(np.abs(y), 1e-300)
    return {"values": int(d.size), "different": int((d != 0).sum()), "max_rel": float(rel.max()), "max_abs": float(d.max()),
            "largest_of_the_smaller": float(np.minimum(rel, d).max()), "over": int((~((rel <= LIMIT) | (d <= LIMIT))).sum())}


# ---- waves
def result(request, windows, linux):
    """windows, linux: {part: float32 array (64, components)}"""
    for q in PARTS:
        if windows[q].shape != linux[q].shape or windows[q].ndim != 2 or len(windows[q]) != N:
            raise SystemExit("wave_rebuild: wrong shape of " + q)
    if len(request["pid"]) != N or len(request["mine"]) != N:
        raise SystemExit("wave_rebuild: not 64 fingerprints")
    return {"linux_equals_pid": sum(digest(linux, e) == request["pid"][e] for e in range(N)),
            "windows_equals_this_cell": sum(digest(windows, e) == request["mine"][e] for e in range(N)),
            "limit": "relative 1e-6 or absolute 1e-6", "parts": {q: difference(windows[q], linux[q], q in ("phase", "direction")) for q in PARTS}}


def once_rounded(a, b, n):
    """torch.linspace(a, b, n) in float32 with a fused multiply-add, as on Linux"""
    f4 = np.float32
    s, e = f4(a), f4(b)
    st, i = (e - s) / f4(n - 1), np.arange(n)
    return np.where(i < n // 2, (float(s) + float(st) * i).astype(f4), (float(e) - float(st) * (n - 1 - i)).astype(f4))


def rebuild(request):
    import torch
    load()
    ss, srng = importlib.import_module("tk._shared.sea_state"), importlib.import_module("tk._shared.scenario_rng")
    dev, w, r = torch.device("cuda:0"), request["parameters"], request["resolved"]
    cfg = ss.SeaStateCfg(enable=True, hs_range=(w["hs_m"],) * 2, tp_range=(w["tp_s"],) * 2, gamma_range=(w["gamma"],) * 2,
                         direction_spread_rad=w["spreading_rad"], n_components=r["n_components"], v2_f_min_over_fp=r["band_min_over_fp"],
                         v2_f_max_over_fp=r["band_max_over_fp"], calm_water_increment=True)
    seas = []
    for linux, who in ((False, "mine"), (True, "pid")):
        world = torch.tensor(request["world_flow_to_rad"][who], dtype=torch.float64)
        sea = ss.SeaState(cfg, N, torch.device("cpu"), physics_version=2)
        sea.device = dev
        for a, v in vars(sea).copy().items():
            if isinstance(v, torch.Tensor):
                setattr(sea, a, v.to(dev))
        if linux:
            d = sea._relative_df
            sea._relative_freqs = torch.tensor(once_rounded(r["band_min_over_fp"] + d / 2, r["band_max_over_fp"] - d / 2, sea.amplitude.shape[1]), device=dev)
        rng = srng.ScenarioRNG(num_envs=N, device=dev, eval_seed=request["seed"])
        rng.reset_idx(torch.arange(N))
        sea.resample(torch.arange(N, device=dev), rng, mean_direction_rad=world)
        seas.append({q: getattr(sea, q).detach().cpu().numpy() for q in PARTS})
    return seas


# ---- places
def numbers(c):
    """Every float of a content, always in the same order."""
    if isinstance(c, dict):
        for k in sorted(c):
            yield from numbers(c[k])
    elif isinstance(c, (list, tuple)):
        for v in c:
            yield from numbers(v)
    elif isinstance(c, float):
        yield c


def moved(c, steps):
    """The content with every number of size s moved by steps[s] last places (one value used in several places moves in all of them)."""
    if isinstance(c, dict):
        return {k: moved(v, steps) for k, v in c.items()}
    if isinstance(c, (list, tuple)):
        return [moved(v, steps) for v in c]
    if isinstance(c, float) and abs(c) in steps:
        v, n = abs(c), steps[abs(c)]
        for _ in range(abs(n)):
            v = float(np.nextafter(v, math.inf if n > 0 else 0.0))
        return math.copysign(v, c)
    return c


def found(content, fingerprint, want, movable=lambda v: True):
    """The content whose fingerprint is `want`: this one, or this one with last digits moved; else None."""
    if fingerprint(content) == want:
        return content
    sizes = sorted({abs(v) for v in numbers(content) if v != 0.0 and movable(v)})
    tries = [{v: n} for v in sizes for n in (1, -1, 2, -2, 3, -3, 4, -4)]
    tries += [{v: a, w: b} for v, w in itertools.combinations(sizes, 2) for a in (1, -1) for b in (1, -1)] if len(sizes) <= 80 else []
    for steps in tries:
        c = moved(content, steps)
        if fingerprint(c) == want:
            return c
    return None


def places(request, build):
    """build(env) -> {item: (content, fingerprint function, which numbers may be moved)}"""
    out, made = {}, {}
    for item, sides in request["items"].items():
        x, y, hit = [], [], {"mine": 0, "pid": 0}
        for env in sorted(sides["mine"], key=int):
            made.setdefault(env, None)
            if made[env] is None:
                made[env] = build(int(env))
            a, b = (found(*made[env][item][:2], sides[who][env], made[env][item][2]) for who in ("mine", "pid"))
            hit["mine"], hit["pid"] = hit["mine"] + (a is not None), hit["pid"] + (b is not None)
            if a is not None and b is not None:
                x += numbers(a)
                y += numbers(b)
        out[item] = {"episodes": len(sides["mine"]), "mine_found": hit["mine"], "pid_found": hit["pid"], "difference": difference(x, y) if x else None}
    return out


def scenes():
    """journal_hazard_nav of the tree: the module the environment itself builds its scenes with."""
    load(("tk.hazard_nav", "tasks/hazard_nav"))
    return importlib.import_module("tk.hazard_nav.journal_hazard_nav")


def fortress(request):
    """build() for the real fortress: journal_hazard_nav's own functions, as the environment calls them at a reset
    (hazard_nav_env.py:3644-3650, 3797; its boat height is the registry's com_height_above_water_m, vehicles_v2.py:845)."""
    J = scenes()
    vessel, tier, seed = request["vessel"], request["geometry_tier"], request["seed"]
    record = J.plans.vessel_record(vessel)
    cfg, geo = J.layouts.cfg, J.layouts.geo

    def always(_):
        return True

    def edge(v):
        """Lengths enter the layout's fingerprint rounded to 1e-6: only a number at the edge of a rounding step can change it."""
        return abs(abs(v * 1e6) % 1.0 - 0.5) < 1e-6

    def build(env):
        s = J.build_scenario("fortress", vessel, tier, seed, env, 0)
        lay, sha, J._sha = s.layout, J._sha, lambda name, content: copy.deepcopy(content)      # the contents themselves instead of their fingerprints
        try:
            c = J.family_hashes(s, record.com_height_above_waterline_m)
        finally:
            J._sha = sha
        named = {k: v for k, v in c["layout"].items() if k != "geometry_hash"}
        geometry = {"start": lay.start.tolist(), "goal": lay.goal.tolist(), "start_heading": float(lay.start_heading_rad), "centers": lay.centers.tolist(),
                    "radii": lay.radii.tolist(), "bounds": [float(v) for v in lay.bounds_m]}

        def layout(g):
            arrays = {k: np.array(g[k], dtype=np.float64) for k in ("start", "goal", "centers", "radii")}
            return sha("layout", dict(named, geometry_hash=geo.geometry_digest(
                task="fortress", vessel=lay.vessel, tier=int(tier), start_heading=g["start_heading"], bounds=list(g["bounds"]),
                contract_version=cfg.CONTRACT_VERSION, vessel_record=record.digest, **arrays)))
        return dict({k: (c[k], lambda content, k=k: sha(k, content), always) for k in ("rotation", "spawn_pose")}, layout=(geometry, layout, edge))
    return build


if __name__ == "__main__":
    asked, doc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), {}
    if "waves" in asked:
        doc["waves"] = result(asked["waves"], *rebuild(asked["waves"]))
    if "places" in asked:
        doc["places"] = places(asked["places"], fortress(asked["places"]))
    with open(sys.argv[2], "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, indent=1) + "\n")
    print("REBUILT", *sorted(doc), flush=True)
