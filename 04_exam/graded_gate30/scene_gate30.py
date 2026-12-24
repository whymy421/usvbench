"""The questions, without a simulator (CPU). One process per call, because the code is read out of one tree.
  scene_gate30.py id       <tree>                                   prints the code id of the tree
  scene_gate30.py expected <tree> <out.json> <seed:boats> ...       where the boat, goal and posts of every question must be, for all six widths
                                                                    (layout frame: start (0, 0), goal (27, 0)); also proves that only the posts change
  scene_gate30.py admit    <tree> <out.csv> <seed> <boats>          the generator's own admission of every question at every width; always all widths
                                                                    of all boats; ends with 3 when a question is refused
  scene_gate30.py register <tree> <admission_log.jsonl> <pool>      enters a new question pool into the tree's list (adds one entry, checks nothing else changed)"""
import csv
import dataclasses
import hashlib
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
TASK, VESSEL, TIER = "forced_crossing", "blueboat_v2", 2
LATER_EPISODES = (1, 2, 3)                          # a boat that finishes early starts a further question; those are never counted but must build


def modules(tree):
    for name in ["tasks"] + ["tasks." + f.name for f in (tree / "tasks").iterdir() if f.is_dir() and f.name != "__pycache__"]:
        m = types.ModuleType(name)
        m.__path__ = [str(tree / name.replace(".", "/"))]
        sys.modules[name] = m
    return importlib.import_module("tasks.hazard_nav.journal_hazard_nav"), importlib.import_module("tasks.hazard_nav.start_variants")


def need(ok, text):
    if not ok:
        raise SystemExit("REFUSE " + text)


def opening(s):
    """(clear width between the two posts at the opening, m; their middle) measured on the posts themselves, layout frame"""
    lay = s.layout
    x, y = lay.extras["wall_x_m"], lay.extras["gate_y_m"]
    wall = [(float(c[1]), float(r)) for c, r in zip(lay.centers, lay.radii) if abs(c[0] - x) < 1e-6]
    low = max(c + r for c, r in wall if c < y)
    high = min(c - r for c, r in wall if c > y)
    return high - low, 0.5 * (low + high)


FREE = {"layout", "centers", "radii", "static_slots", "route", "site_index", "geometry_id"}
FREE_LAYOUT = {"centers", "radii", "structural_indices", "requested_obstacle_count", "gates", "params", "geometry_hash"}


def same_but_the_posts(a, b):
    """Every other field of the question is the original's."""
    for one, two, free in ((a, b, FREE), (a.layout, b.layout, FREE_LAYOUT)):
        for f in dataclasses.fields(one):
            if f.name not in free:
                p, q = getattr(one, f.name), getattr(two, f.name)
                need(p is q or (np.array_equal(p, q) if isinstance(p, np.ndarray) else p == q), "field %s changed with the gate" % f.name)


def expected(tree, out, items):
    J, V = modules(tree)
    back = lambda xy, k: J.quarter_turn_xy(np.asarray(xy, dtype=np.float64), (4 - k) % 4)  # noqa: E731
    r = lambda a: [round(float(x), 6) + 0.0 for x in a]  # noqa: E731
    kinds, doc = ["full"] + list(V.GATES), {}
    for item in items:
        seed, boats = (int(x) for x in item.split(":"))
        rows = {kind: [] for kind in kinds}
        for env in range(boats):
            for episode in (0,) + LATER_EPISODES:
                formal = J.build_scenario(TASK, VESSEL, TIER, seed, env, episode)
                centre = formal.layout.extras["gate_y_m"]
                for kind in kinds:
                    s = formal if kind == "full" else V.narrowed(formal, kind)
                    width, middle = opening(s)
                    want = V.GATES.get(kind, 2.93)
                    need(abs(width - want) < 1e-6 and abs(middle - centre) < 1e-6, "seed %d boat %d %s: opening %.6f at %.6f" % (seed, env, kind, width, middle))
                    same_but_the_posts(formal, s)
                    if episode:
                        continue
                    k = int(s.quarter_turns)
                    rows[kind].append({"quarter_turns": k, "start": r(back(s.start_xy, k)), "yaw": round(J.wrap_angle(s.start_yaw - k * np.pi / 2), 6),
                                       "goal": r(back(s.goal_xy, k)), "deadline_s": round(s.deadline_s, 6), "gate": r((s.layout.extras["wall_x_m"], centre)),
                                       "disks": [r((*back(c, k), q)) for c, q in zip(s.centers, s.radii)]})
        doc[str(seed)] = {TASK: rows}
        print("seed", seed, "boats", boats, "posts", {k: [min(len(x["disks"]) for x in v), max(len(x["disks"]) for x in v)] for k, v in rows.items()})
    with open(out, "x", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(doc, separators=(",", ":"), sort_keys=True) + "\n")


def admit(tree, out, seed, boats):
    """journal_layouts_v2.build_layout's own call of admit_final_layout and its route budget, with the width as the only new number."""
    J, V = modules(tree)
    L = J.layouts
    geo, vessel = L.geo, L.cfg.vessel_record(VESSEL).geometry
    own = geo.physical_tier(TIER, vessel)
    rows = []
    for env in range(boats):
        s = J.build_scenario(TASK, VESSEL, TIER, seed, env, 0)
        lay = s.layout
        for width in [own.physical_surface_gap_m] + list(V.GATES.values()):
            original = width == own.physical_surface_gap_m
            blank = dict(seed=seed, env=env, width_m="%.2f" % width, admitted=0, reasons="", posts=0, hull_room_each_side_m="%.3f" % (0.5 * (width - vessel.beam_m)),
                         route_m="nan", original_route_m="%.3f" % lay.nominal_route_length_m, route_budget_m="nan", deadline_s="%.4f" % lay.deadline_s)
            try:
                cand, p = V.rebuilt(s, width)
            except ValueError as exc:                          # the generator does not even lay the wall: a no like the others
                rows.append(dict(blank, reasons=str(exc).replace("\n", " ")))
                continue
            w, m = width - vessel.beam_m, own.planning_margin_m
            tier = own if original else geo.PhysicalTier(
                TIER, width, w, m, w - 2.0 * m, own.length_scale, geo.centred_heading_tolerance(vessel.length_m, vessel.beam_m, width - 2.0 * m))
            adm = geo.admit_final_layout(
                vessel=vessel, tier=tier, start=cand["start"], goal=cand["goal"], centers=cand["centers"], radii=cand["radii"], bounds_m=cand["bounds"],
                via_points=cand["vias"], requested_count=len(cand["structural"]), count_mode="exact", compulsory_gates=cand["compulsory"],
                forbid_direct_shortcut=cand.get("forbid_direct", False), pair_gap_indices=None,
                min_pair_surface_gap_m=p.get("min_pair_surface_gap_m", p.get("min_edge_gap_m")), start_heading_rad=cand["heading"],
                goal_heading_rad=cand.get("goal_heading"), cell_m=p["grid_cell_m"])
            reasons = list(adm.reasons)
            if adm.admitted and adm.witness.time_equivalent_length_m > p["route_budget_m"] + 1.0e-9:
                reasons.append("nominal_route_exceeds_budget")
            if len(cand["radii"]) > int(J.plans.STATIC_CAPACITY[TASK]):
                reasons.append("more_posts_than_the_storage_holds")
            if original:                                       # the rebuilding itself, held against the generator's original
                need(not reasons and cand["centers"].shape == lay.centers.shape and float(np.abs(cand["centers"] - lay.centers).max()) < 1e-9
                     and np.array_equal(cand["radii"], lay.radii) and abs(adm.witness.time_equivalent_length_m - lay.nominal_route_length_m) < 1e-6,
                     "seed %d boat %d: the rebuilt original is not the original" % (seed, env))
            length = adm.witness.time_equivalent_length_m if adm.admitted else float("nan")
            rows.append(dict(blank, admitted=int(not reasons), reasons=" ".join(reasons), posts=len(cand["radii"]), route_m="%.3f" % length,
                             route_budget_m="%.3f" % p["route_budget_m"]))
    with open(out, "x", encoding="ascii", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    bad = [r for r in rows if not r["admitted"]]
    print("ADMITTED", len(rows) - len(bad), "of", len(rows), "seed", seed)
    for r in bad[:20]:
        print("NOT ADMITTED", r["width_m"], "boat", r["env"], r["reasons"])
    need(len(rows) == boats * 6, "%d rows, not %d" % (len(rows), boats * 6))
    return 3 if bad else 0


def register(tree, log, pool):
    """As pin.py of the 120-cell pack: the tool's record, cut to the fields the list already has."""
    lines = Path(log).read_text(encoding="ascii").splitlines()
    need(len(lines) == 1, "%s does not hold one record" % log)
    rec = json.loads(lines[0])
    need(hashlib.sha256(Path(pool).read_bytes()).hexdigest() == rec["sha256"] and Path(pool).name == rec["file"], "the pool is not the one of the record")
    dump = lambda x: (json.dumps(x, indent=1, sort_keys=True) + "\n").encode("ascii")  # noqa: E731
    p = tree / "tasks" / "hazard_nav" / "d7_pools" / "MANIFEST.json"
    raw = p.read_bytes()
    doc, seed = json.loads(raw), str(rec["seed"])
    need(dump(doc) == raw, "the pool list has another format")
    old = doc["seeds"]["11002"]
    shape = set(old["pools"]["%s__%s__seed11002.json.gz" % (TASK, VESSEL)])
    entry = {k: x for k, x in rec.items() if k in shape}
    need(set(entry) == shape, "the record lacks fields %s" % sorted(shape - set(entry)))
    table = {"grid": dict(old["grid"], seed=int(seed)), "pools": {rec["file"]: entry}}
    if seed in doc["seeds"]:
        need(doc["seeds"][seed] == table, "seed %s is in the list with another pool" % seed)
    else:
        doc["seeds"][seed] = table
        p.write_bytes(dump(doc))
        after = json.loads(p.read_bytes())
        del after["seeds"][seed]
        need(after == json.loads(raw), "more than one entry changed in the pool list")
    print("REGISTERED", seed, rec["sha256"])


def main():
    what, tree = sys.argv[1], Path(sys.argv[2]).resolve()
    if what == "id":
        sys.path.insert(0, str(tree / "scripts"))
        import code_tree
        print(code_tree.manifest_from_tree(tree)[2])
    elif what == "expected":
        expected(tree, sys.argv[3], sys.argv[4:])
    elif what == "admit":
        return admit(tree, sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif what == "register":
        register(tree, sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
