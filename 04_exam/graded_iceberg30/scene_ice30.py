"""The questions, without a simulator (CPU). One process per call, because the code is read out of one tree.
  scene_ice30.py id       <tree>                                   prints the code id of the tree
  scene_ice30.py expected <tree> <out.json> <seed:boats> ...       where the boat, goal and bergs of every question must be, for the original and the
                                                                   five gaps (layout frame: start (0, 0), goal (34, 0)); also proves that only y of
                                                                   the two side bergs changes, that the gap is the one asked for and that the six differ
  scene_ice30.py admit    <tree> <out.csv> <seed> <boats>          the generator's own admission of every question at every gap; always all gaps of
                                                                   all boats; ends with 3 when a question is refused
  scene_ice30.py register <tree> <admission_log.jsonl> <pool>      enters a new question pool into the tree's list (adds one entry, checks nothing else changed)
The generator refuses any two bergs less than 8 m apart (journal_cfg_v2.py, min_edge_gap_m), so by its own rule the gaps below 8 m are outside the
task. In admit that ONE number is the gap asked for; every other rule is the generator's."""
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_ice30 import GAPS, LABELS, way  # noqa: E402

TASK, VESSEL, TIER = "iceberg", "blueboat_v2", 2
LATER_EPISODES = (1, 2, 3)                          # a boat that finishes early starts a further question; those are never counted but must build
OWN_GAP_M, ENDPOINT_M = 8.0, 5.0                     # the generator's rules: between two bergs, and from start or goal to a berg


def modules(tree):
    for name in ["tasks"] + ["tasks." + f.name for f in (tree / "tasks").iterdir() if f.is_dir() and f.name != "__pycache__"]:
        m = types.ModuleType(name)
        m.__path__ = [str(tree / name.replace(".", "/"))]
        sys.modules[name] = m
    J, V = importlib.import_module("tasks.hazard_nav.journal_hazard_nav"), importlib.import_module("tasks.hazard_nav.start_variants")
    need(V.GAPS == {k: g for k, g in GAPS.items() if g}, "the tree and the pack name different gaps")
    return J, V


def need(ok, text):
    if not ok:
        raise SystemExit("REFUSE " + text)


def water(centers, radii):
    """[clear water middle berg - first side berg, - second side berg, side berg - side berg], m, measured on the circles themselves"""
    c, r = np.asarray(centers, dtype=np.float64), np.asarray(radii, dtype=np.float64)
    return [float(np.hypot(*(c[i] - c[j])) - r[i] - r[j]) for i, j in ((0, 1), (0, 2), (1, 2))]


def ends(centers, radii, start, goal):
    """clear water from the start point and from the goal point to the nearest berg, m"""
    return [min(float(np.hypot(*(np.asarray(c) - np.asarray(p)))) - float(r) for c, r in zip(centers, radii)) for p in (start, goal)]


FREE = {"layout", "centers", "geometry_id"}
FREE_LAYOUT = {"centers", "params", "geometry_hash"}


def only_the_side_bergs_move(a, b, kind):
    """Every other field of the question is the original's; of the bergs only y of the two outer ones, inwards and never across the line."""
    for one, two, free in ((a, b, FREE), (a.layout, b.layout, FREE_LAYOUT)):
        for f in dataclasses.fields(one):
            if f.name not in free:
                p, q = getattr(one, f.name), getattr(two, f.name)
                need(p is q or (np.array_equal(p, q) if isinstance(p, np.ndarray) else p == q), "field %s changed with the gap" % f.name)
    p, q = a.layout.params, b.layout.params
    need({k for k in set(p) | set(q) if p.get(k) != q.get(k)} <= {"min_edge_gap_m"}, "another parameter changed with the gap")
    c, d = a.layout.centers, b.layout.centers
    need(np.array_equal(c[:, 0], d[:, 0]) and np.array_equal(c[0], d[0]), "%s: the middle berg or an x changed" % kind)
    need(all(c[i, 1] * d[i, 1] > 0 and abs(d[i, 1]) <= abs(c[i, 1]) + 1e-9 for i in (1, 2)), "%s: a side berg moved outwards or across" % kind)


def expected(tree, out, items):
    J, V = modules(tree)
    back = lambda xy, k: J.quarter_turn_xy(np.asarray(xy, dtype=np.float64), (4 - k) % 4)  # noqa: E731
    r = lambda a: [round(float(x), 6) + 0.0 for x in a]  # noqa: E731
    kinds, doc = ["full"] + list(V.GAPS), {}
    for item in items:
        seed, boats = (int(x) for x in item.split(":"))
        rows = {kind: [] for kind in kinds}
        for env in range(boats):
            for episode in (0,) + LATER_EPISODES:
                formal, seen = J.build_scenario(TASK, VESSEL, TIER, seed, env, episode), set()
                for kind in kinds:
                    s = formal if kind == "full" else V.closed_in(formal, kind)
                    where = "seed %d boat %d episode %d %s" % (seed, env, episode, kind)
                    left, right, sides = water(s.layout.centers, s.layout.radii)
                    if kind == "full":
                        need(min(left, right, sides) >= OWN_GAP_M - 1e-9 and max(left, right) <= OWN_GAP_M + 4.0 + 1e-9, "%s: %.6f %.6f" % (where, left, right))
                    else:
                        need(max(abs(left - V.GAPS[kind]), abs(right - V.GAPS[kind])) < 1e-6 and sides > V.GAPS[kind] + 1e-6, "%s: water %.6f %.6f %.6f" % (where, left, right, sides))
                        only_the_side_bergs_move(formal, s, kind)
                    need(min(ends(s.layout.centers, s.layout.radii, s.layout.start, s.layout.goal)) >= ENDPOINT_M, "%s: a berg is less than 5 m from start or goal" % where)
                    seen.add(np.round(s.layout.centers, 6).tobytes())
                    if episode:
                        continue
                    k = int(s.quarter_turns)
                    rows[kind].append({"quarter_turns": k, "start": r(back(s.start_xy, k)), "yaw": round(J.wrap_angle(s.start_yaw - k * np.pi / 2), 6),
                                       "goal": r(back(s.goal_xy, k)), "deadline_s": round(s.deadline_s, 6),
                                       "disks": [r((*back(c, k), q)) for c, q in zip(s.centers, s.radii)]})
                need(len(seen) == len(kinds), "seed %d boat %d episode %d: only %d different maps of %d" % (seed, env, episode, len(seen), len(kinds)))
        doc[str(seed)] = {TASK: rows}
        print("seed", seed, "boats", boats, "six different maps for every boat and question")
    with open(out, "x", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(doc, separators=(",", ":"), sort_keys=True) + "\n")


def admit(tree, out, seed, boats):
    """journal_layouts_v2.build_layout's own call of admit_final_layout and its route budget, with the gap as the only new number."""
    J, V = modules(tree)
    L = J.layouts
    record = L.cfg.vessel_record(VESSEL)
    vessel, tier = record.geometry, L.geo.physical_tier(TIER, record.geometry)
    rows = []
    for env in range(boats):
        s = J.build_scenario(TASK, VESSEL, TIER, seed, env, 0)
        lay, p = s.layout, s.layout.params
        for cell, gap in GAPS.items():
            centers = lay.centers if gap is None else V.moved_bergs(lay.centers, lay.radii, gap)
            adm = L.geo.admit_final_layout(
                vessel=vessel, tier=tier, start=lay.start, goal=lay.goal, centers=centers, radii=lay.radii, bounds_m=lay.bounds_m, via_points=(),
                requested_count=int(p["requested_count"]), count_mode="exact", compulsory_gates=(), forbid_direct_shortcut=False,
                pair_gap_indices=lay.field_indices, min_pair_surface_gap_m=p["min_edge_gap_m"] if gap is None else gap,
                start_heading_rad=float(lay.start_heading_rad), goal_heading_rad=lay.goal_heading_rad, cell_m=p["grid_cell_m"])
            reasons = list(adm.reasons)
            length = adm.witness.time_equivalent_length_m if adm.admitted else float("nan")
            if adm.admitted and length > p["route_budget_m"] + 1.0e-9:
                reasons.append("nominal_route_exceeds_budget")
            if gap is None:                                    # the rebuilding itself, held against the generator's original
                need(not reasons and abs(length - lay.nominal_route_length_m) < 1e-6, "seed %d boat %d: the rebuilt original is not the original" % (seed, env))
            left, right, sides = water(centers, lay.radii)
            at_start, at_goal = ends(centers, lay.radii, lay.start, lay.goal)
            bergs = [(*c, q) for c, q in zip(centers, lay.radii)]
            rows.append(dict(
                seed=seed, env=env, gap=LABELS[cell], admitted=int(not reasons), reasons=" ".join(reasons), water_1_m="%.6f" % left, water_2_m="%.6f" % right,
                between_side_bergs_m="%.3f" % sides, start_to_berg_m="%.3f" % at_start, goal_to_berg_m="%.3f" % at_goal,
                hull_room_each_side_m="%.3f" % (0.5 * (min(left, right) - vessel.beam_m)), allowed_by_the_own_8_m_rule=int(min(left, right, sides) >= OWN_GAP_M - 1e-9),
                route_m="%.3f" % length, original_route_m="%.3f" % lay.nominal_route_length_m, route_way=way(adm.witness.vertices_m, bergs) if adm.admitted else "",
                cruise_m_s="%.3f" % record.cruise_speed_m_s, deadline_s="%.4f" % lay.deadline_s))
    with open(out, "x", encoding="ascii", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    bad = [r for r in rows if not r["admitted"]]
    print("ADMITTED", len(rows) - len(bad), "of", len(rows), "seed", seed)
    for r in bad[:20]:
        print("NOT ADMITTED", r["gap"], "boat", r["env"], r["reasons"])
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
