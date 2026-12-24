"""The five controllers and the six iceberg gaps, on top of run_variants.py of the 120-cell pack: its commands and its checks of a finished cell are
used unchanged, but for one word: with the bergs moved the fingerprint of the layout may differ from the original's cell, nothing else.
As a program: lib_ice30.py check <unit> <cell> <exam|smoke> <certificate> <certificate of the original's cell or -> <out.json>
writes {"bad": [...], "question": ...}: question = the 64 scenes as this run really had them, to hold the five controllers against each other.
Its own process for every cell, because the two code trees have modules of the same name."""
import hashlib
import json
import math
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
INC = ROOT / "incoming"
PREPARED = ROOT / "logs" / "prepared.ok.json"
LIB_SHA = "9407f23f4f13"
GAPS = {"base": None, "ice_800": 8.0, "ice_600": 6.0, "ice_400": 4.0, "ice_293": 2.93, "ice_233": 2.33}     # cell -> narrowest water, m
LABELS = {"base": "8-12", "ice_800": "8.00", "ice_600": "6.00", "ice_400": "4.00", "ice_293": "2.93", "ice_233": "2.33"}
UNITS = {"PID_ice": "PID", "MPPI_ice": "MPPI", "IB42M2": "PPO 42", "IB43M2": "PPO 43", "IB44M2": "PPO 44"}
SMOKE_CELL, TASK = "ice_233", "iceberg"
TOL_M = 0.005
OLD_LINE = 'free = {"layout", "spawn_pose"} if v == "var_mirror" else set()'
NEW_LINE = 'free = {"layout"} if v.startswith("ice_") else set()'


def variants():
    """run_variants.py as a module, with this pack's trees, pools and scene list."""
    raw = (INC / "run_variants.py").read_bytes()
    text = raw.decode("utf-8")
    if not hashlib.sha256(raw).hexdigest().startswith(LIB_SHA) or text.count(OLD_LINE) != 1:
        raise SystemExit("REFUSE run_variants.py is not the pinned file")
    V = types.ModuleType("run_variants")
    V.__file__ = str(INC / "run_variants.py")
    exec(compile(text.replace(OLD_LINE, NEW_LINE), V.__file__, "exec"), V.__dict__)
    prep = json.loads(PREPARED.read_text(encoding="utf-8"))
    V.TREE_IDS, V.POOLS, V.EXPECTED, V.TAG = prep["tree_ids"], prep["pools"], ROOT / prep["expected"], "ice30"
    V.other_controllers = lambda u, v, got: []      # done by question() and same_question() instead: start, goal, bergs, time lines
    V.Unit.cert = lambda self, v: self.where.get(v, ROOT / "no_such_certificate.json")
    return V


def unit(V, name, smoke):
    u = V.Unit(name, smoke=smoke)
    u.n, u.where = 64, {}                           # also the smoke runs with the exam's 64 boats
    u.cfg.update(num_envs=64, episodes=64)
    u.cells = [SMOKE_CELL] if smoke else list(GAPS)
    return u


def question(doc, got):
    """{boat: {layout fingerprint, start, yaw, goal, bergs, times}} as measured in this run (certificate + traces, layout frame)"""
    out = {}
    for r in doc["records"]:
        t, v = got[r["env"]], r["referee_vnext"]
        out[str(r["env"])] = {"layout": r["scenario_hashes"]["layout"], "place": [*t["xyw"][0][:2], *t["goal"], *(x for d in t["disks"] for x in d)],
                              "yaw": t["xyw"][0][2], "times": [v["frozen_deadline_s"], v["standard_time_s"], v["extreme_time_s"]]}
    return out


def same_question(a, b):
    """[] when two runs had the same 64 scenes: same layout fingerprint, places to 5 mm, yaw to 0.005 rad, time lines to 0.1 ms"""
    if set(a) != set(b) or len(a) != 64:
        return ["not the same 64 boats"]
    bad = []
    for e in sorted(a, key=int):
        p, q = a[e], b[e]
        if p["layout"] != q["layout"]:
            bad.append("boat %s layout fingerprint" % e)
        elif len(p["place"]) != len(q["place"]) or max(abs(x - y) for x, y in zip(p["place"], q["place"])) > TOL_M or abs(math.remainder(p["yaw"] - q["yaw"], 2 * math.pi)) > TOL_M:
            bad.append("boat %s start, goal or bergs" % e)
        elif max(abs(x - y) for x, y in zip(p["times"], q["times"])) > 1e-4:
            bad.append("boat %s time lines" % e)
    return bad[:5]


def way(points, bergs):
    """How a track got past the bergs: left_gap, right_gap (between the middle berg and a side berg), left_around, right_around (outside of a
    side berg) or not_past. points = [(x, y, ...)] and bergs = [(x, y, r)], middle berg first, in the layout frame (goal along +x, left = +y).
    Two rays run from the middle berg's centre through the side bergs' centres; start and goal lie on different sides of them, so every way
    past crosses one. The last crossing counts; one back towards the start means not past."""
    (x0, y0, _), last = bergs[0], "not_past"
    rays = []
    for x, y, r in bergs[1:]:
        d = math.hypot(x - x0, y - y0)
        rays.append(("left" if y > y0 else "right", (x - x0) / d, (y - y0) / d, d))
    before = None
    for p in points:
        rel = (p[0] - x0, p[1] - y0)
        now = []
        for side, ux, uy, d in rays:
            beyond = rel[0] * uy - rel[1] * ux if side == "left" else rel[1] * ux - rel[0] * uy        # > 0 on the goal's side of the ray's line
            now.append((beyond, rel[0] * ux + rel[1] * uy))
        if before is not None:
            for (side, _, _, d), (b0, a0), (b1, a1) in zip(rays, before, now):
                if (b0 > 0) == (b1 > 0):
                    continue
                along = a0 + (a1 - a0) * (b0 / (b0 - b1))
                if along > 0:
                    last = ("not_past" if b1 <= 0 else side + ("_gap" if along < d else "_around"))
        before = now
    return last


def problems(name, cell, smoke, cert, base):
    V = variants()
    u = unit(V, name, smoke)
    u.where[cell] = Path(cert)
    if base != "-":
        u.where["base"] = Path(base)
    elif not smoke and cell != "base":
        return ["the original's cell of this controller is missing"], None
    bad = V.check(u, cell)
    want = json.loads(V.EXPECTED.read_text(encoding="ascii"))[str(u.seed["seed"])][TASK][V.kind(cell)]
    doc = json.loads(Path(cert).read_text(encoding="utf-8"))
    if len(doc["records"]) != 64 or {(r["env"], r["ep"]) for r in doc["records"]} != {(e, 0) for e in range(64)}:
        return bad + ["not the first episode of each of the 64 boats"], None
    late = [r["env"] for r in doc["records"] if abs(r["referee_vnext"]["frozen_deadline_s"] - want[r["env"]]["deadline_s"]) > 1e-4]
    return bad + (["time limit is not the original one, boats %s" % late[:5]] if late else []), question(doc, V.tracks(u, Path(cert)))


if __name__ == "__main__":
    _, what, name, cell, which, cert, base, out = sys.argv
    if what != "check":
        raise SystemExit(__doc__)
    try:
        bad, q = problems(name, cell, which == "smoke", cert, base)
    except Exception as exc:  # noqa: BLE001
        bad, q = ["check raised %s: %s" % (type(exc).__name__, str(exc)[:300])], None
    with open(out, "x", encoding="utf-8") as f:
        json.dump({"bad": bad, "question": q}, f)
