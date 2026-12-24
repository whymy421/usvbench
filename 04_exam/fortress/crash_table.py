"""Where the boats hit, for all 46 cells.  Processor only, after the judge; written down, nothing is judged here.
python -B crash_table.py REQUEST.json     (started by run_fortress_formal.py, step judge)
Out: crashes.csv, one line per crash; crash_places.csv, per cell how many at which place in which segment, and the other bad ends by reason.
All places, speeds and directions are true ones (whole_points.py: at most one control tick, 1/60 s, old), not what the boat believed.
  place          outer / inner, gate post or wall, and its side of that gate's middle line, seen going in (left, right)
  side_of_boat   the pillar's side seen from the bow
  since_handover the last handover the boat had: metres in a straight line and seconds from there to the crash, and its state there
  *_against_course  0 = the current / wind goes the way the boat went at the last handover, 180 = straight against it, + = it pushes to the left
  *_to_pillar    1 = it goes straight from the boat to the pillar that was hit, -1 = straight away from it"""
import collections
import csv
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np

import wave_rebuild as W

HANDOVER = ("offset_m", "bow_off_axis_deg", "course_off_axis_deg", "speed_mps", "sway_mps", "yaw_rate_rps", "nearest_pillar_m")
TICK_S = 1.0 / 60.0


def turn_to(a):
    """An angle in degrees, -180 to 180."""
    return round(math.degrees(math.atan2(math.sin(a), math.cos(a))), 1)


def gate_axes(J, scenario):
    """[(middle point, unit vector going in)] of the outer and the inner gate, as a11_relay.Scene has them (a11_relay.py:104-115)."""
    k, out = int(scenario.quarter_turns), []
    gates = sorted((g for g in scenario.layout.gates if g.kind == "compulsory"), key=lambda g: -float(np.hypot(*g.midpoint_m)))
    if len(gates) != 2:
        raise SystemExit("crash_table: %d compulsory gates, not 2" % len(gates))
    for g in gates:
        p = np.asarray(J.quarter_turn_xy(np.asarray(g.midpoint_m, dtype=np.float64), k), dtype=np.float64).reshape(2)
        n = np.asarray(J.quarter_turn_xy(np.asarray(g.through_m, dtype=np.float64), k), dtype=np.float64).reshape(2)
        n = n / np.hypot(*n)
        out.append((p, n if float(n @ p) < 0.0 else -n))
    return out


def side(axis, xy):
    """left / right of the gate's middle line, seen going in."""
    p, n = axis
    d = np.asarray(xy, dtype=np.float64) - p
    return "left" if float(-n[1] * d[0] + n[0] * d[1]) > 0.0 else "right"


def crash(row, record, axes):
    hit, (x, y, yaw, _) = row["hit"], row["last_x_y_yaw_speed"]
    px, py = hit["pillar_xy"]
    near = hit["what"] != "no pillar near"
    bearing = math.atan2(py - y, px - x)
    out = {"env": row["env"], "segment": hit["segment"], "what": hit["what"], "side": side(axes[0 if hit["what"].startswith("outer") else 1], (px, py)) if near else "",
           "side_of_boat": ("left" if math.sin(bearing - yaw) > 0.0 else "right") if near else "", "time_s": row["end_s"], "speed_mps": hit["speed_mps"], "gap_m": hit["gap_m"],
           "x": x, "y": y, "bow_deg": turn_to(yaw), "pillar_x": px, "pillar_y": py}
    course = None
    out.update({"last_handover": "", "handover_state": "", "m_since_handover": "", "s_since_handover": ""}, **{"at_handover_" + k: "" for k in HANDOVER})
    if row["handovers"]:
        h, k = row["handovers"][-1], len(row["handovers"]) - 1
        which = "state_at_takeover" if "state_at_takeover" in h else "state"
        s, n = h[which], axes[k][1]
        course = math.atan2(n[1], n[0]) + math.radians(s["course_off_axis_deg"])
        out.update(last_handover=h["handover"], handover_state=which, m_since_handover=round(math.hypot(x - s["x"], y - s["y"]), 2),
                   s_since_handover=round(row["end_s"] - s["tick"] * TICK_S, 2), **{"at_handover_" + q: s[q] for q in HANDOVER})
    rt = record["conditions"]["runtime"]
    flows = {"current": (rt.get("current") or {}).get("world_flow_to_rad"), "wind": (rt.get("wind") or {}).get("world_flow_to_rad"),
             "waves": (rt.get("waves") or {}).get("mean_direction_rad")}
    size = {"current": (rt.get("current") or {}).get("speed_mps"), "wind": (rt.get("wind") or {}).get("applied_vessel_height_speed_mps"),
            "waves": (rt.get("waves") or {}).get("hs_m")}
    for q, to in flows.items():
        out[q + "_size"] = "" if to is None or size[q] is None else round(float(size[q]), 3)
        out[q + "_against_course_deg"] = "" if to is None or course is None else turn_to(to - course)
        out[q + "_to_pillar"] = "" if to is None or not near else round(math.cos(to - bearing), 2)
    return out


def write(path, rows, names):
    with open(path, "x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, names, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    q = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    J, axes, crashes, places = W.scenes(), {}, [], []
    gone = {tuple(v) for v in q["broken"]}
    for cond, folder in q["cells"].items():
        rows = [json.loads(v) for v in (Path(folder) / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if v.strip()]
        rec = {r["env"]: r for r in json.loads((Path(folder) / q["certificate"]).read_text(encoding="utf-8"))["records"]}
        count = collections.Counter()
        for row in sorted(rows, key=lambda r: r["env"]):
            e = row["env"]
            if (cond, e) in gone:
                continue
            if row["hit"] is None:
                if not row["arrived"]:
                    count["no crash: %s" % row["termination_reason"], "", row["end_zone"]] += 1
                continue
            if e not in axes:
                scenario = J.build_scenario("fortress", q["vessel"], q["tier"], q["seed"], e, 0)
                if max(abs(a - b) for a, b in zip(row["start"][:2], scenario.start_xy)) > 1.0e-3:
                    raise SystemExit("crash_table: the rebuilt scene of boat %d is not the one that was run" % e)
                axes[e] = gate_axes(J, scenario)
            one = dict({"cell": cond}, **crash(row, rec[e], axes[e]))
            crashes.append(one)
            count[one["what"], one["side"], one["segment"]] += 1
        places += [{"cell": cond, "place": a, "side": b, "segment": c, "episodes": n} for (a, b, c), n in sorted(count.items())]
        if not count:
            places.append({"cell": cond, "place": "every boat arrived", "side": "", "segment": "", "episodes": 0})
    names = list(crashes[0]) if crashes else ["cell"]
    write(Path(q["out"]) / "crashes.csv", crashes, names)
    write(Path(q["out"]) / "crash_places.csv", places, ["cell", "place", "side", "segment", "episodes"])
    print("CRASH TABLE written: %d cells" % len(q["cells"]), flush=True)


if __name__ == "__main__":
    main()
