"""Summary of a splice trial: per-episode records in, the numbers of the task sheet out.

    python -I -m splice.summary episodes.jsonl [--n 64] [--checks checks.json] [--seeds selection.json]
                                              [--trees trees.json] [--out summary.json]

One JSON object per line (one harbour episode of scheme A or B):
  env, ep                 int
  scheme                  "A" | "B"
  outcome                 on_time | late | safe_failure | abnormal_timeout | dangerous   (the original harbour referee)
  gates                   {"departure_1": bool, "departure_2": bool, "transit_exit": bool, "berth_mouth": bool}
  docked                  bool            the harbour referee's success
  handovers               [HandoverEvent.as_record(), ...] in order (0->1, 1->2); absent = not reached
  segment_times_s         [t_seg0, t_seg1, t_seg2]; null for a segment that did not end by handover / success
  total_time_s            float | null    episode time at the end (success time when docked)
  fail                    null | {"segment": 0|1|2, "time_s": float, "mode": str}   where / when / how it failed
Everything else is passed through untouched.
"""
from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

from . import config as C

OUTCOMES = ("on_time", "late", "safe_failure", "abnormal_timeout", "dangerous")
GATES = ("departure_1", "departure_2", "transit_exit", "berth_mouth")
HANDOVER_NAMES = {1: "1->2 (exit -> field)", 2: "2->3 (field -> dock)"}


def load_records(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _stats(values):
    v = [float(x) for x in values if x is not None]
    if not v:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {"n": len(v), "median": statistics.median(v), "min": min(v), "max": max(v)}


def summarize(records, *, n_expected=64, reference_total_s=C.REFERENCE_TOTAL_TIME_S,
              fail_window_s=C.HANDOVER_FAIL_WINDOW_S, checks=None, seeds=None, trees=None, k_per_segment=None):
    recs = list(records)
    schemes = sorted({r.get("scheme") for r in recs})
    if len(schemes) > 1:
        return {"by_scheme": {s: summarize([r for r in recs if r.get("scheme") == s], n_expected=n_expected,
                                           reference_total_s=reference_total_s, fail_window_s=fail_window_s,
                                           checks=checks, seeds=seeds, trees=trees, k_per_segment=k_per_segment)
                              for s in schemes}}
    out = {"scheme": schemes[0] if schemes else None, "episodes": len(recs), "expected": n_expected}

    # 1. outcomes, total must be the expected number of episodes
    counts = collections.Counter(r.get("outcome") for r in recs)
    other = {k: v for k, v in counts.items() if k not in OUTCOMES}
    out["outcomes"] = {k: counts.get(k, 0) for k in OUTCOMES}
    out["outcomes_other"] = other
    out["outcomes_total"] = sum(counts.values())
    out["outcomes_total_ok"] = (out["outcomes_total"] == n_expected and not other)

    # 2. gates, handover points, docking
    out["gates_passed"] = {g: sum(1 for r in recs if (r.get("gates") or {}).get(g)) for g in GATES}
    reached = {seg: sum(1 for r in recs if any(h.get("seg_to") == seg for h in (r.get("handovers") or [])))
               for seg in (1, 2)}
    out["handover_reached"] = {HANDOVER_NAMES[seg]: n for seg, n in reached.items()}
    out["docked"] = sum(1 for r in recs if r.get("docked"))

    # 3. failure shapes, handover failures singled out
    shapes, handover_fail = collections.Counter(), collections.Counter()
    for r in recs:
        f = r.get("fail")
        if not f:
            continue
        seg, mode, t = int(f["segment"]), str(f.get("mode")), f.get("time_s")
        start = None
        if seg >= 1:
            for h in r.get("handovers") or []:
                if h.get("seg_to") == seg:
                    start = h.get("time_s")
        if seg >= 1 and start is not None and t is not None and float(t) - float(start) <= fail_window_s + 1.0e-9:
            handover_fail[(seg, mode)] += 1
        else:
            shapes[(seg, mode)] += 1
    out["failure_shapes"] = [{"segment": s, "mode": m, "n": n} for (s, m), n in sorted(shapes.items())]
    out["handover_failures"] = [{"segment": s, "mode": m, "n": n} for (s, m), n in sorted(handover_fail.items())]
    out["handover_failures_total"] = sum(handover_fail.values())

    # 4. state at the two handover points
    points = {}
    for seg in (1, 2):
        evs = [h for r in recs for h in (r.get("handovers") or []) if h.get("seg_to") == seg]
        bad = collections.Counter()
        for h in evs:
            for axis in (h.get("out_of_range") or {}):
                bad[axis] += 1
        points[HANDOVER_NAMES[seg]] = {
            "n": len(evs), "speed_mps": _stats(h.get("speed_mps") for h in evs),
            "heading_error_deg": _stats(h.get("heading_error_deg", (h.get("features") or {}).get("heading_to_mouth_deg")) for h in evs),
            "lateral_m": _stats(h.get("y") for h in evs), "elapsed_s": _stats(h.get("time_s") for h in evs),
            "outside_training_starts": sum(1 for h in evs if h.get("out_of_range")),
            "outside_by_axis": dict(bad)}
    out["handover_points"] = points

    # 5. times
    seg_times = []
    for r in recs:
        t = r.get("segment_times_s")
        if t:
            seg_times.append(t)
    out["segment_time_s"] = {"seg%d" % (i + 1): _stats(t[i] for t in seg_times if len(t) > i) for i in range(3)}
    done = [r for r in recs if r.get("docked") and r.get("total_time_s") is not None]
    totals = [float(r["total_time_s"]) for r in done]
    out["total_time_s"] = _stats(totals)
    out["reference_total_time_s"] = reference_total_s
    out["total_minus_reference_s"] = _stats(t - reference_total_s for t in totals)

    # 6. checks, k, seeds, trees
    out["checks"] = checks
    out["k_per_segment"] = k_per_segment
    out["seeds"] = seeds
    out["code_trees"] = trees
    return out


def format_report(s):
    if "by_scheme" in s:
        return "\n\n".join("=== scheme %s ===\n%s" % (k, format_report(v)) for k, v in s["by_scheme"].items())
    L = []
    L.append("episodes %d (expected %d); outcomes %s total %d %s" % (
        s["episodes"], s["expected"], s["outcomes"], s["outcomes_total"], "OK" if s["outcomes_total_ok"] else "NOT %d" % s["expected"]))
    if s["outcomes_other"]:
        L.append("  other outcome labels: %s" % s["outcomes_other"])
    L.append("gates passed: %s" % s["gates_passed"])
    L.append("handover reached: %s; docked: %d" % (s["handover_reached"], s["docked"]))
    L.append("failure shapes (segment, mode, n): %s" % [(f["segment"], f["mode"], f["n"]) for f in s["failure_shapes"]])
    L.append("handover failures (<= 3 s after takeover): %d %s" % (s["handover_failures_total"], [(f["segment"], f["mode"], f["n"]) for f in s["handover_failures"]]))
    for name, p in s["handover_points"].items():
        L.append("handover %s: n %d, speed %s, heading err %s, lateral %s, elapsed %s, outside training starts %d %s" % (
            name, p["n"], _fmt(p["speed_mps"]), _fmt(p["heading_error_deg"]), _fmt(p["lateral_m"]), _fmt(p["elapsed_s"]),
            p["outside_training_starts"], p["outside_by_axis"]))
    for k, v in s["segment_time_s"].items():
        L.append("segment time %s: %s" % (k, _fmt(v)))
    L.append("total time (docked): %s; minus %.2f s: %s" % (_fmt(s["total_time_s"]), s["reference_total_time_s"], _fmt(s["total_minus_reference_s"])))
    if s.get("k_per_segment"):
        L.append("k per segment: %s" % s["k_per_segment"])
    if s.get("checks"):
        L.append("checks: %s" % s["checks"])
    if s.get("seeds"):
        L.append("seeds: %s" % s["seeds"])
    if s.get("code_trees"):
        L.append("code trees: %s" % s["code_trees"])
    return "\n".join(L)


def _fmt(st):
    if not st or not st.get("n"):
        return "n=0"
    return "n=%d med %.3g min %.3g max %.3g" % (st["n"], st["median"], st["min"], st["max"])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-"):
        print(__doc__)
        return 2

    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    recs = load_records(argv[0])
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8")) if p else None
    summ = summarize(recs, n_expected=int(opt("--n", 64)), checks=load(opt("--checks")), seeds=load(opt("--seeds")),
                     trees=load(opt("--trees")))
    print(format_report(summ))
    if opt("--out"):
        Path(opt("--out")).write_text(json.dumps(summ, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
