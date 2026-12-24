"""WAM-V extreme table v2 (owner decision 2026-12-21): the same proportion in every cell.

  k_wamv(cell) = bing k(cell) x WAM-V fence(cell) / BlueBoat fence(cell)      (fences not rounded)
  then ceil 0.1, non-decreasing in dose, floor = WAM-V calm; allsuites by the same formula (same floor);
  no data for a cell (dynamic D1 / D2) -> the previous dose (= WAM-V calm). k_standard 1.5 and fortress unchanged.
Fences: Tukey Q3 + 1.5 IQR, same data and same functions as v1 (build_wamv_kext.py, imported).
Re-judge: only the times already recorded, no simulation.

python -B build_wamv_kext_v2.py <d01_episodes.csv.gz> <referee_kext_bing_v1.json> <referee_kext_wamv_v1.json> <outdir>
"""
import collections
import csv
import gzip
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_wamv_kext as V1                                                                         # noqa: E402

FEW = 200           # fewer successes than this on either boat -> flagged in the csv
EXPECT = {("calm", 0): 2.5, ("current", 3): 3.0, ("current", 4): 4.8, ("actuator.cap", 3): 2.9,
          ("actuator.cap", 4): 3.3, ("actuator.gain", 4): 3.6, ("actuator.resistance", 3): 2.8,
          ("actuator.resistance", 4): 3.2}                                    # the controller's hand-computed values


def k_of_table(table, c):
    if c == ("allsuites", 1):
        return table["k_extreme_named_combinations"]["allsuites"]
    return table["k_extreme"][c[0]][str(c[1])]


def main():
    src, bing_path, v1_path, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=False)
    bing, old = (json.load(open(p, encoding="utf-8")) for p in (bing_path, v1_path))
    rows = list(csv.DictReader(gzip.open(src, "rt", encoding="utf-8")))
    ks = collections.defaultdict(list)
    for r in rows:
        if r["not_applicable"] == "True" or r["task_name"] not in V1.REGULAR9 or r["cell"] in V1.EXCL3:
            continue
        col = V1.column_of(r["cond"])
        if col is None or r["termination_reason"] != "success":
            continue
        length = float(r["rv_route_length_m"]) if r["rv_route_length_m"] else float("nan")
        t = r["tts_s"] or r["episode_elapsed_s"]
        if not t or not math.isfinite(length) or length <= 0:
            continue
        ks[(r["boat"], col)].append((float(t) - V1.DWELL.get(r["task_name"], 0.0)) / (length / V1.U[r["boat"]]))
    cols = [("calm", 0)] + [(s, d) for s in V1.SUITES for d in (1, 2, 3, 4)] + [("allsuites", 1)]
    fw = {c: V1.fence(ks[("wamv", c)]) for c in cols}
    fb = {c: V1.fence(ks[("bb", c)]) for c in cols}
    raw = {c: k_of_table(bing, c) * fw[c] / fb[c] for c in cols}               # nan where a boat has no data
    calm = V1.up01(raw[("calm", 0)])
    res = {("calm", 0): calm}
    for s in V1.SUITES:
        prev = calm
        for d in (1, 2, 3, 4):
            if math.isfinite(raw[(s, d)]):
                prev = max(prev, V1.up01(raw[(s, d)]))
            res[(s, d)] = prev
    res[("allsuites", 1)] = max(calm, V1.up01(raw[("allsuites", 1)]))
    bad = {c: (res[c], v) for c, v in EXPECT.items() if abs(res[c] - v) > 1e-9}
    if bad:
        raise SystemExit("differs from the hand-computed values: %r" % bad)

    def flags(c):
        f = []
        nb, nw = len(ks[("bb", c)]), len(ks[("wamv", c)])
        if not nb or not nw:
            f.append("no data: WAM-V calm / previous dose")
        elif min(nb, nw) < FEW:
            f.append("few successes")
        if fw[c] < fb[c]:
            f.append("BlueBoat fence above WAM-V")
        if math.isfinite(raw[c]) and res[c] > V1.up01(raw[c]) + 1e-9:
            f.append("raised by floor / lower dose")
        return "; ".join(f)

    table = dict(bing)
    rule = ("WAM-V only: per suite x dose k = bing k x (WAM-V Tukey fence / BlueBoat Tukey fence), fences = Q3 + 1.5 IQR "
            "of PID+MPPI pooled success time ratios (time - dwell) / direct_run on the 9 regular tasks (not rounded), "
            "ceil 0.1, non-decreasing in dose, floor = WAM-V calm, not clamped; allsuites by the same formula; a cell "
            "without data (dynamic D1 / D2) = WAM-V calm; fortress copied from bing; k_standard 1.5 unchanged")
    note = rule + (". Data: KREFIT d01_episodes.csv.gz sha256 %s (not the fm_new extract bing used; the 50 released waves_D4 "
                   "episodes are NOT removed here, no list on this PC). Source: build_wamv_kext_v2.py sha256 %s, "
                   "build_wamv_kext.py sha256 %s"
                   % (V1.sha(src), V1.sha(os.path.abspath(__file__)), V1.sha(os.path.abspath(V1.__file__))))
    table.update({"name": "WAM-V per-vessel extreme table v2 (same proportion as BlueBoat, cell by cell)",
                  "vessel": "wamv", "rule": rule, "note": note, "source": note,
                  "status": "WAM-V only, owner decision 2026-12-21; replaces referee_kext_wamv_v1 (kept)",
                  "bing_parent_sha256": V1.sha(bing_path), "replaces_sha256": V1.sha(v1_path),
                  "k_extreme": dict({"calm": {"0": calm}},
                                    **{s: {str(d): res[(s, d)] for d in (1, 2, 3, 4)} for s in V1.SUITES}),
                  "k_extreme_named_combinations": {"allsuites": res[("allsuites", 1)]},
                  "named_combination_rule": "an episode whose recorded referee_vnext.components, sorted, equal a list in "
                                            "named_combination_components gets that name in k_extreme(combinations=...): "
                                            "its k is max(component values, calm, named value[, fortress]); the allsuites "
                                            "value follows the rule above",
                  "flagged_cells": {"%s_D%d" % c: flags(c) for c in cols if flags(c)}})
    tpath = os.path.join(out, "referee_kext_wamv_v2.json")
    with open(tpath, "x", encoding="utf-8", newline="\n") as fh:
        json.dump(table, fh, indent=2, ensure_ascii=True)
        fh.write("\n")
    with open(os.path.join(out, "wamv_columns_v2.csv"), "x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["column", "dose", "bb_n_success", "wamv_n_success", "bb_fence", "wamv_fence", "bing_k", "raw_k",
                    "wamv_k_v2", "wamv_k_v1", "flags"])
        for c in cols:
            w.writerow([c[0], c[1], len(ks[("bb", c)]), len(ks[("wamv", c)]), "%.4f" % fb[c], "%.4f" % fw[c],
                        k_of_table(bing, c), "%.4f" % raw[c], res[c], k_of_table(old, c), flags(c)])

    tabs = {"v2": table, "v1": old, "bing": bing}
    tally = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["boat"] != "wamv" or r["not_applicable"] == "True":
            continue
        n = tally[(r["task_name"], r["ctrl"], r["cond"])]
        n["episodes"] += 1
        if r["success"] != "True":
            n["fail"] += 1
            continue
        c = V1.column_of(r["cond"])
        if c is None or not r["rv_direct_run_time_s"] or not r["rv_actual_time_s"]:
            n["not_judged"] += 1
            continue
        td, t = float(r["rv_direct_run_time_s"]), float(r["rv_actual_time_s"])
        dw, fort = V1.DWELL.get(r["task_name"], 0.0), r["task_name"] == "fortress"
        for name, tab in tabs.items():
            kex = tab["k_extreme_fortress_calm"] if fort else k_of_table(tab, c)
            n["%s_%s" % (name, "ontime" if t <= (3.6 if fort else V1.K_STD) * td + dw + 1e-9
                         else "late" if t <= kex * td + dw + 1e-9 else "beyond")] += 1
    names = ["episodes", "fail", "not_judged"] + ["%s_%s" % (a, b) for a in tabs for b in ("ontime", "late", "beyond")]
    with open(os.path.join(out, "wamv_classical_rejudge_v2.csv"), "x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["task", "ctrl", "cond"] + names)
        for key in sorted(tally):
            w.writerow(list(key) + [tally[key][x] for x in names])
    for ctrl in sorted({k[1] for k in tally}):
        tot = sum((v for k, v in tally.items() if k[1] == ctrl), collections.Counter())
        print(ctrl, {x: tot[x] for x in names})
    print("changed v1 -> v2:", ["%s_D%d %.1f->%.1f" % (c + (k_of_table(old, c), res[c])) for c in cols
                                if abs(res[c] - k_of_table(old, c)) > 1e-9])
    print("over 3.0:", ["%s_D%d %.1f" % (c + (res[c],)) for c in cols if res[c] > 3.0 + 1e-9])
    print("flagged:", json.dumps(table["flagged_cells"]))
    print("table sha256", V1.sha(tpath))


if __name__ == "__main__":
    main()
