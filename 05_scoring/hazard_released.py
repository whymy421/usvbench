"""Large boat, Supplementary Table 14: hazard cells dyn D3-D4 and app D1-D4 without moving_basin, all episodes and only those in which the hazard was released.
usage: hazard_released.py <folder of the finished v3 table> <name of the csv, without .csv>     (writes <name>_cells.csv and <name>_pooled.csv next to this file; overwrites nothing)
Checks first: the folder's run.json gives the sha256 of episodes.csv; every cell against cells_v2.csv (episodes, success, dangerous) and against the release audit of 12-22 (released). One mismatch: nothing is written."""
import collections, csv, glob, hashlib, json, os, sys
if len(sys.argv) != 3 or os.path.basename(sys.argv[2]) != sys.argv[2]: raise SystemExit(__doc__)
H = os.path.dirname(os.path.abspath(__file__)); X = os.path.dirname(os.path.dirname(os.path.dirname(H))); D = os.path.abspath(sys.argv[1]); rd = lambda p: csv.DictReader(open(p, encoding="utf-8-sig"))
NAME = {"re": "reach", "sk": "station_keeping", "pf": "path_following", "sc": "scatter", "ring": "ring", "ice": "iceberg", "fc": "forced_crossing", "dk": "docking", "ph": "path_hazard", "mb": "moving_basin", "fort": "fortress", "harb": "harbour_mission"}
WANT = ("app_D1", "app_D2", "app_D3", "app_D4", "dyn_D3", "dyn_D4"); p = os.path.join(D, "episodes.csv"); bad = []
if hashlib.sha256(open(p, "rb").read()).hexdigest() != json.load(open(os.path.join(D, "run.json"), encoding="utf-8"))["files"]["episodes.csv"]: raise SystemExit("episodes.csv is not the file of run.json")
E = collections.defaultdict(list)
for r in rd(p):
    if r["condition"] in WANT and r["task"] != "moving_basin":
        if r["counted"] != "1" or r["hazard_cell"] != "1" or r["hazard_released"] not in ("0", "1"): raise SystemExit("not a counted hazard episode: %s" % [r[k] for k in ("task", "controller", "condition", "env", "ending", "hazard_released")])
        E[r["task"], r["controller"], r["condition"]].append(r)
a = glob.glob(os.path.join(X, "paper_r9_drafts_20261222", "\u7ecf\u5178\u65b9\u6cd5\u9669\u60c5\u9001\u8fbe_\u9010\u683c_20261222.csv")); assert len(a) == 1, a
AUD = {}
for r in rd(a[0]):
    _, t, b, c, cond = r["cell"].split("_", 4)
    if b == "wamv": AUD[NAME[t], c, cond] = r
OLD = {(r["task"], r["controller"], r["condition"]): r for r in rd(os.path.join(H, "cells_v2.csv")) if r["condition"] in WANT and r["task"] != "moving_basin"}
if set(OLD) != set(E): bad.append("cells differ: %s" % sorted(set(OLD) ^ set(E)))
def line(z):
    f = lambda q, w: sum(r["ending"] in w for r in q); pc = lambda x, n: round(100 * x / n, 4) if n else ""; y = [r for r in z if r["hazard_released"] == "1"]; no = [r for r in z if r["hazard_released"] == "0"]; S, G = ("on_time", "late"), ("dangerous",)
    return dict(episodes=len(z), released=len(y), success_all=f(z, S), dangerous_all=f(z, G), success_all_pct=pc(f(z, S), len(z)), dangerous_all_pct=pc(f(z, G), len(z)), success_released=f(y, S), dangerous_released=f(y, G), success_released_pct=pc(f(y, S), len(y)), dangerous_released_pct=pc(f(y, G), len(y)),
                not_released=len(no), success_not_released=f(no, S), dangerous_not_released=f(no, G), why_not_released="; ".join("%s %d" % x for x in sorted(collections.Counter(r["not_released_reason"] or "no reason given" for r in no).items())))
cells = []
for k in sorted(set(E) & set(OLD)):
    o = line(E[k]); q = OLD[k]; cells.append(dict(task=k[0], controller=k[1], condition=k[2], **o))
    if (o["episodes"], o["success_all"], o["dangerous_all"]) != (int(q["episodes"]), int(q["success"]), int(q["dangerous"])): bad.append("cells_v2.csv %s: %s" % (k, o))
    if k not in AUD or o["released"] != int(AUD[k]["delivered"]): bad.append("release audit %s: here %s, audit %s" % (k, o["released"], AUD.get(k, {}).get("delivered")))
pooled = [dict(condition=cond, controller=c, tasks=sum(k[1:] == (c, cond) for k in E), **line([r for k, z in E.items() if k[1:] == (c, cond) for r in z])) for cond in WANT for c in ("pid", "mppi")]
bad += ["pooled %s %s: %d tasks, %d episodes" % (o["condition"], o["controller"], o["tasks"], o["episodes"]) for o in pooled if (o["tasks"], o["episodes"]) != ((7, 448) if o["condition"].startswith("app") else (6, 384))]
out = [(os.path.join(H, sys.argv[2] + s), z) for s, z in (("_cells.csv", cells), ("_pooled.csv", pooled))]; bad += ["exists: " + q for q, _ in out if os.path.exists(q)]
if bad: print("\n".join("MISMATCH " + b for b in bad)); print("STOP: nothing written"); sys.exit(3)
for q, z in out:
    with open(q, "x", newline="", encoding="utf-8-sig") as f: w = csv.DictWriter(f, list(z[0])); w.writeheader(); w.writerows(z)
    print("wrote", q, len(z), hashlib.sha256(open(q, "rb").read()).hexdigest())
for o in pooled: print({k: o[k] for k in ("condition", "controller", "episodes", "released", "success_released_pct", "dangerous_released_pct")})