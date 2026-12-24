"""Large boat, PID and MPPI, v2 limits: station-keeping hold per cell and pooled as in the paper's tables; collision speeds.  Reads saved tables only (no trace, no certificate).
station hold   truncated_tables_20261222\\station_hold\\episodes_classical.csv: per episode the median d/R in the hold window; the paper's cell = MEDIAN over episodes of that, then episodes that left the circle
impact speed   safety_bing_20261215\\in\\wamv_*_episodes.csv, impact_v_mps (closing speed along the contact normal, last step before contact).  A collision that only the longer v2 limit
               lets in is not in that file: its speed is read back from its severity, sev = 0.4 + 0.6 v/(2U), only when severity_from is "collision" and 0.4 < sev < 1."""
import collections, csv, ctypes, glob, hashlib, json, math, os, statistics as st, sys
k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p; k32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32); k32.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t); h = k32.GetCurrentProcess()
if not k32.SetPriorityClass(h, 0x40) or not k32.SetProcessAffinityMask(h, 0xFFFF0000): raise SystemExit("not Idle: not running")
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.dirname(os.path.dirname(H)); X = os.path.dirname(W); T = W + r"\truncated_tables_20261222"; S = glob.glob(T + r"\wamv_v2_scores_*")[0] + r"\work"; IN = X + r"\safety_bing_20261215\in"
rd = lambda p: csv.DictReader(open(p, encoding="utf-8-sig")); C = collections.Counter; csv.field_size_limit(10**9); U = 2.2590; r4 = lambda v: "" if v is None else round(v, 4)
NAME = {"re": "reach", "sk": "station_keeping", "pf": "path_following", "sc": "scatter", "ring": "ring", "ice": "iceberg", "fc": "forced_crossing", "dk": "docking", "ph": "path_hazard", "mb": "moving_basin", "fort": "fortress", "harb": "harbour_mission"}
def save(name, z):
    with open(os.path.join(H, name), "x", newline="", encoding="utf-8-sig") as f: w = csv.DictWriter(f, list(z[0])); w.writeheader(); w.writerows(z)
    print("wrote", name, len(z), hashlib.sha256(open(os.path.join(H, name), "rb").read()).hexdigest())
# ------------------------------------------------------------------ 3. station keeping
A = [r for r in rd(T + r"\station_hold\episodes_classical.csv") if r["vessel"] == "wamv"]; SENSE = ("pnoise", "pbias", "plat", "pdrop")
def hold(z):
    v = [float(r["median_d_over_R"]) for r in z if r["state"] == "ok"]; n = C(r["state"] for r in z); why = C(r["never_entered_reason"] for r in z if r["state"] == "never_entered"); left = sum(int(r["left"]) for r in z)
    return dict(episodes=len(z), with_hold_window=n["ok"], median_d_over_R=r4(st.median(v)) if v else "", mean_d_over_R_not_the_papers=r4(st.mean(v)) if v else "", left_circle=left, paper_entry="%.3f / %d" % (st.median(v), left) if v else "", never_entered=n["never_entered"], entered_but_ended_before_20s=n["entered_too_late"],
                never_entered_ended_by="; ".join("%s %d" % x for x in sorted(why.items())), late_entry_s="; ".join("%.1f" % float(r["entry_s"]) for r in z if r["state"] == "entered_too_late"))
key = collections.defaultdict(list)
for r in A: key[r["method"], r["condition"], r["level"]].append(r)
assert all(len(z) == 64 for z in key.values()) and len(key) == 90, len(key)
save("station_hold_cells_v1.csv", [dict(controller=k[0], disturbance=k[1], level=k[2], **hold(z)) for k, z in sorted(key.items())] + [dict(dict.fromkeys(["controller", "disturbance", "level"] + list(hold(A)), ""), controller=c, disturbance="allsuites_no_intruder", level="D1", episodes=64, paper_entry="not in the station hold table") for c in ("mppi", "pid")])
P = []
for tab, ok in (("Supp Table 17, all eleven", lambda c: True), ("Supp Table 7, position sensing", lambda c: c in SENSE), ("Supp Table 8, without position sensing", lambda c: c not in SENSE)):
    for c in ("pid", "mppi"):
        for l in ("D0", "D1", "D2", "D3", "D4"):
            z = [r for r in A if r["method"] == c and r["level"] == l and ok(r["condition"])]
            if z: P.append(dict(table=tab, controller=c, level=l, **hold(z)))
prn = {({"Table 3": "Supp Table 17, all eleven", "Supp 7": "Supp Table 7, position sensing", "Supp 8": "Supp Table 8, without position sensing"}[r["table"]], r["method"], r["level"]): r["printed"] for r in rd(T + r"\station_hold\check_printed.csv") if r["vessel"] == "wamv"}
for p in P: p["same_as_r11_printed"] = "" if (p["table"], p["controller"], p["level"]) not in prn else int(prn[p["table"], p["controller"], p["level"]] == p["paper_entry"])
save("station_hold_pooled_v1.csv", P); print("printed cells", len(prn), "same", sum(p["same_as_r11_printed"] == 1 for p in P))
for p in P: print("  ", p["table"][:13], p["controller"], p["level"], p["paper_entry"], "mean", p["mean_d_over_R_not_the_papers"], "n", p["with_hold_window"], "/", p["episodes"], "never", p["never_entered"], "late", p["entered_but_ended_before_20s"])
print("no window:", [(k, dict(C((r["state"], r["never_entered_reason"]) for r in z if r["state"] != "ok"))) for k, z in sorted(key.items()) if any(r["state"] != "ok" for r in z)])
# ------------------------------------------------------------------ 4, 5. collisions under the v2 limits
OLD = {(r["cell"], int(r["env"]), int(r["episode"])): r for c in ("pid", "mppi") for r in rd(IN + r"\wamv_%s_episodes.csv" % c)}
RE = {(r["cell"], int(r["env"]), int(r["ep"])): r for r in rd(S + r"\rescored_v2.csv")}; SC = {(r["cell"], int(r["env"]), int(r["ep"])): r for r in rd(S + r"\v2\per_voyage_v2.csv") if r["vessel"] == "wamv"}
E = []; note = C(); worst = 0.0; bad = []
for m in rd(IN + r"\d01_cert_manifest.csv"):
    _, t, b, c, cond = m["cell"].split("_", 4)
    if b != "wamv": continue
    t = NAME[t]; f = r"\wamv__%s__%s__D01__%s.json" % (t, c, cond)
    for r in json.load(open((S + r"\judge" if t in ("fortress", "harbour_mission") else T + r"\per_cell") + f, encoding="utf-8"))["rows"]:
        if r["status"] != "counted" or r["class"] != "collision": continue
        k = (m["cell"], r["env"], r["ep"]); o = OLD.get(k); s = SC.get(k); n = RE.get(k); v = src = None; sev = float(s["sev"]) if s else None; K = int(r["limit_s"] * 60 + 1e-9)
        if o and o["collided"] in ("1", "True") and o["impact_v_mps"] != "" and int(o["impact_step"]) <= K:
            v = float(o["impact_v_mps"]); src = "saved speed"; cat = o["impact_category"]
            if abs(int(o["impact_step"]) - round(r["event_s"] * 60)) > 1: bad.append(("time of contact", k, o["impact_step"], r["event_s"] * 60))
            if sev is not None:
                d = abs(sev - (0.4 + 0.6 * min(1, v / (2 * U)))); worst = max(worst, d)
                if d > 1e-4: bad.append(("severity against speed", k, sev, v))
        elif n and n["from_v2"] == "collision" and 0.4 + 1e-9 < float(n["sev_v2"]) < 1 - 1e-9: v = (float(n["sev_v2"]) - 0.4) / 0.6 * 2 * U; src = "from severity"; cat = "not saved"
        else: src = "no speed"; cat = ""
        note[c, src] += 1; note["severity 1 (speed at or above 2U)", c] += sev is not None and sev >= 1 - 1e-9; note["scored / not scored", s is not None] += 1
        E.append(dict(task=t, controller=c, condition=cond, env=r["env"], ep=r["ep"], in_paper_totals=int(s is not None), contact_time_s=r4(r["event_s"]), hit_what=cat, speed_m_per_s=r4(v), speed_over_U=r4(None if v is None else v / U), severity_2U=r4(sev), speed_from=src, cell=m["cell"]))
print("collisions", len(E), dict(note)); print("severity rebuilt from the saved speed, largest gap", worst, "problems", len(bad), bad[:6])
save("impact_speed_episodes_v1.csv", E)
Z = {(r["task"], r["controller"], r["condition"]): r for r in rd(H + r"\cells_v2.csv")}; M = []
for t, c, cond in sorted(Z):
    if c != "pid" or (t, "mppi", cond) not in Z: continue
    a, b = Z[t, "pid", cond], Z[t, "mppi", cond]; sa, na, sb, nb = (int(x) for x in (a["success"], a["episodes"], b["success"], b["episodes"]))
    if abs(100 * sa / na - 100 * sb / nb) <= 5 + 1e-9 and not (sa == na and sb == nb): M.append((t, cond, a, b))
print("conditions examined by both", sum(k[1] == "pid" and (k[0], "mppi", k[2]) in Z for k in Z), "matched within 5 points, both-always-succeeded left out:", len(M)); by = collections.defaultdict(list)
for e in E: by[e["task"], e["controller"], e["condition"]].append(e)
med = lambda z: r4(st.median([e["speed_over_U"] for e in z if e["speed_over_U"] != ""])) if any(e["speed_over_U"] != "" for e in z) else ""
rows = []
for t, cond, a, b in M:
    o = dict(task=t, condition=cond, pid_success_pct=a["success_pct"], mppi_success_pct=b["success_pct"])
    for c, q in (("pid", a), ("mppi", b)):
        z = by[t, c, cond]; assert len(z) == int(q["collision"]), (t, c, cond); o.update({c + "_episodes": q["episodes"], c + "_dangerous": q["dangerous"], c + "_collisions": len(z), c + "_with_speed": sum(e["speed_over_U"] != "" for e in z), c + "_median_speed_over_U": med(z)})
    rows.append(o)
save("impact_speed_matched73_cells_v1.csv", rows); out = []
def line(what, f):
    for c in ("pid", "mppi"):
        z = [e for e in E if e["controller"] == c and f(e)]; v = sorted(e["speed_over_U"] for e in z if e["speed_over_U"] != ""); q = st.quantiles(v, n=4) if len(v) > 1 else ["", "", ""]
        out.append(dict(selection=what, controller=c, collisions=len(z), with_speed=len(v), from_severity=sum(e["speed_from"] == "from severity" for e in z), no_speed=len(z) - len(v), median_over_U=r4(st.median(v)) if v else "", median_m_per_s=r4(st.median([e["speed_m_per_s"] for e in z if e["speed_m_per_s"] != ""])) if v else "", quarter_over_U=r4(q[0]) if v else "", three_quarter_over_U=r4(q[2]) if v else "", max_over_U=max(v) if v else ""))
ms = {(t, cond) for t, cond, _, _ in M}; inm = lambda e: (e["task"], e["condition"]) in ms
line("the %d matched conditions" % len(M), inm); line("the matched conditions without dyn / app cells", lambda e: inm(e) and e["condition"].split("_")[0] not in ("dyn", "app"))
for t in sorted({m[0] for m in M}): line("matched, " + t, lambda e, t=t: inm(e) and e["task"] == t)
line("all paper episodes", lambda e: e["in_paper_totals"]); save("impact_speed_medians_v1.csv", out)
for o in out[:4] + out[-2:]: print("  ", o)
for o in out[4:-2]: print("     ", o["selection"], o["controller"], o["collisions"], o["median_over_U"])
top = sorted((e for e in E if e["speed_over_U"] != ""), key=lambda e: -e["speed_over_U"])[:10]; save("impact_speed_top10_v1.csv", top)
for e in top: print("  ", e["speed_over_U"], e["speed_m_per_s"], e["task"], e["controller"], e["condition"], "env", e["env"], "ep", e["ep"], e["hit_what"], e["contact_time_s"], e["speed_from"], e["in_paper_totals"])
print("no speed:", C((e["task"], e["controller"], e["condition"]) for e in E if e["speed_from"] == "no speed"))