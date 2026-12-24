# -*- coding: utf-8 -*-
"""PPO rows. d/R from the traces of all three seeds. Exits and 'no hold window' counts for all three seeds from the exam
certificates; that certificate-only count is first checked against the PID / MPPI trace episodes."""
import collections, csv, json, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_printed import HERE, LV, SENSE, load
T = os.path.dirname(HERE)
CELLS = [r for r in csv.DictReader(open(os.path.join(T, "cells.csv"), encoding="utf-8-sig"))
         if r["task"] == "station_keeping" and not r["condition"].startswith("allsuites")]


def cert_rows(c):
    out = []
    for r in json.load(open(c["cert"], encoding="utf-8"))["records"]:
        j = r["journal_contract"]["journal_episode_results"]
        s = "never_entered" if j["station_vnext_first_entry_s"] is None else "entered_too_late" if j["station_vnext_settle_end_inside"] is None else "ok"
        out.append(dict(vessel=c["vessel"], method=c["method"], model=c["model"], condition=c["condition"], level=c["level"] or "D0",
                        env=str(r["env"]), state=s, left=int(j["station_vnext_hold_exit_s"] is not None), reason=r["termination_reason"]))
    return out


key = lambda r: (r["vessel"], r["method"], r["model"], r["condition"], r["level"], r["env"])
tr = {key(r): r for n in ("episodes_classical.csv", "episodes_ppo.csv") for r in load(n)}
ce = [x for c in CELLS for x in cert_rows(c)]
cmpd = [r for r in ce if key(r) in tr]
bad = [r for r in cmpd if (r["state"], str(r["left"])) != (tr[key(r)]["state"], tr[key(r)]["left"])]
print("certificate-only state/exit vs trace episodes:", len(cmpd), "compared,", len(bad), "different"); assert not bad and len(cmpd) == 11520 + 3 * 2880

G = [("Table 3", l, lambda r, l=l: r["level"] == l) for l in LV]
G += [("Supp 7", l, lambda r, l=l: r["level"] == l and r["condition"] in SENSE) for l in LV[1:]]
G += [("Supp 8", l, lambda r, l=l: r["level"] == l and r["condition"] not in SENSE) for l in LV]
G += [("sensing " + c, l, lambda r, l=l, c=c: r["level"] == l and r["condition"] == c) for c in ("pnoise", "pbias", "plat", "pdrop") for l in LV[1:]]
G += [("condition " + c, l, lambda r, l=l, c=c: r["level"] == l and r["condition"] == c)
      for c in ("actcap", "actgain", "actlag", "actres", "cur", "waves", "wind") for l in LV[1:]]
rows = []
for m, seed in (("SK42M2", 42), ("SK43M2", 43), ("SK44M2", 44)):
    for tab, l, f in G:
        q = [r for r in ce if r["model"] == m and f(r)]; c = collections.Counter(r["state"] for r in q)
        t = [tr[key(r)] for r in q if key(r) in tr]
        v = [float(r["median_d_over_R"]) for r in t if r["state"] == "ok"]
        has = len(t) == len(q); assert has or not t
        med = "%.3f" % st.median(v) if has else "missing_no_trace"; left = sum(r["left"] for r in q)
        rows.append(dict(model=m, seed=seed, table=tab, level=l, n_episodes=len(q), n_with_window=c["ok"], n_never_entered=c["never_entered"],
                         n_entered_too_late=c["entered_too_late"], n_left_circle=left, median_d_over_R=med,
                         table_cell="%s / %d" % (med if has else "[缺]", left),
                         note="not fully trained; not in any mean of the three seeds" if seed == 44 else ""))
with open(os.path.join(HERE, "ppo_rows.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
for tab in dict.fromkeys(r["table"] for r in rows):
    for s in (42, 43, 44):
        print(tab, s, " | ".join("%s: %s (n %d, never %d, late %d)" % (r["level"], r["table_cell"], r["n_episodes"], r["n_never_entered"], r["n_entered_too_late"])
                                 for r in rows if r["table"] == tab and r["seed"] == s))
print("no window, PPO:", collections.Counter((r["model"], r["condition"], r["level"], r["env"] if r["condition"] == "waves" else "", r["state"], r["reason"])
                                             for r in ce if r["method"] == "ppo" and r["state"] != "ok"))
