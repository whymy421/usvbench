"""Compare replay_cases.py logs (D20261204-01 2.1 / 2.2; GPT review r1 block 2). Every tick INCLUDING the end tick
(the logs snapshot the 42r1 state right after its settlement, before the env resets a finished row).
  identity_old_vs_off: every tick's env reward and the episode end identical (old tree vs new tree with gate off)
  same_v_circle:       every tick's V payment, cumulative circling charge and old route measure r_old identical
                       (old vs new gate r2: the A rewrite must not touch V or the circling rule)
  pipeline:            per log and DECISION STEP: PPO-fed reward / scale vs sum_k gamma_tick^k r_k of that step's ticks
                       (the ledger is captured inside the same pipeline run: one timeline)
  cases_r2:            per case of the gate r2 log: tier, stop time vs the track's own, legal entry, F parts / B weight
                       at the end, books (top-up, crash void, terminal), return, largest F steps, max F past the mouth
                       line without ok.
usage: python -B compare_replays.py OLD.json NEW_OFF.json NEW_R2.json OUT.json"""
import json
import sys

old, off, r2 = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:4])
cases = [k for k in r2 if not k.startswith("_")]
rep = {"identity_old_vs_off": {}, "same_v_circle_old_vs_r2": {}, "pipeline": {}, "cases_r2": {}}
for c in cases:
    if c in old and c in off:
        a, b = old[c]["log"], off[c]["log"]
        n = min(len(a), len(b))
        dmax = max((abs(a[i]["reward"] - b[i]["reward"]) for i in range(n)), default=0.0)
        same_end = (old[c]["end"] or {}).get("tier") == (off[c]["end"] or {}).get("tier")
        rep["identity_old_vs_off"][c] = {"ticks": [len(a), len(b)], "max_abs_reward_diff": dmax,
                                         "identical": len(a) == len(b) and dmax == 0.0 and same_end}
    if c in old:
        a, z = old[c]["log"], r2[c]["log"]
        n = min(len(a), len(z))
        dv = max((abs(a[i]["tick_pay"]["V"] - z[i]["tick_pay"]["V"]) for i in range(n)), default=0.0)
        dc = max((abs(a[i]["circle"] - z[i]["circle"]) for i in range(n)), default=0.0)
        dr = max((abs(a[i]["r_old"] - z[i]["r_old"]) for i in range(n)), default=0.0)
        rep["same_v_circle_old_vs_r2"][c] = {"ticks": [len(a), len(z)], "max_V_diff": dv, "max_circle_diff": dc,
                                             "max_r_old_diff": dr,
                                             "same": len(a) == len(z) and dv == 0 and dc == 0 and dr == 0}
    for lab, doc in (("old", old), ("off", off), ("r2", r2)):
        p = (doc.get(c) or {}).get("pipeline")
        if p:
            rep["pipeline"].setdefault(c, {})[lab] = {k: p.get(k) for k in (
                "decision_steps", "ledger_steps", "ticks", "max_abs_step_diff", "sum_fed_over_scale", "sum_steps",
                "gamma", "hold", "tier")}
    z = r2[c]["log"]
    e = r2[c]["end"] or {}
    rec = e.get("dock_r1") or {}
    steps = sorted(((abs(z[i]["F"] - z[i - 1]["F"]), z[i]["t"], z[i]["x"], z[i]["y"], z[i - 1]["entered"],
                     z[i]["entered"], z[i]["F"] - z[i - 1]["F"],
                     {k: round(z[i]["parts"][k] - z[i - 1]["parts"][k], 4) for k in "ABCDEH"})
                    for i in range(1, len(z))), reverse=True)[:4]
    past = [r for r in z if r["x"] > -7.0 and not r["ok"]]
    rep["cases_r2"][c] = {
        "tier": e.get("tier"), "stop_t": z[-1]["t"] if z else None, "end_tick": e.get("end_tick"),
        "entered_seen": any(r["entered"] for r in z), "ok_ticks": sum(1 for r in z if r["ok"]),
        "return": round(sum(r["reward"] for r in z), 4),
        "return_old": round(sum(r["reward"] for r in old[c]["log"]), 4) if c in old else None,
        "F_end": round(z[-1]["F"], 4) if z else None, "parts_end": z[-1]["parts"] if z else None,
        "lat_end": z[-1]["lat"] if z else None, "V_paid": rec.get("V_paid"), "referee_entered": rec.get("referee_entered"),
        "v3_paid": rec.get("v3_paid"), "obs_entered": rec.get("obs_entered"), "sim_stop_s": rec.get("sim_stop_s"),
        "time_to_success_s": e.get("time_to_success_s"), "topup": rec.get("topup"), "crash_void": rec.get("crash_void"),
        "terminal": e.get("terminal"), "mouth_in": rec.get("mouth_in"),
        "max_F_past_mouth_not_ok": max((r["F"] for r in past), default=None),
        "largest_F_steps": [{"dF": round(s[6], 4), "t": s[1], "x": s[2], "y": s[3], "entered_before": s[4],
                             "entered_after": s[5], "dparts": s[7]} for s in steps]}
json.dump(rep, open(sys.argv[4], "w", encoding="utf-8"), indent=1)
print("identity old vs gate off:", {k: v["identical"] for k, v in rep["identity_old_vs_off"].items()})
print("V / circling / r_old old vs gate r2:", {k: v["same"] for k, v in rep["same_v_circle_old_vs_r2"].items()})
print("pipeline max |decision-step fed/scale - ledger step|:",
      {k: {lab: ("%.1e" % v["max_abs_step_diff"]) if v["max_abs_step_diff"] is not None else None
           for lab, v in d.items()} for k, d in rep["pipeline"].items()})
print("steps equal:", all(v["decision_steps"] == v["ledger_steps"] for d in rep["pipeline"].values() for v in d.values()))
for k, v in rep["cases_r2"].items():
    print(k, json.dumps({x: v[x] for x in ("tier", "stop_t", "entered_seen", "return", "return_old", "F_end",
                                            "lat_end", "max_F_past_mouth_not_ok", "referee_entered", "v3_paid",
                                            "topup", "crash_void", "terminal")}))
