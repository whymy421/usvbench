"""Cut every recorded episode at its extreme-time line first, then classify it (read-only on all inputs, CPU only).

usage: python -B truncate_cells.py run  <shard> <nshards> [cell-key substring]    one json per cell in per_cell\ (resumable)
       python -B truncate_cells.py list

The line, the step rule, the contact step, the danger list and the per-step clearance are CALLED from the paper's judge
(failmode_krefit.py, sha 99dfb36b...): krefit_apply (table switch: k(recorded components) x direct_run_time_s + dwell),
_limit_step (K = floor(limit / dt + 1e-9), no tolerance), _contact_step, _sample_steps, DANGEROUS, HAZ_PHYSICAL_V2,
station_rule12_fields. The judge only knows "dangerous_terminal"; here the EARLIEST danger inside the line gives the type.
"""
import collections, csv, gzip, hashlib, importlib.util, json, math, os, sys, time, types
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from sets import ADDED, ADDED5, PICKED5, SETS, X, D
W = X + "wamv_scale_20261221\\"
JUDGE = X + r"dock43_exam_20261215\judge\failmode_krefit.py"
JUDGE_SHA = "99dfb36b"
REF_DIR = D + r"KREFIT_20261209\referee_47cbe60"
TABLES = {"blueboat": (W + r"ref\referee_kext_bing_v1.json", "2397dd92547b63967a5e48c91682e87351aee39e6ff08e742bb437e34ae99a5a"),
          "wamv": (W + r"kext\out_v2\referee_kext_wamv_v2.json", "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5")}
MANIFEST = X + r"safety_bing_20261215\in\d01_cert_manifest.csv"
LINE_TREE = W + r"path_following\tree"
OUT = os.path.join(HERE, "per_cell")
TASKS = {"re": "reach", "sk": "station_keeping", "pf": "path_following", "sc": "scatter", "ring": "ring", "ice": "iceberg",
         "fc": "forced_crossing", "dk": "docking", "ph": "path_hazard", "mb": "moving_basin"}
# gate radius (path following): the WAM-V traces say scene.goal_radius_m = 2.0, but the referee counted the gates at 8.956 m
# (= 2 x length scale; measured on the tracks, work\gate_radius.py: on the gate tick <= 8.9556, one tick earlier >= 8.9556)
GATE_R = {"blueboat": 2.0, "wamv": 8.9558300846237}
CLASSES = ["on_time", "late", "reached_after_limit", "collision", "out_of_bounds", "airborne", "sinking", "timeout",
           "line_rule_fail", "capsize", "non_finite", "evidence_incomplete"]
NAME = {"collision": "collision", "contact_voided": "collision", "out_of_bounds": "out_of_bounds", "airborne": "airborne",
        "sinking": "sinking", "capsize": "capsize", "capsized": "capsize", "non_finite_state": "non_finite"}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_judge():
    if not sha(JUDGE).startswith(JUDGE_SHA):
        raise SystemExit("judge sha")
    os.environ["USVB_KREFIT_DECODER_SHA"] = "714a6b1d9c539b55b4a5875945416ce14720988184632c1ac4500371a7a2d5db"
    spec = importlib.util.spec_from_file_location("fk", JUDGE)
    fk = importlib.util.module_from_spec(spec); spec.loader.exec_module(fk)
    raw = open(os.path.join(REF_DIR, "journal_referee_vnext.py"), "rb").read()
    if hashlib.sha256(raw).hexdigest() != fk.KREFIT_REFEREE_SHA:
        raise SystemExit("referee sha")
    R = types.ModuleType("journal_referee_vnext"); R.__file__ = os.path.join(REF_DIR, "journal_referee_vnext.py")
    sys.modules["journal_referee_vnext"] = R; exec(compile(raw, R.__file__, "exec"), R.__dict__)
    tabs = {k: R.load_table(p, expected_sha256=s) for k, (p, s) in TABLES.items()}
    old = {"d696b50e": R.load_table(), "2397dd92": tabs["blueboat"]}
    return fk, R, tabs, old


def cells():
    """[(key, meta)] every certificate to judge"""
    out = []
    for task, seed, model, folder, pre in SETS:
        for f in sorted(os.listdir(folder)):
            if not f.endswith(".json") or f.count(".") != 1 or os.path.getsize(os.path.join(folder, f)) < 150000:
                continue
            stem, s, m, note = f[:-5], seed, model, ""
            if model == "PHTcheck":
                m = stem.split("_")[1]; s = int(m[3:5]); cond = "waves_D4"
            else:
                cond = stem[len(pre):] if pre else stem.replace("pf_bb_42L2_", "")
            if cond.startswith("twin_") or cond.endswith("_r2") or (folder.endswith("stage2") and model == "MW43M2" and cond == "calm"):
                continue                      # paired replays / repeat of waves_D4 / repeat of stage 1 calm: listed in the inventory
            if m == "SK44M2" and cond == "waves_D4":
                note = "refused by the A11 self-check; counted in the total since 2026-12-22 by the signed waves_D4 rule (the invalid ruling of 2026-12-14 is withdrawn), see 例外_浪D4开局就坏的局.md"
            if m == "RIL43M2" and cond == "waves_D4":
                note = "runner refused this cell on the 5070 (no accept mark); counted in the total since 2026-12-22, decided by the controller, see 例外_浪D4开局就坏的局.md"
            out.append(("blueboat__%s__ppo__%s__%s" % (task, m, cond), dict(vessel="blueboat", task=task, method="ppo", seed=s,
                        model=m, cond=cond, cert=os.path.join(folder, f), note=note)))
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig")):
        _, t, b, c, cond = r["cell"].split("_", 4)
        if t in TASKS:
            v = "wamv" if b == "wamv" else "blueboat"
            out.append(("%s__%s__%s__D01__%s" % (v, TASKS[t], c, cond), dict(vessel=v, task=TASKS[t], method=c, seed="", model="D01",
                        cond=cond, cert=r["cert"], cert_sha=r["sha256"], note="")))
    for task, seed, model, folder, pre in ADDED:      # after every old row, so the old files stay a byte prefix
        for f in sorted(os.listdir(folder)):
            if not f.endswith(".json") or f.count(".") != 1 or os.path.getsize(os.path.join(folder, f)) < 150000:
                continue
            cond = f[:-5][len(pre):]
            note = "runner refused this cell; counted in the total since 2026-12-22 by the signed waves_D4 rule; the paper does not use this model, see 例外_浪D4开局就坏的局.md" if (model, cond) == ("IB44nN", "waves_D4") else ""
            out.append(("blueboat__%s__ppo__%s__%s" % (task, model, cond), dict(vessel="blueboat", task=task, method="ppo", seed=seed,
                        model=model, cond=cond, cert=os.path.join(folder, f), note=note)))
    fifth = [(task, seed, model, f[:-5][len(pre):], os.path.join(folder, f)) for task, seed, model, folder, pre in ADDED5 for f in sorted(os.listdir(folder))
             if f.endswith(".json") and f.count(".") == 1 and os.path.getsize(os.path.join(folder, f)) >= 150000]
    fifth += [(task, seed, model, c, p) for task, seed, model, picks in PICKED5 for c, p in picks]
    for task, seed, model, cond, p in fifth:
        assert not os.path.exists(p[:-5] + ".CLOCK_NOT_DELIVERED.txt"), "obstacle never released: " + p
        note = "runner refused this cell; counted by the signed waves_D4 rule, see 例外_浪D4开局就坏的局.md" if cond == "waves_D4" and os.path.exists(p[:-5] + ".REJECTED.txt") else ""
        if model.endswith("_haz") and cond == "calm":
            note = "calm control of the hazard retest, not a hazard cell; the formal calm cell is in the exam rows"
        out.append(("blueboat__%s__ppo__%s__%s" % (task, model, cond), dict(vessel="blueboat", task=task, method="ppo", seed=seed,
                    model=model, cond=cond, cert=p, note=note)))
    keys = [k for k, _ in out]
    assert len(keys) == len(set(keys)), [k for k, n in collections.Counter(keys).items() if n > 1]
    return out


def dec(col, n):
    """float array of a trace column (usvb_trace.qdec: running sum of the deltas, null = no value), same rounding"""
    if not isinstance(col, dict):
        return np.array([np.nan if v is None else v for v in col], float)[:n]
    d = np.array(col["d"], float); s = float(col["scale"])
    a = np.nancumsum(d); a[np.isnan(d)] = np.nan
    return np.round(a * s, max(0, int(round(-math.log10(s)))) + 2)[:n]


_LR = []
def line_rule():
    """tasks/path_following/line_rule.py of the WAM-V tree, imported as a package so tolerance_m(vehicle) works"""
    if not _LR:
        for name, sub in (("tasks", ""), ("tasks._shared", "_shared"), ("tasks.path_following", "path_following")):
            m = types.ModuleType(name); m.__path__ = [os.path.join(LINE_TREE, "tasks", sub)]; sys.modules[name] = m
        import importlib
        _LR.append(importlib.import_module("tasks.path_following.line_rule"))
        import torch
        torch.set_num_threads(1)
    return _LR[0]


def line_batch(tracks, vehicle, check):
    """LineTracker over all episodes at once, walk and start as judge_track(vehicle=), gates at the certificate's own
    gate ticks. tracks: [(xy, route, radius, gate_ticks)]. ``check`` episodes are repeated with judge_track(vehicle=)."""
    import torch
    LR = line_rule(); F = torch.float64
    n = len(tracks); gates = len(tracks[0][1]) - 1
    m = max(len(t[0]) for t in tracks)
    xy = torch.tensor(np.stack([np.vstack([t[0], np.repeat(t[0][-1:], m - len(t[0]), 0)]) for t in tracks]), dtype=F)
    last = torch.tensor([len(t[0]) for t in tracks])
    route = torch.tensor(np.stack([t[1] for t in tracks]), dtype=F)
    ticks = torch.tensor([list(t[3]) + [-9] * (gates - len(t[3])) for t in tracks])
    tr = LR.LineTracker(n, gates, tol=LR.tolerance_m(vehicle))
    tr.reset(range(n), route, torch.tensor([t[2] for t in tracks], dtype=F), xy[:, 0])
    seg = torch.ones(n, dtype=torch.long); idx = torch.arange(n); dt = torch.full((n,), 1.0 / 60.0, dtype=F)
    for k in range(1, m):
        live = (k < last) & (seg <= gates)
        if not bool(live.any()):
            break
        cur = torch.where(live.unsqueeze(-1), xy[:, k], xy[:, k - 1])
        h = live & (ticks[idx, (seg - 1).clamp(max=gates - 1)] == k)
        tr.step(live, xy[:, k - 1], cur, seg, h, dt)
        seg = seg + h.long()
    res = []
    for i in range(n):
        r = tr.record(i); r["gates"] = int(seg[i]) - 1
        if i in check:
            end = tracks[i][3][-1] + 1 if len(tracks[i][3]) == gates else len(tracks[i][0])
            j = LR.judge_track(tracks[i][0][:end], np.arange(end) / 60.0, tracks[i][1], tracks[i][2], vehicle=vehicle)
            r["judge_track"] = dict(j["record"], gates=j["gates"], gate_times_s=j["gate_times_s"])
        res.append(r)
    return res


def judge_cell(meta, J):
    fk, R, tabs, olds = J
    raw = open(meta["cert"], "rb").read(); csha = hashlib.sha256(raw).hexdigest()
    if meta.get("cert_sha") and csha != meta["cert_sha"]:
        raise SystemExit("certificate sha differs from the manifest: " + meta["cert"])
    cert = json.loads(raw.decode("utf-8")); recs = {(r["env"], r["ep"]): r for r in cert["records"]}
    assert len(recs) == len(cert["records"]) and cert.get("seed") == 41041, "records / seed"
    fk._KREFIT["cert"] = recs
    tdir = meta["cert"][:-5] + ".traces"; files = {}
    if os.path.isdir(tdir):
        for f in os.listdir(tdir):
            if f.endswith(".trace.json.gz"):
                files[(int(f[1:4]), int(f[6:9]))] = os.path.join(tdir, f)
    traced = bool(files)
    if traced and set(files) != set(recs):
        raise SystemExit("traces %d != records %d" % (len(files), len(recs)))
    vehicle = "wamv_vrx_v2_opt1" if meta["vessel"] == "wamv" else "blueboat_v2"
    task, table = meta["task"], tabs[meta["vessel"]]
    rows, tracks = [], []
    for key in sorted(recs):
        rec = recs[key]; rv = rec["referee_vnext"]
        pl = (rec.get("dynamic_hazards") or {}).get("payload") or {}
        term = str(rec.get("termination_reason") or ""); el = rec["episode_elapsed_s"]
        je = (rec.get("journal_contract") or {}).get("journal_episode_results") or {}
        row = dict(env=key[0], ep=key[1], termination_reason=term, outcome=rec.get("outcome"), elapsed_s=el,
                   direct_run_time_s=rv.get("direct_run_time_s"), cert_collision=int(term == "collision" or rec.get("outcome") == "contact_voided"),
                   pool_not_admitted=int(pl.get("exposure") == "not_admitted"), cert_min_clearance_m=rec.get("min_clearance_m"))
        rows.append(row)
        assert rv["task"] == task and (rv.get("route_length_m") or (rv.get("not_applicable") or {}).get("applicable") is False)
        # first-tick airborne / sinking in waves_D4 (broken_start.py, owner 2026-12-10)
        broken = meta["cond"] == "waves_D4" and rec.get("terminated") is True and term in ("airborne", "sinking") and 0 < el <= 1 / 60 + 1e-9
        na = (rv.get("not_applicable") or {}).get("applicable") is False
        row["status"] = "not_applicable" if na else "broken_start" if broken else "counted"
        doc = None
        if traced:
            with gzip.open(files[key], "rb") as fh:
                doc = json.loads(fh.read())
            assert (doc["env"], doc["episode"]) == key and doc["format"] == fk.V2_FORMAT
            n = int(doc["samples"]); dt = float(doc["control_step_s"])
        else:
            n = int(round(el * 60)) + 1; dt = 1 / 60
        if na:
            row["class"] = "not_applicable"
            if traced and task == "path_following":
                raise SystemExit("not applicable path following")
            continue
        old = olds[rv["kext_table_sha256"][:8]]; ctx = {"R": R, "table": table, "old": old}
        light = dict(doc or {}, columns={"t": [0.0] * n}, control_step_s=dt)
        if not traced:                                   # the record alone: same call, outcome / times from the record
            light.update(format=fk.V2_FORMAT, times={"referee": "vnext"}, env=key[0], episode=key[1], record=rec,
                         outcome=dict(termination_reason=term, outcome=rec.get("outcome"), success=rec["success"],
                                      episode_elapsed_s=el, time_to_finish_s=rec["tts_s"]))
        d2, r2, info = fk.krefit_apply(light, light["record"], ctx)
        ext, K = info["krefit_ext_new"], info["krefit_limit_step"]
        rvn = r2["referee_vnext"]
        row.update(limit_s=ext, standard_s=rv["standard_time_s"], k_extreme=info["krefit_k_new"], recorded_limit_s=rv["extreme_time_s"])
        beyond = n - 1 > K; keep = min(n, K + 1)
        row["past_limit"] = int(beyond)
        # ---- dangers inside the line (failmode_krefit 1739-1757), each with its step
        ev = []
        if term in fk.DANGEROUS and not beyond:
            ev.append((n - 1, 0, NAME[term]))
        if traced:
            ic = doc["int_columns"]
            for col, name in (("coll", "collision"), ("oob", "out_of_bounds")):
                k = next((i for i, q in enumerate(ic[col][:keep]) if q), None)
                if k is not None:
                    ev.append((k, 1, name))
            cs = [fk._contact_step(c, dt) for c in doc.get("contacts") or []]
            assert None not in cs, "contact without a time"
            if cs and min(cs) <= K:
                ev.append((min(cs), 1, "collision"))
            row["first_contact_s"] = min(cs) * dt if cs else None
        if row["cert_collision"] and not beyond and not ev:
            ev.append((n - 1, 0, "collision"))
        ev.sort()
        # ---- success step
        if task == "station_keeping":
            sk = fk.station_rule12_fields({}, rec)[0]
            assert sk is not None, "no rule 1.2 fields"
            ok_any, t_ok = bool(sk["station_vnext_success"]), sk["station_vnext_time_to_success_s"]
        else:
            ok_any, t_ok = bool(rec["success"]), rec["tts_s"]
        gates = je.get("ordered_gates_completed") if task == "path_following" else None
        lr = je.get("path_line_rule") if task == "path_following" else None
        if gates == 4:
            t_ok = je["gate_times_s"][3]
        inside = t_ok is not None and fk._time_step(t_ok, dt) <= K
        row.update(finish_s=t_ok if (ok_any or gates == 4) else None)
        if lr:
            row.update(line_share=lr["on_line_share"], line_ok=int(not lr["line_short"]) if gates == 4 else None)
        if ev:
            cls = ev[0][2]; row["event_s"] = ev[0][0] * dt
        elif gates == 4 or (ok_any and task != "path_following"):
            line = row.get("line_ok", 1)
            cls = ("on_time" if rv["on_time"] or (gates == 4 and t_ok <= rv["standard_time_s"] + 1e-9) else "late") if inside else "reached_after_limit"
            if not line:
                cls = "line_rule_fail" if inside else "timeout"
            row["event_s"] = t_ok
        elif info["krefit_censored"]:
            cls = "evidence_incomplete"
        else:
            cls = "timeout"; row["event_s"] = min(el, ext)
        row["class"] = cls
        row["post_limit_event"] = NAME.get(term, "") if beyond and term in fk.DANGEROUS and not ev else ""
        # ---- clearance up to the line (failmode_krefit._v2_clearance_samples: min of referee input, static, hazard)
        if traced:
            cols = [dec(doc["columns"][c], keep) for c in ("clr_ref", "clr_static", "clr_haz")]
            a = np.vstack(cols); fin = a[np.isfinite(a)]
            row["min_clearance_m"] = float(fin.min()) if fin.size else None
            phys = np.array([bool((h or 0) & fk.HAZ_PHYSICAL_V2) for h in ic["haz"][:keep]])
            need = (np.isnan(a[1]) & bool(fk._statics(doc))) | (np.isnan(a[2]) & phys)
            row["clearance_missing_samples"] = int(need.sum()); row["clearance_source"] = "trace"
        elif not beyond:
            row["min_clearance_m"] = rec.get("min_clearance_m"); row["clearance_source"] = "certificate_ended_inside"
        else:
            row["min_clearance_m"] = None; row["clearance_source"] = "missing_no_trace"
        if traced and task == "path_following":
            sc = doc["scene"]
            tracks.append((np.c_[dec(doc["columns"]["x"], n), dec(doc["columns"]["y"], n)],
                           np.array([sc["origin_xy"]] + sc["route_xy"], float), GATE_R[meta["vessel"]],
                           [int(round(g * 60)) for g in je["gate_times_s"]]))
    if tracks:
        h = int(hashlib.sha256(meta["cert"].encode()).hexdigest(), 16)
        for row, r in zip(rows, line_batch(tracks, vehicle, {h % len(tracks)})):
            row["replay_line_share"] = r["on_line_share"]; row["replay_gates"] = r["gates"]
            j = r.get("judge_track")
            if j:
                row["judge_track_share"], row["judge_track_gates"], row["judge_track_tol"] = j["on_line_share"], j["gates"], j["tolerance_m"]
            if meta["model"] == "D01":                   # the old referee ran without the line rule: judged here
                row["line_share"] = r["on_line_share"]
                if r["gates"] == 4:
                    row["line_ok"] = int(r["line_ok"])
                    if not r["line_ok"] and row["class"] in ("on_time", "late", "reached_after_limit"):
                        row["class"] = "timeout" if row["class"] == "reached_after_limit" else "line_rule_fail"
    return dict(meta=dict(meta, cert_sha256=csha, traced=traced, recorded_table=sorted({r["referee_vnext"]["kext_table_sha256"][:8] for r in cert["records"]}),
                          table_sha256=table["_sha256"], n_traces=len(files)), rows=rows)


if __name__ == "__main__":
    cs = cells()
    if sys.argv[1] == "list":
        print(len(cs)); print(collections.Counter(k.split("__")[0] + " " + k.split("__")[2] for k, _ in cs))
    else:
        sh, ns = int(sys.argv[2]), int(sys.argv[3]); pat = sys.argv[4] if len(sys.argv) > 4 else ""
        os.makedirs(OUT, exist_ok=True)
        todo = [c for i, c in enumerate(cs) if pat in c[0]][sh::ns]
        J = load_judge(); t0 = time.time(); done = bad = 0
        for key, meta in todo:
            p = os.path.join(OUT, key + ".json")
            if os.path.exists(p):
                continue
            try:
                res = judge_cell(meta, J)
            except (Exception, SystemExit) as exc:
                bad += 1; print("ERROR", key, type(exc).__name__, str(exc)[:300], flush=True); continue
            tmp = p + ".part%d" % sh
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(res, fh)
            os.replace(tmp, p); done += 1
            print("%.0f s" % (time.time() - t0), key, dict(collections.Counter(r["class"] if r["status"] == "counted" else r["status"] for r in res["rows"])), flush=True)
        print("FINISHED done", done, "errors", bad, flush=True)