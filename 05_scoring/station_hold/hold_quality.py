# -*- coding: utf-8 -*-
"""Station-keeping hold quality d/R from the exam traces (read-only on every input).

The program that made the printed tables (sk_hold_tables.py and the per-episode extractor behind
sk_hold_dR_episodes.json, on the 5070 under C:\\usvb\\newmix_src\\checkfix\\sk_hold_dR_20261211) arrived later the same day
(from_5070_backup_20261222/batch6_sk_hold_20261222) and agrees on all 11520 PID / MPPI episodes (work/compare_original.py).
This is a rewrite from the table notes (body.tex r11, notes of Table 3 / Supp. Tables 7 and 8) and the surviving
aggregator item5_sk_hold.py; it is accepted only if every printed PID / MPPI cell comes out the same (check_printed.py).

  d       distance of the centre of mass (trace columns x, y, 'm world, COM') to the hold point (scene.hold.xy)
  R       scene.hold.radius_m of the trace
  entry   station_vnext_first_entry_s of the certificate (referee, true position)
  window  entry + 20 s  <=  t  <=  station_vnext_decided_s; not decided -> end of the recording; every 1/60 s sample
  episode value = median d/R over the window; left = the referee latched an exit in
          that window (station_vnext_hold_exit_s, full precision). left_trace = any trace sample with d > R; trace positions are
          rounded to 1 mm, so it misses an exit step that is < 0.2 mm outside (9 of 413 PID/MPPI exits, work\\diag_left_classical.log)
usage: hold_quality.py classical | ppo
"""
import csv, glob, gzip, hashlib, json, math, multiprocessing as mp, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); T = os.path.dirname(HERE)
SETTLE = 20.0
PPO_TRACED = {"SK42M2": os.path.join(HERE, r"work\SK42M2\q_SK42M2\certs"),
              "SK43M2": os.path.join(T, r"extracted_20261222\SK43M2\q_SK43M2\certs"),
              "SK44M2": os.path.join(HERE, r"work\SK44M2\q_SK44M2\certs")}
FIELDS = ["vessel", "method", "seed", "model", "condition", "level", "env", "R_m", "entry_s", "decided_s", "window_start_s",
          "window_end_s", "recording_end_s", "n_window", "state", "median_d_over_R", "left", "left_trace", "max_d_over_R", "never_entered_reason"]


def dec(col, n):
    d = np.array(col["d"], float); a = np.nancumsum(d); a[np.isnan(d)] = np.nan
    return (a * float(col["scale"]))[:n]


def cell(job):
    raw = open(job["cert"], "rb").read()
    if hashlib.sha256(raw).hexdigest() != job["cert_sha256"]:
        raise SystemExit("cert sha differs from cells.csv: " + job["cert"])
    recs = {(r["env"], r["ep"]): r for r in json.loads(raw)["records"]}
    files = {}
    for f in glob.glob(glob.escape(job["cert"][:-5] + ".traces") + r"\*.trace.json.gz"):
        e, j = os.path.basename(f).split(".")[0].split("_"); files[(int(e[1:]), int(j[1:]))] = f
    if set(files) != set(recs) or len(recs) != 64:
        raise SystemExit("traces != records: " + job["cert"])
    out = []
    for key in sorted(recs):
        d = json.load(gzip.open(files[key], "rt", encoding="utf-8"))
        jr = recs[key]["journal_contract"]["journal_episode_results"]
        h, dt, n = d["scene"]["hold"], float(d["control_step_s"]), int(d["samples"])
        x, y = dec(d["columns"]["x"], n), dec(d["columns"]["y"], n)
        r = np.hypot(x - h["xy"][0], y - h["xy"][1]) / h["radius_m"]; t = np.arange(n) * dt
        a, z = jr["station_vnext_first_entry_s"], jr["station_vnext_decided_s"]
        row = dict({k: job[k] for k in ("vessel", "method", "seed", "model", "condition", "level")}, env=key[0], R_m=h["radius_m"],
                   entry_s=a, decided_s=z, recording_end_s=round(float(t[-1]), 4), n_window=0, state="", median_d_over_R=None,
                   left=0, left_trace=0, max_d_over_R=None, never_entered_reason="", window_start_s=None, window_end_s=None)
        if a is None:
            row["state"] = "never_entered"; row["never_entered_reason"] = recs[key]["termination_reason"]
        else:
            end = float(t[-1]) if z is None else float(z)
            w = (t >= a + SETTLE - 1e-6) & (t <= end + 1e-6)
            row.update(window_start_s=round(a + SETTLE, 4), window_end_s=round(end, 4), n_window=int(w.sum()))
            if not w.any():
                row["state"] = "entered_too_late"
            else:
                q = r[w]
                if np.isnan(q).any():
                    raise SystemExit("missing position in window: %s %s" % (job["cert"], key))
                row.update(state="ok", median_d_over_R=float(np.median(q)), max_d_over_R=float(q.max()), left_trace=int((q > 1.0).any()),
                           left=int(jr["station_vnext_hold_exit_s"] is not None))
        out.append(row)
    return out


def main(which):
    jobs = []
    for r in csv.DictReader(open(os.path.join(T, "cells.csv"), encoding="utf-8-sig")):
        if r["task"] != "station_keeping" or r["condition"].startswith("allsuites"):
            continue
        r["level"] = r["level"] or "D0"
        if which == "classical" and r["model"] == "D01":
            jobs.append(r)
        if which == "ppo" and r["model"] in PPO_TRACED:
            r["cert"] = os.path.join(PPO_TRACED[r["model"]], os.path.basename(r["cert"])); jobs.append(r)
    with mp.Pool(8) as p:
        rows = [x for c in p.imap(cell, jobs, chunksize=1) for x in c]
    with open(os.path.join(HERE, "episodes_%s.csv" % which), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)
    print(which, "cells", len(jobs), "episodes", len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
