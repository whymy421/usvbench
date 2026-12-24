"""Trial C (2026-12-21): tables, per-tick trajectory log and one PNG from the cross-vessel certificate and its traces.

  python -B trial_c_report_cell.py --tree TREE --cond wind_D2 --cert RUN/trial_c.json --classical wamv_classical_rejudge_v2.csv --out RUN/report

Refuses (exit 1) a certificate that is not the 64-episode trial (stamp, sidecar, table v2, seed, traces)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(sys.argv[sys.argv.index("--tree") + 1]).resolve() / "scripts"
sys.path.insert(0, str(HERE))
import usvb_trace  # noqa: E402
from a11_eval_policy_io import KEXT_TABLE_SHA256_EVAL, STAMP_FIELD, TRIAL_NOTE  # noqa: E402

CATEGORIES = ("on_time", "late", "beyond", "collision", "timeout", "other")
COLOURS = {"on_time": "tab:green", "late": "tab:olive", "beyond": "tab:orange", "collision": "tab:red",
           "timeout": "tab:purple", "other": "black"}
TICK_COLUMNS = ("x", "y", "yaw", "u", "v", "r", "act_surge", "act_yaw", "goal_x", "goal_y")


def need(ok, message):
    if not ok:
        raise SystemExit("TRIAL-C-REPORT REFUSED: " + message)


def category(record):
    reason = record.get("termination_reason")
    if reason == "success":
        verdict = record.get("referee_vnext") or {}
        need(verdict.get("on_time") is not None and verdict.get("late") is not None,
             "env %s: a success without a time verdict" % record.get("env"))
        return "on_time" if verdict["on_time"] else "late" if verdict["late"] else "beyond"
    return reason if reason in ("collision", "timeout") else "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--cond", required=True)
    ap.add_argument("--cert", required=True)
    ap.add_argument("--classical", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cert_path = Path(args.cert)
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    side = json.loads(Path(str(cert_path) + ".a11_eval.json").read_text(encoding="utf-8"))
    need(side["status"] == "closed" and not side["problems"], "sidecar %r %r" % (side["status"], side["problems"]))
    stamp = cert["header"]["resolved_config"][STAMP_FIELD]
    need(stamp.get("trial_note") == TRIAL_NOTE and stamp.get("trial_yaw_obs") == "blueboat",
         "not the trial C stamp: %r" % (stamp,))
    need(cert["header"]["referee"]["kext_table_sha256"] == KEXT_TABLE_SHA256_EVAL["wamv"], "not judged on table v2")
    records = sorted(cert["records"], key=lambda r: (r["env"], r["ep"]))
    name, tier = args.cond.split("_")
    token = {"wind": "wind", "waves": "waves", "cur": "current", "actcap": "actuator.cap"}[name] + "=" + tier
    argv = cert["header"]["command"]["argv"]
    need("--suite" in argv and argv[argv.index("--suite") + 1] == token, "the certificate does not carry %s" % token)
    need(cert["complete"] and len(records) == 64 and cert["seed"] == 11002,
         "complete=%r records=%d seed=%r" % (cert["complete"], len(records), cert["seed"]))
    traces = cert_path.with_suffix("").with_name(cert_path.stem + ".traces")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    episodes, paths = [], []
    with (out / "trajectories.csv").open("w", newline="", encoding="utf-8") as f:
        tick_log = csv.writer(f)
        tick_log.writerow(("env", "ep", "tick", "t_s") + TICK_COLUMNS)
        for rec in records:
            name = traces / ("e%03d_j%03d.trace.json.gz" % (rec["env"], rec["ep"]))
            need(name.is_file(), "missing trace %s" % name)
            doc = usvb_trace.decode_trace(usvb_trace.read_trace(name))
            need(doc["consistency"]["ok"], "%s: %s" % (name.name, doc["consistency"]["notes"]))
            cols = doc["columns"]
            for i in range(len(cols["t"])):
                tick_log.writerow([rec["env"], rec["ep"], i, cols["t"][i]] + [cols[c][i] for c in TICK_COLUMNS])
            verdict, cat = rec.get("referee_vnext") or {}, category(rec)
            episodes.append({"env": rec["env"], "ep": rec["ep"], "category": cat,
                             "termination_reason": rec.get("termination_reason"),
                             "elapsed_s": rec.get("episode_elapsed_s"),
                             "direct_run_time_s": verdict.get("direct_run_time_s"),
                             "standard_time_s": verdict.get("standard_time_s"),
                             "extreme_time_s": verdict.get("extreme_time_s"),
                             "path_length_m": rec.get("path_length_m")})
            gx, gy = cols["goal_x"], cols["goal_y"]
            paths.append((cat, [x - g for x, g in zip(cols["x"], gx)], [y - g for y, g in zip(cols["y"], gy)]))

    def write(name, rows):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    write("episodes.csv", episodes)
    count = {c: sum(e["category"] == c for e in episodes) for c in CATEGORIES}
    table = [dict({"method": "BlueBoat reach 42 policy on WAM-V (trial)", "eval_seed": 11002, "episodes": 64},
                  **count, failed_total=count["collision"] + count["timeout"] + count["other"])]
    with open(args.classical, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["task"] == "reach" and r["cond"] == args.cond]
    need(sorted(r["ctrl"] for r in rows) == ["mppi", "pid"], "classical %s reach rows: %r" % (args.cond, rows))
    for r in rows:
        table.append({"method": "WAM-V " + r["ctrl"].upper() + " (other episodes: seed 41041)", "eval_seed": 41041,
                      "episodes": int(r["episodes"]), "on_time": int(r["v2_ontime"]), "late": int(r["v2_late"]),
                      "beyond": int(r["v2_beyond"]), "collision": "", "timeout": "", "other": "",
                      "failed_total": int(r["fail"])})
    write("compare.csv", table)
    print("trial C (%s): %s" % (TRIAL_NOTE, " ".join("%s=%d" % kv for kv in count.items())))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 10))
    for cat, xs, ys in paths:
        ax.plot(xs, ys, color=COLOURS[cat], lw=0.8, alpha=0.7)
        ax.plot(xs[0], ys[0], "o", color=COLOURS[cat], ms=3)
    ax.add_patch(plt.Circle((0.0, 0.0), 2.0 * 4.47791504231185, fill=False, color="black"))
    ax.plot([], [], " ", label="%s, 64 episodes" % TRIAL_NOTE)
    for c in CATEGORIES:
        if count[c]:
            ax.plot([], [], color=COLOURS[c], label="%s: %d" % (c, count[c]))
    ax.legend(loc="best")
    ax.set_aspect("equal")
    ax.set_title("WAM-V driven by the BlueBoat reach policy (%s)" % args.cond)
    ax.set_xlabel("x from goal (m)")
    ax.set_ylabel("y from goal (m)")
    fig.savefig(out / "trial_c_trajectories.png", dpi=150)


if __name__ == "__main__":
    main()
