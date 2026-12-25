"""RUN20261215-01 job: judge the LISTED D01 traces (PID / MPPI) under the bing k table with the pinned failure-mode
program, one trace file at a time. INTERNAL. Pure CPU, one process, no GPU, standard library only.

Per listed episode it runs exactly the per-trace steps of failmode_krefit.py main() (99dfb36b, lines 1955-1964):
  doc = decode(trace bytes)  ->  rec = cert_record(doc)  ->  krefit_apply(doc, rec, ctx)  ->  safe_metrics(..)
  ->  krefit_finish(row, info)
with the switch set to the bing table. The ONLY difference to main(): main() walks a whole cell folder (rglob) and
checks the folder's content hash; this job reads only the listed files, so instead every trace's sha256 is written to
the result, and every trace is bound to its certificate (pinned sha from d01_cert_manifest.csv b0c3e9dd) by
krefit_check_inputs (embedded record == certificate record, outcome == certificate).

Reads: the files in this job folder, the listed certificates and traces, the pinned decoder. Writes: ONLY
<out csv> (created with "x"); everything else goes to stdout (the launcher's .ps1 redirects it to one log file).

usage: python -I -B -X utf8 bing_trace_job.py <job_list.csv> <out.csv> [--decoder-dir DIR] [--cap-s 1800]
         [--expect-cells 41 --expect-episodes 293]
"""
import argparse, csv, gzip, hashlib, io, json, os, sys, time, types
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = {
    "failmode_krefit.py": "99dfb36b365ab28fa553f7fe40d89b58b99fcd45924286b448f1cdd713e9d50d",
    "referee/journal_referee_vnext.py": "7a67b39c02e87372594914832bd2baf64369888bdf979f0c73c0e0ee62ed009b",
    "referee/referee_vnext_kext_v1.json": "d696b50e82aa3324b0ec62ccde16e33e27d5c232416cf58ce6b25943c180cf36",
    "referee_kext_bing_v1.json": "2397dd92547b63967a5e48c91682e87351aee39e6ff08e742bb437e34ae99a5a",
}
DECODER_SHA = "714a6b1d9c539b55b4a5875945416ce14720988184632c1ac4500371a7a2d5db"
INDEX_SHA = "da6f0025c9f2ab683f731ae35e85ec1e18eb9df84535dbb5582b0b2d040a0945"
COLS = ["cell", "env", "episode", "class", "abnormal_reason", "danger_basis", "termination_reason", "krefit_k_old",
        "krefit_k_new", "krefit_k_new_source", "krefit_limit_step", "krefit_last_step", "krefit_censored",
        "manoeuvre_flags", "post_limit_events", "long_astern", "circling_near_goal", "longest_astern_s",
        "time_ratio_k", "trace_path", "trace_sha256", "trace_bytes", "cert_sha256"]


def say(*a):
    print(*a, flush=True)


def sha_file(p):
    raw = Path(p).read_bytes()
    return raw, hashlib.sha256(raw).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_list"); ap.add_argument("out")
    ap.add_argument("--decoder-dir", default=None, help="local test only; default = failmode's TREE_SCRIPTS")
    ap.add_argument("--cap-s", type=int, default=1800)
    ap.add_argument("--index", default=None, help="D01_totals_20261205\\cells_index.json (pinned da6f0025)")
    ap.add_argument("--expect-cells", type=int, default=None)
    ap.add_argument("--expect-episodes", type=int, default=None)
    ap.add_argument("--io-gate", default=None, help="folder of io_gate.py: hold its 'scan' lock for the whole run "
                                                     "(busy -> REFUSE, nothing read; released in a finally)")
    a = ap.parse_args()
    if not a.io_gate:
        return run(a)
    sys.path.insert(0, a.io_gate)
    import io_gate as gate  # noqa: E402
    if not gate.lock("scan", wait=False):
        sys.exit("REFUSE: io_gate 'scan' is busy (nothing read)")
    say("IO_GATE scan LOCKED")
    try:
        return run(a)
    finally:
        gate.release("scan")
        say("IO_GATE scan RELEASED")


def run(a):
    t0 = time.time()
    out = Path(a.out)
    if out.exists():
        sys.exit("REFUSE: %s exists" % out)
    say("JOB RUN20261215-01 bing_trace_job start_utc %s python %s %s" % (
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sys.executable, sys.version.split()[0]))
    raw = {}
    for rel, want in PIN.items():
        b, got = sha_file(HERE / rel)
        if got != want:
            sys.exit("STOP: %s sha256 %s != pinned %s" % (rel, got, want))
        raw[rel] = b
        say("PIN OK %s %s" % (rel, got))
    jl_raw, jl_sha = sha_file(a.job_list)
    say("JOB_LIST %s sha256 %s" % (a.job_list, jl_sha))
    rows = list(csv.DictReader(io.StringIO(jl_raw.decode("utf-8"))))
    keys = [(r["cell"], int(r["env"]), int(r["episode"])) for r in rows]
    if len(keys) != len(set(keys)):
        sys.exit("STOP: duplicate episode in the job list")
    cells = sorted({r["cell"] for r in rows})
    if a.expect_cells is not None and len(cells) != a.expect_cells:
        sys.exit("STOP: %d cells, expected %d" % (len(cells), a.expect_cells))
    if a.expect_episodes is not None and len(rows) != a.expect_episodes:
        sys.exit("STOP: %d episodes, expected %d" % (len(rows), a.expect_episodes))
    for c in cells:
        if len({(r["cert_path"], r["cert_sha256"]) for r in rows if r["cell"] == c}) != 1:
            sys.exit("STOP: cell %s has more than one certificate in the list" % c)
    if a.index:
        # the signed D01 cell selection (-07 section 8, da6f0025): each cell's certificate and trace folder must be
        # exactly the listed ones
        ib, ih = sha_file(a.index)
        if ih != INDEX_SHA:
            sys.exit("STOP: index %s sha256 %s != pinned %s" % (a.index, ih, INDEX_SHA))
        idx = json.loads(ib.decode("utf-8"))
        nc = os.path.normcase
        for r in rows:
            e = idx.get(r["cell"])
            if e is None or nc(os.path.normpath(e["cert"])) != nc(os.path.normpath(r["cert_path"])) or \
                    nc(os.path.normpath(e["traces"])) != nc(os.path.normpath(os.path.dirname(r["trace_path"]))):
                sys.exit("STOP: %s: listed certificate / trace folder differs from the index (%s)" % (r["cell"], e))
        say("INDEX OK %s %s (%d cells checked)" % (a.index, ih, len(cells)))
    missing = [p for p in sorted({r["cert_path"] for r in rows} | {r["trace_path"] for r in rows}) if not os.path.isfile(p)]
    if missing:
        sys.exit("STOP: %d listed files missing, nothing judged; first: %s" % (len(missing), missing[:5]))
    say("FILES OK %d certificates + %d traces present" % (len(cells), len(rows)))
    # the pinned failure-mode program, run from its hashed bytes (as rejudge_d01.py feeds it to the child)
    fm = types.ModuleType("failmode_krefit")
    fm.__file__ = str(HERE / "failmode_krefit.py")
    exec(compile(raw["failmode_krefit.py"], fm.__file__, "exec"), fm.__dict__)
    if a.decoder_dir:
        fm.TREE_SCRIPTS = Path(a.decoder_dir)
    dec_raw, dec_sha = sha_file(fm.TREE_SCRIPTS / "usvb_trace.py")
    if dec_sha != DECODER_SHA:
        sys.exit("STOP: decoder %s sha256 %s != pinned %s" % (fm.TREE_SCRIPTS, dec_sha, DECODER_SHA))
    say("PIN OK decoder %s %s" % (fm.TREE_SCRIPTS / "usvb_trace.py", dec_sha))
    os.environ.update(USVB_KREFIT_TABLE=str(HERE / "referee_kext_bing_v1.json"), USVB_KREFIT_SHA=PIN["referee_kext_bing_v1.json"],
                      USVB_KREFIT_REFEREE_DIR=str(HERE / "referee"), USVB_KREFIT_DECODER_SHA=DECODER_SHA)
    os.environ.pop("USVB_FAILMODE_RULES", None)          # a04-4, as -07
    os.environ.pop("USVB_KREFIT_TRACES_SHA", None)       # per-file sha instead of the folder hash (see docstring)
    ctx = fm.krefit_context()
    if ctx["table"]["_sha256"] != PIN["referee_kext_bing_v1.json"]:
        sys.exit("STOP: switch table is not bing")
    results, nbytes = [], 0
    for c in cells:
        mine = sorted((r for r in rows if r["cell"] == c), key=lambda r: (int(r["env"]), int(r["episode"])))
        os.environ["USVB_KREFIT_CERT"] = mine[0]["cert_path"]
        os.environ["USVB_KREFIT_CERT_SHA"] = mine[0]["cert_sha256"]
        fm._KREFIT.pop("cert", None)                     # the certificate of THIS cell (checked against its sha)
        fm._CERT_CACHE.clear()
        for r in mine:
            if time.time() - t0 > a.cap_s:
                say("STOP: time cap %d s reached at %s env %s; NO result written" % (a.cap_s, c, r["env"]))
                sys.exit(3)
            b, h = sha_file(r["trace_path"])
            nbytes += len(b)
            doc = json.loads(gzip.decompress(b))
            if doc.get("format") == fm.V2_FORMAT:
                doc = fm._decoder()(doc)
            if (doc.get("env"), doc.get("episode")) != (int(r["env"]), int(r["episode"])):
                sys.exit("STOP: %s is env %s ep %s, listed as %s / %s" % (r["trace_path"], doc.get("env"),
                                                                          doc.get("episode"), r["env"], r["episode"]))
            rec, note = fm.cert_record(doc)
            if rec is None:
                sys.exit("STOP: %s: no record: %s" % (r["trace_path"], note))
            doc, rec, kinfo = fm.krefit_apply(doc, rec, ctx)
            row = fm.krefit_finish(fm.safe_metrics(doc, rec, "a04-4"), kinfo)
            if row.get("krefit_table_sha256") != PIN["referee_kext_bing_v1.json"] or row.get("krefit_applied") is not True:
                sys.exit("STOP: %s not judged with the bing table" % r["trace_path"])
            out_row = {k: row.get(k, "") for k in COLS}
            out_row.update(cell=c, env=r["env"], episode=r["episode"], trace_path=r["trace_path"], trace_sha256=h,
                           trace_bytes=len(b), cert_sha256=r["cert_sha256"])
            results.append(out_row)
    buf = io.StringIO()
    w = csv.DictWriter(buf, COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(results)
    data = buf.getvalue().encode("utf-8")
    with open(out, "xb") as h:
        h.write(data)
    cls = {}
    for x in results:
        cls[x["class"]] = cls.get(x["class"], 0) + 1
    say("CLASSES %s" % json.dumps(cls, sort_keys=True))
    # acceptance preview (the 5070 merge re-checks): each class must be one the offline judge allowed
    allowed = {(r["cell"], r["env"], r["episode"]): set(r.get("possible_bing", "").split("|")) for r in rows}
    outside = [(x["cell"], x["env"], x["class"]) for x in results
               if allowed[(x["cell"], x["env"], x["episode"])] != {""}
               and x["class"] not in allowed[(x["cell"], x["env"], x["episode"])]]
    say("OUTSIDE_PREDICTED %d %s" % (len(outside), outside[:20]))
    say("READ %d traces, %d bytes, %d cells, %.1f s" % (len(results), nbytes, len(cells), time.time() - t0))
    say("RESULT %s sha256 %s" % (out.name, hashlib.sha256(data).hexdigest()))
    say("JOB DONE OK")


if __name__ == "__main__":
    main()
