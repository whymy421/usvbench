"""exam_ring42.py (RUN20261223-R42): ring 42, still water only: 64 episodes, seed 41041, one exam. No gate (written exception, exception_ledger.json).
usage: python -B exam_ring42.py --run | --check   Made from exam_ril44.py. Every step must pass or it stops. Deletes nothing."""
import collections, hashlib, json, os, subprocess, sys, time, zipfile
from pathlib import Path
B = Path(__file__).resolve().parent; I = B / "incoming"; CODE = "RIB42M2"; LOCAL = os.environ.get("RING42_LOCAL_TEST") == "1"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def say(*a):
    t = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + " ".join(map(str, a)); print(t, flush=True)
    with open(B / "progress.txt", "a", encoding="ascii", errors="replace") as f: f.write(t + "\n")
def die(t): say("EXAM-STOP", t); sys.exit(3)
def go(what, args):
    say("STEP", what)
    with open(B / ("console_%s.txt" % what), "x") as f: rc = subprocess.call([sys.executable, "-B"] + [str(a) for a in args] + (["--local", str(B / "tree"), str(B / "runs")] if LOCAL else []), cwd=str(I), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if rc: die("%s rc %d, see console_%s.txt" % (what, rc, what))
def main():
    run = sys.argv[1:] == ["--run"]
    if not run and sys.argv[1:] != ["--check"]: sys.exit(__doc__)
    if not (B / "MANIFEST.txt").is_file(): die("run finish_ring42.py first")
    want = "RUN20261223-R42 SIGNED " + sha(B / "MANIFEST.txt")
    if run and (not (B / "SIGNED.txt").is_file() or not (B / "SIGNED.txt").read_text(encoding="ascii", errors="replace").startswith(want)): die("not signed for this MANIFEST")
    bad = [r for s, r in (x.split("  ", 1) for x in (B / "MANIFEST.txt").read_text(encoding="ascii").splitlines()) if not (B / r).is_file() or sha(B / r) != s]
    if bad: die("files %s" % bad[:5])
    if not (B / "tree").exists(): zipfile.ZipFile(B / "tree.zip").extractall(B / "tree")
    if run:
        try: os.close(os.open(str(B / "exam.lock"), os.O_CREAT | os.O_EXCL))
        except FileExistsError: die("exam.lock exists: started before")
    tag = "" if run else "_check_%d" % (time.time() * 1000)
    P, L = I / "run_hzexam_m2.py", B / "exception_ledger.json"
    go("dry" + tag, [P, "--dry-run", CODE])
    W = B / "PARITY-WAIVED_RI42n.txt"
    if not W.exists(): W.write_bytes((time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " PARITY-WAIVED RI42n RUN20261212-05-WAIVER\n").encode())
    a = ["%s=%s" % (CODE, sha(L)), "--parity", "RI42n=" + sha(W)]
    go("cellsdry" + tag, [P, "--cells-dry"] + a)
    if not run: say("CHECK-OK"); return
    go("cells", [P, "--cells"] + a)
    q = B / ("q_" + CODE); C = q / "certs" / ("hz_%s_calm.json" % CODE); d = json.loads(C.read_text(encoding="utf-8")); R = d["records"]; v = [r.get("referee_vnext") or {} for r in R]
    out = {"sheet": "RUN20261223-R42", "certificate_sha256": sha(C), "episodes": len(R), "success": sum(x.get("success_vnext") is True for x in v), "on_time": sum(x.get("on_time") is True for x in v), "late": sum(x.get("late") is True for x in v),
           "termination": dict(collections.Counter(r["termination_reason"] for r in R)), "exception": d["header"]["cell_config"]["configuration"]["admission"]}
    with open(B / "RESULT_ring42_calm.json", "x", encoding="ascii", newline="\n") as f: f.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    say("EXAM-FINISHED", (q / "FINISHED.txt").read_text(encoding="ascii").strip(), "success %d on time %d of %d" % (out["success"], out["on_time"], len(R)))
if __name__ == "__main__": main()