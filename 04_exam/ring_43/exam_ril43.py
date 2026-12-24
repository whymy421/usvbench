"""exam_ril43.py (RUN20261216-07): the whole formal ring exam of RIL-BB-43M2 p080 in one go: files, dry run, gate (seed 11001), ledger, 48 cells (seed 41041).
usage: python -B exam_ril43.py --run | --check   Every step must pass or it stops. Deletes nothing."""
import hashlib, os, subprocess, sys, time, zipfile
from pathlib import Path
B = Path(__file__).resolve().parent; I = B / "incoming"; CODE = "RIL43M2"; RUN = "RIL-BB-43M2"; CK = "4fbe70e5b9425436cd1085f958f13bd9b78a53046bec3558e173ab421265ca48"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def say(*a):
    t = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + " ".join(map(str, a)); print(t, flush=True)
    with open(B / "progress.txt", "a", encoding="ascii", errors="replace") as f: f.write(t + "\n")
def die(t): say("EXAM-STOP", t); sys.exit(3)
def go(what, args):
    say("STEP", what)
    with open(B / ("console_%s.txt" % what), "x") as f: rc = subprocess.call([sys.executable, "-B"] + [str(a) for a in args], cwd=str(I), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if rc: die("%s rc %d, see console_%s.txt" % (what, rc, what))
def main():
    run = sys.argv[1:] == ["--run"]
    if not run and sys.argv[1:] != ["--check"]: sys.exit(__doc__)
    if run and (not (B / "SIGNED.txt").is_file() or not (B / "SIGNED.txt").read_text(encoding="ascii").startswith("RUN20261216-07 SIGNED")): die("not signed")
    bad = [r for s, r in (x.split("  ", 1) for x in (B / "MANIFEST.txt").read_text(encoding="ascii").splitlines()) if not (B / r).is_file() or sha(B / r) != s]
    if bad: die("files %s" % bad[:5])
    if not (B / "tree").exists(): zipfile.ZipFile(B / "tree.zip").extractall(B / "tree")
    tag = "" if run else "_check_%d" % time.time()
    P = I / "run_hzexam_m2.py"; go("dry" + tag, [P, "--dry-run", CODE])
    if not run: say("CHECK-OK"); return
    try: os.close(os.open(str(B / "exam.lock"), os.O_CREAT | os.O_EXCL))
    except FileExistsError: die("exam.lock exists: started before")
    go("gates", [P, "--gates", CODE])
    q = B / ("q_" + CODE); L = q / "gate_ledger.json"
    go("ledger", [I / "a11_gate_ledger.py", "build", "--tree", B / "tree", "--gate-certificate", q / "gate" / "gate.json", "--training-run", B / "runs" / RUN, "--task", "journal:ring",
                  "--vessel", "blueboat", "--training-seed", 43, "--expect-checkpoint-sha256", CK, "--out", L])
    W = B / "PARITY-WAIVED_RI42n.txt"
    W.write_bytes((time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " PARITY-WAIVED RI42n RUN20261212-05-WAIVER\n").encode())
    a = ["%s=%s" % (CODE, sha(L)), "--parity", "RI42n=" + sha(W)]
    go("cellsdry", [P, "--cells-dry"] + a); go("cells", [P, "--cells"] + a)
    say("EXAM-FINISHED", (q / "FINISHED.txt").read_text(encoding="ascii").strip())
if __name__ == "__main__": main()