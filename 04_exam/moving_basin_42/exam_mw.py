"""exam_t11.py: the whole formal exam of task 11 seed 42 in one go: files (MANIFEST), unzip the tree, dry run, then the exam.
usage: python -B exam_t11.py --check | --run      Deletes nothing."""
import hashlib, subprocess, sys, time, zipfile
from pathlib import Path
B = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def say(*a):
    t = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + " ".join(map(str, a)); print(t, flush=True)
    with open(B / "progress.txt", "a", encoding="ascii", errors="replace") as f: f.write(t + "\n")


def main():
    if sys.argv[1:] not in (["--run"], ["--check"]): sys.exit(__doc__)
    bad = [r for s, r in (x.split("  ", 1) for x in (B / "MANIFEST.txt").read_text(encoding="ascii").splitlines()) if not (B / r).is_file() or sha(B / r) != s]
    if bad: say("EXAM-STOP files %s" % bad[:5]); sys.exit(3)
    if not (B / "tree").exists(): zipfile.ZipFile(B / "tree.zip").extractall(B / "tree")
    if not (B / "tree_train").exists(): zipfile.ZipFile(B / "tree_train.zip").extractall(B / "tree_train")
    tag = "run" if sys.argv[1] == "--run" else "check_%d" % time.time()
    say("STEP", tag)
    with open(B / ("console_%s.txt" % tag), "x") as f:
        rc = subprocess.call([sys.executable, "-B", str(B / "incoming" / "run_t11exam.py"), "--dry-run" if tag != "run" else "--run"],
                             cwd=str(B / "incoming"), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    say("CHECK-OK" if rc == 0 and tag != "run" else "EXAM-END rc %d" % rc)


if __name__ == "__main__":
    main()
