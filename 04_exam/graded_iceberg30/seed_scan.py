"""Has anyone used the exam seed on this machine? Our own folder only; reads, changes nothing; stops at its time limit.
usage: seed_scan.py <folder> <seed> <pilot name> <out.txt> [limit_s]
exit 0 = whole folder looked at, not used as a seed; 6 = used as a seed (stop); 7 = not finished (stop).
Looks at file and folder names, .cell.json, and the text of .md .txt .log .ps1 .py .sh .bat .out .err. Not looked at: the
Python environment, boat models, checkpoints, trace files, the code trees' own scripts/ and tasks/ text (the registry is there), and
this exam's own folder. A number that is not next to a seed word (for example a process id) is listed, not judged."""
import json
import os
import re
import sys
import time
from pathlib import Path
TEXT = (".md", ".txt", ".log", ".ps1", ".py", ".sh", ".bat", ".out", ".err")
SKIP = {".git", "__pycache__", "assets_v2", "assets", "checkpoints", "node_modules", "site-packages", "env", "kit", "extscache"}
BIG = 20_000_000


def scan(root, seed, pilot, limit):
    t0, used, other, big, unread, files = time.time(), [], [], [], [], 0
    number = re.compile(rb"(?<![0-9.])%d(?![0-9])" % seed)
    near = re.compile((r"(seed|种子)[^0-9\n]{0,24}(\d+[\s,，、/~-]+){0,40}%d(?![0-9])|_s%d(?![0-9])|(?<![0-9.])%d[^0-9\n]{0,12}(seed|种子)|%s(?![0-9])" % (seed, seed, seed, re.escape(pilot))).encode("utf-8"), re.I)
    for r, ds, fs in os.walk(root, onerror=lambda e: unread.append(str(e.filename))):
        ds[:] = sorted(d for d in ds if d.lower() not in SKIP and not d.endswith(".traces") and "variants_ice_fc" not in d and "iceberg30_4080" not in d)
        for name in ds + fs:
            if re.search(r"(?<!\d)%d(?!\d)" % seed, name):
                (used if re.search(r"(seed|_s)_?%d(?!\d)" % seed, name, re.I) else other).append("name: " + os.path.join(r, name))
        code = re.search(r"[\\/](scripts|tasks)([\\/]|$)", os.sep + os.path.relpath(r, root)) is not None
        for name in fs:
            if time.time() - t0 > limit:
                return used, other, big, unread, files, False
            files += 1
            p, low = os.path.join(r, name), name.lower()
            cell = low.endswith(".cell.json")
            if not cell and (code or not low.endswith(TEXT)):
                continue
            try:
                if os.path.getsize(p) > BIG:
                    big.append(p)
                    continue
                with open(p, "rb") as f:
                    b = b"".join(iter(lambda: f.read(1 << 18), b""))      # small reads: it may run beside an exam
            except OSError:
                unread.append(p)
                continue
            if b[:2] in (b"\xff\xfe", b"\xfe\xff"):    # Windows PowerShell's own text files
                b = b.decode("utf-16", "replace").encode("utf-8")
            hit = near.search(b) or (cell and number.search(b))
            if hit or number.search(b):
                m = hit or number.search(b)
                (used if hit else other).append("%s: %s" % (p, b[max(0, m.start() - 60):m.end() + 40].decode("utf-8", "replace").replace("\n", " ")))
    return used, other, big, unread, files, True


def main():
    root, seed, pilot, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    if not os.path.isdir(root):
        raise SystemExit(7)
    used, other, big, unread, files, whole = scan(root, seed, pilot, float(sys.argv[5]) if len(sys.argv) > 5 else 1800)
    with open(out, "x", encoding="utf-8") as f:
        json.dump(dict(folder=root, seed=seed, files=files, finished=whole, used_as_a_seed=used, number_seen_elsewhere=other, too_big_not_read=big, not_readable=unread), f, indent=1, ensure_ascii=False)
    print("SEED-SCAN", "USED" if used else "NOT-FINISHED" if not whole else "NOT-USED", "files", files, "used", len(used), "number elsewhere", len(other), "too big", len(big), "not readable", len(unread), flush=True)
    return 6 if used else 0 if whole else 7


if __name__ == "__main__":
    sys.exit(main())
