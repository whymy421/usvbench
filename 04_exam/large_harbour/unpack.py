r"""Lays out the WAM-V harbour pack from one zip file.  Standard library only, one file after the other, nothing overwritten.
python -I -B unpack.py <payload.zip> <its sha256> <the pack's folder>        (= unpack_4080.py of the small boat's harbour pack)
In the zip: SEND_LIST.tsv (name, size, sha256 of every file) and each different content once, as store/<sha256>.
A file that is there already with the right content is left alone; with another content everything stops before the first write."""
import hashlib
import os
import sys
import zipfile
from pathlib import Path


def sha_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    payload, want, dest = Path(sys.argv[1]), sys.argv[2].lower(), Path(sys.argv[3])
    if sha_of(payload) != want:
        raise SystemExit("REFUSE the zip is not the one that was sent: %s" % sha_of(payload))
    with zipfile.ZipFile(payload) as z:
        rows = [x.split("\t") for x in z.read("SEND_LIST.tsv").decode("utf-8").splitlines()]
        there, todo = set(z.namelist()), {}
        for rel, size, sha in rows:
            p = dest / rel
            if ".." in Path(rel).parts or Path(rel).is_absolute() or "store/" + sha not in there:
                raise SystemExit("REFUSE bad line in SEND_LIST.tsv: %s" % rel)
            if not p.exists():
                todo.setdefault(sha, []).append((p, int(size)))
            elif sha_of(p) != sha:
                raise SystemExit("REFUSE %s is there with another content; nothing written" % p)
        print("LIST %d files, %d to write" % (len(rows), sum(map(len, todo.values()))), flush=True)
        for sha, places in todo.items():
            data = z.read("store/" + sha)
            if hashlib.sha256(data).hexdigest() != sha:
                raise SystemExit("REFUSE damaged content %s" % sha)
            for p, size in places:
                if len(data) != size:
                    raise SystemExit("REFUSE size of %s" % p)
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "xb") as f:
                    f.write(data)
    total = 0
    for rel, size, sha in rows:                                           # read back
        p = dest / rel
        if os.path.getsize(p) != int(size) or sha_of(p) != sha:
            raise SystemExit("REFUSE %s is not what was sent" % p)
        total += int(size)
    print("UNPACKED OK %d files %d bytes in %s" % (len(rows), total, dest), flush=True)


if __name__ == "__main__":
    main()
