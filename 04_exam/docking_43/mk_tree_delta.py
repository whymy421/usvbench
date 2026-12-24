"""mk_tree_delta.py BASE_ZIP DELTA_DIR OUT_ZIP: the base archive with the files of DELTA_DIR replaced / added (same entry
attributes); the pack builder recomputes the git tree hash, so a wrong file is refused there."""
import copy, sys, zipfile
from pathlib import Path
base, delta, out = map(Path, sys.argv[1:4]); assert not out.exists()
new = {p.relative_to(delta).as_posix(): p.read_bytes() for p in delta.rglob("*") if p.is_file()}
assert all(b"\r" not in b for b in new.values())
seen = set()
with zipfile.ZipFile(base) as a, zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED) as z:
    ref = a.getinfo("tasks/path_hazard/a11_path_hazard.py")
    for i in a.infolist():
        if i.filename in new: seen.add(i.filename)
        z.writestr(i, new.get(i.filename, None) if i.filename in new else a.read(i), compress_type=i.compress_type)
    for n in sorted(set(new) - seen):
        i = copy.copy(ref); i.filename = i.orig_filename = n; z.writestr(i, new[n], compress_type=zipfile.ZIP_DEFLATED); print("added", n)
    z.comment = b""
print("replaced", sorted(seen))