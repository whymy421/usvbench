r"""WAM-V copy of the TIGHT table (referee_vnext_kext_v2.json) that anchors the 50-point line of rw_arrive (training reward).
Lead 2026-12-21 (= the owner's cell-by-cell same-proportion rule on another line):
  k(cell) = tight k(cell) x WAM-V fence(cell) / BlueBoat fence(cell), ceil 0.1, non-decreasing in dose, floor = calm,
  no data -> previous dose; then capped at the WAM-V extreme (referee_kext_wamv_v2.json) of the same cell.
python -I -B build_wamv_arrive_kext.py <tight.json> <referee_kext_wamv_v2.json> <wamv_columns_v2.csv> <out.json>
"""
import csv, hashlib, json, math, sys
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
tight_p, ext_p, csv_p, out_p = sys.argv[1:5]
tight, ext = (json.load(open(p, encoding="utf-8")) for p in (tight_p, ext_p))
cells = {(r["column"], r["dose"]): r for r in csv.DictReader(open(csv_p, encoding="utf-8-sig"))}
capped = []


def scaled(k, cell):
    r = cells[cell]
    raw = k * float(r["wamv_fence"]) / float(r["bb_fence"])
    if not math.isfinite(raw):
        return None
    if abs(raw * 10 - round(raw * 10)) < 5e-3:                # the csv fences carry 4 decimals: no value may sit on a step
        raise SystemExit("rounding is undecided at %r: %r" % (cell, raw))
    return math.ceil(raw * 10) / 10


def cap(value, limit, name):
    if value > limit:
        capped.append("%s %.1f -> %.1f" % (name, value, limit))
        return limit
    return value


calm = scaled(tight["k_extreme"]["calm"]["0"], ("calm", "0"))
k = {"calm": {"0": cap(calm, ext["k_extreme"]["calm"]["0"], "calm")}}
for col, doses in tight["k_extreme"].items():
    if col == "calm":
        continue
    prev, k[col] = calm, {}
    for d in sorted(doses, key=int):
        v = scaled(doses[d], (col, d))
        prev = prev if v is None else max(prev, v)
        k[col][d] = cap(prev, ext["k_extreme"][col][d], "%s_D%s" % (col, d))
alls = max(calm, scaled(tight["k_extreme_named_combinations"]["allsuites"], ("allsuites", "1")))
alls = cap(alls, ext["k_extreme_named_combinations"]["allsuites"], "allsuites")
note = ("WAM-V training reward only (rw_arrive 50-point line; no verdict, no clock): k = tight k x WAM-V fence / BlueBoat "
        "fence, ceil 0.1, non-decreasing in dose, floor = calm, no data = previous dose, capped at the WAM-V extreme of the "
        "same cell. Fences: wamv_columns_v2.csv sha256 %s. Builder build_wamv_arrive_kext.py sha256 %s"
        % (sha(csv_p), sha(__file__)))
table = dict(tight)
table.update({"name": "WAM-V tight table for the rw_arrive 50-point line", "vessel": "wamv", "rule": note, "source": note,
              "status": "WAM-V training reward only, lead decision 2026-12-21", "tight_parent_sha256": sha(tight_p),
              "extreme_table_sha256": sha(ext_p), "k_extreme": k, "k_extreme_named_combinations": {"allsuites": alls},
              "capped_at_the_extreme": capped})
with open(out_p, "x", encoding="utf-8", newline="\n") as fh:
    json.dump(table, fh, indent=2, ensure_ascii=True)
    fh.write("\n")
print("calm", calm, "allsuites", alls, "\ncapped:", capped, "\nsha256", sha(out_p))
