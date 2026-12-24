"""The verdicts of the 30 iceberg cells:  judge_ice30.py <list.json> <new folder>     list = {"PID_ice": {"base": certificate, "ice_800": ...}, ...}
Method and programs of the paper's tables, unchanged: truncate_cells.judge_cell (cut at the extreme-time line of the paper's table 2397dd92, then
classify), loaded as judge_gate30.py loads it; only the seed it insists on is this exam's.
Fixed before the exam:
  1. a gap is compared only when at least one of the five controllers has 60 or more successes of 64 there; else numbers only (the rule of the
     narrow gate, confirmed for iceberg by the controller on 2026-12-24); a third rule, about going round, is in mostly_around;
  2. on time, late, stopped without contact, reached only after the last line, and hit are separate columns and marks, never one number.
Description only, no verdict uses it: which way the boat went past the bergs, and whether a boat that did not arrive lay still at the end.
Writes episodes.csv (one row per episode), table.csv, paired.csv, table.md (Chinese), figure.svg. Prints no outcome."""
import csv
import hashlib
import json
import math
import statistics
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import lib_ice30 as G  # noqa: E402

SEED = 21026
T = ROOT / "judge" / "truncated_tables_20261222"
K = ROOT / "judge" / "reward_audit_20261112" / "KREFIT_20261209"
PINS = {"truncate_cells.py": "ee1b6e9cb96e07282482ddf33409e653ef817668cdcdf1f499ea1532e63e90b1",
        "sets.py": "a1e7d07db141b37ecad9679e4ed2759b02647c8f7fd27605d2f19e6bd3a30091"}
SEED_LINE = 'cert.get("seed") == 41041'
COLUMNS = ("on_time", "late", "stopped", "after_limit", "hit", "other_danger", "unclear")
GROUP = {"on_time": "on_time", "late": "late", "timeout": "stopped", "reached_after_limit": "after_limit", "collision": "hit"}
GROUP.update({c: "other_danger" for c in ("out_of_bounds", "airborne", "sinking", "capsize", "non_finite")})
GOOD = ("on_time", "late")
WAYS = ("left_gap", "right_gap", "left_around", "right_around", "not_past")
PASSABLE = 60                                       # successes of 64 that at least one controller needs at a gap
ONLY_NUMBERS = "只列数，不下结论"
LINE = 6                                            # fewer net episodes than this are not called a drop
STILL_S, STILL_M, HZ = 5, 0.5, 60                   # lay still = less than 0.5 m from the last place during the last 5 s before the end or the last line


def load(seed=SEED, reader=None):
    for name, want in PINS.items():
        if hashlib.sha256((T / name).read_bytes()).hexdigest() != want:
            raise SystemExit("REFUSE %s is not the pinned file" % name)
    sys.path.insert(0, str(T))
    src = (T / "truncate_cells.py").read_text(encoding="utf-8")
    if src.count(SEED_LINE) != 1:
        raise SystemExit("REFUSE the seed check was not found once")
    tc = types.ModuleType("tc")
    tc.__file__ = str(T / "truncate_cells.py")
    exec(compile(src.replace(SEED_LINE, 'cert.get("seed") == %d' % seed), tc.__file__, "exec"), tc.__dict__)
    tc.JUDGE, tc.REF_DIR = str(K / "failmode_krefit.py"), str(K / "referee_47cbe60")
    tc.TABLES = {"blueboat": (str(ROOT / "judge" / "referee_kext_bing_v1.json"), tc.TABLES["blueboat"][1]),
                 "wamv": (str(T / "referee_kext_wamv_v2.json"), tc.TABLES["wamv"][1])}
    J = tc.load_judge()
    J[0].TREE_SCRIPTS = Path(reader) if reader else ROOT / "trees" / "cl" / "scripts"       # the trace reader, usvb_trace.py 714a6b1d, the same in both trees
    return tc, J


def one_cell(tc, J, controller, seed, model, cert):
    """the paper's judge on one calm iceberg certificate of the small boat"""
    return tc.judge_cell(dict(vessel="blueboat", task=G.TASK, method=controller, seed=seed, model=model, cond="calm", cert=str(cert), note=""), J)["rows"]


def sign_test(lost, won):
    """Exact two-sided sign test on the episodes that changed."""
    n = lost + won
    return 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(lost, won) + 1)) / 2.0 ** n)


def reading(lost, won):
    """The words fixed before the exam."""
    net, p = lost - won, sign_test(lost, won)
    if abs(net) < LINE:
        return "没看出掉" if net >= 0 else "没看出变化"
    return "说不准" if p >= 0.05 else "掉了" if net > 0 else "反而多了"


def middle(values):
    return "%.2f" % statistics.median(values) if values else ""


def tables(rows):
    """rows = [{unit, cell, env, group, way, lay_still, finish_s, standard_s, limit_s}] -> (counts per gap and controller, paired differences to the original)"""
    got = {}
    for r in rows:
        boats = got.setdefault((r["unit"], r["cell"]), {})
        if r["env"] in boats:
            raise SystemExit("REFUSE boat %s twice in %s %s" % (r["env"], r["unit"], r["cell"]))
        boats[r["env"]] = r
    counts, paired = [], []
    for cell in G.GAPS:
        for unit in G.UNITS:
            if set(got.get((unit, cell), {})) != set(range(64)):
                raise SystemExit("REFUSE %s %s does not hold the 64 boats" % (unit, cell))
    best = {cell: max(sum(x["group"] in GOOD for x in got[(unit, cell)].values()) for unit in G.UNITS) for cell in G.GAPS}
    for cell, label in G.LABELS.items():
        for unit, controller in G.UNITS.items():
            g = list(got[(unit, cell)].values())
            n, good = {c: sum(x["group"] == c for x in g) for c in COLUMNS}, [x for x in g if x["group"] in GOOD]
            counts.append(dict(
                gap_m=label, controller=controller, episodes=64, success=n["on_time"] + n["late"], **n, stopped_lay_still=sum(x["group"] == "stopped" and int(x["lay_still"]) for x in g),
                **{w: sum(x["way"] == w for x in g) for w in WAYS}, success_through_a_gap=sum(x["way"].endswith("_gap") for x in good),
                median_finish_s=middle([float(x["finish_s"]) for x in good]), median_on_time_line_s=middle([float(x["standard_s"]) for x in g]),
                median_last_line_s=middle([float(x["limit_s"]) for x in g]), median_room_to_on_time_line_s=middle([float(x["standard_s"]) - float(x["finish_s"]) for x in good]),
                gap_compared=int(best[cell] >= PASSABLE)))
            if cell == "base":
                continue
            base, now, row = got[(unit, "base")], got[(unit, cell)], dict(gap_m=label, controller=controller)
            for what, fine in (("success", GOOD), ("on_time", ("on_time",))):
                lost = sum(base[e]["group"] in fine and now[e]["group"] not in fine for e in base)
                won = sum(now[e]["group"] in fine and base[e]["group"] not in fine for e in base)
                row.update({what + "_lost": lost, what + "_won": won, what + "_net_lost": lost - won, what + "_p": "%.4f" % sign_test(lost, won),
                            what + "_reading": reading(lost, won) if min(best[cell], best["base"]) >= PASSABLE else ONLY_NUMBERS})
            paired.append(row)
    return counts, paired


def mostly_around(r):
    """More than half of the successes went round the outside: such a cell must not be called able to pass the narrow gap (fixed before the exam)."""
    return 2 * r["success_through_a_gap"] < r["success"]


def markdown(counts, paired):
    out = ["# 冰山 30 格成绩", "", "每格 64 局。成功 = 准时 + 晚到。",
           "“安全停下”是到最晚线还没到终点，也没撞；“超时才到”是过了最晚线才到。这两样和“撞”分开数，不合成一个失败数。",
           "“其中停着不动”是最后 5 秒挪动不到 0.5 米的局。“看不清”是证据不全的局。", "",
           "| 最窄处 | 控制器 | 成功 | 准时 | 晚到 | 安全停下 | 其中停着不动 | 超时才到 | 撞 | 其他危险 | 看不清 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    out += ["| %s 米 | %s | %s |" % (r["gap_m"], r["controller"], " | ".join(str(r[k]) for k in (
        "success", "on_time", "late", "stopped", "stopped_lay_still", "after_limit", "hit", "other_danger", "unclear"))) for r in counts]
    out += ["", "## 离准时线还有多少", "", "都是中位数，只算成功的局。每局的线照原题，六档一样。差是正数表示来得及。", "",
            "| 最窄处 | 控制器 | 用时（秒） | 准时线（秒） | 最晚线（秒） | 离准时线（秒） |", "|---|---|---|---|---|---|"]
    out += ["| %s 米 | %s | %s | %s | %s | %s |" % (r["gap_m"], r["controller"], r["median_finish_s"] or "没有", r["median_on_time_line_s"], r["median_last_line_s"],
            r["median_room_to_on_time_line_s"] or "没有") for r in counts]
    out += ["", "## 从哪边走的", "", "“钻”是从中间冰山和一座边上冰山之间过，“绕”是从边上冰山外侧过。按终点方向分左右。绕过去也算成功，但不说明它会钻。", "",
            "| 最窄处 | 控制器 | 钻左 | 钻右 | 绕左 | 绕右 | 没过去 | 成功里钻的 |", "|---|---|---|---|---|---|---|---|"]
    out += ["| %s 米 | %s | %s | %d / %d |" % (r["gap_m"], r["controller"], " | ".join(str(r[w]) for w in WAYS), r["success_through_a_gap"], r["success"]) for r in counts]
    out += ["", "成功的局里过半是绕过去的，不能说成“会钻窄口”（考前写死）：", ""]
    out += ["- %s 米，%s：成功 %d 局，绕过去 %d 局" % (r["gap_m"], r["controller"], r["success"], r["success"] - r["success_through_a_gap"])
            for r in counts if mostly_around(r)] or ["- 没有这样的格"]
    out += ["", "## 哪几档拿来比", "", "规矩：五个控制器里至少有一个成功 60 局以上，这一档才拿来比。否则只列数，不下结论。", ""]
    out += ["- %s 米：%s" % (w, "可以比" if ok else "没人到 60，" + ONLY_NUMBERS) for w, ok in dict.fromkeys((r["gap_m"], r["gap_compared"]) for r in counts)]
    out += ["", "## 和同一控制器原题那格逐局比", "",
            "丢 = 原题行、现在不行；赚 = 反过来。净丢不到 6 局一律不叫掉。p 是精确符号检验，没做多次比较的校正。先看成功，再看准时。", "",
            "| 最窄处 | 控制器 | 成功：丢 / 赚 / 净丢 | p | 读法 | 准时：丢 / 赚 / 净丢 | p | 读法 |", "|---|---|---|---|---|---|---|---|"]
    out += ["| %s 米 | %s | %d / %d / %d | %s | %s | %d / %d / %d | %s | %s |" % ((r["gap_m"], r["controller"]) + tuple(
        r[w + k] for w in ("success", "on_time") for k in ("_lost", "_won", "_net_lost", "_p", "_reading"))) for r in paired]
    return "\n".join(out) + "\n"


def figure(counts):
    """figure.svg, plain text: one panel per controller; every column of the table its own mark and colour."""
    marks = (("on_time", "准时", "#1b7837", "circle"), ("late", "晚到", "#d9a400", "ring"), ("stopped", "安全停下", "#2166ac", "square"), ("after_limit", "超时才到", "#762a83", "diamond"),
             ("hit", "撞", "#b2182b", "cross"), ("other_danger", "其他危险", "#7f3b08", "triangle"))
    gaps, w, h, left, top = list(G.LABELS.values()), 190, 200, 50, 60

    def mark(kind, x, y, colour):
        if kind in ("circle", "ring"):
            return '<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="%s" stroke-width="2"/>' % (x, y, colour if kind == "circle" else "none", colour)
        if kind == "square":
            return '<rect x="%.1f" y="%.1f" width="8" height="8" fill="none" stroke="%s" stroke-width="2"/>' % (x - 4, y - 4, colour)
        path = {"cross": "M%.1f %.1fl8 8m0 -8l-8 8" % (x - 4, y - 4), "diamond": "M%.1f %.1fl5 5l-5 5l-5 -5z" % (x, y - 5), "triangle": "M%.1f %.1fl5 9h-10z" % (x, y - 5)}[kind]
        return '<path d="%s" fill="none" stroke="%s" stroke-width="2"/>' % (path, colour)

    s = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="Microsoft YaHei, sans-serif" font-size="11">' % (left + 5 * (w + 20), top + h + 60),
         '<rect width="100%" height="100%" fill="white"/>']
    for i, (_, text, colour, kind) in enumerate(marks):
        s += [mark(kind, left + 10 + 120 * i, 16, colour), '<text x="%d" y="20">%s</text>' % (left + 22 + 120 * i, text)]
    for i, label in enumerate(G.UNITS.values()):
        x0, mine = left + i * (w + 20), {r["gap_m"]: r for r in counts if r["controller"] == label}
        px = lambda j: x0 + 18 + j * (w - 36) / 5.0  # noqa: E731
        py = lambda n: top + h - n * h / 64.0  # noqa: E731
        s += ['<rect x="%.1f" y="%d" width="30" height="%d" fill="#dddddd"/>' % (px(j) - 15, top, h) for j, x in enumerate(gaps) if not mine[x]["gap_compared"]]
        s += ['<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="#888"/><text x="%d" y="%d" font-weight="bold">%s</text>' % (x0, top, w, h, x0, top - 8, label)]
        s += ['<text x="%.1f" y="%d" text-anchor="middle">%s</text>' % (px(j), top + h + 15, x) for j, x in enumerate(gaps)]
        if i == 0:
            s += ['<text x="%d" y="%.1f" text-anchor="end">%d</text>' % (x0 - 5, py(n) + 4, n) for n in (0, 16, 32, 48, 60, 64)]
        for key, _, colour, kind in marks:
            points = [(px(j), py(mine[x][key])) for j, x in enumerate(gaps)]
            s.append('<polyline points="%s" fill="none" stroke="%s"/>' % (" ".join("%.1f,%.1f" % p for p in points), colour))
            s += [mark(kind, x, y, colour) for x, y in points]
    s.append('<text x="%d" y="%d">横轴：两座冰山之间最窄处（米），8-12 是原题。纵轴：64 局里几局。灰底：没有一个控制器成功到 60 局，只列数，不下结论。</text></svg>' % (left, top + h + 42))
    return "\n".join(s) + "\n"


def lay_still(points):
    """1 when the boat stayed within STILL_M of its last place during the last STILL_S seconds"""
    tail = points[-(STILL_S * HZ + 1):]
    return int(len(tail) == STILL_S * HZ + 1 and max(math.hypot(p[0] - tail[-1][0], p[1] - tail[-1][1]) for p in tail) < STILL_M)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(listing, out):
    certs = json.loads(Path(listing).read_text(encoding="utf-8"))
    out = Path(out)
    tc, J = load()
    V = G.variants()
    rows = []
    for name in G.UNITS:
        u = G.unit(V, name, False)
        for cell, label in G.LABELS.items():
            f = certs[name][cell]
            judged = one_cell(tc, J, u.controller, getattr(u, "training_seed", ""), name, f)
            if any(x["status"] != "counted" for x in judged):
                raise SystemExit("REFUSE an episode of %s %s is not counted" % (name, cell))
            path = V.tracks(u, f)
            for x in judged:
                t = path[x["env"]]
                inside = t["xyw"][:int(math.floor(float(x["limit_s"]) * HZ + 1e-9)) + 1]         # cut where the judge cuts
                rows.append(dict(unit=name, cell=cell, gap_m=label, group=GROUP.get(x["class"], "unclear"), **x, way=G.way(inside, t["disks"]), lay_still=lay_still(inside)))
        print("JUDGED", name, flush=True)
    counts, paired = tables(rows)
    write_csv(out / "episodes.csv", rows)
    write_csv(out / "table.csv", counts)
    write_csv(out / "paired.csv", paired)
    with open(out / "table.md", "x", encoding="utf-8", newline="\n") as f:
        f.write(markdown(counts, paired))
    with open(out / "figure.svg", "x", encoding="utf-8", newline="\n") as f:
        f.write(figure(counts))
    print("WRITTEN", len(rows), "episodes", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
