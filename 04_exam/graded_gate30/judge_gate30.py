"""The verdicts of the 30 narrow-gate cells:  judge_gate30.py <list.json> <new folder>     list = {"PID_fc": {"base": certificate, "gate_273": ...}, ...}
Method and programs of the paper's tables, unchanged: truncate_cells.judge_cell (cut at the extreme-time line, then classify), loaded as
judge_variants43S.py of the docking exam loads it; only the seed it insists on is this exam's.
Two rules of 2026-12-24, fixed before the exam:
  1. a width is passable, and is compared, only when at least one of the five controllers has 60 or more successes of 64 there; else numbers only;
  2. not finished (stopped outside the gate, or out of time) and hit are two columns and two marks, never one number of failures.
Writes episodes.csv (one row per episode), table.csv, paired.csv, table.md (Chinese), figure.svg. Prints no outcome."""
import csv
import hashlib
import json
import math
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import lib_gate30 as G  # noqa: E402

SEED = 21028
T = ROOT / "judge" / "truncated_tables_20261222"
K = ROOT / "judge" / "reward_audit_20261112" / "KREFIT_20261209"
PINS = {"truncate_cells.py": "ee1b6e9cb96e07282482ddf33409e653ef817668cdcdf1f499ea1532e63e90b1",
        "sets.py": "a1e7d07db141b37ecad9679e4ed2759b02647c8f7fd27605d2f19e6bd3a30091"}
SEED_LINE = 'cert.get("seed") == 41041'
COLUMNS = ("on_time", "late", "not_finished", "hit", "other_danger", "unclear")
GROUP = {"on_time": "on_time", "late": "late", "timeout": "not_finished", "reached_after_limit": "not_finished", "collision": "hit"}
GROUP.update({c: "other_danger" for c in ("out_of_bounds", "airborne", "sinking", "capsize", "non_finite")})
PASSABLE = 60                                       # successes of 64 that at least one controller needs at a width
ONLY_NUMBERS = "只列数，不下结论"
LINE = 6                                            # fewer net episodes than this are not called a drop


def load():
    for name, want in PINS.items():
        if hashlib.sha256((T / name).read_bytes()).hexdigest() != want:
            raise SystemExit("REFUSE %s is not the pinned file" % name)
    sys.path.insert(0, str(T))
    src = (T / "truncate_cells.py").read_text(encoding="utf-8")
    if src.count(SEED_LINE) != 1:
        raise SystemExit("REFUSE the seed check was not found once")
    tc = types.ModuleType("tc")
    tc.__file__ = str(T / "truncate_cells.py")
    exec(compile(src.replace(SEED_LINE, 'cert.get("seed") == %d' % SEED), tc.__file__, "exec"), tc.__dict__)
    tc.JUDGE, tc.REF_DIR = str(K / "failmode_krefit.py"), str(K / "referee_47cbe60")
    tc.TABLES = {"blueboat": (str(ROOT / "judge" / "referee_kext_bing_v1.json"), tc.TABLES["blueboat"][1]),
                 "wamv": (str(T / "referee_kext_wamv_v2.json"), tc.TABLES["wamv"][1])}
    J = tc.load_judge()
    J[0].TREE_SCRIPTS = ROOT / "trees" / "cl" / "scripts"                 # the trace reader, usvb_trace.py 714a6b1d, the same in both trees
    return tc, J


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


def tables(rows):
    """rows = [{unit, cell, env, group, furthest_beyond_wall_line_m}] -> (counts per width and controller, paired differences to the 2.93 m cell)"""
    got, outside = {}, {}
    for r in rows:
        k = (r["unit"], r["cell"])
        got.setdefault(k, {})[r["env"]] = r["group"]
        outside[k] = outside.get(k, 0) + (r["group"] == "not_finished" and float(r["furthest_beyond_wall_line_m"]) < 0.0)
    counts, paired = [], []
    best = {cell: max(sum(x in ("on_time", "late") for x in got[(unit, cell)].values()) for unit in G.UNITS) for cell in G.WIDTHS}
    for cell, width in G.WIDTHS.items():
        for unit, label in G.UNITS.items():
            g = got[(unit, cell)]
            if set(g) != set(range(64)):
                raise SystemExit("REFUSE %s %s does not hold the 64 boats" % (unit, cell))
            n = {c: sum(x == c for x in g.values()) for c in COLUMNS}
            counts.append(dict(width_m="%.2f" % width, controller=label, episodes=64, success=n["on_time"] + n["late"], **n,
                               not_finished_never_past_the_wall=outside[(unit, cell)], width_passable=int(best[cell] >= PASSABLE)))
            if cell == "base":
                continue
            base, row = got[(unit, "base")], dict(width_m="%.2f" % width, controller=label)
            for what, good in (("success", ("on_time", "late")), ("on_time", ("on_time",))):
                lost = sum(base[e] in good and g[e] not in good for e in g)
                won = sum(g[e] in good and base[e] not in good for e in g)
                row.update({what + "_lost": lost, what + "_won": won, what + "_net_lost": lost - won, what + "_p": "%.4f" % sign_test(lost, won),
                            what + "_reading": reading(lost, won) if min(best[cell], best["base"]) >= PASSABLE else ONLY_NUMBERS})
            paired.append(row)
    return counts, paired


def markdown(counts, paired):
    out = ["# 窄门 30 格成绩", "", "每格 64 局。成功 = 准时 + 迟到。",
           "“没做完”是停在门外或时间用完，没有撞；“撞”是碰到墙或障碍。两样分开数，不合成一个失败数。",
           "“其中没过墙线”是没做完的局里，船中心从头到尾没越过墙那条线的。“看不清”是证据不全的局。", "",
           "| 门宽 | 控制器 | 成功 | 准时 | 迟到 | 没做完 | 其中没过墙线 | 撞 | 其他危险 | 看不清 |", "|---|---|---|---|---|---|---|---|---|---|"]
    out += ["| %s 米 | %s | %d | %d | %d | %d | %d | %d | %d | %d |" % (r["width_m"], r["controller"], r["success"], r["on_time"], r["late"], r["not_finished"],
            r["not_finished_never_past_the_wall"], r["hit"], r["other_danger"], r["unclear"]) for r in counts]
    out += ["", "## 哪些门宽算过得去", "", "规矩：五个控制器里至少有一个成功 60 局以上，这个门宽才算过得去，才拿来比。否则只列数，不下结论。", ""]
    out += ["- %s 米：%s" % (w, "过得去" if ok else "没人到 60，" + ONLY_NUMBERS) for w, ok in dict.fromkeys((r["width_m"], r["width_passable"]) for r in counts)]
    out += ["", "## 和同一控制器 2.93 米那格逐局比", "",
            "丢 = 2.93 米时行、现在不行；赚 = 反过来。净丢不到 6 局一律不叫掉。p 是精确符号检验，没做多次比较的校正。", "",
            "| 门宽 | 控制器 | 成功：丢 / 赚 / 净丢 | p | 读法 | 准时：丢 / 赚 / 净丢 | p | 读法 |", "|---|---|---|---|---|---|---|---|"]
    out += ["| %s 米 | %s | %d / %d / %d | %s | %s | %d / %d / %d | %s | %s |" % ((r["width_m"], r["controller"]) + tuple(
        r[w + k] for w in ("success", "on_time") for k in ("_lost", "_won", "_net_lost", "_p", "_reading"))) for r in paired]
    return "\n".join(out) + "\n"


def figure(counts):
    """figure.svg, plain text: one panel per controller; success, not finished, hit and other danger each with its own mark and colour."""
    marks = (("success", "成功", "#1b7837", "circle"), ("not_finished", "没做完（停在门外或超时）", "#2166ac", "square"), ("hit", "撞", "#b2182b", "cross"),
             ("other_danger", "其他危险", "#7f3b08", "triangle"))
    widths, w, h, left, top = [("%.2f" % x) for x in G.WIDTHS.values()], 190, 200, 50, 60

    def mark(kind, x, y, colour):
        if kind == "circle":
            return '<circle cx="%.1f" cy="%.1f" r="4" fill="%s"/>' % (x, y, colour)
        if kind == "square":
            return '<rect x="%.1f" y="%.1f" width="8" height="8" fill="none" stroke="%s" stroke-width="2"/>' % (x - 4, y - 4, colour)
        if kind == "cross":
            return '<path d="M%.1f %.1fl8 8m0 -8l-8 8" stroke="%s" stroke-width="2" fill="none"/>' % (x - 4, y - 4, colour)
        return '<path d="M%.1f %.1fl5 9h-10z" fill="none" stroke="%s" stroke-width="2"/>' % (x, y - 5, colour)

    s = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="Microsoft YaHei, sans-serif" font-size="11">' % (left + 5 * (w + 20), top + h + 60),
         '<rect width="100%" height="100%" fill="white"/>']
    for i, (_, text, colour, kind) in enumerate(marks):
        s += [mark(kind, left + 10 + 190 * i, 16, colour), '<text x="%d" y="20">%s</text>' % (left + 22 + 190 * i, text)]
    for i, label in enumerate(G.UNITS.values()):
        x0, mine = left + i * (w + 20), {r["width_m"]: r for r in counts if r["controller"] == label}
        px = lambda j: x0 + 18 + j * (w - 36) / 5.0  # noqa: E731
        py = lambda n: top + h - n * h / 64.0  # noqa: E731
        s += ['<rect x="%.1f" y="%d" width="30" height="%d" fill="#dddddd"/>' % (px(j) - 15, top, h) for j, x in enumerate(widths) if not mine[x]["width_passable"]]
        s += ['<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="#888"/><text x="%d" y="%d" font-weight="bold">%s</text>' % (x0, top, w, h, x0, top - 8, label)]
        s += ['<text x="%.1f" y="%d" text-anchor="middle">%s</text>' % (px(j), top + h + 15, x) for j, x in enumerate(widths)]
        if i == 0:
            s += ['<text x="%d" y="%.1f" text-anchor="end">%d</text>' % (x0 - 5, py(n) + 4, n) for n in (0, 16, 32, 48, 60, 64)]
        for key, _, colour, kind in marks:
            points = [(px(j), py(mine[x][key])) for j, x in enumerate(widths)]
            s.append('<polyline points="%s" fill="none" stroke="%s"/>' % (" ".join("%.1f,%.1f" % p for p in points), colour))
            s += [mark(kind, x, y, colour) for x, y in points]
    s.append('<text x="%d" y="%d">横轴：门宽（米）。纵轴：64 局里几局。灰底：没有一个控制器成功到 60 局，只列数，不下结论。</text></svg>' % (left, top + h + 42))
    return "\n".join(s) + "\n"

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
    want = json.loads(V.EXPECTED.read_text(encoding="ascii"))[str(SEED)][G.TASK]["full"]
    rows = []
    for name in G.UNITS:
        u = G.unit(V, name, False)
        for cell, width in G.WIDTHS.items():
            f = certs[name][cell]
            r = tc.judge_cell(dict(vessel="blueboat", task=G.TASK, method=u.controller, seed=getattr(u, "training_seed", ""), model=name, cond="calm",
                                   cert=f, note=""), J)
            if any(x["status"] != "counted" for x in r["rows"]):
                raise SystemExit("REFUSE an episode of %s %s is not counted" % (name, cell))
            path = V.tracks(u, f)                                         # whole recorded episode; description only, no verdict uses it
            for x in r["rows"]:
                q, (gx, gy) = path[x["env"]]["xyw"], want[x["env"]]["gate"]
                rows.append(dict(unit=name, cell=cell, width_m="%.2f" % width, group=GROUP.get(x["class"], "unclear"), **x,
                                 end_to_gate_middle_m="%.3f" % math.hypot(q[-1][0] - gx, q[-1][1] - gy),
                                 closest_to_gate_middle_m="%.3f" % min(math.hypot(a - gx, b - gy) for a, b, _ in q),
                                 furthest_beyond_wall_line_m="%.3f" % (max(a for a, _, _ in q) - gx)))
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
