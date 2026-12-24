"""Outside-the-wall grid scan of the docking 'how close to done' F (run-sheet line proposed in 03_FABLE section 7.1).

The REAL reward code of this tree (tasks/docking/a11_docking.A11Docking.progress_now -> a11_dock_r1.DockR1.potential)
on the CPU harness of tests_journal/test_dock_r1_20261203.py (stubbed Isaac Lab, REAL DockingEnv journal branch, REAL
scenario / berth / referee oracle). No simulation of motion: the boat is PLACED, one call of progress_now per batch.

Grid: berth frame x in [x0, x1], y in [-y1, y1] every `step` m; at each point `yaws` bow directions (relative to the
berth heading) x `speeds` (m/s along the bow). Points whose hull overlaps a wall disc are skipped (unreachable without a
contact = a crash). Memory states, all combinations:
  G   = the referee's legal-entry latch (oracle.entered) 0 / 1
  seg = the route segment latch of progress_now (297f512: 1 -> 2, sticky; 2 is reachable WITHOUT a legal entry by
        passing behind the back wall on the axis). A tree without a segment latch ignores it (the attribute is absent).
For each point the call may itself latch (exactly what arriving there would do); the reported seg is the one after
the call. H and the heading-hold pay need the referee's hold (entered AND contained), 0 here (dwell 0): not scanned.

Report: per (G, seg) and region (interior / mouth corridor / behind the back wall / beside a side wall / elsewhere)
the max F (= A+B+C+D+E) and its argmax; the reference F at the alignment point (bow on the heading, stopped, G 0);
the acceptance line 'max F with G = 0 outside the interior <= F at the alignment point'.

usage (CPU, 1 thread; set SCAN_TREE=<tree root> to scan another tree, e.g. 297f512):
  python -B tasks/docking/tools_dock42r1/scan_outside_wall.py OUT_DIR [--step 0.25] [--rows 256]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SCAN_TREE") or HERE.parents[2]).resolve()     # SCAN_TREE: run on another tree's code
DOCK = ROOT / "tasks" / "docking"
for p in (ROOT, DOCK, DOCK / "tests_journal", ROOT / "scripts"):
    sys.path.insert(0, str(p))
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import test_dock_r1_20261203 as T  # noqa: E402  (installs the stubs; R1_ATTRS, env_with)

PARTS = "ABCDE"
REGIONS = ("interior", "mouth_corridor", "behind_back", "beside_side", "elsewhere")


def build(rows, params=None):
    attrs = dict(T.R1_ATTRS)
    if params:
        attrs["dock_r1_params"] = params
    env = T.env_with(attrs, rows)
    T.H.Script(env, [T.H.plan_stay() for _ in range(rows)], T.TD.info)
    env.reset()
    env.step(torch.zeros(rows, 2))
    a = env._a11
    if a is None or a.r1 is None:
        raise SystemExit("this tree's env has no 42r1 reward with R1_ATTRS")
    # every row = row 0's berth and route (the pool's rows have their own scenarios)
    for name in ("berth_centre", "berth_heading", "berth_opening", "berth_half_width", "waypoints", "route_total",
                 "price"):
        t = getattr(a, name)
        t[:] = t[0].clone()
    a.r1.full_total[:] = a.r1.full_total[0].clone()
    o = env._jd_oracle
    for name in ("cx", "cy", "heading", "opening", "back", "half_width", "pos_tol", "head_tol", "speed_tol", "hold_s"):
        t = getattr(o, name, None)
        if t is not None:
            t[:] = t[0].clone()
    return env, a, o


def geometry(env, a, o):
    sc = env._jd_scenarios[0]
    b = sc.berth
    h = float(a.berth_heading[0])
    c = [float(v) for v in a.berth_centre[0]]
    walls = np.array([[float(v) for v in w] for w in sc.wall_centers], dtype=float)      # env-local
    radii = np.array([float(r) for r in sc.wall_radii], dtype=float)
    hull = a.vertices.detach().cpu().double().numpy()[:, :2]
    route = a.waypoints[0].detach().cpu().double().numpy()
    return {"heading": h, "centre": c, "opening": float(b["opening_x_m"]), "back": float(b["back_x_m"]),
            "half_width": float(b["half_width_m"]), "walls": walls, "radii": radii, "hull": hull, "route": route,
            "route_total": float(a.route_total[0]), "L_mouth": float(a.r1.full_total_mouth()[0])}


def to_world(g, xl, yl):
    c, s = math.cos(g["heading"]), math.sin(g["heading"])
    return g["centre"][0] + c * xl - s * yl, g["centre"][1] + s * xl + c * yl


def hull_hits_wall(g, x, y, yaw):
    """True if the hull polygon at (x, y, yaw) (env-local) overlaps any wall disc."""
    c, s = math.cos(yaw), math.sin(yaw)
    poly = np.stack((x + c * g["hull"][:, 0] - s * g["hull"][:, 1], y + s * g["hull"][:, 0] + c * g["hull"][:, 1]), 1)
    a, b = poly, np.roll(poly, -1, axis=0)
    w = g["walls"][:, None, :]
    ab = (b - a)[None]
    t = np.clip(((w - a[None]) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
    near = a[None] + t[..., None] * ab
    d = np.linalg.norm(w - near, axis=-1).min(1)
    # centre inside the polygon (convex hull, counter-clockwise or not): all cross products of one sign
    cr = (ab[..., 0] * (w[..., 1] - a[None, :, 1]) - ab[..., 1] * (w[..., 0] - a[None, :, 0]))
    inside = (cr >= 0).all(1) | (cr <= 0).all(1)
    return bool(((d <= g["radii"]) | inside).any())


def region(g, xl, yl):
    hw = g["half_width"]
    if g["opening"] <= xl <= g["back"] and abs(yl) <= hw:
        return "interior"
    if xl < g["opening"] and abs(yl) <= hw:
        return "mouth_corridor"
    if xl > g["back"] and abs(yl) <= hw + 1.0:
        return "behind_back"
    if g["opening"] <= xl <= g["back"] + 1.0 and abs(yl) > hw:
        return "beside_side"
    return "elsewhere"


def evaluate(env, a, o, poses, G, seg):
    """poses: list of (x, y, yaw, speed) env-local; returns per pose (parts dict, segment after the call)."""
    n = int(env.num_envs)
    out = []
    data = env.robot.data
    origins = env.scene.env_origins
    has_seg = hasattr(a, "segment")
    for k0 in range(0, len(poses), n):
        chunk = poses[k0:k0 + n]
        pose = data.root_link_pose_w.clone()
        vel = data.root_com_vel_w.clone()
        for i in range(n):
            x, y, yaw, v = chunk[i] if i < len(chunk) else chunk[-1]
            pose[i, 0] = float(origins[i, 0]) + x
            pose[i, 1] = float(origins[i, 1]) + y
            pose[i, 3] = math.cos(0.5 * yaw)
            pose[i, 4:6] = 0.0
            pose[i, 6] = math.sin(0.5 * yaw)
            vel[i] = torch.tensor([v * math.cos(yaw), v * math.sin(yaw), 0.0, 0.0, 0.0, 0.0], dtype=vel.dtype)
        data.root_link_pose_w = pose
        data.root_com_vel_w = vel
        r1 = a.r1
        com = a._com()
        r1.fresh[:] = False
        r1.prev_lx = a._berth_local_x(com).clone()          # no mouth crossing on this call
        r1.prev_ly = a._berth_local_y(com).clone()
        r1.lat_frozen[:] = math.nan
        o.entered[:] = bool(G)
        o.dwell_s[:] = 0.0
        if has_seg:
            a.segment[:] = int(seg)
        a.progress_now()
        parts = {p: r1.parts[p].detach().cpu().double().numpy() for p in PARTS}
        segs = a.segment.detach().cpu().numpy() if has_seg else np.zeros(n)
        for i in range(len(chunk)):
            out.append(({p: float(parts[p][i]) for p in PARTS}, int(segs[i])))
    return out


def plot_maps(out, maps, g, ref_F):
    """F plane maps: per state the max over bow directions and speeds; walls, mouth line, alignment point drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
    keys = sorted(maps)
    fig, axs = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 4.2), dpi=110, squeeze=False)
    c, s = math.cos(-g["heading"]), math.sin(-g["heading"])
    wl = [((wx - g["centre"][0]) * c - (wy - g["centre"][1]) * s, (wx - g["centre"][0]) * s + (wy - g["centre"][1]) * c)
          for wx, wy in g["walls"]]
    for ax, k in zip(axs[0], keys):
        pts = maps[k]
        xs = sorted({p[0] for p in pts})
        ys = sorted({p[1] for p in pts})
        Z = np.full((len(ys), len(xs)), np.nan)
        xi = {v: i for i, v in enumerate(xs)}
        yi = {v: i for i, v in enumerate(ys)}
        for (x, y), v in pts.items():
            Z[yi[y], xi[x]] = v
        im = ax.imshow(Z, origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]), vmin=0, vmax=50, cmap="viridis",
                       aspect="equal")
        for (x, y), r in zip(wl, g["radii"]):
            ax.add_patch(plt.Circle((x, y), r, color="white", lw=0))
        ax.plot([g["opening"]] * 2, [-g["half_width"], g["half_width"]], "m--", lw=1)
        ax.plot(g["opening"] - 2.0, 0.0, "rD", ms=4)
        ax.set_title("%s：F 最大值（各船头 / 速度）" % k, fontsize=9)
        ax.set_xlabel("泊位 x (m)")
        ax.set_ylabel("泊位 y (m)")
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle("墙外扫格｜白圆 = 墙，品红虚线 = 泊口线，红菱 = 对齐点（停在这里 F = %.1f）" % ref_F, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "scan_F_map.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--x0", type=float, default=-22.0)
    ap.add_argument("--x1", type=float, default=8.0)
    ap.add_argument("--y1", type=float, default=10.0)
    ap.add_argument("--yaws", type=int, default=8)
    ap.add_argument("--speeds", default="0,0.3,1.0,2.0")
    ap.add_argument("--params", default="", help="dock_r1_params k=v,... (empty = the tree's defaults)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    params = dict(kv.split("=", 1) for kv in args.params.split(",") if kv.strip()) or None
    env, a, o = build(args.rows, params)
    g = geometry(env, a, o)
    speeds = [float(s) for s in args.speeds.split(",")]
    yaws = [2.0 * math.pi * k / args.yaws for k in range(args.yaws)]
    xs = np.arange(args.x0, args.x1 + 1e-9, args.step)
    ys = np.arange(-args.y1, args.y1 + 1e-9, args.step)
    poses, meta, skipped = [], [], 0
    for xl in xs:
        for yl in ys:
            x, y = to_world(g, float(xl), float(yl))
            for dy in yaws:
                yaw = g["heading"] + dy
                if hull_hits_wall(g, x, y, yaw):
                    skipped += 1
                    continue
                for v in speeds:
                    poses.append((x, y, yaw, v))
                    meta.append((float(xl), float(yl), math.degrees(dy), v, region(g, float(xl), float(yl))))
    # reference: the alignment point, bow on the berth heading, stopped, G 0, seg 1
    ax, ay = to_world(g, g["opening"] - 2.0, 0.0)
    ref_parts, ref_seg = evaluate(env, a, o, [(ax, ay, g["heading"], 0.0)], 0, 1)[0]
    ref_F = sum(ref_parts.values())
    seg_states = (1, 2) if hasattr(a, "segment") else (1,)
    report = {"tree": str(ROOT), "params": args.params, "grid": {"x": [args.x0, args.x1], "y": [-args.y1, args.y1], "step": args.step,
                                          "yaw_deg": [round(math.degrees(v), 1) for v in yaws], "speeds": speeds,
                                          "poses": len(poses), "skipped_wall_overlap": skipped},
              "geometry": {k: (round(v, 4) if isinstance(v, float) else None) for k, v in g.items()
                           if isinstance(v, float)},
              "reference_alignment_point": {"F": round(ref_F, 4), "parts": {k: round(v, 4) for k, v in ref_parts.items()},
                                            "segment_after": ref_seg},
              "states": {}}
    rows_csv = []
    maps = {}
    for G in (0, 1):
        for seg in seg_states:
            res = evaluate(env, a, o, poses, G, seg)
            best = {}
            for (parts, seg_after), m in zip(res, meta):
                F = sum(parts.values())
                rg = m[4]
                if rg not in best or F > best[rg]["F"]:
                    best[rg] = {"F": round(F, 4), "parts": {k: round(v, 4) for k, v in parts.items()},
                                "berth_x": m[0], "berth_y": m[1], "bow_rel_deg": round(m[2], 1), "speed": m[3],
                                "segment_after": seg_after}
                rows_csv.append((G, seg, m[0], m[1], round(m[2], 1), m[3], rg, seg_after,
                                 *[round(parts[p], 4) for p in PARTS], round(F, 4)))
            outside = [v["F"] for k, v in best.items() if k != "interior"]
            # D20261204-01 section 3 line 8: (1) G 0 and x past the mouth line: F <= F at the alignment point;
            # (2) G 0 anywhere: F <= full A + the front half of B (20 + 2.5)
            past = [(sum(p.values()), m) for (p, _), m in zip(res, meta) if m[0] > g["opening"]]
            allg = [(sum(p.values()), m) for (p, _), m in zip(res, meta)]
            mp, ma = max(past, key=lambda q: q[0]), max(allg, key=lambda q: q[0])
            grid = {}
            for (p, _), m in zip(res, meta):
                key = (m[0], m[1])
                grid[key] = max(grid.get(key, -1e9), sum(p.values()))
            maps["G%d_seg%d" % (G, seg)] = grid
            report["states"]["G%d_seg%d" % (G, seg)] = {
                "max_F_past_mouth": {"F": round(mp[0], 4), "berth_x": mp[1][0], "berth_y": mp[1][1],
                                     "bow_rel_deg": round(mp[1][2], 1), "speed": mp[1][3]},
                "max_F_anywhere": {"F": round(ma[0], 4), "berth_x": ma[1][0], "berth_y": ma[1][1],
                                   "bow_rel_deg": round(ma[1][2], 1), "speed": ma[1][3]},
                "line8_1_past_mouth_le_alignment": None if G == 1 else bool(mp[0] <= ref_F + 1e-9),
                "line8_2_anywhere_le_22_5": None if G == 1 else bool(ma[0] <= 22.5 + 1e-9),
                "max_by_region": best,
                "max_outside_interior": max(outside) if outside else None,
                "acceptance_outside_le_alignment": (None if G == 1 else
                                                    bool(max(outside) <= ref_F + 1e-9) if outside else None)}
            print("G%d seg%d" % (G, seg), json.dumps({k: (v["F"], v["berth_x"], v["berth_y"]) for k, v in best.items()}),
                  flush=True)
    report["seconds"] = round(time.time() - t0, 1)
    (out / "scan_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(out / "scan_points.csv", "w", encoding="utf-8") as fh:
        fh.write("G,seg_in,berth_x,berth_y,bow_rel_deg,speed,region,seg_after,%s,F\n" % ",".join(PARTS))
        for r in rows_csv:
            fh.write(",".join(str(v) for v in r) + "\n")
    plot_maps(out, maps, g, ref_F)
    print("reference F at the alignment point", round(ref_F, 4), "| seconds", report["seconds"])


if __name__ == "__main__":
    main()
