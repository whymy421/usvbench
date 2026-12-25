"""D01 blocker 3: CPU replay of the state-anchored APPEARING placement of the moving basin on recorded calm twins.

The hazard cell of an appearing dose k places its cylinder on the controller's own calm twin (owner decision 15,
sa_hazard/twin.py). This tool replays exactly that placement code (sa_hazard bridge, placement "twin", mode
"live", rule from $USVBENCH_SA_RULE) on every row of one or more calm-twin sidecar files: the live pose of every
physics tick is the twin itself (piecewise-linear between its 10 Hz samples, so the bridge's twin check holds
exactly), the terrain is the family's own appearing view (journal_hazard_nav.appearing_admission_inputs ->
core.terrain_of) and L_ref is the scenario's nominal route length (= what hazard_nav_env passes). Nothing after the
release is meaningful (the replayed vessel never reacts); the output is the placement outcome of every channel.

  --variant time_aware   the terrain as built (moving basin v2: movers at the check times, core.TIME_AWARE_MOVERS_RULE)
  --variant frozen       the same terrain with the movers dropped (= the time-zero copies only: the pre-fix behaviour)

usage: python -I -B mb2_appearing_replay.py OUT_JSON --tasks-root DIR --variant time_aware|frozen SIDECAR [SIDECAR ...]
       [--doses 1,2,3,4] [--episode0-only]
Environment: USVBENCH_MOVING_BASIN_VERSION (1 or 2) and USVBENCH_SA_RULE are read by the replayed code itself.
CPU only, one thread, no simulator; refuses to overwrite OUT_JSON.
"""
import dataclasses
import hashlib
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import ModuleType

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")


def _arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def load_tree(tasks_root):
    ns = "_mb2replay"
    pkg = ModuleType(ns)
    pkg.__path__ = [str(tasks_root)]
    sys.modules[ns] = pkg
    for folder in Path(tasks_root).iterdir():
        if folder.is_dir() and folder.name != "__pycache__":
            sub = ModuleType(ns + "." + folder.name)
            sub.__path__ = [str(folder)]
            sys.modules[ns + "." + folder.name] = sub
    mod = lambda name: importlib.import_module(ns + "." + name)       # noqa: E731
    return {"J": mod("hazard_nav.journal_hazard_nav"), "core": mod("_shared.conditions.sa_hazard.core"),
            "sa": mod("_shared.conditions.sa_hazard"), "twin": mod("_shared.conditions.sa_hazard.twin"),
            "model": mod("_shared.conditions.dynamic.model"), "rng": mod("_shared.scenario_rng"),
            "plans": mod("_shared.journal_cfg_v2")}


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise SystemExit("exists " + str(out))
    tasks_root = Path(_arg("--tasks-root"))
    variant = _arg("--variant")
    if variant not in ("time_aware", "frozen"):
        raise SystemExit("--variant time_aware|frozen")
    doses = tuple(int(v) for v in _arg("--doses", "1,2,3,4").split(","))
    ep0 = "--episode0-only" in sys.argv
    flags = {"--tasks-root", "--variant", "--doses"}
    sidecars = [a for i, a in enumerate(sys.argv[2:], 2)
                if not a.startswith("--") and sys.argv[i - 1] not in flags]
    m = load_tree(tasks_root)
    J, C, SA, TW, M = m["J"], m["core"], m["sa"], m["twin"], m["model"]
    task = "moving_basin"
    rows_out, t_start = [], time.time()
    for path in sidecars:
        doc = json.loads(Path(path).read_text(encoding="ascii"))
        meta = doc["meta"]
        if meta["task"] != task:
            raise SystemExit("not a moving-basin twin: " + path)
        book = TW.load_sidecar(path, {})
        vessel, seed = meta["vessel_id"], int(meta["eval_seed"])
        dt, dec = float(meta["physics_dt_s"]), int(meta["decimation"])
        envelope = J.vessel_envelope(vessel)
        p = SA.vessel_for(envelope)
        base_max, reserve = int(m["plans"].STATIC_CAPACITY[task]), int(m["plans"].D7_RESERVED_SLOTS[task])
        for rid in sorted(book.rows, key=lambda r: tuple(int(v) for v in r.split("/"))):
            trow = book.rows[rid]
            _, env, ep = (int(v) for v in trow["key"])
            if ep0 and ep != 0:
                continue
            context = J.appearing_admission_inputs(task, vessel, 2, seed, env, ep)[0]
            terrain = C.terrain_of(context)
            n_movers = len(getattr(terrain, "movers", ()))     # the pre-fix tree has no field
            if variant == "frozen" and n_movers:
                terrain = dataclasses.replace(terrain, movers=(), mover_statics=0)
            l_ref = float(J.build_scenario(task, vessel, 2, seed, env, ep).nominal_route_length_m)
            bridge = SA.SAHazardBridge(task, p, dt, dec, mode="live", speed_multiple=1.0,
                                       slots={"dynamic": base_max, "appearing": base_max + reserve},
                                       own_speed_bound_mps=envelope.top_speed_mps,
                                       numpy_generator=m["rng"].numpy_generator,
                                       protocol_version=m["rng"].SCENARIO_PROTOCOL_VERSION, placement="twin")
            bridge.set_twin(book=book)
            motion = TW.TwinMotion(trow, dt, 0, trow["samples"][0][1], trow["samples"][0][2])
            pose_at = lambda tick: motion.pose(tick * dt)                  # noqa: E731
            key = M.EpisodeKey(seed, env, ep, C.stream_group(task))
            bridge.reset_rows({env: SA.RowSpec(key, terrain, l_ref, pose_at(0), [("appearing", k) for k in doses])})
            bridge.substep({env: 0}, {env: pose_at(0)})
            end_tick = int(trow["end"]["tick"])
            tick, why = 0, trow["end"]["reason"]
            while tick + dec <= end_tick:
                for _ in range(dec - 1):
                    tick += 1
                    bridge.substep({env: tick}, {env: pose_at(tick)})
                tick += 1
                bridge.control({env: tick}, {env: pose_at(tick)})
                if not any(SA.SAHazardBridge._open(ch) for ch in bridge.rows[env]["channels"]):
                    why = "replay_stopped_after_every_channel_decided"
                    break
            st = bridge.finish(env, why)
            for c in st["channels"]:
                rel = c["release"] or {}
                rows_out.append({
                    "sidecar": Path(path).name, "vessel": vessel, "controller": meta["controller"]["name"],
                    "env": env, "episode": ep, "dose": c["dose"], "variant": variant, "movers": n_movers,
                    "twin_end": trow["end"], "assigned": c["assigned"], "delivered": c["delivered"],
                    "not_delivered_class": c["not_delivered_class"], "sub_reason": c["sub_reason"],
                    "na_kind": c["na_kind"], "attempts": c["placement_attempts"],
                    "validity_fail": c["validity_fail_counts"], "first_failure": c["first_failure"],
                    "release_tick": rel.get("tick"), "release_time_s": rel.get("time_s"),
                    "release_mode": rel.get("release_mode"), "mirror": rel.get("mirror_used"),
                    "center_xy": (rel.get("placement") or {}).get("center_xy"),
                    "escape_side": (rel.get("validity") or {}).get("escape_side"),
                    "visible_rays": (rel.get("realized") or {}).get("visible_rays"),
                    "time_aware_movers": rel.get("time_aware_movers"),
                    "stamp_sha256": hashlib.sha256(json.dumps(st, sort_keys=True, default=str).encode()).hexdigest()})
            print("%s %s/%s %s %.0fs" % (Path(path).name, env, ep,
                                         [(c["dose"], c["delivered"], c["sub_reason"]) for c in st["channels"]],
                                         time.time() - t_start), flush=True)
    with open(out, "x", encoding="ascii") as fo:
        json.dump({"rows": rows_out, "variant": variant, "doses": list(doses), "episode0_only": ep0,
                   "sidecars": [str(s) for s in sidecars], "tasks_root": str(tasks_root),
                   "rule_version": C.RULE_VERSION,
                   "moving_basin_version": os.environ.get("USVBENCH_MOVING_BASIN_VERSION"),
                   "time_aware_rule": getattr(C, "TIME_AWARE_MOVERS_RULE", None),
                   "core_sha256": hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest(),
                   "seconds": time.time() - t_start}, fo, indent=0, sort_keys=True)
    print("MB2-REPLAY-DONE rows %d %.0fs" % (len(rows_out), time.time() - t_start))


if __name__ == "__main__":
    main()
