"""Offline D7 admission of the HazardNav journal pools at geometry tiers 0 / 1 / 3 (g77dev_32 A13 tiers).

The tier-2 pools (tasks/hazard_nav/d7_pools/MANIFEST.json) were admitted by tools_f1/admit_d7_pool.py
(20260930_f1_hazard_nav/work/tools_f1; G48 run for the formal seeds). This tool is the same admission, one
(task, vessel, tier) at a time, IN ONE PROCESS (E4 admit_grid workers=1: serial, no process pool):

  * every key (seed, env, episode) of the grid envs 0..N-1 x episodes 0..E-1 is built ONCE on its real E5
    scenario (journal_hazard_nav.build_scenario at the requested tier -> d7_context, the SAME functions the env
    uses), E4 admit_grid(joint=True) with DynamicSuiteConfig(enabled=True, vessel_id=vessel) (the v2.6.6
    admission suite of the tier-2 pools), CONTEXT_R4 D16: one attempt per key, not-admitted keys recorded;
  * the pool is written as deterministic gzip JSON (journal_hazard_nav.pool_document / write_pool_file) under the
    tier file name <task>__<vessel>__seed<seed>__tier<k>.json.gz (journal_tier_pools.pool_file_name_tier; never a
    tier-2 name), reloaded through the env's fail-closed loader (load_d7_pool at that tier) and pinned in
    <out>/MANIFEST_tier<k>.json (journal_tier_pools.manifest_document; the in-repo copy is made by hand, after
    review).
  * --tier 2 is allowed only with --reproduce: the pool is written under its tier-2 name into <out>/reproduce and
    its pool digest compared with the pin in tasks/hazard_nav/d7_pools/MANIFEST.json (tool check, not new data).

Pure CPU, never imports Isaac Lab, writes only below --out (refuses an existing pool file).
usage: python -I -B scripts/admit_d7_tier_pools.py --repo <tree with tasks/> --out <dir> --seed 41041
           --tiers 0,1,3 --tasks scatter,forced_crossing,ring [--vessels all] [--num-envs 64] [--episodes 2]
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from types import ModuleType

sys.dont_write_bytecode = True
NS = "_a13tier"


def bootstrap(repo):
    """Bare namespace packages for tasks/ and its folders (no __init__ runs)."""
    package = ModuleType(NS)
    package.__path__ = [str(repo / "tasks")]
    sys.modules[NS] = package
    for folder in (repo / "tasks").iterdir():
        if folder.is_dir() and folder.name != "__pycache__":
            sub = ModuleType(NS + "." + folder.name)
            sub.__path__ = [str(folder)]
            sys.modules[NS + "." + folder.name] = sub


def lf_sha256(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def admit_one(J, dyn, task, vessel, tier, seed, num_envs, episodes, joint=True):
    """joint=False only for the A10 moving-basin-v2 per-level pools (admit_d7_moving_basin2_pools.py)."""
    t0 = time.perf_counter()
    built = []
    for env in range(num_envs):
        for episode in range(episodes):
            s0 = time.perf_counter()
            scenario = J.build_scenario(task, vessel, tier, seed, env, episode)
            built.append((J.d7_context(scenario), J.d7_key(scenario), {
                "env": env, "episode": episode, "geometry_id": scenario.geometry_id,
                "layout_geometry_hash": scenario.layout.geometry_hash, "quarter_turns": scenario.quarter_turns,
                "obstacle_count": scenario.obstacle_count, "deadline_s": scenario.deadline_s,
                "layout_attempts": int(scenario.layout.attempts), "seconds": time.perf_counter() - s0}))
    t_build = time.perf_counter() - t0
    suite = dyn.DynamicSuiteConfig(enabled=True, vessel_id=vessel)
    t1 = time.perf_counter()
    pool = dyn.admit_grid([(ctx, key, suite) for ctx, key, _ in built], joint=bool(joint), workers=1)
    t_admit = time.perf_counter() - t1
    return built, suite, pool, t_build, t_admit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--tiers", default="0,1,3")
    parser.add_argument("--tasks", default="scatter,forced_crossing,ring")
    parser.add_argument("--vessels", default="all")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--reproduce", action="store_true", help="tier 2 only: compare with the pinned pools")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise SystemExit("set %s=1 (single-thread admission)" % name)
    repo, out = Path(args.repo).resolve(), Path(args.out).resolve()
    bootstrap(repo)
    J = importlib.import_module(NS + ".hazard_nav.journal_hazard_nav")
    dyn = importlib.import_module(NS + "._shared.conditions.dynamic")
    plans = importlib.import_module(NS + "._shared.journal_cfg_v2")
    TP = importlib.import_module(NS + ".hazard_nav.journal_tier_pools")
    tiers = [int(t) for t in args.tiers.split(",")]
    tasks = args.tasks.split(",")
    vessels = list(plans.VESSELS) if args.vessels == "all" else args.vessels.split(",")
    if args.reproduce != (tiers == [2]):
        raise SystemExit("--reproduce is the tier-2 check (--tiers 2); tiers 0/1/3 are admitted without it")
    for task in tasks:
        if task not in J.CARRIED_TASKS or task in ("fortress",):
            raise SystemExit("task %r: not a HazardNav journal task of this tool" % task)
    code_files = ["tasks/hazard_nav/journal_hazard_nav.py", "tasks/_shared/journal_layouts_v2.py",
                  "tasks/_shared/journal_cfg_v2.py", "tasks/_shared/journal_geometry_v2.py",
                  "tasks/_shared/vehicles_v2.py", "tasks/_shared/vehicles_v2_data.py",
                  "tasks/_shared/scenario_rng.py", "scripts/admit_d7_tier_pools.py"]
    code_files += sorted(p.relative_to(repo).as_posix() for p in (repo / "tasks/_shared/conditions/dynamic").glob("*.py"))
    code_sha = {name: lf_sha256(repo / name) for name in code_files if (repo / name).is_file()}
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    provenance = {"tool": "scripts/admit_d7_tier_pools.py (g77dev_32 A13 tiers)", "started": started,
                  "python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count(),
                  "workers": 1, "threads": 1, "code_sha256_lf": code_sha,
                  "rule": "CONTEXT_R4 D16: one attempt per key on its E5 layout; not-admitted keys recorded"}
    grid_episodes = list(range(args.episodes))
    target = out / "reproduce" if args.reproduce else out
    target.mkdir(parents=True, exist_ok=True)
    log = (out / "admission_log.jsonl").open("a", encoding="ascii")
    pinned = J.load_pool_manifest(J.POOL_DIR) if args.reproduce else None
    t_all = time.perf_counter()
    for tier in tiers:
        manifest_entries = {}
        grid = {"num_envs": args.num_envs, "episodes": grid_episodes, "seed": args.seed, "tier": tier}
        for vessel in vessels:
            for task in tasks:
                name = (J.pool_file_name(task, vessel, args.seed) if tier == 2
                        else TP.pool_file_name_tier(task, vessel, args.seed, tier))
                path = target / name
                if path.exists():
                    raise SystemExit("refusing to overwrite %s" % path)
                built, suite, pool, t_build, t_admit = admit_one(J, dyn, task, vessel, tier, args.seed,
                                                                  args.num_envs, args.episodes)
                offered = [k for _, k, _ in built]
                geometry_ids = {k: r["geometry_id"] for _, k, r in built}
                doc = J.pool_document(pool, task=task, vessel=vessel, tier=tier, seed=args.seed, suite=suite,
                                      offered=offered, grid=grid,
                                      provenance=dict(provenance, geometry=[r for _, _, r in built],
                                                      geometry_version_digest=plans.GEOMETRY_VERSION_DIGEST),
                                      geometry_ids=geometry_ids)
                digest = J.write_pool_file(doc, path)
                reloaded = J.load_d7_pool(path, task=task, vessel=vessel, tier=tier, seed=args.seed, suite=suite,
                                          expected_sha256=digest)
                if reloaded.pool_digest != pool.pool_digest or set(reloaded.assignments) != set(pool.assignments):
                    raise RuntimeError("reloaded pool differs for %s" % name)
                if reloaded.keys_admitted + reloaded.keys_not_admitted != reloaded.keys_offered:
                    raise RuntimeError("admitted + not_admitted != offered for %s" % name)
                primary = Counter(r.primary_reason().split(":")[0] for r in reloaded.not_admitted.values())
                reasons = Counter((r.dose, r.reason.split(":")[0]) for r in pool.rejections
                                  if r.reason != "joint_ladder_member_rejected")
                admitted_envs = Counter(k.env for (k, d) in pool.assignments if d == 0)
                entry = {"file": name, "sha256": digest, "bytes": path.stat().st_size,
                         "pool_digest": pool.pool_digest, "keys_offered": pool.keys_offered,
                         "keys_admitted": pool.keys_admitted, "keys_not_admitted": reloaded.keys_not_admitted,
                         "per_dose_count_fields": list(J.PER_DOSE_COUNT_FIELDS),
                         "per_dose_counts": [list(x) for x in reloaded.per_dose_counts],
                         "top_primary_rejection_reasons": [[r, n] for r, n in sorted(
                             primary.items(), key=lambda item: (-item[1], item[0]))],
                         "envs_with_admitted_episode": len(admitted_envs),
                         "rejections": sorted([d, r, n] for (d, r), n in reasons.items())}
                record = dict(entry, task=task, vessel=vessel, tier=tier, seed=args.seed,
                              build_seconds=round(t_build, 2), admit_seconds=round(t_admit, 2))
                if args.reproduce:
                    pin = J.pinned_pool_table(pinned, args.seed)[0].get(name) or {}
                    record["pinned_pool_digest"] = pin.get("pool_digest")
                    record["pinned_sha256"] = pin.get("sha256")
                    record["pool_digest_equal"] = pin.get("pool_digest") == pool.pool_digest
                    record["file_sha256_equal"] = pin.get("sha256") == digest
                manifest_entries[name] = entry
                log.write(json.dumps(record, sort_keys=True) + "\n")
                log.flush()
                print("tier %d %-17s %-16s admitted %3d / %3d  build %.0f s admit %.0f s  %.1f MB  %s%s" % (
                    tier, vessel, task, pool.keys_admitted, pool.keys_offered, t_build, t_admit,
                    entry["bytes"] / 1e6, digest[:16],
                    "" if not args.reproduce else "  pinned digest equal: %s" % record["pool_digest_equal"]),
                    flush=True)
        if not args.reproduce:
            doc = TP.manifest_document(tier, {str(args.seed): {"grid": grid, "pools": manifest_entries}})
            mpath = out / (TP.TIER_POOL_MANIFEST % tier)
            if mpath.exists():
                raise SystemExit("refusing to overwrite %s" % mpath)
            mpath.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="ascii", newline="\n")
            print("wrote %s (%d pools)" % (mpath, len(manifest_entries)), flush=True)
    print("TOTAL %.1f s" % (time.perf_counter() - t_all), flush=True)


if __name__ == "__main__":
    main()
