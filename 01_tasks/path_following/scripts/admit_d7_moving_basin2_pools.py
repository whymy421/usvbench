"""Offline D7 admission of the moving basin VERSION 2 pools (A10; owner's four-level ladder, 2026-11-26 night).

The same admission as scripts/admit_d7_tier_pools.py:admit_one (imported from it, not copied): every key
(seed, env, episode) of envs 0..N-1 x episodes 0..E-1 is built ONCE on its real E5 scenario at tier 2
(journal_hazard_nav.build_scenario -> d7_context, with $USVBENCH_MOVING_BASIN_VERSION=2 so the layout is the v2
layout and its joint checks see moving_basin_v2.PINNED_LADDER), E4 admit_grid(workers=1) with
DynamicSuiteConfig(enabled=True, vessel_id=vessel); CONTEXT_R4 D16: one attempt per key, not-admitted keys recorded.
A10 follow-up (controller decision 2026-11-26): admitted PER LEVEL (admit_grid joint=False): a key keeps every level
it admits; journal_hazard_nav.MB2_LEVEL_NA_RULE says what happens at a level it does not admit (not applicable).

The pool is written under its OWN name journal_hazard_nav.pool_file_name_mb2 (never the v1 tier-2 name), its
provenance carries the ladder stamp (journal_hazard_nav.mb2_ladder_stamp), it is reloaded through the env's
fail-closed loader, and the pins are written to <out>/MANIFEST_moving_basin2.json (schema
journal_hazard_nav.MB2_POOL_SCHEMA); the in-repo copy (tasks/hazard_nav/d7_pools/) is made by hand.

Pure CPU, never imports Isaac Lab, writes only below --out (refuses an existing pool or manifest file).
usage: OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1 USVBENCH_MOVING_BASIN_VERSION=2
       python -I -B scripts/admit_d7_moving_basin2_pools.py --repo <tree> --out <dir> --seed 41041 [--vessels all]
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("admit_d7_tier_pools_for_mb2", HERE / "admit_d7_tier_pools.py")
TOOL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TOOL)
TASK, TIER = "moving_basin", 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--vessels", default="all")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--episodes", type=int, default=2)
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise SystemExit("set %s=1 (single-thread admission)" % name)
    if os.environ.get("USVBENCH_MOVING_BASIN_VERSION") != "2":
        raise SystemExit("set USVBENCH_MOVING_BASIN_VERSION=2 (this tool admits the moving basin v2 only)")
    repo, out = Path(args.repo).resolve(), Path(args.out).resolve()
    TOOL.bootstrap(repo)
    NS = TOOL.NS
    J = importlib.import_module(NS + ".hazard_nav.journal_hazard_nav")
    dyn = importlib.import_module(NS + "._shared.conditions.dynamic")
    plans = importlib.import_module(NS + "._shared.journal_cfg_v2")
    if J.moving_basin_version() != 2:
        raise SystemExit("moving basin version did not resolve to 2")
    MB = J.moving_basin_v2_module()
    vessels = list(plans.VESSELS) if args.vessels == "all" else args.vessels.split(",")
    code_files = ["tasks/hazard_nav/journal_hazard_nav.py", "tasks/_shared/journal_layouts_v2.py",
                  "tasks/_shared/journal_cfg_v2.py", "tasks/_shared/journal_geometry_v2.py",
                  "tasks/_shared/moving_basin_v2.py",
                  "tasks/_shared/vehicles_v2.py", "tasks/_shared/vehicles_v2_data.py",
                  "tasks/_shared/scenario_rng.py", "scripts/admit_d7_tier_pools.py",
                  "scripts/admit_d7_moving_basin2_pools.py"]
    code_files += sorted(p.relative_to(repo).as_posix() for p in (repo / "tasks/_shared/conditions/dynamic").glob("*.py"))
    code_sha = {name: TOOL.lf_sha256(repo / name) for name in code_files if (repo / name).is_file()}
    provenance = {"tool": "scripts/admit_d7_moving_basin2_pools.py (A10 moving basin v2)",
                  "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": sys.version.split()[0],
                  "platform": platform.platform(), "cpu_count": os.cpu_count(), "workers": 1, "threads": 1,
                  "code_sha256_lf": code_sha,
                  "rule": "CONTEXT_R4 D16: one attempt per key on its E5 layout; not-admitted keys recorded",
                  "admission": J.MB2_ADMISSION, "not_applicable_rule": J.MB2_LEVEL_NA_RULE}
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / J.MB2_POOL_MANIFEST
    if mpath.exists():
        raise SystemExit("refusing to overwrite %s" % mpath)
    log = (out / "admission_log_mb2.jsonl").open("a", encoding="ascii")
    grid = {"num_envs": args.num_envs, "episodes": list(range(args.episodes)), "seed": args.seed, "tier": TIER}
    entries = {}
    t_all = time.perf_counter()
    for vessel in vessels:
        name = J.pool_file_name_mb2(vessel, args.seed)
        path = out / name
        if path.exists():
            raise SystemExit("refusing to overwrite %s" % path)
        stamp = J.mb2_ladder_stamp(vessel)
        built, suite, pool, t_build, t_admit = TOOL.admit_one(J, dyn, TASK, vessel, TIER, args.seed,
                                                               args.num_envs, args.episodes, joint=False)
        moving = J.build_scenario(TASK, vessel, TIER, args.seed, 0, 0).layout.extras["moving"]
        if (list(moving["v2_ladder_mu"]) != stamp["ladder_mu"] or moving["ladder_version"] != stamp["ladder_version"]
                or moving["ruler"] != stamp["ruler"]):
            raise RuntimeError("layout ladder %r differs from the pinned ladder %r" % (moving["v2_ladder_mu"], stamp))
        offered = [k for _, k, _ in built]
        geometry_ids = {k: r["geometry_id"] for _, k, r in built}
        doc = J.pool_document(pool, task=TASK, vessel=vessel, tier=TIER, seed=args.seed, suite=suite,
                              offered=offered, grid=grid,
                              provenance=dict(provenance, geometry=[r for _, _, r in built],
                                              geometry_version_digest=plans.GEOMETRY_VERSION_DIGEST,
                                              moving_basin_v2=stamp),
                              geometry_ids=geometry_ids, per_level=True)
        digest = J.write_pool_file(doc, path)
        reloaded = J.load_d7_pool(path, task=TASK, vessel=vessel, tier=TIER, seed=args.seed, suite=suite,
                                  expected_sha256=digest, per_level=True)
        if reloaded.pool_digest != pool.pool_digest or set(reloaded.assignments) != set(pool.assignments):
            raise RuntimeError("reloaded pool differs for %s" % name)
        if reloaded.keys_admitted + reloaded.keys_not_admitted != reloaded.keys_offered:
            raise RuntimeError("admitted + not_admitted != offered for %s" % name)
        level_na = sorted([d, k.env, k.episode] for (k, d) in reloaded.level_records)
        primary = Counter(r.primary_reason().split(":")[0] for r in reloaded.not_admitted.values())
        reasons = Counter((r.dose, r.reason.split(":")[0]) for r in pool.rejections
                          if r.reason != "joint_ladder_member_rejected")
        own = sorted([r.dose, r.key.env, r.key.episode, r.reason.split(":")[0]] for r in pool.rejections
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
                 "rejections": sorted([d, r, n] for (d, r), n in reasons.items()),
                 "moving_basin_v2": stamp, "admission": J.MB2_ADMISSION,
                 "keys_admitted_every_level": sum(1 for k in reloaded.offered
                                                  if all((k, d) in reloaded.assignments for d in range(5))),
                 "level_not_applicable_fields": ["dose", "env", "episode"],
                 "level_not_applicable": level_na}
        entries[name] = entry
        log.write(json.dumps(dict(entry, task=TASK, vessel=vessel, tier=TIER, seed=args.seed, own_rejections=own,
                                  layout_attempts_max=max(r["layout_attempts"] for _, _, r in built),
                                  build_seconds=round(t_build, 2), admit_seconds=round(t_admit, 2)),
                             sort_keys=True) + "\n")
        log.flush()
        print("moving basin v2 %-17s per level %s / %d  build %.0f s admit %.0f s  %.1f MB  %s" % (
            vessel, [row[1] for row in reloaded.per_dose_counts], pool.keys_offered, t_build, t_admit,
            entry["bytes"] / 1e6, digest[:16]), flush=True)
    doc = {"schema": J.MB2_POOL_SCHEMA, "pool_schema": J.POOL_SCHEMA, "moving_basin_version": 2,
           "ladder_version": MB.LADDER_VERSION, "ruler": MB.RULER, "rule": MB.RULE_NAME,
           "admission": J.MB2_ADMISSION, "not_applicable_rule": J.MB2_LEVEL_NA_RULE,
           "seeds": {str(args.seed): {"grid": grid, "pools": entries}}}
    mpath.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="ascii", newline="\n")
    print("wrote %s (%d pools)  TOTAL %.1f s" % (mpath, len(entries), time.perf_counter() - t_all), flush=True)


if __name__ == "__main__":
    main()
