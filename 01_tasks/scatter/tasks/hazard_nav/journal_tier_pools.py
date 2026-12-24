"""D7 pools of the HazardNav journal tasks at geometry tiers 0 / 1 / 3 (g77dev_32 A13 tiers; 总待办 1.5).

Every HazardNav journal env loads one D7 pool at start-up (hazard_nav_env.py _journal_init ->
journal_hazard_nav.resolve_d7_pool) and the loader checks the pool's tier against the cfg's
(journal_hazard_nav.load_d7_pool). The pinned pools (d7_pools/MANIFEST.json, MANIFEST_T29.json,
MANIFEST_wall2.json) are all tier 2 and their file names carry no tier, so a tier-0/1/3 cfg had no pool to load.

Tier pools are SEPARATE frozen data, never a tier-2 file:
  * file name <task>__<vessel>__seed<seed>__tier<k>.json.gz (k in 0, 1, 3), in the same pool directory as the
    tier-2 files (journal_hazard_nav.pool_directory: cfg.journal_d7_pool_dir, else $USVBENCH_D7_POOL_DIR);
  * pins in d7_pools/MANIFEST_tier<k>.json (schema TIER_POOL_SCHEMA), whose top level names the tier and the
    journal geometry version digest the pools were admitted on (journal_cfg_v2.GEOMETRY_VERSION_DIGEST; a geometry
    change refuses every tier pool instead of silently mismatching);
  * admitted by scripts/admit_d7_tier_pools.py (the tools_f1 admission, one process, workers 1).
Covered: wall version 1 and the v2.6.6 dynamic suite (no T29 speed basis tag) only; any other combination at a
non-main tier is refused here (fail closed) until its pools are admitted. Tier 2 never reaches this module
(journal_hazard_nav.resolve_d7_pool is unchanged for it).
"""
from __future__ import annotations

import json
from pathlib import Path

MAIN_TABLE_TIER = 2
POOL_TIERS = (0, 1, 3)
TIER_POOL_MANIFEST = "MANIFEST_tier%d.json"
TIER_POOL_SCHEMA = "usvbench.g77.d7_pool_manifest_tier/1"
TIER_RULE = ("g77dev_32 A13 (总待办 1.5): geometry tier k pools, gap = beam + (4, 3, 2, 1.2)[k] m x length scale; "
             "the same admission as the tier-2 pools (tools_f1 admit_d7_pool, D16 one attempt per key), file "
             "names <task>__<vessel>__seed<seed>__tier<k>.json.gz")


def _J():
    from . import journal_hazard_nav
    return journal_hazard_nav


def check_pool_tier(tier):
    if isinstance(tier, bool) or int(tier) != tier or int(tier) not in POOL_TIERS:
        raise ValueError("tier pools exist for geometry tiers %s only (tier 2 = MANIFEST.json); got %r"
                         % (POOL_TIERS, tier))
    return int(tier)


def pool_file_name_tier(task, vessel, seed, tier):
    """Pool file name of (task, vessel, evaluation seed) at geometry tier 0 / 1 / 3 (never a tier-2 name)."""
    return "%s__%s__seed%d__tier%d.json.gz" % (task, vessel, int(seed), check_pool_tier(tier))


def manifest_document(tier, seeds):
    """The MANIFEST_tier<k>.json document: {"schema", "pool_schema", "geometry_tier", "geometry_version_digest",
    "tier_rule", "seeds": {"<seed>": {"grid", "pools"}}}."""
    J = _J()
    return {"schema": TIER_POOL_SCHEMA, "pool_schema": J.POOL_SCHEMA, "geometry_tier": check_pool_tier(tier),
            "geometry_version_digest": J.plans.GEOMETRY_VERSION_DIGEST, "tier_rule": TIER_RULE,
            "seeds": seeds}


def load_tier_pool_manifest(tier, pool_dir=None):
    """The in-repo pins of the tier-k pools; fail closed on a missing file, another schema, tier or geometry
    version."""
    J = _J()
    tier = check_pool_tier(tier)
    path = Path(J.POOL_DIR if pool_dir is None else pool_dir) / (TIER_POOL_MANIFEST % tier)
    if not path.is_file():
        raise FileNotFoundError("D7 pool pins for geometry tier %d are missing (%s): run "
                                "scripts/admit_d7_tier_pools.py for this tier" % (tier, path))
    manifest = json.loads(path.read_text(encoding="ascii"))
    if (manifest.get("schema") != TIER_POOL_SCHEMA or manifest.get("geometry_tier") != tier
            or manifest.get("pool_schema") != J.POOL_SCHEMA
            or manifest.get("geometry_version_digest") != J.plans.GEOMETRY_VERSION_DIGEST):
        raise ValueError("%s is not the tier-%d pin file of this geometry version (want %s)"
                         % (path, tier, J.plans.GEOMETRY_VERSION_DIGEST[:16]))
    return manifest


def resolve_d7_pool_tier(cfg, tier):
    """(pool, meta) of a journal cfg at geometry tier 0 / 1 / 3 (file pool; in-memory pools never get here)."""
    J = _J()
    tier = check_pool_tier(tier)
    wall = getattr(cfg, "hazard_wall_version", 1)
    if wall != 1:
        raise ValueError("no D7 pools are admitted for wall version %r at geometry tier %d (tier pools: wall "
                         "version 1 only)" % (wall, tier))
    tag = J._dynamic().pool_tag_of_cfg(cfg)
    if tag:
        raise ValueError("no D7 pools are admitted for the T29 suite %r at geometry tier %d (tier pools: the "
                         "v2.6.6 suite only)" % (tag, tier))
    task, vessel, seed = cfg.journal_task, cfg.vehicle, int(cfg.seed)
    name = pool_file_name_tier(task, vessel, seed, tier)
    manifest_path = J.POOL_DIR / (TIER_POOL_MANIFEST % tier)
    entry = load_tier_pool_manifest(tier).get("seeds", {}).get(str(seed), {}).get("pools", {}).get(name)
    if entry is None:
        raise ValueError("D7 pool %s is not pinned in %s for evaluation seed %d" % (name, manifest_path, seed))
    path = J.pool_directory(cfg) / name
    if not path.is_file():
        raise FileNotFoundError("D7 pool %s is missing: deploy the tier-%d pool files (pinned in %s) or set "
                                "USVBENCH_D7_POOL_DIR" % (path, tier, manifest_path))
    pool, meta = J.load_d7_pool(path, task=task, vessel=vessel, tier=tier, seed=seed,
                                expected_sha256=entry["sha256"], with_meta=True)
    meta["pool_manifest_path"] = str(manifest_path)
    return pool, meta


__all__ = ["MAIN_TABLE_TIER", "POOL_TIERS", "TIER_POOL_MANIFEST", "TIER_POOL_SCHEMA", "check_pool_tier",
           "pool_file_name_tier", "manifest_document", "load_tier_pool_manifest", "resolve_d7_pool_tier"]
