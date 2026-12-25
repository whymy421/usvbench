"""g77dev_32 A13 tiers: tier-2 identity dump of ONE tree (run it on the parent tree and on this tree, compare).

Writes a JSON document to <out>:
  * resolved_config: cert_v3.json_value of each of the 24 journal cfg templates (the certificate's resolved
    config), built by tests_journal_glue.glue_fixtures.build_templates (the REAL journal_runtime_cfg_v2 classes
    under the CPU isaaclab stubs), with $USVBENCH_GEOMETRY_TIER unset;
  * snap: the full attribute snapshot of every template (tests_g6.test_g6_runtime_cfg.snap);
  * layouts: for every HazardNav journal task x vessel, envs 0..N-1 episode 0 at the cfg's tier (2), the first
    episode scenario identity (geometry id, layout geometry hash, quarter turns, obstacle count, deadline,
    start / goal / centres / radii);
  * pool_path: what journal_hazard_nav.resolve_d7_pool does for a tier-2 cfg whose pool file is absent (the
    error text names the tier-2 path and pin table: the tier-2 branch is the parent's).
Each block also carries its SHA-256. CPU only. usage: python -I -B dump_tier_identity.py <out.json> [envs]
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
REPO = SCRIPTS.parent
for entry in (str(SCRIPTS / "tests_journal_glue"), str(SCRIPTS / "tests_g6"), str(SCRIPTS), str(REPO)):
    if entry not in sys.path:
        sys.path.insert(0, entry)


def normalized(value):
    """Canonical JSON text with the tree's own location replaced by <REPO> (asset paths name the tree folder)."""
    text = json.dumps(value, sort_keys=True, allow_nan=False)
    for form in (json.dumps(str(REPO))[1:-1], REPO.as_posix(), str(REPO)):
        text = text.replace(form, "<REPO>")
    return text


def sha(value):
    return hashlib.sha256(normalized(value).encode("ascii")).hexdigest()


def main():
    out = Path(sys.argv[1])
    envs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if "USVBENCH_GEOMETRY_TIER" in os.environ:
        raise SystemExit("unset USVBENCH_GEOMETRY_TIER for the tier-2 identity dump")
    import glue_fixtures
    import cert_v3
    from test_g6_runtime_cfg import snap
    templates = glue_fixtures.build_templates()
    resolved = {name: cert_v3.json_value(cfg) for name, cfg in sorted(templates.items())}
    snaps = {name: snap(cfg) for name, cfg in sorted(templates.items())}
    tiers = {name: [int(cfg.journal_geometry_tier), int(cfg.journal_plan.geometry_tier)]
             for name, cfg in sorted(templates.items())}
    import importlib
    from types import ModuleType
    root = "_a13_dump_tasks"
    package = ModuleType(root)
    package.__path__ = [str(REPO / "tasks")]
    sys.modules[root] = package
    for folder in (REPO / "tasks").iterdir():
        if folder.is_dir() and folder.name != "__pycache__":
            sub = ModuleType(root + "." + folder.name)
            sub.__path__ = [str(folder)]
            sys.modules[root + "." + folder.name] = sub
    J = importlib.import_module(root + ".hazard_nav.journal_hazard_nav")
    layouts = {}
    for task in J.CARRIED_TASKS:
        for vessel in ("blueboat_v2", "wamv_vrx_v2_opt1"):
            rows = []
            for env in range(envs):
                s = J.build_scenario(task, vessel, 2, 41041, env, 0)
                lay = s.layout
                rows.append({"env": env, "geometry_id": s.geometry_id, "layout_hash": lay.geometry_hash,
                             "quarter_turns": s.quarter_turns, "obstacle_count": s.obstacle_count,
                             "deadline_s": s.deadline_s, "start": [float(x) for x in lay.start],
                             "goal": [float(x) for x in lay.goal],
                             "centers": [[float(a), float(b)] for a, b in lay.centers],
                             "radii": [float(r) for r in lay.radii],
                             "gates": [[g.name, g.kind, float(g.physical_gap_m)] for g in lay.gates]})
            layouts["%s|%s" % (task, vessel)] = rows
    cfg = SimpleNamespace(journal_task="scatter", vehicle="blueboat_v2", seed=41041, journal_geometry_tier=2,
                          journal_d7_pool=None, journal_d7_pool_dir=str(out.parent / "_no_pools_here"),
                          hazard_wall_version=1, journal_conditions=None)
    try:
        J.resolve_d7_pool(cfg)
        pool_path = "loaded (unexpected)"
    except (FileNotFoundError, ValueError) as exc:
        pool_path = "%s: %s" % (type(exc).__name__, str(exc).replace(str(REPO), "<REPO>").replace(
            str(out.parent), "<OUT>"))
    doc = {"repo": str(REPO), "tiers": tiers, "resolved_config_sha256": sha(resolved), "snap_sha256": sha(snaps),
           "layouts_sha256": sha(layouts), "pool_path": pool_path,
           "per_template_resolved_sha256": {k: sha(v) for k, v in resolved.items()},
           "per_task_layout_sha256": {k: sha(v) for k, v in layouts.items()}}
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="ascii")
    Path(str(out) + ".resolved.json").write_text(normalized(resolved) + "\n", encoding="ascii")
    print(json.dumps({k: doc[k] for k in ("resolved_config_sha256", "snap_sha256", "layouts_sha256", "pool_path")},
                     indent=1))


if __name__ == "__main__":
    main()
