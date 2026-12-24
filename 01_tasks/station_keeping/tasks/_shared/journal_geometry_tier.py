"""Geometry tier selection of the journal cfgs (g77dev_32 A13 tiers; 总待办 1.5). No simulator imports.

Every journal cfg class defaults to the main-table geometry tier 2 (journal_runtime_cfg_v2: journal_geometry_tier
= 2) and the tier cannot change after construction (journal_validate: "reconstruct the cfg to change the geometry
tier"). The environment variable USVBENCH_GEOMETRY_TIER selects tier 0, 1 or 3 AT CONSTRUCTION: the journal
__post_init__ (journal_runtime_cfg_v2._journal_post_init) asks ``construction_tier(cfg)`` for the tier before it
builds the plan, so the cfg is born at the requested tier before any simulator exists (PID, MPPI and PPO
evaluators all build their cfg through parse_env_cfg -> the class -> __post_init__; no evaluator change).

Rules (fail closed):
  * unset -> the class field (2 for every journal class): byte-identical to the parent tree;
  * "0" / "1" / "3" -> that tier; the field is set before the plan, the layouts (build_scenario reads
    cfg.journal_geometry_tier), the D7 pool (journal_tier_pools) and the certificate (resolved config +
    journal_plan) all follow it;
  * "2" is refused: tier 2 is the main table and runs with the variable UNSET, so a tier-2 certificate never
    carries the variable (the stamp exists only for tiers 0 / 1 / 3);
  * anything else is refused; a cfg whose field was already set to another non-default tier is refused (two
    selections), the same tier is accepted (idempotent re-construction, e.g. dataclasses.replace).
The variable is a scientific ambient variable: eval_protocol finds this literal read in tasks/ (scan of
os.environ.get), so evaluators refuse it unless run with --allow-env USVBENCH_GEOMETRY_TIER and then stamp it
(header scientific environment; run_cell: cell config allowed_environment). Training scripts have no ambient-env
gate: do not set it for training.
"""
from __future__ import annotations

import os

ENV_VAR = "USVBENCH_GEOMETRY_TIER"
MAIN_TABLE_TIER = 2
SELECTABLE_TIERS = (0, 1, 3)


def requested_tier(environ=None):
    """None when the variable is unset, else the selected tier 0 / 1 / 3 (refuses "2" and anything else)."""
    raw = os.environ.get("USVBENCH_GEOMETRY_TIER") if environ is None else environ.get(ENV_VAR)
    if raw is None:
        return None
    text = str(raw).strip()
    if text == str(MAIN_TABLE_TIER):
        raise ValueError("%s=2 is refused: the main-table tier 2 runs with %s unset (a tier-2 certificate never "
                         "carries the variable)" % (ENV_VAR, ENV_VAR))
    if text not in tuple(str(t) for t in SELECTABLE_TIERS):
        raise ValueError("%s must be 0, 1 or 3 (unset for the main-table tier 2); got %r" % (ENV_VAR, raw))
    return int(text)


def construction_tier(cfg, environ=None):
    """The geometry tier a journal cfg is built at; sets cfg.journal_geometry_tier when the variable selects one."""
    field = cfg.journal_geometry_tier
    if isinstance(field, bool) or int(field) != field:
        raise ValueError("journal_geometry_tier must be an integer")
    tier = requested_tier(environ)
    if tier is None:
        return int(field)
    if int(field) not in (MAIN_TABLE_TIER, tier):
        raise ValueError("%s=%d and journal_geometry_tier=%d both select a tier; use one" % (ENV_VAR, tier,
                                                                                          int(field)))
    cfg.journal_geometry_tier = tier
    return tier


__all__ = ["ENV_VAR", "MAIN_TABLE_TIER", "SELECTABLE_TIERS", "requested_tier", "construction_tier"]
