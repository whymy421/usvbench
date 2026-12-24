"""Which state-anchored hazard rule a run uses, and which runs must use the adopted one (D01 blocker, 2026-11-27).

The rule is chosen per process by USVBENCH_SA_RULE when tasks/_shared/conditions/sa_hazard/core.py is imported;
unset means the code default state_anchored_v3, so every certificate written before commit 18 reproduces. The owner
adopted state_anchored_v4 (per-class dynamic dose basis; RESULT_hazard_c15_20261127.md, todo A09). This module:

* ``sa_rule_record()`` -- {rule, source, main_table_rule}: the rule this process selects and where it comes from
  ("environment" = USVBENCH_SA_RULE, "code_default" = unset). Evaluators stamp it in header.sa_rule of every
  certificate, train_journal_ppo in the preflight plan and in the training record (field sa_rule).
* ``require_adopted_rule(purpose, what)`` -- refuses a main-table evaluation (seed purpose final_test) and a campaign
  training run (purpose training) whose rule is not MAIN_TABLE_SA_RULE. The launcher must set
  USVBENCH_SA_RULE=state_anchored_v4 explicitly (and pass --allow-env USVBENCH_SA_RULE to the evaluators);
  state_anchored_v3 stays selectable for diagnostic and smoke runs (reproduction).

Pure Python, no task import. CODE_DEFAULT_RULE and RULES are pinned against sa_hazard/core.py by the tests.
"""
from __future__ import annotations

import os

SA_RULE_ENV = "USVBENCH_SA_RULE"
RULES = ("state_anchored_v3", "state_anchored_v4")
CODE_DEFAULT_RULE = RULES[0]                     # sa_hazard/core.py _selected_rule() with the variable unset
MAIN_TABLE_SA_RULE = "state_anchored_v4"         # owner decision 2026-11-25 (A09, commit 18 9e0b894)
MAIN_TABLE_EVAL_PURPOSES = ("final_test",)       # seed_registry purpose of a main-table certificate
CAMPAIGN_TRAINING_PURPOSES = ("training",)       # train_journal_ppo purpose of a campaign (not smoke) run
RECORD_SCHEMA = "usvbench.sa_rule/1"


class SARuleError(ValueError):
    """The SA rule is unknown, or not the adopted rule for a run that requires it."""


def sa_rule_record(environ=None):
    values = os.environ if environ is None else environ
    raw = (values.get(SA_RULE_ENV) or "").strip()
    rule = raw or CODE_DEFAULT_RULE
    if rule not in RULES:
        raise SARuleError("%s=%r is not one of %s" % (SA_RULE_ENV, raw, ", ".join(RULES)))
    return {"schema": RECORD_SCHEMA, "rule": rule, "source": "environment" if raw else "code_default",
            "main_table_rule": MAIN_TABLE_SA_RULE}


def requires_adopted_rule(purpose, kind="evaluation"):
    purposes = MAIN_TABLE_EVAL_PURPOSES if kind == "evaluation" else CAMPAIGN_TRAINING_PURPOSES
    return purpose in purposes


def require_adopted_rule(purpose, kind="evaluation", environ=None):
    """The sa_rule_record of this process; refused when ``purpose`` needs the adopted rule and it is not selected."""
    record = sa_rule_record(environ)
    if requires_adopted_rule(purpose, kind) and record["rule"] != MAIN_TABLE_SA_RULE:
        what = "a main-table evaluation" if kind == "evaluation" else "a campaign training run"
        raise SARuleError(
            "%s (purpose %s) needs %s=%s set explicitly; this process selects %s (%s). state_anchored_v3 stays "
            "selectable for diagnostic / smoke reproduction only" % (
                what, purpose, SA_RULE_ENV, MAIN_TABLE_SA_RULE, record["rule"],
                "from the environment" if record["source"] == "environment" else "the code default, variable unset"))
    return record


def check_record(value):
    """Errors of a stamped sa_rule record (empty list = well formed)."""
    if not isinstance(value, dict):
        return ["sa_rule is not an object"]
    errors = []
    if value.get("schema") != RECORD_SCHEMA:
        errors.append("sa_rule schema is not %s" % RECORD_SCHEMA)
    if value.get("rule") not in RULES:
        errors.append("sa_rule.rule %r is not one of %s" % (value.get("rule"), ", ".join(RULES)))
    if value.get("source") not in ("environment", "code_default"):
        errors.append("sa_rule.source must be environment or code_default")
    if value.get("source") == "code_default" and value.get("rule") != CODE_DEFAULT_RULE:
        errors.append("sa_rule from the code default must be %s" % CODE_DEFAULT_RULE)
    if value.get("main_table_rule") != MAIN_TABLE_SA_RULE:
        errors.append("sa_rule.main_table_rule must be %s" % MAIN_TABLE_SA_RULE)
    return errors
