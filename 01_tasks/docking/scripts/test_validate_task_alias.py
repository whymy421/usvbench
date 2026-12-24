"""validate_cert_v3: the journal alias ``--task journal:<task>`` + ``--vessel`` (D01 blocker 5, 2026-11-27).

Every B01 / B03 / B04 certificate failed with the single error ``command/header mismatch: --task``:
header.command.argv keeps the exact alias tokens while header.task_id holds the id the evaluator
resolved (eval_protocol.select_task_id). The validator now accepts the alias only when it resolves
to header.task_id with the command's own --vessel.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import validate_cert_v3 as V  # noqa: E402

ICEBERG_BB = "Isaac-USV-Iceberg-BlueBoat-Journal-Direct-v1"


def header(task_id=ICEBERG_BB, journal_task="iceberg"):
    return {"task_id": task_id, "eval_seed": 42, "level": 0, "num_envs": 16, "episodes_requested": 16,
            "overrides": {}, "resolved_config": {"seed": 42, "eval_level": 0, "scene": {"num_envs": 16}},
            "runtime_paths": {}, "suite_presets": {}, "checkpoint": {"path": None},
            "journal": {"task": journal_task, "carrier": "hazard_nav", "vehicle": "blueboat_v2"}}


def argv(task, *extra):
    return ["classical_planner_pid.py", "--task", task, *extra, "--num_envs", "16", "--episodes", "16",
            "--level", "0", "--eval-seed", "42"]


def task_errors(h, tokens):
    return [e for e in V.override_errors(h, tokens) if "--task" in e]


def test_alias_with_matching_vessel_is_accepted():
    assert task_errors(header(), argv("journal:iceberg", "--vessel", "blueboat")) == []


def test_full_id_still_accepted_and_wrong_id_refused():
    assert task_errors(header(), argv(ICEBERG_BB, "--vessel", "blueboat")) == []
    assert task_errors(header(), argv("Isaac-USV-Reach-BlueBoat-Journal-Direct-v1")) == [
        "command/header mismatch: --task"]


def test_alias_with_the_other_vessel_is_refused():
    errs = task_errors(header(), argv("journal:iceberg", "--vessel", "wamv"))
    assert len(errs) == 1 and errs[0].startswith("command/header mismatch: --task")
    assert "WAMV" in errs[0] or "wamv" in errs[0].lower()


def test_alias_of_another_task_is_refused():
    errs = task_errors(header(), argv("journal:reach", "--vessel", "blueboat"))
    assert len(errs) == 1 and "resolves to Isaac-USV-Reach-BlueBoat" in errs[0]


def test_alias_without_vessel_or_unknown_task_is_refused():
    errs = task_errors(header(), argv("journal:iceberg"))
    assert len(errs) == 1 and "does not resolve" in errs[0]
    errs = task_errors(header(), argv("journal:nope", "--vessel", "blueboat"))
    assert len(errs) == 1 and "does not resolve" in errs[0]


def test_alias_against_a_contradicting_journal_block_is_refused():
    errs = task_errors(header(journal_task="reach"), argv("journal:iceberg", "--vessel", "blueboat"))
    assert len(errs) == 1 and "header.journal.task" in errs[0]


def test_non_journal_text_still_compared_literally():
    assert task_errors(header(task_id="Isaac-USV-Reach-v0", journal_task=None) | {"journal": None},
                       argv("Isaac-USV-Reach-v0")) == []
    assert task_errors(header(task_id="Isaac-USV-Reach-v0") | {"journal": None},
                       argv("Isaac-USV-Reach-v1")) == ["command/header mismatch: --task"]
