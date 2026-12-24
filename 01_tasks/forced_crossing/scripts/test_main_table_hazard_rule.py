"""A09 step 4: main-table hazard rule (journal_config.MAIN_TABLE_HAZARD_EXCLUSIONS) and the evaluator skip.
Run: python -B -m pytest -q scripts/test_main_table_hazard_rule.py"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import eval_protocol as EP  # noqa: E402
import reference_environment as RE  # noqa: E402
from tasks._shared.conditions import journal_config as JC  # noqa: E402

BOTH = ("reach", "path_following", "path_hazard", "scatter", "ring", "iceberg")
HARBOUR_REASON = "harbour: no intruder / no appearing obstacle in the main table (owner 2026-11-28)"


def resolved(tokens):
    return JC.resolve_from_tokens(list(tokens), seed=11001)


def test_rule_table_matches_owner_decision():
    for task in ("station_keeping", "docking", "fortress", "harbour_mission"):
        assert {f for f, _ in JC.main_table_hazard_exclusions(task, resolved(["dynamic=D2", "appearing=D2"]))} \
            == {"dynamic", "appearing"}
    for task in ("moving_basin", "forced_crossing"):
        assert [f for f, _ in JC.main_table_hazard_exclusions(task, resolved(["dynamic=D2"]))] == ["dynamic"]
        assert JC.main_table_hazard_exclusions(task, resolved(["appearing=D2"])) == []
    for task in BOTH:
        assert JC.main_table_hazard_exclusions(task, resolved(["dynamic=D3", "appearing=D3"])) == []
    assert JC.main_table_hazard_exclusions("docking", resolved(["waves=D2"])) == []      # other suites untouched
    assert JC.main_table_hazard_exclusions("docking", resolved([])) == []


def _args(tmp_path, task, tokens, purpose):
    return SimpleNamespace(journal_task_info={"task_id": "Isaac-USV-x-BlueBoat-Journal-Direct-v1", "journal_task": task,
                                              "vessel": "blueboat"},
                           suite=list(tokens), suite_file=None, eval_seed=11001, level=0,
                           seed_registration={"purpose": purpose}, out=str(tmp_path / "cell.json"))


def test_official_excluded_cell_is_skipped_with_a_record(tmp_path):
    args = _args(tmp_path, "fortress", ["appearing=D2"], "final_test")
    with pytest.raises(EP.CellSkipped) as info:
        EP.main_table_hazard_preflight(args)
    assert info.value.code == EP.CELL_SKIPPED_EXIT_CODE
    rec = json.loads((tmp_path / "cell.json").read_text(encoding="utf-8"))
    assert rec["schema"] == EP.CELL_SKIPPED_SCHEMA and rec["skipped"] is True and rec["rule"] == JC.MAIN_TABLE_HAZARD_RULE
    assert [r["family"] for r in rec["reasons"]] == ["appearing"] and rec["journal_task"] == "fortress"
    with pytest.raises(EP.OverrideError):                       # never overwritten
        EP.main_table_hazard_preflight(_args(tmp_path, "fortress", ["appearing=D2"], "final_test"))


def test_dynamic_d1_d2_excluded_on_every_task_v2():
    """Owner decision 2026-11-26 (总待办 1.4, notebook #130 / #133): intruder D1 / D2 not in the main table, every task,
    both vessels; D3 / D4 and the appearing family unchanged; dose definitions untouched."""
    assert JC.MAIN_TABLE_HAZARD_RULE == "main_table_hazard_tasks_v3"
    want = "not run: intruder release beyond sensor range (owner 11-26)"
    for task in BOTH:
        for dose in (1, 2):
            assert JC.main_table_hazard_exclusions(task, resolved(["dynamic=D%d" % dose])) == [("dynamic", want)]
            assert JC.main_table_hazard_cell_reason(task, "dynamic", dose) == want
            assert JC.main_table_hazard_cell_reason(task, "appearing", dose) is None
            assert JC.main_table_hazard_exclusions(task, resolved(["appearing=D%d" % dose])) == []
        for dose in (0, 3, 4):
            assert JC.main_table_hazard_cell_reason(task, "dynamic", dose) is None
        assert JC.main_table_hazard_exclusions(task, resolved(["dynamic=D4"])) == []
        # stacked: only the dynamic family is named
        got = JC.main_table_hazard_exclusions(task, resolved(["dynamic=D1", "appearing=D2"]))
        assert got == [("dynamic", want)]
    # the per-task rule keeps its own reason (it wins over the per-dose rule)
    assert JC.main_table_hazard_cell_reason("docking", "dynamic", 1) == JC.MAIN_TABLE_HAZARD_EXCLUSIONS["docking"]["dynamic"]
    assert JC.main_table_hazard_cell_reason("moving_basin", "appearing", 1) is None
    # dose definitions unchanged: the stack still resolves D1 / D2 as before (only the cell is skipped)
    r = resolved(["dynamic=D1"])
    assert r.dynamic_enabled and int(r.dynamic_dose) == 1


def test_official_dynamic_d2_cell_is_skipped_with_the_owner_reason(tmp_path):
    for vessel in ("blueboat", "wamv"):
        args = _args(tmp_path / vessel, "reach", ["dynamic=D2"], "final_test")
        args.journal_task_info["vessel"] = vessel
        with pytest.raises(EP.CellSkipped):
            EP.main_table_hazard_preflight(args)
        rec = json.loads((tmp_path / vessel / "cell.json").read_text(encoding="utf-8"))
        assert rec["skipped"] is True and rec["rule"] == "main_table_hazard_tasks_v3" and rec["vessel"] == vessel
        assert rec["reasons"] == [{"family": "dynamic",
                                   "reason": "not run: intruder release beyond sensor range (owner 11-26)"}]


def test_harbour_has_no_intruder_and_no_appearing_v3(tmp_path):
    """Owner decision 2026-11-28 (史进): harbour mission, both families, every dose, both vessels; rule name v3; the
    other tasks keep their v2 answers (BOTH: appearing D1..D4 and dynamic D3 / D4 still offered)."""
    assert JC.MAIN_TABLE_HAZARD_RULE == "main_table_hazard_tasks_v3"
    assert JC.MAIN_TABLE_HAZARD_EXCLUSIONS["harbour_mission"] == {"dynamic": HARBOUR_REASON,
                                                                  "appearing": HARBOUR_REASON}
    for dose in (1, 2, 3, 4):
        for family in ("dynamic", "appearing"):
            assert JC.main_table_hazard_cell_reason("harbour_mission", family, dose) == HARBOUR_REASON
            assert JC.main_table_hazard_exclusions("harbour_mission", resolved(["%s=D%d" % (family, dose)])) \
                == [(family, HARBOUR_REASON)]
        for task in BOTH:
            assert JC.main_table_hazard_cell_reason(task, "appearing", dose) is None
            if dose >= 3:
                assert JC.main_table_hazard_cell_reason(task, "dynamic", dose) is None
    assert JC.main_table_hazard_cell_reason("harbour_mission", "dynamic", 0) is None
    assert JC.main_table_hazard_exclusions("harbour_mission", resolved([])) == []
    assert JC.main_table_hazard_exclusions("harbour_mission", resolved(["waves=D2"])) == []
    for vessel in ("blueboat", "wamv"):
        for family in ("dynamic", "appearing"):
            args = _args(tmp_path / vessel / family, "harbour_mission", ["%s=D3" % family], "final_test")
            args.journal_task_info["vessel"] = vessel
            with pytest.raises(EP.CellSkipped):
                EP.main_table_hazard_preflight(args)
            rec = json.loads((tmp_path / vessel / family / "cell.json").read_text(encoding="utf-8"))
            assert rec["rule"] == "main_table_hazard_tasks_v3" and rec["journal_task"] == "harbour_mission"
            assert rec["reasons"] == [{"family": family, "reason": HARBOUR_REASON}]


OCTOBER_ALLSUITES = ["waves=D1", "wind=D1", "current=D1", "actuator=D1", "perception=D1", "dynamic=D1"]


def test_all_suites_stack_is_skipped_whole_with_an_explicit_message(tmp_path, capsys):
    """D01 blocker (2026-11-27): the October 'all suites' stack carries intruder D1, so every main-table cell of it is
    skipped as a whole; the record and the message name the components that go unrun with it."""
    for task in BOTH + ("station_keeping", "docking", "fortress", "moving_basin", "forced_crossing", "harbour_mission"):
        args = _args(tmp_path / task, task, OCTOBER_ALLSUITES, "final_test")
        with pytest.raises(EP.CellSkipped):
            EP.main_table_hazard_preflight(args)
        rec = json.loads((tmp_path / task / "cell.json").read_text(encoding="utf-8"))
        whole = rec["stack_skipped_whole"]
        assert [r["family"] for r in rec["reasons"]] == ["dynamic"]
        assert whole["excluded_components"] == ["dynamic=D1"]
        assert sorted(whole["components_not_run_with_it"]) == sorted(t for t in rec["tokens"] if t != "dynamic=D1")
        # the resolved stack expands the actuator / perception shorthands: 4 + 4 axes + waves, wind, current = 11
        assert len(whole["components_not_run_with_it"]) == 11 and "waves=D1" in whole["components_not_run_with_it"]
        out = capsys.readouterr().out
        assert "WHOLE STACK SKIPPED" in out and "dynamic=D1" in out and "owner decision" in out
    # the same stack without the intruder is offered (not skipped) on every task
    for task in BOTH + ("station_keeping", "docking", "fortress", "moving_basin", "forced_crossing", "harbour_mission"):
        args = _args(tmp_path / ("no_dyn_" + task), task, OCTOBER_ALLSUITES[:-1], "final_test")
        EP.main_table_hazard_preflight(args)
        assert args.main_table_hazard_exclusion is None


def test_single_family_skip_record_has_no_stack_block(tmp_path):
    args = _args(tmp_path, "reach", ["dynamic=D1"], "final_test")
    with pytest.raises(EP.CellSkipped):
        EP.main_table_hazard_preflight(args)
    assert "stack_skipped_whole" not in json.loads((tmp_path / "cell.json").read_text(encoding="utf-8"))
    assert EP._token_family("journal.combo.wave_wind.D2") == "combo"
    assert EP._token_family("actuator.cap=D2") == "actuator" and EP._token_family("journal.waves.D2") == "waves"


def test_offered_and_diagnostic_cells_proceed(tmp_path):
    args = _args(tmp_path, "reach", ["dynamic=D3"], "final_test")
    EP.main_table_hazard_preflight(args)
    assert args.main_table_hazard_exclusion is None and not (tmp_path / "cell.json").exists()
    args = _args(tmp_path, "docking", ["dynamic=D2"], RE.DIAGNOSTIC_PURPOSE)
    EP.main_table_hazard_preflight(args)
    assert args.main_table_hazard_exclusion["skipped"] is False and not (tmp_path / "cell.json").exists()
