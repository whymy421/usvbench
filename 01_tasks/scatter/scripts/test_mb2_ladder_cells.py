"""D01 (owner 2026-11-27): the moving basin v2 ladder cells (dynamic=D1..D4 on calm water, version 2) are offered by the
evaluator's main-table preflight; everything else keeps the main-table rule (main_table_hazard_tasks_v3 since the
owner's 2026-11-28 harbour decision).
Run: python -B -m pytest -q scripts/test_mb2_ladder_cells.py"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import eval_protocol as EP  # noqa: E402
from tasks._shared.conditions import journal_config as JC  # noqa: E402

MB_ENV = "USVBENCH_MOVING_BASIN_VERSION"


def resolved(tokens):
    return JC.resolve_from_tokens(list(tokens), seed=41041)


def _args(tmp_path, task, tokens, purpose="final_test"):
    return SimpleNamespace(journal_task_info={"task_id": "Isaac-USV-x-BlueBoat-Journal-Direct-v1", "journal_task": task,
                                              "vessel": "blueboat"},
                           suite=list(tokens), suite_file=None, eval_seed=41041, level=0,
                           seed_registration={"purpose": purpose}, out=str(tmp_path / "cell.json"))


def test_ladder_offered_on_version_2_only(monkeypatch):
    monkeypatch.delenv(MB_ENV, raising=False)
    for k in (1, 2, 3, 4):
        r = resolved(["dynamic=D%d" % k])
        assert [f for f, _ in JC.main_table_hazard_exclusions("moving_basin", r)] == ["dynamic"]     # v1 default
        assert JC.main_table_hazard_exclusions("moving_basin", r, moving_basin_version=1) != []
        assert JC.main_table_hazard_exclusions("moving_basin", r, moving_basin_version=2) == []
        assert JC.moving_basin_ladder_cell("moving_basin", r, 2) is True
    monkeypatch.setenv(MB_ENV, "2")
    for k in (1, 2, 3, 4):
        assert JC.main_table_hazard_exclusions("moving_basin", resolved(["dynamic=D%d" % k])) == []


def test_ladder_exemption_is_narrow(monkeypatch):
    monkeypatch.setenv(MB_ENV, "2")
    for tokens in (["dynamic=D3", "waves=D1"], ["dynamic=D2", "appearing=D1"], ["dynamic=D1", "current=D2"]):
        assert [f for f, _ in JC.main_table_hazard_exclusions("moving_basin", resolved(tokens))] == ["dynamic"]
        assert JC.moving_basin_ladder_cell("moving_basin", resolved(tokens)) is False
    # other tasks: the intruder rule is untouched under version 2
    for task in ("reach", "forced_crossing", "fortress", "docking"):
        assert JC.main_table_hazard_exclusions(task, resolved(["dynamic=D2"])) != []
        assert JC.moving_basin_ladder_cell(task, resolved(["dynamic=D2"])) is False
    assert JC.main_table_hazard_exclusions("moving_basin", resolved(["appearing=D2"])) == []
    assert JC.main_table_hazard_exclusions("moving_basin", resolved([])) == []
    # the cell-list helper (task, family, dose) keeps the main-table answer: ladder cells are listed separately
    assert JC.main_table_hazard_cell_reason("moving_basin", "dynamic", 3) is not None
    assert JC.MAIN_TABLE_HAZARD_RULE == "main_table_hazard_tasks_v3"


def test_evaluator_preflight_runs_ladder_and_still_skips_the_rest(tmp_path, monkeypatch):
    monkeypatch.setenv(MB_ENV, "2")
    for k in (1, 2, 3, 4):
        args = _args(tmp_path / ("L%d" % k), "moving_basin", ["dynamic=D%d" % k])
        EP.main_table_hazard_preflight(args)
        assert args.main_table_hazard_exclusion is None and not (tmp_path / ("L%d" % k) / "cell.json").exists()
    args = _args(tmp_path / "stack", "moving_basin", ["dynamic=D3", "waves=D1"])
    with pytest.raises(EP.CellSkipped):
        EP.main_table_hazard_preflight(args)
    assert json.loads((tmp_path / "stack" / "cell.json").read_text(encoding="utf-8"))["skipped"] is True
    monkeypatch.setenv(MB_ENV, "1")
    args = _args(tmp_path / "v1", "moving_basin", ["dynamic=D3"])
    with pytest.raises(EP.CellSkipped):
        EP.main_table_hazard_preflight(args)


def test_all_suites_no_intruder_offered_everywhere(tmp_path):
    """allsuites_no_intruder (owner 2026-11-27): the five always-on suites at D1, no intruder -> offered on all 12."""
    stack = ["waves=D1", "wind=D1", "current=D1", "actuator=D1", "perception=D1"]
    for task in ("reach", "path_following", "path_hazard", "scatter", "ring", "iceberg", "harbour_mission",
                 "station_keeping", "docking", "fortress", "moving_basin", "forced_crossing"):
        args = _args(tmp_path / task, task, stack)
        EP.main_table_hazard_preflight(args)
        assert args.main_table_hazard_exclusion is None
