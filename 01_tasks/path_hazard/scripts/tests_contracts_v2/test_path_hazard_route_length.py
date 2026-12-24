"""Fix 2026-11-26 (RESULT_path_hazard_route_length_20261126): the v-next referee's route length L of path_hazard.

Rule (= path_following, rescore_a03.py:21-26, 总待办 1.1 / A02 step 2): L = frozen deadline / 2 (dwell 0) = the layout's
L_nom, the time-equivalent length of the D4 witness route around the pillars (journal_layouts_v2.py:918-921); NOT the
bare polyline geodesic (4 x 16 s), which is shorter. A non-admitted D7 key has no assignment deadline in its record:
cert_v3 rebuilds the key's layout and uses its deadline only when the layout hash matches the record.

CPU only (numpy + torch, no Isaac). Run: python -B -m pytest -q scripts/tests_contracts_v2/test_path_hazard_route_length.py
"""
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
if "tasks.path_hazard" not in sys.modules:
    # namespace only: the package __init__ registers gymnasium envs (not installed on CPU test hosts);
    # same pattern as tasks/path_hazard/tests_journal/ph_fixtures._namespaces
    _pkg = ModuleType("tasks.path_hazard")
    _pkg.__path__ = [str(ROOT / "tasks" / "path_hazard")]
    sys.modules["tasks.path_hazard"] = _pkg

import cert_v3  # noqa: E402
from tasks._shared import journal_cfg_v2 as plans  # noqa: E402
from tasks._shared import journal_referee_vnext as referee  # noqa: E402
from tasks.path_hazard import path_hazard_journal as jph  # noqa: E402

DTC = plans.CONTROL_DT_S
TASK_ID = {"blueboat_v2": "Isaac-USV-PathHazard-BlueBoat-Journal-Direct-v1",
           "wamv_vrx_v2_opt1": "Isaac-USV-PathHazard-WAMVVRX-Journal-Direct-v1"}


def _header(vessel, levels=None):
    return {"task_id": TASK_ID[vessel], "vessel": vessel, "eval_seed": 42,
            "resolved_config": {"journal_geometry_tier": 2},
            "conditions": {"context": {"scenario_protocol_version": 2}},
            "suite_presets": {"journal_conditions": {"levels": dict(levels or {}), "combinations": []}}}


def test_route_length_is_the_frozen_deadline_rule_without_geodesic_fallback():
    assert referee.route_length(task="path_hazard", frozen_deadline_s=130.75) == (65.375, "frozen_deadline")
    # the same rule as path_following (dwell 0)
    assert referee.route_length(task="path_following", frozen_deadline_s=130.75) == (65.375, "frozen_deadline")
    # no frozen deadline: the polyline geodesic (64 m) is NOT a stand-in (it is shorter than L_nom)
    assert referee.route_length(task="path_hazard", route_geodesic_m=64.0) == (None, "missing")
    assert referee.route_length(task="reach", route_geodesic_m=64.0) == (64.0, "route_geodesic")


def test_runtime_and_episode_cap_follow_the_uncap_on_path_hazard():
    """RESULT_path_hazard_uncap_a11_20261126: the path_hazard env runs the deadline uncap like the other families
    (RUNTIME_CAP_FROZEN_TASKS is empty): cap = max(frozen, first control tick >= extreme time)."""
    assert referee.RUNTIME_CAP_FROZEN_TASKS == ()
    table = referee.load_table()
    frozen = 597.5666666666666
    length = frozen / 2.0
    u = referee.U_TOP_MPS["wamv"]
    # appearing D4 (k 3.4): extreme 449.7 s < frozen -> the frozen deadline, not extended
    cap, rec = referee.runtime_deadline_s(task="path_hazard", vessel="wamv_vrx_v2_opt1", frozen_deadline_s=frozen,
                                          components=[("appearing", 4)], table=table, control_dt_s=DTC)
    assert cap == frozen and rec["extended"] is False and rec["route_length_source"] == "frozen_deadline"
    assert abs(rec["extreme_time_s"] - 3.4 * length / u) < 1e-9 and "does not run" not in rec["rule"]
    # current D4 (k 5.3): extreme 701.0 s > frozen -> the first control tick at or after 1.2 x it (todo D01 margin)
    cap, rec = referee.runtime_deadline_s(task="path_hazard", vessel="wamv_vrx_v2_opt1", frozen_deadline_s=frozen,
                                          components=[("current", 4)], table=table, control_dt_s=DTC)
    extreme = 5.3 * length / u
    observed = referee.RUNTIME_MARGIN * extreme
    assert abs(rec["extreme_time_s"] - extreme) < 1e-9                   # the verdict line is the table extreme
    assert rec["extended"] is True and cap == referee.tick_ceil_s(observed, DTC)
    assert observed <= cap + 1e-9 and cap - DTC < observed and cap > frozen + 100.0
    # env cfg cap: 1.2 x the largest table extreme on the plan's longest route budget
    cap_cfg = referee.episode_cap_s(task="path_hazard", vessel="wamv_vrx_v2_opt1", max_deadline_s=frozen, table=table,
                                    control_dt_s=DTC)
    kmax = referee.k_extreme_max("path_hazard", table)
    assert cap_cfg == referee.tick_ceil_s(referee.RUNTIME_MARGIN * kmax * length / u, DTC) >= cap
    # BlueBoat (U 3.0 m/s): k_max / U < 2 / (1 m/s), but 1.2 k_max / U > 2 -> past the frozen deadline with the margin
    assert kmax / referee.U_TOP_MPS["blueboat"] < 2.0 < referee.RUNTIME_MARGIN * kmax / referee.U_TOP_MPS["blueboat"]
    assert referee.episode_cap_s(task="path_hazard", vessel="blueboat_v2", max_deadline_s=140.0, table=table,
                                 control_dt_s=DTC) == referee.tick_ceil_s(
        referee.RUNTIME_MARGIN * kmax * 70.0 / referee.U_TOP_MPS["blueboat"], DTC)


@pytest.mark.parametrize("vessel", ["blueboat_v2", "wamv_vrx_v2_opt1"])
def test_L_against_the_layout_generator(vessel):
    """Pool keys of the main table (seed 42, tier 2): L = deadline / 2 is L_nom to the 1/60 s rounding, the deadline
    being ceil(2 L_nom / 1.0 m/s) on the control grid; L_nom is longer than the 4 x 16 s polyline (detours)."""
    for env in range(4):
        layout = jph.journal_layout(vessel, 2, 42, env, 0, protocol_version=2)
        length, source = referee.route_length(task="path_hazard", frozen_deadline_s=layout.deadline_s)
        assert source == "frozen_deadline"
        assert 0.0 <= length - layout.nominal_route_length_m <= 0.5 * DTC + 1e-9
        pts = jph.route_points(layout)
        polyline = sum(math.hypot(*(pts[i + 1] - pts[i])) for i in range(len(pts) - 1))
        assert abs(polyline - 4 * 16.0 * float(layout.params["length_scale"])) < 1e-6
        assert layout.nominal_route_length_m > polyline


def test_non_admitted_record_gets_the_hash_checked_layout_deadline():
    """A real non-admitted record (B03_certs_20261126 b03_classical_path_hazard_wamv_calm.json, env 14 ep 0: no
    assignment deadline_s; layout hash pinned from that certificate). Rebuilt deadline 597.5667 s -> L 298.783 m."""
    record = {"env": 14, "ep": 0, "success": True, "tts_s": 133.23333740234375, "episode_elapsed_s": 133.25,
              "route_geodesic_m": 286.5865478515625, "conditions": {"schema": "x"},
              "dynamic_hazards": {"payload": {"assignment": {"admitted": False, "dose": 0}}},
              "scenario_hashes": {"layout": "c845770b432d55f466215f9e1300e299a587d4087e4c2d1183395431878b8581"}}
    unverified = []
    v = cert_v3.referee_vnext_fields(record, _header("wamv_vrx_v2_opt1"), unverified)
    assert unverified == []
    assert v["frozen_deadline_source"] == "journal_layout (hash-checked)"
    assert abs(v["frozen_deadline_s"] - 597.5666666666666) < 1e-9
    assert v["route_length_source"] == "frozen_deadline" and abs(v["route_length_m"] - 298.78333333333333) < 1e-9
    td = v["route_length_m"] / referee.U_TOP_MPS["wamv"]
    assert abs(v["standard_time_s"] - 1.5 * td) < 1e-9 and abs(v["extreme_time_s"] - 2.6 * td) < 1e-9
    assert v["on_time"] is True and v["success_vnext"] is True
    assert v["episode_runtime_cap_s"] == v["frozen_deadline_s"]           # calm: extreme 343.9 s < frozen deadline
    # a layout hash that does not match: no deadline, no verdict, a note (never a guessed length)
    bad = dict(record, scenario_hashes={"layout": "0" * 64})
    unverified = []
    v = cert_v3.referee_vnext_fields(bad, _header("wamv_vrx_v2_opt1"), unverified)
    assert v["route_length_source"] == "missing" and v["success_vnext"] is None and v["standard_time_s"] is None
    assert any("differs from the record" in u for u in unverified)


def test_admitted_record_uses_the_assignment_deadline():
    record = {"env": 2, "ep": 0, "success": True, "tts_s": 28.816667556762695, "episode_elapsed_s": 28.83,
              "conditions": {"schema": "x"}, "dynamic_hazards": {"payload": {"assignment": {"deadline_s": 130.75}}}}
    v = cert_v3.referee_vnext_fields(record, _header("blueboat_v2", {"dynamic": 4}), [])
    assert v["frozen_deadline_source"] == "d7_assignment" and v["route_length_m"] == 65.375
    td = 65.375 / referee.U_TOP_MPS["blueboat"]
    assert abs(v["extreme_time_s"] - 3.0 * td) < 1e-9 and v["k_extreme_source"] == "dynamic_D4"
    assert v["on_time"] is True
