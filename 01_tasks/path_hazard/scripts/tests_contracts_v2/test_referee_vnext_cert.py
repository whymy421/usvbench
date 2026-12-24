"""A02: certificate hook of the v-next referee (cert_v3.referee_vnext_fields), CPU only, no Isaac import.

Run: python -B -m pytest -q scripts/tests_contracts_v2/test_referee_vnext_cert.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import cert_v3  # noqa: E402
from tasks._shared import journal_referee_vnext as referee  # noqa: E402


def _record(task_fields, levels, **extra):
    out = {"env": 0, "ep": 0, "success": task_fields.get("episode_success"),
           "conditions": {"levels": levels}, "journal_contract": {"journal_episode_results": task_fields},
           "route_geodesic_m": None, "episode_elapsed_s": 50.0}
    out.update(extra)
    return out


REGISTERED = {  # every journal id registered in tasks/*/__init__.py (2026-11-26), both vessels
    "Dock": "docking", "HarborMission": "harbour_mission", "HazardCross": "forced_crossing",
    "HazardFortress": "fortress", "HazardMovingBasin": "moving_basin", "HazardRing": "ring",
    "HazardScatter": "scatter", "Iceberg": "iceberg", "PathFollow": "path_following",
    "PathHazard": "path_hazard", "Reach": "reach", "StationKeep": "station_keeping"}


def test_task_keys_cover_every_registered_journal_id():
    for name, key in REGISTERED.items():
        for vessel in ("BlueBoat", "WAMVVRX"):
            assert cert_v3.referee_task_key("Isaac-USV-%s-%s-Journal-Direct-v1" % (name, vessel)) == key, name
    assert cert_v3.referee_task_key("something-else") is None


def test_reach_late_success_with_current_d4_on_wamv_not_capped():
    """Deadline uncap (owner decision 2026-11-26): the extreme 5.3 td passes the frozen deadline 4.518 td and is
    NOT capped; a success between the frozen deadline and the extreme is late (option 甲 called it a failure)."""
    header = {"task_id": "Isaac-USV-Reach-WAMVVRX-Journal-Direct-v1", "vessel": "wamv_vrx"}
    deadline = 2.0 * 40.0                     # L = 40 m, frozen deadline 2 L / 1 m/s
    td = 40.0 / referee.U_TOP_MPS["wamv"]
    fields = {"episode_success": True, "time_to_success": 4.4 * td, "deadline_s": deadline}
    unverified = []
    v = cert_v3.referee_vnext_fields(_record(fields, {"current": 4}), header, unverified)
    assert unverified == []
    assert v["route_length_m"] == 40.0 and v["route_length_source"] == "frozen_deadline"
    assert v["k_extreme"] == 5.3 and v["k_extreme_source"] == "current_D4"
    assert v["extreme_capped"] is False and v["extreme_cap_applied"] is False
    assert v["extreme_exceeds_frozen_deadline"] is True and v["frozen_deadline_s"] == deadline
    assert abs(v["extreme_time_s"] - 5.3 * td) < 1e-9 and v["extreme_time_s"] > deadline
    assert v["late"] is True and v["success_vnext"] is True
    assert v["kext_table_sha256"] == referee.KEXT_TABLE_SHA256
    observed = referee.RUNTIME_MARGIN * v["extreme_time_s"]          # todo D01: the episode runs to 1.2 x the extreme
    assert v["episode_runtime_cap_s"] >= observed and v["episode_runtime_cap_s"] - 1 / 60 < observed
    # a success after the frozen deadline but inside the extreme is late, not a failure
    fields = dict(fields, time_to_success=deadline + 5.0, deadline_s=v["episode_runtime_cap_s"])
    record = _record(fields, {"current": 4}, dynamic_hazards={"payload": {"assignment": {"deadline_s": deadline}}})
    v2 = cert_v3.referee_vnext_fields(record, header, [])
    assert v2["late"] is True and v2["success_vnext"] is True
    # the twin ran to the runtime cap (contract deadline_s = the cap): L still comes from the frozen D7 deadline
    assert v2["route_length_m"] == 40.0 and v2["frozen_deadline_s"] == deadline
    assert v2["contract_deadline_s"] == v["episode_runtime_cap_s"]
    # todo D01: a success inside the runtime margin (extreme < t <= 1.2 x extreme) is OBSERVED, and still a failure
    t_beyond = 0.5 * (v["extreme_time_s"] + observed)
    fields = dict(fields, time_to_success=t_beyond)
    v3 = cert_v3.referee_vnext_fields(_record(fields, {"current": 4}, dynamic_hazards={
        "payload": {"assignment": {"deadline_s": deadline}}}), header, [])
    assert v3["actual_time_s"] == t_beyond and t_beyond < v3["episode_runtime_cap_s"]
    assert v3["late"] is False and v3["on_time"] is False and v3["success_vnext"] is False
    assert v3["time_score"] == 0.0


def test_station_keeping_uses_rule_12_fields():
    header = {"task_id": "Isaac-USV-StationKeep-BlueBoat-Journal-Direct-v1", "vessel": "blueboat_v2"}
    td = 50.0 / referee.U_TOP_MPS["blueboat"]
    fields = {"episode_success": False, "time_to_success": float("nan"), "deadline_s": 2 * 50.0 + 80.0,
              "station_vnext_success": True, "station_vnext_time_to_success_s": 1.2 * td + 80.0}
    v = cert_v3.referee_vnext_fields(_record(fields, {}), header, [])
    assert v["on_time"] is True and v["success_vnext"] is True     # legacy failure, rule-1.2 success


def test_levels_from_the_header_journal_stamp_like_real_certificates():
    """Real certificates (B02 / B03, 2026-11-26): the record 'conditions' block has no 'levels'; the levels are in
    header.suite_presets.journal_conditions."""
    td = 40.0 / referee.U_TOP_MPS["wamv"]
    fields = {"episode_success": True, "time_to_success": 4.4 * td, "deadline_s": 80.0}
    record = {"env": 0, "ep": 0, "success": True, "episode_elapsed_s": 50.0, "route_geodesic_m": None,
              "conditions": {"schema": "x", "parameters": {}, "context": {}},
              "journal_contract": {"journal_episode_results": fields}}
    header = {"task_id": "Isaac-USV-Reach-WAMVVRX-Journal-Direct-v1", "vessel": "wamv_vrx",
              "suite_presets": {"journal_conditions": {"levels": {"current": 4}, "combinations": []}}}
    unverified = []
    v = cert_v3.referee_vnext_fields(record, header, unverified)
    assert unverified == [] and v["k_extreme_source"] == "current_D4" and v["late"] is True
    header["suite_presets"]["journal_conditions"]["levels"] = {}                 # calm
    v = cert_v3.referee_vnext_fields(record, header, [])
    assert v["k_extreme_source"] == "calm" and v["success_vnext"] is not None


def test_hazard_nav_deadline_from_the_d7_assignment():
    """B03 certificates (2026-11-26): hazard_nav records carry no contract deadline_s; the frozen deadline is in
    dynamic_hazards.payload.assignment.deadline_s (179.7 s for a 89.85 m route)."""
    record = {"env": 0, "ep": 0, "success": True, "episode_elapsed_s": 60.0, "route_geodesic_m": 89.84466552734375,
              "conditions": {"schema": "x"},
              "dynamic_hazards": {"payload": {"assignment": {"deadline_s": 179.7}}},
              "journal_contract": {"journal_episode_results": {"episode_success": True, "time_to_success": 50.0}}}
    header = {"task_id": "Isaac-USV-Reach-WAMVVRX-Journal-Direct-v1", "vessel": "wamv_vrx",
              "suite_presets": {"journal_conditions": {"levels": {"dynamic": 4}}}}
    v = cert_v3.referee_vnext_fields(record, header, [])
    assert v["route_length_source"] == "frozen_deadline" and abs(v["route_length_m"] - 89.85) < 1e-9


def test_missing_inputs_are_flagged_not_guessed():
    unverified = []
    v = cert_v3.referee_vnext_fields(_record({"episode_success": True, "time_to_success": 5.0}, {}),
                                     {"task_id": "Isaac-USV-PathHazard-BlueBoat-Journal-Direct-v1", "vessel": "blueboat"},
                                     unverified)
    # path_hazard without a frozen deadline and without the layout key inputs (fix 2026-11-26: no geodesic stand-in)
    assert v["success_vnext"] is None and v["route_length_source"] == "missing"
    assert any("route length" in u for u in unverified)
    assert any("path_hazard frozen deadline" in u for u in unverified)
    unverified = []
    v = cert_v3.referee_vnext_fields(_record({}, {}), {"task_id": "nope", "vessel": "blueboat"}, unverified)
    assert v["verdict"] is None and unverified
