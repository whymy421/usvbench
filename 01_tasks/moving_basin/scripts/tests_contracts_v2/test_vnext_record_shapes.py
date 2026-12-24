"""Fix 2026-11-26: the v-next referee reads the success and the time of EVERY record shape (CPU only, no Isaac).

RESULT_realsea_normal_day_20261126 item 1: hazard_nav records (classical_planner_pid / eval_mppi / eval_v6_frozen ...)
carry no journal_contract group and their time is the record's ``tts_s``; the old reader looked only for
``journal_episode_results.time_to_success`` / a top-level ``time_to_success`` and judged every success a failure,
silently (RSN 640/640). The fixture holds one REAL record per shape taken from local certificates (see each sample's
``source`` / ``source_sha256``; built by reward_audit_20261112/vnext_field_fix_20261126/build_fixture.py) with the
verdict computed there BY HAND from the rule, not by cert_v3.

Run: python -B -m pytest -q scripts/tests_contracts_v2/test_vnext_record_shapes.py
"""
import copy
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import cert_v3  # noqa: E402
import validate_cert_v3  # noqa: E402
from tasks._shared import journal_referee_vnext as referee  # noqa: E402

FIXTURE = json.loads(Path(__file__).with_name("fixture_vnext_record_shapes_20261126.json").read_text(encoding="utf-8"))
SAMPLES = {s["name"]: s for s in FIXTURE["samples"]}


def category(v):
    if v.get("verdict_invalid"):
        return "invalid"
    if v.get("success_vnext") is None:
        return None
    if v["on_time"]:
        return "on_time"
    if v["late"]:
        return "late"
    return "fail"


def judge(sample, record=None):
    unverified = []
    v = cert_v3.referee_vnext_fields(copy.deepcopy(record or sample["record"]), sample["header"], unverified)
    return v, unverified


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_every_real_record_shape_is_judged_as_by_hand(name):
    s = SAMPLES[name]
    v, unverified = judge(s)
    assert category(v) == s["expected"]["verdict"], (name, v)
    for key in ("standard_time_s", "extreme_time_s"):
        if key in s["expected"]:
            assert abs(v[key] - s["expected"][key]) < 1e-9, (name, key)
    if s["expected"]["verdict"] != "invalid":
        assert not any("INVALID" in u for u in unverified), unverified
    rec = s["record"]
    if s["task"] != "station_keeping" and rec.get("success") is True:
        # a successful record ALWAYS yields its time (never the pre-fix null) and names where it came from
        assert v["outcome_source"]["time"] is not None
        if s["expected"]["verdict"] is not None:
            assert v["actual_time_s"] is not None and v["actual_time_s"] > 0.0


def test_sources_per_shape():
    v, _ = judge(SAMPLES["rsn_reach_pid_on_time"])                    # classical_planner_pid, hazard_nav
    assert v["outcome_source"] == {"success": "record.success", "time": "record.tts_s"}
    assert abs(v["actual_time_s"] - SAMPLES["rsn_reach_pid_on_time"]["record"]["tts_s"]) < 1e-12
    v, _ = judge(SAMPLES["b03_mppi_reach_wamv_appD4_late"])            # eval_mppi
    assert v["outcome_source"] == {"success": "record.success", "time": "record.tts_s"}
    v, _ = judge(SAMPLES["ppo_iceberg_bb_appD4_late"])                 # learned policy
    assert v["outcome_source"] == {"success": "record.success", "time": "record.tts_s"}
    v, _ = judge(SAMPLES["rsn_path_following_pid_on_time"])            # contract twin
    assert v["outcome_source"] == {"success": "journal_contract.journal_episode_results.episode_success",
                                   "time": "journal_contract.journal_episode_results.time_to_success"}
    v, _ = judge(SAMPLES["cpu_harbour_fail"])                          # harbour: journal_contract_record only
    assert v["outcome_source"]["success"] == "journal_contract.journal_contract_record.episode_success"
    v, _ = judge(SAMPLES["b03_mppi_path_hazard_bb_calm_None"])         # path_hazard: L = frozen deadline / 2 (fix
    assert v["outcome_source"]["time"] == "record.tts_s" and v["route_length_source"] == "frozen_deadline"  # 11-26)


def test_the_pre_fix_silent_failure_is_gone_and_the_validator_flags_old_records():
    s = SAMPLES["rsn_reach_pid_on_time"]
    stored = s["record"]["referee_vnext"]                              # written on the 4080 by the pre-fix reader
    assert stored["success_vnext"] is False and stored["actual_time_s"] is None
    old = dict(s["record"])
    assert validate_cert_v3.referee_vnext_record_errors(old, "r: ")    # the silent signature is an error now
    v, _ = judge(s)
    new = dict(s["record"], referee_vnext=v)
    assert validate_cert_v3.referee_vnext_record_errors(new) == []
    # a genuine failure (collision) keeps its failure and is no validator error
    f = SAMPLES["rsn_forced_crossing_pid_fail"]
    v, _ = judge(f)
    assert v["success_vnext"] is False and v["actual_time_s"] == f["record"]["episode_elapsed_s"]
    assert validate_cert_v3.referee_vnext_record_errors(dict(f["record"], referee_vnext=v)) == []


@pytest.mark.parametrize("name", ["rsn_reach_pid_on_time", "b03_mppi_reach_wamv_appD4_late",
                                  "rsn_path_following_pid_on_time"])
def test_success_without_any_time_fails_loudly(name):
    s = SAMPLES[name]
    rec = copy.deepcopy(s["record"])
    rec["tts_s"] = None
    for group in (rec.get("journal_contract") or {}).values():
        if isinstance(group, dict) and "time_to_success" in group:
            group["time_to_success"] = None
    v, unverified = judge(s, rec)
    assert v["verdict_invalid"] and "success but no finite time" in v["verdict_invalid"]
    assert v["success_vnext"] is None and v["on_time"] is None and v["late"] is None and v["time_score"] is None
    assert any("INVALID" in u for u in unverified)
    errors = validate_cert_v3.referee_vnext_record_errors(dict(rec, referee_vnext=v))
    assert errors and "invalid" in errors[0]
    rec["tts_s"] = float("nan")                                        # a NaN is no time either
    v, _ = judge(s, rec)
    assert v["verdict_invalid"]


def test_judge_refuses_a_success_without_a_time():
    base = dict(task="reach", vessel="blueboat", route_length_m=30.0, k_std=1.5, k_ext=2.6, frozen_deadline_s=60.0,
                success=True, episode_elapsed_s=12.0)
    for bad in (None, float("nan"), float("inf")):
        with pytest.raises(referee.RefereeInputError):
            referee.judge(time_to_success_s=bad, **base)
    assert referee.judge(**dict(base, success=False), time_to_success_s=None)["success_vnext"] is False


def test_older_time_spellings_are_read_in_order_and_named():
    s = SAMPLES["b03_pid_iceberg_bb_calm_on_time"]
    t = s["record"]["tts_s"]
    for field in ("time_to_success_s", "time_to_finish_s", "time_to_success"):
        rec = copy.deepcopy(s["record"])
        rec.pop("tts_s")
        rec[field] = t
        v, _ = judge(s, rec)
        assert category(v) == "on_time" and v["outcome_source"]["time"] == "record." + field


def test_contract_twin_disagreeing_with_the_record_is_invalid_not_guessed():
    s = SAMPLES["rsn_path_following_pid_on_time"]
    rec = copy.deepcopy(s["record"])
    rec["success"] = False                                             # record vs contract episode_success
    rec["tts_s"] = None
    v, _ = judge(s, rec)
    assert v["verdict_invalid"] and "differs from the record success" in v["verdict_invalid"]
    rec = copy.deepcopy(s["record"])
    rec["tts_s"] = rec["tts_s"] + 0.5                                  # record time vs contract time
    v, _ = judge(s, rec)
    assert v["verdict_invalid"] and "time_to_success" in v["verdict_invalid"]
    rec = copy.deepcopy(s["record"])
    rec["tts_s"] = rec["tts_s"] + 0.5e-3                               # float32 copy noise is fine
    v, _ = judge(s, rec)
    assert v["verdict_invalid"] is None and category(v) == "on_time"


@pytest.mark.parametrize("name,group", [("cpu_docking_fail", "journal_episode_results"),
                                        ("cpu_harbour_fail", "journal_contract_record")])
def test_docking_and_harbour_success_variants_of_the_real_records(name, group):
    """DERIVED from the real failure records (no local docking / harbour success record exists): the contract
    group and the record are both set to a success at 0.9 x standard (on time) and between standard and extreme
    (late)."""
    s = SAMPLES[name]
    std, ext = s["expected"]["standard_time_s"], s["expected"]["extreme_time_s"]
    for t, want in ((0.9 * std, "on_time"), (0.5 * (std + ext), "late"), (ext + 1.0, "fail")):
        rec = copy.deepcopy(s["record"])
        rec["journal_contract"][group].update(episode_success=True, time_to_success=t)
        rec.update(success=True, tts_s=t)
        v, unverified = judge(s, rec)
        assert category(v) == want, (name, t, v)
        assert v["outcome_source"] == {"success": "journal_contract.%s.episode_success" % group,
                                       "time": "journal_contract.%s.time_to_success" % group}
        assert not any("INVALID" in u for u in unverified)


def test_station_keeping_vnext_fields_shape_from_the_code():
    """UNVERIFIED against a real record (no B02 certificate is local): the rule-1.2 fields exactly as
    tasks/station_keeping/journal_station.py:1453-1459 writes them, on the real v1 station record."""
    s = SAMPLES["cpu_station_v1_invalid"]
    v, unverified = judge(s)
    assert v["verdict_invalid"] and "station_vnext" in v["verdict_invalid"] and any("INVALID" in u for u in unverified)
    deadline = s["record"]["journal_contract"]["journal_episode_results"]["deadline_s"]
    td = (deadline - 80.0) / 2.0 / referee.U_TOP_MPS[referee.vessel_key(s["header"]["vessel"])]
    for t, want in ((1.2 * td + 80.0, "on_time"), (2.0 * td + 80.0, "late")):
        rec = copy.deepcopy(s["record"])
        rec["journal_contract"]["journal_episode_results"].update(
            station_vnext_first_entry_s=t - 80.0, station_vnext_settle_end_inside=True, station_vnext_hold_exit_s=None,
            station_vnext_hold_rms_error_m=0.3, station_vnext_success=True, station_vnext_decided_s=t,
            station_vnext_time_to_success_s=t)
        rec["success"] = False                                         # the legacy success is not the v-next one
        v, _ = judge(s, rec)
        assert category(v) == want, v
        rec["journal_contract"]["journal_episode_results"]["station_vnext_time_to_success_s"] = None
        v, _ = judge(s, rec)
        assert v["verdict_invalid"]


def test_fixture_covers_every_evaluator_shape():
    shapes = {s["shape"].split(":")[0] for s in SAMPLES.values()}
    assert {"hazard_nav", "path_following", "path_hazard", "docking", "harbour", "replay"} <= shapes
    verdicts = {s["expected"]["verdict"] for s in SAMPLES.values()}
    assert {"on_time", "late", "fail", "invalid", None} <= verdicts
    assert all(math.isfinite(s["record"]["tts_s"]) for s in SAMPLES.values()
               if s["record"].get("success") is True and "tts_s" in s["record"])
