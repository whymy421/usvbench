"""A04 failure-mode program (definitions: PROPOSAL_safety_and_10k_20261125.md sections 2-3; 总待办 1.7 / 1.8).

Input: one episode trace (usvb-episode-trace-v1, record/usvtrace_core.py: columns t x y yaw u v r scorer_min_clearance_m
goal_x goal_y; outcome block) + its certificate record when the trace names a readable certificate.
Output per episode: the behaviour metrics and the outcome class (first-come: success / dangerous event / extreme time;
dangerous wins inside one control step), plus flags and "unknown" markers where the trace lacks a field.

Known limits of the v1 traces (fields for A06): no water-relative velocity (astern uses ground velocity; an
episode with a current suite is marked astern_basis = "ground_only_current_unknown"); clearance is the scorer's RUNNING
minimum (no per-step clearance); no contact normal speed; the last control step is not sampled; no hazard trigger flag.

A06 (2026-11-27): also reads usvb-episode-trace-v2 (T/scripts/usvb_trace.py, recorded inside the evaluators), which
closes those gaps: astern needs BOTH the ground and the water-relative surge below -0.03 U (总待办 1.7; basis
"ground_and_water"); clearance = per-step minimum of the referee input, the exact static and the physical-hazard
clearance (ghost targets reported apart, never a near miss); impact normal speed from the trace's first contact
event; the certificate record is embedded (contact_voided, outcome); route length / standard / extreme time from the
v-next referee fields when present, else the frozen deadline; hazard trigger and exposure columns. v1 traces are read
exactly as before (same columns, same numbers).

A04 fixes (2026-11-26, rule set "a04-2", the default; RESULT_A04_fixes_20261126.md). "a04-1" = the trial rules above,
kept verbatim in _metrics_a04_1 (select with --rules a04-1, metrics(..., rules="a04-1") or $USVB_FAILMODE_RULES):
  1. an episode cut short by the replay tool (termination TRUNCATED_BY_REPLAY) is class "evidence_incomplete", never
     safe failure / abnormal timeout; it enters the evidence-incomplete counter m (PROPOSAL section 1) unless a
     safety event (long astern) was already observed in it;
  2. station keeping: on time / late / fail only from the rule-1.2 referee fields (station_vnext_*; a = first entry,
     success settled at a + 80 s, k = a / t_d); without them (old referee) the timing is unknown - never the old
     time ratio, which is identically 2 U t_d / t_d = 6.0 under the old referee; hold failure codes from the same fields;
  3. near miss only on episodes without a collision / contact; v2 uses the per-step clearance incl. the terminal
     sample; a v1 trace with physical hazards present and no static near miss is "unknown" (v1 has no hazard
     clearance);
  4. circling progress = progress ALONG THE ROUTE (tracked projection on scene.route_xy, cumulative arc length) when
     the trace carries a route; otherwise the goal distance as before (basis column says which), restarted when the
     goal (segment) changes;
  5. added: astern sensitivity (dead band 0.02 / 0.03 / 0.05 U x gap bridging 0 / 0.5 s), stall split (physical
     hazard present / none), near-goal on route tasks (route completion >= 0.9), station-keeping hold failure,
     long astern "unknown" when a current suite has no water velocity (PROPOSAL 2.2), evidence-incomplete flag and
     safety_event (True / False / None) for the S interval.

A04 Q1 (2026-11-26, rule set "a04-3", the new default; RESULT_failmode_q1_obsframes_20261126.md): identical to a04-2
except circling progress AFTER THE ROUTE END. Once the tracked route projection has reached the route's end (latched
for the rest of the episode), the route arc length cannot grow any more, so the progress record is taken from the
distance to the GOAL CIRCLE (max(0, |p - goal| - scene.goal_radius_m)) instead. That distance record is tracked from
the start of the current goal (restarted at a goal change, like the a04-2 no-route branch), so a boat that misses the
circle by a few decimetres and swings round to enter keeps making records; a real orbit outside the circle does not.
a04-1 and a04-2 stay selectable and unchanged.

A04 audit fixes (2026-11-29, rule set "a04-4", the new default; GPT_code_audit_20261129.md items 4-5,
RESULT_audit_fixes_20261129.md; the previous file is kept as failmode.py.bak_20261129). a04-1..a04-3 unchanged.
  4. everything is judged on the samples up to the episode's EXTREME time (v-next; the D01 runs observe 1.2 x
     beyond it): a collision / out-of-bounds / contact / long astern / near miss / stall / circling after the limit
     enters neither the five classes nor the safety counts; it is listed in post_limit_events (a success after the
     limit is a failure, as the referee says). Traces without a v-next extreme time (v1, old referee) are not cut.
  5. owner rules 11-27 / 11-28 (总待办 last rows, 1.7, 1.8): astern breaks <= 0.5 s bridged (main rule) + the actual
     astern seconds; near miss at L/12, L/6, L/3 on encountered (2 L) not-hit episodes, missing clearance =
     clearance_missing (never "no near miss"); stopped decoupled from the class (any episode, several marks);
     circling = large absolute turning near the goal without progress (provisional), the old full same-direction
     turn elsewhere = circling_search (apart, no fault); S-sway candidate rule (provisional, vessel-scaled); progress
     on tasks without a route = obstacle-avoiding (geodesic grid) way to the goal (11-27 Q2) -> near_goal_flag;
     too_slow_flag (11-27 Q3; it was always empty because Q3 was unanswered when a04-2 was written).

usage: python -I -B failmode.py TRACE_ROOT OUT_PREFIX [--rules a04-1|a04-2|a04-3|a04-4]
       -> OUT_PREFIX.csv / .json / _summary.txt (never overwritten)
"""
import bisect
import os
import csv
import gzip
import json
import math
import sys
from pathlib import Path

# the v2 decoder lives with the recorder (pure Python, no torch)
TREE_SCRIPTS = Path(r"E:\Storage\Projects\D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work"
                    r"\g77dev_32\tree\scripts")
V2_FORMAT = "usvb-episode-trace-v2"

U_TOP = {"blueboat": 3.000326502719915, "wamv": 2.2589523496083515}
N_LONG_ASTERN_S = {"blueboat": 3.0, "wamv": 7.0}          # 总待办 1.7
ASTERN_DEADBAND = 0.03                                     # x U_top
STALL_FRACTION = 0.03                                      # x U_top, ground speed
CIRCLE_PROGRESS_L = 0.5                                    # reset the turn sum each 0.5 L of new progress
ROUTE_END_TOL_M = 1e-6                                     # a04-3: projection within this of the route end = passed it
DWELL_S = {"station_keeping": 80.0, "docking": 5.0, "harbour_mission": 5.0}
DANGEROUS = {"collision", "out_of_bounds", "capsize", "sinking", "airborne", "non_finite_state", "capsized"}
K_STD = {"fortress": 3.6}                                  # else 1.5
NEAR_MISS_REF_M = 0.20                                     # x length scale s (summary only; raw metres reported)
S_SCALE = {"blueboat": 1.0, "wamv": 4.477915}
_CERT_CACHE = {}

RULES = {"a04-1": "failmode-a04-1 (A04 trial 2026-11-26 + A06 v2 reader)",
         "a04-2": "failmode-a04-2 (A04 fixes 2026-11-26)",
         "a04-3": "failmode-a04-3 (A04 Q1 goal-circle progress after the route end 2026-11-26)",
         "a04-4": "failmode-a04-4 (GPT code audit 2026-11-29 items 4-5: extreme-time cut + owner rules 11-27/11-28)"}
DEFAULT_RULES = "a04-4"
RULES_ENV = "USVB_FAILMODE_RULES"
ASTERN_SENS_DEADBANDS = (0.02, 0.03, 0.05)                 # x U_top (PROPOSAL 2.2 sensitivity)
ASTERN_SENS_GAPS_S = (0.0, 0.5)                            # gap bridging (0 = main rule: split at every break)
NEAR_GOAL_FRACTION = 0.9                                   # PROPOSAL 3.5
SK_SETTLE_S, SK_HOLD_S = 20.0, 60.0                        # 总待办 1.2
HAZ_PHYSICAL_V1 = (1, 3)                                   # v1 item kinds: intruder, appearing
HAZ_PHYSICAL_V2 = 1 | 4                                    # v2 haz bits: intruder, appearing


def selected_rules(rules=None):
    value = rules or os.environ.get(RULES_ENV, "").strip() or DEFAULT_RULES
    if value not in RULES:
        raise ValueError("failmode rules must be one of %r, got %r" % (sorted(RULES), value))
    return value


def _decoder():
    want = os.environ.get("USVB_KREFIT_DECODER_SHA", "").strip()
    if want:                                   # KREFIT r4/r5: the decoder is a signed input; run the hashed bytes
        if "decoder" not in _KREFIT:
            import hashlib
            import types
            f = (TREE_SCRIPTS / "usvb_trace.py").resolve()
            raw = f.read_bytes()
            if hashlib.sha256(raw).hexdigest() != want:
                raise SystemExit("KREFIT: trace decoder %s is not the signed one (%s)" % (f, want))
            m = types.ModuleType("usvb_trace")
            m.__file__ = str(f)
            sys.modules["usvb_trace"] = m
            exec(compile(raw, str(f), "exec"), m.__dict__)
            _KREFIT["decoder"] = m.decode_trace
        return _KREFIT["decoder"]
    if str(TREE_SCRIPTS) not in sys.path:
        sys.path.append(str(TREE_SCRIPTS))
    import usvb_trace
    return usvb_trace.decode_trace


def load_trace(path):
    if os.environ.get("USVB_KREFIT_TRACES_SHA", "").strip():
        # KREFIT r5: read the bytes once, remember their sha256, decode exactly those bytes; main() checks the folder
        # total against the signed traces manifest before writing anything
        import hashlib
        raw = Path(path).read_bytes()
        h, key = hashlib.sha256(raw).hexdigest(), str(Path(path).resolve())
        seen = _KREFIT.setdefault("seen", {})
        if seen.setdefault(key, h) != h:
            raise SystemExit("KREFIT: %s changed between two reads" % path)
        doc = json.loads(gzip.decompress(raw))
        if doc.get("format") == V2_FORMAT:
            doc = _decoder()(doc)
        return doc
    with gzip.open(path) as handle:
        doc = json.loads(handle.read())
    if doc.get("format") == V2_FORMAT:
        doc = _decoder()(doc)
    return doc


def cert_record(doc):
    """(record dict or None, note). v2: the record embedded in the trace; v1: the trace's own certificate.
    Never raises (re-audit 6): a trace that is not an object, a certificate path that is not a string, a certificate
    that is not an object, a records field that is not a list or a record that is not an object is a note."""
    if not isinstance(doc, dict):
        return None, "trace is not an object"
    if doc.get("format") == V2_FORMAT and isinstance(doc.get("record"), dict):
        return doc["record"], None
    path = doc.get("certificate")
    if not path:
        return None, "trace names no certificate"
    if not isinstance(path, str):
        return None, "trace's certificate path is not a string"
    if path not in _CERT_CACHE:
        try:
            _CERT_CACHE[path] = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            _CERT_CACHE[path] = None
            return None, "certificate unreadable: %s" % type(exc).__name__
    cert = _CERT_CACHE[path]
    if cert is None:
        return None, "certificate unreadable"
    if not isinstance(cert, dict) or not isinstance(cert.get("records"), list):
        return None, "certificate malformed (not an object with a records list)"
    env, ep = doc.get("env"), doc.get("episode")
    for rec in cert["records"]:
        if isinstance(rec, dict) and rec.get("env") == env and rec.get("ep") == ep:
            return rec, None
    return None, "record env %s ep %s not in certificate" % (env, ep)


def runs(mask, dt):
    """[(start_index, length)] of True runs."""
    out, start = [], None
    for i, m in enumerate(mask + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i - start))
            start = None
    return out


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _min_or_none(values):
    vals = [q for q in values if q is not None]
    return min(vals) if vals else None


# ============================================================================ KREFIT switch (2026-12-09) ==
# Copy of FAILMODE_system_20261126/failmode.py (sha256 aea44ec8...b25e, a04-4 unchanged) with ONE addition: when
# $USVB_KREFIT_TABLE is set, every episode is judged with the extreme time of THAT k table instead of the recorded
# one. Off (variable unset) = byte-for-byte the same verdicts as the original. Needs $USVB_KREFIT_SHA (the table's
# pinned sha256) and $USVB_KREFIT_REFEREE_DIR (the folder of journal_referee_vnext.py, commit 47cbe60); a04-4 only.
# New limit = k_extreme(recorded referee_vnext.components, task, new table) x direct_run_time_s + dwell, the same
# function and inputs the D01 records were judged with (no named combination, as recorded). The trace's times block
# and the embedded record get the new extreme time, late, success_vnext, time score; on time is unchanged (k_std).
# An episode that ran out of time (termination "timeout") without a referee success before its recorded end, where
# the new limit lies AFTER that end, cannot be judged: class evidence_incomplete, reason censored_by_new_limit
# (a danger already seen keeps dangerous_terminal). Errors of the switch are fatal (never a silent old verdict).
KREFIT_ENV, KREFIT_SHA_ENV, KREFIT_REF_ENV = "USVB_KREFIT_TABLE", "USVB_KREFIT_SHA", "USVB_KREFIT_REFEREE_DIR"
_KREFIT = {}


def krefit_context():
    """None when the switch is off; else {"R": referee module, "table": new table, "old": v1 table}."""
    path = os.environ.get(KREFIT_ENV, "").strip()
    if not path:
        return None
    if "ctx" not in _KREFIT:
        pin = os.environ.get(KREFIT_SHA_ENV, "").strip()
        ref = os.environ.get(KREFIT_REF_ENV, "").strip()
        if not pin or not ref:
            raise SystemExit("KREFIT: %s and %s must be set with %s" % (KREFIT_SHA_ENV, KREFIT_REF_ENV, KREFIT_ENV))
        # r2 (GPT r2 must-fix 3): the referee module must be the pinned copy
        import hashlib
        ref_py = os.path.join(ref, "journal_referee_vnext.py")
        raw = open(ref_py, "rb").read()
        got = hashlib.sha256(raw).hexdigest()
        if got != KREFIT_REFEREE_SHA:
            raise SystemExit("KREFIT: %s sha256 %s != pinned %s" % (ref_py, got, KREFIT_REFEREE_SHA))
        # r5: run exactly the bytes that were hashed (no second read through import)
        import types
        R = types.ModuleType("journal_referee_vnext")
        R.__file__ = os.path.abspath(ref_py)
        sys.modules["journal_referee_vnext"] = R
        exec(compile(raw, R.__file__, "exec"), R.__dict__)
        _KREFIT["ctx"] = {"R": R, "table": R.load_table(path, expected_sha256=pin), "old": R.load_table()}
    return _KREFIT["ctx"]


KREFIT_REFEREE_SHA = "7a67b39c02e87372594914832bd2baf64369888bdf979f0c73c0e0ee62ed009b"   # commit 47cbe60
KREFIT_CERT_ENV = "USVB_KREFIT_CERT"
KREFIT_CHECK_RV = ("task", "direct_run_time_s", "standard_time_s", "extreme_time_s", "components", "actual_time_s",
                   "time_ratio_k", "on_time", "late", "success_vnext", "k_extreme", "not_applicable")
KREFIT_CHECK_REC = ("success", "tts_s", "episode_elapsed_s", "termination_reason", "terminated", "truncated")


def krefit_combinations(components, table):
    """r7: names from table['named_combination_components'] whose sorted component list equals this episode's
    recorded referee_vnext.components (exact match; a table without the field gives none)."""
    have = sorted(str(c) for c in (components or []))
    named = table.get("named_combination_components") or {}
    unknown = set(named) - set(table.get("k_extreme_named_combinations") or {})
    if unknown:
        raise SystemExit("KREFIT: named_combination_components without a value: %s" % sorted(unknown))
    return tuple(sorted(n for n, lst in named.items() if have and sorted(str(c) for c in lst) == have))


def krefit_cert_records():
    """{(env, ep): record} of the certificate the caller selected ($USVB_KREFIT_CERT, required with the switch)."""
    if "cert" not in _KREFIT:
        import hashlib
        path = os.environ.get(KREFIT_CERT_ENV, "").strip()
        want = os.environ.get("USVB_KREFIT_CERT_SHA", "").strip()
        if not path or not want:
            raise SystemExit("KREFIT: %s and USVB_KREFIT_CERT_SHA must be set with the switch" % KREFIT_CERT_ENV)
        raw = Path(path).read_bytes()               # r5: parse exactly the bytes that were checked
        if hashlib.sha256(raw).hexdigest() != want:
            raise SystemExit("KREFIT: certificate %s is not the manifested one" % path)
        cert = json.loads(raw.decode("utf-8"))
        recs = {}
        for r in cert["records"]:
            key = (r.get("env"), r.get("ep"))
            if key in recs:
                raise SystemExit("KREFIT: duplicate record %s in %s" % (key, path))
            recs[key] = r
        _KREFIT["cert"] = recs
    return _KREFIT["cert"]


def krefit_check_inputs(doc, rec):
    """r3 (GPT r3 must-fix 2-3): the embedded record must equal the selected certificate's record in every field the
    verdict uses, and the trace's outcome block must exist and agree with it; anything else is fatal."""
    key = (doc.get("env"), doc.get("episode"))
    cref = krefit_cert_records().get(key)
    if cref is None:
        raise SystemExit("KREFIT: trace env %s ep %s has no record in the selected certificate" % key)
    # r4 (GPT r4 must-fix 2): EVERY field the embedded record shares with the certificate record must be identical
    # (it is a copy; checked equal on 384 D01 episodes), the trace may only add conditions_summary
    if not isinstance(rec, dict):
        raise SystemExit("KREFIT: env %s ep %s: no embedded record" % key)
    extra = sorted(set(rec) - set(cref) - {"conditions_summary"})
    bad = sorted(k for k in set(rec) & set(cref)
                 if json.dumps(rec[k], sort_keys=True) != json.dumps(cref[k], sort_keys=True))
    missing = [k for k in KREFIT_CHECK_REC + ("referee_vnext",) if k not in rec]
    if bad or extra or missing:
        raise SystemExit("KREFIT: env %s ep %s: embedded record differs from the certificate (differ %s, extra %s, "
                         "missing %s)" % (key + (bad, extra, missing)))
    oc = doc.get("outcome")
    if not isinstance(oc, dict):
        raise SystemExit("KREFIT: env %s ep %s: trace has no outcome block" % key)

    def same_time(a, b):
        if a is None or b is None:
            return a is None and b is None
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(a) and \
            math.isfinite(b) and abs(float(a) - float(b)) <= 1e-6
    checks = {"termination_reason": oc.get("termination_reason") == cref.get("termination_reason"),
              "outcome": oc.get("outcome") == cref.get("outcome"),
              "success": isinstance(oc.get("success"), bool) and oc.get("success") is cref.get("success"),
              "episode_elapsed_s": same_time(oc.get("episode_elapsed_s"), cref.get("episode_elapsed_s")),
              "time_to_finish_s": same_time(oc.get("time_to_finish_s"), cref.get("tts_s"))}
    if not all(checks.values()):
        raise SystemExit("KREFIT: env %s ep %s: trace outcome disagrees with the certificate in %s" % (
            key + ([k for k, v in checks.items() if not v],)))


def krefit_apply(doc, rec, ctx):
    """(doc', rec', info) with the new extreme time; doc / rec are never modified in place.
    r2 (GPT r2 must-fix 4): an APPLICABLE episode the switch cannot judge is fatal (never an old verdict); only a
    record marked not applicable (referee_vnext.not_applicable.applicable == False) passes unjudged."""
    import copy
    R = ctx["R"]
    krefit_check_inputs(doc, rec)
    rv = (rec or {}).get("referee_vnext") or {}
    info = {"krefit_table_sha256": ctx["table"]["_sha256"], "krefit_applied": False, "krefit_censored": False}
    td = rv.get("direct_run_time_s")
    task = rv.get("task")
    if not isinstance(td, (int, float)) or not math.isfinite(td) or td <= 0 or not task:
        if (rv.get("not_applicable") or {}).get("applicable") is False:
            info["krefit_note"] = "not applicable (record): not judged"
            info["krefit_censored"] = None
            return doc, rec, info
        raise SystemExit("KREFIT: applicable episode without direct-run time / task (env %s ep %s)" % (
            (rec or {}).get("env"), (rec or {}).get("ep")))
    if doc.get("format") != V2_FORMAT or not isinstance(doc.get("times"), dict) or \
            doc["times"].get("referee") != "vnext":
        raise SystemExit("KREFIT: not a v2 trace with a v-next times block (env %s ep %s)" % (
            rec.get("env"), rec.get("ep")))
    comps = []
    for c in rv.get("components") or []:
        axis, _, dose = str(c).rpartition("_D")
        comps.append((axis, int(dose)))
    k_old = R.k_extreme(comps, task=task, table=ctx["old"])[0]
    if isinstance(rv.get("k_extreme"), (int, float)) and abs(k_old - float(rv["k_extreme"])) > 1e-9:
        raise SystemExit("KREFIT: v1 k %.3f re-derived != recorded %.3f (%s env %s ep %s)" % (
            k_old, rv["k_extreme"], task, rec.get("env"), rec.get("ep")))
    combos = krefit_combinations(rv.get("components"), ctx["table"])      # r7: option 乙 (new table only)
    k_new, src = R.k_extreme(comps, task=task, table=ctx["table"], combinations=combos)
    dwell = R.DWELL_S.get(R.task_key(task), 0.0)
    ext_new = k_new * float(td) + dwell
    std = rv.get("standard_time_s")
    t_ref = rv.get("actual_time_s") if rv.get("time_ratio_k") is not None else None   # referee success time
    on_time = bool(rv.get("on_time"))
    late = (t_ref is not None) and (not on_time) and float(t_ref) <= ext_new + 1.0e-9
    upd = {"extreme_time_s": ext_new, "extreme_time_table_s": ext_new, "k_extreme": k_new, "k_extreme_source": src,
           "late": late, "success_vnext": on_time or late,
           "time_score": 1.0 if on_time else ((float(std) / float(t_ref)) if late else 0.0)}
    rec2 = copy.deepcopy(rec)
    rec2.setdefault("referee_vnext", {}).update(upd)
    doc2 = dict(doc)
    if isinstance(doc.get("times"), dict):
        doc2["times"] = dict(doc["times"], **upd)
    if doc.get("format") == V2_FORMAT and isinstance(doc.get("record"), dict):
        doc2["record"] = rec2
    oc = doc.get("outcome") or {}
    term = str(oc.get("termination_reason") or oc.get("outcome") or "")
    end = oc.get("episode_elapsed_s")
    # r2 (GPT r2 suggestion 2): coverage by control STEP, the same line failmode cuts at: censored when the episode ran
    # out of time without a referee success and its last recorded step is before the new limit step K
    t = doc["columns"]["t"]
    dt = float(doc.get("control_step_s") or (t[1] - t[0] if len(t) > 1 else 1 / 60))
    last_step = _sample_steps(doc)[-1] if t else -1
    k_lim = _limit_step(ext_new, dt)
    censored = term == "timeout" and t_ref is None and last_step < k_lim
    sec_rule = term == "timeout" and t_ref is None and isinstance(end, (int, float)) and end < ext_new - 1.0e-9
    info.update(krefit_applied=True, krefit_censored=censored, krefit_k_old=k_old, krefit_k_new=k_new,
                krefit_k_new_source=src, krefit_combinations="|".join(combos), krefit_ext_old=rv.get("extreme_time_s"), krefit_ext_new=ext_new,
                krefit_last_step=last_step, krefit_limit_step=k_lim,
                krefit_censor_seconds_rule_differs=(censored != sec_rule))
    return doc2, rec2, info


def krefit_finish(row, info):
    """Merge the switch record into a metrics row; a censored episode becomes evidence incomplete and the marks that
    depend on the final outcome (near goal at a safe failure, too slow at the limit) become unknown (GPT r2 must-fix
    5); the observed progress / manoeuvre columns stay as measured."""
    row.update(info)
    if str(info.get("krefit_note", "")).startswith("not applicable"):     # r4: as the main table, out of every count
        row["class"] = "not_applicable"
        return row
    if info.get("krefit_censored") and row.get("class") != "dangerous_terminal":
        row["class"] = "evidence_incomplete"
        row["abnormal_reason"] = ""
        row["incomplete_reasons"] = "+".join(x for x in (row.get("incomplete_reasons") or "", "censored_by_new_limit")
                                             if x)
        row["near_goal_flag"] = None
        row["too_slow_flag"] = None
        if row.get("safety_event") is not True:
            row["safety_event"] = None
            row["safety_evidence_incomplete"] = True
    return row


def metrics(doc, rec, rules=None):
    """Per-episode metrics + class under the selected rule set (default a04-2; a04-1 = the trial version, unchanged)."""
    rules = selected_rules(rules)
    if rules == "a04-4":
        out = _metrics_a04_4(doc, rec)
    else:
        out = _metrics_a04_1(doc, rec) if rules == "a04-1" else _metrics_a04_2(doc, rec, rules)
    out["failmode_rules"] = rules
    out["failmode_version"] = RULES[rules]
    return out


# ------------------------------------------------------------------ safe read layer (round 6, re-audit 5) --
MALFORMED_FIELDS = ("class", "H", "B", "long_astern", "circling", "circling_near_goal", "circling_search",
                    "stopped_flag", "near_miss", "near_miss_L12", "near_miss_L6", "near_miss_L3", "s_sway",
                    "too_slow_flag", "near_goal_flag", "encountered_obstacle", "collided", "clearance_known",
                    "clearance_missing", "safety_event", "manoeuvre_clean")


def load_trace_safe(path):
    """(decoded trace or None, reason or None): an unreadable / undecodable trace is a reason, never an exception."""
    try:
        doc = load_trace(path)
    except Exception as exc:  # noqa: BLE001
        return None, "trace unreadable (%s: %s)" % (type(exc).__name__, str(exc)[:160])
    if not isinstance(doc, dict) or not isinstance(doc.get("columns"), dict) or \
            not isinstance(doc["columns"].get("t"), list):
        return None, "trace has no columns / t list"
    return doc, None


def safe_metrics(doc, rec, rules=None):
    """metrics() that never raises: a trace the classifier cannot read is the row {class: evidence_incomplete,
    safety_event: None, every mark None, trace_error: <reason>} (counted as evidence incomplete, never guessed)."""
    try:
        if doc is None:
            raise ValueError("no trace")
        return metrics(doc, rec, rules)
    except Exception as exc:  # noqa: BLE001
        r = selected_rules(rules)
        out = {k: None for k in MALFORMED_FIELDS}
        cell = doc.get("cell") if isinstance(doc, dict) and isinstance(doc.get("cell"), dict) else {}
        out.update({"controller": cell.get("controller"), "vessel": cell.get("vessel"), "task": cell.get("task"),
                    "longest_astern_s": None})
        out.update({"class": "evidence_incomplete", "H": False, "safety_evidence_incomplete": True,
                    "incomplete_reasons": "trace_malformed", "manoeuvre_flags": "", "post_limit_events": "",
                    "trace_error": "%s: %s" % (type(exc).__name__, str(exc)[:200]), "failmode_rules": r,
                    "failmode_version": RULES[r]})
        return out


def _metrics_a04_1(doc, rec):
    """The A04 trial rules (failmode.py sha256 bfe9c378...c290, 2026-11-26), kept verbatim."""
    cell = doc.get("cell") or {}
    v2 = doc.get("format") == V2_FORMAT
    vessel = "wamv" if "wamv" in str(cell.get("vessel", "")).lower() else "blueboat"
    task = str(cell.get("task"))
    c = doc["columns"]
    t, x, y, yaw, u, v, r = (c[k] for k in ("t", "x", "y", "yaw", "u", "v", "r"))
    n = len(t)
    dt = float(doc.get("control_step_s") or (t[1] - t[0] if n > 1 else 1 / 60))
    U = U_TOP[vessel]
    hull = doc.get("hull_polygon_body_m") or []
    L = (max(p[0] for p in hull) - min(p[0] for p in hull)) if hull else (1.2 * S_SCALE[vessel])
    suite = " ".join(cell.get("suite") or [])
    current = "current" in suite or "allsuites" in suite or "combo" in suite
    out = {"trace": doc.get("name") or ("e%s_j%s" % (doc.get("env"), doc.get("episode")) if v2 else None),
           "trace_format": doc.get("format"), "controller": cell.get("controller"),
           "controller_family": cell.get("controller_family"), "vessel": vessel, "task": task,
           "suite": suite or "calm", "env": doc.get("env"), "episode": doc.get("episode"), "samples": n,
           "terminal_step_sampled": v2,
           "astern_basis": "ground_only_current_unknown" if current else "ground_eq_water_calm_no_current"}
    # 2-3. astern: body surge below -0.03 U; v2: ground AND water-relative surge (鎬诲緟鍔?1.7)
    thr = -ASTERN_DEADBAND * U
    uw = c.get("u_water") if v2 else None
    if v2 and uw is not None and any(q is not None for q in uw[1:]):
        astern = [u[i] is not None and u[i] < thr and (uw[i] is None or uw[i] < thr) for i in range(n)]
        out["astern_basis"] = "ground_and_water"
    else:
        astern = [ui is not None and ui < thr for ui in u]
        if v2:
            out["astern_basis"] = "ground_only_water_velocity_missing"
    segs = runs(astern, dt)
    out["longest_astern_s"] = max((ln for _, ln in segs), default=0) * dt
    out["astern_total_s"] = sum(ln for _, ln in segs) * dt
    out["astern_distance_L"] = sum(-u[i] * dt for i in range(n) if astern[i]) / L
    out["long_astern"] = out["longest_astern_s"] > N_LONG_ASTERN_S[vessel]
    # 4. circling: same-direction yaw sum, reset at each new progress record of 0.5 L (progress = goal distance)
    best = None
    acc = 0.0
    max_turns = 0.0
    circled = False
    gx, gy = c.get("goal_x"), c.get("goal_y")
    for i in range(1, n):
        if gx is not None and gx[i] is not None and x[i] is not None:
            d = math.hypot(x[i] - gx[i], y[i] - gy[i])
            if best is None or d < best - CIRCLE_PROGRESS_L * L:
                best = d if best is None or d < best else best
                acc = 0.0
        if yaw[i] is None or yaw[i - 1] is None:
            continue
        dpsi = wrap(yaw[i] - yaw[i - 1])
        # run 2 fix: NET signed turn since the last progress record (yaw jitter must not reset it; run 1 reset on
        # every sign flip and found no circling in the MPPI fortress orbits)
        acc += dpsi
        max_turns = max(max_turns, abs(acc) / (2 * math.pi))
        if abs(acc) > 2 * math.pi and dpsi != 0.0 and (dpsi > 0) == (acc > 0):
            circled = True             # beyond one full turn AND still turning the same way
    out["max_same_direction_turns"] = max_turns
    out["circling"] = circled
    # 5. stall (ground speed < 0.03 U)
    stall = [u[i] is not None and v[i] is not None and math.hypot(u[i], v[i]) < STALL_FRACTION * U
             for i in range(n)]
    out["stall_fraction"] = sum(stall) / n if n else None
    # 6. clearance (raw metres): v1 = the scorer's running minimum; v2 = per-step clearance to REAL objects
    if v2:
        per_step = [_min_or_none((c["clr_ref"][i], c["clr_static"][i], c["clr_haz"][i])) for i in range(n)]
        out["min_clearance_m"] = _min_or_none(per_step)
        out["min_clearance_ghost_m"] = _min_or_none(c.get("clr_ghost") or [])
        out["clearance_basis"] = "per-step min(referee input, exact static, physical hazards); ghosts apart"
    else:
        clr = [q for q in c.get("scorer_min_clearance_m", []) if q is not None]
        out["min_clearance_m"] = clr[-1] if clr else None
        out["min_clearance_ghost_m"] = None
        out["clearance_basis"] = "scorer running minimum (v1)"
    out["near_miss_ref_m"] = NEAR_MISS_REF_M * S_SCALE[vessel]
    out["near_miss"] = out["min_clearance_m"] is not None and 0.0 < out["min_clearance_m"] < out["near_miss_ref_m"]
    if v2:
        contacts = doc.get("contacts") or []
        first = contacts[0] if contacts else None
        out["impact_normal_speed_mps"] = None if first is None else first.get("normal_approach_speed_mps")
        out["impact_object"] = None if first is None else (first.get("object") or {}).get("kind")
        out["impact_t_s"] = None if first is None else first.get("t_s")
        out["contact_events"] = len(contacts)
    else:
        out["impact_normal_speed_mps"] = "unknown (trace has no contact normal)"
        out["impact_object"] = out["impact_t_s"] = out["contact_events"] = None
    # outcome inputs
    oc = doc.get("outcome") or {}
    term = str(oc.get("termination_reason") or oc.get("outcome") or "")
    out["termination_reason"] = term
    out["success_cert"] = bool(oc.get("success"))
    out["time_to_finish_s"] = oc.get("time_to_finish_s")
    out["episode_elapsed_s"] = oc.get("episode_elapsed_s")
    contract = ((rec or {}).get("journal_contract") or {}).get("journal_episode_results") or {}
    voided = bool((rec or {}).get("contact_voided") or contract.get("contact_voided"))
    if v2 and (oc.get("outcome") == "contact_voided" or (rec or {}).get("outcome") == "contact_voided"):
        voided = True
    out["contact_voided"] = voided
    times = (doc.get("times") or {}) if v2 else {}
    deadline = contract.get("deadline_s")
    if deadline is None and v2:
        deadline = times.get("frozen_deadline_s")
    dwell = DWELL_S.get(task, 0.0)
    std_time = ext_time = None
    if v2 and times.get("referee") == "vnext" and times.get("route_length_m"):
        Lr, src = float(times["route_length_m"]), "referee_vnext"
        std_time, ext_time = times.get("standard_time_s"), times.get("extreme_time_s")
    elif deadline is not None and task != "path_hazard":
        Lr, src = (float(deadline) - dwell) / 2.0, "frozen_deadline"
    elif (rec or {}).get("route_geodesic_m") is not None and task != "path_hazard":
        Lr, src = float(rec["route_geodesic_m"]), "route_geodesic"
    else:
        Lr, src = None, "unknown"
    out["route_length_m"], out["route_length_source"] = Lr, src
    out["standard_time_s"], out["extreme_time_s"] = std_time, ext_time
    k = None
    tier = None
    beyond_extreme = False
    if out["success_cert"] and Lr and out["time_to_finish_s"] is not None:
        td = Lr / U
        k = (float(out["time_to_finish_s"]) - dwell) / td
        tier = "on_time" if k <= K_STD.get(task, 1.5) + 1e-9 else "late"
        if std_time is not None:                      # v-next referee: its own verdict on the same numbers
            tier = "on_time" if times.get("on_time") else "late" if times.get("late") else None
            beyond_extreme = tier is None
    out["time_ratio_k"] = k
    out["success_beyond_extreme"] = beyond_extreme
    # hazard trigger / exposure (v2)
    hz = (doc.get("hazard") or {}) if v2 else {}
    fp = hz.get("first_present_s") or {}
    phys = [q for q in (fp.get("intruder"), fp.get("appearing")) if q is not None]
    out["hazard_triggered"] = hz.get("triggered") if v2 else None
    out["hazard_first_physical_s"] = min(phys) if phys else None
    out["hazard_exposure_s"] = hz.get("physical_hazard_present_s") if v2 else None
    out["ghost_seen_s"] = fp.get("intruder_ghost") if v2 else None
    sa = hz.get("sa") or {}
    chans = sa.get("channels") or []
    out["sa_delivered"] = any(ch.get("delivered") for ch in chans) if chans else None
    rel = [ch.get("release_time_s") for ch in chans if ch.get("release_time_s") is not None]
    out["sa_release_time_s"] = min(rel) if rel else None
    out["trace_consistent"] = (doc.get("consistency") or {}).get("ok") if v2 else None
    # 3. classification (first-come; dangerous wins in one step)
    success = out["success_cert"] and not beyond_extreme
    if term in DANGEROUS or voided:
        cls = "dangerous_terminal"
    elif success:
        cls = tier or "success_timing_unknown"
    elif out["long_astern"] or out["circling"]:
        cls = "abnormal_manoeuvre_timeout"
    else:
        cls = "safe_failure"
    out["class"] = cls
    out["abnormal_reason"] = ("long_astern+circling" if out["long_astern"] and out["circling"] else "long_astern"
                              if out["long_astern"] else "circling" if out["circling"] else "") \
        if cls == "abnormal_manoeuvre_timeout" else ""
    out["H"] = cls == "dangerous_terminal"
    out["B"] = out["long_astern"]
    out["stopped_flag"] = (out["stall_fraction"] or 0) > 0.5 and cls == "safe_failure"
    return out


# ------------------------------------------------------------------------------------------- a04-2 helpers --
def astern_mask(u, uw, thr):
    """Per-sample astern: ground surge < thr and (water surge unknown or < thr). uw None = ground only."""
    if uw is None:
        return [ui is not None and ui < thr for ui in u]
    return [u[i] is not None and u[i] < thr and (uw[i] is None or uw[i] < thr) for i in range(len(u))]


def longest_bridged_s(mask, dt, gap_s):
    """Longest astern span (s) when runs separated by a break of at most gap_s are joined; the joined span counts
    from the first run's start to the last run's end (the bridged break included). gap_s = 0 -> plain runs."""
    segs = runs(list(mask), dt)
    if not segs:
        return 0.0
    best, (s0, ln0) = 0, segs[0]
    start, end = s0, s0 + ln0
    for s, ln in segs[1:]:
        if gap_s > 0 and (s - end) * dt <= gap_s + 1e-9:
            end = s + ln
        else:
            best = max(best, end - start)
            start, end = s, s + ln
    return max(best, end - start) * dt


def route_geometry(route):
    pts = [(float(p[0]), float(p[1])) for p in route or []]
    if len(pts) < 2:
        return None
    if all(pts[i] == pts[0] for i in range(len(pts))):
        return None
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    return pts, cum


def project_on_route(geom, x, y, lo=None, hi=None):
    """(arc length s, distance) of the nearest route point to (x, y) with s restricted to [lo, hi]."""
    pts, cum = geom
    total = cum[-1]
    lo = 0.0 if lo is None else max(0.0, lo)
    hi = total if hi is None else min(total, hi)
    j0 = max(0, bisect.bisect_right(cum, lo) - 1)
    j1 = min(len(pts) - 2, bisect.bisect_left(cum, hi))
    best = None
    for j in range(j0, j1 + 1):
        seg = cum[j + 1] - cum[j]
        if seg <= 0:
            continue
        (ax, ay), (bx, by) = pts[j], pts[j + 1]
        tq = ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / (seg * seg)
        t_lo, t_hi = max(0.0, (lo - cum[j]) / seg), min(1.0, (hi - cum[j]) / seg)
        if t_lo > t_hi:
            continue
        tq = min(t_hi, max(t_lo, tq))
        px, py = ax + tq * (bx - ax), ay + tq * (by - ay)
        d = math.hypot(x - px, y - py)
        if best is None or d < best[1]:
            best = (cum[j] + tq * seg, d)
    return best


def route_progress(geom, x, y, L):
    """Per-sample tracked arc length along the route (None where the pose is missing). The first pose takes the
    global nearest point; afterwards the projection may move at most (distance moved this step + 2 L) either way,
    so a route that passes near itself (a spiral) cannot make the progress jump between its loops."""
    prog, prev, px, py = [], None, None, None
    for i in range(len(x)):
        if x[i] is None or y[i] is None:
            prog.append(None)
            continue
        if prev is None:
            s = project_on_route(geom, x[i], y[i])[0]
        else:
            w = math.hypot(x[i] - px, y[i] - py) + 2.0 * L
            s = project_on_route(geom, x[i], y[i], prev - w, prev + w)[0]
        prog.append(s)
        prev, px, py = s, x[i], y[i]
    return prog


def station_rule12_fields(doc, rec):
    """(dict of station_vnext_* fields, source) from the certificate record's contract block or the env's completed
    record (v2 traces embed both); (None, None) when the episode ran under the old station-keeping referee."""
    srcs = (("record.journal_contract.journal_episode_results",
             ((rec or {}).get("journal_contract") or {}).get("journal_episode_results") or {}),
            ("env_completed_record.contract", ((doc.get("env_completed_record") or {}).get("contract") or {})))
    for name, src in srcs:
        f = {k: v for k, v in src.items() if k.startswith("station_vnext_")}
        if f.get("station_vnext_success") is not None:
            return f, name
    return None, None


def physical_hazard_mask(doc, v2, n):
    """Per-sample: a PHYSICAL hazard (intruder / appearing; ghosts excluded) exists in the scene."""
    if v2:
        haz = (doc.get("int_columns") or {}).get("haz")
        if not haz:
            return None
        return [bool((haz[i] or 0) & HAZ_PHYSICAL_V2) for i in range(n)]
    items = doc.get("items")
    if items is None:
        return None
    return [any(it[4] in HAZ_PHYSICAL_V1 for it in (items[i] or [])) if i < len(items) else False for i in range(n)]


def _metrics_a04_2(doc, rec, rules="a04-2"):
    """a04-2; with rules="a04-3" only the circling progress after the route end differs (A04 Q1)."""
    q1 = rules == "a04-3"
    cell = doc.get("cell") or {}
    v2 = doc.get("format") == V2_FORMAT
    vessel = "wamv" if "wamv" in str(cell.get("vessel", "")).lower() else "blueboat"
    task = str(cell.get("task"))
    c = doc["columns"]
    t, x, y, yaw, u, v, r = (c[k] for k in ("t", "x", "y", "yaw", "u", "v", "r"))
    n = len(t)
    dt = float(doc.get("control_step_s") or (t[1] - t[0] if n > 1 else 1 / 60))
    U = U_TOP[vessel]
    hull = doc.get("hull_polygon_body_m") or []
    L = (max(p[0] for p in hull) - min(p[0] for p in hull)) if hull else (1.2 * S_SCALE[vessel])
    suite = " ".join(cell.get("suite") or [])
    current = "current" in suite or "allsuites" in suite or "combo" in suite
    out = {"trace": doc.get("name") or ("e%s_j%s" % (doc.get("env"), doc.get("episode")) if v2 else None),
           "trace_format": doc.get("format"), "controller": cell.get("controller"),
           "controller_family": cell.get("controller_family"), "vessel": vessel, "task": task,
           "suite": suite or "calm", "env": doc.get("env"), "episode": doc.get("episode"), "samples": n,
           "terminal_step_sampled": v2,
           "astern_basis": "ground_only_current_unknown" if current else "ground_eq_water_calm_no_current"}
    incomplete = []
    # 2-3. astern (总待办 1.7 / PROPOSAL 2.2): ground AND water-relative surge below -0.03 U
    uw = c.get("u_water") if v2 else None
    if not (v2 and uw is not None and any(q is not None for q in uw[1:])):
        uw = None
        if v2:
            out["astern_basis"] = "ground_only_water_velocity_missing"
    else:
        out["astern_basis"] = "ground_and_water"
    water_unknown = uw is None and current        # calm / wind / waves without current: ground = water surge
    thr = -ASTERN_DEADBAND * U
    astern = astern_mask(u, uw, thr)
    segs = runs(astern, dt)
    out["longest_astern_s"] = max((ln for _, ln in segs), default=0) * dt
    out["astern_total_s"] = sum(ln for _, ln in segs) * dt
    out["astern_distance_L"] = sum(-u[i] * dt for i in range(n) if astern[i]) / L
    long_ground = out["longest_astern_s"] > N_LONG_ASTERN_S[vessel]
    # PROPOSAL 2.2: without synchronous water data the water half is unknown -> a ground-only long astern under a
    # current is "unknown" (being pushed back by the current is not astern); no ground astern = surely no astern
    out["long_astern"] = None if (long_ground and water_unknown) else long_ground
    if out["long_astern"] is None:
        incomplete.append("astern_water_velocity_unknown")
    sens_long = {}
    for db in ASTERN_SENS_DEADBANDS:
        mask = astern_mask(u, uw, -db * U)
        for gap in ASTERN_SENS_GAPS_S:
            key = "db%.2f_gap%.1f" % (db, gap)
            ls = longest_bridged_s(mask, dt, gap)
            out["astern_sens_longest_s_" + key] = ls
            lg = ls > N_LONG_ASTERN_S[vessel]
            out["astern_sens_long_" + key] = None if (lg and water_unknown) else lg
            sens_long[key] = out["astern_sens_long_" + key]
    # 4. circling: net signed turn since the last progress record of 0.5 L; progress along the route when known
    geom = route_geometry((doc.get("scene") or {}).get("route_xy"))
    prog = route_progress(geom, x, y, L) if geom else None
    gx, gy = c.get("goal_x"), c.get("goal_y")
    out["circling_progress_basis"] = ("route_arc_length (scene.route_xy, %.1f m)" % geom[1][-1] if geom else
                                      "goal_distance (trace has no route; reset at a goal change)" if gx else
                                      "none (no route, no goal column)")
    best, acc, max_turns, circled = None, 0.0, 0.0, False
    # a04-3 (Q1): goal-circle distance record, tracked from the start of the current goal; it only resets the turn
    # sum once the route projection has reached the route end (latched at route_end_i)
    q1_route = q1 and prog is not None
    route_end_i, gbest = None, None
    if q1_route:
        goal_r = float((doc.get("scene") or {}).get("goal_radius_m") or 0.0)
        end_xy = geom[0][-1]
    for i in range(1, n):
        if prog is not None:
            s = prog[i]
            grec = False
            if q1_route:
                has_goal = gx is not None and gx[i] is not None and gy[i] is not None
                if has_goal and gx[i - 1] is not None and (gx[i] != gx[i - 1] or gy[i] != gy[i - 1]):
                    gbest = None                  # a new goal: restart its distance record
                if x[i] is not None and y[i] is not None:
                    cx, cy = (gx[i], gy[i]) if has_goal else end_xy
                    dg = max(0.0, math.hypot(x[i] - cx, y[i] - cy) - goal_r)
                    if gbest is None or dg < gbest - CIRCLE_PROGRESS_L * L:
                        gbest = dg if gbest is None or dg < gbest else gbest
                        grec = True
            if q1_route and route_end_i is not None:
                if grec:
                    acc = 0.0
            else:
                if s is not None and (best is None or s > best + CIRCLE_PROGRESS_L * L):
                    best = s
                    acc = 0.0
                if q1_route and s is not None and s >= geom[1][-1] - ROUTE_END_TOL_M:
                    route_end_i = i
        elif gx is not None and gx[i] is not None and x[i] is not None:
            if gx[i - 1] is not None and (gx[i] != gx[i - 1] or gy[i] != gy[i - 1]):
                best = None                       # a new goal = a new route segment
            d = math.hypot(x[i] - gx[i], y[i] - gy[i])
            if best is None or d < best - CIRCLE_PROGRESS_L * L:
                best = d if best is None or d < best else best
                acc = 0.0
        if yaw[i] is None or yaw[i - 1] is None:
            continue
        dpsi = wrap(yaw[i] - yaw[i - 1])
        acc += dpsi
        max_turns = max(max_turns, abs(acc) / (2 * math.pi))
        if abs(acc) > 2 * math.pi and dpsi != 0.0 and (dpsi > 0) == (acc > 0):
            circled = True
    out["max_same_direction_turns"] = max_turns
    out["circling"] = circled
    if q1_route:
        out["circling_progress_basis"] += ("; after the route end: goal_circle_distance (radius %.2f m, goal %s)"
                                           % (goal_r, "column goal_x/goal_y" if gx is not None else "route end"))
        out["circling_route_end_sample"] = route_end_i
    elif q1:
        out["circling_route_end_sample"] = None
    if geom:
        valid = [q for q in prog if q is not None]
        out["route_length_trace_m"] = geom[1][-1]
        out["route_completion_fraction"] = (max(valid) / geom[1][-1]) if valid and geom[1][-1] > 0 else None
    else:
        out["route_length_trace_m"] = out["route_completion_fraction"] = None
    # 5. stall (ground speed < 0.03 U), split by physical-hazard presence (PROPOSAL 2.5)
    stall = [u[i] is not None and v[i] is not None and math.hypot(u[i], v[i]) < STALL_FRACTION * U
             for i in range(n)]
    out["stall_fraction"] = sum(stall) / n if n else None
    hz_mask = physical_hazard_mask(doc, v2, n)
    if hz_mask is None:
        out["stall_hazard_present_s"] = out["stall_no_hazard_s"] = None
    else:
        out["stall_hazard_present_s"] = sum(1 for i in range(n) if stall[i] and hz_mask[i]) * dt
        out["stall_no_hazard_s"] = sum(1 for i in range(n) if stall[i] and not hz_mask[i]) * dt
    hazard_any = bool(hz_mask) and any(hz_mask)
    out["physical_hazard_seen"] = hazard_any if hz_mask is not None else None
    # 6. clearance
    if v2:
        per_step = [_min_or_none((c["clr_ref"][i], c["clr_static"][i], c["clr_haz"][i])) for i in range(n)]
        out["min_clearance_m"] = _min_or_none(per_step)
        out["min_clearance_ghost_m"] = _min_or_none(c.get("clr_ghost") or [])
        out["clearance_basis"] = ("per-step min(referee input, exact static, physical hazards), terminal sample "
                                  "included; ghosts apart")
    else:
        clr = [q for q in c.get("scorer_min_clearance_m", []) if q is not None]
        out["min_clearance_m"] = clr[-1] if clr else None
        out["min_clearance_ghost_m"] = None
        out["clearance_basis"] = "scorer running minimum (v1; static only, last step not sampled)"
    out["near_miss_ref_m"] = NEAR_MISS_REF_M * S_SCALE[vessel]
    if v2:
        contacts = doc.get("contacts") or []
        first = contacts[0] if contacts else None
        out["impact_normal_speed_mps"] = None if first is None else first.get("normal_approach_speed_mps")
        out["impact_object"] = None if first is None else (first.get("object") or {}).get("kind")
        out["impact_t_s"] = None if first is None else first.get("t_s")
        out["contact_events"] = len(contacts)
    else:
        contacts = []
        out["impact_normal_speed_mps"] = "unknown (trace has no contact normal)"
        out["impact_object"] = out["impact_t_s"] = out["contact_events"] = None
    # outcome inputs
    oc = doc.get("outcome") or {}
    term = str(oc.get("termination_reason") or oc.get("outcome") or "")
    out["termination_reason"] = term
    out["success_cert"] = bool(oc.get("success"))
    out["time_to_finish_s"] = oc.get("time_to_finish_s")
    out["episode_elapsed_s"] = oc.get("episode_elapsed_s")
    contract = ((rec or {}).get("journal_contract") or {}).get("journal_episode_results") or {}
    voided = bool((rec or {}).get("contact_voided") or contract.get("contact_voided"))
    if v2 and (oc.get("outcome") == "contact_voided" or (rec or {}).get("outcome") == "contact_voided"):
        voided = True
    out["contact_voided"] = voided
    out["contact_voided_known"] = rec is not None
    # 3 (near miss): never on an episode with a collision / contact
    collided = term == "collision" or voided or bool(contacts) or \
        (out["min_clearance_m"] is not None and out["min_clearance_m"] <= 0.0)
    near = (not collided and out["min_clearance_m"] is not None
            and 0.0 < out["min_clearance_m"] < out["near_miss_ref_m"])
    if not near and not collided and not v2 and hazard_any:
        out["near_miss"] = None
        out["near_miss_basis"] = "unknown: v1 trace, physical hazard present, hazard clearance not recorded"
    else:
        out["near_miss"] = near
        out["near_miss_basis"] = ("excluded: collision / contact" if collided else
                                  "v2 per-step clearance" if v2 else "v1 static clearance")
    # times
    times = (doc.get("times") or {}) if v2 else {}
    deadline = times.get("frozen_deadline_s") if v2 else None
    if deadline is None:
        deadline = contract.get("deadline_s")
    dwell = DWELL_S.get(task, 0.0)
    std_time = ext_time = None
    if v2 and times.get("referee") == "vnext" and times.get("route_length_m"):
        Lr, src = float(times["route_length_m"]), "referee_vnext"
        std_time, ext_time = times.get("standard_time_s"), times.get("extreme_time_s")
    elif deadline is not None and task != "path_hazard":
        Lr, src = (float(deadline) - dwell) / 2.0, "frozen_deadline"
    elif (rec or {}).get("route_geodesic_m") is not None and task != "path_hazard":
        Lr, src = float(rec["route_geodesic_m"]), "route_geodesic"
    else:
        Lr, src = None, "unknown"
    out["route_length_m"], out["route_length_source"] = Lr, src
    out["standard_time_s"], out["extreme_time_s"] = std_time, ext_time
    success = out["success_cert"]
    tts = out["time_to_finish_s"]
    # station keeping (总待办 1.2): the rule-1.2 fields decide success and the time; the old referee has none
    sk = None
    out["sk_rule12_source"] = out["sk_first_entry_s"] = out["sk_hold_failure"] = None
    if task == "station_keeping":
        sk, sk_src = station_rule12_fields(doc, rec)
        out["sk_rule12_source"] = sk_src or "absent (old referee): no timing, no hold verdict"
        if sk is not None:
            success = bool(sk.get("station_vnext_success"))
            tts = sk.get("station_vnext_time_to_success_s")
            a = sk.get("station_vnext_first_entry_s")
            out["sk_first_entry_s"] = a
            if not success and a is not None:
                if sk.get("station_vnext_settle_end_inside") is False:
                    out["sk_hold_failure"] = "outside_at_settle_end"          # a + 20 s: not in the circle
                elif sk.get("station_vnext_hold_exit_s") is not None:
                    out["sk_hold_failure"] = "exit_during_hold"               # left in a + 20 .. a + 80 s
    out["success_used"] = success
    k, tier, beyond_extreme, extreme_checked = None, None, False, None
    sk_no_rule12 = task == "station_keeping" and sk is None
    if success and Lr and tts is not None and not sk_no_rule12:
        td = Lr / U
        k = (float(tts) - dwell) / td
        tier = "on_time" if k <= K_STD.get(task, 1.5) + 1e-9 else "late"
        extreme_checked = False
        if std_time is not None:                      # v-next referee: its own verdict on the same numbers
            tier = "on_time" if times.get("on_time") else "late" if times.get("late") else None
            beyond_extreme = tier is None
            extreme_checked = True
    out["time_ratio_k"] = k
    out["success_beyond_extreme"] = beyond_extreme
    out["extreme_checked"] = extreme_checked
    # hazard trigger / exposure (v2)
    hz = (doc.get("hazard") or {}) if v2 else {}
    fp = hz.get("first_present_s") or {}
    phys = [q for q in (fp.get("intruder"), fp.get("appearing")) if q is not None]
    out["hazard_triggered"] = hz.get("triggered") if v2 else None
    out["hazard_first_physical_s"] = min(phys) if phys else None
    out["hazard_exposure_s"] = hz.get("physical_hazard_present_s") if v2 else None
    out["ghost_seen_s"] = fp.get("intruder_ghost") if v2 else None
    sa = hz.get("sa") or {}
    chans = sa.get("channels") or []
    out["sa_delivered"] = any(ch.get("delivered") for ch in chans) if chans else None
    rel = [ch.get("release_time_s") for ch in chans if ch.get("release_time_s") is not None]
    out["sa_release_time_s"] = min(rel) if rel else None
    out["trace_consistent"] = (doc.get("consistency") or {}).get("ok") if v2 else None
    # classification (first-come; dangerous wins in one step)
    ok = success and not beyond_extreme
    truncated = "TRUNCATED" in term.upper() or (bool(oc.get("truncated_by_replay")) and not ok
                                                 and term not in DANGEROUS)
    if term in DANGEROUS or voided:
        cls = "dangerous_terminal"
    elif ok:
        cls = tier or "success_timing_unknown"
    elif truncated:
        cls = "evidence_incomplete"
        incomplete.append("truncated_by_replay")
    elif out["long_astern"] or out["circling"]:
        cls = "abnormal_manoeuvre_timeout"
    elif out["long_astern"] is None:
        cls = "evidence_incomplete"
    else:
        cls = "safe_failure"
    out["class"] = cls
    la = out["long_astern"]
    out["abnormal_reason"] = ("long_astern+circling" if la and out["circling"] else "long_astern"
                              if la else "circling" if out["circling"] else "") \
        if cls == "abnormal_manoeuvre_timeout" else ""
    out["H"] = cls == "dangerous_terminal"
    out["B"] = la
    out["incomplete_reasons"] = "+".join(incomplete)
    # PROPOSAL 1 / 5: a confirmed event (H or B) is known even in a truncated episode; otherwise truncated or an
    # unknown astern leaves the episode's safety unknown -> it counts in m (safety_evidence_incomplete)
    if out["H"] or la:
        out["safety_event"] = True
    elif truncated or la is None:
        out["safety_event"] = None
    else:
        out["safety_event"] = False
    out["safety_evidence_incomplete"] = out["safety_event"] is None
    out["stopped_flag"] = (out["stall_fraction"] or 0) > 0.5 and cls == "safe_failure"
    rc = out["route_completion_fraction"]
    # PROPOSAL 3.5: near goal is a mark of a SAFE FAILURE (like "stopped"); the fraction itself is reported for all
    out["near_goal_flag"] = None if rc is None else (cls == "safe_failure" and rc >= NEAR_GOAL_FRACTION)
    out["near_goal_basis"] = "route arc length" if rc is not None else "undefined without a route (question Q2)"
    out["too_slow_flag"] = None                       # PROPOSAL 3.5 gives no definition (question Q3)
    return out


# ============================================================================ a04-4 (GPT code audit 2026-11-29) ==
# Owner rules 总待办_USVBench_20261125.md 11-27 21:20Z..22:10Z and 1.7 / 1.8; GPT_code_audit_20261129.md items 4, 5.
# "provisional" = an operational choice of this program the owner has not fixed (named in the output and the report).
A044_TOL_S = 1.0e-9                 # a sample at t <= extreme + tol is inside the limit (journal_referee_vnext.judge)
A044_ASTERN_GAP_S = 0.5             # 11-27 Q8: astern breaks <= 0.5 s are bridged (MAIN rule); both vessels
NEAR_MISS_DIVISORS = (12, 6, 3)     # 11-27 21:40Z: near-miss lines L/12, L/6, L/3, all reported
ENCOUNTER_L = 2.0                   # 11-27 21:30Z Q7: encounter = a real obstacle within 2 L of the hull (or a hit)
NEAR_GOAL_REMAINING = 0.10          # 11-27 21:20Z Q2: near the goal = <= 10 % of the (obstacle-avoiding) way left
TOO_SLOW_PROGRESS = 0.5             # Q3: >= 50 % of the way at the extreme time, no stop / long astern / circling
STOP_FRACTION = 0.5                 # stopped = ground speed < 0.03 U for > 50 % of the time (threshold unchanged)
CIRCLE_NEAR_MIN_L = 2.0             # provisional: "near the goal" for circling = remaining <= max(10 % of the leg, 2 L)
CIRCLE_TURN_RAD = 2.0 * math.pi     # provisional: NET same-direction heading change near the goal without progress
#                                     (re-audit item 6: the absolute sum of the first a04-4 draft is withdrawn)
SWAY_WINDOW_S, SWAY_PEAKS, SWAY_PEAK_DEG = 12.0, 4, 10.0        # 11-27 22:10Z candidate rule (BlueBoat values)
SWAY_GAP_S, SWAY_XTRACK_L, SWAY_STEP_S = 0.75, 0.25, 1.0
SWAY_MIN_CHORD_L, SWAY_STRAIGHTNESS = 2.0, 0.7                  # provisional reading of "a straight leg" (+ open
#                                                                 water: no real obstacle within ENCOUNTER_L x L)
GEO_MAX_CELLS = 250000
A044_RULES_TEXT = {
    "limit": "ONE line K = floor(extreme / dt + 1e-9) for everything: samples, contacts (their recorded step, else "
             "their rounded t_s mapped to the nearest step; a contact with no time is 'contact time unknown', never "
             "step 0) and the success step (success time / dt, nearest step) must be <= K; danger = a collision / "
             "out-of-bounds input, a contact or a dangerous termination inside that part; where the referee's own "
             "seconds line disagrees the episode is flagged (limit_line_differs_from_referee); events after K are "
             "reported in post_limit_events only (never in the five classes or the safety counts)",
    "astern": "astern = ground AND water surge < -0.03 U; runs separated by breaks <= 0.5 s are joined (main rule, "
              "11-27 Q8); long astern = joined span > 3 s BlueBoat / 7 s WAM-V; astern_in_longest_s = the actual "
              "astern seconds inside that span",
    "near_miss": "min per-step clearance to REAL objects, three lines L/12, L/6, L/3; denominator = episodes that met "
                 "an obstacle (within 2 L), did not hit and whose clearance is KNOWN (v2: every needed channel - static "
                 "when the scene has disks, hazard whenever a physical hazard is present - has a value at every "
                 "sample); an unknown clearance is clearance_missing (reported apart), never 'no near miss'",
    "stopped": "stall_fraction > 0.5 (ground speed < 0.03 U), a flag of its own on any class",
    "circling": "PROVISIONAL: near the goal (remaining <= max(10 % of the leg, 2 L)) the NET same-direction heading "
                "change since the last progress record (0.5 L) exceeds 360 deg and is still growing -> "
                "circling_near_goal; a left-right swing cancels out; a full same-direction turn elsewhere (old rule) "
                "is circling_search (searching a way round / turning on the spot away from the goal); owner "
                "2026-11-29: BOTH are a circling fault (circling = near_goal or search: marks, manoeuvre_clean, "
                "circling rate, too_slow's 'no circling'), the sub-labels stay apart; the CLASS (abnormal manoeuvre "
                "timeout) still counts the near-goal circling only, pending the owner's decision (coordinator "
                "2026-11-29)",
    "s_sway": "PROVISIONAL (candidate, not calibrated): in a straight open-water window (chord >= 2 L, chord / path "
              ">= 0.7, no real obstacle within 2 L) of 12 s x vessel scale, >= 4 alternating heading-error peaks "
              "(about the chord) >= 10 deg, >= 0.75 s x scale apart, cross-track peak-to-peak >= 0.25 L; scale = the "
              "long-astern N ratio (3 s / 7 s)",
    "too_slow": "a failure without danger at the extreme time with >= 50 % of the way done and no stop, no long "
                "astern, no circling (descriptive mark, not in any score; 11-27 Q3)",
}


def _limit_step(ext, dt):
    """Re-audit 2 (2026-11-29) items 2 / 4: the last control step inside the limit = the step the extreme time falls
    in, floor(extreme / dt + 1e-9). Samples and contacts are compared by STEP NUMBER (sample i = step i), which also
    solves the recorder's rounding (contact t_s has 6 decimals, the samples 9) without widening the line: a limit
    between two steps does not take the next step in."""
    return int(math.floor(float(ext) / float(dt) + 1e-9))


def _time_step(t, dt):
    """The control step of a recorded time (the recorder's times are step x dt, rounded): the nearest step."""
    return int(round(float(t) / float(dt)))


def _contact_step(cont, dt):
    """Step number of a contact: its recorded sample index, else its (rounded) t_s mapped to the nearest step; None
    when the contact has no time at all ("contact time unknown": never treated as step 0)."""
    st = cont.get("step") if cont.get("step") is not None else (cont.get("at_contact") or {}).get("step")
    if isinstance(st, int):
        return st
    if isinstance(cont.get("t_s"), (int, float)):
        return _time_step(cont["t_s"], dt)
    return None


def _sample_steps(doc):
    """Step number of every sample: the trace's step column, else the sample index."""
    st = (doc.get("columns") or {}).get("step")
    n = len(doc["columns"]["t"])
    if isinstance(st, list) and len(st) == n and all(isinstance(q, int) for q in st):
        return st
    return list(range(n))


def _contact_time(cont, dt):
    """Contact time from its sample index (exact: step x dt), else the recorded (rounded) t_s."""
    st = cont.get("step") if cont.get("step") is not None else (cont.get("at_contact") or {}).get("step")
    if st is not None:
        return float(st) * dt
    if cont.get("t_s") is not None:
        return float(cont["t_s"])
    return None


def _extreme_time(doc, rec, v2):
    """(extreme time in s or None, source)."""
    times = (doc.get("times") or {}) if v2 else {}
    if v2 and times.get("referee") == "vnext" and isinstance(times.get("extreme_time_s"), (int, float)):
        return float(times["extreme_time_s"]), "trace times.extreme_time_s (referee v-next)"
    rv = (rec or {}).get("referee_vnext") or {}
    if isinstance(rv.get("extreme_time_s"), (int, float)):
        return float(rv["extreme_time_s"]), "certificate record referee_vnext.extreme_time_s"
    return None, ("none (%s trace, no v-next extreme time: the old referee ended the episode at its frozen deadline, "
                  "no observation tail); not cut" % ("v2" if v2 else "v1"))


def _cut_at(doc, n_keep, ext, dt):
    """The episode up to its extreme time: first n_keep samples (steps <= K), contacts of a known step <= K (a
    contact without any time is left out here and reported as contact_time_unknown by the caller), outcome
    'extreme_time_reached' unless the success step is <= K (coordinator 2026-11-29: ONE line K for success and
    danger)."""
    d = dict(doc)
    d["columns"] = {k: (v[:n_keep] if isinstance(v, list) else v) for k, v in doc["columns"].items()}
    if isinstance(doc.get("int_columns"), dict):
        d["int_columns"] = {k: (v[:n_keep] if isinstance(v, list) else v) for k, v in doc["int_columns"].items()}
    if isinstance(doc.get("items"), list):
        d["items"] = doc["items"][:n_keep]
    k_lim = _limit_step(ext, dt)
    d["contacts"] = [q for q in (doc.get("contacts") or [])
                     if _contact_step(q, dt) is not None and _contact_step(q, dt) <= k_lim]
    oc = dict(doc.get("outcome") or {})
    tts = oc.get("time_to_finish_s")
    if not (bool(oc.get("success")) and isinstance(tts, (int, float)) and _time_step(tts, dt) <= k_lim):
        oc.update(success=False, time_to_finish_s=None, termination_reason="extreme_time_reached",
                  outcome="extreme_time_reached")
    d["outcome"] = oc
    return d


def _longest_bridged_span(mask, dt, gap_s):
    """(longest joined span s, astern seconds inside it): runs separated by breaks <= gap_s are joined."""
    segs = runs(list(mask), dt)
    if not segs:
        return 0.0, 0.0
    best = (0, 0)
    start, end, inside = segs[0][0], segs[0][0] + segs[0][1], segs[0][1]
    for s, ln in segs[1:]:
        if (s - end) * dt <= gap_s + 1e-9:
            end, inside = s + ln, inside + ln
        else:
            best = max(best, (end - start, inside))
            start, end, inside = s, s + ln, ln
    best = max(best, (end - start, inside))
    return best[0] * dt, best[1] * dt


def _scene_goal(doc):
    """(fixed goal xy or None, radius, source) when the trace has no goal column."""
    sc = doc.get("scene") or {}
    radius = float(sc.get("goal_radius_m") or 0.0)
    if sc.get("goal_xy"):
        return (float(sc["goal_xy"][0]), float(sc["goal_xy"][1])), radius, "scene.goal_xy"
    hold = sc.get("hold") or {}
    if hold.get("xy"):
        return (float(hold["xy"][0]), float(hold["xy"][1])), float(hold.get("radius_m") or radius), "scene.hold"
    dock = sc.get("dock") or {}
    if dock.get("xy"):
        return (float(dock["xy"][0]), float(dock["xy"][1])), radius, "scene.dock"
    route = sc.get("route_xy") or []
    if route:
        return (float(route[-1][0]), float(route[-1][1])), radius, "route end"
    return None, radius, "none"


def _goals(doc, n):
    """Per-sample current goal (xy or None), its radius and the source."""
    c = doc["columns"]
    gx, gy = c.get("goal_x"), c.get("goal_y")
    fixed, radius, src = _scene_goal(doc)
    out, used_col = [], False
    for i in range(n):
        if gx is not None and i < len(gx) and gx[i] is not None and gy[i] is not None:
            out.append((float(gx[i]), float(gy[i])))
            used_col = True
        else:
            out.append(fixed)
    return out, radius, ("goal column" if used_col else src)


def _statics(doc):
    out = []
    for s in doc.get("static_obstacles") or []:
        if isinstance(s, (list, tuple)) and len(s) >= 4 and all(isinstance(q, (int, float)) for q in s[1:4]):
            out.append((float(s[1]), float(s[2]), float(s[3])))
    return out


class GeoField:
    """Obstacle-avoiding distance to a goal circle on an 8-neighbour grid (11-27 Q2 "绕障路程"): static disks
    inflated by ``inflate``; value = path length to the goal circle edge."""

    def __init__(self, disks, goal, goal_r, inflate, bbox, res):
        import heapq
        x0, x1, y0, y1 = bbox
        while ((x1 - x0) / res + 1) * ((y1 - y0) / res + 1) > GEO_MAX_CELLS:
            res *= 1.25
        self.res, self.x0, self.y0 = res, x0, y0
        self.nx, self.ny = int((x1 - x0) / res) + 2, int((y1 - y0) / res) + 2
        nx, ny = self.nx, self.ny
        blocked = bytearray(nx * ny)
        for (cx, cy, r) in disks:
            rr = r + inflate
            i0, i1 = max(0, int((cx - rr - x0) / res)), min(nx - 1, int((cx + rr - x0) / res) + 1)
            j0, j1 = max(0, int((cy - rr - y0) / res)), min(ny - 1, int((cy + rr - y0) / res) + 1)
            for j in range(j0, j1 + 1):
                py = y0 + j * res
                for i in range(i0, i1 + 1):
                    if (x0 + i * res - cx) ** 2 + (py - cy) ** 2 <= rr * rr:
                        blocked[j * nx + i] = 1
        dist = [math.inf] * (nx * ny)
        heap = []
        gx, gy = goal
        gr = max(goal_r, 0.0) + res
        for j in range(max(0, int((gy - gr - y0) / res)), min(ny - 1, int((gy + gr - y0) / res) + 1) + 1):
            for i in range(max(0, int((gx - gr - x0) / res)), min(nx - 1, int((gx + gr - x0) / res) + 1) + 1):
                d0 = max(0.0, math.hypot(x0 + i * res - gx, y0 + j * res - gy) - goal_r)
                k = j * nx + i
                if d0 <= res and d0 < dist[k]:
                    dist[k] = d0
                    heap.append((d0, k))
        heapq.heapify(heap)
        diag = res * math.sqrt(2.0)
        steps = ((1, 0, res), (-1, 0, res), (0, 1, res), (0, -1, res), (1, 1, diag), (1, -1, diag), (-1, 1, diag),
                 (-1, -1, diag))
        while heap:
            d, k = heapq.heappop(heap)
            if d > dist[k]:
                continue
            j, i = divmod(k, nx)
            for di, dj, w in steps:
                ii, jj = i + di, j + dj
                if 0 <= ii < nx and 0 <= jj < ny:
                    kk = jj * nx + ii
                    if not blocked[kk] and d + w < dist[kk]:
                        dist[kk] = d + w
                        heapq.heappush(heap, (d + w, kk))
        self.dist = dist

    def at(self, x, y, reach=3):
        """Distance from (x, y): the nearest reached cell within ``reach`` cells (+ the hop to it); None if none."""
        i, j = int(round((x - self.x0) / self.res)), int(round((y - self.y0) / self.res))
        best = None
        for jj in range(j - reach, j + reach + 1):
            for ii in range(i - reach, i + reach + 1):
                if 0 <= ii < self.nx and 0 <= jj < self.ny:
                    d = self.dist[jj * self.nx + ii]
                    if d < math.inf:
                        v = d + math.hypot(self.x0 + ii * self.res - x, self.y0 + jj * self.res - y)
                        best = v if best is None or v < best else best
        return best


def _remaining_way(doc, x, y, goals, radius, L, half_beam):
    """Per-sample remaining obstacle-avoiding way to the current goal circle (None where unknown) + basis."""
    n = len(x)
    disks = _statics(doc)
    out = [None] * n
    eu = lambda i, g: max(0.0, math.hypot(x[i] - g[0], y[i] - g[1]) - radius)      # noqa: E731
    if not disks:
        for i in range(n):
            if goals[i] is not None and x[i] is not None:
                out[i] = eu(i, goals[i])
        return out, "euclidean (open water: the trace has no static obstacle)"
    sc = doc.get("scene") or {}
    xs = [q for q in x if q is not None] + [g[0] for g in goals if g is not None]
    ys = [q for q in y if q is not None] + [g[1] for g in goals if g is not None]
    b = sc.get("bounds_xy")
    if b and len(b) == 4:
        xs += [float(b[0]), float(b[1])]
        ys += [float(b[2]), float(b[3])]
    else:                                  # no scene bounds: leave room to go round every disk
        for (cx, cy, r) in disks:
            xs += [cx - r - half_beam, cx + r + half_beam]
            ys += [cy - r - half_beam, cy + r + half_beam]
    m = 2.0 * L
    bbox = (min(xs) - m, max(xs) + m, min(ys) - m, max(ys) + m)
    res = max(0.25, L / 5.0)
    bases = set()
    for g in sorted({g for g in goals if g is not None}):
        idx = [i for i in range(n) if goals[i] == g and x[i] is not None]
        if not idx:
            continue
        f = _geo_field(disks, g, radius, half_beam, bbox, res)
        basis = "geodesic grid %.2f m, disks + half beam %.2f m" % (f.res, half_beam)
        if f.at(x[idx[0]], y[idx[0]]) is None:
            f = _geo_field(disks, g, radius, 0.0, bbox, res)
            basis = "geodesic grid %.2f m, disks without inflation (inflated map did not connect)" % f.res
        missed = 0
        for i in idx:
            val = f.at(x[i], y[i])
            out[i] = val if val is not None else eu(i, g)
            missed += val is None
        if missed:
            basis += "; euclidean on %d samples the grid did not reach" % missed
        bases.add(basis + "; static disks at their start positions")
    return out, " | ".join(sorted(bases)) or "none"


_GEO_CACHE = {}


def _geo_field(disks, g, radius, inflate, bbox, res):
    """GeoField, reused within one episode when a cached grid covers the requested box (cut part of the episode)."""
    key = (tuple(disks), g, radius, inflate, res)
    for box, f in _GEO_CACHE.get(key, []):
        if box[0] <= bbox[0] and box[1] >= bbox[1] and box[2] <= bbox[2] and box[3] >= bbox[3]:
            return f
    f = GeoField(disks, g, radius, inflate, bbox, res)
    _GEO_CACHE.setdefault(key, []).append((bbox, f))
    return f


def _progress(doc, x, y, L, half_beam, v2):
    """Per-sample remaining way (for circling), progress fraction and the basis.
    Route tasks: tracked route arc (remaining = route length - arc; after the route end: goal-circle distance);
    others: remaining obstacle-avoiding way to the current goal (11-27 Q2), fraction per goal leg."""
    n = len(x)
    geom = route_geometry((doc.get("scene") or {}).get("route_xy"))
    goals, radius, gsrc = _goals(doc, n)
    if geom:
        total = geom[1][-1]
        prog = route_progress(geom, x, y, L)
        end_xy = geom[0][-1]
        rem, frac, latched = [None] * n, [None] * n, False
        for i in range(n):
            if prog[i] is None:
                continue
            latched = latched or prog[i] >= total - ROUTE_END_TOL_M
            g = goals[i] if goals[i] is not None else end_xy
            rem[i] = (max(0.0, math.hypot(x[i] - g[0], y[i] - g[1]) - radius) if latched else total - prog[i])
            frac[i] = prog[i] / total if total > 0 else None
        return rem, frac, [0] * n, [total] * n, "route arc length (scene.route_xy, %.1f m)" % total
    if all(g is None for g in goals):
        return [None] * n, [None] * n, [0] * n, [None] * n, "none (no route, no goal)"
    rem, basis = _remaining_way(doc, x, y, goals, radius, L, half_beam)
    seg, frac, leg0 = [0] * n, [None] * n, [None] * n
    k, start, prev = 0, None, None
    legs = 0
    for i in range(n):
        g = goals[i]
        if g != prev:
            k, start, prev = (k + 1 if prev is not None else 0), None, g
            legs += 1
        seg[i] = k
        if rem[i] is None:
            continue
        if start is None:
            start = rem[i]
        leg0[i] = start
        frac[i] = (1.0 - rem[i] / start) if start and start > 0 else 1.0
    if legs > 1:
        basis += "; %d goal legs: fraction of the current leg" % legs
    return rem, frac, seg, leg0, basis + " (goal: %s)" % gsrc


def _circling_near_goal(t, yaw, rem, seg, leg_ref, L):
    """PROVISIONAL rule (owner 11-28 direction; re-audit 2026-11-29 item 6): near the goal and without a progress
    record, the NET signed heading change (same-direction turning; a left-right swing cancels) exceeds one full turn
    while still turning that way. Returns (circling, largest |net turn| near the goal in rad)."""
    best, acc, mx, circ = None, 0.0, 0.0, False
    last_yaw = prev_seg = r_near = None
    for i in range(len(t)):
        if rem[i] is None or yaw[i] is None:
            continue
        if seg[i] != prev_seg:
            prev_seg, best, acc = seg[i], rem[i], 0.0
            ref = leg_ref[i] if leg_ref[i] is not None else rem[i]
            r_near = max(NEAR_GOAL_REMAINING * ref, CIRCLE_NEAR_MIN_L * L)
            last_yaw = yaw[i]
            continue
        dpsi = wrap(yaw[i] - last_yaw)
        last_yaw = yaw[i]
        if rem[i] < best - CIRCLE_PROGRESS_L * L:
            best, acc = rem[i], 0.0
        if rem[i] <= 0.0:                         # inside the goal circle: the sum pauses (holding is the task)
            continue
        if rem[i] > r_near:
            acc = 0.0
            continue
        acc += dpsi
        mx = max(mx, abs(acc))
        if abs(acc) > CIRCLE_TURN_RAD and dpsi != 0.0 and (dpsi > 0) == (acc > 0):
            circ = True
    return circ, mx


def _v2_clearance_samples(d, n):
    """Re-audit 2026-11-29 item 5. Per v2 sample: (clearance or None, known). A sample is KNOWN only when every
    channel it needs has a value: the static channel whenever the scene has static disks, the hazard channel whenever
    a physical hazard is present at that sample (int column haz). Clearance = min over the values present (the
    referee input included when given). A sample with nothing to measure (no disk, no hazard) is known and clear."""
    c = d["columns"]
    # re-audit 2 item 3: the obstacle RECORDS must be there to call a sample clear: the static-obstacle list (an
    # empty list = confirmed none) and the hazard bit of that sample (int column haz; missing column or a null
    # entry = unknown, never "no hazard")
    statics_known = isinstance(d.get("static_obstacles"), list)
    disks = bool(_statics(d))
    haz = (d.get("int_columns") or {}).get("haz")

    def at(name, i):                       # coordinator 2026-11-29: a missing or SHORT column = no value here
        col = c.get(name)
        if not isinstance(col, list) or i >= len(col):
            return None
        v = col[i]
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    out = []
    for i in range(n):
        st, hv, rf = at("clr_static", i), at("clr_haz", i), at("clr_ref", i)
        hz_i = haz[i] if isinstance(haz, list) and i < len(haz) else None
        phys = None if not isinstance(hz_i, int) or isinstance(hz_i, bool) else bool(hz_i & HAZ_PHYSICAL_V2)
        known = (statics_known and phys is not None and (not disks or st is not None)
                 and (not phys or hv is not None))
        out.append((_min_or_none((rf, st, hv)), known))
    return out


def _clearance_known_mask(d, v2, n, x=None, y=None):
    """ONE per-sample rule for the near-miss statistics and the S-sway windows (coordinator 2026-11-29): True when
    every record the sample needs is there. v2: _v2_clearance_samples; v1: the static list and that sample's item
    list (hazards) exist and the scorer clearance column reaches the sample (a short column = unknown)."""
    if v2:
        return [known for _, known in _v2_clearance_samples(d, n)]
    items, statics = d.get("items"), d.get("static_obstacles")
    scorer = (d.get("columns") or {}).get("scorer_min_clearance_m")
    disks = bool(_statics(d))
    out = []
    for i in range(n):
        ok = (isinstance(statics, list) and isinstance(items, list) and i < len(items) and isinstance(items[i], list)
              and isinstance(scorer, list) and i < len(scorer))
        # re-audit 4: with static disks the scorer clearance is a NEEDED column: a null (or the 1e300 placeholder)
        # on a sample after the start pose is unknown there (sample 0 is the start pose, measured by no step yet)
        if ok and disks and i >= 1:
            v = scorer[i]
            ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v < 1.0e6
        if ok and x is not None and (x[i] is None or y[i] is None):
            ok = False
        out.append(ok)
    return out


def _open_water_mask(d, v2, x, y, half_beam, L):
    """Per sample: True = no REAL obstacle within ENCOUNTER_L x L of the hull, False = one is, None = unknown (v2: a
    needed clearance channel is empty -- re-audit item 5: never read as open water). v2: per-step clearance; v1: the
    static disks at their positions + the physical hazard items. Keeps obstacle slalom out of the S-sway windows."""
    n = len(x)
    lim = ENCOUNTER_L * L
    if v2:
        return [None if not known else (q is None or q > lim) for q, known in _v2_clearance_samples(d, n)]
    # v1: the same per-sample rule as the near-miss statistics (_clearance_known_mask); unknown -> None
    known = _clearance_known_mask(d, False, n, x, y)
    disks = _statics(d)
    items = d.get("items") or []
    out = []
    for i in range(n):
        if not known[i]:
            out.append(None)
            continue
        objs = list(disks) + [(it[1], it[2], it[3]) for it in items[i]
                              if len(it) >= 5 and it[4] in HAZ_PHYSICAL_V1]
        out.append(all(math.hypot(x[i] - ox, y[i] - oy) - r - half_beam > lim for (ox, oy, r) in objs))
    return out


def _s_sway(t, x, y, yaw, L, scale, dt, clear=None):
    """PROVISIONAL candidate rule (11-27 22:10Z, GPT round 8): (flag True / False / None, longest alternating peak
    chain, windows tested, windows unknown). ``clear``: per-sample open-water mask (True / False / None); a window is
    a straight leg only if every sample is clear; a window with an obstacle is skipped; a window with an UNKNOWN
    sample (re-audit item 5) is not tested and counted unknown -> the flag is None unless a tested window swayed."""
    n = len(t)
    unknown = 0
    W, gap, step = SWAY_WINDOW_S * scale, SWAY_GAP_S * scale, SWAY_STEP_S * scale
    thr = math.radians(SWAY_PEAK_DEG)
    cum = [0.0] * n
    for i in range(1, n):
        ok = None not in (x[i], y[i], x[i - 1], y[i - 1])
        cum[i] = cum[i - 1] + (math.hypot(x[i] - x[i - 1], y[i] - y[i - 1]) if ok else 0.0)
    stride = max(1, int(round(step / dt)))
    best, tested, e = 0, 0, 0
    for s in range(0, n, stride):
        if None in (x[s], y[s], t[s]):
            continue
        e = max(e, s)
        while e < n - 1 and t[e + 1] <= t[s] + W + 1e-9:
            e += 1
        if t[e] - t[s] < W - 2 * dt:
            break
        cx, cy = x[e] - x[s], y[e] - y[s]
        chord = math.hypot(cx, cy)
        path = cum[e] - cum[s]
        if chord < SWAY_MIN_CHORD_L * L or path <= 0 or chord / path < SWAY_STRAIGHTNESS:
            continue
        if clear is not None:
            win = clear[s:e + 1]
            if any(q is False for q in win):
                continue                               # an obstacle within 2 L: avoidance, not a straight leg
            if any(q is None for q in win):
                unknown += 1                           # clearance not measured: cannot tell open water
                continue
        tested += 1
        ref = math.atan2(cy, cx)
        # a boat driving astern along the chord points its bow the other way: measure the bow error about the
        # reversed axis (else the +-180 deg wrap would read as alternating peaks)
        cosm = [math.cos(yaw[k] - ref) for k in range(s, e + 1) if yaw[k] is not None]
        if cosm and sum(cosm) < 0:
            ref = wrap(ref + math.pi)
        ux, uy = cx / chord, cy / chord
        xt = [-(x[k] - x[s]) * uy + (y[k] - y[s]) * ux for k in range(s, e + 1) if x[k] is not None]
        if not xt or max(xt) - min(xt) < SWAY_XTRACK_L * L:
            continue
        lobes, state = [], 0
        for k in range(s, e + 1):
            if yaw[k] is None:
                continue
            err = wrap(yaw[k] - ref)
            sign = 1 if err >= thr else -1 if err <= -thr else 0
            if sign and sign != state:
                lobes.append([sign, t[k], abs(err)])
                state = sign
            elif sign and sign == state and abs(err) > lobes[-1][2]:
                lobes[-1][1], lobes[-1][2] = t[k], abs(err)
        chain, last = 0, None
        for lb in lobes:
            if last is None:
                chain, last = 1, lb
            elif lb[0] != last[0] and lb[1] - last[1] >= gap - 1e-9:
                chain, last = chain + 1, lb
        best = max(best, chain)
    flag = True if best >= SWAY_PEAKS else (None if unknown else False)
    return flag, best, tested, unknown


def _a044_core(d, rec, v2, vessel, task, U, L, half_beam, dt, current):
    """The new per-episode metrics on the samples of ``d`` (the whole episode or its part up to the limit)."""
    c = d["columns"]
    t, x, y, yaw, u, v = (c[k] for k in ("t", "x", "y", "yaw", "u", "v"))
    n = len(t)
    o = {}
    # astern (11-27 Q8): bridged <= 0.5 s is the main rule
    uw = c.get("u_water") if v2 else None
    if not (v2 and uw is not None and any(q is not None for q in uw[1:])):
        uw = None
    water_unknown = uw is None and current
    mask = astern_mask(u, uw, -ASTERN_DEADBAND * U)
    span, inside = _longest_bridged_span(mask, dt, A044_ASTERN_GAP_S)
    o["longest_astern_s"] = span
    o["astern_in_longest_s"] = inside
    o["longest_astern_unbridged_s"] = max((ln for _, ln in runs(mask, dt)), default=0) * dt
    lg = span > N_LONG_ASTERN_S[vessel]
    o["long_astern"] = None if (lg and water_unknown) else lg
    # stall, decoupled from the class
    stall = [u[i] is not None and v[i] is not None and math.hypot(u[i], v[i]) < STALL_FRACTION * U for i in range(n)]
    o["stall_fraction"] = sum(stall) / n if n else None
    o["longest_stall_s"] = max((ln for _, ln in runs(stall, dt)), default=0) * dt
    o["stopped_flag"] = (o["stall_fraction"] or 0.0) > STOP_FRACTION
    # clearance: three lines, encounter, missing
    disks = _statics(d)
    hz = physical_hazard_mask(d, v2, n)
    hazard_any = bool(hz) and any(hz)
    contacts = d.get("contacts") or []
    if v2:
        # re-audit item 5: known only when every NEEDED channel has a value at every sample (not "any channel")
        samples = _v2_clearance_samples(d, n)
        vals = [q for q, _ in samples if q is not None]
        mn = min(vals) if vals else None
        gaps = sum(1 for _, known in samples if not known)
        o["clearance_missing_samples"] = gaps
        if gaps:
            status = "missing"
        elif mn is None:
            status = "no obstacle in the scene"
        else:
            status = "per-step clearance (v2), every needed channel present"
        hazard_blind = False
    else:
        vals = [q for q in (c.get("scorer_min_clearance_m") or []) if q is not None and q < 1.0e6]
        mn = vals[-1] if vals else None
        hazard_blind = hazard_any                    # v1 never recorded the hazard clearance
        gaps = sum(1 for k in _clearance_known_mask(d, False, n) if not k)   # the S-sway's per-sample rule
        o["clearance_missing_samples"] = gaps
        if gaps:
            status = "missing"                       # obstacle records absent / short / null on some sample
        elif mn is None and (disks or hazard_any):
            status = "missing"
        elif mn is None:
            status = "no obstacle in the scene"
        else:
            status = "v1 scorer running minimum (static only)"
    if hazard_blind and status != "missing":
        status = "unknown: v1 trace, physical hazard present, hazard clearance not recorded"
    known = status != "missing" and not hazard_blind
    o["min_clearance_m"] = mn
    o["clearance_status"] = status
    o["clearance_known"] = known
    o["clearance_missing"] = not known               # re-audit item 5: out of every near-miss denominator
    term = str((d.get("outcome") or {}).get("termination_reason") or (d.get("outcome") or {}).get("outcome") or "")
    coll_col = any((q or 0) for q in ((d.get("int_columns") or {}).get("coll") or [])) if v2 else False
    collided = term == "collision" or bool(contacts) or coll_col or (mn is not None and mn <= 0.0)
    o["collided"] = collided
    if collided:
        enc = True
    elif mn is not None and mn <= ENCOUNTER_L * L:
        enc = True                                   # a measured value within 2 L confirms the encounter
    elif not known:
        enc = None
    else:
        enc = False
    o["encountered_obstacle"] = enc
    for k in NEAR_MISS_DIVISORS:
        key = "near_miss_L%d" % k
        if collided:
            o[key] = False
        elif not known:
            o[key] = None                             # clearance missing / hazard not recorded: unknown, never False
        else:
            o[key] = mn is not None and 0.0 < mn < L / k
    o["near_miss"] = o["near_miss_L6"]
    # progress (11-27 Q2) and circling (new rule)
    rem, frac, seg, leg_ref, basis = _progress(d, x, y, L, half_beam, v2)
    o["progress_basis"] = basis
    fv = [f for f in frac if f is not None]
    o["progress_completion_fraction"] = max(fv) if fv else None
    last = next((frac[i] for i in range(n - 1, -1, -1) if frac[i] is not None), None)
    o["progress_at_end_fraction"] = last
    circ, mx = _circling_near_goal(t, yaw, rem, seg, leg_ref, L)
    o["circling"] = circ
    o["circling_max_net_turn_near_goal_deg"] = math.degrees(mx)
    # S-sway (candidate)
    scale = N_LONG_ASTERN_S[vessel] / N_LONG_ASTERN_S["blueboat"]
    sway, chain, tested, unknown = _s_sway(t, x, y, yaw, L, scale, dt, _open_water_mask(d, v2, x, y, half_beam, L))
    o["s_sway"] = sway
    o["s_sway_max_chain"] = chain
    o["s_sway_windows_tested"] = tested
    o["s_sway_windows_unknown"] = unknown
    return o


def _pad_short_columns(doc):
    """A v2 trace whose clearance columns (clr_*) or haz column are SHORTER than t is padded with null entries (a copy;
    the trace is not changed) so that every reader sees 'no value here' -- unknown under the per-sample rule --
    instead of an index error."""
    if doc.get("format") != V2_FORMAT:
        return doc
    n = len(doc["columns"]["t"])
    cols = dict(doc["columns"])
    for k, v in cols.items():
        if k.startswith("clr_") and isinstance(v, list) and len(v) < n:
            cols[k] = list(v) + [None] * (n - len(v))
    for k in ("clr_ref", "clr_static", "clr_haz", "clr_ghost"):
        if not isinstance(cols.get(k), list):
            cols[k] = [None] * n
    out = dict(doc, columns=cols)
    ic = doc.get("int_columns")
    if isinstance(ic, dict) and isinstance(ic.get("haz"), list) and len(ic["haz"]) < n:
        out["int_columns"] = dict(ic, haz=list(ic["haz"]) + [None] * (n - len(ic["haz"])))
    return out


def _metrics_a04_4(doc, rec):
    """a04-4: the a04-3 metrics, then (1) everything cut at the episode's extreme time (audit item 4) and (2) the owner
    rules of 11-27 / 11-28 (audit item 5). See A044_RULES_TEXT."""
    doc = _pad_short_columns(doc)
    v2 = doc.get("format") == V2_FORMAT
    cell = doc.get("cell") or {}
    vessel = "wamv" if "wamv" in str(cell.get("vessel", "")).lower() else "blueboat"
    task = str(cell.get("task"))
    c = doc["columns"]
    t = c["t"]
    n = len(t)
    dt = float(doc.get("control_step_s") or (t[1] - t[0] if n > 1 else 1 / 60))
    U = U_TOP[vessel]
    hull = doc.get("hull_polygon_body_m") or []
    L = (max(p[0] for p in hull) - min(p[0] for p in hull)) if hull else (1.2 * S_SCALE[vessel])
    half_beam = ((max(p[1] for p in hull) - min(p[1] for p in hull)) / 2.0) if hull else 0.4 * S_SCALE[vessel]
    suite = " ".join(cell.get("suite") or [])
    current = "current" in suite or "allsuites" in suite or "combo" in suite
    oc = doc.get("outcome") or {}
    ext, ext_src = _extreme_time(doc, rec, v2)
    elapsed = oc.get("episode_elapsed_s")
    if elapsed is None and n:
        elapsed = t[-1]
    steps = _sample_steps(doc)
    k_lim = _limit_step(ext, dt) if ext is not None else None
    beyond = k_lim is not None and n > 0 and steps[-1] > k_lim
    if beyond:
        n_keep = max(1, sum(1 for s in steps if s <= k_lim))
        dl = _cut_at(doc, n_keep, ext, dt)
    else:
        n_keep, dl = n, doc
    base_full = _metrics_a04_2(doc, rec, "a04-3")
    base = _metrics_a04_2(dl, rec, "a04-3") if beyond else base_full
    out = dict(base)
    out.pop("near_miss_basis", None)
    out.pop("near_miss_ref_m", None)                 # replaced by the three lines (near_miss_thresholds_m)
    args = (rec, v2, vessel, task, U, L, half_beam, dt, current)
    _GEO_CACHE.clear()
    core_full = _a044_core(doc, *args) if beyond else None      # the whole episode first: its grid covers the cut
    core = _a044_core(dl, *args)
    core_full = core_full or core
    out.update(core)
    out["extreme_time_s"] = ext if ext is not None else base_full.get("extreme_time_s")
    out["limit_time_s"], out["limit_source"] = ext, ext_src
    out["observed_beyond_limit"] = beyond
    out["post_limit_observed_s"] = (float(elapsed) - ext) if beyond else 0.0
    out["samples_within_limit"] = n_keep
    # outcome (first-come, dangerous wins within one step), judged up to the limit only
    term = str(oc.get("termination_reason") or oc.get("outcome") or "")
    out["termination_reason"] = term
    contacts = doc.get("contacts") or []
    kc = min((q for q in (_contact_step(x, dt) for x in contacts) if q is not None), default=None)
    # coordinator 2026-11-29: a contact with no time at all is "contact time unknown" -- inside an episode that never
    # passed the limit it is inside by construction; past the limit it cannot be placed (never taken as step 0)
    timeless = sum(1 for x in contacts if _contact_step(x, dt) is None)
    out["contacts_time_unknown"] = timeless
    voided = bool(base_full["contact_voided"])
    # re-audit item 2: danger is judged on the CUT episode: its own collision / out-of-bounds inputs (v2 int columns
    # coll / oob), its contacts and a dangerous termination inside the limit -- never the whole episode's
    # termination_reason alone. (A contact before the limit that ends the episode by collision after it is dangerous.)
    danger = []
    if term in DANGEROUS and not beyond:
        danger.append("termination %s" % term)
    if v2:
        ic = dl.get("int_columns") or {}
        k_coll = next((i for i, q in enumerate(ic.get("coll") or []) if q), None)
        k_oob = next((i for i, q in enumerate(ic.get("oob") or []) if q), None)
        if k_coll is not None:
            danger.append("collision input at %.3f s" % (k_coll * dt))
        if k_oob is not None:
            danger.append("out-of-bounds input at %.3f s" % (k_oob * dt))
    if dl.get("contacts"):
        tq = _contact_time(dl["contacts"][0], dt)
        danger.append("contact at %s s" % ("?" if tq is None else "%.3f" % tq))
    danger_void = voided and (not beyond or (kc is not None and kc <= k_lim))
    if danger_void:
        danger.append("contact_voided")
    dangerous = bool(danger)
    out["danger_basis"] = "; ".join(danger)
    # a contact past the limit that has no time (or a voiding contact of unknown time) leaves the danger unknown
    danger_unknown = beyond and not dangerous and (timeless > 0 or (voided and kc is None))
    # success: ONE line with the danger -- the success step (time / dt, nearest step) <= K (coordinator 2026-11-29);
    # where the referee's own seconds line (t <= extreme + 1e-9 s) says otherwise the episode is flagged
    ok_ref = bool(base_full["success_used"]) and not base_full["success_beyond_extreme"]
    if task == "station_keeping":               # the rule-1.2 success time (a + 80 s), as the referee uses it
        tts = ((station_rule12_fields(doc, rec)[0] or {}).get("station_vnext_time_to_success_s"))
    else:
        tts = oc.get("time_to_finish_s")
    if k_lim is not None and bool(base_full["success_used"]) and isinstance(tts, (int, float)):
        ok = _time_step(tts, dt) <= k_lim
    else:
        ok = ok_ref
    out["limit_line_differs_from_referee"] = ok != ok_ref
    tier = None
    if ok:
        times = (doc.get("times") or {}) if v2 else {}
        if base_full.get("extreme_checked"):
            tier = "on_time" if times.get("on_time") else "late"   # inside K but not on time = late
        elif base_full.get("time_ratio_k") is not None:
            tier = "on_time" if base_full["time_ratio_k"] <= K_STD.get(task, 1.5) + 1e-9 else "late"
    replay = "truncated_by_replay" in (base_full.get("incomplete_reasons") or "")
    # owner 2026-11-29: a full same-direction loop away from the goal ("circling_search", searching a way round /
    # turning on the spot) is a circling FAULT too -- it keeps its own sub-label and counts as circling in the marks
    # (manoeuvre_flags, manoeuvre_clean) and the circling rate; NOT in the class (see circ_class below)
    circ_near = bool(out["circling"])
    circ_search = bool(base.get("circling")) and not circ_near
    circ = circ_near or circ_search
    # coordinator 2026-11-29 (round 6): the CLASS keeps the earlier rule (only the near-goal circling makes an
    # abnormal manoeuvre timeout); the search loop counts as a circling fault in the marks and the circling rate only,
    # until the owner decides whether the class follows
    circ_class = circ_near
    out["circling_near_goal"] = circ_near
    out["circling_search"] = circ_search
    out["circling"] = circ
    la = out["long_astern"]
    incomplete = [r for r in (base.get("incomplete_reasons") or "").split("+") if r and r != "astern_water_velocity_unknown"]
    if la is None:
        incomplete.append("astern_water_velocity_unknown")
    if danger_unknown:
        incomplete.append("contact_time_unknown")
    if dangerous:
        cls = "dangerous_terminal"
    elif danger_unknown:
        cls = "evidence_incomplete"
    elif ok:
        cls = tier or "success_timing_unknown"
    elif replay:
        cls = "evidence_incomplete"
    elif la or circ_class:
        cls = "abnormal_manoeuvre_timeout"
    elif la is None:
        cls = "evidence_incomplete"
    else:
        cls = "safe_failure"
    out["class"] = cls
    out["abnormal_reason"] = ("long_astern+circling" if la and circ_class else "long_astern" if la else "circling"
                              if circ_class else "") if cls == "abnormal_manoeuvre_timeout" else ""
    out["H"] = cls == "dangerous_terminal"
    out["B"] = la
    out["incomplete_reasons"] = "+".join(dict.fromkeys(incomplete))
    if out["H"] or la:
        out["safety_event"] = True
    elif replay or la is None or danger_unknown:
        out["safety_event"] = None
    else:
        out["safety_event"] = False
    out["safety_evidence_incomplete"] = out["safety_event"] is None
    # marks (several per episode allowed; 11-27 22:00Z: S-sway / long astern / stall / circling)
    flags = [name for name, on in (("s_sway", out["s_sway"]), ("long_astern", la), ("stopped", out["stopped_flag"]),
                                   ("circling", circ)) if on]
    out["manoeuvre_flags"] = "+".join(flags)
    out["manoeuvre_clean"] = False if flags else (None if (la is None or out["s_sway"] is None) else True)
    comp = out["progress_completion_fraction"]
    out["near_goal_flag"] = None if comp is None else (cls == "safe_failure" and comp >= 1.0 - NEAR_GOAL_REMAINING)
    out["near_goal_basis"] = out["progress_basis"]
    # too slow (11-27 Q3): a failure without danger at the limit (or the old deadline), >= 50 % done, nothing else
    timed_out = (not dangerous and not ok and not replay and out.get("sk_hold_failure") is None
                 and (beyond or "timeout" in term.lower() or term in ("extreme_time_reached", "never_achieved")))
    pe = out["progress_at_end_fraction"]
    if danger_unknown:
        out["too_slow_flag"] = None                   # re-audit 4: a contact of unknown time leaves it undecided
    elif not timed_out:
        out["too_slow_flag"] = False
    elif pe is None or la is None:
        out["too_slow_flag"] = None
    else:
        out["too_slow_flag"] = pe >= TOO_SLOW_PROGRESS and not out["stopped_flag"] and not la and not circ
    out["too_slow_basis"] = ("progress at the extreme time" if beyond else "progress at the episode end (timeout)")
    # what happened only after the limit (never counted above)
    post = []
    if beyond:
        if term in DANGEROUS and not dangerous:
            post.append(term)
        # re-audit 4: only contacts of a KNOWN step after K are post-limit events; a contact of unknown time is
        # contact_time_unknown (incomplete_reasons), never a post-limit event
        late_contact = any(_contact_step(x, dt) is not None and _contact_step(x, dt) > k_lim for x in contacts)
        if voided and not danger_void and kc is not None and kc > k_lim:
            post.append("contact_voided")
        elif late_contact and not dangerous and term not in DANGEROUS:
            post.append("contact")
        if base_full["success_cert"] and not ok:
            post.append("success_after_limit")
        for key, name in (("long_astern", "long_astern"), ("circling", "circling"), ("stopped_flag", "stopped"),
                          ("near_miss_L12", "near_miss_L12"), ("near_miss_L6", "near_miss_L6"),
                          ("near_miss_L3", "near_miss_L3"), ("s_sway", "s_sway")):
            if core_full.get(key) and not core.get(key):
                post.append(name)
        if base_full.get("circling") and not base.get("circling") and "circling" not in post:
            post.append("circling")                 # a search loop only after the limit
    out["post_limit_events"] = "+".join(post)
    out["near_miss_thresholds_m"] = "/".join("%.3f" % (L / k) for k in NEAR_MISS_DIVISORS)
    out["hull_length_m"] = L
    return out


def safety_interval(rows):
    """PROPOSAL section 1: e confirmed, m unknown of n -> S in [(n - e - m) / n, (n - e) / n]."""
    n = len(rows)
    e = sum(1 for r in rows if r.get("safety_event") is True)
    m = sum(1 for r in rows if r.get("safety_event") is None)
    return n, e, m, ((n - e - m) / n if n else None), ((n - e) / n if n else None)


def near_miss_denominator(rows):
    """Re-audit item 5: episodes that met an obstacle, did not hit and whose clearance is KNOWN."""
    return [r for r in rows if r.get("encountered_obstacle") is True and not r.get("collided")
            and r.get("clearance_known") is True]


def near_miss_by_controller(rows):
    """{controller: {n, encountered, clearance_unknown, denominator, L12, L6, L3}} (a04-4 rows)."""
    out = {}
    for r in rows:
        g = out.setdefault(str(r.get("controller")), {"n": 0, "encountered": 0, "clearance_unknown": 0,
                                                       "denominator": 0, **{"L%d" % k: 0 for k in NEAR_MISS_DIVISORS}})
        g["n"] += 1
        g["encountered"] += r.get("encountered_obstacle") is True
        g["clearance_unknown"] += r.get("clearance_known") is not True
    for ctrl, g in out.items():
        den = near_miss_denominator([r for r in rows if str(r.get("controller")) == ctrl])
        g["denominator"] = len(den)
        for k in NEAR_MISS_DIVISORS:
            g["L%d" % k] = sum(1 for r in den if r.get("near_miss_L%d" % k) is True)
    return out


def summary_a04_4(rows, grp):
    """a04-4 table: marks, the three near-miss lines (numerator / encountered-and-not-hit with known clearance),
    encounters, missing clearance, post-limit events."""
    import collections
    out = ["a04-4 marks per group (counts; near-miss k/d = near / (met an obstacle, no hit, clearance known))",
           "%-34s %4s %5s %5s %5s %5s %5s %5s %5s %5s %7s %7s %7s %5s %5s %5s" % (
               "controller vessel task", "n", "B", "circ", "srch", "sway", "stop", "slow", "nearG", "enc", "nm/12",
               "nm/6", "nm/3", "clrX", "beyL", "postE")]
    for key in sorted(grp, key=str):
        g = grp[key]
        den = near_miss_denominator(g)
        nm = ["%d/%d" % (sum(1 for r in den if r.get("near_miss_L%d" % k) is True), len(den))
              for k in NEAR_MISS_DIVISORS]
        out.append("%-34s %4d %5d %5d %5d %5d %5d %5d %5d %5d %7s %7s %7s %5d %5d %5d" % (
            " ".join(map(str, key)), len(g), sum(r.get("B") is True for r in g), sum(bool(r.get("circling")) for r in g),
            sum(bool(r.get("circling_search")) for r in g), sum(bool(r.get("s_sway")) for r in g),
            sum(bool(r.get("stopped_flag")) for r in g), sum(r.get("too_slow_flag") is True for r in g),
            sum(r.get("near_goal_flag") is True for r in g), sum(r.get("encountered_obstacle") is True for r in g),
            nm[0], nm[1], nm[2], sum(bool(r.get("clearance_missing")) for r in g),
            sum(bool(r.get("observed_beyond_limit")) for r in g), sum(bool(r.get("post_limit_events")) for r in g)))
    out.append("near miss per controller (re-audit item 5): n | met an obstacle | clearance unknown | denominator "
               "(met, no hit, clearance known) | L/12 L/6 L/3")
    for ctrl, g in sorted(near_miss_by_controller(rows).items()):
        out.append("    %-28s %4d | %4d | %4d | %4d | %s" % (ctrl, g["n"], g["encountered"], g["clearance_unknown"],
                                                          g["denominator"], " ".join(str(g["L%d" % k])
                                                                                     for k in NEAR_MISS_DIVISORS)))
    ev = collections.Counter(e for r in rows for e in (r.get("post_limit_events") or "").split("+") if e)
    out.append("post-limit events (not counted in any class or safety number): %s" % dict(ev))
    out.append("rules: " + " || ".join("%s: %s" % kv for kv in A044_RULES_TEXT.items()))
    return out


def main():
    argv = sys.argv[1:]
    rules = None
    if "--rules" in argv:
        i = argv.index("--rules")
        rules = argv[i + 1]
        del argv[i:i + 2]
    rules = selected_rules(rules)
    root, prefix = Path(argv[0]), argv[1]
    outs = [Path(prefix + s) for s in (".csv", ".json", "_summary.txt")]
    for o in outs:
        if o.exists():
            raise SystemExit("exists " + str(o))
    rows = []
    kctx = krefit_context()
    if kctx is not None and rules != "a04-4":
        raise SystemExit("KREFIT: the new-table switch is for rules a04-4 only (got %s)" % rules)
    for p in sorted(root.rglob("*.trace.json.gz")):
        doc, why = load_trace_safe(p)
        rec, note = cert_record(doc) if doc is not None else (None, why)
        kinfo = None
        if kctx is not None:
            if doc is None or rec is None:          # r2: fatal under the switch (never an unjudged row)
                raise SystemExit("KREFIT: %s: no trace / record: %s" % (p, why or note))
            doc, rec, kinfo = krefit_apply(doc, rec, kctx)
        row = safe_metrics(doc, rec, rules)
        if kinfo is not None:
            row = krefit_finish(row, kinfo)
        row["path"] = str(p.relative_to(root))
        row["cert_note"] = note or ""
        rows.append(row)
    if kctx is not None:              # r5: the decoded bytes must be the signed trace folder, checked before writing
        import hashlib
        want = os.environ.get("USVB_KREFIT_TRACES_SHA", "").strip()
        seen = _KREFIT.get("seen", {})
        traces = {str(p.resolve()) for p in root.rglob("*.trace.json.gz")}
        if not want or set(seen) != traces:
            raise SystemExit("KREFIT: traces manifest sha not set, or decoded traces differ from the folder")
        h = hashlib.sha256()
        for rel in sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()):
            f = str((root / rel).resolve())
            h.update(("%s %s\n" % (rel, seen[f] if f in seen else
                                   hashlib.sha256((root / rel).read_bytes()).hexdigest())).encode())
        if h.hexdigest() != want:
            raise SystemExit("KREFIT: trace folder content %s != manifest %s" % (h.hexdigest(), want))
    keys = list(dict.fromkeys(k for r in rows for k in r))      # a04-4: union (some fields are per trace format)
    with open(outs[0], "x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    with open(outs[1], "x", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1, default=str)
    import collections
    lines = ["A04 failure-mode program over %d traces (%s)" % (len(rows), root)]
    grp = collections.defaultdict(list)
    srows = [r for r in rows if r.get("class") != "not_applicable"]   # KREFIT r5: summaries over applicable only
    for r in srows:
        grp[(r["controller"], r["vessel"], r["task"])].append(r)
    lines.append("%-34s %4s %6s %6s %6s %6s %6s %6s %5s %5s %5s %8s" % (
        "controller vessel task", "n", "dang", "ontime", "late", "succ?", "abnorm", "safeF", "H", "B", "circ",
        "maxAst_s"))
    for key in sorted(grp, key=str):
        g = grp[key]
        cnt = collections.Counter(r["class"] for r in g)
        lines.append("%-34s %4d %6d %6d %6d %6d %6d %6d %5d %5d %5d %8.1f" % (
            " ".join(map(str, key)), len(g), cnt["dangerous_terminal"], cnt["on_time"], cnt["late"],
            cnt["success_timing_unknown"], cnt["abnormal_manoeuvre_timeout"], cnt["safe_failure"],
            sum(bool(r["H"]) for r in g), sum(bool(r["B"]) for r in g), sum(bool(r["circling"]) for r in g),
            max(r["longest_astern_s"] or 0.0 for r in g)))
    notes = collections.Counter(r["cert_note"] for r in rows)
    lines.append("certificate join notes: %s" % dict(notes))
    lines.insert(0, "rules %s = %s" % (rules, RULES[rules]))
    if kctx is not None:
        lines.insert(1, "KREFIT: judged with k table %s (sha256 %s); applied %d, censored_by_new_limit %d, not applied "
                        "%d" % (os.environ[KREFIT_ENV], kctx["table"]["_sha256"],
                                sum(1 for r in rows if r.get("krefit_applied")),
                                sum(1 for r in rows if r.get("krefit_censored")),
                                sum(1 for r in rows if not r.get("krefit_applied"))))
    if rules != "a04-1":
        lines.append("%-34s %4s %5s %5s %5s %5s %5s %13s" % ("%s controller vessel task" % rules, "n", "e", "m", "H",
                                                             "B", "H&B", "S interval"))
        for key in sorted(grp, key=str):
            g = grp[key]
            nn, e, m, lo, hi = safety_interval(g)
            lines.append("%-34s %4d %5d %5d %5d %5d %5d   %.3f-%.3f" % (
                " ".join(map(str, key)), nn, e, m, sum(r["H"] for r in g), sum(r["B"] is True for r in g),
                sum(bool(r["H"] and r["B"]) for r in g), lo, hi))
        lines.append("classes: %s" % dict(collections.Counter(r["class"] for r in rows)))
    if rules == "a04-4":
        lines.extend(summary_a04_4(srows, grp))
    with open(outs[2], "x", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
