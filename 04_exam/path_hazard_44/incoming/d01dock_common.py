"""Shared pieces of the D01-docking PPO tools (runner on the box, judge on the PC): plan reading, tree modules by
file path, certificate acceptance, per-cell counts. Pure Python (no torch / Isaac); the tree's modules are imported
from the tree folder given (never from this folder).

Acceptance of one PPO certificate (accept_cell; [] = a valid finished certificate):
  * the D01 queue's own per-certificate check, unchanged: scripts/rental_lx/queue_lx.py cert_acceptance (complete,
    exactly env 0..63 x episode 0 keys, seed / namespace / block / purpose = the plan's, header task / vessel,
    v-next verdict on every record, D7 key = the record's key, scenario hashes of every pairing primitive and the
    docking items berth / direction_stratum / spawn_pose) and trace_index_errors (traces on, as in D01);
  * PPO identity: header.controller.name 'learned', header.checkpoint.sha256 = the plan's, the cell configuration
    planned for the plan's training seed with admission 'admitted' AND flag 'pass' (GPT review r1: a below-gate
    seed never counts), its journal suite = the cell's tokens;
  * A11: a11_eval_policy_io.check_certificate with the plan's policy IO (stamp + sidecar status 'closed' without
    problems + the sidecar's checkpoint SHA-256).
An attempt counts as done only with its explicit attempt record <stem>.attempt.json (written by the runner after the
process tree exited: rc 0, no timeout, accepted, the certificate's SHA-256) -- attempt_done().
Trace lock (GPT review r3 item 4): when the runner accepts an attempt it calls lock_traces(): every trace the index
lists is read and the episode record embedded in it (usvb_trace.py _document "record" / "outcome") must equal the
certificate's record of the same (env, ep) on EVERY field both carry (outcome / success / termination / referee lines
...), each certificate key once, no trace file outside the index; the record then stores the index SHA-256 and the
SHA-256 of every trace file ("traces"). attempt_done() re-verifies that lock (check_trace_lock: same index bytes, same
file bytes, no extra *.trace.json.gz), so a trace swapped after acceptance -- even with the same key and size -- makes
the attempt not done; the judge reads failmode's input only from that locked list.

D01 reference (reference_of / reference_diffs): per certificate the scenario-defining header items (seed, block,
registry, pool file / digest, condition parameters and tokens, deadline, referee, SA rule, scientific environment
without the controller-variant names, level / journal / speed / outcome stamps, wind and roll-pitch coefficients used,
pairing primitives) and per (env, ep) key the scenario hashes, the D7 key and the referee lines / runtime cap. NOT
compared (by design): controller, checkpoint, code tree, runtime paths, and dynamic_hazards_header.pool_manifest_sha256
(the 11001 gate pin, option A, changes the manifest 45b14f85... -> 20c2996e...; the 41041 pool file itself is compared).
"""
from __future__ import annotations

import datetime
import gzip
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path

PLAN_SCHEMA = "usvbench.d01dock_a11_plan/1"
SUMMARY_SCHEMA = "usvbench.d01dock_a11_summary/1"
CLS = ("on_time", "late", "safe_failure", "abnormal_manoeuvre_timeout", "dangerous_terminal")
LONG_ASTERN_S = {"blueboat": 3.0, "wamv": 7.0}          # failmode.py N_LONG_ASTERN_S (总待办 1.7)
ARTIFACT_SUFFIXES = ("", ".cell.json", ".a11_eval.json", ".a11_cell.json")
ATTEMPT_SCHEMA = "usvbench.d01dock_a11_attempt/1"
REFERENCE_SCHEMA = "usvbench.d01dock_reference/1"
PLATFORM_SCHEMA = "usvbench.d01dock_platform/1"         # d01dock_platform.py: D01 (Linux) vs this platform (Windows)
WAVE_CELLS = tuple("d01_dk_bb_ppo_%s" % s for s in ("waves_D1", "waves_D2", "waves_D3", "waves_D4",
                                                    "allsuites_no_intruder"))
_MODULES = {}
HEADER_ITEMS = (
    ("task_id", ("header", "task_id")), ("vessel", ("header", "vessel")), ("level", ("header", "level")),
    ("num_envs", ("header", "num_envs")), ("episodes_requested", ("header", "episodes_requested")),
    ("seed", ("header", "eval_seed")), ("seed_namespace", ("header", "seed_namespace", "namespace")),
    ("seed_block", ("header", "seed_namespace", "block_id")),
    ("registry_sha256", ("header", "seed_namespace", "registry_sha256")),
    ("pool_file_sha256", ("header", "dynamic_hazards_header", "docking_pool", "file_sha256")),
    ("pool_digest", ("header", "dynamic_hazards_header", "pool_digest")),
    ("conditions_parameters_sha256", ("header", "suite_presets", "journal_conditions", "conditions_parameters_sha256")),
    ("tokens", ("header", "suite_presets", "journal_conditions", "tokens")),
    ("suite", ("header", "suite_presets", "suite")),
    ("resolved_deadline_s", ("header", "resolved_deadline_s")), ("referee", ("header", "referee")),
    ("sa_rule", ("header", "sa_rule")), ("level_distance", ("header", "level_distance")),
    ("journal", ("header", "journal")), ("speed_reference", ("header", "speed_reference")),
    ("outcome_semantics", ("header", "outcome_semantics")),
    ("evaluation_protocol_version", ("header", "evaluation_protocol_version")),
    ("wind_coefficients_used", ("header", "wind_coefficients", "used")),
    ("rollpitch_damping_used", ("header", "rollpitch_damping", "used")),
    ("pairing_primitives", ("header", "pairing", "primitives")))
REFEREE_ITEMS = ("standard_time_s", "extreme_time_s", "extreme_time_table_s", "frozen_deadline_s",
                 "episode_runtime_cap_s", "contract_deadline_s", "direct_run_time_s", "route_length_m",
                 "route_length_source", "k_standard", "k_extreme", "k_extreme_source", "extreme_cap_applied",
                 "extreme_capped", "components", "task", "kext_table_sha256")
VARIANT_NAMES = ("USVBENCH_PID_VARIANT", "USVBENCH_MPPI_VARIANT")     # controller choice, not the scenario
TRACE_INDEX = "index.json"
TRACE_GLOB = "*.trace.json.gz"                          # failmode.py main: root.rglob("*.trace.json.gz")
TRACE_RECORD_REQUIRED = ("env", "ep", "success")
TRACE_RECORD_OMITTED = ("conditions",)                  # scripts/usvb_trace.py RECORD_DROP (replaced by its summary)
# usvb_trace.py _document "outcome" block vs the certificate record
TRACE_OUTCOME_PAIRS = (("success", "success"), ("termination_reason", "termination_reason"), ("outcome", "outcome"),
                       ("time_to_finish_s", "tts_s"), ("episode_elapsed_s", "episode_elapsed_s"))


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tree_module(tree, relative, name):
    """A tree module imported by FILE PATH under a private name (one object per (tree, file))."""
    path = (Path(tree) / relative).resolve()
    key = (str(path), name)
    if key not in _MODULES:
        if not path.is_file():
            raise FileNotFoundError("tree module missing: %s" % path)
        spec = importlib.util.spec_from_file_location("_d01dock_%s_%d" % (name, len(_MODULES)), str(path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MODULES[key] = module
    return _MODULES[key]


def queue_lx(tree):
    return tree_module(tree, "scripts/rental_lx/queue_lx.py", "queue_lx")


def policy_module(tree):
    return tree_module(tree, "scripts/a11_eval_policy_io.py", "a11_eval_policy_io")


def load_plan(path):
    plan = read_json(path)
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("plan %s is not a %s plan" % (path, PLAN_SCHEMA))
    names = [c["name"] for c in plan["cells"]]
    if len(set(names)) != len(names):
        raise ValueError("plan %s has duplicate cell names" % path)
    return plan


def expected_io(tree, plan):
    """The policy IO the certificates must show: the launcher flags of the plan through the tree's policy_io, with the
    trained width (env base 44 + clock 2 + dock motion 3 = 49 for the docking run) completed from the plan."""
    M = policy_module(tree)
    flags = dict(plan["launcher_args"])
    io = M.policy_io(flags.get("--a11-obs-clock", "off"), flags.get("--a11-decision-hz", 60),
                     flags.get("--a11-obs-speed-norm", "fixed2"), flags.get("--a11-obs-yawrate-norm", "fixed"),
                     flags.get("--a11-obs-frames", 1), flags.get("--a11-obs-sk-timer", "off"),
                     task="journal:%s" % plan["task"],
                     obs_frames_reproject=flags.get("--a11-obs-frames-reproject", "interp_fill"),
                     obs_dock_motion=flags.get("--a11-obs-dock-motion", "off"))
    io["obs_dim"] = int(plan["obs_dim"])
    return io


def queue_cfg(plan):
    """The queue_lx config fields cert_acceptance / trace_index_errors read."""
    s = plan["seed"]
    return {"num_envs": plan["num_envs"], "episodes": plan["episodes"],
            "seed": {"seed_namespace": s["seed_namespace"], "seed_block": s["seed_block"],
                     "run_purpose": s["run_purpose"], "eval_seed": s["eval_seed"]},
            "env": {"USVBENCH_REFEREE": plan["env"]["USVBENCH_REFEREE"]}}


def stem(out):
    out = str(out)
    return out[:-5] if out.endswith(".json") else out


def artifacts(out):
    """Every file / folder one attempt writes (never overwritten): the certificate, run_cell's cell configuration,
    the A11 sidecar, the wrapper's plan, the log and the trace folder."""
    out = Path(out)
    found = [Path(str(out) + s) for s in ARTIFACT_SUFFIXES]
    found += [Path(stem(out) + ".log"), Path(stem(out) + ".traces"), Path(stem(out) + ".calm_twin.json"),
              attempt_record_path(out)]
    return found


def attempt_record_path(out):
    return Path(stem(out) + ".attempt.json")


ATTEMPT_ENDINGS = tuple(sorted({".json" + s for s in ARTIFACT_SUFFIXES if s} |
                               {".json", ".log", ".traces", ".calm_twin.json", ".attempt.json"},
                               key=len, reverse=True))


def issued_number(suffix):
    """The attempt number of a stem suffix ('' or '_r<k>') exactly as the runner issues names (GPT review r5 item 2):
    '' -> 1, '_r<k>' -> k for k >= 2 written without leading zeros; anything else ('_r0', '_r1', '_r02') -> None."""
    if suffix == "":
        return 1
    m = re.fullmatch(r"_r([1-9][0-9]*)", suffix)
    return int(m.group(1)) if m and int(m.group(1)) >= 2 else None


def issued_name(name, k):
    """The attempt name the runner issues for attempt K of cell NAME (run_d01dock_a11.Runner.attempts)."""
    return name if k == 1 else "%s_r%d" % (name, k)


def attempt_files(folder, names):
    """[(file name as on disk, cell name, k, canonical)] of every file / folder in FOLDER that belongs to an attempt-like
    stem <name> / <name>_r<digits> of the given cell names, compared CASE-INSENSITIVELY as Windows resolves file names
    (GPT review r7: x_R0.log, x_r0.JSON, X.JSON are all seen). k = the attempt number (issued_number of the casefolded
    suffix; None for _r0 / _r1 / leading zeros); canonical = the name is EXACTLY the runner's (issued_name + one of
    ATTEMPT_ENDINGS, same case). Anything not canonical is odd (odd_attempt_files)."""
    folder = Path(folder)
    if not folder.is_dir() or not names:
        return []
    pattern = re.compile(r"(%s)((?:_r[0-9]+)?)" % "|".join(re.escape(n) for n in names), re.IGNORECASE)
    by_fold = {n.casefold(): n for n in names}
    found = []
    for entry in folder.iterdir():
        low = entry.name.casefold()
        for ending in ATTEMPT_ENDINGS:
            if low.endswith(ending.casefold()):
                stem_ = entry.name[:-len(ending)]
                m = pattern.fullmatch(stem_)
                if m:
                    name = by_fold[m.group(1).casefold()]
                    k = issued_number(m.group(2).casefold())
                    canonical = (k is not None and stem_ == issued_name(name, k)
                                 and entry.name.endswith(ending))
                    found.append((entry.name, name, k, canonical))
                break
    return found


def attempt_stems(folder, names):
    """{stem as on disk: (name, k)} of every attempt-like stem of the given cell names that left ANY file in the folder
    (certificate, record, log, traces, ...; case-insensitive, attempt_files), whatever --max-attempts is; k = the
    attempt number when every file of the stem carries the runner's exact name, else None (never issued: _r0, _r1,
    leading zeros, or another letter case). The runner scans all of them for live processes (paths are compared
    case-insensitively there); the judge never accepts k = None."""
    found = {}
    for fname, name, k, canonical in attempt_files(folder, names):
        stem_ = fname[:len(fname) - len(next(e for e in ATTEMPT_ENDINGS if fname.casefold().endswith(e.casefold())))]
        prev = found.get(stem_)
        k = k if canonical else None
        found[stem_] = (name, None if (prev is not None and prev[1] is None) else k)
    return found


def odd_attempt_files(folder, name):
    """Sorted names (as on disk) of every file / folder of the cell NAME whose name is not EXACTLY one the runner
    issues: _r0, _r1, leading zeros (GPT review r6 item 2) or any other letter case of a name / suffix / ending (x_R0.log,
    x_r0.JSON, X.JSON, x_R2.json; GPT review r7). Any such artifact makes the whole cell invalid / refused."""
    return sorted(fname for fname, n, k, canonical in attempt_files(folder, [name]) if n == name and not canonical)

def attempts_on_disk(folder, name):
    """[(k, certificate path)] of the attempt-like stems of one cell found on disk: issued names in attempt order,
    then the never-issued ones (k None)."""
    stems = attempt_stems(folder, [name])
    found = [(k, Path(folder) / ("%s.json" % s)) for s, (n, k) in stems.items() if n == name]
    return sorted(found, key=lambda x: (x[0] is None, x[0] or 0, str(x[1])))


def attempt_record(out):
    """The attempt record (dict) or None."""
    try:
        rec = read_json(attempt_record_path(out))
        return rec if isinstance(rec, dict) else None
    except (OSError, ValueError):
        return None


def attempt_done(out, bind=None):
    """[] when <stem>.attempt.json says this attempt ended cleanly (rc 0, no timeout, accepted) and names the
    certificate's current SHA-256; else the reasons (a timed-out / non-zero / unrecorded attempt never counts).
    bind = {"queue": SHA-256 of runner_config.json[, "cells": SHA-256 of runner_config_cells.json]}: the record must
    have been written under exactly those queue configurations (GPT review r4 item 4)."""
    path = attempt_record_path(out)
    if not path.is_file():
        return ["no attempt record %s (the attempt never finished under the runner)" % path.name]
    try:
        rec = read_json(path)
    except (OSError, ValueError):
        return ["attempt record unreadable"]
    bad = []
    if not isinstance(rec, dict):
        return ["attempt record is not an object"]
    if rec.get("attempt") != Path(stem(out)).name:            # GPT review r5 item 2: the record is THIS attempt's
        bad.append("attempt record names attempt %r, the file is %r" % (rec.get("attempt"), Path(stem(out)).name))
    for key, want in sorted((bind or {}).items()):
        got = (rec.get("config_sha256") or {}).get(key) if isinstance(rec.get("config_sha256"), dict) else None
        if want is None or got != want:
            bad.append("attempt record bound to %s configuration %s, not this queue's %s" % (key, got, want))
    if rec.get("schema") != ATTEMPT_SCHEMA:
        bad.append("attempt record schema %r" % rec.get("schema"))
    if rec.get("ok") is not True or rec.get("rc") != 0 or rec.get("timed_out") is not False:
        bad.append("attempt record ok %r rc %r timed_out %r" % (rec.get("ok"), rec.get("rc"), rec.get("timed_out")))
    if not Path(out).is_file() or rec.get("cert_sha256") != sha256_file(out):
        bad.append("attempt record names another certificate")
    if not bad:
        bad += ["trace lock: %s" % r for r in check_trace_lock(out, rec.get("traces"))]
    return bad


def trace_folder(out):
    return Path(stem(out) + ".traces")


def _canon(value):
    """Comparable form of a JSON value (NaN == NaN, key order ignored)."""
    return json.dumps(value, sort_keys=True, allow_nan=True, default=str)


def writer_digest(value):
    """scripts/usvb_trace.py _digest (the conditions summary's SHA-256), reproduced exactly."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str,
                                     allow_nan=True).encode("utf-8")).hexdigest()


def trace_record_diffs(rec, cert):
    """[(field, 'missing' | 'differs' | 'extra')] of a trace's embedded record against the certificate record, by the
    writer's real format (GPT review r3/r4; scripts/usvb_trace.py RECORD_DROP + _document): the trace record is the
    certificate record minus TRACE_RECORD_OMITTED ('conditions'), plus 'conditions_summary' = {levels, combinations,
    sha256 = _digest(conditions)} exactly when the certificate's 'conditions' is an object. Every other certificate
    field must be present and equal; any other trace field is extra."""
    out = []
    for name in cert:
        if name in TRACE_RECORD_OMITTED:
            continue
        if name not in rec:
            out.append((name, "missing"))
        elif _canon(rec[name]) != _canon(cert[name]):
            out.append((name, "differs"))
    stamp = cert.get("conditions")
    summary = isinstance(stamp, dict)
    if summary:
        want = {"levels": stamp.get("levels"), "combinations": stamp.get("combinations"), "sha256": writer_digest(stamp)}
        if "conditions_summary" not in rec:
            out.append(("conditions_summary", "missing"))
        elif _canon(rec["conditions_summary"]) != _canon(want):
            out.append(("conditions_summary", "differs"))
    allowed = (set(cert) - set(TRACE_RECORD_OMITTED)) | ({"conditions_summary"} if summary else set())
    out += [(name, "extra") for name in sorted(rec) if name not in allowed]
    return out


def _trace_names(folder):
    """Every *.trace.json.gz under the folder (what failmode.py reads), as folder-relative POSIX names."""
    return sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob(TRACE_GLOB))


def lock_traces(out, limit=8):
    """(lock or None, problems) of an attempt's traces at acceptance (module docstring). lock = {"index": "index.json",
    "index_sha256", "files": {file name: SHA-256}} -- None whenever there is a problem."""
    folder = trace_folder(out)
    index = folder / TRACE_INDEX
    try:
        doc = read_json(out)
        records = doc.get("records") if isinstance(doc, dict) else None
        if not isinstance(records, list):
            raise ValueError("no records list")
    except (OSError, ValueError) as exc:
        return None, ["certificate unreadable for the trace lock (%s)" % type(exc).__name__]
    if not index.is_file():
        return None, ["no trace index %s" % index]
    try:
        idx = read_json(index)
    except (OSError, ValueError) as exc:
        return None, ["trace index unreadable (%s)" % type(exc).__name__]
    written = idx.get("written") if isinstance(idx, dict) else None
    if not isinstance(written, list):
        return None, ["trace index has no 'written' list"]
    problems, by_key = [], {}
    for r in records:
        key = (r.get("env"), r.get("ep")) if isinstance(r, dict) else None
        if key is None or key in by_key:
            problems.append("certificate record key %r not unique" % (key,))
        else:
            by_key[key] = r
    files, seen, differ = {}, set(), {}
    for w in written:
        if not (isinstance(w, dict) and isinstance(w.get("env"), int) and isinstance(w.get("ep"), int)
                and isinstance(w.get("file"), str) and w["file"] and "/" not in w["file"] and "\\" not in w["file"]
                and w["file"] not in (".", "..")):
            problems.append("malformed index entry %s" % str(w)[:80])
            continue
        key = (w["env"], w["ep"])
        if key in seen or w["file"] in files:
            problems.append("index lists key %s / file %s twice" % (key, w["file"]))
            continue
        seen.add(key)
        path = folder / w["file"]
        if not path.is_file():
            problems.append("trace file %s missing" % w["file"])
            continue
        files[w["file"]] = sha256_file(path)
        try:
            with gzip.open(path, "rb") as fh:
                trace = json.loads(fh.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - any unreadable trace is a problem, never a crash
            problems.append("trace %s unreadable (%s)" % (w["file"], type(exc).__name__))
            continue
        rec = trace.get("record") if isinstance(trace, dict) else None
        cert = by_key.get(key)
        if not isinstance(rec, dict):
            problems.append("trace %s embeds no episode record" % w["file"])
            continue
        if cert is None:
            problems.append("trace %s key %s is not a certificate record" % (w["file"], key))
            continue
        for name in TRACE_RECORD_REQUIRED:
            if name not in rec:
                differ.setdefault("record.%s missing" % name, []).append(key)
        for name, why in trace_record_diffs(rec, cert):
            differ.setdefault("record.%s %s" % (name, why), []).append(key)
        outcome = trace.get("outcome") if isinstance(trace.get("outcome"), dict) else {}
        for mine, theirs in TRACE_OUTCOME_PAIRS:
            if mine in outcome and theirs in cert and _canon(outcome[mine]) != _canon(cert[theirs]):
                differ.setdefault("outcome.%s differs" % mine, []).append(key)
    problems += ["trace %s (vs the certificate) on %d keys (first %s)" % (k, len(v), v[:3])
                 for k, v in sorted(differ.items())]
    if seen != set(by_key):
        problems.append("trace keys %d != certificate keys %d (only traces %s, only certificate %s)"
                        % (len(seen), len(by_key), sorted(seen - set(by_key))[:3], sorted(set(by_key) - seen)[:3]))
    extra = [n for n in _trace_names(folder) if n not in files]
    if extra:
        problems.append("%d trace files outside the index (first %s)" % (len(extra), extra[:3]))
    if problems:
        return None, problems[:limit]
    return {"index": TRACE_INDEX, "index_sha256": sha256_file(index), "files": dict(sorted(files.items()))}, []


def check_trace_lock(out, lock):
    """[] when the attempt's traces are exactly the locked bytes: the index SHA-256, every locked file's SHA-256, and
    no other *.trace.json.gz in the folder; else the reasons."""
    if not isinstance(lock, dict) or not isinstance(lock.get("files"), dict) or not lock["files"] \
            or not isinstance(lock.get("index_sha256"), str):
        return ["the attempt record locks no traces"]
    folder = trace_folder(out)
    bad = []
    index = folder / lock.get("index", TRACE_INDEX)
    if not index.is_file() or sha256_file(index) != lock["index_sha256"]:
        bad.append("trace index is not the locked one")
    changed = [n for n, digest in sorted(lock["files"].items())
               if not (folder / n).is_file() or sha256_file(folder / n) != digest]
    if changed:
        bad.append("%d trace files are not the locked bytes (first %s)" % (len(changed), changed[:3]))
    extra = [n for n in _trace_names(folder) if n not in lock["files"]]
    if extra:
        bad.append("%d trace files not in the lock (first %s)" % (len(extra), extra[:3]))
    return bad


def dig(doc, path):
    for key in path:
        if not isinstance(doc, dict):
            return None
        doc = doc.get(key)
    return doc


def reference_of(doc):
    """The scenario-defining content of a certificate (module docstring): {header: {...}, keys: {"env,ep": {...}}}."""
    header = {name: dig(doc, path) for name, path in HEADER_ITEMS}
    header["scientific_environment"] = {k: v for k, v in (dig(doc, ("header", "scientific_environment")) or {}).items()
                                        if k not in VARIANT_NAMES}
    keys = {}
    for r in doc.get("records", []):
        rv = r.get("referee_vnext") or {}
        keys["%s,%s" % (r.get("env"), r.get("ep"))] = {
            "scenario_hashes": r.get("scenario_hashes"),
            "d7_key": dig(r, ("dynamic_hazards", "payload", "assignment", "key")),
            "referee": {k: rv.get(k) for k in REFEREE_ITEMS}}
    return {"header": header, "keys": keys}


def reference_diffs(ref_a, ref_b, limit=6):
    """[differences] between two reference_of() results ([] = the same scenarios)."""
    bad = ["header %s: %s != %s" % (k, json.dumps(ref_a["header"].get(k))[:80], json.dumps(ref_b["header"].get(k))[:80])
           for k in sorted(set(ref_a["header"]) | set(ref_b["header"]))
           if ref_a["header"].get(k) != ref_b["header"].get(k)]
    ka, kb = set(ref_a["keys"]), set(ref_b["keys"])
    if ka != kb:
        bad.append("keys differ: %d vs %d (only left %s, only right %s)" % (len(ka), len(kb), sorted(ka - kb)[:3],
                                                                          sorted(kb - ka)[:3]))
    per = {}
    for key in sorted(ka & kb):
        a, b = ref_a["keys"][key], ref_b["keys"][key]
        if not a.get("scenario_hashes"):
            per.setdefault("no scenario hashes", []).append(key)
        for part in ("scenario_hashes", "d7_key", "referee"):
            if a.get(part) != b.get(part):
                if isinstance(a.get(part), dict) and isinstance(b.get(part), dict):
                    for item in sorted(set(a[part]) | set(b[part])):
                        if a[part].get(item) != b[part].get(item):
                            per.setdefault("%s.%s" % (part, item), []).append(key)
                else:
                    per.setdefault(part, []).append(key)
    bad += ["%s differs on %d keys (first %s)" % (k, len(v), v[:3]) for k, v in sorted(per.items())]
    return bad[:limit] if limit else bad


def platform_problems(reference):
    """[] when the reference has no platform block, or when the block (d01dock_platform.py) only names berth /
    spawn_pose (any cell) and waves (WAVE_CELLS), each entry is a pair of two different SHA-256, and the reference's own
    cells hold exactly the 'here' hash of every entry."""
    block = reference.get("platform")
    if block is None:
        return []
    if not isinstance(block, dict) or block.get("schema") != PLATFORM_SCHEMA or not isinstance(block.get("cells"), dict):
        return ["platform block malformed"]
    bad = []
    if set(block["cells"]) != set(reference["cells"]):
        bad.append("platform cells are not the reference's")
    hexa = re.compile("[0-9a-f]{64}")
    for name, keys in block["cells"].items():
        allowed = {"berth", "spawn_pose"} | ({"waves"} if name in WAVE_CELLS else set())
        own = (reference["cells"].get(name) or {}).get("keys") or {}
        for key, item in keys.items():
            for primitive, pair in item.items():
                where = "platform %s %s %s" % (name, key, primitive)
                if primitive not in allowed:
                    bad.append(where + ": not an allowed primitive")
                elif not isinstance(pair, dict) or set(pair) != {"d01", "here"} \
                        or not all(isinstance(v, str) and hexa.fullmatch(v) for v in pair.values()) \
                        or pair["d01"] == pair["here"]:
                    bad.append(where + ": not a pair of two different SHA-256")
                elif ((own.get(key) or {}).get("scenario_hashes") or {}).get(primitive) != pair["here"]:
                    bad.append(where + ": the reference does not hold the platform hash")
    return bad


def on_platform(reference, name, ref):
    """(reference_of() of a D01 certificate with the platform table's hashes, problems): what a PPO certificate of this
    platform must equal. Every table entry must replace exactly the D01 hash; no table -> ref unchanged."""
    keys = (((reference or {}).get("platform") or {}).get("cells") or {}).get(name) or {}
    if not keys:
        return ref, []
    out, bad = json.loads(json.dumps(ref)), []
    for key, item in keys.items():
        hashes = (out["keys"].get(key) or {}).get("scenario_hashes") or {}
        for primitive, pair in item.items():
            if hashes.get(primitive) != pair["d01"]:
                bad.append("platform table %s %s: not this D01 certificate's hash" % (key, primitive))
            else:
                hashes[primitive] = pair["here"]
    return out, bad


def accept_cell(tree, plan, cell, cert_path, seed=None, ledger_sha256=None, require_ledger=True):
    """[reasons] why the certificate is not a valid finished certificate of this cell ([] = valid).
    final_test (GPT review r2): the admission ledger SHA-256 run_cell wrote into the certificate's cell configuration
    (admission.ledger.sha256) must be ledger_sha256 = THIS queue's freshly re-verified ledger; without it the
    certificate is refused (require_ledger=False only for progress tables)."""
    cert_path = Path(cert_path)
    if not cert_path.is_file():
        return ["no certificate %s" % cert_path.name]
    try:
        doc = read_json(cert_path)
    except (OSError, ValueError) as exc:
        return ["certificate unreadable (%s)" % type(exc).__name__]
    Q = queue_lx(tree)
    cfg = queue_cfg(plan)
    qcell = {"task": plan["task"], "vessel": plan["vessel"], "role": "plain", "variant": None}
    want_seed = plan["seed"]["eval_seed"] if seed is None else seed
    bad = list(Q.cert_acceptance(doc, qcell, cfg, want_seed))
    bad += ["traces: %s" % r for r in Q.trace_index_errors(Path(stem(cert_path) + ".traces") / "index.json", cfg)]
    h = doc.get("header") if isinstance(doc, dict) else None
    h = h if isinstance(h, dict) else {}
    if (h.get("controller") or {}).get("name") != "learned":
        bad.append("header.controller.name %r != 'learned'" % ((h.get("controller") or {}).get("name"),))
    sha = (h.get("checkpoint") or {}).get("sha256")
    if sha != plan["checkpoint_sha256"]:
        bad.append("header.checkpoint.sha256 %s != plan %s" % (sha, plan["checkpoint_sha256"]))
    config = ((h.get("cell_config") or {}).get("configuration") or {})
    admission = config.get("admission") or {}
    if config.get("training_seed") != plan["training_seed"]:
        bad.append("cell configuration training_seed %r != %r" % (config.get("training_seed"), plan["training_seed"]))
    if plan["seed"]["run_purpose"] == "final_test" and (admission.get("status"), admission.get("flag")) != \
            ("admitted", "pass"):
        bad.append("cell configuration admission %r flag %r (final_test needs 'admitted' with flag 'pass')"
                   % (admission.get("status"), admission.get("flag")))
    if plan["seed"]["run_purpose"] == "final_test" and require_ledger:
        got = (admission.get("ledger") or {}).get("sha256")
        if ledger_sha256 is None:
            bad.append("no verified queue ledger to bind the certificate to (admission ledger %s)" % got)
        elif got != ledger_sha256:
            bad.append("admission ledger sha256 %s is not this queue's verified ledger %s" % (got, ledger_sha256))
    suite = list((config.get("journal") or {}).get("suite") or [])
    if suite != list(cell.get("tokens") or []):
        bad.append("cell configuration suite %r != cell tokens %r" % (suite, cell.get("tokens")))
    M = policy_module(tree)
    try:
        M.check_certificate(doc, cert_path, expected_io(tree, plan), plan["checkpoint_sha256"])
    except (M.A11EvalError, OSError, ValueError) as exc:
        bad.append("A11: %s" % exc)
    return bad


def _num(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def cert_counts(doc, sidecar=None, vessel="blueboat"):
    """Per-cell counts from the certificate alone (the D01 aggregate_totals.py fallback rule, checked there against
    failmode on 11 776 episodes: on time / late / danger = a non-timeout, non-success termination inside the extreme
    time / timeout not split into safe failure and abnormal manoeuvre) + termination counts (collision, timeout) +
    long astern from the A11 sidecar (per-episode longest_astern_s > the vessel's limit; the A11 env's own rule,
    NOT failmode's: use the judge with failmode for the D01-comparable number)."""
    out = {"n": 0, "not_applicable": 0, "on_time": 0, "late": 0, "timeout_unsplit": 0, "dangerous_terminal": 0,
           "success": 0, "collisions": 0, "timeouts": 0, "terminations": {},
           "registry_success": sum(1 for r in doc.get("records", []) if r.get("success") is True)}
    for r in doc.get("records", []):
        rv = r.get("referee_vnext") or {}
        if (rv.get("not_applicable") or {}).get("applicable") is False:
            out["not_applicable"] += 1
            continue
        out["n"] += 1
        reason = r.get("termination_reason")
        out["terminations"][str(reason)] = out["terminations"].get(str(reason), 0) + 1
        if reason == "collision":
            out["collisions"] += 1
        if reason == "timeout":
            out["timeouts"] += 1
        if rv.get("success_vnext") is True:
            out["success"] += 1
        if rv.get("on_time"):
            out["on_time"] += 1
        elif rv.get("late"):
            out["late"] += 1
        elif reason not in ("timeout", "success") and \
                (_num(r.get("episode_elapsed_s")) or 0.0) <= (_num(rv.get("extreme_time_s")) or 1e9) + 1e-6:
            out["dangerous_terminal"] += 1
        else:
            out["timeout_unsplit"] += 1
    out["success_check"] = out["success"] == out["on_time"] + out["late"]
    out["long_astern_a11"] = None
    if sidecar is not None:
        limit = LONG_ASTERN_S.get(vessel, 3.0)
        count, seen = 0, 0
        keys = {(r.get("env"), r.get("ep")) for r in doc.get("records", [])}
        for hook in sidecar.get("hooks") or []:
            for env, rows in (hook.get("episodes_by_env") or {}).items():
                for ep, row in enumerate(rows or []):
                    if (int(env), ep) not in keys:
                        continue
                    seen += 1
                    value = _num((row or {}).get("longest_astern_s"))
                    if value is not None and value > limit:
                        count += 1
        out["long_astern_a11"] = count if seen == len(keys) else None
        out["long_astern_a11_episodes_seen"] = seen
    return out
