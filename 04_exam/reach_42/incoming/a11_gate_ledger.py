"""Gate ledger for ONE A11 PPO run (here D02-DK-BB-42r6L, seed 42), built only with the tree's own seed_registry.py
functions, the route of tools_31_ppostress/make_ps31_ledger.py (ps31) and g52_orchestrator: empty_ledger(registry, 2)
+ gate_record_from_certificate(gate certificate, ledger_version=2, training_record_sha256, mixture_sha256, arm) +
validate_ledger + delivery. Nothing is hand-written: the verdict is recomputed from the registry's frozen competence
gate (block selection-gate-01, seed 11001, 128 episodes on 64 envs, >= 26 legacy successes) and delivery() applies the
registry's selection mode (fixed_first_n: candidates 42 / 43 / 44, each delivered with its own flag once it has a
final gate verdict). With one record the ledger therefore delivers (admits) seed 42 ONLY, flag pass or below_gate,
with exactly the gate certificate's checkpoint SHA-256; run_cell then admits only that (seed, checkpoint) pair.

The gate certificate must be a run_cell-planned selection cell of THIS checkpoint (gate_record_from_certificate
refuses anything else: purpose selection, the cell configuration's training seed, nominal condition) evaluated through
the A11 launcher (a11_eval_policy_io.check_certificate: stamp + sidecar closed without problems + checkpoint SHA-256,
with the IO the training run's preflight implies, expected_for_run). run_d01dock_a11.py 'gate' produces it.

  build  --tree T --gate-certificate C --training-run RUN --task journal:docking --vessel blueboat --training-seed 42
         --expect-checkpoint-sha256 S --out LEDGER [--seed-registry R]      (LEDGER never overwritten)
  check  --tree T --ledger LEDGER --task journal:docking --vessel blueboat --training-seed 42
         --expect-checkpoint-sha256 S [--seed-registry R]
  verify --tree T --ledger LEDGER --gate-certificate C --training-run RUN --training-seed 42
         --expect-checkpoint-sha256 S --gate-pool-sha256 P      (verify_gate: the evidence recomputed)
Each prints one line (LEDGER-OK / LEDGER-ADMITS-ONLY / GATE-PASS / GATE-BELOW ... or REFUSE ...); exit 0, 2 (refused)
or 3 (verify: below the gate; owner rule 12-06: stop and report, the condition cells are never run).
NOTE: the registry rule itself is untouched (fixed_first_n still DELIVERS a below-gate seed, flag below_gate); the
hard stop lives in this tool's verify mode, run_d01dock_a11.py (gate / pilot / run / every resume) and
d01dock_common.accept_cell (admission flag 'pass' required).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d01dock_common as C  # noqa: E402


class LedgerError(ValueError):
    pass


def need(ok, msg):
    if not ok:
        raise LedgerError(msg)


def modules(tree):
    scripts = str((Path(tree) / "scripts").resolve())
    if scripts not in sys.path:                     # gate_record_from_certificate imports analysis_input / cert_v3
        sys.path.insert(0, scripts)
    seeds = C.tree_module(tree, "scripts/seed_registry.py", "seed_registry")
    return seeds, C.policy_module(tree)


def task_id_of(tree, task, vessel):
    """The vessel's journal gym id of 'journal:<task>' (eval_protocol.resolve_journal_task, statically)."""
    modules(tree)
    protocol = C.tree_module(tree, "scripts/eval_protocol.py", "eval_protocol")
    info = protocol.resolve_journal_task(task, vessel, root=Path(tree) / "tasks")
    need(info is not None, "task %s is not a journal task" % task)
    return info["task_id"]


def admits_only(ledger, registry, seeds, task_id, vessel, training_seed, checkpoint_sha256):
    """delivery() of the ledger must deliver exactly [(training_seed, checkpoint_sha256)] for (task_id, vessel), and
    the ledger must hold no record of any other (task, vessel, seed). Returns the delivery result."""
    seeds.validate_ledger(ledger, registry)
    others = [(r["task_id"], r["vessel"], r["training_seed"]) for r in ledger["records"]
              if (r["task_id"], r["vessel"], r["training_seed"]) != (task_id, vessel, training_seed)]
    need(not others, "the ledger holds records of other (task, vessel, seed): %s" % others[:4])
    result = seeds.delivery(ledger, registry, task_id, vessel)
    got = [(d["training_seed"], d["checkpoint_sha256"]) for d in result["delivered"]]
    need(got == [(training_seed, checkpoint_sha256)],
         "the ledger delivers %s, want exactly [(%d, %s)] (mode %s, status %s)"
         % (got, training_seed, checkpoint_sha256, result["mode"], result["status"]))
    return result


def build(tree, gate_certificate, training_run, task, vessel, training_seed, expect_sha, registry_path=None,
          note=None):
    seeds, M = modules(tree)
    registry = seeds.load_registry(registry_path)
    cert = Path(gate_certificate).resolve()
    run = Path(training_run).resolve()
    doc = C.read_json(cert)
    h = doc["header"]
    task_id = task_id_of(tree, task, vessel)
    need(h.get("task_id") == task_id, "gate certificate task %r != %r" % (h.get("task_id"), task_id))
    need((h.get("checkpoint") or {}).get("sha256") == expect_sha,
         "gate certificate checkpoint %s != expected %s" % ((h.get("checkpoint") or {}).get("sha256"), expect_sha))
    record_path = run / "training_record.json"
    record = C.read_json(record_path)
    need(record.get("status") == "completed", "training record status %r" % record.get("status"))
    need(record.get("training_seed") == training_seed, "training record seed %r != %r"
         % (record.get("training_seed"), training_seed))
    shas = {str(c.get("sha256")).lower() for c in record.get("checkpoints") or []}
    need(expect_sha in shas, "checkpoint %s is not one of the training record's checkpoints" % expect_sha)
    io = M.expected_for_run(run, record)
    need(io is not None, "training run %s has no A11 block in its preflight (not an A11 run)" % run)
    a11 = M.check_certificate(doc, cert, io, expect_sha)
    rec = seeds.gate_record_from_certificate(
        doc, registry=registry, task_id=task_id, vessel=vessel, training_seed=training_seed,
        training_status=record["status"], budget_timesteps=record["budget_timesteps"],
        completed_timesteps=record["completed_timesteps"], checkpoint_sha256=expect_sha,
        checkpoint_path=h["checkpoint"]["path"], certificate_path=str(cert), certificate_sha256=C.sha256_file(cert),
        note=note or ("A11 gate of %s (selection-gate-01 through scripts/a11_eval_launch.py; sidecar %s)"
                      % (run.name, Path(a11["sidecar"]).name)),
        ledger_version=2, training_record_sha256=C.sha256_file(record_path),
        mixture_sha256=(record.get("mixture") or {}).get("mixture_sha256"), arm=record.get("arm", "mixture"))
    ledger = seeds.empty_ledger(registry, 2)
    ledger["records"].append(rec)
    result = admits_only(ledger, registry, seeds, task_id, vessel, training_seed, expect_sha)
    return ledger, rec, result


def verify_gate(tree, ledger_path, cert_path, training_run, task, vessel, training_seed, expect_sha, gate_pool_sha256,
                registry_path=None, relocated=False):
    """GPT review r1 (owner rule: below the gate -> stop, never run the cells): the gate evidence of THIS queue,
    recomputed. The ledger must admit only (seed, checkpoint) and name exactly this certificate (path + SHA-256: a
    stale or foreign ledger is refused); the certificate must be the registry's gate grid (selection-gate-01's block /
    seed, episodes x envs, complete, every (env, ep) key once), of the expected checkpoint, on the pinned gate pool,
    planned for this training seed; the training record must be the ledger's (SHA-256), completed, holding the
    checkpoint. successes = records[].success is True (seed_registry.gate_record_from_certificate); the verdict is
    recomputed (gate_verdict on a record rebuilt from the certificate) and must equal the ledger's.
    Returns {successes, needed, episodes, verdict, reason, flag, vnext_successes, certificate_sha256, ledger_sha256};
    the caller decides (pass = verdict 'pass' and flag 'pass')."""
    seeds, _ = modules(tree)
    registry = seeds.load_registry(registry_path)
    gate = registry["competence_gate"]
    cert, ledger_path, run = Path(cert_path), Path(ledger_path), Path(training_run)
    need(cert.is_file(), "gate certificate missing: %s" % cert)
    need(ledger_path.is_file(), "gate ledger missing: %s" % ledger_path)
    ledger = seeds.read_json(ledger_path)
    task_id = task_id_of(tree, task, vessel)
    result = admits_only(ledger, registry, seeds, task_id, vessel, training_seed, expect_sha)
    rec = ledger["records"][0]
    evidence = rec.get("gate_certificate") or {}
    cert_sha = C.sha256_file(cert)
    need(evidence.get("sha256") == cert_sha, "stale or foreign ledger: it names gate certificate sha256 %s, this "
         "queue's gate certificate is %s" % (evidence.get("sha256"), cert_sha))
    try:
        if relocated:                       # judge on the PC: the queue was pulled; the name + SHA-256 must match
            same = Path(str(evidence.get("path") or "").replace("\\", "/")).name == cert.name
        else:
            same = Path(evidence.get("path") or "").resolve() == cert.resolve()
    except (OSError, ValueError):
        same = False
    need(same, "stale or foreign ledger: it names %s, not this queue's %s" % (evidence.get("path"), cert))
    doc = C.read_json(cert)
    h = doc.get("header") or {}
    stamp = seeds.resolve_seed_block(gate["seed_block"], gate["seed_namespace"], "selection", registry)
    reg = h.get("seed_namespace") or {}
    need((reg.get("namespace"), reg.get("block_id"), reg.get("purpose"), reg.get("seed"), h.get("eval_seed")) ==
         (gate["seed_namespace"], gate["seed_block"], "selection", stamp["seed"], stamp["seed"]),
         "gate certificate seed registration %r / eval seed %r is not the gate block %s (seed %d)"
         % (reg, h.get("eval_seed"), gate["seed_block"], stamp["seed"]))
    need(h.get("episodes_requested") == gate["episodes"] and h.get("num_envs") == gate["num_envs"]
         and h.get("complete") is True and doc.get("complete") is True,
         "gate certificate grid %r x %r complete %r, the gate needs %d on %d, complete"
         % (h.get("episodes_requested"), h.get("num_envs"), h.get("complete"), gate["episodes"], gate["num_envs"]))
    keys = [(r.get("env"), r.get("ep")) for r in doc.get("records", [])]
    want = {(e, k) for e in range(gate["num_envs"]) for k in range(gate["episodes"] // gate["num_envs"])}
    need(len(keys) == len(set(keys)) == gate["episodes"] and set(keys) == want,
         "gate certificate keys: %d records, %d distinct, want env 0..%d x episode 0..%d"
         % (len(keys), len(set(keys)), gate["num_envs"] - 1, gate["episodes"] // gate["num_envs"] - 1))
    need((h.get("checkpoint") or {}).get("sha256") == expect_sha, "gate certificate checkpoint %s != %s"
         % ((h.get("checkpoint") or {}).get("sha256"), expect_sha))
    pool = C.dig(h, ("dynamic_hazards_header", "docking_pool", "file_sha256"))
    need(pool == gate_pool_sha256, "gate certificate pool file %s != the pinned gate pool %s" % (pool, gate_pool_sha256))
    planned = C.dig(h, ("cell_config", "configuration")) or {}
    need(planned.get("training_seed") == training_seed, "gate certificate planned for seed %r" % planned.get("training_seed"))
    record_path = run / "training_record.json"
    need(record_path.is_file(), "training record missing: %s" % record_path)
    need(C.sha256_file(record_path) == rec.get("training_record_sha256"),
         "the training record is not the ledger's (sha256 %s != %s)" % (C.sha256_file(record_path),
                                                                      rec.get("training_record_sha256")))
    record = C.read_json(record_path)
    need(record.get("status") == "completed" and record.get("training_seed") == training_seed and
         expect_sha in {str(c.get("sha256")).lower() for c in record.get("checkpoints") or []},
         "training record status / seed / checkpoint")
    successes = sum(1 for r in doc["records"] if r.get("success") is True)
    need(successes == evidence.get("successes"), "the ledger records %r successes, the certificate has %d"
         % (evidence.get("successes"), successes))
    rebuilt = seeds.gate_record_from_certificate(
        doc, registry=registry, task_id=task_id, vessel=vessel, training_seed=training_seed,
        training_status=record["status"], budget_timesteps=record["budget_timesteps"],
        completed_timesteps=record["completed_timesteps"], checkpoint_sha256=expect_sha,
        certificate_path=str(cert), certificate_sha256=cert_sha)
    verdict, reason = seeds.gate_verdict(gate, rec)
    need(rebuilt["verdict"] == verdict == rec["verdict"], "gate verdict: ledger %r, recomputed %r / %r"
         % (rec["verdict"], verdict, rebuilt["verdict"]))
    vnext = sum(1 for r in doc["records"] if (r.get("referee_vnext") or {}).get("success_vnext") is True)
    return {"successes": successes, "needed": seeds.gate_min_successes(gate), "episodes": gate["episodes"],
            "verdict": verdict, "reason": reason, "flag": result["delivered"][0]["flag"], "vnext_successes": vnext,
            "certificate_sha256": cert_sha, "ledger_sha256": C.sha256_file(ledger_path)}


def gate_line(ev):
    """The one progress line: the REGISTRY success count first (records[].success, the gate's statistic)."""
    return ("registry successes %d/%d (gate needs >= %d), v-next successes %d/%d (not the gate statistic), verdict %s, "
            "flag %s" % (ev["successes"], ev["episodes"], ev["needed"], ev["vnext_successes"], ev["episodes"],
                         ev["verdict"], ev["flag"]))


def check(tree, ledger_path, task, vessel, training_seed, expect_sha, registry_path=None):
    seeds, _ = modules(tree)
    registry = seeds.load_registry(registry_path)
    ledger = seeds.read_json(ledger_path)
    task_id = task_id_of(tree, task, vessel)
    return admits_only(ledger, registry, seeds, task_id, vessel, training_seed, expect_sha)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("build", "check", "verify"))
    ap.add_argument("--gate-pool-sha256", default=None)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--task", default="journal:docking")
    ap.add_argument("--vessel", default="blueboat", choices=("blueboat", "wamv"))
    ap.add_argument("--training-seed", type=int, required=True)
    ap.add_argument("--expect-checkpoint-sha256", required=True)
    ap.add_argument("--seed-registry", default=None)
    ap.add_argument("--gate-certificate")
    ap.add_argument("--training-run")
    ap.add_argument("--out")
    ap.add_argument("--ledger")
    a = ap.parse_args(argv)
    sha = a.expect_checkpoint_sha256.lower()
    try:
        if a.mode == "build":
            need(a.gate_certificate and a.training_run and a.out, "build needs --gate-certificate, --training-run, --out")
            out = Path(a.out)
            need(not out.exists(), "refusing to overwrite %s" % out)
            ledger, rec, result = build(a.tree, a.gate_certificate, a.training_run, a.task, a.vessel,
                                        a.training_seed, sha, a.seed_registry)
            text = json.dumps(ledger, indent=1, sort_keys=True, allow_nan=False) + "\n"
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("x", encoding="ascii", newline="\n") as stream:
                stream.write(text)
            print("LEDGER-OK %s sha256 %s: seed %d verdict %s (%s), delivered flag %s, mode %s status %s"
                  % (out, C.sha256_file(out), a.training_seed, rec["verdict"], rec["reason"],
                     result["delivered"][0]["flag"], result["mode"], result["status"]))
        elif a.mode == "verify":
            need(a.ledger and a.gate_certificate and a.training_run and a.gate_pool_sha256,
                 "verify needs --ledger, --gate-certificate, --training-run, --gate-pool-sha256")
            ev = verify_gate(a.tree, a.ledger, a.gate_certificate, a.training_run, a.task, a.vessel,
                             a.training_seed, sha, a.gate_pool_sha256, a.seed_registry)
            if ev["verdict"] != "pass" or ev["flag"] != "pass":
                print("GATE-BELOW %s: STOP, the condition cells are not run" % gate_line(ev))
                return 3
            print("GATE-PASS %s" % gate_line(ev))
        else:
            need(a.ledger, "check needs --ledger")
            result = check(a.tree, a.ledger, a.task, a.vessel, a.training_seed, sha, a.seed_registry)
            print("LEDGER-ADMITS-ONLY seed %d checkpoint %s flag %s (mode %s, status %s) ledger sha256 %s"
                  % (a.training_seed, sha, result["delivered"][0]["flag"], result["mode"], result["status"],
                     C.sha256_file(a.ledger)))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print("REFUSE %s: %s" % (type(exc).__name__, exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
