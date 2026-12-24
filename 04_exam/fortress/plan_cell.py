"""The code tree's OWN planning and gate rules for one fortress cell. CPU, no simulator, writes only what is named.
(= plan_cell.py of the harbour exam, for one checkpoint: reach 43 drives all three segments, so the certificate names the policy that drives.)

python -B plan_cell.py REQUEST.json          started by run_fortress_formal.py with the environment the evaluator will get; one line comes back
  {"mode": "plan", "tree", "args": [...]}    run_cell.resolve_cell on run_cell.py's own arguments (seed registry, gate ledger, SA rule,
                                             cell configuration). Prints PLAN {command, cell_config_path, cell_config_text, sha256}
  {"mode": "ledger", "tree", "certificate", "training_record", "seed", "checkpoint_sha256", "out"}
                                             the gate ledger, built with seed_registry.py's functions only"""
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
NOTE = ("gate of reach policy 43 in the joined fortress run, kind B (given route, lead point 2.5 m ahead, static pillars masked, handover by the "
        "estimated place); the policy was never trained for the fortress. The run was made by formal_run.py, not by run_cell's own command")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def plan(q):
    import run_cell
    r = run_cell.resolve_cell(run_cell.parser_for_cell().parse_args(q["args"]))
    if Path(r["command"][1]).resolve() != Path(q["tree"]).resolve() / "scripts" / "eval_v6_frozen.py" or r["command"][2] != "--task":
        raise SystemExit("REFUSE run_cell planned %s" % r["command"][1:3])
    print("PLAN " + json.dumps({"command": r["command"], "cell_config_path": r["cell_config_path"],
                                "cell_config_text": r["cell_config_bytes"].decode("ascii"), "sha256": r["cell_config_sha256"]}))


def ledger(q):
    import seed_registry as seeds
    registry = seeds.load_registry()
    cert, record_path = Path(q["certificate"]), Path(q["training_record"])
    doc, record = (json.loads(p.read_text(encoding="utf-8")) for p in (cert, record_path))
    task_id, policy = doc["header"]["task_id"], q["checkpoint_sha256"]
    if record.get("training_seed") != q["seed"] or policy not in {c.get("sha256") for c in record.get("checkpoints") or []}:
        raise SystemExit("REFUSE the training record is not that of this checkpoint")
    rec = seeds.gate_record_from_certificate(
        doc, registry=registry, task_id=task_id, vessel="blueboat", training_seed=q["seed"], training_status=record["status"],
        budget_timesteps=record["budget_timesteps"], completed_timesteps=record["completed_timesteps"], checkpoint_sha256=policy,
        checkpoint_path=doc["header"]["checkpoint"]["path"], certificate_path=str(cert), certificate_sha256=sha(cert), note=NOTE,
        ledger_version=2, training_record_sha256=sha(record_path), mixture_sha256=(record.get("mixture") or {}).get("mixture_sha256"),
        arm=record.get("arm", "mixture"))
    out = seeds.empty_ledger(registry, 2)
    out["records"].append(rec)
    seeds.validate_ledger(out, registry)
    given = [(d["training_seed"], d["checkpoint_sha256"], d["flag"]) for d in seeds.delivery(out, registry, task_id, "blueboat")["delivered"]]
    with open(q["out"], "x", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(out, indent=1, sort_keys=True, allow_nan=False) + "\n")
    evidence = rec["gate_certificate"]
    print("LEDGER " + json.dumps({"successes": evidence["successes"], "episodes": evidence["episodes"], "verdict": rec["verdict"],
                                  "needed": seeds.gate_min_successes(registry["competence_gate"]), "delivered": given,
                                  "ledger_sha256": sha(q["out"])}))


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(request["tree"]) / "scripts"))
    {"plan": plan, "ledger": ledger}[request["mode"]](request)
