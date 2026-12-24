"""python -B finish_ring42.py [--source RUN_DIR]   One command, on the exam machine, inside the unpacked pack: copy the training folder,
check it, write exception_ledger.json from what is really there, write MANIFEST.txt, then run the exam's own check. No GPU, no simulator.
Never overwrites and never touches the source folder. A refusal = stop and report."""
import hashlib, json, shutil, subprocess, sys
from pathlib import Path
sys.dont_write_bytecode = True
B = Path(__file__).resolve().parent; I = B / "incoming"
M = json.loads((I / "models.json").read_text(encoding="ascii"))["models"]["RIB42M2"]
SRC = Path(sys.argv[sys.argv.index("--source") + 1]) if "--source" in sys.argv else Path(r"C:\usvb\ring42_x1\s42\runs\RIB-BB-42M2x1")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(ok, t):
    if not ok: sys.exit("REFUSE " + t)
need(not (B / "MANIFEST.txt").exists() and not (B / "exception_ledger.json").exists() and not (B / "runs" / M["run"]).exists(), "already finished once")
for x in (B / "MANIFEST_BASE.txt").read_text(encoding="ascii").splitlines():
    h, r = x.split("  ", 1); need((B / r).is_file() and sha(B / r) == h, "pack file " + r)
ck = M["checkpoint"]
need((SRC / ck).is_file() and sha(SRC / ck) == M["checkpoint_sha256"], "checkpoint missing or sha differs: %s" % (SRC / ck))
need((SRC / "preflight.json").is_file(), "no preflight.json in %s" % SRC)
pre, plan = json.loads((SRC / "preflight.json").read_text(encoding="utf-8")), json.loads((I / "expected_plan_x1.json").read_text(encoding="utf-8"))
diff = [k for k in ("a11", "mixture", "mixture_mode", "task", "vessel", "vehicle", "training_seed", "code_tree_sha256", "budget_timesteps", "journal_id", "carrier") if pre.get(k) != plan.get(k)]
need(not diff, "preflight.json differs from the plan x1 was started on: %s" % diff)
need(pre["init_checkpoint"].get("sha256") == plan["init_checkpoint"].get("sha256"), "x1 did not start from the first segment's checkpoint")
rec_f = SRC / "training_record.json"; rec = {"present": False, "sha256": None, "status": None, "note": "no training_record.json: the trainer writes it only when a training ends by itself"}
if rec_f.is_file():
    d = json.loads(rec_f.read_text(encoding="utf-8")); rec = {"present": True, "sha256": sha(rec_f), "status": d.get("status"), "note": "found on the machine, not edited"}
    need(d.get("status") != "completed", "training_record.json says completed, but x1 was stopped at 8000: report")
    need(d.get("preflight_sha256") == sha(SRC / "preflight.json") and M["checkpoint_sha256"] in [c.get("sha256") for c in d.get("checkpoints") or []], "training_record.json does not name this preflight / checkpoint: report")
shutil.copytree(SRC, B / "runs" / M["run"], ignore=lambda p, f: [x for x in f if x.startswith(("agent_", "best_agent", "events.")) and x not in (Path(ck).name, "agent_0.pt")])
steps = sorted(int(p.stem[6:]) for p in (SRC / ck).parent.glob("agent_*.pt"))
X = {"schema": "usvbench.exam_exception/1", "sheet": "RUN20261223-R42", "status": "owner_exception", "flag": "gate_not_run_by_decision",
     "decided_by": "USVBench controller (zongguan), 2026-12-22, before the exam",
     "task_id": "Isaac-USV-HazardRing-BlueBoat-Journal-Direct-v1", "vessel": "blueboat", "training_seed": 42, "eval_seed": 41041, "seed_block": "final-01",
     "episodes": 64, "num_envs": 64, "level": 0, "checkpoint_sha256": M["checkpoint_sha256"],
     "exceptions": [{"what": "the training did not reach its planned steps", "why": "it was stopped early at 8000 steps (rule 6 of the supplement RUN20261216-03X1: no episode on time in the 8000-step look)"},
                    {"what": "the competence gate (seed 11001, 128 episodes) was not run", "why": "the result is reported as it is, good or bad"}],
     "result_rule": "decided before the exam; one exam only; the result is used whatever it is; no other checkpoint, no second exam",
     "training": {"declared_steps": 8000, "completed_steps": 8000, "originally_planned_steps": 16000, "first_segment_steps": 32000, "cumulative_steps": 40000, "status": "stopped_early",
                  "last_checkpoint_step_on_disk": steps[-1]},
     "training_record": rec, "preflight_sha256": sha(SRC / "preflight.json"), "gate": {"run": False, "seed": 11001, "successes": None}}
with open(B / "exception_ledger.json", "x", encoding="ascii", newline="\n") as f: f.write(json.dumps(X, indent=1, sort_keys=True) + "\n")
L = [p for p in sorted(B.rglob("*")) if p.is_file() and p.relative_to(B).parts[0] != "tree" and p.name not in ("progress.txt",)]
with open(B / "MANIFEST.txt", "x", encoding="ascii", newline="\n") as f: f.write("".join("%s  %s\n" % (sha(p), p.relative_to(B).as_posix()) for p in L))
print("training record:", rec["present"], rec["status"], "| last checkpoint on disk", steps[-1])
rc = subprocess.call([sys.executable, "-B", str(B / "exam_ring42.py"), "--check"])
print("CHECK rc", rc); print("MANIFEST sha256", sha(B / "MANIFEST.txt")); print("SIGNED.txt must read: RUN20261223-R42 SIGNED " + sha(B / "MANIFEST.txt"))
sys.exit(rc)