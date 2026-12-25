"""Where the frozen policies, their training records and their exam certificates are on this machine (best effort; every
entry says what was matched how).  A missing file is a STUB for the checks, never a guess: the exam checkpoint is only
accepted when its sha256 equals the one the certificate's sidecar (`*.a11_eval.json`) names.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import config as C
from . import policy_io as P

R = C.ROOT / "chains"


def _entry(run, task, seed, step, sha):
    d = R / run
    return dict(ppo_fix=d / "ppo_fix.json", training_record=d / "training_record.json", timestep=step,
                checkpoint=d / ("skrl/ppo_%s_blueboat_s%d_mixture/checkpoints/agent_%d.pt" % (task, seed, step)),
                expected_sha256=sha, expected_sha256_source=d / "training_record.json", exam_certs=None, exam_sidecar=None)


# (task, seed) -> the checkpoint of the formal harbour exam (controller, 2026-12-23): two chains, one training seed each.
# This pack (chain 43OLD, 2026-12-25): docking 43 is the OLD one (D02-DK-BB-43V2Cx3, 10800); the new one (DK43S) is not registered here.
REGISTRY = {
    ("reach", 43): _entry("RE-BB-43M2", "reach", 43, 32000, "761066a9559ca1f75cdcbdb4ad89d17ffefb7a21eb219265f2130c918559f145"),
    ("scatter", 43): _entry("SC-BB-43M2", "scatter", 43, 25600, "b313241aea5fc0a678a2d3c90e324819cce0e4a5b190f28efbc56ca350a8b603"),
    ("docking", 43): _entry("D02-DK-BB-43V2Cx3", "docking", 43, 10800, "16014efb98dde355ecfb8e0653fb35cc0efbfdd566de9393562d21a37e49a337"),
    ("reach", 42): _entry("RE-BB-42M2", "reach", 42, 32000, "d1880a15074208b234280ed0573df9464faa8b23a2754a03f02fcf09e4d9d14d"),
    ("scatter", 42): _entry("SC-BB-42M2", "scatter", 42, 32000, "b82ce5a63f7ac9c9c32d0a8c6677976e7324592267cb24d536a72805fffd3717"),
    ("docking", 42): _entry("D02-DK-BB-42V2Cx1", "docking", 42, 9600, "0b29259854630552911b79d2aeb127a024d27181af265d4b25a3071970b1be6e"),
}
CHAIN_SEEDS, SEGMENTS = (43, 42), ("reach", "scatter", "docking")


class ChainRefused(ValueError):
    """The three policies of a chain, their training records and their ppo_fix.json do not belong together."""


def check_chain(seed):
    """{task: facts} of the chain of one training seed.  Every checkpoint must have its registered sha256, its training record
    (completed, this task, blueboat, THIS seed) must list it at the registered step, and the ppo_fix.json beside the record must
    be the one the record names by digest (check 4 compares the policy's inputs with it).  Anything else: ChainRefused."""
    if seed is None or int(seed) not in CHAIN_SEEDS:
        raise ChainRefused("chain %r: only %s, one training seed for all three segments" % (seed, CHAIN_SEEDS))
    seed, out = int(seed), {}
    for task in SEGMENTS:
        e = REGISTRY[(task, seed)]
        ck, rec_path, fix, want = e["checkpoint"], e["training_record"], e["ppo_fix"], e["expected_sha256"]
        for p in (ck, rec_path, fix):
            if not p.is_file():
                raise ChainRefused("no file %s" % p)
        if P.sha256_file(ck) != want:
            raise ChainRefused("checkpoint %s is not %s" % (ck, want))
        try:
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            facts = {k: rec.get(k) for k in ("status", "task", "vessel", "training_seed")}
            listed = [(c.get("timestep"), str(c.get("sha256")).lower()) for c in rec.get("checkpoints") or []]
            fix_sha = str((rec.get("log_digests") or {}).get("ppo_fix.json")).lower()
        except (ValueError, AttributeError) as exc:
            raise ChainRefused("training record %s is not readable: %s" % (rec_path, exc)) from None
        if facts != {"status": "completed", "task": task, "vessel": "blueboat", "training_seed": seed}:
            raise ChainRefused("training record %s is not a finished small-boat %s run of seed %d: %s" % (rec_path, task, seed, facts))
        if (e["timestep"], want) not in listed:
            raise ChainRefused("checkpoint %s, step %d, is not listed in %s" % (want, e["timestep"], rec_path))
        if P.sha256_file(fix) != fix_sha:
            raise ChainRefused("ppo_fix.json beside %s is not the one the record names" % rec_path)
        out[task] = {"run": rec_path.parent.name, "training_seed": seed, "timestep": e["timestep"], "checkpoint": str(ck), "sha256": want,
                     "training_record": str(rec_path), "training_record_sha256": P.sha256_file(rec_path), "ppo_fix_sha256": fix_sha}
    return out


class MissingPolicy(RuntimeError):
    """The frozen policy of (task, seed) is not on this machine (a stub: bring the checkpoint named by the exam sidecar)."""


def load_policy(task, seed):
    """LoadedPolicy of the exam checkpoint (sha-matched to the certificate sidecar when the sidecar is readable)."""
    res = resolve(task, seed)
    if res["checkpoint"] is None:
        raise MissingPolicy("; ".join(res["stubs"]))
    if res["checkpoint_matches_exam"] is False:
        raise MissingPolicy("; ".join(res["stubs"]))
    return P.load_checkpoint(res["checkpoint"])


def lookup(task, seed):
    return REGISTRY.get((task, int(seed)))


def exam_checkpoint_sha(entry):
    if entry and entry.get("expected_sha256") and not entry.get("exam_sidecar"):
        return entry["expected_sha256"]
    if not entry or not entry.get("exam_certs") or not entry.get("exam_sidecar"):
        return None
    side = Path(entry["exam_certs"]) / entry["exam_sidecar"]
    if not side.is_file():
        return None
    return (json.loads(side.read_text(encoding="utf-8")).get("checkpoint") or {}).get("sha256")


def resolve(task, seed):
    """{ppo_fix, checkpoint, checkpoint_sha256, exam_sha256, checkpoint_matches_exam, stubs: [...]}"""
    entry = lookup(task, seed) or {}
    out = {"task": task, "seed": seed, "stubs": []}
    pf = entry.get("ppo_fix")
    out["ppo_fix"] = str(pf) if pf and Path(pf).is_file() else None
    if out["ppo_fix"] is None:
        out["stubs"].append("no ppo_fix.json for %s s%s on this machine" % (task, seed))
    out["exam_sha256"] = exam_checkpoint_sha(entry)
    ck = entry.get("checkpoint")
    if ck and Path(ck).is_file():
        out["checkpoint"] = str(ck)
        out["checkpoint_sha256"] = P.sha256_file(ck)
        out["checkpoint_matches_exam"] = (out["exam_sha256"] is None or out["exam_sha256"] == out["checkpoint_sha256"])
        if out["exam_sha256"] is None:
            out["stubs"].append("exam checkpoint sha not readable: the file is not proven to be the exam's")
        elif not out["checkpoint_matches_exam"]:
            out["stubs"].append("checkpoint sha256 differs from the exam's (%s)" % out["exam_sha256"])
    else:
        out["checkpoint"], out["checkpoint_sha256"], out["checkpoint_matches_exam"] = None, None, None
        out["stubs"].append("no checkpoint file for %s s%s on this machine (exam sha %s)" % (task, seed, out["exam_sha256"]))
    return out
