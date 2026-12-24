"""train_mix_d2 GPT r2 item 4: the trainer wiring of --mix-d2-evidence / --mix-d2-probe (scripts/train_journal_ppo.py
run_training) on the g19b fake backend. The recorder and probe themselves run on the real stub envs in
tasks/hazard_nav/test_train_mix_d2_env.py; here they are spies, so this checks only what the trainer does with them:
attach to the unwrapped env before training, probe instead of training (no runner, no record, mix_d2_probe.json),
close + hash the evidence into the record's log_digests, and nothing at all without the switch.
Stand-ins: the G77 / G77B-E / G77S26 installers are stubbed exactly as in test_warm_start_20261206.py (the
``stubbed`` fixture; the fake backend's env cfg and agent do not carry what they check, the pre-existing reason the
g19b run tests exit 3 on this tree), with that file's agent.
Run: python -B -m pytest -p no:cacheprovider scripts/test_mix_d2_evidence_trainer.py -q
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pytest

sys.dont_write_bytecode = True
os.environ["USVBENCH_SA_RULE"] = "state_anchored_v4"       # read at import (sa_hazard/core.py)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_warm_start_20261206 as W  # noqa: E402   (loads its own trainer + g19b fakes; use those)

T, R, G = W.T, W.R, W.G
scratch = W.scratch
stubbed = W.stubbed                                           # the warm-start test's installer stubs


def _level_counts(layer):
    """The fake layer's assigned starts per "<component>@D<level>" (what the real layer returns in mode d1_d2)."""
    m, out = layer.training_mixture, {}
    for i, last in enumerate(layer.episode):
        for k in range(last + 1):
            key = "%s@D%d" % (m.component(i, k), m.component_level(i, k))
            out[key] = out.get(key, 0) + 1
    return out


def _delivery(env):
    """Every assigned hazard start available and still open (a consistent book; the fake env releases nothing)."""
    book = {}
    for key, n in _level_counts(env._conditions).items():
        if key.split("@")[0] in ("dynamic", "appearing"):
            book[key] = {"assigned": n, "unavailable": 0, "unavailable_reasons": {}, "available": n, "released": 0,
                         "not_released": 0, "aborted": 0, "open": n}
    return book


class Spy:
    def __init__(self):
        self.attached, self.probed, self.closed = [], [], 0

    def attach(self, env, path, health_steps, meta, code_tree_sha256):
        spy = self

        class Recorder:
            def close(self):
                spy.closed += 1
                with open(path, "a", encoding="ascii") as f:
                    f.write('{"kind": "end"}\n')
        with open(path, "x", encoding="ascii") as f:
            f.write('{"kind": "header"}\n')
        self.attached.append((env, Path(path), health_steps, meta, code_tree_sha256))
        env._mix_d2_evidence = Recorder()
        return env._mix_d2_evidence

    def probe(self, env, base, recorder, driver, steps, torch):
        self.probed.append((env, base, driver, steps))
        recorder.close()
        return {"driver": driver, "steps": steps, "num_envs": base.num_envs}


@pytest.fixture
def spy(monkeypatch, stubbed):
    monkeypatch.setattr(G.FakeLayer, "training_mixture_level_counts", _level_counts, raising=False)
    monkeypatch.setattr(G.FakeEnv, "journal_sa_delivery", _delivery, raising=False)
    s = Spy()
    monkeypatch.setattr(T.MD2E, "attach", s.attach)
    monkeypatch.setattr(T.MD2E, "probe", s.probe)
    return s


def plan(out, *extra):
    args = G.args_for(out, "--arm", "mixture", "--budget-timesteps", "640", "--num-envs", "4",
                      "--checkpoint-every", "64", "--device", "cpu", "--purpose", "training_smoke",
                      "--mixture-mode", "d1_d2", *extra, task="journal:path_following")
    return T.preflight(args, root=T.namespace_tasks(), reference_block=G.NO_MATCH,
                       code_tree_sha256=G.tree_sha()), args


def test_probe_drives_records_and_trains_nothing(scratch, spy):
    out = scratch / "probe"
    p, args = plan(out, "--mix-d2-evidence", "--mix-d2-probe", "park", "--mix-d2-probe-steps", "5")
    backend = W.backend()
    assert T.run_training(p, args, backend) == T.EXIT_OK
    (env, path, health, meta, tree), = spy.attached
    assert path == out / "mix_d2_evidence.jsonl" and health == 20 and meta["probe"] == {"driver": "park", "steps": 5}
    assert tree == p["code_tree_sha256"] == G.tree_sha()         # GPT r4 item 2: the plan's tree digest recorded
    assert spy.probed == [(env, env, "park", 5)] and spy.closed == 1
    summary = json.loads((out / "mix_d2_probe.json").read_text(encoding="utf-8"))
    assert summary["evidence_sha256"] == R.file_sha256(path)
    assert "runner" not in backend.made and not (out / "training_record.json").exists()


def test_training_smoke_closes_and_hashes_the_evidence(scratch, spy):
    out = scratch / "train"
    p, args = plan(out, "--mix-d2-evidence")
    assert T.run_training(p, args, W.backend()) == T.EXIT_OK
    assert len(spy.attached) == 1 and spy.probed == [] and spy.closed == 1
    record = R.load_record(out / "training_record.json", run_dir=out)
    assert record["log_digests"]["mix_d2_evidence.jsonl"] == R.file_sha256(out / "mix_d2_evidence.jsonl")


def test_without_the_switch_nothing_is_attached_or_written(scratch, spy):
    out = scratch / "plain"
    p, args = plan(out)
    assert "mix_d2_evidence" not in p
    assert T.run_training(p, args, W.backend()) == T.EXIT_OK
    assert spy.attached == [] and not (out / "mix_d2_evidence.jsonl").exists()
    record = R.load_record(out / "training_record.json", run_dir=out)
    assert "mix_d2_evidence.jsonl" not in record["log_digests"]


def test_validator_refuses_a_legacy_d1_mixture_swapped_into_a_d1_d2_run(scratch, spy):
    """GPT r2 item 3 at the validator CLI level (ppo_training_record.validate with --run-dir): a valid legacy (mode
    d1) mixture stamp pasted into a d1_d2 run's record is accepted on its own but refused against the run's
    preflight, which names d1_d2 (r1 chose the preflight comparison from the record's mode only)."""
    legacy_out, d2_out = scratch / "legacy", scratch / "d2"
    args = G.args_for(legacy_out, "--arm", "mixture", "--budget-timesteps", "640", "--num-envs", "4",
                      "--checkpoint-every", "64", "--device", "cpu", "--purpose", "training_smoke",
                      task="journal:path_following")
    legacy_plan = T.preflight(args, root=T.namespace_tasks(), reference_block=G.NO_MATCH,
                              code_tree_sha256=G.tree_sha())
    assert "mode" not in legacy_plan["mixture"]
    assert T.run_training(legacy_plan, args, W.backend()) == T.EXIT_OK
    p, args = plan(d2_out)
    assert T.run_training(p, args, W.backend()) == T.EXIT_OK
    legacy = json.loads((legacy_out / "training_record.json").read_text(encoding="utf-8"))
    record_path = d2_out / "training_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    R.load_record(record_path, run_dir=d2_out)                       # the real d1_d2 record validates
    record["mixture"] = legacy["mixture"]
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    R.load_record(record_path)                                       # the swapped stamp is valid on its own
    with pytest.raises(R.RecordError, match="mixture"):
        R.load_record(record_path, run_dir=d2_out)
    # GPT r3 item 2 (its reproduction): the preflight edited too, to the legacy mixture with mixture_mode "d1"
    # next to the run's admission_d2, and the record re-pinned to that preflight: refused (the D2 declarations
    # disagree), where r2 read it as a D1 run and skipped the comparison
    preflight_path = d2_out / "preflight.json"
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    assert preflight["mixture_mode"] == "d1_d2" and isinstance(preflight["admission_d2"], dict)
    preflight.update(mixture=legacy_plan["mixture"], mixture_mode="d1")
    preflight_path.write_text(json.dumps(preflight, indent=2, sort_keys=True), encoding="utf-8")
    record["preflight_sha256"] = R.file_sha256(preflight_path)
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    R.load_record(record_path)
    with pytest.raises(R.RecordError, match="D2 declarations|mixture mode"):
        R.load_record(record_path, run_dir=d2_out)
    preflight.pop("mixture_mode")                                    # admission_d2 alone: refused as well
    preflight_path.write_text(json.dumps(preflight, indent=2, sort_keys=True), encoding="utf-8")
    record["preflight_sha256"] = R.file_sha256(preflight_path)
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(R.RecordError, match="D2 declarations"):
        R.load_record(record_path, run_dir=d2_out)
