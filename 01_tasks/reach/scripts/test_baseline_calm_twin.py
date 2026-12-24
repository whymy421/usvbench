"""Owner 2026-11-28: the journal path following PID (scripts/classical_baseline.py) plans the calm twin. CPU, no Isaac.

Before: classical_baseline.py never called eval_protocol.plan_calm_twin, so a live state-anchored hazard cell of the
path following PID got _calm_twin_default's plan "not planned" (class 4 twin_not_planned_by_evaluator: no intruder /
appearing obstacle placed) and its calm cell wrote no <out minus .json>.calm_twin.json (the Linux queue counts such a
calm cell as failed, rental_lx/queue_lx.py poll). Now (classical_baseline_twin.TWIN_WIRING): plan before the env,
publish before the certificate, the controller untouched.

  * identity: certificate name per journal mode, equal for the calm and every hazard stack, wiring stamp; station
    keeping's hold-mode refusal stays a refusal;
  * wiring order in classical_baseline.main (AST): resolve_protocol -> plan_calm_twin -> gym.make, publish_calm_twin
    before the certificate output; the controller construction lines are the same calls as before;
  * REAL PathFollowingEnv on the F3 CPU stub engine (tasks/path_following/tests_journal/f3_fixtures.py): the calm cell
    records and publishes the sidecar; appearing=D2 and dynamic=D3 cells load it (sidecar_sha256, no refusal) and
    deliver their hazard on the twin (zero pose deviation); without the plan the old class-4 refusal; a twin of
    another controller identity is refused.
Run (alone: the F3 fixture installs isaaclab stubs): python -I -B -m pytest -p no:cacheprovider -q
    scripts/test_baseline_calm_twin.py
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
TREE = SCRIPTS.parent
for _p in (str(SCRIPTS), str(TREE / "tasks" / "path_following" / "tests_journal")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest  # noqa: E402

import classical_baseline_twin as CBT  # noqa: E402
import eval_protocol as EP  # noqa: E402

EVALUATOR = str(SCRIPTS / "classical_baseline.py")
CLI = SimpleNamespace(hold_mode=None, slow_radius=None, dist_scale=None)


# ------------------------------------------------------------------------------------------- identity --
def test_identity_names_stamp_and_refusal():
    pf = CBT.controller_identity_for("path_follow", CLI, EVALUATOR)
    sk = CBT.controller_identity_for("station_keep", CLI, EVALUATOR)
    dk = CBT.controller_identity_for("docking", CLI, EVALUATOR)
    assert (pf["name"], sk["name"], dk["name"]) == ("los_pid_avoid_v2", "los_pid_cont_avoid_v2",
                                                    "docking_runup_pid_avoid_v2")
    assert pf["evaluator"] == "classical_baseline.py" and pf["checkpoint_sha256"] is None
    # path following: the request stays (journal_avoidance.journal_hold_mode: default deadband = unused there)
    assert pf["options"] == {"mode": "path_follow", "hold_mode": "deadband", "slow_radius": None, "dist_scale": None,
                             "twin_wiring": "classical_baseline_calm_twin_v1"}
    assert sk["options"]["hold_mode"] == "continuous_v2"
    assert len({pf["sha256"], sk["sha256"], dk["sha256"]}) == 3
    # deterministic: the calm cell and the hazard cell of one controller compute the same block
    assert CBT.controller_identity_for("path_follow", SimpleNamespace(**vars(CLI)), EVALUATOR) == pf
    # a controller-defining option changes the identity (a twin of other settings is refused)
    assert CBT.controller_identity_for("path_follow", SimpleNamespace(hold_mode=None, slow_radius=4.0,
                                                                      dist_scale=None), EVALUATOR) != pf
    with pytest.raises(ValueError):                 # journal station keeping holds with continuous_v2 only
        CBT.controller_identity_for("station_keep", SimpleNamespace(hold_mode="deadband", slow_radius=None,
                                                                    dist_scale=None), EVALUATOR)


# -------------------------------------------------------------------------------------- wiring (AST) --
def _main_calls():
    tree = ast.parse(Path(EVALUATOR).read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = []
    for node in ast.walk(main):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            calls.append((node.lineno, name, ast.unparse(node)))
    return sorted(calls)


def test_wiring_order_in_classical_baseline_main():
    calls = _main_calls()
    line = {}
    for lineno, name, text in calls:
        line.setdefault(name, []).append((lineno, text))
    resolve = line["resolve_protocol"][0][0]
    plan = line["plan_calm_twin"]
    make = [n for n, t in line["make"] if t.startswith("gym.make(")]
    publish = line["publish_calm_twin"]
    out_open = [n for n, t in line["output"] if "_EXIT_GUARD.output(args_cli.out)" in t]
    assert len(plan) == 1 and len(publish) == 1 and len(make) == 1 and len(out_open) == 1
    assert resolve < plan[0][0] < make[0]
    assert publish[0][1] == "publish_calm_twin(base, args_cli, _EXIT_GUARD, cert)" and publish[0][0] < out_open[0]
    assert "controller_identity_for" in {n for _, n, _ in calls}
    # the controller construction is the same set of calls (ja.build_controller / JournalBaselineController /
    # DockingController / LOSPIDController), each once
    for name in ("build_controller", "JournalBaselineController", "DockingController", "LOSPIDController"):
        assert len(line[name]) == 1, name


# ------------------------------------------------------------------------- REAL env (F3 CPU engine) --
@pytest.fixture(scope="module")
def F(tmp_path_factory):
    import torch
    torch.set_num_threads(1)
    import f3_fixtures
    f3_fixtures.install_isaaclab_stubs()
    f3_fixtures._POOL_DIR = tmp_path_factory.mktemp("f3pools")
    return f3_fixtures


def _args(tokens, out, twin):
    return SimpleNamespace(eval_seed=42, level=0, num_envs=2, episodes=4, device=None, extra_sets=[],
                           suite=list(tokens), suite_file=None, out=str(out), calm_twin=None if twin is None
                           else str(twin), calm_twin_record=False, release_descriptor=None)


def _cell(F, tokens, out, twin=None, identity=None, plan=True):
    cfg = F.journal_cfg("blueboat_v2", num_envs=2, episodes=6, tokens=tokens)
    args = _args(tokens, out, twin)
    EP.resolve_protocol(cfg, args)
    if plan:
        EP.plan_calm_twin(cfg, args, identity or CBT.controller_identity_for("path_follow", CLI, EVALUATOR))
    return F.make_env(cfg), args


def _run(F, env, episodes, max_steps=20000):
    env.reset()
    finished = [0] * int(env.num_envs)
    for _ in range(max_steps):
        _, _, term, trunc, _ = env.step(F.seek_actions(env))
        for i, d in enumerate((term | trunc).reshape(-1).tolist()):
            finished[i] += int(d)
        if min(finished) >= episodes:
            return finished
    raise AssertionError("episodes did not finish: %s" % finished)


@pytest.fixture(scope="module")
def calm_sidecar(F, tmp_path_factory):
    import evaluator_exit
    root = tmp_path_factory.mktemp("calm")
    out = root / "d01_pf_bb_pid_calm.json"
    env, args = _cell(F, (), out)
    assert args.calm_twin_plan["role"] == "record" and args.calm_twin_plan["stack"] == []
    assert args.calm_twin_plan["controller"]["name"] == "los_pid_avoid_v2"
    _run(F, env, 2)
    guard = evaluator_exit.Guard()
    block = EP.publish_calm_twin(env, args, guard, None)
    for o in guard.outputs:
        o.publish()
    side = Path(EP.calm_twin_path(out))
    assert side.is_file() and block["rows"] >= 4
    doc = json.loads(side.read_text(encoding="utf-8"))        # the digest is over meta + row digests (twin.py)
    assert doc["sha256"] == block["sidecar_sha256"] and doc["meta"]["controller"]["name"] == "los_pid_avoid_v2"
    assert doc["meta"]["task"] == "path_following" and doc["meta"]["stack"] == []
    return side, block


@pytest.mark.parametrize("tokens", [("appearing=D2",), ("dynamic=D3",)])
def test_hazard_cell_places_on_the_calm_twin(F, calm_sidecar, tmp_path, tokens):
    side, block = calm_sidecar
    env, _ = _cell(F, tokens, tmp_path / "hazard.json", twin=side)
    head = env.sa_hazard_header
    assert head["mode"] == "live" and head["placement"] == "calm_twin_v1"
    assert head["calm_twin"]["refusal"] is None and head["calm_twin"]["sidecar_sha256"] == block["sidecar_sha256"]
    _run(F, env, 1)
    stamps = [s for s in env.episode_sa_hazards if s is not None]
    assert stamps, "no SA stamp after the first episode"
    for s in stamps:
        assert s["placement"] == "calm_twin_v1" and s["twin"]["reason"] is None and s["twin"]["checked"] > 0
        assert s["twin"]["max_pos_dev_m"] == 0.0 and s["twin"]["first_mismatch"] is None


def test_without_the_plan_the_old_class4_refusal(F, tmp_path):
    """The pre-fix state of this evaluator: resolve_protocol only -> 'not planned' -> no hazard placed."""
    env, _ = _cell(F, ("appearing=D2",), tmp_path / "hazard.json", plan=False)
    assert env.sa_hazard_header["calm_twin"]["refusal"] == "twin_not_planned_by_evaluator"


def test_twin_of_another_controller_is_refused(F, calm_sidecar, tmp_path):
    side, _ = calm_sidecar
    other = CBT.controller_identity_for("path_follow", SimpleNamespace(hold_mode=None, slow_radius=4.0,
                                                                       dist_scale=None), EVALUATOR)
    env, _ = _cell(F, ("appearing=D2",), tmp_path / "hazard.json", twin=side, identity=other)
    twin = env.sa_hazard_header["calm_twin"]
    assert twin["sidecar_sha256"] is None and twin["refusal"]
