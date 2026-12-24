"""D01 blocker (2026-11-27): the adopted SA hazard rule state_anchored_v4 for main-table evaluation and campaign
training; the rule of the process in every certificate (header.sa_rule) and training record (sa_rule).

CPU only, no simulator. Run: python -B -m pytest -p no:cacheprovider scripts/test_sa_rule_policy.py -q
"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import sa_rule_policy as P  # noqa: E402
import validate_cert_v3 as V  # noqa: E402

CORE = SCRIPTS.parent / "tasks" / "_shared" / "conditions" / "sa_hazard" / "core.py"
CROSS = "Isaac-USV-HazardCross-Direct-v1"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def scratch():
    root = SCRIPTS.parents[1] / "test_scratch"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sarule-", dir=root) as directory:
        yield Path(directory)


@pytest.fixture(autouse=True)
def clean_environment():
    with patch.dict("os.environ", {}, clear=True):
        yield


def test_constants_are_the_sa_hazard_core_selection():
    text = CORE.read_text(encoding="utf-8")
    assert re.search(r'^RULE_VERSIONS = \("state_anchored_v3", "state_anchored_v4"\)$', text, re.M)
    assert re.search(r'^SA_RULE_ENV = "USVBENCH_SA_RULE"$', text, re.M)
    assert 'os.environ.get(SA_RULE_ENV, "").strip() or RULE_VERSIONS[0]' in text      # unset -> the first rule
    assert P.RULES == ("state_anchored_v3", "state_anchored_v4") and P.CODE_DEFAULT_RULE == P.RULES[0]
    assert P.MAIN_TABLE_SA_RULE == "state_anchored_v4" and P.SA_RULE_ENV == "USVBENCH_SA_RULE"


def test_record_source_and_unknown_rule():
    assert P.sa_rule_record({}) == {"schema": "usvbench.sa_rule/1", "rule": "state_anchored_v3",
                                    "source": "code_default", "main_table_rule": "state_anchored_v4"}
    assert P.sa_rule_record({"USVBENCH_SA_RULE": " state_anchored_v4 "})["source"] == "environment"
    assert P.sa_rule_record({"USVBENCH_SA_RULE": "state_anchored_v3"})["rule"] == "state_anchored_v3"
    with pytest.raises(P.SARuleError, match="not one of"):
        P.sa_rule_record({"USVBENCH_SA_RULE": "v4"})
    assert P.check_record(P.sa_rule_record({})) == []
    bad = dict(P.sa_rule_record({}), rule="state_anchored_v4")          # code default can only be v3
    assert P.check_record(bad) and P.check_record("x")


@pytest.mark.parametrize("purpose,kind,env,refused", [
    ("final_test", "evaluation", None, True),
    ("final_test", "evaluation", "state_anchored_v3", True),
    ("final_test", "evaluation", "state_anchored_v4", False),
    ("diagnostic", "evaluation", None, False),                # v3 stays selectable for reproduction
    ("pilot", "evaluation", "state_anchored_v3", False),
    ("training", "training", None, True),
    ("training", "training", "state_anchored_v3", True),
    ("training", "training", "state_anchored_v4", False),
    ("training_smoke", "training", None, False),
])
def test_who_must_use_the_adopted_rule(purpose, kind, env, refused):
    environ = {} if env is None else {"USVBENCH_SA_RULE": env}
    if refused:
        with pytest.raises(P.SARuleError, match="needs USVBENCH_SA_RULE=state_anchored_v4"):
            P.require_adopted_rule(purpose, kind, environ)
    else:
        assert P.require_adopted_rule(purpose, kind, environ)["rule"] == (env or "state_anchored_v3")


def test_diagnostic_preflight_stamps_the_rule():
    protocol = load("eval_protocol")
    renv = protocol.reference_environment          # version probe independent of stubbed packages (test order)
    versions = patch.object(renv, "observed_versions", lambda: dict(renv.load_required()[1]))
    args = SimpleNamespace(eval_seed=5, level=0, num_envs=2, episodes=4, extra_sets=[], device="cpu",
                           allow_env=[], seed_namespace=None)
    with versions:
        protocol.preflight_protocol(args, ["eval.py"])
    assert args.sa_rule["rule"] == "state_anchored_v3" and args.sa_rule["source"] == "code_default"
    with patch.dict("os.environ", {"USVBENCH_SA_RULE": "state_anchored_v4"}), versions:
        args = SimpleNamespace(eval_seed=5, level=0, num_envs=2, episodes=4, extra_sets=[], device="cpu",
                               allow_env=["USVBENCH_SA_RULE"], seed_namespace=None)
        protocol.preflight_protocol(args, ["eval.py"])
    assert args.sa_rule["rule"] == "state_anchored_v4" and args.sa_rule["source"] == "environment"


def test_final_test_cell_is_refused_under_v3_at_planning_and_at_the_evaluator(scratch):
    seeds, protocol, runner = load("seed_registry"), load("eval_protocol"), load("run_cell")
    registry = seeds.load_registry()
    registry["status"] = registry["competence_gate"]["status"] = "frozen"
    path = scratch / "registry.json"
    path.write_text(json.dumps(registry, indent=2), encoding="ascii")
    out = scratch / "cells" / "cross_mppi_final.json"
    argv = ["--task", CROSS, "--vessel", "blueboat", "--controller", "mppi", "--eval-seed-block", "final-01",
            "--seed-namespace", "final_test", "--run-purpose", "final_test", "--level", "0", "--out", str(out),
            "--seed-registry", str(path), "--allow-env", "USVBENCH_SA_RULE"]
    with patch.dict("os.environ", {"USVBENCH_SA_RULE": "state_anchored_v3"}), \
            patch.object(runner.subprocess, "run") as run, pytest.raises(SystemExit):
        runner.main(argv)                                                    # planning refused (parser.error)
    run.assert_not_called()
    with patch.dict("os.environ", {"USVBENCH_SA_RULE": "state_anchored_v4"}), \
            patch.object(runner.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
        assert runner.main(argv) == 0
    command = run.call_args[0][0]
    cell = Path(command[command.index("--cell-config") + 1])
    sha = command[command.index("--cell-config-sha256") + 1]
    assert hashlib.sha256(cell.read_bytes()).hexdigest() == sha
    evaluator_args = SimpleNamespace(
        task=CROSS, episodes=int(command[command.index("--episodes") + 1]),
        num_envs=int(command[command.index("--num_envs") + 1]), level=0,
        eval_seed=int(command[command.index("--eval-seed") + 1]), seed_namespace="final_test",
        seed_block="final-01", run_purpose="final_test", extra_sets=[], allow_env=["USVBENCH_SA_RULE"],
        device="cuda:0", seed_registry=str(path), cell_config=str(cell), cell_config_sha256=sha,
        speed_reference_m_s=None)
    argv0 = [str(SCRIPTS / "eval_mppi.py")]
    renv = protocol.reference_environment
    with patch.object(renv, "observed_versions", lambda: dict(renv.load_required()[1])):
        with patch.dict("os.environ", {"USVBENCH_SA_RULE": "state_anchored_v4"}):
            accepted = copy.copy(evaluator_args)
            protocol.preflight_protocol(accepted, argv0)
        assert accepted.sa_rule == {"schema": "usvbench.sa_rule/1", "rule": "state_anchored_v4",
                                    "source": "environment", "main_table_rule": "state_anchored_v4"}
        with patch.dict("os.environ", {"USVBENCH_SA_RULE": "state_anchored_v3"}):
            with pytest.raises(ValueError, match="needs USVBENCH_SA_RULE=state_anchored_v4"):
                protocol.preflight_protocol(copy.copy(evaluator_args), argv0)


def _header(purpose, sa_rule=None, layer_rule=None):
    header = {"seed_namespace": {"purpose": purpose}}
    if sa_rule is not None:
        header["sa_rule"] = sa_rule
    if layer_rule is not None:
        header["sa_hazard_header"] = {"rule_version": layer_rule}
    return header


def test_validator_sa_rule_errors():
    v3 = P.sa_rule_record({})
    v4 = P.sa_rule_record({"USVBENCH_SA_RULE": "state_anchored_v4"})
    assert V.sa_rule_errors(_header("diagnostic")) == []                      # older certificates: absent
    assert V.sa_rule_errors(_header("diagnostic", v3, "state_anchored_v3")) == []
    assert V.sa_rule_errors(_header("final_test", v4, "state_anchored_v4")) == []
    assert V.sa_rule_errors(_header("final_test")) == []                      # RSN / RSW: no SA layer, no stamp
    errs = V.sa_rule_errors(_header("diagnostic", v4, "state_anchored_v3"))
    assert len(errs) == 1 and "differs from sa_hazard_header" in errs[0]
    errs = V.sa_rule_errors(_header("final_test", v3))
    assert len(errs) == 1 and "main table uses state_anchored_v4" in errs[0]
    errs = V.sa_rule_errors(_header("final_test", None, "state_anchored_v3"))
    assert len(errs) == 1 and "main table" in errs[0]
    assert V.sa_rule_errors(_header("diagnostic", {"rule": "x"}))


def test_schema_accepts_the_stamp():
    schema = json.loads((SCRIPTS / "cert_v3.schema.json").read_text(encoding="utf-8"))
    block = schema["properties"]["header"]["properties"]["sa_rule"]
    assert block["required"] == ["schema", "rule", "source", "main_table_rule"]
    assert "sa_rule" not in schema["properties"]["header"]["required"]       # older certificates validate
    import jsonschema
    jsonschema.validate(P.sa_rule_record({}), block)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(dict(P.sa_rule_record({}), extra=1), block)


def test_training_record_sa_rule_is_optional_but_checked():
    R = load("ppo_training_record")
    assert R.OPTIONAL_RECORD_FIELDS == ("sa_rule",) and "sa_rule" not in R.RECORD_FIELDS
    schema = R.schema_document()
    assert "sa_rule" in schema["properties"] and "sa_rule" not in schema["required"]
    # the field check runs first in validate(): an otherwise empty record shows which error comes from sa_rule
    base = {name: None for name in R.RECORD_FIELDS}
    with pytest.raises(R.RecordError) as plain:
        R.validate(dict(base))
    assert "sa_rule" not in str(plain.value)
    with pytest.raises(R.RecordError, match="sa_rule"):
        R.validate(dict(base, sa_rule={"rule": "x"}))
    with pytest.raises(R.RecordError, match="campaign training record under state_anchored_v3"):
        R.validate(dict(base, purpose="training", sa_rule=P.sa_rule_record({})))
