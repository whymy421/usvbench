"""Warm start (scripts/ppo_warm_start.py, owner decision 2026-12-06): CPU tests; nothing is trained.

The source checkpoint is written the way skrl 1.4.3 write_checkpoint writes a whole agent ({name: state_dict} over
checkpoint_modules) from a skrl-like fake agent (one shared policy / value network with 'log_std_parameter', Adam,
two RunningStandardScaler-like preprocessors). The run path is train_journal_ppo.run_training driven by the G19b
fake backend (scripts/test_g19b_train_journal_ppo.py) with the G77 / G77B-E / G77S26 installers replaced by stubs
(the G19b fake env predates G77S26, whose configure() refuses it; the stubs do not touch the agent); install_g44
(G46 P1: freeze + LR log + failure penalty) and G46.save_init stay real.

Run: python -B -m pytest -p no:cacheprovider scripts/test_warm_start_20261206.py -q
"""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import types

import pytest

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))


def load(name, alias=None):
    spec = importlib.util.spec_from_file_location(alias or name, SCRIPTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias or name] = module
    spec.loader.exec_module(module)
    return module


T = load("train_journal_ppo")
R = sys.modules["ppo_training_record"]
WS = sys.modules["ppo_warm_start"]
G77E = sys.modules["ppo_norm_g77e"]
G = load("test_g19b_train_journal_ppo", alias="_g19b_fakes_for_warm_start")      # FakeEnv / FakeRunner / backend
import torch  # noqa: E402

torch.set_num_threads(1)
SMOKE = 90001
NO_MATCH = {"id": "RE-1", "versions": {}, "match": False, "mismatches": ["python=3.13 (required 3.11.15)"]}
TREE = "e" * 64
WIDTH, HIDDEN = 4, 8
SAVED_LR = 4.444444444444444e-05            # 42r6n's last learning rate (owner decision 1)
YAML_LR = 1.5e-4


@pytest.fixture
def scratch():
    root = SCRIPTS.parents[1] / "test_scratch"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="warm-start-", dir=root) as directory:
        yield Path(directory)


# ------------------------------------------------------------------ skrl-like agent and source run
class Net(torch.nn.Module):
    """The skrl runner's shared model (GaussianMixin + DeterministicMixin, separate: False) in miniature."""

    def __init__(self, width=WIDTH, hidden=HIDDEN):
        super().__init__()
        self.log_std_parameter = torch.nn.Parameter(torch.full((2,), -2.3))
        self.net_container = torch.nn.Sequential(torch.nn.Linear(width, hidden), torch.nn.ELU(),
                                                 torch.nn.Linear(hidden, hidden), torch.nn.ELU())
        self.policy_layer = torch.nn.Linear(hidden, 2)
        self.value_layer = torch.nn.Linear(hidden, 1)


class Scaler(torch.nn.Module):
    """skrl RunningStandardScaler stand-in (buffers running_mean / running_variance / current_count, float64)."""

    def __init__(self, size):
        super().__init__()
        self.clip_threshold = 5.0
        self.register_buffer("running_mean", torch.zeros(size, dtype=torch.float64))
        self.register_buffer("running_variance", torch.ones(size, dtype=torch.float64))
        self.register_buffer("current_count", torch.ones((), dtype=torch.float64))

    def forward(self, x, train=False, inverse=False, no_grad=True):
        if train:
            n = float(x.shape[0])
            self.current_count += n
            self.running_mean += (x.double().mean(0) - self.running_mean) * (n / float(self.current_count))
        return x


class Agent:
    """skrl PPO-like agent: checkpoint_modules = the five modules; _update / track_data / scheduler (min_lr)."""

    def __init__(self, width=WIDTH, hidden=HIDDEN, separate=False, seed=0):
        torch.manual_seed(seed)
        self.policy = Net(width, hidden)
        self.value = Net(width, hidden) if separate else self.policy
        self.models = {"policy": self.policy, "value": self.value}
        params = list(self.policy.parameters()) + ([] if not separate else list(self.value.parameters()))
        self.optimizer = torch.optim.Adam(params, lr=YAML_LR)
        self.optimizer.param_groups[0]["initial_lr"] = YAML_LR          # torch LRScheduler (skrl KLAdaptiveLR) sets it
        self.scheduler = types.SimpleNamespace(min_lr=1.0e-6)
        self._state_preprocessor = Scaler(width)
        self._value_preprocessor = Scaler(1)
        self.checkpoint_modules = {"policy": self.policy, "value": self.value, "optimizer": self.optimizer,
                                   "state_preprocessor": self._state_preprocessor,
                                   "value_preprocessor": self._value_preprocessor}
        self.tracked = []
        self.seen_at_update = []

    def _update(self, timestep, timesteps):
        width = self._state_preprocessor.running_mean.numel()
        self._state_preprocessor(torch.full((3, width), float(timestep)), train=True)     # skrl: first epoch
        return None

    def track_data(self, tag, value):
        self.tracked.append((tag, value))

    def state(self):
        return {name: module.state_dict() for name, module in self.checkpoint_modules.items()}


def trained_agent(**kwargs):
    """A 'trained' source agent: moved weights, Adam moments, the saved LR, a learned log-std, big scaler counts."""
    agent = Agent(seed=7, **kwargs)
    gen = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in agent.policy.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=gen))
        agent.policy.log_std_parameter.copy_(torch.tensor([-2.4449, -2.4114]))
    loss = sum((p ** 2).sum() for p in agent.policy.parameters())
    loss.backward()
    agent.optimizer.step()
    agent.optimizer.zero_grad()
    agent.optimizer.param_groups[0]["lr"] = SAVED_LR
    sp, vp = agent._state_preprocessor, agent._value_preprocessor
    sp.running_mean.copy_(torch.linspace(-1.0, 1.0, sp.running_mean.numel(), dtype=torch.float64))
    sp.running_variance.fill_(2.5)
    sp.current_count.fill_(737281.0)
    vp.running_mean.fill_(-3.0)
    vp.current_count.fill_(1474561.0)
    return agent


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_source(directory, *, mutate=None, status="completed", record_sha=None, agent=None, name="SRC-RUN-42r6n"):
    """(checkpoint, sha, record path, source state) of a completed source run (skrl whole-agent checkpoint)."""
    agent = trained_agent() if agent is None else agent
    state = agent.state()
    if mutate is not None:
        mutate(state)
    run = Path(directory) / name
    run.mkdir(parents=True)
    ckpt = run / "final.pt"
    torch.save(state, str(ckpt))
    sha = sha256(ckpt)
    final_sha = sha if record_sha is None else record_sha
    record = {"schema": R.SCHEMA, "status": status, "journal_id": "Isaac-Journal-Docking-BlueBoat-v0",
              "vessel": "blueboat", "training_seed": 42, "code_tree_sha256": "c" * 64,
              "release": {"release_id": "rel-test", "record_sha256": "d" * 64}, "budget_timesteps": 16000,
              "completed_timesteps": 16000 if status == "completed" else 4000,
              "final_checkpoint": {"path": "final.pt", "sha256": final_sha,
                                   "source_path": "skrl/x/checkpoints/agent_16000.pt", "source_sha256": final_sha}}
    rec = run / "training_record.json"
    rec.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="ascii")
    return ckpt, sha, rec, torch.load(str(ckpt), map_location="cpu", weights_only=True)


def flags(ckpt, sha, rec):
    return ["--init-checkpoint", str(ckpt), "--init-checkpoint-sha256", sha, "--init-source-record", str(rec)]


def args_for(out, *extra, budget=640, n=4):
    return T.build_parser().parse_args(["--task", "journal:reach", "--vessel", "blueboat", "--training-seed",
                                        str(SMOKE), "--out", str(out), "--budget-timesteps", str(budget),
                                        "--num-envs", str(n), "--checkpoint-every", str(budget // 10),
                                        "--device", "cpu"] + list(extra))


def plan_for(out, *extra):
    args = args_for(out, *extra)
    return T.preflight(args, root=T.namespace_tasks(), reference_block=NO_MATCH, code_tree_sha256=TREE), args


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = T.main(argv)
    return code, out.getvalue(), err.getvalue()


def equal_state(a, b, subset=False):
    return WS.same_state(a, b, subset=subset, torch_module=torch)


# ------------------------------------------------------------------ CLI / preflight refusals
@pytest.mark.parametrize("keep", [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)])
def test_partial_flags_are_refused(scratch, keep):
    ckpt, sha, rec, _ = make_source(scratch)
    pairs = [flags(ckpt, sha, rec)[i:i + 2] for i in (0, 2, 4)]
    extra = [token for i in keep for token in pairs[i]]
    with pytest.raises(T.TrainingRefusal, match="together"):
        plan_for(scratch / "run", *extra)
    code, _, err = run_main(["--task", "journal:reach", "--vessel", "blueboat", "--training-seed", str(SMOKE),
                             "--out", str(scratch / "run"), "--dry-run"] + extra)
    assert code == T.EXIT_REFUSED and "REFUSED" in err and "together" in err
    assert not (scratch / "run").exists()


def test_checkpoint_hash_must_equal_the_flag(scratch):
    ckpt, sha, rec, _ = make_source(scratch)
    with pytest.raises(T.TrainingRefusal, match="has sha256"):
        plan_for(scratch / "run", *flags(ckpt, "0" * 64, rec))
    with pytest.raises(T.TrainingRefusal, match="64 hex digits"):
        plan_for(scratch / "run", *flags(ckpt, sha[:-1], rec))
    plan, _ = plan_for(scratch / "run", *flags(ckpt, sha.upper(), rec))          # hex case is not a refusal
    assert plan["init_checkpoint"]["sha256"] == sha


def test_flag_must_equal_the_source_records_final_checkpoint(scratch):
    ckpt, sha, rec, _ = make_source(scratch, record_sha="a" * 64)
    with pytest.raises(T.TrainingRefusal, match="final_checkpoint.sha256"):
        plan_for(scratch / "run", *flags(ckpt, sha, rec))


def test_selected_checkpoint(scratch):
    """--init-selected on: a checkpoint of the record's list, not the final one; off (default) still refuses it."""
    ckpt, sha, rec, _ = make_source(scratch, record_sha="a" * 64)
    data = json.loads(rec.read_text(encoding="ascii"))
    data["checkpoints"] = [{"path": "skrl/x/checkpoints/agent_12800.pt", "sha256": sha, "timestep": 12800},
                           {"path": "skrl/x/checkpoints/agent_16000.pt", "sha256": "a" * 64, "timestep": 16000}]
    rec.write_text(json.dumps(data), encoding="ascii")
    with pytest.raises(T.TrainingRefusal, match="final_checkpoint.sha256"):
        plan_for(scratch / "run", *flags(ckpt, sha, rec))
    plan, _ = plan_for(scratch / "run", *flags(ckpt, sha, rec), "--init-selected", "on")
    block = plan["init_checkpoint"]
    assert (block["source_selected_timestep"], block["source_final_timestep"]) == (12800, 16000)
    assert block["source_final_path"] == "skrl/x/checkpoints/agent_12800.pt"
    agent = Agent()
    WS.load_into_agent(agent, block, torch, finite=T._finite_state)
    data["checkpoints"].pop(0)
    rec.write_text(json.dumps(data), encoding="ascii")
    with pytest.raises(T.TrainingRefusal, match="not one of the source record"):
        plan_for(scratch / "run", *flags(ckpt, sha, rec), "--init-selected", "on")
    with pytest.raises(T.TrainingRefusal, match="only together with"):
        plan_for(scratch / "run", "--init-selected", "on")


def test_source_record_must_be_completed(scratch):
    ckpt, sha, rec, _ = make_source(scratch, status="diverged")
    with pytest.raises(T.TrainingRefusal, match="status 'diverged'"):
        plan_for(scratch / "run", *flags(ckpt, sha, rec))


def test_source_record_must_be_a_training_record(scratch):
    ckpt, sha, rec, _ = make_source(scratch)
    data = json.loads(rec.read_text(encoding="ascii"))
    data["schema"] = "something/else"
    rec.write_text(json.dumps(data), encoding="ascii")
    with pytest.raises(T.TrainingRefusal, match="schema"):
        plan_for(scratch / "run", *flags(ckpt, sha, rec))


def _nan(module, key, index=None):
    def mutate(state):
        if index is None:
            state[module][key].view(-1)[0] = float("nan")
        else:
            state[module]["state"][index][key].view(-1)[0] = float("inf")
    return mutate


@pytest.mark.parametrize("mutate,where", [(_nan("policy", "net_container.0.weight"), "policy"),
                                          # shared network: the value state IS the policy state (checked first)
                                          (_nan("value", "value_layer.bias"), "policy"),
                                          (_nan("optimizer", "exp_avg", 0), "optimizer"),
                                          (_nan("state_preprocessor", "running_variance"), "state_preprocessor"),
                                          (_nan("value_preprocessor", "running_mean"), "value_preprocessor")])
def test_non_finite_checkpoint_is_refused(scratch, mutate, where):
    ckpt, sha, rec, _ = make_source(scratch, mutate=mutate)
    with pytest.raises(T.TrainingRefusal, match="module %s holds a non-finite" % where):
        plan_for(scratch / "run", *flags(ckpt, sha, rec))


def test_missing_or_extra_module_is_refused(scratch):
    ckpt, sha, rec, _ = make_source(scratch, mutate=lambda s: s.pop("value_preprocessor"))
    with pytest.raises(T.TrainingRefusal, match="exactly"):
        plan_for(scratch / "run", *flags(ckpt, sha, rec))


def test_width_mismatch_is_refused(scratch):
    # the plan's width (A11 obs_dim when the plan knows it) against the checkpoint's
    ckpt, sha, rec, _ = make_source(scratch)
    args = args_for(scratch / "run", *flags(ckpt, sha, rec))
    with pytest.raises(WS.WarmStartError, match="takes 4 observation numbers, this run builds 49"):
        WS.preflight_block(args, finite=T._finite_state, obs_dim=49)
    assert WS.preflight_block(args, finite=T._finite_state, obs_dim=WIDTH)["obs_width"] == WIDTH

    # inconsistent widths inside the checkpoint (normaliser 5, networks 4)
    def wider_scaler(state):
        for key in ("running_mean", "running_variance"):
            state["state_preprocessor"][key] = torch.zeros(WIDTH + 1, dtype=torch.float64)
    ckpt2, sha2, rec2, _ = make_source(scratch / "b", mutate=wider_scaler)
    with pytest.raises(T.TrainingRefusal, match="not one width"):
        plan_for(scratch / "run", *flags(ckpt2, sha2, rec2))


def test_layout_mismatch_is_refused_against_the_fresh_agent(scratch):
    ckpt, sha, rec, _ = make_source(scratch)
    plan, _ = plan_for(scratch / "run", *flags(ckpt, sha, rec))
    blk = plan["init_checkpoint"]
    for agent, text in ((Agent(hidden=HIDDEN + 1), "network layout"), (Agent(width=WIDTH + 1), "network layout"),
                        (Agent(separate=True), "network layout")):
        with pytest.raises(WS.WarmStartError, match=text):
            WS.load_into_agent(agent, blk, torch, finite=T._finite_state)
    agent = Agent()
    with pytest.raises(WS.WarmStartError, match="takes 5 observation numbers"):
        WS.load_into_agent(agent, blk, torch, finite=T._finite_state, obs_dim=WIDTH + 1)
    agent.checkpoint_modules["extra"] = torch.nn.Linear(1, 1)
    with pytest.raises(WS.WarmStartError, match="checkpoint modules"):
        WS.load_into_agent(agent, blk, torch, finite=T._finite_state)
    other = Agent()                                    # optimizer hyperparameters other than lr must be the yaml's
    other.optimizer.param_groups[0]["eps"] = 1.0e-5
    with pytest.raises(WS.WarmStartError, match="eps"):
        WS.load_into_agent(other, blk, torch, finite=T._finite_state)


def test_checkpoint_changed_after_preflight_is_refused(scratch):
    ckpt, sha, rec, _ = make_source(scratch)
    plan, _ = plan_for(scratch / "run", *flags(ckpt, sha, rec))
    ckpt.write_bytes(ckpt.read_bytes() + b"x")
    with pytest.raises(WS.WarmStartError, match="changed since the preflight"):
        WS.load_into_agent(Agent(), plan["init_checkpoint"], torch, finite=T._finite_state)


# ------------------------------------------------------------------ the load itself
def test_all_five_modules_load_into_a_fresh_agent(scratch):
    source = trained_agent()
    ckpt, sha, rec, saved = make_source(scratch, agent=source)
    plan, _ = plan_for(scratch / "run", *flags(ckpt, sha, rec))
    agent = Agent()
    agent.policy.train(True)
    agent._value_preprocessor.train(False)              # a module in eval mode stays in eval mode
    fresh_lr = agent.optimizer.param_groups[0]["lr"]
    assert fresh_lr == YAML_LR and equal_state(saved["policy"], agent.policy.state_dict())     # differs before
    loaded = WS.load_into_agent(agent, plan["init_checkpoint"], torch, finite=T._finite_state)
    for name in WS.MODULES:
        assert equal_state(saved[name], agent.checkpoint_modules[name].state_dict(),
                           subset=(name == "optimizer")) == [], name
    assert agent.optimizer.param_groups[0]["lr"] == SAVED_LR                   # LR resumes at the saved value
    assert agent.optimizer.param_groups[0]["initial_lr"] == YAML_LR
    assert len(agent.optimizer.state) == len(list(agent.policy.parameters()))  # Adam moments loaded
    assert torch.equal(agent.policy.log_std_parameter.detach(), saved["policy"]["log_std_parameter"])   # kept
    assert float(agent._state_preprocessor.current_count) == 737281.0
    assert agent.value is agent.policy                                          # still one shared network
    assert agent.policy.training is True and agent._value_preprocessor.training is False
    ev = loaded.summary()["run"]
    assert ev["loaded"] and ev["post_load_equal"] and ev["shared_policy_value"] is True
    assert ev["optimizer_lr_after_load"] == SAVED_LR
    assert ev["training_flags_kept"]["value_preprocessor"] is False
    # an optimizer step after the load uses the loaded moments and the saved rate (training continues)
    before = agent.policy.value_layer.bias.detach().clone()
    loss = sum((p ** 2).sum() for p in agent.policy.parameters())
    loss.backward()
    agent.optimizer.step()
    assert not torch.equal(before, agent.policy.value_layer.bias.detach())


def test_separate_networks_load_too(scratch):
    ckpt, sha, rec, saved = make_source(scratch, agent=trained_agent(separate=True))
    plan, _ = plan_for(scratch / "run", *flags(ckpt, sha, rec))
    agent = Agent(separate=True)
    WS.load_into_agent(agent, plan["init_checkpoint"], torch, finite=T._finite_state)
    assert equal_state(saved["value"], agent.value.state_dict()) == []


def test_shared_network_refuses_differing_policy_and_value_states(scratch):
    def other_value(state):
        state["value"] = {k: v.clone() + (1.0 if k == "value_layer.bias" else 0.0) for k, v in state["value"].items()}
    ckpt, sha, rec, _ = make_source(scratch, mutate=other_value)
    plan, _ = plan_for(scratch / "run", *flags(ckpt, sha, rec))
    with pytest.raises(WS.WarmStartError, match="policy and value"):        # one shared network, two states
        WS.load_into_agent(Agent(), plan["init_checkpoint"], torch, finite=T._finite_state)


# ------------------------------------------------------------------ plan block
def test_plan_block_contents_and_fresh_plan_unchanged(scratch):
    ckpt, sha, rec, saved = make_source(scratch)
    fresh, _ = plan_for(scratch / "run")
    warm, _ = plan_for(scratch / "run", *flags(ckpt, sha, rec))
    assert "init_checkpoint" not in fresh
    blk = warm.pop("init_checkpoint")
    for plan in (fresh, warm):
        plan.pop("utc")
    assert warm == fresh                                # the block is the only difference
    assert blk["mode"] == "warm_start_all_modules" and blk["exploratory"] is True and blk["version"] == WS.WARM_VERSION
    assert blk["path"] == str(ckpt.resolve()) and blk["sha256"] == sha
    assert blk["source_record_path"] == str(rec.resolve()) and blk["source_record_sha256"] == sha256(rec)
    assert blk["source_run"] == "SRC-RUN-42r6n" and blk["source_journal_id"] == "Isaac-Journal-Docking-BlueBoat-v0"
    assert blk["source_code_tree_sha256"] == "c" * 64 and blk["source_release_id"] == "rel-test"
    assert blk["source_final_timestep"] == 16000 and blk["source_status"] == "completed"
    assert blk["modules_loaded"] == ["policy", "value", "optimizer", "state_preprocessor", "value_preprocessor"]
    assert blk["log_std_key"] == "log_std_parameter"
    assert blk["log_std_loaded"] == [float(v) for v in saved["policy"]["log_std_parameter"].tolist()]
    assert blk["std_loaded"] == [math.exp(v) for v in blk["log_std_loaded"]]
    assert blk["optimizer_lr_loaded"] == SAVED_LR and blk["optimizer_initial_lr_loaded"] == YAML_LR
    assert blk["state_preprocessor_count_loaded"] == 737281.0 and blk["value_preprocessor_count_loaded"] == 1474561.0
    assert blk["obs_width"] == WIDTH
    assert blk["input_widths"] == {"policy": WIDTH, "state_preprocessor": WIDTH, "value": WIDTH}
    json.dumps(blk, allow_nan=False)                    # the dry run prints it


def test_dry_run_cli_prints_the_block_and_writes_nothing(scratch):
    ckpt, sha, rec, _ = make_source(scratch)
    pre = scratch / "dry.json"
    code, out, err = run_main(["--task", "journal:reach", "--vessel", "blueboat", "--training-seed", str(SMOKE),
                               "--out", str(scratch / "run"), "--dry-run", "--preflight-out", str(pre)]
                              + flags(ckpt, sha, rec))
    assert code == T.EXIT_OK, err
    plan = json.loads(pre.read_text(encoding="ascii"))
    assert plan["init_checkpoint"]["sha256"] == sha and plan["init_checkpoint"]["obs_width"] == WIDTH
    assert not (scratch / "run").exists()


# ------------------------------------------------------------------ the run (stubbed G77 installers)
class Stub:
    def __init__(self, summary=None):
        self._summary = dict(summary or {"stub": True})

    def summary(self, *args):
        return dict(self._summary)


@pytest.fixture
def stubbed(monkeypatch):
    """The G77 / G77B-E / G77S26 installers become stubs (they never touch the agent's state)."""
    monkeypatch.setattr(T.G77S26, "configure", lambda cfg, blk: None)
    monkeypatch.setattr(T.G77S26, "install", lambda base, plan: Stub({"problems": [], "consistent": True}))
    monkeypatch.setattr(T.G77S26, "effective", lambda fix: True)
    monkeypatch.setattr(T.G77, "install", lambda agent, out, get: Stub())
    monkeypatch.setattr(T.G77B, "install", lambda agent, out, get: Stub())
    monkeypatch.setattr(T.G77C, "install", lambda *args: Stub())
    monkeypatch.setattr(T.G77D, "install", lambda agent, base: Stub())
    monkeypatch.setattr(T.G77E, "install", lambda *args: Stub({"frozen": False}))
    monkeypatch.setattr(T.G77E, "effective", lambda fix: True)
    seen = {}
    real = T.install_g44

    def watched(plan, env_cfg, base, agent):              # the agent's state when the first trainer fix installs
        seen["state"] = copy.deepcopy({name: module.state_dict() for name, module in agent.checkpoint_modules.items()})
        return real(plan, env_cfg, base, agent)

    monkeypatch.setattr(T, "install_g44", watched)
    return seen


def backend(n=4, agent_factory=Agent):
    b = G.fake_backend(n)

    def make_runner(wrapped, cfg):
        runner = G.FakeRunner(wrapped, cfg)
        runner.agent = agent_factory()
        b.made["runner"] = runner
        return runner

    b.make_runner = make_runner
    return b


def run(out, *extra, agent_factory=Agent):
    plan, args = plan_for(out, *extra)
    b = backend(agent_factory=agent_factory)
    code = T.run_training(plan, args, b)
    return code, plan, b


def test_warm_run_loads_before_the_fixes_and_marks_every_record(scratch, stubbed):
    ckpt, sha, rec, saved = make_source(scratch)
    out = scratch / "warm"
    code, plan, b = run(out, *flags(ckpt, sha, rec))
    assert code == T.EXIT_OK, (out / "STATUS.json").read_text() if (out / "STATUS.json").is_file() else ""
    for name in WS.MODULES:                             # install_g44 (G44 / G46 P1) saw the LOADED state
        assert equal_state(saved[name], stubbed["state"][name], subset=(name == "optimizer")) == [], name
    init = torch.load(str(out / "g46_init" / "agent_0.pt"), map_location="cpu", weights_only=True)
    for name in WS.MODULES:                             # g46_init holds the loaded source state
        assert equal_state(saved[name], init[name], subset=(name == "optimizer")) == [], name
    preflight = json.loads((out / "preflight.json").read_text(encoding="ascii"))
    assert preflight["init_checkpoint"]["sha256"] == sha
    fix = json.loads((out / "ppo_fix.json").read_text(encoding="ascii"))
    record = R.load_record(out / "training_record.json", run_dir=out)
    for blk in (fix["init_checkpoint"], record["init_checkpoint"]):
        assert blk["mode"] == "warm_start_all_modules" and blk["exploratory"] is True and blk["sha256"] == sha
        assert blk["run"]["loaded"] and blk["run"]["post_load_equal"]
        assert blk["run"]["g46_init"]["equals_source"] is True
        assert blk["run"]["g46_init"]["sha256"] == sha256(out / "g46_init" / "agent_0.pt")
        assert blk["run"]["optimizer_lr_after_load"] == SAVED_LR
    assert fix["g46"]["init_checkpoint"]["sha256"] == record["init_checkpoint"]["run"]["g46_init"]["sha256"]
    assert fix["learning_rate_log"]["first_lr"] == SAVED_LR                   # G46 LR log starts at the saved rate
    assert record["status"] == "completed" and record["completed_timesteps"] == 640


def test_fresh_run_is_unchanged(scratch, stubbed):
    ckpt, sha, rec, _ = make_source(scratch)
    code, _, _ = run(scratch / "fresh")
    assert code == T.EXIT_OK
    code, _, _ = run(scratch / "warm", *flags(ckpt, sha, rec))
    assert code == T.EXIT_OK
    fresh_rec = json.loads((scratch / "fresh" / "training_record.json").read_text(encoding="ascii"))
    warm_rec = json.loads((scratch / "warm" / "training_record.json").read_text(encoding="ascii"))
    assert "init_checkpoint" not in fresh_rec and set(warm_rec) - set(fresh_rec) == {"init_checkpoint"}
    assert set(fresh_rec) == set(R.RECORD_FIELDS) | set(R.OPTIONAL_RECORD_FIELDS)
    for key in ("agent_config", "budget_timesteps", "checkpoints", "mixture", "training_returns", "status"):
        a, b = fresh_rec[key], warm_rec[key]
        if key == "agent_config":
            a, b = (dict(a, config=None, overrides=None, sha256=None),        # the out directory differs
                    dict(b, config=None, overrides=None, sha256=None))
        if key == "checkpoints":
            a, b = [dict(c, path=None) for c in a], [dict(c, path=None) for c in b]
        assert a == b, key
    fresh_fix = json.loads((scratch / "fresh" / "ppo_fix.json").read_text(encoding="ascii"))
    warm_fix = json.loads((scratch / "warm" / "ppo_fix.json").read_text(encoding="ascii"))
    assert set(warm_fix) - set(fresh_fix) == {"init_checkpoint"} and "init_checkpoint" not in fresh_fix
    fresh_pre = json.loads((scratch / "fresh" / "preflight.json").read_text(encoding="ascii"))
    assert "init_checkpoint" not in fresh_pre
    init = torch.load(str(scratch / "fresh" / "g46_init" / "agent_0.pt"), map_location="cpu", weights_only=True)
    assert equal_state(Agent().state()["policy"], init["policy"]) == []      # fresh: the untrained agent


def test_layout_mismatch_at_the_run_stops_before_training(scratch, stubbed):
    ckpt, sha, rec, _ = make_source(scratch)
    out = scratch / "warm"
    code, _, b = run(out, *flags(ckpt, sha, rec), agent_factory=lambda: Agent(hidden=HIDDEN + 1))
    assert code == T.EXIT_INFRA
    status = json.loads((out / "STATUS.json").read_text(encoding="ascii"))
    assert "network layout" in status["error"]
    assert not (out / "training_record.json").exists() and not (out / "g46_init").exists()
    assert "state" not in stubbed and not (out / "skrl").exists()           # no fix installed, nothing trained


# ------------------------------------------------------------------ record validation / other checks
def test_record_block_is_checked_and_optional(scratch, stubbed):
    ckpt, sha, rec, _ = make_source(scratch)
    out = scratch / "warm"
    assert run(out, *flags(ckpt, sha, rec))[0] == T.EXIT_OK
    record = json.loads((out / "training_record.json").read_text(encoding="ascii"))
    R.validate(record)
    for key, value in (("exploratory", False), ("mode", "fresh"), ("sha256", "x"), ("modules_loaded", ["policy"]),
                       ("log_std_loaded", [float("nan")]), ("optimizer_lr_loaded", 0.0), ("run", {"loaded": True})):
        broken = json.loads(json.dumps(record))
        broken["init_checkpoint"][key] = value
        with pytest.raises(R.RecordError, match="init_checkpoint"):
            R.validate(broken)
    assert WS.RECORD_SCHEMA == R.SCHEMA
    assert R.OPTIONAL_RECORD_FIELDS == ("sa_rule",) and R.WARM_START_RECORD_FIELDS == ("init_checkpoint",)
    schema = R.schema_document()
    assert "init_checkpoint" in schema["properties"] and "init_checkpoint" not in schema["required"]
    assert schema["properties"]["init_checkpoint"]["properties"]["modules_loaded"]["const"] == list(WS.MODULES)


def test_g77e_completion_check_holds_with_a_loaded_scaler(scratch):
    """G77E.effective needs scaler_count_end > scaler_count_at_5pct: with a loaded count (737281) the scaler still
    grows by every update's batch, so the check holds as for a fresh run."""
    width = 10                                          # G77E logs 6 navigation dims + the rest
    agent = trained_agent(width=width)
    agent.act = lambda states, *args, **kwargs: None
    freeze = types.SimpleNamespace(warmup=0, frozen=False)
    clock = {"t": 0}
    stats = G77E.install(agent, scratch, lambda: clock["t"], freeze, 640)
    for t in range(32, 641, 32):
        clock["t"] = t
        agent.act(torch.zeros((4, width)))
        agent._update(t, 640)
    summary = stats.summary()
    fix = {"g77e_norm": summary, "learning_rate_log": {"scheduler": "KLAdaptiveLR"},
           "normaliser_freeze": {"frozen": False}}
    assert summary["scaler_count_at_5pct"] >= 737281.0 and G77E.effective(fix)
