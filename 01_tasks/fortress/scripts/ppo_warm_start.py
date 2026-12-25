"""Warm start (owner decision 2026-12-06): initialise a NEW PPO training run from a previous run's FINAL checkpoint.

Switches (CLI of scripts/train_journal_ppo.py; all three together or none - a partial set is refused):
  --init-checkpoint PATH          the source skrl whole-agent checkpoint (agent_<budget>.pt or its copy final.pt)
  --init-checkpoint-sha256 HEX    its SHA-256 (must equal the file AND the source record's final_checkpoint.sha256)
  --init-source-record PATH       the source run's training_record.json (status must be 'completed')
Without them NOTHING here runs: no preflight block, no ppo_fix entry, no record field (fresh-run behaviour and files
unchanged).

What is loaded (owner decision 1): ALL FIVE checkpoint modules of the skrl PPO agent (skrl 1.4.3 whole-agent format,
agents/torch/base.py write_checkpoint: {name: module.state_dict()} over agent.checkpoint_modules): policy and value
(one shared network in the journal yaml, separate: False, so their state dicts are the same), optimizer (Adam state;
torch Optimizer.load_state_dict restores the saved param-group lr, so the yaml KLAdaptiveLR continues from the saved
rate), state_preprocessor and value_preprocessor (RunningStandardScaler mean / variance / count). The value head is
not reset; the learned log-std is kept as loaded.

Preflight (fail closed, TrainingRefusal, nothing written): the three flags together; the file's SHA-256 = the flag =
the source record's final_checkpoint.sha256 (= its source_sha256); the source record's schema is the training record
schema and its status 'completed'; the checkpoint holds exactly the five modules; every floating tensor / number in
it is finite (train_journal_ppo._finite_state); every input width of the checkpoint (a11_eval_policy_io.
checkpoint_input_widths: state_preprocessor, policy, value) is one width, and the plan's A11 obs_dim when the plan
knows it (hazard_nav; other families read their base width from the env at install, checked at the run).
Run (train_journal_ppo.run_training, right after the A11 width check and BEFORE install_g44 / G77* / G46.save_init):
the file hash again; the agent's checkpoint_modules are exactly the five; LAYOUT check against the freshly built
agent (every model / preprocessor state-dict key, shape and dtype; the optimizer's groups, their sizes and
hyperparameters except lr, the Adam moment shapes per parameter); load_state_dict of every module (NOT skrl
agent.load, which also switches the models to eval mode: the training flags of the fresh agent are kept, and
restored after the load); then the agent's state must equal the source (post-load check), and G46's
g46_init/agent_0.pt (saved after every install, as for a fresh run) must equal the source too: for a warm start that
file holds the LOADED source state, not an untrained agent. Any problem at the run is an error before training
(STATUS.json, no record). The block (plan 'init_checkpoint', ppo_fix.json 'init_checkpoint', training record
'init_checkpoint') marks the run as warm-started and exploratory.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

WARM_VERSION = "warm-start-v1"
MODE = "warm_start_all_modules"
MODULES = ("policy", "value", "optimizer", "state_preprocessor", "value_preprocessor")
TORCH_MODULES = ("policy", "value", "state_preprocessor", "value_preprocessor")
CLI_CHECKPOINT = "--init-checkpoint"
CLI_SHA = "--init-checkpoint-sha256"
CLI_RECORD = "--init-source-record"
CLI_SELECTED = "--init-selected"                      # 2026-12-22: a mid-run checkpoint chosen by the validation
RECORD_SCHEMA = "usvbench.ppo_training_record/1"      # = ppo_training_record.SCHEMA (tested)
LR_KEYS_EXEMPT = ("lr", "params")                     # optimizer group keys allowed to differ from the fresh agent
G46_INIT_HOLDS = ("the LOADED source state (warm start): g46_init/agent_0.pt is saved after the load, so it is the "
                  "source checkpoint's modules, not an untrained agent")
RULE = ("warm start: all five skrl checkpoint modules (policy, value, optimizer, state_preprocessor, "
        "value_preprocessor) of the source run's final checkpoint are loaded into the freshly built agent before any "
        "trainer fix is installed; the optimizer's saved learning rate continues under the yaml KLAdaptiveLR; the "
        "value head and the learned log-std are kept as loaded; results are exploratory")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class WarmStartError(ValueError):
    """A warm-start rule refuses the run (preflight: TrainingRefusal; run: an error before training)."""


# ------------------------------------------------------------------ CLI
def add_arguments(parser):
    parser.add_argument(CLI_CHECKPOINT, dest="init_checkpoint", default=None, metavar="PATH",
                        help="warm start: the source run's final skrl checkpoint (all five modules are loaded); needs "
                             "%s and %s; preflight block 'init_checkpoint'" % (CLI_SHA, CLI_RECORD))
    parser.add_argument(CLI_SHA, dest="init_checkpoint_sha256", default=None, metavar="HEX",
                        help="warm start: SHA-256 of %s (= the file = the source record's final_checkpoint.sha256)"
                             % CLI_CHECKPOINT)
    parser.add_argument(CLI_RECORD, dest="init_source_record", default=None, metavar="PATH",
                        help="warm start: the source run's training_record.json (status completed)")
    parser.add_argument(CLI_SELECTED, dest="init_selected", default="off", choices=("off", "on"),
                        help="warm start: on = the checkpoint is one of the source record's saved checkpoints (the one the "
                             "validation chose), not its final one; off (default) = the final checkpoint only")


def given(args):
    """The warm-start flags given ({dest: value} of the non-None ones)."""
    out = {}
    for dest in ("init_checkpoint", "init_checkpoint_sha256", "init_source_record"):
        value = getattr(args, dest, None)
        if value is not None:
            out[dest] = value
    return out


def check_args(args):
    """True with all three flags, False with none; refuses a partial set."""
    have = given(args)
    if not have:
        if getattr(args, "init_selected", "off") == "on":
            raise WarmStartError("%s on only together with %s, %s and %s" % (CLI_SELECTED, CLI_CHECKPOINT, CLI_SHA, CLI_RECORD))
        return False
    if len(have) != 3:
        missing = [flag for flag, dest in ((CLI_CHECKPOINT, "init_checkpoint"), (CLI_SHA, "init_checkpoint_sha256"),
                                           (CLI_RECORD, "init_source_record")) if dest not in have]
        raise WarmStartError("warm start needs %s, %s and %s together; missing %s"
                             % (CLI_CHECKPOINT, CLI_SHA, CLI_RECORD, ", ".join(missing)))
    return True


# ------------------------------------------------------------------ helpers
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checkpoint(path, torch_module=None):
    """The checkpoint dict, read on the CPU (weights only where torch supports it)."""
    if torch_module is None:
        import torch as torch_module
    try:
        try:
            return torch_module.load(str(path), map_location="cpu", weights_only=True)
        except TypeError:                                   # torch without weights_only
            return torch_module.load(str(path), map_location="cpu")
    except Exception as exc:  # noqa: BLE001 - any unreadable file is one answer
        raise WarmStartError("init checkpoint %s is not readable as a torch checkpoint (%s: %s)"
                             % (path, type(exc).__name__, str(exc)[:200])) from None


def _floats(tensor):
    return [float(v) for v in tensor.detach().reshape(-1).to("cpu").tolist()]


def _number(value):
    return float(value.item()) if hasattr(value, "item") else float(value)


def log_std_key(policy_state):
    """The policy's log-std parameter name (skrl GaussianMixin models of the runner: 'log_std_parameter')."""
    keys = [k for k in policy_state if str(k).endswith("log_std_parameter")]
    if not keys:
        keys = [k for k in policy_state if "log_std" in str(k)]
    if len(keys) != 1:
        raise WarmStartError("the init checkpoint's policy has %d log-std parameters (%s), expected one"
                             % (len(keys), keys))
    return keys[0]


def checkpoint_facts(state, finite):
    """Shape of a skrl whole-agent checkpoint + the values stamped in the block; refuses anything else."""
    if not isinstance(state, dict):
        raise WarmStartError("the init checkpoint is not a skrl whole-agent checkpoint dict")
    if set(state) != set(MODULES):
        raise WarmStartError("the init checkpoint holds modules %s, a warm start loads exactly %s"
                             % (sorted(state), list(MODULES)))
    for name in MODULES:
        if not isinstance(state[name], dict):
            raise WarmStartError("init checkpoint module %s is not a state dict" % name)
        if not finite(state[name]):
            raise WarmStartError("init checkpoint module %s holds a non-finite value" % name)
    optim = state["optimizer"]
    groups = optim.get("param_groups")
    if not isinstance(groups, list) or not groups or not isinstance(optim.get("state"), dict):
        raise WarmStartError("the init checkpoint's optimizer state has no param_groups / state")
    lrs = sorted({_number(g.get("lr")) for g in groups})
    if len(lrs) != 1 or not (lrs[0] > 0.0 and math.isfinite(lrs[0])):
        raise WarmStartError("the init checkpoint's optimizer groups carry learning rates %s (one positive value "
                             "expected)" % lrs)
    initial = groups[0].get("initial_lr")
    key = log_std_key(state["policy"])
    counts = {}
    for name in ("state_preprocessor", "value_preprocessor"):
        count = state[name].get("current_count")
        if count is None or not hasattr(state[name].get("running_mean"), "numel"):
            raise WarmStartError("init checkpoint module %s is not a RunningStandardScaler state "
                                 "(running_mean / current_count)" % name)
        counts[name] = _number(count)
    log_std = _floats(state["policy"][key])
    return {"log_std_key": key, "log_std_loaded": log_std, "std_loaded": [math.exp(v) for v in log_std],
            "optimizer_lr_loaded": lrs[0], "optimizer_initial_lr_loaded": None if initial is None else _number(initial),
            "optimizer_param_count": sum(len(g.get("params", ())) for g in groups),
            "state_preprocessor_count_loaded": counts["state_preprocessor"],
            "value_preprocessor_count_loaded": counts["value_preprocessor"]}


def _read_record(path):
    path = Path(path)
    if not path.is_file():
        raise WarmStartError("source record %s is missing" % path)
    data = path.read_bytes()
    try:
        record = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise WarmStartError("source record %s is not JSON (%s)" % (path, exc)) from None
    if not isinstance(record, dict):
        raise WarmStartError("source record %s is not a JSON object" % path)
    return record, hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ preflight
def preflight_block(args, *, finite, obs_dim=None):
    """The plan's 'init_checkpoint' block, or None without the flags (raises WarmStartError)."""
    if not check_args(args):
        return None
    sha = str(args.init_checkpoint_sha256).strip().lower()
    if not _SHA.match(sha):
        raise WarmStartError("%s must be 64 hex digits (got %r)" % (CLI_SHA, args.init_checkpoint_sha256))
    path = Path(args.init_checkpoint)
    if not path.is_file():
        raise WarmStartError("init checkpoint %s is missing" % path)
    have = file_sha256(path)
    if have != sha:
        raise WarmStartError("init checkpoint %s has sha256 %s, %s says %s" % (path, have, CLI_SHA, sha))
    record_path = Path(args.init_source_record)
    record, record_sha = _read_record(record_path)
    if record.get("schema") != RECORD_SCHEMA:
        raise WarmStartError("source record %s has schema %r, not %s" % (record_path, record.get("schema"),
                                                                         RECORD_SCHEMA))
    if record.get("status") != "completed":
        raise WarmStartError("source record %s has status %r: only a completed run's final checkpoint warm-starts "
                             "a run" % (record_path, record.get("status")))
    final = record.get("final_checkpoint")
    chosen = None
    if getattr(args, "init_selected", "off") == "on":     # a saved checkpoint of the completed run instead of the final one
        chosen = [c for c in record.get("checkpoints") or [] if str(c.get("sha256", "")).lower() == sha]
        if len(chosen) != 1:
            raise WarmStartError("%s %s is not one of the source record's %d saved checkpoints"
                                 % (CLI_SHA, sha, len(record.get("checkpoints") or [])))
        chosen = chosen[0]
        final = {"sha256": sha, "source_sha256": sha, "source_path": chosen.get("path")}
    if not isinstance(final, dict) or str(final.get("sha256", "")).lower() != sha:
        raise WarmStartError("%s %s is not the source record's final_checkpoint.sha256 (%s)"
                             % (CLI_SHA, sha, None if not isinstance(final, dict) else final.get("sha256")))
    if str(final.get("source_sha256", "")).lower() != sha:
        raise WarmStartError("the source record's final_checkpoint.source_sha256 %r differs from its sha256 %s"
                             % (final.get("source_sha256"), sha))
    if record.get("completed_timesteps") != record.get("budget_timesteps"):
        raise WarmStartError("the source record stopped at timestep %r of %r"
                             % (record.get("completed_timesteps"), record.get("budget_timesteps")))
    facts = checkpoint_facts(load_checkpoint(path), finite)
    import a11_eval_policy_io as EIO                      # lazy: torch only when a warm start is asked for
    try:
        widths = EIO.checkpoint_input_widths(path)
    except EIO.A11EvalError as exc:
        raise WarmStartError(str(exc)) from None
    if set(widths) != {"state_preprocessor", "policy", "value"} or len(set(widths.values())) != 1:
        raise WarmStartError("the init checkpoint's input widths %s are not one width over the state preprocessor, "
                             "policy and value" % widths)
    width = int(widths["state_preprocessor"])
    if obs_dim is not None and int(obs_dim) != width:
        raise WarmStartError("the init checkpoint takes %d observation numbers, this run builds %d"
                             % (width, int(obs_dim)))
    release = record.get("release")
    block = {"version": WARM_VERSION, "mode": MODE, "exploratory": True, "rule": RULE,
             "path": str(path.resolve()), "sha256": sha,
             "source_record_path": str(record_path.resolve()), "source_record_sha256": record_sha,
             "source_run": record_path.resolve().parent.name, "source_journal_id": record.get("journal_id"),
             "source_vessel": record.get("vessel"), "source_training_seed": record.get("training_seed"),
             "source_code_tree_sha256": record.get("code_tree_sha256"),
             "source_release_id": release.get("release_id") if isinstance(release, dict) else None,
             "source_final_timestep": record.get("completed_timesteps"), "source_status": record.get("status"),
             "source_final_path": final.get("source_path"),
             "modules_loaded": list(MODULES), "obs_width": width, "input_widths": dict(sorted(widths.items())),
             "g46_init_holds": G46_INIT_HOLDS}
    if chosen is not None:                                # absent with a final checkpoint: the block is unchanged
        block["source_selected_timestep"] = int(chosen["timestep"])
    block.update(facts)
    return block


# ------------------------------------------------------------------ run
def _as_list(value):
    return [_as_list(v) for v in value] if isinstance(value, (list, tuple)) else value


def same_state(source, loaded, subset=False, where="", torch_module=None):
    """Problems (empty = equal) between a source state object and the loaded one; tensors exactly (shape, dtype,
    values, on the CPU); ``subset``: dict keys of the source only (torch may add group defaults on load)."""
    if torch_module is None:
        import torch as torch_module
    if isinstance(source, torch_module.Tensor) or isinstance(loaded, torch_module.Tensor):
        if not (isinstance(source, torch_module.Tensor) and isinstance(loaded, torch_module.Tensor)):
            # a tensor saved as a number (or back) - compare the values
            try:
                return [] if _number(source) == _number(loaded) else ["%s: %r != %r" % (where, source, loaded)]
            except (TypeError, ValueError):
                return ["%s: tensor vs %s" % (where, type(loaded if isinstance(source, torch_module.Tensor)
                                                          else source).__name__)]
        a, b = source.detach().to("cpu"), loaded.detach().to("cpu")
        if a.shape != b.shape or a.dtype != b.dtype or not torch_module.equal(a, b):
            return ["%s: tensor differs (shape %s / %s, dtype %s / %s)" % (where, tuple(a.shape), tuple(b.shape),
                                                                          a.dtype, b.dtype)]
        return []
    if isinstance(source, dict):
        if not isinstance(loaded, dict):
            return ["%s: dict vs %s" % (where, type(loaded).__name__)]
        keys = set(source) if subset else set(source) | set(loaded)
        out = []
        for key in sorted(keys, key=str):
            if key not in source or key not in loaded:
                out.append("%s.%s: present only in the %s" % (where, key, "source" if key in source else "agent"))
                continue
            out += same_state(source[key], loaded[key], subset, "%s.%s" % (where, key), torch_module)
        return out
    if isinstance(source, (list, tuple)):
        if not isinstance(loaded, (list, tuple)) or len(source) != len(loaded):
            return ["%s: sequence differs" % where]
        out = []
        for i, (a, b) in enumerate(zip(source, loaded)):
            out += same_state(a, b, subset, "%s[%d]" % (where, i), torch_module)
        return out
    return [] if _as_list(source) == _as_list(loaded) else ["%s: %r != %r" % (where, source, loaded)]


def layout_problems(modules, state, torch_module):
    """The source checkpoint against the FRESH agent's modules: state-dict keys, shapes and dtypes; optimizer groups,
    sizes, hyperparameters (all but lr) and the moment shapes of every parameter."""
    out = []
    for name in TORCH_MODULES:
        fresh = modules[name].state_dict()
        src = state[name]
        if list(fresh) != list(src):
            out.append("%s: state-dict keys differ (agent %s, checkpoint %s)" % (name, list(fresh), list(src)))
            continue
        for key in fresh:
            a, b = fresh[key], src[key]
            if not (isinstance(a, torch_module.Tensor) and isinstance(b, torch_module.Tensor)):
                out.append("%s.%s: not a tensor" % (name, key))
            elif tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
                out.append("%s.%s: agent %s %s, checkpoint %s %s" % (name, key, tuple(a.shape), a.dtype,
                                                                     tuple(b.shape), b.dtype))
    optim = modules["optimizer"]
    fresh_groups = optim.state_dict()["param_groups"]
    src_groups = state["optimizer"]["param_groups"]
    if len(fresh_groups) != len(src_groups):
        return out + ["optimizer: %d param groups in the agent, %d in the checkpoint"
                      % (len(fresh_groups), len(src_groups))]
    params = [p for group in optim.param_groups for p in group["params"]]
    for i, (fg, sg) in enumerate(zip(fresh_groups, src_groups)):
        if len(fg["params"]) != len(sg.get("params", ())):
            out.append("optimizer group %d: %d parameters in the agent, %d in the checkpoint"
                       % (i, len(fg["params"]), len(sg.get("params", ()))))
        for key in sorted(set(fg) & set(sg)):
            if key in LR_KEYS_EXEMPT:
                continue
            if _as_list(fg[key]) != _as_list(sg[key]):
                out.append("optimizer group %d: %s = %r in the agent, %r in the checkpoint"
                           % (i, key, fg[key], sg[key]))
    order = [index for group in src_groups for index in group.get("params", ())]
    for index, param in zip(order, params):
        moments = state["optimizer"]["state"].get(index, {})
        for key in ("exp_avg", "exp_avg_sq"):
            value = moments.get(key)
            if value is not None and tuple(value.shape) != tuple(param.shape):
                out.append("optimizer state %s.%s: shape %s, parameter %s" % (index, key, tuple(value.shape),
                                                                              tuple(param.shape)))
    return out


class Loaded:
    """The run side of a warm start: load_into_agent() then check_saved_init(); summary() = block + evidence."""

    def __init__(self, block):
        self.block = dict(block)
        self.evidence = {"loaded": False}

    def summary(self):
        return dict(self.block, run=dict(self.evidence))

    def check_saved_init(self, init, out, torch_module):
        """G46's g46_init/agent_0.pt (saved after every install) must hold the source state (this run's start)."""
        path = Path(out) / init["path"]
        saved = load_checkpoint(path, torch_module)
        state = load_checkpoint(self.block["path"], torch_module)
        bad = []
        if not isinstance(saved, dict) or set(saved) != set(MODULES):
            bad.append("modules %s" % (sorted(saved) if isinstance(saved, dict) else type(saved).__name__))
        else:
            for name in MODULES:
                bad += same_state(state[name], saved[name], subset=(name == "optimizer"), where=name,
                                  torch_module=torch_module)
        self.evidence["g46_init"] = {"path": init["path"], "sha256": init["sha256"], "equals_source": not bad,
                                     "holds": G46_INIT_HOLDS}
        if bad:
            raise WarmStartError("g46_init/agent_0.pt is not the loaded source state: %s" % "; ".join(bad[:5]))
        return self.evidence["g46_init"]


def load_into_agent(agent, block, torch_module, *, finite, obs_dim=None):
    """Load the five modules of the block's checkpoint into the freshly built skrl agent (fail closed)."""
    path = Path(block["path"])
    if not path.is_file() or file_sha256(path) != block["sha256"]:
        raise WarmStartError("init checkpoint %s is missing or changed since the preflight (sha256 %s expected)"
                             % (path, block["sha256"]))
    state = load_checkpoint(path, torch_module)
    facts = checkpoint_facts(state, finite)
    for key, value in facts.items():
        if block.get(key) != value:
            raise WarmStartError("init checkpoint fact %s = %r differs from the preflight block %r"
                                 % (key, value, block.get(key)))
    modules = dict(getattr(agent, "checkpoint_modules", None) or {})
    if set(modules) != set(MODULES):
        raise WarmStartError("the agent's checkpoint modules are %s, a warm start loads exactly %s"
                             % (sorted(modules), list(MODULES)))
    if obs_dim is not None and int(obs_dim) != int(block["obs_width"]):
        raise WarmStartError("the agent takes %d observation numbers, the init checkpoint %d"
                             % (int(obs_dim), int(block["obs_width"])))
    problems = layout_problems(modules, state, torch_module)
    if problems:
        raise WarmStartError("the init checkpoint's network layout differs from the freshly built agent: %s"
                             % "; ".join(problems[:8]))
    shared = modules["policy"] is modules["value"]
    if shared:
        diff = same_state(state["policy"], state["value"], where="policy/value", torch_module=torch_module)
        if diff:
            raise WarmStartError("the agent shares one policy / value network but the checkpoint's policy and value "
                                 "states differ: %s" % "; ".join(diff[:5]))
    flags = {name: bool(modules[name].training) for name in TORCH_MODULES
             if isinstance(getattr(modules[name], "training", None), bool)}
    for name in MODULES:                                       # skrl agent.load without its eval() switch
        modules[name].load_state_dict(state[name])
    for name, flag in flags.items():                           # the fresh agent's training flags, as before
        modules[name].train(flag)
    bad = []
    for name in MODULES:
        bad += same_state(state[name], modules[name].state_dict(), subset=(name == "optimizer"), where=name,
                          torch_module=torch_module)
    optimizer = getattr(agent, "optimizer", modules["optimizer"])
    if optimizer is not modules["optimizer"]:
        bad.append("agent.optimizer is not checkpoint_modules['optimizer']")
    lr = _number(optimizer.param_groups[0]["lr"])
    if lr != block["optimizer_lr_loaded"]:
        bad.append("optimizer lr after the load %r, saved %r" % (lr, block["optimizer_lr_loaded"]))
    if not all(finite(modules[name].state_dict()) for name in MODULES):
        bad.append("non-finite agent state after the load")
    if bad:
        raise WarmStartError("the agent's state after the load is not the init checkpoint: %s" % "; ".join(bad[:5]))
    policy = modules["policy"].state_dict()
    loaded = Loaded(block)
    loaded.evidence = {
        "loaded": True, "post_load_equal": True, "layout_checked": True, "shared_policy_value": shared,
        "modules_loaded": list(MODULES), "loader": "load_state_dict per checkpoint module (skrl agent.load without "
                                                   "its eval() switch)",
        "training_flags_kept": dict(sorted(flags.items())), "optimizer_lr_after_load": lr,
        "log_std_after_load": _floats(policy[block["log_std_key"]]),
        "state_preprocessor_count_after_load": _number(modules["state_preprocessor"].state_dict()["current_count"]),
        "obs_dim_checked": None if obs_dim is None else int(obs_dim)}
    return loaded


def effective(fix):
    """Completion check: the five modules were loaded and verified, and g46_init holds the source state."""
    blk = fix.get("init_checkpoint") or {}
    run = blk.get("run") or {}
    return bool(run.get("loaded") and run.get("post_load_equal")
                and (run.get("g46_init") or {}).get("equals_source") is True)


# ------------------------------------------------------------------ record
def check_record_block(value):
    """Errors of a training record's 'init_checkpoint' block (empty list = well formed)."""
    if not isinstance(value, dict):
        return ["init_checkpoint is not an object"]
    out = []
    if value.get("mode") != MODE:
        out.append("init_checkpoint.mode must be %s" % MODE)
    if value.get("version") != WARM_VERSION:
        out.append("init_checkpoint.version must be %s" % WARM_VERSION)
    if value.get("exploratory") is not True:
        out.append("init_checkpoint.exploratory must be true (warm-started results are exploratory)")
    for key in ("sha256", "source_record_sha256"):
        if not isinstance(value.get(key), str) or not _SHA.match(value[key]):
            out.append("init_checkpoint.%s must be a SHA-256" % key)
    for key in ("path", "source_record_path"):
        if not isinstance(value.get(key), str) or not value[key]:
            out.append("init_checkpoint.%s required" % key)
    if value.get("source_status") != "completed":
        out.append("init_checkpoint.source_status must be completed")
    if value.get("modules_loaded") != list(MODULES):
        out.append("init_checkpoint.modules_loaded must be %s" % list(MODULES))
    log_std = value.get("log_std_loaded")
    if not isinstance(log_std, list) or not log_std or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in log_std):
        out.append("init_checkpoint.log_std_loaded must be a list of finite numbers")
    for key in ("optimizer_lr_loaded", "state_preprocessor_count_loaded"):
        v = value.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            out.append("init_checkpoint.%s must be a positive finite number" % key)
    if type(value.get("obs_width")) is not int or value["obs_width"] <= 0:
        out.append("init_checkpoint.obs_width must be a positive integer")
    run = value.get("run")
    if not isinstance(run, dict) or run.get("loaded") is not True or run.get("post_load_equal") is not True:
        out.append("init_checkpoint.run must state the verified load")
    elif (run.get("g46_init") or {}).get("equals_source") is not True:
        out.append("init_checkpoint.run.g46_init must equal the source")
    return out
