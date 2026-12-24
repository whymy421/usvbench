"""G77 D22 evaluation launcher of the METHOD "PPO with memory" (part of the method, not of the task): runs a FROZEN
evaluator of ANY tree unchanged - the release v2.6.6 scripts/eval_v6_frozen.py for selection evaluations, the gate
tree v2.6.7 scripts/run_cell.py for gates - with the D22 memory hook (scripts/ppo_memory_g77s22.install_memory, the
SAME code the trainer installs) on the env that gymnasium.make returns, right after it is built and before the
evaluator wraps it for skrl (so the evaluator's networks are built with the 114-number observation and the checkpoint
loads; a policy of the other size fails to load = fails closed). Port of the D12 launcher + adapter
(tools_12_route/g77s12_eval_adapter.py) and the D20 recorder in one file (it lives in the hashed dev tree).

usage (the queue's "eval_wrap": ["{dev_tree}/scripts/g77s22_eval_launch.py", "--g77s22-arm", "<m|mr>",
                                 "--g77s22-script", "{script}", "{args}"]):
  python -B <dev tree>/scripts/g77s22_eval_launch.py --g77s22-arm A --g77s22-script <tree>/scripts/eval_v6_frozen.py ARGS
      evaluation mode: sys.path as for `python <evaluator>` (the evaluator's folder first, this folder removed);
      gymnasium.make wrapped; runpy.run_path(evaluator, run_name="__main__"); gymnasium.make restored afterwards.
  python -B <dev tree>/scripts/g77s22_eval_launch.py --g77s22-arm A --g77s22-script <tree>/scripts/run_cell.py ARGS
      cell mode (gates): that tree's run_cell.resolve_cell (unchanged, no simulator) plans the child command; ONLY its
      script is replaced: [python, <tree>/scripts/eval_v6_frozen.py, args] -> [python, <this file>, --g77s22-arm A,
      --g77s22-script <tree>/scripts/eval_v6_frozen.py, args]; the cell configuration is written as run_cell.main
      does (never overwriting) and the child is run.
SIDECAR <--out>.g77s22_hook.json (never overwritten): written when the hook is installed ('installed') and when the
env is closed ('closed', with the hook summary: calls, env reads, refused reads, worker record, encoding constants).
It names the release evaluator that wrote the certificate (path + sha256 = the release code that ran, the
certificate itself is the unmodified evaluator's), this launcher, the hook module, the worker, and the dev tree's
code-tree id: the extra inputs are the method's, recorded here, not in the certificate. A certificate of a D22 run
counts only with its sidecar in status 'closed' and the run's arm (queue key eval_sidecar_suffix).
A refusal before anything is started prints 'G77S22L-REFUSED <reason>' on stderr and exits 2.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True                              # the run_cell child is started without -B

import datetime  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402
import runpy  # noqa: E402
import subprocess  # noqa: E402

LAUNCHER_VERSION = "g77s22-eval-launch-v1"
LAUNCHER_PATH = Path(__file__).resolve()
SCRIPTS = LAUNCHER_PATH.parent
HOOK_PATH = SCRIPTS / "ppo_memory_g77s22.py"
FLAG_ARM = "--g77s22-arm"
FLAG_SCRIPT = "--g77s22-script"
OWN_PREFIX = "--g77s22"
EVAL_NAME = "eval_v6_frozen.py"
CELL_NAME = "run_cell.py"
SIDECAR_SUFFIX = ".g77s22_hook.json"
SCHEMA = "usvbench.g77s22_eval_hook/1"


class LaunchError(ValueError):
    """The launch is refused (nothing evaluated)."""


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def split_own(argv):
    """(arm, script, remaining arguments); both flags required once ('flag X' or 'flag=X'); other --g77s22* refused."""
    values = {FLAG_ARM: None, FLAG_SCRIPT: None}
    rest, argv, i = [], list(argv), 0
    while i < len(argv):
        token = argv[i]
        flag, sep, value = token.partition("=")
        if flag in values:
            if not sep:
                if i + 1 >= len(argv):
                    raise LaunchError("%s needs a value" % flag)
                value = argv[i + 1]
                i += 1
            if values[flag] is not None:
                raise LaunchError("%s given twice" % flag)
            if not str(value).strip():
                raise LaunchError("%s is empty" % flag)
            values[flag] = value
        elif token.startswith(OWN_PREFIX):
            raise LaunchError("unknown launcher flag %r" % token)
        else:
            rest.append(token)
        i += 1
    for flag in (FLAG_ARM, FLAG_SCRIPT):
        if values[flag] is None:
            raise LaunchError("%s is required" % flag)
    if values[FLAG_ARM] not in ("m", "mr"):
        raise LaunchError("%s must be m or mr (got %r)" % (FLAG_ARM, values[FLAG_ARM]))
    return values[FLAG_ARM], values[FLAG_SCRIPT], rest


def option_value(argv, flag):
    value = None
    for i, token in enumerate(argv):
        if token == flag and i + 1 < len(argv):
            value = argv[i + 1]
        elif token.startswith(flag + "="):
            value = token.split("=", 1)[1]
    return value


def _file(path, name):
    path = Path(path).resolve()
    if path.name != name or not path.is_file():
        raise LaunchError("%s must be an existing %s (got %s)" % (FLAG_SCRIPT, name, path))
    return path


def _same(entry, folder):
    try:
        return bool(entry) and Path(entry).resolve() == Path(folder).resolve()
    except (OSError, ValueError):
        return False


def _drop_from_path(folder):
    sys.path[:] = [entry for entry in sys.path if not _same(entry, folder)]


def load_hook():
    """ppo_memory_g77s22 of THIS folder, by file path (registered under its own name so its helpers resolve)."""
    spec = importlib.util.spec_from_file_location("ppo_memory_g77s22", str(HOOK_PATH))
    module = importlib.util.module_from_spec(spec)
    sys.modules["ppo_memory_g77s22"] = module
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve() != HOOK_PATH:
        raise LaunchError("the hook module was loaded from %s, not %s" % (module.__file__, HOOK_PATH))
    return module


def dev_tree_id():
    """(code-tree sha256 of the dev tree this launcher belongs to, error text)."""
    try:
        spec = importlib.util.spec_from_file_location("_g77s22_code_tree", str(SCRIPTS / "code_tree.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.manifest_from_tree(SCRIPTS.parent)[2], None
    except Exception as exc:  # noqa: BLE001 - recorded in the sidecar, never fatal for the evaluation
        return None, "%s: %s" % (type(exc).__name__, exc)


class Recorder:
    """Installs the hook on every env gymnasium.make returns and writes the sidecar."""

    def __init__(self, path, arm, argv, eval_script, hook_module):
        self.path, self.arm, self.argv, self.eval_script = Path(path), arm, list(argv), Path(eval_script)
        self.M = hook_module
        self.hooks, self.envs, self.status = [], [], "launched"
        self.tree_id, self.tree_error = dev_tree_id()

    def attach(self, env):
        base = getattr(env, "unwrapped", env)
        hook = self.M.install_memory(base, self.arm)          # fails closed off a hazard_nav journal env
        self.hooks.append(hook)
        self.envs.append(type(base).__name__)
        close = getattr(base, "close", None)
        me = self
        if callable(close):
            def closing(*args, **kwargs):
                if me.status != "closed":
                    me.write("closed")
                    hook.close()
                return close(*args, **kwargs)

            base.close = closing
        self.write("installed")
        return env

    def make_wrapper(self, original):
        me = self

        def make(*args, **kwargs):
            return me.attach(original(*args, **kwargs))

        make.g77s22_launcher = True
        return make

    def document(self):
        summaries, problems = [], []
        for hook in self.hooks:
            try:
                s = hook.summary()
                s["spaces"] = getattr(hook, "spaces", None)
                summaries.append(s)
                problems.extend(hook.problems() if self.status == "closed" else [])
            except Exception as exc:  # noqa: BLE001 - recorded
                problems.append("%s: %s" % (type(exc).__name__, exc))
        return {"schema": SCHEMA, "status": self.status, "utc": _utc(), "launcher_version": LAUNCHER_VERSION,
                "method": self.M.METHOD_NAME, "arm": self.arm, "g77s22_version": self.M.G77S22_VERSION,
                "hook_version": self.M.HOOK_VERSION,
                "evaluator": {"path": str(self.eval_script), "sha256": _sha256(self.eval_script),
                              "note": "the unmodified evaluator that wrote the certificate (release code that ran)"},
                "launcher": {"path": str(LAUNCHER_PATH), "sha256": _sha256(LAUNCHER_PATH)},
                "hook_module": {"path": str(HOOK_PATH), "sha256": _sha256(HOOK_PATH)},
                "worker": {"path": str(self.M.WORKER_PATH), "sha256": _sha256(self.M.WORKER_PATH)},
                "dev_tree": {"root": str(SCRIPTS.parent), "code_tree_sha256": self.tree_id, "error": self.tree_error},
                "argv": self.argv, "task": option_value(self.argv, "--task"), "out": option_value(self.argv, "--out"),
                "checkpoint": option_value(self.argv, "--checkpoint"), "envs": list(self.envs),
                "hooks": summaries, "hook_calls": sum(h.calls for h in self.hooks), "problems": problems,
                "obs_dim": self.M.OBS_DIM, "rule": self.M.RULE, "legitimacy": self.M.LEGITIMACY,
                "disclosure": self.M.DISCLOSURE}

    def write(self, status):
        self.status = status
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.document(), indent=1, sort_keys=True, allow_nan=False, default=str) + "\n",
                       encoding="ascii")
        os.replace(tmp, self.path)


def sidecar_path(rest):
    out = option_value(rest, "--out")
    if out is None:
        raise LaunchError("the hook evidence needs a place: the evaluator has no --out")
    path = Path(str(out) + SIDECAR_SUFFIX).resolve()
    if path.exists():
        raise LaunchError("sidecar %s exists (never overwritten)" % path)
    return path


def prepare_eval(script, rest):
    script = _file(script, EVAL_NAME)
    path = sidecar_path(rest)
    hook_module = load_hook()
    _drop_from_path(SCRIPTS)
    _drop_from_path(script.parent)
    sys.path.insert(0, str(script.parent))
    print("[g77s22_eval_launch] %s sha256=%s hook_sha256=%s script=%s sidecar=%s"
          % (LAUNCHER_VERSION, _sha256(LAUNCHER_PATH), _sha256(HOOK_PATH), script, path), file=sys.stderr)
    sys.stderr.flush()
    return script, path, hook_module


def run_eval(arm, script, rest, run_path=runpy.run_path):
    script, path, hook_module = prepare_eval(script, rest)
    recorder = Recorder(path, arm, rest, script, hook_module)
    gym = importlib.import_module("gymnasium")
    original = gym.make
    gym.make = recorder.make_wrapper(original)
    saved_argv = list(sys.argv)
    sys.argv = [str(script)] + list(rest)
    try:
        run_path(str(script), run_name="__main__")
    finally:
        gym.make = original
        sys.argv = saved_argv
        if recorder.hooks and recorder.status != "closed":
            recorder.write("ended-without-close")
            for hook in recorder.hooks:
                hook.close()
    return recorder


def cell_command(resolved, arm, scripts):
    configuration = resolved["configuration"]
    command = [str(token) for token in resolved["command"]]
    evaluator = Path(scripts) / EVAL_NAME
    if configuration.get("controller") != "ppo" or configuration.get("evaluator") != EVAL_NAME:
        raise LaunchError("the D22 launcher evaluates PPO cells (%s) only (got controller %r, evaluator %r)"
                          % (EVAL_NAME, configuration.get("controller"), configuration.get("evaluator")))
    if len(command) < 2 or Path(command[1]).resolve() != evaluator.resolve():
        raise LaunchError("run_cell planned %r, not %s" % (command[1:2], evaluator))
    if [token for token in command[2:] if token.startswith(OWN_PREFIX)]:
        raise LaunchError("run_cell planned --g77s22* arguments: %r" % command[2:])
    return [command[0], str(LAUNCHER_PATH), FLAG_ARM, arm, FLAG_SCRIPT, command[1]] + command[2:]


def run_cell_mode(arm, script, rest, run=subprocess.run):
    script = _file(script, CELL_NAME)
    _drop_from_path(SCRIPTS)
    _drop_from_path(script.parent)
    sys.path.insert(0, str(script.parent))
    run_cell = importlib.import_module("run_cell")
    if Path(run_cell.__file__).resolve() != script:
        raise LaunchError("run_cell was loaded from %s, not %s" % (run_cell.__file__, script))
    parser = run_cell.parser_for_cell()
    args = parser.parse_args(rest)
    try:
        resolved = run_cell.resolve_cell(args)
        command = cell_command(resolved, arm, script.parent)
        if args.dry_run:
            printable = {key: value for key, value in resolved.items() if key != "cell_config_bytes"}
            printable.update(command=command, command_display=subprocess.list2cmdline(command),
                             g77s22_launcher=LAUNCHER_VERSION)
            print(json.dumps(printable, indent=2, sort_keys=True, allow_nan=False))
            return 0
        cell_path = Path(resolved["cell_config_path"])
        side = Path(str(Path(args.out).resolve()) + SIDECAR_SUFFIX)
        for path in (args.out, cell_path, side):
            if Path(path).exists():
                raise LaunchError("refusing to overwrite existing file: " + str(path))
        cell_path.parent.mkdir(parents=True, exist_ok=True)
        with cell_path.open("xb") as stream:
            stream.write(resolved["cell_config_bytes"])
        return run(command, check=False).returncode
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        arm, script, rest = split_own(argv)
        name = Path(script).name
        if name == CELL_NAME:
            return run_cell_mode(arm, script, rest)
        if name != EVAL_NAME:
            raise LaunchError("%s must be %s or %s (got %s)" % (FLAG_SCRIPT, EVAL_NAME, CELL_NAME, script))
        _file(script, EVAL_NAME)
        sidecar_path(rest)                                  # refusals before the evaluator starts
    except LaunchError as exc:
        print("G77S22L-REFUSED %s" % exc, file=sys.stderr)
        return 2
    run_eval(arm, script, rest)                             # deliberately outside the try (the evaluator's errors)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
