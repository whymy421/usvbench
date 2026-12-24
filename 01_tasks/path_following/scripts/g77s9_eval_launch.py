"""G77 step 9 evaluation launcher: the FROZEN scripts/eval_v6_frozen.py, byte-identical, with the step-9 next-target
observation hook (ppo_harbour_g77s9.install_next_target, the SAME code the trainer installs) on the env that
gymnasium.make returns. For harbour PPO policies trained with --g77s9-next-target only (they observe 3 extra numbers,
channels 46-48; paper disclosure).

usage:
  python -B scripts/g77s9_eval_launch.py [--g77s9-sidecar PATH] <every eval_v6_frozen.py argument>
      sys.argv becomes [<scripts>/eval_v6_frozen.py, <the arguments without --g77s9-*>] (so the evaluator's
      argv[0] check against a run_cell configuration, eval_protocol.check_cell_config, sees eval_v6_frozen.py),
      gymnasium.make is wrapped (the hook is installed on env.unwrapped right after the env is built,
      eval_v6_frozen.py:176, before its first reset, :219), then runpy.run_path(eval_v6_frozen.py,
      run_name="__main__"). gymnasium.make is restored afterwards.
  python -B scripts/g77s9_eval_launch.py --g77s9-run-cell [--g77s9-sidecar PATH] <every run_cell.py argument>
      run_cell.py launches the evaluator as a CHILD process ([--python, <scripts>/eval_v6_frozen.py, ...],
      run_cell.py:490-497, :542). This mode resolves the cell with run_cell.resolve_cell (unchanged, no simulator),
      replaces ONLY the script path of the child command by this launcher (the evaluator arguments, the cell
      configuration and its SHA-256 stay exactly as run_cell planned them), writes the cell configuration as
      run_cell.main does (never overwriting) and runs the child.
Sidecar (evidence that the hook was installed): <--out>.g77s9_hook.json unless --g77s9-sidecar is given; written
when the hook is installed (status 'installed') and again when the env is closed (eval_v6_frozen.py:454, status
'closed', with the hook's call count); version, module / launcher / evaluator SHA-256, argv. An existing sidecar is
never overwritten. No --out and no --g77s9-sidecar is refused.
"""
from __future__ import annotations

import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import ppo_harbour_g77s9 as G77S9  # noqa: E402

LAUNCHER_VERSION = "g77s9-eval-launch-v1"
LAUNCHER_PATH = Path(__file__).resolve()
EVAL_SCRIPT = SCRIPTS / "eval_v6_frozen.py"
SIDECAR_SCHEMA = "usvbench.g77s9_eval_hook/1"
SIDECAR_SUFFIX = ".g77s9_hook.json"
FLAG_SIDECAR = "--g77s9-sidecar"
FLAG_RUN_CELL = "--g77s9-run-cell"


class LaunchError(ValueError):
    """The launch is refused (nothing evaluated)."""


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_own(argv):
    """(sidecar path or None, run-cell mode, the remaining arguments); unknown --g77s9-* flags are refused."""
    rest, sidecar, cell = [], None, False
    argv = list(argv)
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == FLAG_RUN_CELL:
            cell = True
        elif token == FLAG_SIDECAR:
            if i + 1 >= len(argv):
                raise LaunchError("%s needs a path" % FLAG_SIDECAR)
            sidecar = argv[i + 1]
            i += 1
        elif token.startswith(FLAG_SIDECAR + "="):
            sidecar = token.split("=", 1)[1]
        elif token.startswith("--g77s9"):
            raise LaunchError("unknown launcher flag %r" % token)
        else:
            rest.append(token)
        i += 1
    if sidecar is not None and not str(sidecar).strip():
        raise LaunchError("%s is empty" % FLAG_SIDECAR)
    return sidecar, cell, rest


def option_value(argv, flag):
    """The last value of ``flag`` (``flag X`` or ``flag=X``) in argv, or None."""
    value = None
    for i, token in enumerate(argv):
        if token == flag and i + 1 < len(argv):
            value = argv[i + 1]
        elif token.startswith(flag + "="):
            value = token.split("=", 1)[1]
    return value


def sidecar_path(rest, sidecar=None):
    if sidecar is not None:
        path = Path(sidecar)
    else:
        out = option_value(rest, "--out")
        if out is None:
            raise LaunchError("the hook evidence needs a place: give the evaluator --out or %s" % FLAG_SIDECAR)
        path = Path(str(out) + SIDECAR_SUFFIX)
    path = path.resolve()
    if path.exists():
        raise LaunchError("sidecar %s exists (never overwritten)" % path)
    return path


def _utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Recorder:
    """Installs the hook on every env gymnasium.make returns and writes the sidecar."""

    def __init__(self, path, argv, eval_script):
        self.path, self.argv, self.eval_script = Path(path), list(argv), Path(eval_script)
        self.hooks = []
        self.envs = []
        self.status = "launched"

    def attach(self, env):
        base = getattr(env, "unwrapped", env)
        hook = G77S9.install_next_target(base)                # fails closed off the journal harbour env
        self.hooks.append(hook)
        self.envs.append(type(base).__name__)
        close = getattr(base, "close", None)
        me = self
        if callable(close):
            def closing(*args, **kwargs):
                if me.status != "closed":                       # once (a later __del__ close is not re-recorded)
                    me.write("closed")
                return close(*args, **kwargs)

            base.close = closing
        self.write("installed")
        return env

    def make_wrapper(self, original):
        me = self

        def make(*args, **kwargs):
            return me.attach(original(*args, **kwargs))

        make.g77s9_launcher = True
        return make

    def document(self):
        return {"schema": SIDECAR_SCHEMA, "status": self.status, "utc": _utc(), "launcher_version": LAUNCHER_VERSION,
                "g77s9_version": G77S9.G77S9_VERSION, "hook_version": G77S9.HOOK_VERSION,
                "module": {"path": str(G77S9.MODULE_PATH), "sha256": G77S9.module_sha256()},
                "launcher": {"path": str(LAUNCHER_PATH), "sha256": _sha256(LAUNCHER_PATH)},
                "evaluator": {"path": str(self.eval_script), "sha256": _sha256(self.eval_script)},
                "argv": self.argv, "task": option_value(self.argv, "--task"), "out": option_value(self.argv, "--out"),
                "checkpoint": option_value(self.argv, "--checkpoint"), "envs": list(self.envs),
                "hooks": [h.summary() for h in self.hooks], "obs_slice": list(G77S9.NEXT_SLICE),
                "rule": G77S9.RULE_NEXT_TARGET, "disclosure": G77S9.DISCLOSURE}

    def write(self, status):
        self.status = status
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.document(), indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="ascii")
        os.replace(tmp, self.path)


def run_eval(argv, eval_script=EVAL_SCRIPT, run_path=runpy.run_path):
    """Evaluation mode (see the module docstring); returns the Recorder."""
    sidecar, cell, rest = split_own(argv)
    if cell:
        raise LaunchError("%s is the run_cell mode (main)" % FLAG_RUN_CELL)
    recorder = Recorder(sidecar_path(rest, sidecar), rest, eval_script)
    gym = importlib.import_module("gymnasium")
    original = gym.make
    gym.make = recorder.make_wrapper(original)
    saved_argv = list(sys.argv)
    sys.argv = [str(eval_script)] + list(rest)
    try:
        run_path(str(eval_script), run_name="__main__")
    finally:
        gym.make = original
        sys.argv = saved_argv
    if not recorder.hooks:
        raise LaunchError("the evaluator never called gymnasium.make: no hook was installed")
    return recorder


def run_cell_command(resolved, sidecar=None):
    """run_cell's planned child command with the evaluator script replaced by this launcher (nothing else)."""
    configuration = resolved["configuration"]
    command = list(resolved["command"])
    if configuration.get("controller") != "ppo" or configuration.get("evaluator") != EVAL_SCRIPT.name:
        raise LaunchError("the step-9 launcher evaluates PPO cells (%s) only (got controller %r, evaluator %r)"
                          % (EVAL_SCRIPT.name, configuration.get("controller"), configuration.get("evaluator")))
    if len(command) < 2 or Path(command[1]).resolve() != EVAL_SCRIPT.resolve():
        raise LaunchError("run_cell planned %r, not %s" % (command[1:2], EVAL_SCRIPT))
    command[1] = str(LAUNCHER_PATH)
    if sidecar is not None:
        command[2:2] = [FLAG_SIDECAR, str(Path(sidecar).resolve())]
    return command


def run_cell_mode(rest, sidecar=None, run=subprocess.run):
    """run_cell.main with the child command of run_cell_command (same refusals, same files)."""
    import run_cell
    parser = run_cell.parser_for_cell()
    args = parser.parse_args(rest)
    try:
        resolved = run_cell.resolve_cell(args)
        command = run_cell_command(resolved, sidecar)
        if args.dry_run:
            printable = {key: value for key, value in resolved.items() if key != "cell_config_bytes"}
            printable.update(command=command, command_display=subprocess.list2cmdline(command),
                             g77s9_launcher=LAUNCHER_VERSION)
            print(json.dumps(printable, indent=2, sort_keys=True, allow_nan=False))
            return 0
        cell_path = Path(resolved["cell_config_path"])
        side = Path(sidecar).resolve() if sidecar is not None else Path(str(Path(args.out).resolve()) + SIDECAR_SUFFIX)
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
    sidecar, cell, rest = split_own(argv)
    if cell:
        return run_cell_mode(rest, sidecar)
    run_eval(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
