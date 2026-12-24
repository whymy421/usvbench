"""One PPO condition cell of an A11 policy-IO run (e.g. D02-DK-BB-42r6L: clock + dock motion, 49 inputs, 10 Hz hold)
planned by the tree's own scripts/run_cell.py and launched through the tree's A11 evaluation launcher.

Why: run_cell.py launches eval_v6_frozen.py directly (42 / 44 inputs, 60 Hz), so an A11 policy cannot be evaluated on a
run_cell cell; scripts/a11_eval_launch.py runs the same evaluator unchanged with the A11 policy IO but plans nothing.
This wrapper joins the two WITHOUT changing either (nothing in the tree is edited; this folder is outside the code-tree
roots scripts/ and tasks/, so the deployed tree keeps its code-tree id):

  1. run_cell.resolve_cell(args) on the run_cell arguments, unchanged: seed registry rules, final_test needs
     --gate-ledger and the seed admitted with this checkpoint SHA-256, preset / --set / --suite language, the cell
     configuration bytes and their SHA-256 (the evaluator re-checks them, eval_protocol.check_cell_config);
  2. the launch command = the launcher + the A11 flags + --a11-training-run RUN + --a11-script <tree eval_v6_frozen.py>
     + EXACTLY the evaluator arguments run_cell planned, with one substitution: --task <journal gym id> becomes
     --task journal:<task> (the launcher keys its family / training-run checks on the alias; the evaluator resolves
     the alias to the same gym id before it compares the cell configuration, eval_protocol._preflight).
Refused (exit 2, 'A11CELL-REFUSED <reason>' on stderr, nothing written): a controller other than ppo, a non-journal
task, the old IO (nothing to wrap: use run_cell.py), --a11-script (fixed: the tree's evaluator), a missing
--a11-training-run, launcher flags the launcher refuses, observation switches the task's family does not carry, a
training run (when its preflight.json is readable; always without --dry-run) whose switches / task / vessel /
checkpoints differ (a11_eval_policy_io.run_problems), and every run_cell refusal.
Without --dry-run: OUT, OUT.cell.json, OUT.a11_eval.json and OUT.a11_cell.json must not exist (never overwritten);
OUT.cell.json gets run_cell's bytes, OUT.a11_cell.json this plan (schema usvbench.a11_cell_plan/1), then the command
runs and its exit code is returned.

usage:
  python -B run_cell_a11.py --tree TREE --a11-training-run RUN --a11-obs-clock on --a11-decision-hz 10
         [--a11-obs-speed-norm vessel_top] [--a11-obs-dock-motion on] [...other launcher flags]
         <run_cell.py arguments: --task journal:docking --vessel blueboat --controller ppo --training-seed 42
          --checkpoint CK --gate-ledger L --seed-namespace final_test --eval-seed-block final-01
          --run-purpose final_test --level 0 --episodes 64 --num-envs 64 --out OUT [--set ...] [--suite ...]
          [--allow-env ...] [--dry-run]>
"""
from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

WRAPPER_VERSION = "a11-run-cell-v1-line"
PLAN_SCHEMA = "usvbench.a11_cell_plan/1"
PLAN_SUFFIX = ".a11_cell.json"
CELL_SUFFIX = ".cell.json"                       # run_cell: OUT + ".cell.json"
LAUNCHER_NAME = "a11_eval_launch.py"
EVAL_NAME = "eval_v6_frozen.py"
TRAINING_RUN_FLAG = "--a11-training-run"
SCRIPT_FLAG = "--a11-script"
WRAPPER_PATH = Path(__file__).resolve()


class A11CellError(ValueError):
    """The A11 cell is refused (nothing written, nothing started)."""


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_argv(argv):
    """(tree, [(a11 flag, value) in the given order, training run excluded], training run, the run_cell arguments).
    '--flag value' and '--flag=value' both accepted; every --a11-* flag needs a value."""
    tree, run, pairs, rest = None, None, [], []
    argv, i = list(argv), 0
    while i < len(argv):
        token = argv[i]
        flag, sep, value = token.partition("=")
        if flag == "--tree" or flag.startswith("--a11-"):
            if not sep:
                if i + 1 >= len(argv):
                    raise A11CellError("%s needs a value" % flag)
                value = argv[i + 1]
                i += 1
            if not str(value).strip():
                raise A11CellError("%s is empty" % flag)
            if flag == "--tree":
                if tree is not None:
                    raise A11CellError("--tree given twice")
                tree = value
            elif flag == SCRIPT_FLAG:
                raise A11CellError("%s is fixed by this wrapper (the tree's scripts/%s)" % (SCRIPT_FLAG, EVAL_NAME))
            elif flag == TRAINING_RUN_FLAG:
                if run is not None:
                    raise A11CellError("%s given twice" % TRAINING_RUN_FLAG)
                run = value
            else:
                pairs.append((flag, value))
        else:
            rest.append(token)
        i += 1
    if tree is None:
        raise A11CellError("--tree (the deployed tree: the folder holding scripts/ and tasks/) is required")
    if run is None:
        raise A11CellError("%s is required (the launcher checks the policy IO, the checkpoint and the width against "
                           "the training run)" % TRAINING_RUN_FLAG)
    return Path(tree).resolve(), pairs, Path(run).resolve(), rest


def load_tree(tree):
    """(run_cell, a11_eval_launch, a11_eval_policy_io) of TREE/scripts, imported by name with TREE/scripts first on
    sys.path (run_cell's own imports are by name); a module of the same name from another folder is refused."""
    scripts = (Path(tree) / "scripts").resolve()
    for name in ("run_cell.py", LAUNCHER_NAME, EVAL_NAME, "a11_eval_policy_io.py"):
        if not (scripts / name).is_file():
            raise A11CellError("tree %s has no scripts/%s" % (tree, name))
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    modules = []
    for name in ("run_cell", "a11_eval_launch"):
        module = importlib.import_module(name)
        if Path(module.__file__).resolve().parent != scripts:
            raise A11CellError("module %s was imported from %s, not from the tree %s" % (name, module.__file__, scripts))
        modules.append(module)
    launcher = modules[1]
    policy = sys.modules.get("a11_eval_policy_io")
    if policy is None or Path(getattr(policy, "__file__", "")).resolve() != scripts / "a11_eval_policy_io.py":
        policy = launcher.load_module()               # the launcher's own loader (by file path)
    return modules[0], launcher, policy


def plan_cell(argv, dry_run=None):
    """Every check and the full plan; imports no simulator. Returns {plan, resolved, args}."""
    tree, pairs, run, rest = split_argv(argv)
    scripts = tree / "scripts"
    run_cell, launcher, policy = load_tree(tree)
    evaluator = scripts / EVAL_NAME
    # the launcher's own flag parser: unknown --a11-* flags, duplicates, required clock / decision flags
    own = []
    for flag, value in pairs:
        own += [flag, value]
    try:
        values, leftover = launcher.split_own(own + [SCRIPT_FLAG, str(evaluator), TRAINING_RUN_FLAG, str(run)])
    except launcher.LaunchError as exc:
        raise A11CellError("launcher flags: %s" % exc) from None
    if leftover:
        raise A11CellError("launcher flags: unexpected %r" % leftover)
    parser = run_cell.parser_for_cell()
    try:
        args = parser.parse_args(rest)
    except SystemExit:
        raise A11CellError("run_cell arguments refused by run_cell's parser: %s" % " ".join(rest)) from None
    if dry_run is not None:
        args.dry_run = bool(dry_run)
    if args.controller != "ppo":
        raise A11CellError("the A11 policy IO is a trained-policy input: --controller ppo only (got %s)" % args.controller)
    resolved = run_cell.resolve_cell(args)            # run_cell's rules, unchanged (RunCellError is a ValueError)
    configuration = resolved["configuration"]
    journal = configuration.get("journal")
    if not journal:
        raise A11CellError("the A11 launcher evaluates journal tasks only (task %s)" % configuration["task_id"])
    alias = "journal:%s" % journal["journal_task"]
    try:
        io = policy.policy_io(values["--a11-obs-clock"], values["--a11-decision-hz"], values["--a11-obs-speed-norm"],
                              values["--a11-obs-yawrate-norm"], values["--a11-obs-frames"], values["--a11-obs-sk-timer"],
                              task=alias, obs_frames_reproject=values["--a11-obs-frames-reproject"],
                              obs_dock_motion=values["--a11-obs-dock-motion"], obs_line=values["--a11-obs-line"],
                              kext_table=values["--a11-kext-table"])      # FCB 12-15: the run's deadline table
    except policy.A11EvalError as exc:
        raise A11CellError("launcher flags: %s" % exc) from None
    problems = policy.task_problems(io, alias)
    if problems:
        raise A11CellError("; ".join(problems))
    if not io["active"]:
        raise A11CellError("the flags give the old policy IO (42 / 44 inputs, 60 Hz): run run_cell.py itself")
    checkpoint = configuration["checkpoint"]
    run_check = {"checked": False, "reason": "no preflight.json in the training run folder"}
    if (run / "preflight.json").is_file():
        try:
            info = policy.read_training_run(run)
        except (policy.A11EvalError, OSError, ValueError) as exc:
            raise A11CellError("training run %s: %s" % (run, exc)) from None
        found = policy.run_problems(io, info, task=alias, vessel=args.vessel, checkpoint=checkpoint["path"],
                                    checkpoint_sha256=checkpoint["sha256"])
        if found:
            raise A11CellError("the cell does not match training run %s: %s" % (run, "; ".join(found)))
        run_check = {"checked": True, "run_dir": info["run_dir"], "preflight_sha256": info["preflight_sha256"],
                     "record_sha256": info["record_sha256"], "obs_dim": info["obs_dim"],
                     "obs_dim_source": info["obs_dim_source"]}
    elif not args.dry_run:
        raise A11CellError("training run %s has no preflight.json (the launcher would refuse it)" % run)
    command = list(resolved["command"])
    if Path(command[1]).resolve() != evaluator.resolve():
        raise A11CellError("run_cell planned evaluator %s, the A11 launcher wraps %s only" % (command[1], evaluator))
    evaluator_args = command[2:]
    where = [i for i, token in enumerate(evaluator_args) if token == "--task"]
    if len(where) != 1 or evaluator_args[where[0] + 1] != configuration["task_id"]:
        raise A11CellError("run_cell's command does not carry exactly one --task %s" % configuration["task_id"])
    evaluator_args[where[0] + 1] = alias
    launch = [command[0], str(scripts / LAUNCHER_NAME)]
    for flag, value in pairs:
        launch += [flag, value]
    launch += [TRAINING_RUN_FLAG, str(run), SCRIPT_FLAG, str(evaluator)] + evaluator_args
    out = Path(configuration["out"])
    plan = {"schema": PLAN_SCHEMA, "wrapper_version": WRAPPER_VERSION,
            "wrapper": {"path": str(WRAPPER_PATH), "sha256": sha256_file(WRAPPER_PATH)},
            "tree": str(tree), "launcher": {"path": str(scripts / LAUNCHER_NAME),
                                            "sha256": sha256_file(scripts / LAUNCHER_NAME)},
            "evaluator": {"path": str(evaluator), "sha256": sha256_file(evaluator)},
            "run_cell": {"path": str(scripts / "run_cell.py"), "sha256": sha256_file(scripts / "run_cell.py")},
            "a11_launcher_args": [list(pair) for pair in pairs], "training_run": str(run),
            "training_run_check": run_check,
            "policy_io": {k: io.get(k) for k in policy.IO_KEYS},
            "task_alias": alias, "task_id": configuration["task_id"],
            "run_cell_command": command, "command": launch,
            "command_display": subprocess.list2cmdline(launch),
            "cell_config_path": resolved["cell_config_path"], "cell_config_sha256": resolved["cell_config_sha256"],
            "out": str(out), "sidecar": str(policy.sidecar_path(out)),
            "checkpoint": checkpoint, "training_seed": configuration["training_seed"],
            "admission": configuration["admission"], "seed_registration": configuration["seed_registration"]}
    return {"plan": plan, "resolved": resolved, "args": args}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        planned = plan_cell(argv)
        plan, resolved, args = planned["plan"], planned["resolved"], planned["args"]
        if args.dry_run:
            printable = dict(plan, configuration=resolved["configuration"])
            print(json.dumps(printable, indent=2, sort_keys=True, allow_nan=False))
            return 0
        out = Path(plan["out"])
        paths = [out, Path(plan["cell_config_path"]), Path(plan["sidecar"]), Path(str(out) + PLAN_SUFFIX)]
        for path in paths:
            if path.exists():
                raise A11CellError("refusing to overwrite existing file: %s" % path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with Path(plan["cell_config_path"]).open("xb") as stream:
            stream.write(resolved["cell_config_bytes"])
        with Path(str(out) + PLAN_SUFFIX).open("x", encoding="ascii", newline="\n") as stream:
            stream.write(json.dumps(plan, indent=1, sort_keys=True, allow_nan=False) + "\n")
        print("[run_cell_a11] %s %s" % (WRAPPER_VERSION, plan["command_display"]), file=sys.stderr)
        sys.stderr.flush()
        return subprocess.run(plan["command"], check=False).returncode
    except (ValueError, OSError) as exc:            # A11CellError, RunCellError, RegistryError, OverrideError, ...
        print("A11CELL-REFUSED %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
