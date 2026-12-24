"""A11 stage 2 evaluation launcher: runs the frozen evaluator scripts/eval_v6_frozen.py UNCHANGED with the A11 policy
input / output of the trained policy (scripts/a11_eval_policy_io.py): the two clock numbers (obs_clock on, 44 inputs)
and the 10 Hz decision hold (the command held 6 control ticks). Same pattern as scripts/g77s22_eval_launch.py (D22):
gymnasium.make is wrapped; on the cfg it receives the A11 cfg switches and the stamp are set (they ride in the
certificate's header.resolved_config, written by cert_v3 from that cfg), and on the env it returns the observation
space is patched and the decision hold installed, before the evaluator wraps the env for skrl (so the evaluator's
networks are built with the 44-number observation and the checkpoint loads; a checkpoint of another size fails to load
= fails closed). The evaluator then runs as `python <evaluator>` would (runpy, its own folder first on sys.path).

usage:
  python -B <tree>/scripts/a11_eval_launch.py --a11-obs-clock on|off --a11-decision-hz 10|60
         [--a11-obs-speed-norm fixed2|vessel_top] [--a11-obs-yawrate-norm fixed|vessel_rmax]   (stage 3, optional)
         [--a11-obs-frames 1|3]                                                                (moving basin, optional)
         [--a11-obs-sk-timer off|on]                                                     (station keeping, optional)
         [--a11-obs-frames-reproject interp_fill|interp|nearest]       (v4: with --a11-obs-frames 3, optional)
         [--a11-obs-dock-motion off|on]                                          (v5: docking, optional)
         [--a11-training-run <training run folder>]                          (v3: checked against the run, optional)
         --a11-script <tree>/scripts/eval_v6_frozen.py  <the evaluator's own arguments, --out required>

v3 (2026-11-27, every journal family): the observation width is the trainer's rule - the env's own policy space (read
after gymnasium.make, before the patch) + the A11 numbers (clock 2, station-keeping timer 1, obs_frames 72); hazard_nav
keeps its fixed 42. Before the evaluator loads the checkpoint, the checkpoint's own input tensors (state normaliser,
first layers) must all have that width. With --a11-training-run RUN (the trainer's --out folder): the run's
preflight.json 'a11' switches must be the flags given here, the task / vessel the evaluator's, the checkpoint one of the
training record's (while the run is still training: a file inside RUN), and the width the run trained with
(ppo_fix.json, hash-chained to the record) the width built here; any difference is refused.

SIDECAR <--out>.a11_eval.json (never overwritten): status 'installed' when the hooks are in place, 'closed' when the
env is closed, 'refused' when an install-time check refused, with the policy IO, the hold counters (control ticks,
decisions, mid-hold ends, zeroed row-ticks), the env's A11 summary (outcome tiers incl. circling), the observation-space
patch, the checkpoint input widths, the training run checked against, the evaluator / launcher / module / checkpoint
SHA-256 and the dev tree's code-tree id. A certificate of an A11 policy-IO run counts only with its sidecar in status
'closed' without problems (a11_eval_policy_io.check_certificate; scripts/ppo_checkpoint_eval.py).
With --a11-obs-clock off --a11-decision-hz 60 (and every other switch old) nothing is changed (pass-through; the
sidecar records that). A refusal prints 'A11L-REFUSED <reason>' on stderr and exits 2 (before anything is started, or
at gymnasium.make before the evaluator loads the checkpoint).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import datetime  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402
import runpy  # noqa: E402

LAUNCHER_VERSION = "a11-eval-launch-v5"               # v5 (2026-12-01, B2): --a11-obs-dock-motion; v2: --a11-obs-frames; v3: every family, --a11-obs-sk-timer,
#                                                       --a11-training-run, checkpoint input-width check;
#                                                       v4 (2026-11-27): --a11-obs-frames-reproject
LAUNCHER_PATH = Path(__file__).resolve()
SCRIPTS = LAUNCHER_PATH.parent
MODULE_PATH = SCRIPTS / "a11_eval_policy_io.py"
FLAGS = ("--a11-obs-clock", "--a11-decision-hz", "--a11-script")
# stage 3 (optional; absent = the old divisors): the observation divisors the policy was trained with
OPTIONAL_FLAGS = {"--a11-obs-speed-norm": "fixed2", "--a11-obs-yawrate-norm": "fixed",
                  "--a11-obs-frames": "1",            # obs_frames (spec 8, moving basin): absent = 1 frame
                  "--a11-obs-sk-timer": "off",        # v3: station-keeping timer (spec 8): absent = off
                  "--a11-obs-frames-reproject": "interp_fill",   # v4: obs_frames 3 re-projection: absent = default
                  "--a11-obs-dock-motion": "off",     # v5 (B2): docking motion numbers (after the clock): absent = off
                  "--a11-obs-line": "off",            # 2026-12-07: path-following line numbers: absent = off
                  "--a11-kext-table": "v1",           # 2026-12-21 WAM-V conversion: the run's A11 table (wamv): absent = v1
                  "--a11-training-run": None}         # v3: the training run to check against (absent = no run check)
OWN_PREFIX = "--a11"
EVAL_NAME = "eval_v6_frozen.py"


class LaunchError(ValueError):
    """The launch is refused (nothing evaluated)."""


class InstallRefused(LaunchError):
    """An install-time check refused (at gymnasium.make, before the evaluator loads the checkpoint)."""


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_module():
    """scripts/a11_eval_policy_io.py of THIS folder, by file path."""
    spec = importlib.util.spec_from_file_location("a11_eval_policy_io", str(MODULE_PATH))
    module = importlib.util.module_from_spec(spec)
    sys.modules["a11_eval_policy_io"] = module
    spec.loader.exec_module(module)
    return module


def split_own(argv):
    """({flag: value}, remaining arguments); each own flag required once ('flag X' or 'flag=X')."""
    values = {flag: None for flag in FLAGS + tuple(OPTIONAL_FLAGS)}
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
    for flag in FLAGS:
        if values[flag] is None:
            raise LaunchError("%s is required" % flag)
    for flag, default in OPTIONAL_FLAGS.items():
        if values[flag] is None:
            values[flag] = default
    return values, rest


def option_value(argv, flag):
    value = None
    for i, token in enumerate(argv):
        if token == flag and i + 1 < len(argv):
            value = argv[i + 1]
        elif token.startswith(flag + "="):
            value = token.split("=", 1)[1]
    return value


def _same(entry, folder):
    try:
        return bool(entry) and Path(entry).resolve() == Path(folder).resolve()
    except (OSError, ValueError):
        return False


def dev_tree_id():
    try:
        spec = importlib.util.spec_from_file_location("_a11l_code_tree", str(SCRIPTS / "code_tree.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.manifest_from_tree(SCRIPTS.parent)[2], None
    except Exception as exc:  # noqa: BLE001 - recorded in the sidecar
        return None, "%s: %s" % (type(exc).__name__, exc)


class Recorder:
    """Configures the cfg and installs the hooks on every env gymnasium.make returns; writes the sidecar."""

    def __init__(self, path, io, argv, eval_script, module, gym=None, tree_id=None):
        self.path, self.argv, self.eval_script = Path(path), list(argv), Path(eval_script)
        self.io = {k: v for k, v in dict(io).items() if k != "training_run"}
        self.run = dict(io).get("training_run")                    # v3: read_training_run of --a11-training-run
        self.M = module
        self.gym = gym
        self.installed, self.envs, self.status = [], [], "launched"
        self.refusal = None
        self.checkpoint_widths = None
        self.tree_id, self.tree_error = tree_id if tree_id is not None else dev_tree_id()
        checkpoint = option_value(self.argv, "--checkpoint")
        self.checkpoint = {"path": None if checkpoint is None else str(Path(checkpoint).resolve()),
                           "sha256": None if checkpoint is None or not Path(checkpoint).is_file()
                           else _sha256(checkpoint)}

    def make_wrapper(self, original):
        me = self

        def make(*args, **kwargs):
            cfg = kwargs.get("cfg")
            if cfg is None:
                raise LaunchError("gymnasium.make was called without cfg= (the A11 cfg switches need it)")
            me.M.configure_cfg(cfg, me.io)
            return me.attach(original(*args, **kwargs), cfg)

        make.a11_launcher = True
        return make

    def refuse(self, reason):
        self.refusal = str(reason)
        self.write("refused")
        print("A11L-REFUSED %s" % reason, file=sys.stderr)
        sys.stderr.flush()
        raise InstallRefused(reason)

    def attach(self, env, cfg=None):
        base = getattr(env, "unwrapped", env)
        try:
            hook = self.M.install(base, self.io, gym=self.gym)
        except self.M.A11EvalError as exc:
            self.refuse("install: %s" % exc)
        self.installed.append(hook)
        self.envs.append(type(base).__name__)
        if self.io["active"]:
            # v3: the width built here (env base + A11 numbers) is what the stamp, the sidecar, the training run and
            # the checkpoint's own input tensors are held to
            self.io.update(obs_dim=hook.io.get("obs_dim"), obs_base=hook.io.get("obs_base"))
            if cfg is not None:
                self.M.finalize_stamp(cfg, hook.io)
            self.check_widths(hook)
        close = getattr(base, "close", None)
        me = self
        if callable(close):
            def closing(*args, **kwargs):
                if me.status != "closed":
                    me.write("closed")
                return close(*args, **kwargs)
            base.close = closing
        self.write("installed")
        return env

    def check_widths(self, hook):
        built = hook.io.get("obs_dim")
        problems = []
        if self.run is not None and self.run.get("obs_dim") is not None and built != self.run["obs_dim"]:
            problems.append("the evaluation built %r observation numbers, the training run trained with %r (%s)"
                            % (built, self.run["obs_dim"], self.run.get("obs_dim_source")))
        path = self.checkpoint["path"]
        try:
            self.checkpoint_widths = self.M.checkpoint_input_widths(path) if path else None
        except self.M.A11EvalError as exc:
            self.checkpoint_widths = {"unreadable": str(exc)}
            if self.run is not None:                 # with a training run the checkpoint's width is required
                problems.append(str(exc))
        if self.checkpoint_widths and "unreadable" not in self.checkpoint_widths:
            problems.extend(self.M.width_problems(built, self.checkpoint_widths))
        if problems:
            self.refuse("; ".join(problems))

    def document(self):
        summaries, problems = [], []
        for hook in self.installed:
            try:
                summaries.append(hook.summary())
                if self.status == "closed":
                    problems.extend(hook.problems())
            except Exception as exc:  # noqa: BLE001 - recorded
                problems.append("%s: %s" % (type(exc).__name__, exc))
        if self.status == "closed" and len(self.installed) != 1:
            problems.append("%d envs were built (one expected)" % len(self.installed))
        if self.refusal is not None:
            problems.append("refused: %s" % self.refusal)
        return {"schema": self.M.SIDECAR_SCHEMA, "status": self.status, "utc": _utc(),
                "launcher_version": LAUNCHER_VERSION, "module_version": self.M.VERSION,
                "io": {k: self.io.get(k) for k in ("obs_clock", "decision_hz", "hold_ticks", "obs_dim", "active",
                                                   "obs_speed_norm", "obs_yawrate_norm", "obs_frames",
                                                   "obs_sk_timer", "obs_base", "obs_extra", "carrier",
                                                   "obs_frames_reproject", "obs_dock_motion",
                                                   "obs_line", "kext_table")},
                "training_run": self.run, "checkpoint_input_widths": self.checkpoint_widths,
                "stamp_field": self.M.STAMP_FIELD,
                "evaluator": {"path": str(self.eval_script), "sha256": _sha256(self.eval_script),
                              "note": "the unmodified evaluator that wrote the certificate"},
                "launcher": {"path": str(LAUNCHER_PATH), "sha256": _sha256(LAUNCHER_PATH)},
                "module": {"path": str(MODULE_PATH), "sha256": _sha256(MODULE_PATH)},
                "dev_tree": {"root": str(SCRIPTS.parent), "code_tree_sha256": self.tree_id, "error": self.tree_error},
                "argv": self.argv, "task": option_value(self.argv, "--task"), "out": option_value(self.argv, "--out"),
                "checkpoint": self.checkpoint, "envs": list(self.envs), "hooks": summaries, "problems": problems}

    def write(self, status):
        self.status = status
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.document(), indent=1, sort_keys=True, allow_nan=False, default=str) + "\n",
                       encoding="ascii")
        os.replace(tmp, self.path)


def sidecar_path(rest, module):
    out = option_value(rest, "--out")
    if out is None:
        raise LaunchError("the A11 evaluation evidence needs a place: the evaluator has no --out")
    path = module.sidecar_path(Path(out).resolve())
    if path.exists():
        raise LaunchError("sidecar %s exists (never overwritten)" % path)
    return path


def prepare(argv):
    """Every refusal before anything starts: (io, evaluator path, rest, sidecar path, module)."""
    values, rest = split_own(argv)
    module = load_module()
    task = option_value(rest, "--task")
    journal = task if task is not None and str(task).startswith("journal:") else None
    if journal == "journal:path_following" and str(option_value(rest, "--vessel") or "").lower().startswith("wamv"):
        # WAM-V conversion 12-21 (= the trainer's drop_motion_norms): no speed / yaw-rate number in this observation
        for flag, asked in (("--a11-obs-speed-norm", "vessel_top"), ("--a11-obs-yawrate-norm", "vessel_rmax")):
            if values[flag] == asked:
                values[flag] = OPTIONAL_FLAGS[flag]
                print("[a11_eval_launch] %s %s dropped: path following observes no speed / yaw rate" % (flag, asked),
                      file=sys.stderr)
    try:
        io = module.policy_io(values["--a11-obs-clock"], values["--a11-decision-hz"],
                              values["--a11-obs-speed-norm"], values["--a11-obs-yawrate-norm"],
                              values["--a11-obs-frames"], values["--a11-obs-sk-timer"], task=journal,
                              obs_frames_reproject=values["--a11-obs-frames-reproject"],
                              obs_dock_motion=values["--a11-obs-dock-motion"], obs_line=values["--a11-obs-line"],
                              kext_table=values["--a11-kext-table"])
    except module.A11EvalError as exc:
        raise LaunchError(str(exc)) from None
    problems = module.task_problems(io, journal)
    if problems:
        raise LaunchError("; ".join(problems))
    script = Path(values["--a11-script"]).resolve()
    if script.name != EVAL_NAME or not script.is_file():
        raise LaunchError("--a11-script must be an existing %s (got %s)" % (EVAL_NAME, script))
    checkpoint = option_value(rest, "--checkpoint")
    if checkpoint is None:
        raise LaunchError("the evaluator has no --checkpoint")
    io["training_run"] = None
    if values["--a11-training-run"] is not None:                     # v3: checked against the training run
        if not Path(checkpoint).is_file():
            raise LaunchError("--a11-training-run: the checkpoint %s does not exist" % checkpoint)
        try:
            run = module.read_training_run(values["--a11-training-run"])
        except (module.A11EvalError, OSError, ValueError) as exc:
            raise LaunchError("--a11-training-run: %s" % exc) from None
        problems = module.run_problems(io, run, task=task, vessel=option_value(rest, "--vessel"),
                                       checkpoint=checkpoint, checkpoint_sha256=_sha256(checkpoint))
        if problems:
            raise LaunchError("the evaluation does not match training run %s: %s" % (run["run_dir"],
                                                                                      "; ".join(problems)))
        io["training_run"] = run
    path = sidecar_path(rest, module)
    return io, script, rest, path, module


def run_eval(io, script, rest, path, module, run_path=runpy.run_path, gym=None):
    sys.path[:] = [entry for entry in sys.path if not _same(entry, SCRIPTS) and not _same(entry, script.parent)]
    sys.path.insert(0, str(script.parent))
    print("[a11_eval_launch] %s sha256=%s module_sha256=%s io=%s script=%s sidecar=%s"
          % (LAUNCHER_VERSION, _sha256(LAUNCHER_PATH), _sha256(MODULE_PATH),
             json.dumps({k: v for k, v in io.items() if k != "training_run"}, sort_keys=True), script, path),
          file=sys.stderr)
    sys.stderr.flush()
    gym = importlib.import_module("gymnasium") if gym is None else gym
    recorder = Recorder(path, io, rest, script, module, gym=gym)
    original = gym.make
    gym.make = recorder.make_wrapper(original)
    saved_argv = list(sys.argv)
    sys.argv = [str(script)] + list(rest)
    try:
        run_path(str(script), run_name="__main__")
    finally:
        gym.make = original
        sys.argv = saved_argv
        if recorder.installed and recorder.status not in ("closed", "refused"):
            recorder.write("ended-without-close")
    return recorder


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        prepared = prepare(argv)
    except LaunchError as exc:
        print("A11L-REFUSED %s" % exc, file=sys.stderr)
        return 2
    try:
        run_eval(*prepared)                        # the evaluator's own errors propagate (traceback, exit 1)
    except InstallRefused:                         # v3: refused at gymnasium.make (printed and in the sidecar)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
