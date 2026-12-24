"""A11 evaluation side on every journal family (a11_eval_policy_io v4 / a11_eval_launch v3): the shared CPU test bodies
(not a test module; one thin test file per family imports its own CPU fixture first, then this module).

Three bodies, each on the REAL family env of the family's fixture (stubbed Isaac Lab; scripted motion = plumbing, not
physics, scripts/a11_family_test_support.Script):
  observation_equality  the TRAINER side (real preflight + scripts/ppo_vnext_a11 install_env / StepHold, the
                        a11_family_test_support.Pipeline in run_training's order) and the EVALUATION side
                        (a11_eval_policy_io.configure_cfg / install + DecisionHold, the evaluator stepping every control
                        tick) on the same env state: every policy observation the trainer hands PPO equals the
                        observation the evaluator hands the policy at the same control tick (torch.equal, clock and
                        station-keeping timer columns included), the applied commands are identical tick by tick, the
                        width equals the trainer's installed obs_dim and the trainer-shaped network takes it.
  old_path_identical    no A11 switch: the launcher's pass-through env equals the plain env bit for bit (observation,
                        reward, terminated, truncated) over the given steps.
  launcher_and_refusals scripts/a11_eval_launch prepare + run_eval against a training-run folder built from the REAL
                        preflight and the REAL trainer install (preflight.json, ppo_fix.json, training_record.json,
                        a torch checkpoint of the trained width): accepted end to end (sidecar 'closed', the
                        certificate check of scripts/ppo_checkpoint_eval passes); every mismatch refused (switch,
                        task, checkpoint not in the record, checkpoint of another width, a ppo_fix width the env does
                        not give, a broken hash chain, a checkpoint outside a still-running run).
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types

import torch

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import a11_family_test_support as H  # noqa: E402
import a11_eval_policy_io as M  # noqa: E402
import a11_eval_launch as L  # noqa: E402

EVALUATOR = SCRIPTS / "eval_v6_frozen.py"


class Family:
    """One journal family's CPU glue: make_cfg(n) -> cfg, make_env(cfg) -> env, plans(n) -> scripted plans (one per
    row), info(env, i) -> the plans' per-row info (or None)."""

    def __init__(self, task_id, make_cfg, make_env, plans, info=None, vessel="blueboat"):
        self.task_id, self.make_cfg, self.make_env, self.plans, self.info = task_id, make_cfg, make_env, plans, info
        self.vessel = vessel
        self._width = {}

    def build(self, n):
        def f(blk):
            cfg = self.make_cfg(n)
            H.A11T.configure(cfg, blk)
            return self.make_env(cfg)
        return f

    def plain_width(self, n):
        """The family's own policy observation width (no A11 switch): the env's base width."""
        if n not in self._width:
            env = self.make_env(self.make_cfg(n))
            self._width[n] = int(env.reset()[0]["policy"].shape[-1])
        return self._width[n]


class ScriptYawRate(H.Script):
    """H.Script plus the plan's yaw rate (backward difference over one physics substep) in the angular-z velocity,
    so the yaw-rate observation (and its divisor) is not identically zero under scripted turning."""

    def integrate(self, *args, **kwargs):
        super().integrate(*args, **kwargs)
        data = self.robot.data
        vel = data.root_com_vel_w.clone()
        for i in range(int(self.env.num_envs)):
            t = self.sub[i] * self.dt
            yaw1 = self.plans[i](t, self.info[i])[2]
            yaw0 = self.plans[i](max(0.0, t - self.dt), self.info[i])[2]
            vel[i, 5] = (float(yaw1) - float(yaw0)) / self.dt
        data.root_com_vel_w = vel


class _YawRateScripts:
    """Within the block every H.Script (the trainer Pipeline's included) is a ScriptYawRate."""

    def __enter__(self):
        self.saved = H.Script
        H.Script = ScriptYawRate
        return self

    def __exit__(self, *exc):
        H.Script = self.saved
        return False


def fake_spaces(env, width):
    env.single_observation_space = H.FakeDict({"policy": H.FakeBox(shape=(int(width),))})
    env.observation_space = H.FakeDict({"policy": H.FakeBox(shape=(int(env.num_envs), int(width)))})


def policy(obs, seed=99):
    """A fixed deterministic 2-command policy of the observation (any width)."""
    width = obs.shape[-1]
    g = torch.Generator().manual_seed(seed + int(width))
    w = torch.randn((int(width), 2), generator=g) * 0.4
    a = torch.tanh(torch.nan_to_num(obs.to(torch.float32)) @ w)
    a[:, 0] = 0.55 + 0.45 * a[:, 0]
    return a


def spy_actions(env):
    applied = []
    pre = env._pre_physics_step

    def spy(actions):
        applied.append(actions.detach().clone())
        return pre(actions)
    env._pre_physics_step = spy
    return applied


def same(x, y):
    """Bit-identical tensors (NaN in the same places counts as identical)."""
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.is_floating_point():
        nx, ny = torch.isnan(x), torch.isnan(y)
        return bool(torch.equal(nx, ny)) and bool(torch.equal(torch.where(nx, torch.zeros_like(x), x),
                                                              torch.where(ny, torch.zeros_like(y), y)))
    return bool(torch.equal(x, y))


def eval_io(flags, task_id):
    """a11_eval_policy_io.policy_io from launcher-style flags (the launcher's own parser)."""
    values, _rest = L.split_own(list(flags) + ["--a11-script", str(EVALUATOR)])
    return M.policy_io(values["--a11-obs-clock"], values["--a11-decision-hz"], values["--a11-obs-speed-norm"],
                       values["--a11-obs-yawrate-norm"], values["--a11-obs-frames"], values["--a11-obs-sk-timer"],
                       task=task_id, obs_dock_motion=values.get("--a11-obs-dock-motion", "off"),
                       obs_line=values.get("--a11-obs-line", "off"),
                       kext_table=values.get("--a11-kext-table", "v1"))           # v8 (task 11)


# ------------------------------------------------------------------ body 1: trainer obs == evaluation obs
def observation_equality(case, fam, train_args, flags, steps=200, n=4, expect_ends=True):
    """Returns a small report (widths, clock / timer samples) after the assertions. ``expect_ends``: some episode
    ends inside the window (the family plans' out-of-bounds row), so resets and the hold's mid-hold rule run too.
    Scripted motion with its yaw rate (ScriptYawRate) on both sides."""
    with _YawRateScripts():
        return _observation_equality(case, fam, train_args, flags, steps, n, expect_ends)


def _observation_equality(case, fam, train_args, flags, steps, n, expect_ends):
    width0 = fam.plain_width(n)
    # trainer side (run_training's order; the Pipeline resets once before install_env, as the trainer reads widths)
    pipe = H.Pipeline(fam.task_id, fam.vessel, train_args, fam.build(n), fam.plans(n), fam.info)
    try:
        env_t = pipe.env
        case.assertEqual(pipe.base_width, width0)
        hold = int(pipe.blk["hold_ticks"])
        applied_t = spy_actions(env_t)
        obs = env_t.reset()[0]["policy"]
        first_t = obs.clone()
        macro = []
        for _ in range(steps):
            out = pipe.wrapped.step(policy(obs))
            obs = out[0]
            macro.append(obs.clone())
        trained_dim = int(pipe.blk["obs_dim"])
        net = pipe.agent.models["policy"]
    finally:
        pipe.close()
    # evaluation side (the launcher's two hooks around gymnasium.make, the evaluator steps every control tick)
    io = eval_io(flags, fam.task_id)
    case.assertEqual(M.task_problems(io, fam.task_id), [])
    cfg = fam.make_cfg(n)
    M.configure_cfg(cfg, io)
    env_e = fam.make_env(cfg)
    H.Script(env_e, fam.plans(n), fam.info)
    env_e.reset()
    fake_spaces(env_e, width0)
    installed = M.install(env_e, io, gym=H.FAKE_GYM)
    M.finalize_stamp(cfg, installed.io)
    applied_e = spy_actions(env_e)
    obs = env_e.reset()[0]["policy"]
    first_e = obs.clone()
    ticks = []
    ends = 0
    for _ in range(steps * hold):
        out = env_e.step(policy(obs))
        obs = out[0]["policy"]
        ends += int((out[2].reshape(-1).bool() | out[3].reshape(-1).bool()).sum())
        ticks.append(obs.clone())
    if expect_ends:
        case.assertGreater(ends, 0)
        if installed.hold is not None:
            case.assertGreater(installed.hold.mid_hold_ends, 0)
    # the same width, the trainer-shaped network takes it
    case.assertEqual(int(installed.io["obs_dim"]), trained_dim)
    case.assertEqual(int(installed.io["obs_base"]), width0)
    case.assertEqual(getattr(cfg, M.STAMP_FIELD)["obs_dim"], trained_dim)
    case.assertEqual(int(ticks[-1].shape[-1]), trained_dim)
    case.assertEqual(tuple(net(ticks[-1].to(torch.float32)).shape), (n, 4))
    if installed.io["obs_extra"]:
        case.assertEqual(installed.spaces["after"], [trained_dim])
        case.assertEqual(installed.spaces["before"], [width0])
    # identical observations at every PPO decision and identical commands at every control tick
    case.assertTrue(same(first_t, first_e))
    for k in range(steps):
        case.assertTrue(same(macro[k], ticks[hold * k + hold - 1]), "decision %d" % k)
    case.assertEqual(len(applied_t), len(applied_e))
    for k, (x, y) in enumerate(zip(applied_t, applied_e)):
        case.assertTrue(same(x, y), "tick %d" % k)
    case.assertEqual(installed.problems(), [])
    clock = sk = None
    if io["obs_clock"] == "on":
        cols = torch.stack([t[:, width0:width0 + 2] for t in ticks])         # [ticks, n, 2]
        case.assertTrue(bool(torch.isfinite(cols).all()))
        case.assertFalse(bool(torch.equal(cols[0], cols[-1])))                 # the clock moves
        case.assertTrue(bool((cols[:, :, 0] >= -1).all()) and bool((cols[:, :, 0] <= 1).all()))
        case.assertTrue(bool((cols[:, :, 1] >= 0).all()) and bool((cols[:, :, 1] <= 1).all()))
        clock = {"first": [round(float(v), 6) for v in cols[0, 0]], "last": [round(float(v), 6) for v in cols[-1, 0]]}
    if io["obs_sk_timer"] == "on":
        col = width0 + (2 if io["obs_clock"] == "on" else 0)
        timer = torch.stack([t[:, col] for t in ticks])                        # [ticks, n]
        case.assertTrue(bool((timer[0] == -1.0).any()))
        case.assertTrue(bool((timer[-1] >= 0.0).any()), "no row entered the circle in the window")
        sk = {"first": [round(float(v), 6) for v in timer[0]], "last": [round(float(v), 6) for v in timer[-1]]}
    return {"task": fam.task_id, "base": width0, "obs_dim": trained_dim, "hold": hold, "decisions": steps,
            "control_ticks": steps * hold, "clock_row0": clock, "sk_timer": sk, "episode_ends": ends,
            "mid_hold_ends": None if installed.hold is None else installed.hold.summary()["mid_hold_ends"]}


def one_off(flags):
    """Every launcher flag list that differs from ``flags`` in exactly one switch: the clock flipped, the decision rate
    10 <-> 60, each other given switch back to its old value."""
    pairs = [(flags[i], flags[i + 1]) for i in range(0, len(flags), 2)]
    out = []
    for k, (flag, value) in enumerate(pairs):
        if flag == "--a11-obs-clock":
            changed = [(flag, "off" if value == "on" else "on")]
        elif flag == "--a11-decision-hz":
            changed = [(flag, "60" if str(value) == "10" else "10")]
        else:
            changed = []
        out.append([x for p in pairs[:k] + changed + pairs[k + 1:] for x in p])
    return out


def sensitivity(case, fam, train_args, wrong_flag_sets, steps=30):
    """The equality body FAILS for every evaluation IO in ``wrong_flag_sets`` (each differs from the training in one
    observation switch or the decision rate): the comparison can see that switch."""
    caught = {}
    for flags in wrong_flag_sets:
        with case.assertRaises(AssertionError, msg=str(flags)) as ctx:
            observation_equality(case, fam, train_args, flags, steps=steps, expect_ends=False)
        caught[" ".join(flags)] = str(ctx.exception).splitlines()[0][:120]
    return caught


# ------------------------------------------------------------------ body 2: old path bit-identical
def old_path_identical(case, fam, steps=200, n=4):
    with _YawRateScripts():
        return _old_path_identical(case, fam, steps, n)


def _old_path_identical(case, fam, steps, n):
    runs = []
    for launcher in (False, True):
        cfg = fam.make_cfg(n)
        if launcher:
            M.configure_cfg(cfg, M.policy_io(task=fam.task_id))
            case.assertFalse(hasattr(cfg, M.STAMP_FIELD))
        env = fam.make_env(cfg)
        H.Script(env, fam.plans(n), fam.info)
        env.reset()
        fake_spaces(env, fam.plain_width(n))
        if launcher:
            installed = M.install(env, M.policy_io(task=fam.task_id), gym=H.FAKE_GYM)
            case.assertIsNone(installed.hold)
            case.assertIsNone(installed.spaces)
        case.assertIsNone(getattr(env, "_a11", None))
        applied = spy_actions(env)
        obs = env.reset()[0]["policy"]
        seen = [obs.clone()]
        for _ in range(steps):
            o, r, te, tr, _ = env.step(policy(obs))
            obs = o["policy"]
            seen += [obs.clone(), r.clone(), te.clone(), tr.clone()]
        runs.append((seen, applied))
    case.assertEqual(len(runs[0][0]), len(runs[1][0]))
    case.assertEqual(len(runs[0][1]), len(runs[1][1]))
    for x, y in zip(runs[0][0] + runs[0][1], runs[1][0] + runs[1][1]):
        case.assertTrue(same(x, y))
    return {"task": fam.task_id, "steps": steps, "tensors_compared": len(runs[0][0]) + len(runs[0][1])}


# ------------------------------------------------------------------ body 3: launcher + training run + refusals
def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dump(path, doc):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_checkpoint(path, width, hidden=8):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    model = {"log_std_parameter": torch.zeros(2), "net_container.0.weight": torch.zeros(hidden, int(width)),
             "net_container.0.bias": torch.zeros(hidden)}
    torch.save({"policy": dict(model), "value": dict(model),
                "state_preprocessor": {"running_mean": torch.zeros(int(width)),
                                       "running_variance": torch.ones(int(width)),
                                       "current_count": torch.tensor(1.0)}}, str(path))
    return path


def make_run(folder, plan, fix_summary, checkpoints, with_record=True):
    """A training-run folder as train_journal_ppo writes it (preflight.json first; ppo_fix.json and
    training_record.json last, the record hash-chaining both)."""
    run = Path(folder)
    _dump(run / "preflight.json", plan)
    if not with_record:
        return run
    _dump(run / "ppo_fix.json", {"a11_vnext": fix_summary})
    entries = [{"timestep": 320 * (k + 1), "path": Path(c).relative_to(run).as_posix(), "sha256": _sha(c)}
               for k, c in enumerate(checkpoints)]
    record = {"purpose": "training_smoke", "task": plan.get("task"), "vessel": plan.get("vessel"),
              "checkpoints": entries, "final_checkpoint": None,
              "preflight_sha256": _sha(run / "preflight.json"),
              "log_digests": {"ppo_fix.json": _sha(run / "ppo_fix.json")}}
    _dump(run / "training_record.json", record)
    return run


class _Launch:
    def __init__(self, fam, n, width0, ticks=24):
        self.fam, self.n, self.width0, self.ticks = fam, n, width0, ticks
        self.widths, self.cfgs = [], []

    def gym(self):
        me = self

        def make(task_id, cfg=None, render_mode=None):
            env = me.fam.make_env(cfg)
            fake_spaces(env, me.width0)
            env.close = lambda: None
            return env
        return types.SimpleNamespace(make=make, spaces=H.FAKE_GYM.spaces, vector=H.FAKE_GYM.vector,
                                     __name__="fake_gym")

    def evaluator(self, gym):
        me = self

        def run_path(path, run_name=None):
            cfg = me.fam.make_cfg(me.n)
            me.cfgs.append(cfg)
            env = gym.make("fake-id", cfg=cfg, render_mode=None)
            obs = env.reset()[0]["policy"]
            me.widths.append(int(obs.shape[-1]))
            for _ in range(me.ticks):
                obs = env.step(policy(obs))[0]["policy"]
            env.close()
        return run_path

    def run(self, argv):
        prepared = L.prepare(argv)
        gym = self.gym()
        saved = list(sys.path)
        try:
            return L.run_eval(*prepared, run_path=self.evaluator(gym), gym=gym), prepared
        finally:
            sys.path[:] = saved


def launcher_and_refusals(case, fam, train_args, flags, wrong_flags, n=2):
    """Returns a report. ``wrong_flags``: a launcher flag list that differs from the training run's switches."""
    width0 = fam.plain_width(n)
    plan = copy.deepcopy(H.preflight(fam.task_id, fam.vessel, train_args))     # the preflight.json as written
    pipe = H.Pipeline(fam.task_id, fam.vessel, train_args, fam.build(len(fam.plans(n))), fam.plans(n), fam.info)
    try:
        summary = json.loads(json.dumps(pipe.installed.summary(), default=str))  # what ppo_fix.json carries
        dim = int(pipe.blk["obs_dim"])
    finally:
        pipe.close()
    case.assertEqual(summary["block"]["obs_dim"], dim)
    report = {"task": fam.task_id, "trained_obs_dim": dim, "refused": {}}
    with tempfile.TemporaryDirectory(prefix="a11ev-") as tmp:
        tmp = Path(tmp)
        run = tmp / "run"
        good = write_checkpoint(run / "skrl" / "exp" / "checkpoints" / "agent_320.pt", dim)
        narrow = write_checkpoint(run / "skrl" / "exp" / "checkpoints" / "agent_640.pt", dim - 1)
        make_run(run, plan, summary, [good, narrow])
        record = json.loads((run / "training_record.json").read_text(encoding="utf-8"))
        common = ["--a11-script", str(EVALUATOR), "--task", fam.task_id, "--vessel", fam.vessel]

        def argv(out, ckpt=good, run_dir=run, own=flags, task=None):
            rest = list(common)
            if task is not None:
                rest[rest.index("--task") + 1] = task
            return list(own) + ["--a11-training-run", str(run_dir)] + rest + ["--checkpoint", str(ckpt),
                                                                              "--out", str(tmp / out)]
        # accepted end to end
        launch = _Launch(fam, n, width0)
        rec, prepared = launch.run(argv("ok.json"))
        side = M.sidecar_path((tmp / "ok.json").resolve())
        doc = json.loads(side.read_text(encoding="ascii"))
        case.assertEqual(doc["status"], "closed", doc.get("problems"))
        case.assertEqual(doc["problems"], [])
        case.assertEqual(launch.widths, [dim])
        case.assertEqual(doc["io"]["obs_dim"], dim)
        case.assertEqual(doc["io"]["obs_base"], width0)
        case.assertEqual(set(doc["checkpoint_input_widths"].values()), {dim})
        case.assertEqual(doc["training_run"]["obs_dim"], dim)
        stamp = getattr(launch.cfgs[0], M.STAMP_FIELD)
        case.assertEqual(stamp["obs_dim"], dim)
        expected = M.expected_for_run(run, record)                       # scripts/ppo_checkpoint_eval's call
        case.assertEqual(expected["obs_dim"], dim)
        cert = {"header": {"resolved_config": {M.STAMP_FIELD: json.loads(json.dumps(stamp))}}}
        M.check_certificate(cert, (tmp / "ok.json").resolve(), expected, _sha(good))
        report["accepted"] = {"sidecar_io": doc["io"], "checkpoint_input_widths": doc["checkpoint_input_widths"],
                              "obs_dim_source": doc["training_run"]["obs_dim_source"]}

        def refused_at_prepare(label, args):
            with case.assertRaises(L.LaunchError, msg=label) as ctx:
                L.prepare(args)
            report["refused"][label] = "prepare: " + str(ctx.exception)[:300]

        def refused_at_install(label, args, out):
            launch = _Launch(fam, n, width0)
            with case.assertRaises(L.InstallRefused, msg=label) as ctx:
                launch.run(args)
            doc = json.loads(M.sidecar_path((tmp / out).resolve()).read_text(encoding="ascii"))
            case.assertEqual(doc["status"], "refused", label)
            case.assertTrue(doc["problems"], label)
            case.assertEqual(launch.widths, [], label)            # the evaluator never got an observation
            report["refused"][label] = "install: " + str(ctx.exception)[:300]

        refused_at_prepare("switches differ from the run", argv("w1.json", own=wrong_flags))
        refused_at_prepare("task differs from the run", argv("w2.json", task="journal:reach"))
        stranger = write_checkpoint(tmp / "stranger.pt", dim)
        refused_at_prepare("checkpoint not in the record", argv("w3.json", ckpt=stranger))
        refused_at_install("checkpoint of another width", argv("w4.json", ckpt=narrow), "w4.json")
        # a ppo_fix width the env does not give (record re-chained: only the width is wrong)
        bad = tmp / "run_badwidth"
        bad_summary = copy.deepcopy(summary)
        bad_summary["block"]["obs_dim"] = dim + 1
        bad_summary["agent"]["obs_dim"] = dim + 1
        wide = write_checkpoint(bad / "skrl" / "exp" / "checkpoints" / "agent_320.pt", dim + 1)
        make_run(bad, plan, bad_summary, [wide])
        refused_at_install("trained width the env does not give", argv("w5.json", ckpt=wide, run_dir=bad), "w5.json")
        # a broken hash chain (ppo_fix.json changed after the record was written)
        broken = tmp / "run_broken"
        chk = write_checkpoint(broken / "skrl" / "exp" / "checkpoints" / "agent_320.pt", dim)
        make_run(broken, plan, summary, [chk])
        _dump(broken / "ppo_fix.json", {"a11_vnext": bad_summary})
        refused_at_prepare("ppo_fix.json not the record's", argv("w6.json", ckpt=chk, run_dir=broken))
        with case.assertRaises(M.A11EvalError):
            M.expected_for_run(broken, json.loads((broken / "training_record.json").read_text(encoding="utf-8")))
        # a run still training (no record yet): the checkpoint must be inside the run
        running = tmp / "run_running"
        inside = write_checkpoint(running / "skrl" / "exp" / "checkpoints" / "agent_320.pt", dim)
        make_run(running, plan, summary, [inside], with_record=False)
        L.prepare(argv("r1.json", ckpt=inside, run_dir=running))
        refused_at_prepare("checkpoint outside a still-training run", argv("w7.json", ckpt=good, run_dir=running))
        launch = _Launch(fam, n, width0)                         # ... and a running run's checkpoint width is checked
        launch.run(argv("r2.json", ckpt=inside, run_dir=running))
        case.assertEqual(json.loads(M.sidecar_path((tmp / "r2.json").resolve()).read_text(
            encoding="ascii"))["status"], "closed")
        refused_at_install("running run, checkpoint of another width",
                           argv("w8.json", ckpt=write_checkpoint(running / "skrl" / "x" / "agent_9.pt", dim + 2),
                                run_dir=running), "w8.json")
        case.assertEqual(L.main(argv("w9.json", own=wrong_flags)), 2)
    return report


__all__ = ["Family", "ScriptYawRate", "fake_spaces", "policy", "spy_actions", "same", "eval_io",
           "observation_equality", "one_off", "sensitivity", "old_path_identical", "launcher_and_refusals",
           "write_checkpoint", "make_run"]
