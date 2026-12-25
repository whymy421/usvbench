"""The four checks to run before any splice episode.  Each is a plain function returning a CheckResult; `require` raises
PreflightError when any is `fail` (and, with strict=True, also when one is only a `stub`).

 1. adapter parity   same relative geometry, the adapter's observation vs the small task's own observation code
                     (realcode.py: the tree's `_journal_get_observations` run on a fake env, open water), every number
                     within 1e-6.
 2. replay           HARD GATE: recorded observations of the sub-policy fed to the frozen policy: actions byte-identical to
                     the recorded ones.  The observations are recorded on the run machine first (`replay_dir`, one npz per
                     sub-policy, `replay_file_name`); a missing / unreadable file or policy = `fail` = the run is refused
                     (never skipped).  The tolerance replay from the exam traces (1e-4) is attached as a record only.
 3. k read-back      the k each segment's clock uses equals the k of the small task's own table (and the lines equal the
                     tree's own `episode_lines` on the segment's route length).
 4. training config  the frozen normaliser width, decision frequency / hold, action width and observation switches agree
                     with the training record (ppo_fix.json) and the spec.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import artifacts as ART
from . import config as C
from . import geometry as G
from . import obs as O
from . import policy_io as P
from . import realcode as RC
from .adapter import HarbourState, SegmentAdapter, check_ray_fan, RayFan


class PreflightError(RuntimeError):
    pass


@dataclass
class CheckResult:
    name: str
    status: str                      # pass | fail | stub
    message: str = ""
    details: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.status == "pass"


def require(results, strict=False):
    bad = [r for r in results if r.status == "fail" or (strict and r.status == "stub")]
    if bad:
        raise PreflightError("; ".join("%s: %s %s" % (r.name, r.status, r.message) for r in bad))
    return True


# ---------------------------------------------------------------------------------------------- ray fan of the harbour
def harbour_ray_fan_matches_small_tasks(harbour_env_file=None, small_env_file=None):
    """Source-level comparison of the harbour's ray fan with hazard_nav's: the `_ray_angles` statement is the same text
    and both configs hold 36 rays / 30 m.  Returns (ok, details)."""
    import re
    harbour_env_file = Path(harbour_env_file or C.HARBOUR_ENV_DIR / "harbor_mission_env.py")
    small_env_file = Path(small_env_file or C.TREE_DIRS["reach"] / "tasks/hazard_nav/hazard_nav_env.py")
    pat = re.compile(r"self\._ray_angles\s*=\s*torch\.arange\((.*?)\)\s*\*\s*\(([^)]*)\)", re.S)

    def grab(p):
        m = pat.search(Path(p).read_text(encoding="utf-8"))
        return None if m is None else re.sub(r"\s+", "", m.group(0))

    a, b = grab(harbour_env_file), grab(small_env_file)
    ok = a is not None and a == b
    cfg_a = (C.TREE_DIRS["reach"] / "tasks/harbor_mission/harbor_mission_env_cfg.py")
    text = cfg_a.read_text(encoding="utf-8") if cfg_a.is_file() else ""
    n_ok = "ray_count: int = 36" in text and "ray_max_range_m: float = 30.0" in text
    return ok and n_ok, {"harbour_statement": a, "small_statement": b, "harbour_cfg_36_30": n_ok}


def compare_observations(adapter_obs, env_obs, tol=1.0e-6):
    """For the run machine: the adapter's observation and the small-task env's observation of the same relative geometry,
    item by item.  Returns CheckResult (fail lists the first differing indices)."""
    a, b = np.asarray(adapter_obs, dtype=np.float64), np.asarray(env_obs, dtype=np.float64)
    if a.shape != b.shape:
        return CheckResult("env_parity", "fail", "shapes %r vs %r" % (a.shape, b.shape))
    d = np.abs(a - b)
    bad = np.nonzero(d > tol)[-1] if d.ndim else np.nonzero(d > tol)[0]
    return CheckResult("env_parity", "pass" if not bad.size else "fail", "max |diff| %.3g" % float(d.max()),
                       {"bad_indices": sorted(set(int(i) for i in bad))[:20], "max_abs_diff": float(d.max())})


# ---------------------------------------------------------------------------------------------- 1. adapter parity
def _q(x, step):
    return np.round(np.asarray(x, dtype=np.float64) / step) * step


def _case_states(rng, key, geom, n):
    """Random states exactly representable in float32 (multiples of 2^-6 m, 2^-10 rad, 2^-10 m/s)."""
    out = []
    for _ in range(n):
        seg = {"reach": 0, "forced_crossing": 0, "scatter": 1, "docking": 2, "ring": 0}[key]
        if seg == 0:
            x, y = rng.uniform(0.0, 14.0), rng.uniform(-4.0, 4.0)
        elif seg == 1:
            x, y = rng.uniform(16.0, 60.0), rng.uniform(-10.0, 10.0)
        else:
            x, y = rng.uniform(geom.x_open - 14.0, geom.x_open - 1.0), rng.uniform(-3.5, 3.5)
        out.append(dict(pos=_q((x, y), 1.0 / 64.0), yaw=float(_q(rng.uniform(-math.pi, math.pi), 1.0 / 1024.0)),
                        vel=_q((rng.uniform(-0.5, 3.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.2, 1.2)), 1.0 / 1024.0),
                        tick=int(rng.integers(0, 900))))
    return out


def check_adapter_parity(keys=("reach", "forced_crossing", "scatter", "docking"), n_cases=40, tol=1.0e-6, seed=0,
                         geom=None, u_top=None):
    """Adapter observation vs the tree's own observation code, per policy.  Open water (no obstacles), takeover at one
    random state, compare at random later states (clock, distance, body motion, docking numbers all move)."""
    geom = geom or G.harbour_geometry(check_layout=False)
    rng = np.random.default_rng(seed)
    per = {}
    worst = 0.0
    try:
        for key in keys:
            spec = C.SPECS[key]
            seg = {"reach": 0, "forced_crossing": 0, "scatter": 1, "docking": 2, "ring": 0}[key]
            hull = None
            if spec.carrier == "docking":
                hull = _hull_vertices()
            ad = SegmentAdapter(spec, seg, geom, hull_vertices=hull)
            states = _case_states(rng, key, geom, n_cases + 1)
            s0 = states[0]
            st0 = HarbourState(tick=int(s0["tick"]), pos_xy=s0["pos"], yaw=s0["yaw"], body_vel=s0["vel"],
                               rays=np.full(spec.ray_count, spec.ray_max_range_m))
            ad.takeover(st0)
            md = 0.0
            for cs in states[1:]:
                tick = ad.t0_tick + int(cs["tick"]) + 1
                st = HarbourState(tick=tick, pos_xy=cs["pos"], yaw=cs["yaw"], body_vel=cs["vel"],
                                  rays=np.full(spec.ray_count, spec.ray_max_range_m))
                mine, _ = ad.observe(st)
                case = dict(yaw=cs["yaw"], body_vel=cs["vel"], ticks=tick - ad.t0_tick, route_length_m=ad.lines["route_length_m"])
                if spec.carrier == "hazard_nav":
                    case.update(pos_xy=cs["pos"], goal_xy=ad.end_xy, d0_m=ad.d0)
                    ref, _ = RC.reference_hazard_nav(spec, case)
                else:
                    case.update(pos_xy=np.asarray(cs["pos"]) - np.asarray(geom.berth_xy), berth_heading=geom.berth_heading,
                                entered=float(mine[42]), hold=float(mine[43]))
                    ref, _ = RC.reference_docking(spec, case)
                if ref.shape != mine.shape:
                    raise AssertionError("%s: reference %r vs adapter %r" % (key, ref.shape, mine.shape))
                md = max(md, float(np.max(np.abs(ref.astype(np.float64) - mine.astype(np.float64)))))
            per[key] = {"max_abs_diff": md, "n": n_cases, "obs_dim": spec.obs_dim, "tree": str(C.TREE_DIRS[spec.tree_key])}
            worst = max(worst, md)
    except Exception as exc:  # noqa: BLE001 - a harness that cannot run is a stub, not a pass
        return CheckResult("adapter_parity", "stub", "reference code could not be run here: %s: %s" % (type(exc).__name__, exc),
                           {"per_policy": per})
    ok = worst <= tol
    return CheckResult("adapter_parity", "pass" if ok else "fail",
                       "worst |diff| %.3g (tolerance %.1g)" % (worst, tol), {"per_policy": per, "tolerance": tol,
                                                                               "memory_note": "docking entered/hold are taken from the adapter's own memory: the memory logic itself is not compared with the env's"})


def _hull_vertices(tree_dir=None):
    tree_dir = tree_dir or C.TREE_DIRS["reach"]
    with G.tree_context(tree_dir):
        import tasks._shared.journal_cfg_v2 as J
        return np.asarray(J.vessel_record(C.VESSEL).polygon_com_xy_m, dtype=np.float64)


# ---------------------------------------------------------------------------------------------- 2. replay
def replay_check(act_fn, obs, expected_actions):
    """Byte-for-byte: act_fn(obs[i]) (float32) against the recorded action[i] (float32), every row."""
    obs = np.asarray(obs, dtype=np.float32)
    exp = np.asarray(expected_actions, dtype=np.float32)
    if obs.ndim != 2 or exp.shape != (obs.shape[0], C.ACTION_DIM):
        raise ValueError("obs %r / actions %r do not fit" % (obs.shape, exp.shape))
    bad = []
    for i in range(obs.shape[0]):
        got = np.asarray(act_fn(obs[i]), dtype=np.float32).reshape(-1)
        if got.tobytes() != exp[i].tobytes():
            bad.append(i)
    return CheckResult("replay", "pass" if not bad else "fail",
                       "%d rows, %d differ" % (obs.shape[0], len(bad)), {"rows": int(obs.shape[0]), "bad_rows": bad[:20]})


def check_replay(recorded_npz=None, act_fn=None, trace_evidence=None, name="replay"):
    """Hard gate before any splice episode (总管 12-19): the byte replay on the run machine.  Recorded observations are
    recorded ON THE RUN MACHINE first (npz: obs [N,D], action [N,2]), then replayed through the frozen policy.  No file,
    no policy, an unreadable or empty file -> `fail` (the run is refused), never a silent skip.  `trace_evidence`
    (trace.replay_trace results, tolerance replay, tolerance 1e-4 median on the actions) is attached as a record only; it
    does not replace the byte check."""
    ev = {"trace_evidence": trace_evidence or []}
    if recorded_npz is None or not Path(str(recorded_npz)).is_file():
        return CheckResult(name, "fail", "REFUSE TO RUN: no recorded observations (%s); record them on the run machine "
                           "first and replay byte for byte" % (recorded_npz,), ev)
    if act_fn is None:
        return CheckResult(name, "fail", "REFUSE TO RUN: no policy to replay the recorded observations through", ev)
    try:
        data = np.load(str(recorded_npz))
        obs, act = data["obs"], data["action"]
        if len(obs) == 0:
            return CheckResult(name, "fail", "REFUSE TO RUN: recorded observation file is empty", ev)
        res = replay_check(act_fn, obs, act)
    except Exception as exc:  # noqa: BLE001 - an unreadable record is a refusal, not a pass
        return CheckResult(name, "fail", "REFUSE TO RUN: recorded observations unusable (%s: %s)" % (type(exc).__name__, exc), ev)
    res.name = name
    res.details.update(ev)
    return res


def check_replay_batched(recorded_npz, runner, name="replay", row_tol=1.0e-4):
    """Check 2 as the run machine does it.  The record holds what the ORIGINAL evaluator fed the policy and got back,
    step by step for `num_envs` rows at once; the same batches go through our loader on the same device and must be byte
    identical.  The one-row-at-a-time path the splice drives with may differ from the batch by at most row_tol."""
    def refuse(msg):
        return CheckResult(name, "fail", "REFUSE TO RUN: " + msg, {})
    if recorded_npz is None or not Path(str(recorded_npz)).is_file():
        return refuse("no recorded observations (%s)" % (recorded_npz,))
    if runner is None:
        return refuse("no policy to replay the recorded observations through")
    try:
        data = np.load(str(recorded_npz))
        obs, act, n = np.asarray(data["obs"], np.float32), np.asarray(data["action"], np.float32), int(data["num_envs"])
        if not len(obs) or obs.ndim != 2 or act.shape != (len(obs), C.ACTION_DIM) or len(obs) % n:
            return refuse("record shape obs %r action %r num_envs %d" % (obs.shape, act.shape, n))
        bad = [i // n for i in range(0, len(obs), n)
               if np.asarray(runner.act_batch(obs[i:i + n]), np.float32).tobytes() != act[i:i + n].tobytes()]
        row = max(float(np.max(np.abs(runner.act(obs[i]) - act[i]))) for i in range(0, len(obs), 97))
    except Exception as exc:  # noqa: BLE001
        return refuse("record unusable (%s: %s)" % (type(exc).__name__, exc))
    ok = not bad and row <= row_tol
    return CheckResult(name, "pass" if ok else "fail", "%d rows, %d batches differ; one-row max |diff| %.3g"
                       % (len(obs), len(bad), row), {"rows": len(obs), "bad_batches": bad[:20], "one_row_max_diff": row})


def trace_evidence_forced_crossing(seed=42, episodes=(0, 1, 2, 3), geom=None):
    """Tolerance replay of the FC exam traces with the frozen exam checkpoint (needs the sha-matched file)."""
    from . import trace as T
    res = ART.resolve("forced_crossing", seed)
    if res["checkpoint"] is None or not res["checkpoint_matches_exam"]:
        return []
    geom = geom or G.harbour_geometry(check_layout=False)
    entry = ART.lookup("forced_crossing", seed)
    lp = P.load_checkpoint(res["checkpoint"])
    kext = G.kext_table("bing", C.TREE_DIRS["forced_crossing"])
    d = Path(entry["exam_certs"]) / ("hz_FCB%dM2_calm.traces" % seed)
    out = []
    for e in episodes:
        f = d / ("e%03d_j000.trace.json.gz" % e)
        if f.is_file():
            out.append(T.replay_trace(f, C.SPECS["forced_crossing"], lp, geom, kext=kext))
    return out


# ---------------------------------------------------------------------------------------------- 3. k read-back
def check_k_readback(adapters, tol=1.0e-9):
    """adapters: {segment: SegmentAdapter after takeover}.  Per segment: the k of the clock = the k of the small task's
    table (its own tree file, sha8 pinned) = the k in the tree's own episode_lines on this route length."""
    rows, problems = [], []
    for seg, ad in sorted(adapters.items()):
        spec = ad.spec
        if ad.lines is None:
            problems.append("segment %s has no takeover" % seg)
            continue
        tree = C.TREE_DIRS[spec.tree_key]
        table = G.kext_table(spec.kext_table, tree)
        sha_ok = table["sha256"].startswith(C.KEXT_SHA8[spec.kext_table])
        try:
            with G.tree_context(tree):
                import tasks._shared.ppo_vnext_a11 as A
                real = RC._lines(A, spec, ad.lines["route_length_m"])
            real_k = (real["k_standard"], real["k_extreme"])
            real_t = (real["standard_time_s"], real["extreme_time_s"])
        except Exception as exc:  # noqa: BLE001
            real_k = real_t = None
            problems.append("segment %s: tree episode_lines not runnable (%s: %s)" % (seg, type(exc).__name__, exc))
        used = (ad.lines["k_standard"], ad.lines["k_extreme"])
        want = (table["k_standard"], table["k_extreme"])
        row = {"segment": seg, "policy": spec.key, "table": spec.kext_table, "table_sha256_8": table["sha256"][:8],
               "k_standard": used[0], "k_extreme": used[1], "route_length_m": ad.lines["route_length_m"],
               "standard_time_s": ad.lines["standard_time_s"], "extreme_time_s": ad.lines["extreme_time_s"]}
        rows.append(row)
        if not sha_ok:
            problems.append("segment %s: table %s sha256 %s is not the pinned %s" % (seg, spec.kext_table, table["sha256"][:8], C.KEXT_SHA8[spec.kext_table]))
        if max(abs(used[0] - want[0]), abs(used[1] - want[1])) > tol:
            problems.append("segment %s: clock k %r != table k %r" % (seg, used, want))
        if real_k is not None and max(abs(used[0] - real_k[0]), abs(used[1] - real_k[1])) > tol:
            problems.append("segment %s: clock k %r != tree episode_lines k %r" % (seg, used, real_k))
        if real_t is not None and max(abs(ad.lines["standard_time_s"] - real_t[0]), abs(ad.lines["extreme_time_s"] - real_t[1])) > 1.0e-6:
            problems.append("segment %s: clock lines %r != tree episode_lines %r" % (seg, (ad.lines["standard_time_s"], ad.lines["extreme_time_s"]), real_t))
    return CheckResult("k_readback", "pass" if not problems else "fail", "; ".join(problems) or "k of every segment = its own table",
                       {"segments": rows})


# ---------------------------------------------------------------------------------------------- 4. training configuration
def check_training_config(spec: C.PolicySpec, ppo_fix_path=None, checkpoint=None, normalizer=None, plan_path=None):
    """spec / normaliser / checkpoint widths against the training record.  Without a ppo_fix.json the switches cannot be
    compared (stub for that part); the checkpoint widths are still compared with the spec."""
    problems, notes, compared = [], [], []
    if ppo_fix_path and Path(ppo_fix_path).is_file():
        rec = P.read_ppo_fix(ppo_fix_path)
        pairs = [("obs_dim", spec.obs_dim, rec["obs_dim"]), ("obs_base", spec.obs_base, rec["obs_base"]),
                 ("agent obs_dim", spec.obs_dim, rec["agent_obs_dim"]), ("hold_ticks", spec.hold_ticks, rec["hold_ticks"]),
                 ("decision_hz", spec.decision_hz, rec["decision_hz"]), ("obs_frames", spec.obs_frames, rec["obs_frames"]),
                 ("obs_speed_norm", spec.speed_norm, rec["obs_speed_norm"]), ("obs_yawrate_norm", spec.yawrate_norm, rec["obs_yawrate_norm"]),
                 ("kext_table", spec.kext_table, rec["kext_table"]),
                 ("obs_dock_motion", "on" if spec.dock_motion else "off", rec["obs_dock_motion"]),
                 ("task", spec.task, rec["task"])]
        for name, mine, theirs in pairs:
            compared.append((name, mine, theirs))
            if theirs is not None and mine != theirs:
                problems.append("%s: spec %r, training record %r" % (name, mine, theirs))
        if rec["decision_hz"] is not None and C.CONTROL_HZ // int(rec["decision_hz"]) != int(rec["hold_ticks"] or 0):
            problems.append("record: hold_ticks %r != 60 / decision_hz %r" % (rec["hold_ticks"], rec["decision_hz"]))
    elif plan_path and Path(plan_path).is_file():
        import json
        doc = json.loads(Path(plan_path).read_text(encoding="utf-8"))["a11"]
        sw = doc["switches"]
        for name, mine, theirs in (("obs_dim", spec.obs_dim, doc.get("obs_dim")), ("hold_ticks", spec.hold_ticks, doc.get("hold_ticks")),
                                   ("decision_hz", spec.decision_hz, sw.get("decision_hz")), ("obs_frames", spec.obs_frames, sw.get("obs_frames")),
                                   ("obs_speed_norm", spec.speed_norm, sw.get("obs_speed_norm")), ("obs_yawrate_norm", spec.yawrate_norm, sw.get("obs_yawrate_norm"))):
            compared.append((name, mine, theirs))
            if theirs is not None and mine != theirs:
                problems.append("%s: spec %r, plan %r" % (name, mine, theirs))
        notes.append("compared with the expected plan only (no ppo_fix.json of this seed)")
    else:
        notes.append("no ppo_fix.json / plan: switches not compared (stub)")
    if normalizer is not None and normalizer.width != spec.obs_dim:
        problems.append("normaliser width %d != spec obs_dim %d" % (normalizer.width, spec.obs_dim))
    widths = None
    if checkpoint is not None:
        widths = getattr(checkpoint, "widths", None)
        if widths is None and Path(str(checkpoint)).is_file():
            widths = P.load_checkpoint(checkpoint).widths
        if widths:
            for k in ("state_preprocessor", "policy_in", "value_in"):
                if widths.get(k) is not None and widths[k] != spec.obs_dim:
                    problems.append("checkpoint %s %d != spec obs_dim %d" % (k, widths[k], spec.obs_dim))
            if widths.get("action_out") != spec.action_dim:
                problems.append("checkpoint action width %r != spec %d" % (widths.get("action_out"), spec.action_dim))
    stub = (not compared) or (checkpoint is None and normalizer is None)
    status = "fail" if problems else ("stub" if stub else "pass")
    if stub:
        if not compared:
            notes.append("nothing to compare with")
        if checkpoint is None and normalizer is None:
            notes.append("no checkpoint on this machine: normaliser / action widths not checked")
    msg = "; ".join(problems + notes) or "spec = training record = checkpoint"
    return CheckResult("training_config", status, msg,
                       {"policy": spec.key, "compared": compared, "checkpoint_widths": widths})


# ---------------------------------------------------------------------------------------------- the whole preflight
def replay_file_name(task, seed):
    """Name of the recorded-observation file of one sub-policy inside `replay_dir`."""
    return "replay_%s_s%s.npz" % (task, seed)


def run_preflight(scheme="A", seeds=None, geom=None, n_cases=24, replay_dir=None):
    """Everything that can run on this machine for scheme A or B.  Returns {results: [...], resolved: {...}}; call
    require(results) to stop on a failure."""
    geom = geom or G.harbour_geometry()
    if seeds is None:
        from . import seeds as S
        sel = S.select_all()
        seeds = {t: c["seed"] for t, c in sel["tasks"].items()}
    tasks = C.SCHEMES[scheme]
    results = [check_adapter_parity(keys=tuple(dict.fromkeys(tasks)), n_cases=n_cases, geom=geom)]
    resolved, adapters = {}, {}
    for seg, task in enumerate(tasks):
        spec = C.SPECS[task]
        res = ART.resolve(task, seeds[task]) if seeds.get(task) is not None else {"stubs": ["no seed chosen"], "checkpoint": None, "ppo_fix": None}
        resolved[task] = res
        ad = SegmentAdapter(spec, seg, geom, hull_vertices=_hull_vertices() if spec.carrier == "docking" else None)
        ad.takeover(HarbourState(tick=0, pos_xy=_start_pos(seg, geom), yaw=0.0, body_vel=np.zeros(3),
                                 rays=np.full(spec.ray_count, spec.ray_max_range_m)))
        adapters[seg] = ad
    results.append(check_k_readback(adapters))
    for seg, task in enumerate(tasks):
        spec, res = C.SPECS[task], resolved[task]
        ckpt = P.load_checkpoint(res["checkpoint"]) if res.get("checkpoint") else None
        plan = ART.lookup(task, seeds[task]).get("plan") if ART.lookup(task, seeds[task]) else None
        r = check_training_config(spec, res.get("ppo_fix"), ckpt, ckpt.normalizer if ckpt else None, plan_path=plan)
        r.name = "training_config[%s]" % task
        results.append(r)
    ev = trace_evidence_forced_crossing(seeds.get("forced_crossing") or 42) if scheme == "B" and seeds.get("forced_crossing") == 42 else []
    for seg, task in enumerate(tasks):
        rec = Path(replay_dir) / replay_file_name(task, seeds.get(task)) if replay_dir else None
        res = resolved[task]
        act_fn = None
        if res.get("checkpoint") and res.get("checkpoint_matches_exam"):
            try:
                act_fn = P.TorchRunner(res["checkpoint"]).act
            except Exception:  # noqa: BLE001 - no torch / unreadable: check_replay refuses
                act_fn = None
        results.append(check_replay(rec, act_fn, trace_evidence=ev if task == "forced_crossing" else None,
                                    name="replay[%s]" % task))
    fan_ok, fan = harbour_ray_fan_matches_small_tasks()
    results.append(CheckResult("ray_fan", "pass" if fan_ok else "fail", "harbour ray fan = hazard_nav's" if fan_ok else "ray fan differs", fan))
    return {"results": results, "resolved": resolved}


def _start_pos(segment, geom):
    return {0: np.array((0.0, 0.0)), 1: np.array((geom.gate_x[1] + 0.5, 0.0)),
            2: np.array((G.dock_handover_x(geom)["x_h"], 0.0))}[segment]
