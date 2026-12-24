"""A08 change A CPU tests: PID variant v3 = planner side hold (USVBENCH_PID_VARIANT, default v2). No Isaac, no GPU.

v3 (classical_planner_pid.JournalMemoryPlannerController._plan_env, certificate name planner_los_pid_mem_v3): at a
replan the boat keeps [its position, rest of the previous plan] instead of the new plan when no gate was passed since
the old plan, the new plan is complete (not truncated), both plans end at the same point, every segment of the kept
plan is clear of the current map at ladder[0] - 0.05 m and it is at most 2 boat lengths (2 x 1.2 m x s, untested
value) longer than the new plan. v2 is the frozen planner_los_pid_mem_v2.

pytest part (one process; REAL HazardNavEnv on journal_test_support's stub DirectRLEnv as the controller base, the
planning map and targets injected for the geometry tests):
  * v2 is the default, an unknown variant is refused, v2 controllers carry no side-hold state in their output;
  * v3 keeps the previous side when it is still clear (a mirrored plan around a pillar on the route is kept);
  * v3 replans when the old plan becomes blocked, ends elsewhere or a gate was passed;
  * a v3 certificate header validates (validate_cert_v3 planner_memory_errors + planner_configuration_errors and the
    schema $def planner_memory), a v2 header with the side-hold block or a v3 header without it is refused, the
    side-hold constants are pinned; registration in eval_protocol.KNOWN_SCIENTIFIC_ENV and run_cell's table.
script part (bit identity vs the parent commit; ONE python process per arm, the arms differ only in which
classical_planner_pid.py file is loaded and in USVBENCH_PID_VARIANT):
  python -I -B test_pid_v3_sidehold.py arm PLANNER_FILE LABEL OUT_DIR [MAX_STEPS]
  python -I -B test_pid_v3_sidehold.py compare OUT_DIR LABEL_A LABEL_B [--v3 LABEL_V3]
  each arm: REAL HazardNavEnv scatter calm (2 envs, BlueBoat) + REAL cert_v3.CertificateRun + the evaluator's record
  loop (classical_planner_pid.py _run_isaac_eval: controller.reset(done) then the record with controller,
  planner_memory_episode, pid_variant); writes LABEL.json (sha256 of every command, the records, the telemetry).
Run: python -I -B -m pytest -p no:cacheprovider scripts/test_pid_v3_sidehold.py -q
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
TREE = SCRIPTS.parent
for _p in (str(SCRIPTS), str(TREE / "tasks" / "hazard_nav")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

VESSEL = "blueboat_v2"
SEED = 42
ENV_VAR = "USVBENCH_PID_VARIANT"


# ------------------------------------------------------------------------------------------- fixtures --
_FAM = {}


def family():
    import journal_test_support as S
    if "F" not in _FAM:
        S.install_isaaclab_stubs()
        _FAM["F"] = S.load_family()
    return S, _FAM["F"]


def real_env(task="scatter", n=2, episodes=8):
    S, F = family()
    pool = S.admitted_pool(F, task, VESSEL, num_envs=n, episodes=tuple(range(episodes)))
    cfg = S.journal_cfg(F, task, VESSEL, num_envs=n, pool=pool)
    return S.make_env(F, cfg), cfg


def controller(cp, env, cfg):
    """The evaluator's journal construction (classical_planner_pid._run_isaac_eval, default CLI values)."""
    import journal_controllers as jc
    s = jc.length_scale(VESSEL)
    return cp.JournalMemoryPlannerController(
        env, replan_every=60, waypoint_spacing_m=2.0 * s, accept_radius_m=1.0 * s, plan_cell_m=0.25 * s,
        ladder=cp.journal_memory_ladder(VESSEL), gains=jc.load_gains(VESSEL), max_range_m=jc.ray_max_range(cfg),
        vessel=VESSEL)


# ------------------------------------------------------------------------------------------- pytest --
def _geometry_controller(monkeypatch, variant, centers, radii, goal):
    import torch  # noqa: F401
    import classical_planner_pid as cp
    if variant is None:
        monkeypatch.delenv(ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(ENV_VAR, variant)
    env, cfg = real_env("reach", n=1, episodes=1)
    env.reset()
    ctl = controller(cp, env, cfg)
    ctl.act()                                         # reads the ray map once (the journal planner needs it)
    state = {"centers": np.asarray(centers, float).reshape(-1, 2), "radii": np.asarray(radii, float),
             "goal": np.asarray(goal, float).reshape(1, 2)}
    ctl._obstacles_np = lambda i: (state["centers"], state["radii"])
    ctl._targets_np = lambda i, g: state["goal"]
    return cp, ctl, state


def _side(plan, center):
    """+1 when the pillar is left of the plan at its closest approach, -1 right."""
    best = (math.inf, 0)
    for a, b in zip(plan[:-1], plan[1:]):
        ab = b - a
        t = float(np.clip((center - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
        q = a + t * ab
        d = float(np.linalg.norm(center - q))
        if d < best[0]:
            best = (d, 1 if ab[0] * (center[1] - q[1]) - ab[1] * (center[0] - q[0]) > 0 else -1)
    return best[1]


PILLAR = np.array([10.0, 0.0])
START = np.array([0.0, 0.0])
GOAL = np.array([20.0, 0.0])


def test_v2_is_default_and_unknown_variants_are_refused(monkeypatch):
    import pytest
    import classical_planner_pid as cp
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert cp.pid_variant() == "v2"
    monkeypatch.setenv(ENV_VAR, "v2")
    assert cp.pid_variant() == "v2"
    monkeypatch.setenv(ENV_VAR, "v4")
    with pytest.raises(ValueError):
        cp.pid_variant()
    _cp, ctl, _s = _geometry_controller(monkeypatch, None, [PILLAR], [1.0], GOAL)
    assert ctl.side_hold is False and ctl.pid_variant_episode(0) is None
    assert ctl.controller_name() == "planner_los_pid_mem_v2"


def test_v3_keeps_the_previous_side_when_it_is_still_clear(monkeypatch):
    cp, ctl, st = _geometry_controller(monkeypatch, "v3", [PILLAR], [1.0], GOAL)
    assert ctl.side_hold and ctl.controller_name() == "planner_los_pid_mem_v3"
    ctl._plan_env(0, START, 0)
    first = ctl.plans[0].copy()
    side = _side(first, PILLAR)
    mirrored = first * np.array([1.0, -1.0])           # the same route around the other side (symmetric map)
    assert _side(mirrored, PILLAR) == -side
    ctl.plans[0], ctl.wp_index[0] = mirrored, 0
    before = ctl.side_holds
    ctl._plan_env(0, START, 0)
    assert ctl.side_holds == before + 1
    assert _side(ctl.plans[0], PILLAR) == -side                    # the old side is kept ...
    assert np.array_equal(ctl.plans[0], np.vstack((START, mirrored[0:])))
    assert int(ctl.wp_index[0]) == 0 and ctl.replan_in[0] == ctl.replan_every
    # ... while v2 on the same inputs takes the planner's own side
    _cp2, v2, _ = _geometry_controller(monkeypatch, "v2", [PILLAR], [1.0], GOAL)
    v2._plan_env(0, START, 0)
    v2.plans[0], v2.wp_index[0] = mirrored, 0
    v2._plan_env(0, START, 0)
    assert np.array_equal(v2.plans[0], first) and _side(v2.plans[0], PILLAR) == side


def test_v3_replans_when_the_old_plan_is_blocked_ends_elsewhere_or_a_gate_was_passed(monkeypatch):
    cp, ctl, st = _geometry_controller(monkeypatch, "v3", [PILLAR], [1.0], GOAL)
    ctl._plan_env(0, START, 0)
    first = ctl.plans[0].copy()
    side = _side(first, PILLAR)
    mirrored = first * np.array([1.0, -1.0])
    # (a) a new obstacle on the mirrored side: the old plan is blocked -> the fresh plan
    blocker = PILLAR + np.array([0.0, side * 2.0])          # on the mirrored plan's side
    st["centers"] = np.vstack((PILLAR, blocker))
    st["radii"] = np.array([1.0, 0.6])
    ctl.plans[0], ctl.wp_index[0] = mirrored, 0
    ctl._plan_env(0, START, 0)
    assert ctl.side_holds == 0 and _side(ctl.plans[0], PILLAR) == side
    fresh = ctl.plans[0].copy()
    hg = cp.hazard_geometry()
    assert any(hg.direct_segment_blocked(a, b, st["centers"], st["radii"], inflation_m=ctl.ladder[0] - 0.05)
               for a, b in zip(np.vstack((START, mirrored))[:-1], np.vstack((START, mirrored))[1:])
               if float(np.linalg.norm(b - a)) > 1e-9)
    # (b) the old plan ends elsewhere (condition 3) -> the fresh plan
    st["centers"], st["radii"] = PILLAR.reshape(1, 2), np.array([1.0])
    other_end = mirrored.copy()
    other_end[-1] = other_end[-1] + np.array([0.0, 3.0])
    ctl.plans[0], ctl.wp_index[0] = other_end, 0
    ctl._plan_env(0, START, 0)
    assert ctl.side_holds == 0 and np.array_equal(ctl.plans[0], first)
    # (c) the old plan is much longer than the new one (slack 2 x 1.2 m x s) -> the fresh plan
    detour = np.vstack((mirrored[:1], mirrored[:1] + np.array([0.0, side * 6.0]), mirrored[1:]))
    ctl.plans[0], ctl.wp_index[0] = detour, 0
    ctl._plan_env(0, START, 0)
    assert ctl.side_holds == 0 and np.array_equal(ctl.plans[0], first)
    # (d) a gate was passed since the old plan was made (condition 1) -> the fresh plan
    ctl.plans[0], ctl.wp_index[0], ctl.planned_gate[0] = mirrored, 0, 0
    ctl._plan_env(0, START, 1)
    assert ctl.side_holds == 0 and np.array_equal(ctl.plans[0], first)
    del fresh


def test_v3_episode_count_follows_reset(monkeypatch):
    import torch
    cp, ctl, st = _geometry_controller(monkeypatch, "v3", [PILLAR], [1.0], GOAL)
    ctl._plan_env(0, START, 0)
    ctl.plans[0], ctl.wp_index[0] = ctl.plans[0] * np.array([1.0, -1.0]), 0
    ctl._plan_env(0, START, 0)
    assert ctl.side_holds == 1
    ctl.reset(torch.tensor([True]))
    assert ctl.pid_variant_episode(0) == {"variant": "v3", "side_holds": 1}
    ctl.reset(torch.tensor([True]))
    assert ctl.pid_variant_episode(0) == {"variant": "v3", "side_holds": 0}
    assert ctl.side_hold_telemetry() == {"side_holds": 1}


def _v3_header(vessel=VESSEL, carrier="hazard_nav"):
    import classical_planner_pid as cp
    import test_planner_memory_pins as pins
    task = "path_hazard" if carrier == "path_hazard" else "fortress"
    h = pins.memory_header(vessel, task=task, carrier=carrier)
    name = cp.PID_V3_CONTROLLER_NAME
    h["controller"]["name"] = name
    c = h["controller"]["configuration"]
    c["controller"] = name
    c["ray_memory"]["controller_name"] = name
    import planner_memory as pm
    c["side_hold"] = {**cp.side_hold_stamp(pm.vessel_terms(vessel)["length_scale"]), "telemetry": {"side_holds": 3}}
    return json.loads(json.dumps(h))


def test_v3_certificate_header_validates_and_is_pinned():
    import validate_cert_v3 as v
    import test_planner_memory_pins as pins
    from jsonschema import Draft202012Validator
    schema = json.loads((SCRIPTS / "cert_v3.schema.json").read_text(encoding="ascii"))
    sub = {"$defs": schema["$defs"], "$ref": "#/$defs/planner_memory"}
    root = SCRIPTS.parent
    for vessel in ("blueboat_v2", "wamv_vrx_v2_opt1"):
        for carrier in ("hazard_nav", "path_hazard"):
            h = _v3_header(vessel, carrier)
            assert v.planner_memory_errors(h, code_root=root) == []
            assert v.planner_configuration_errors(h, code_root=root) == []
            assert list(Draft202012Validator(sub).iter_errors(h["controller"]["configuration"]["ray_memory"])) == []
    unfinished = _v3_header()
    unfinished["complete"] = False
    unfinished["controller"]["configuration"]["side_hold"]["telemetry"] = None
    unfinished["controller"]["configuration"]["ray_memory"]["telemetry"] = None
    assert v.planner_configuration_errors(unfinished) == [] and v.planner_memory_errors(unfinished) == []
    # v2 headers unchanged and valid; the side-hold block is refused on them, required on v3
    v2 = pins.memory_header(VESSEL)
    assert v.planner_configuration_errors(v2) == [] and v.planner_memory_errors(v2) == []
    bad = copy.deepcopy(v2)
    bad["controller"]["configuration"]["side_hold"] = _v3_header()["controller"]["configuration"]["side_hold"]
    assert v.planner_configuration_errors(bad)
    missing = _v3_header()
    del missing["controller"]["configuration"]["side_hold"]
    assert v.planner_configuration_errors(missing)
    tampers = [
        lambda c: c["side_hold"].update(slack_lengths=5.0),
        lambda c: c["side_hold"].update(slack_m=1.0),
        lambda c: c["side_hold"].update(check_inflation_offset_m=0.0),
        lambda c: c["side_hold"].update(rule="other"),
        lambda c: c["side_hold"].update(extra=1),
        lambda c: c["side_hold"]["telemetry"].update(side_holds=-1),
        lambda c: c["side_hold"].update(telemetry=None),             # a complete certificate needs the count
    ]
    for k, fn in enumerate(tampers):
        h = _v3_header()
        fn(h["controller"]["configuration"])
        assert v.planner_configuration_errors(h), k
    wrong_block_name = _v3_header()
    wrong_block_name["controller"]["configuration"]["ray_memory"]["controller_name"] = "planner_los_pid_mem_v2"
    assert v.planner_memory_errors(wrong_block_name)


def test_registration_in_eval_protocol_and_run_cell(monkeypatch):
    import eval_protocol
    import run_cell
    import validate_cert_v3 as v
    import classical_planner_pid as cp
    assert ENV_VAR in eval_protocol.KNOWN_SCIENTIFIC_ENV and cp.PID_VARIANT_ENV == ENV_VAR
    assert v.PLANNER_MEMORY_CONTROLLERS == {"planner_los_pid_mem_v2": "planner_los_pid",
                                            cp.PID_V3_CONTROLLER_NAME: "planner_los_pid"}
    monkeypatch.delenv(ENV_VAR, raising=False)
    for fam in ("hazard_nav", "path_hazard"):
        assert run_cell._evaluator_for("classical", fam, journal=True) is run_cell.JOURNAL_MEMORY_PLANNER
    monkeypatch.setenv(ENV_VAR, "v3")
    for fam in ("hazard_nav", "path_hazard"):
        e = run_cell._evaluator_for("classical", fam, journal=True)
        assert e is run_cell.JOURNAL_MEMORY_PLANNER_V3 and e["controller_name"] == cp.PID_V3_CONTROLLER_NAME
        assert e["script"] == run_cell.JOURNAL_MEMORY_PLANNER["script"]
    assert run_cell._evaluator_for("classical", "path_following", journal=True) is run_cell.JOURNAL_AVOID_BASELINE


# ---------------------------------------------------------------------------------------- script arms --
def _load_planner(path):
    spec = importlib.util.spec_from_file_location("classical_planner_pid", str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules["classical_planner_pid"] = module
    spec.loader.exec_module(module)
    return module


def arm(planner_file, label, out_dir, max_steps):
    import torch
    torch.set_num_threads(1)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / (label + ".json")
    if target.exists():
        raise SystemExit("exists " + str(target))
    cp = _load_planner(planner_file)
    import cert_v3
    cert_v3.utc_now = lambda: "2026-11-27T00:00:00Z"
    # the cell as test_usvb_trace.fam_hazard_nav builds it (protocol resolved, calm-twin plan, then the env)
    import eval_protocol as EP
    S, F = family()
    n = 2
    pool = S.admitted_pool(F, "scatter", VESSEL, num_envs=n, episodes=tuple(range(8)))
    cfg = S.journal_cfg(F, "scatter", VESSEL, num_envs=n, pool=pool)
    args = SimpleNamespace(eval_seed=SEED, level=0, num_envs=n, episodes=2 * n, device=None, extra_sets=[], suite=[],
                           suite_file=None, out=None, calm_twin=None, calm_twin_record=False, release_descriptor=None)
    EP.resolve_protocol(cfg, args)
    EP.plan_calm_twin(cfg, args, EP.controller_identity("p_test", "test_pid_v3_sidehold.py", {}))
    env = S.make_env(F, cfg)
    # test-only header shims for the fixture pool (not a pinned release pool), identical in every arm
    # (test_usvb_trace.shims)
    hdr = getattr(env, "dynamic_hazard_header", None)
    if isinstance(hdr, dict):
        if not isinstance(hdr.get("grid"), dict):
            hdr["grid"] = {"num_envs": n, "episodes": 8}
        if hdr.get("pool_pinned", True) is False:
            hdr["pool_pinned"] = True
        if hdr.get("pool_manifest_sha256") is None and getattr(env.cfg, "journal_d7_pool_manifest_sha256", None) is None \
                and getattr(env, "journal_d7_pool_manifest_sha256", None) is None:
            hdr["pool_manifest_sha256"] = "0" * 64
    ctl = controller(cp, env, cfg)
    name = ctl.controller_name() if hasattr(ctl, "controller_name") else "planner_los_pid_mem_v2"
    ticks = [0]

    def clock():
        ticks[0] += 1
        return ticks[0] * 1e-4
    data = env.robot.data
    if isinstance(data, SimpleNamespace) and not hasattr(data, "root_com_pos_w"):
        class _Data(SimpleNamespace):   # fixture data lacks the position views cert_v3's d0 snapshot reads
            @property
            def root_pos_w(self):
                return self.root_link_pose_w[:, :3]

            @property
            def root_com_pos_w(self):
                return self.root_link_pose_w[:, :3]
        env.robot.data = _Data(**vars(data))
    cert = cert_v3.CertificateRun(
        base=env, env_cfg=cfg, evaluator=str(SCRIPTS / "classical_planner_pid.py"),
        task="Isaac-USV-Scatter-BlueBoat-Journal-Direct-v1", controller=name, controller_config={"test": True},
        checkpoint=None, eval_seed=SEED, level=0, episodes_requested=4, overrides=[],
        argv=["test_pid_v3_sidehold.py"], cli_args={"suite": [], "vessel": "blueboat"},
        runtime={"hostname": "cpu-test-engine", "gpu_device": "cpu", "note": "CPU stub engine (test)"},
        clock=clock, synchronize=lambda: None)
    env.reset()
    cert.after_reset()
    cmd = hashlib.sha256()
    records, ep_counter, quota, step = [], [0, 0], cert.quota, 0
    while any(c < quota for c in ep_counter) and step < max_steps:
        with cert.time_controller(), torch.inference_mode():
            actions = ctl.act()
        cmd.update(actions.detach().cpu().contiguous().numpy().tobytes())
        with cert.time_environment():
            _obs, _rew, term, trunc, _ = env.step(actions)
        cert.after_step()
        step += 1
        done = term | trunc
        done = done.squeeze(-1) if done.dim() > 1 else done
        ctl.reset(done)
        for i in torch.nonzero(done).flatten().tolist():
            if ep_counter[i] >= quota:
                cert.discard_episode(i)
                ep_counter[i] += 1
                continue
            rec = {"env": i, "ep": ep_counter[i], "controller": name, "success": bool(env.episode_success[i]),
                   "terminated": bool(term.reshape(-1)[i]), "truncated": bool(trunc.reshape(-1)[i]),
                   "tts_s": (None if math.isnan(float(env.time_to_success[i])) else float(env.time_to_success[i])),
                   "path_length_m": float(env.episode_path_length[i])}
            if hasattr(env, "episode_min_clearance"):
                rec["min_clearance_m"] = float(env.episode_min_clearance[i])
            # the evaluator's planner fields (classical_planner_pid.py _run_isaac_eval record loop)
            finished_episode = getattr(ctl, "finished_episode", None)
            if callable(finished_episode):
                rec["planner_memory_episode"] = finished_episode(i)
            pid_variant_episode = getattr(ctl, "pid_variant_episode", None)
            if callable(pid_variant_episode):
                block = pid_variant_episode(i)
                if block is not None:
                    rec["pid_variant"] = block
            records.append(cert.finish_episode(i, rec))
            ep_counter[i] += 1
    text = json.dumps(records, sort_keys=True, default=str, allow_nan=True)
    result = {"label": label, "planner_file": str(planner_file),
              "planner_sha256": hashlib.sha256(Path(planner_file).read_bytes()).hexdigest(),
              "variant_env": os.environ.get(ENV_VAR), "controller_name": name, "steps": step,
              "command_sha256": cmd.hexdigest(), "records_sha256": hashlib.sha256(text.encode()).hexdigest(),
              "records": json.loads(text), "telemetry": ctl.telemetry(),
              "side_holds": getattr(ctl, "side_holds", None), "plan_calls": ctl.plan_calls}
    with open(target, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=str)
    print(label, "steps", step, "records", len(records), "cmd", result["command_sha256"][:16],
          "rec", result["records_sha256"][:16], "side_holds", result["side_holds"], flush=True)


def compare(out_dir, a, b, v3=None):
    out_dir = Path(out_dir)
    A = json.loads((out_dir / (a + ".json")).read_text(encoding="utf-8"))
    B = json.loads((out_dir / (b + ".json")).read_text(encoding="utf-8"))
    ok = True
    for key in ("steps", "command_sha256", "records_sha256", "telemetry", "plan_calls", "controller_name"):
        same = A[key] == B[key]
        ok &= same
        print("%s %s %s == %s" % ("PASS" if same else "FAIL", key, str(A[key])[:40], str(B[key])[:40]))
    no_field = all("pid_variant" not in r for r in A["records"] + B["records"])
    ok &= no_field
    print("%s no pid_variant field in v2 records" % ("PASS" if no_field else "FAIL"))
    if v3:
        C = json.loads((out_dir / (v3 + ".json")).read_text(encoding="utf-8"))
        from jsonschema import Draft202012Validator
        schema = json.loads((SCRIPTS / "cert_v3.schema.json").read_text(encoding="ascii"))
        val = Draft202012Validator({"$defs": schema["$defs"], "$ref": "#/$defs/episode"})
        errs = [e.message for r in C["records"] for e in val.iter_errors(r)]
        errs_v2 = [e.message for r in A["records"] for e in val.iter_errors(r)]
        fields = all(r.get("pid_variant", {}).get("variant") == "v3" and isinstance(r["pid_variant"]["side_holds"], int)
                     for r in C["records"])
        good = (not errs) and fields and C["controller_name"] == "planner_los_pid_mem_v3" and \
            all(r["controller"] == "planner_los_pid_mem_v3" for r in C["records"])
        ok &= good
        print("%s v3 records: schema $defs/episode errors %d (v2 records: %d), pid_variant on every record %s, "
              "names v3, side_holds total %s, per record %s, commands differ from v2 %s"
              % ("PASS" if good else "FAIL", len(errs), len(errs_v2), fields, C["side_holds"],
                 [r["pid_variant"]["side_holds"] for r in C["records"]], C["command_sha256"] != A["command_sha256"]))
    print("ALL PASS" if ok else "SOME FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "arm":
        arm(Path(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 2400)
    elif sys.argv[1] == "compare":
        rest = sys.argv[2:]
        v3 = None
        if "--v3" in rest:
            k = rest.index("--v3")
            v3 = rest[k + 1]
            rest = rest[:k]
        sys.exit(0 if compare(*rest, v3=v3) else 1)
