"""A06 CPU test: recording ON vs OFF leaves the certificate byte-identical, and the ON run's traces are complete.

One arm per PROCESS (an evaluator run is one process; the fixtures install family-specific isaaclab stubs), on the
REAL family env of the family's CPU test engine (toy rigid-body integrator -- plumbing, NOT the benchmark physics):
  arm off: USVB_TRACE=0  -> usvb_trace.attach returns None (module imported anyway, as in the evaluators)
  arm on : USVB_TRACE=1  -> traces written to <cell>/cert.traces/ (the default folder of --out <cell>/cert.json)
each arm = fresh env + the REAL cert_v3.CertificateRun + the evaluator loop (classical_planner_pid.py:1553-1655 /
eval_v6_frozen.py:236-354: per-env quota, finish_episode / discard_episode, publish_calm_twin, cert.build), with the
SAME --out path in both arms. Deterministic stand-ins, identical in both arms: CertificateRun(clock=counter,
synchronize=no-op, runtime=fixed), cert_v3.utc_now fixed; test shims on the D7 header only where the fixture pool is
not a pinned release pool (grid, manifest digest, pinned flag). Checks (compare mode):
  1. certificate JSON (sort_keys) sha256 on == off  (the A06 requirement), and the per-step env outputs
     (obs, reward, terminated, truncated, root pose) sha256 on == off;
  2. on: one trace per counted record; samples = control steps + 1; terminal sample code != 0 and == the record's
     termination reason; consistency ok; decode round trip; index.json written.
usage (one python process at a time):
  python -I -B test_usvb_trace.py arm CELL off|on OUT_ROOT [MAX_STEPS] [CALM_SIDECAR]
  python -I -B test_usvb_trace.py compare OUT_ROOT
  CELL: reach_calm | scatter_calm | scatter_dynamicD3 | scatter_appearingD2 | path_following_calm |
        station_keeping_calm | path_hazard_calm | docking_calm | harbour_calm
"""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
TREE = SCRIPTS.parent
MODE = sys.argv[1]
FAMILY = sys.argv[2] if MODE == "arm" else "compare"
for p in (str(SCRIPTS),):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch  # noqa: E402

torch.set_num_threads(1)
SEED = 42
RESULTS = []
POOL_ROOT = None


def check(name, ok, detail=None):
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail})
    print("%s %s%s" % ("PASS" if ok else "FAIL", name, "" if detail is None else "  %s" % (detail,)), flush=True)


# ------------------------------------------------------------------------------------------ families --
def fam_hazard_nav(task, tokens, n, calm_twin=None, out=None):
    sys.path.insert(0, str(TREE / "tasks" / "hazard_nav"))
    import journal_test_support as S
    if not getattr(fam_hazard_nav, "_stubbed", False):
        S.install_isaaclab_stubs()
        fam_hazard_nav._stubbed = True
        fam_hazard_nav.fam = S.load_family()
    F = fam_hazard_nav.fam
    pool = S.admitted_pool(F, task, "blueboat_v2", num_envs=n, episodes=tuple(range(8)))
    cfg = S.journal_cfg(F, task, "blueboat_v2", tokens=tokens, num_envs=n, pool=pool)
    import eval_protocol as EP
    args = protocol_args(n, tokens, out, calm_twin)
    EP.resolve_protocol(cfg, args)
    EP.plan_calm_twin(cfg, args, EP.controller_identity("p_goal_seeker", "test_usvb_trace.py", {"gain": 2.0}))
    env = S.make_env(F, cfg)

    def act(e, k):
        acts = []
        for i in range(e.num_envs):
            pose = e.robot.data.root_link_pose_w[i]
            w, x, y, z = (float(v) for v in pose[3:7])
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            g = F.journal.d7_context(e._journal_scenarios[i]).goal
            ox, oy = float(e.scene.env_origins[i, 0]), float(e.scene.env_origins[i, 1])
            err = math.remainder(math.atan2(g.y - (float(pose[1]) - oy), g.x - (float(pose[0]) - ox)) - yaw,
                                 2 * math.pi)
            acts.append([1.0, max(-1.0, min(1.0, 2.0 * err))])
        return torch.tensor(acts, dtype=torch.float32)
    return env, cfg, args, act, "Isaac-USV-%s-BlueBoat-Journal-Direct-v1" % S._CAMEL[task]


def protocol_args(n, tokens, out, calm_twin):
    return SimpleNamespace(eval_seed=SEED, level=0, num_envs=n, episodes=2 * n, device=None, extra_sets=[],
                           suite=list(tokens), suite_file=None, out=None if out is None else str(out),
                           calm_twin=None if calm_twin is None else str(calm_twin), calm_twin_record=False,
                           release_descriptor=None)


def fam_path_following(n, out=None):
    sys.path.insert(0, str(TREE / "tasks" / "path_following" / "tests_journal"))
    import f3_fixtures as F
    # the fixture admits the pool into a random temp folder; its path is stamped in the header -> fixed folder,
    # admitted once and reused by the second arm (test shim, identical in both arms)
    F._POOL_DIR = POOL_ROOT / "f3"
    key = ("blueboat_v2", n, 6, F.SEED, 2)
    path = F._POOL_DIR / ("%s_%d_%d_%d" % ("blueboat_v2", n, 6, F.SEED)) / F.jpf.pool_file_name("blueboat_v2", F.SEED)
    if path.is_file():
        F._POOLS[key] = path
    cfg = F.journal_cfg("blueboat_v2", num_envs=n, episodes=6)
    env = F.make_env(cfg)
    return env, cfg, None, (lambda e, k: F.seek_actions(e)), "Isaac-USV-PathFollowing-BlueBoat-Journal-Direct-v1"


def fam_station(n, out=None):
    sys.path.insert(0, str(TREE / "tasks" / "station_keeping" / "tests_journal"))
    import station_journal_fixtures as F
    F.install_isaaclab_stubs()
    cfg = F.journal_cfg("blueboat_v2", num_envs=n)
    env = F.make_env(cfg)

    class _Data(SimpleNamespace):       # the fixture's data has no root_pos_w, which cert_v3's d0 snapshot reads
        @property
        def root_pos_w(self):
            return self.root_link_pose_w[:, :3]
    env.robot.data = _Data(**vars(env.robot.data))
    return env, cfg, None, (lambda e, k: F.hold_controller(e)), "Isaac-USV-StationKeeping-BlueBoat-Journal-Direct-v1"


def fam_path_hazard(n, out=None):
    sys.path.insert(0, str(TREE / "tasks" / "path_hazard" / "tests_journal"))
    import ph_fixtures as F
    F.install_stubs()
    cfg = F.journal_cfg("blueboat_v2", num_envs=n, episodes=6)
    env = F.make_env(cfg)
    return env, cfg, None, (lambda e, k: F.actions(k, n)), "Isaac-USV-PathHazard-BlueBoat-Journal-Direct-v1"


def fam_docking(n, out=None):
    sys.path.insert(0, str(TREE / "tasks" / "docking"))
    import test_journal_docking_env as D
    env = D.make_env("blueboat_v2", num_envs=n)
    return env, env.cfg, None, (lambda e, k: D.actions(k, n)), "Isaac-USV-Dock-BlueBoat-Journal-Direct-v1"


def fam_harbour(n, out=None):
    sys.path.insert(0, str(TREE / "tasks" / "harbor_mission"))
    import harbour_journal_fixtures as H
    env = H.make_env("blueboat_v2", num_envs=n, pool_episodes=6)
    return env, env.cfg, None, (lambda e, k: H.phase_target_controller(e)), \
        "Isaac-USV-HarbourMission-BlueBoat-Journal-Direct-v1"


# -------------------------------------------------------------------------------------------- one arm --
def shims(env, n):
    """Test-only header shims for fixture pools that are not pinned release pools (identical in both arms)."""
    hdr = getattr(env, "dynamic_hazard_header", None)
    done = []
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
        done.append("robot.data position views")
    if isinstance(hdr, dict):
        if not isinstance(hdr.get("grid"), dict):
            hdr["grid"] = {"num_envs": n, "episodes": 8}
            done.append("grid")
        if hdr.get("pool_pinned", True) is False:
            hdr["pool_pinned"] = True
            done.append("pool_pinned")
        if hdr.get("pool_manifest_sha256") is None and getattr(env.cfg, "journal_d7_pool_manifest_sha256", None) is None \
                and getattr(env, "journal_d7_pool_manifest_sha256", None) is None:
            hdr["pool_manifest_sha256"] = "0" * 64
            done.append("pool_manifest_sha256")
    return done


def run_arm(build, n, on, cell_dir, label, max_steps):
    import cert_v3
    import evaluator_exit
    import eval_protocol as EP
    import usvb_trace                                       # imported in BOTH arms (as in the evaluators)
    cert_v3.utc_now = lambda: "2026-11-27T00:00:00Z"
    out = cell_dir / "cert.json"              # SAME --out in both arms (the path is stamped in the header)
    env, cfg, args, act, task_id = build(out)
    shim = shims(env, n)
    ticks = [0]

    def clock():
        ticks[0] += 1
        return ticks[0] * 1e-4
    cli = {"suite": list(getattr(args, "suite", []) or []), "vessel": "blueboat"}
    if args is not None:
        cli.update({k: v for k, v in vars(args).items() if k not in ("suite",)})
    cert = cert_v3.CertificateRun(
        base=env, env_cfg=cfg, evaluator=str(SCRIPTS / "classical_planner_pid.py"), task=task_id,
        controller="test_controller", controller_config={"test": True}, checkpoint=None, eval_seed=SEED, level=0,
        episodes_requested=2 * n, overrides=[], argv=["test_usvb_trace.py", FAMILY], cli_args=cli,
        # runtime_metadata() reads isaaclab version files, which the CPU stubs do not have: fixed stand-in
        runtime={"hostname": "cpu-test-engine", "gpu_device": "cpu", "note": "CPU stub engine (test)"},
        clock=clock, synchronize=lambda: None)
    environ = {"USVB_TRACE": "1" if on else "0"}      # default folder <out>.traces
    tracer = usvb_trace.attach(env, cert, out=str(out), evaluator=str(SCRIPTS / "classical_planner_pid.py"),
                               environ=environ)
    obs = env.reset()
    cert.after_reset()
    sha = hashlib.sha256()
    records = []
    ep_counter = [0] * n
    quota = cert.quota
    step = 0
    t0 = time.perf_counter()
    while any(c < quota for c in ep_counter) and step < max_steps:
        with cert.time_controller(), torch.inference_mode():
            actions = act(env, step)
        with cert.time_environment():
            obs, rew, term, trunc, _ = env.step(actions)
        cert.after_step()
        for t in (obs["policy"] if isinstance(obs, dict) else obs, rew, term, trunc, env.robot.data.root_link_pose_w):
            sha.update(t.detach().to("cpu").contiguous().numpy().tobytes())
        step += 1
        done = (term | trunc)
        done = done.squeeze(-1) if done.dim() > 1 else done
        for i in torch.nonzero(done).flatten().tolist():
            if ep_counter[i] >= quota:
                cert.discard_episode(i)
                ep_counter[i] += 1
                continue
            rec = {"env": i, "ep": ep_counter[i], "success": bool(env.episode_success[i]),
                   "terminated": bool(term.reshape(-1)[i]), "truncated": bool(trunc.reshape(-1)[i]),
                   "tts_s": (None if math.isnan(float(env.time_to_success[i])) else float(env.time_to_success[i])),
                   "path_length_m": float(env.episode_path_length[i])}
            if hasattr(env, "episode_min_clearance"):
                rec["min_clearance_m"] = float(env.episode_min_clearance[i])
            if hasattr(env, "route_geodesic_length"):
                g = float(env.route_geodesic_length[i])
                if g > 0.0:
                    rec["route_geodesic_m"] = g
            records.append(cert.finish_episode(i, rec))
            ep_counter[i] += 1
    wall = time.perf_counter() - t0
    if args is not None:
        guard = evaluator_exit.Guard()
        EP.publish_calm_twin(env, args, guard, cert)
        for o in guard.outputs:
            o.publish()
    payload = cert.build({"task": task_id, "num_envs": n, "records": records})
    text = json.dumps(payload, sort_keys=True, default=str, allow_nan=True)
    (cell_dir / ("%s.certificate.json" % label)).write_text(text, encoding="utf-8")
    index = usvb_trace.close(tracer)
    # free the shared --out name for the next arm (rename, never delete)
    side = Path(EP.calm_twin_path(out))
    kept = None
    if side.exists():
        kept = cell_dir / ("%s.calm_twin.json" % label)
        os.rename(side, kept)
    return {"cert_sha": hashlib.sha256(text.encode("utf-8")).hexdigest(), "step_sha": sha.hexdigest(),
            "records": records, "steps": step, "wall_s": wall, "tracer": tracer, "index": index, "shims": shim,
            "payload": payload, "out": out, "sidecar": kept}


def diff_paths(a, b, path="", out=None, limit=20):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(path + "/" + str(k) + " (missing on one side)")
            else:
                diff_paths(a[k], b[k], path + "/" + str(k), out, limit)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            diff_paths(x, y, "%s[%d]" % (path, i), out, limit)
    elif a != b and not (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
        out.append(path)
    return out


def judge_traces(tag, R):
    import usvb_trace
    tracer, records = R["tracer"], R["records"]
    check(tag + "_tracer_alive", tracer is not None and tracer.alive, None if tracer is None else tracer.errors)
    if tracer is None:
        return
    written = {(w["env"], w["ep"]): w for w in tracer.written}
    check(tag + "_one_trace_per_record", sorted(written) == sorted((r["env"], r["ep"]) for r in records),
          {"traces": len(written), "records": len(records)})
    check(tag + "_index_written", (tracer.dir / "index.json").is_file())
    dt = tracer.dt
    for r in records:
        w = written.get((r["env"], r["ep"]))
        if w is None:
            continue
        doc = usvb_trace.read_trace(tracer.dir / w["file"])
        dec = usvb_trace.decode_trace(doc)
        steps = int(round(r["episode_elapsed_s"] / dt))
        name = "%s_e%d_j%d" % (tag, r["env"], r["ep"])
        check(name + "_samples_eq_steps_plus_1", doc["samples"] == steps + 1 and doc["control_steps"] == steps,
              {"samples": doc["samples"], "steps": steps})
        check(name + "_terminal_code", doc["int_columns"]["code"][-1] != 0 and all(
            c == 0 for c in doc["int_columns"]["code"][:-1]), doc["outcome"])
        check(name + "_consistency", doc["consistency"]["ok"], doc["consistency"]["notes"])
        cx = dec["columns"]["x"]
        check(name + "_decode", len(cx) == doc["samples"] and all(v is not None for v in cx) and
              len(dec["items"]) == doc["samples"])
        check(name + "_record_embedded", doc["record"]["env"] == r["env"] and doc["record"]["ep"] == r["ep"] and
              doc["outcome"]["termination_reason"] == r["termination_reason"])
        if r.get("referee_vnext") is not None:
            vn = r["referee_vnext"]
            keys = [k for k in ("route_length_m", "direct_run_time_s", "standard_time_s", "extreme_time_s", "on_time",
                                "late") if k in vn]
            check(name + "_vnext_times_copied", doc["times"]["referee"] == "vnext" and
                  all(doc["times"].get(k) == vn[k] for k in keys), {"copied": keys, "verdict": vn.get("verdict", "-")})
        print("TRACE %s %s samples=%d bytes=%d reason=%s contacts=%s haz=%s" % (
            name, w["file"], doc["samples"], w["bytes"], r["termination_reason"],
            [(c["object"]["kind"], c["step"], c["normal_approach_speed_mps"]) for c in doc["contacts"]],
            doc["hazard"]["first_present_s"]), flush=True)


CELLS = {
    "reach_calm": lambda n, side: (lambda out: fam_hazard_nav("reach", (), n, out=out)),
    "scatter_calm": lambda n, side: (lambda out: fam_hazard_nav("scatter", (), n, out=out)),
    "scatter_dynamicD3": lambda n, side: (lambda out: fam_hazard_nav("scatter", ("dynamic=D3",), n, calm_twin=side,
                                                                     out=out)),
    "scatter_appearingD2": lambda n, side: (lambda out: fam_hazard_nav("scatter", ("appearing=D2",), n,
                                                                       calm_twin=side, out=out)),
    "reach_dynamicD3": lambda n, side: (lambda out: fam_hazard_nav("reach", ("dynamic=D3",), n, calm_twin=side,
                                                                   out=out)),
    "reach_appearingD2": lambda n, side: (lambda out: fam_hazard_nav("reach", ("appearing=D2",), n, calm_twin=side,
                                                                     out=out)),
    "reach_vnext": lambda n, side: (os.environ.__setitem__("USVBENCH_REFEREE", "vnext") or
                                    (lambda out: fam_hazard_nav("reach", (), n, out=out))),
    "path_following_calm": lambda n, side: (lambda out: fam_path_following(n, out)),
    "station_keeping_calm": lambda n, side: (lambda out: fam_station(n, out)),
    "path_hazard_calm": lambda n, side: (lambda out: fam_path_hazard(n, out)),
    "docking_calm": lambda n, side: (lambda out: fam_docking(n, out)),
    "harbour_calm": lambda n, side: (lambda out: fam_harbour(n, out)),
}


def arm_main(argv):
    cell, label, root = argv[0], argv[1], Path(argv[2]).resolve()
    max_steps = int(argv[3]) if len(argv) > 3 else 6000
    side = Path(argv[4]) if len(argv) > 4 else None
    n = 2
    global POOL_ROOT
    POOL_ROOT = root / "_pools"
    cell_dir = root / cell
    cell_dir.mkdir(parents=True, exist_ok=True)
    summary_path = cell_dir / ("%s.summary.json" % label)
    if summary_path.exists():
        raise SystemExit("exists " + str(summary_path))
    R = run_arm(CELLS[cell](n, side), n, label == "on", cell_dir, label, max_steps)
    if label == "on":
        judge_traces(cell, R)
    tr = R["tracer"]
    summary = {"cell": cell, "label": label, "cert_sha": R["cert_sha"], "step_sha": R["step_sha"],
               "records": [{k: r.get(k) for k in ("env", "ep", "termination_reason", "outcome", "episode_elapsed_s")}
                           for r in R["records"]],
               "steps": R["steps"], "wall_s": round(R["wall_s"], 3), "shims": R["shims"],
               "tracer": None if tr is None else {"dir": str(tr.dir), "alive": tr.alive, "errors": tr.errors,
                                                  "written": len(tr.written), "bytes_gz": tr.bytes_file,
                                                  "bytes_json": tr.bytes_raw, "recorder_wall_s": round(tr.wall_time_s,
                                                                                                       3),
                                                  "samples_steps": tr.samples_taken},
               "sidecar": None if R["sidecar"] is None else str(R["sidecar"]), "results": RESULTS}
    summary_path.write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    fails = [r["name"] for r in RESULTS if not r["ok"]]
    print("USVB-TRACE-ARM %s %s cert=%s steps=%d records=%d %s" % (
        cell, label, R["cert_sha"][:16], R["steps"], len(R["records"]), "OK" if not fails else "FAIL %s" % fails),
        flush=True)
    return 1 if fails else 0


def compare_main(argv):
    root = Path(argv[0]).resolve()
    rows, results = [], []

    def chk(name, ok, detail=None):
        results.append({"name": name, "ok": bool(ok), "detail": detail})
        print("%s %s%s" % ("PASS" if ok else "FAIL", name, "" if detail is None else "  %s" % (detail,)), flush=True)
    for cell_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        so, sn = cell_dir / "off.summary.json", cell_dir / "on.summary.json"
        if not (so.is_file() and sn.is_file()):
            chk(cell_dir.name + "_both_arms_present", False)
            continue
        A, B = (json.loads(p.read_text(encoding="utf-8")) for p in (so, sn))
        same = A["cert_sha"] == B["cert_sha"]
        detail = {"off": A["cert_sha"], "on": B["cert_sha"], "records": len(A["records"]), "steps": A["steps"],
                  "shims": A["shims"]}
        if not same:
            ca, cb = (json.loads((cell_dir / ("%s.certificate.json" % x)).read_text(encoding="utf-8"))
                      for x in ("off", "on"))
            detail["differing"] = diff_paths(ca, cb)
        chk(cell_dir.name + "_certificate_bit_identical_on_vs_off", same, detail)
        chk(cell_dir.name + "_env_outputs_bit_identical_on_vs_off", A["step_sha"] == B["step_sha"],
            {"off": A["step_sha"], "on": B["step_sha"]})
        chk(cell_dir.name + "_records_nonempty", len(A["records"]) > 0, len(A["records"]))
        chk(cell_dir.name + "_off_wrote_no_traces", A["tracer"] is None)
        on_fails = [r["name"] for r in B["results"] if not r["ok"]]
        chk(cell_dir.name + "_trace_checks", not on_fails and B["tracer"] and B["tracer"]["alive"],
            {"checks": len(B["results"]), "fails": on_fails})
        rows.append({"cell": cell_dir.name, "same_cert": same, "steps": A["steps"], "records": len(A["records"]),
                     "reasons": sorted({r["termination_reason"] for r in A["records"]}),
                     "wall_off_s": A["wall_s"], "wall_on_s": B["wall_s"], "tracer": B["tracer"]})
    fails = [r["name"] for r in results if not r["ok"]]
    out = root / "compare_result.json"
    out.write_text(json.dumps({"rows": rows, "results": results, "fails": fails}, indent=1, default=str),
                   encoding="utf-8")
    print("USVB-TRACE-COMPARE %d/%d PASS%s" % (len(results) - len(fails), len(results),
                                              "" if not fails else " FAIL: %s" % fails), flush=True)
    return 1 if fails else 0


def units_main(argv):
    """Pure unit tests (no family env): encoding, geometry signs, and the hook life cycle on a synthetic env/cert."""
    import usvb_trace as U
    root = Path(argv[0]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    vals = [0.0, 1.23456, None, -2.5, float("inf"), float("nan"), 3.0]
    dec = U.qdec(U.qenc(vals, 1e-3))
    check("qdelta_roundtrip", dec == [0.0, 1.235, None, -2.5, None, None, 3.0], dec)
    sq = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
    check("clearance_ahead", abs(U.circle_clearance((0.0, 0.0, 0.0), sq, 3.0, 0.0, 1.0) - 1.0) < 1e-12)
    check("clearance_rotated", abs(U.circle_clearance((0.0, 0.0, math.pi / 2), sq, 0.0, 3.0, 1.0) - 1.0) < 1e-12)
    check("clearance_overlap_negative", U.circle_clearance((0.0, 0.0, 0.0), sq, 1.5, 0.0, 1.0) < 0)
    k1 = U.contact_kinematics((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), sq, 3.0, 0.0)
    check("approach_surge", abs(k1["normal_approach_speed_mps"] - 2.0) < 1e-9, k1)
    k2 = U.contact_kinematics((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), sq, 0.0, 3.0)
    check("approach_yaw_rate_tangential", abs(k2["normal_approach_speed_mps"]) < 1e-9, k2)
    k3 = U.contact_kinematics((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), sq, 3.0, 0.0)
    check("approach_yaw_rate_at_bow_corner_side", abs(k3["normal_approach_speed_mps"]) < 1e-9, k3)
    k4 = U.contact_kinematics((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), sq, 3.0, 0.0, -1.0, 0.0)
    check("approach_moving_object", abs(k4["normal_approach_speed_mps"] - 1.0) < 1e-9, k4)
    k5 = U.contact_kinematics((0.0, 0.0, 0.0), (0.0, 0.0, 2.0), [[0.0, -0.5], [2.0, -0.5], [2.0, 0.5], [0.0, 0.5]],
                              2.0, 3.0)
    check("approach_includes_rotation", k5["normal_approach_speed_mps"] > 0.5, k5)

    # ---- synthetic env / cert: the evaluator call order with one env
    class Data:
        def __init__(self):
            self.root_link_pose_w = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
            self.root_com_vel_w = torch.zeros((1, 6))

    class Env:
        num_envs = 1
        step_dt = 0.1

        def __init__(self):
            self.robot = SimpleNamespace(data=Data())
            self.scene = SimpleNamespace(env_origins=torch.zeros((1, 3)))
            self.actions = torch.zeros((1, 2))
            self.cfg = SimpleNamespace(journal_task="reach", vehicle="test")
            self._journal_vertices = torch.tensor(sq, dtype=torch.float64)
            self.obstacle_centers = torch.tensor([[[5.0, 0.0]]])
            self.obstacle_radii = torch.tensor([[0.5]])
            self.obstacle_active = torch.tensor([[True]])
            self.t = 0
            self.end_at = 30

        def journal_dones(self, codes):
            return codes

        def step(self, u):
            self.t += 1
            self.actions = torch.tensor([[u, 0.0]])
            self.robot.data.root_link_pose_w[0, 0] += u * self.step_dt
            self.robot.data.root_com_vel_w[0, 0] = u
            code = 2 if self.t == self.end_at else 0
            self.journal_dones(torch.tensor([code]))
            if code:
                self.robot.data.root_link_pose_w[0, 0] = 0.0          # the reset inside the step
                self.robot.data.root_com_vel_w[0, 0] = 0.0
                self.t = 0
            return code

    class Cert:
        control_step_s = 0.1
        header = {"vessel": "test", "task_id": "t", "controller": {"name": "c"}}

        def __init__(self):
            self.calls = []

        def after_reset(self):
            self.calls.append("after_reset")

        def after_step(self):
            self.calls.append("after_step")

        def discard_episode(self, env):
            self.calls.append("discard")

        def finish_episode(self, env, rec):
            self.discard_episode(env)                                  # cert_v3 calls it inside finish
            out = dict(rec, termination_reason="collision", episode_elapsed_s=rec["steps"] * 0.1,
                       referee_vnext={"route_length_m": 12.0, "direct_run_time_s": 4.0, "standard_time_s": 6.0,
                                      "extreme_time_s": 10.4, "on_time": False, "late": False})
            return out
    env, cert = Env(), Cert()
    tracer = U.attach(env, cert, out=str(root / "cert.json"), environ={"USVB_TRACE": "1"})
    check("units_attached", tracer is not None)
    cert.after_reset()
    ep, steps = 0, 0
    for _ in range(65):
        code = env.step(1.0)
        cert.after_step()
        steps += 1
        if code:
            if ep < 1:
                cert.finish_episode(0, {"env": 0, "ep": ep, "steps": steps})
            else:
                cert.discard_episode(0)
            ep += 1
            steps = 0
    idx = U.close(tracer)
    check("units_one_written_one_discarded", idx["count"] == 1 and idx["discarded_past_quota"] == 1, idx)
    doc = U.read_trace(root / "cert.traces" / "e000_j000.trace.json.gz")
    d = U.decode_trace(doc)
    check("units_samples", doc["samples"] == 31 and doc["int_columns"]["code"][-1] == 2, doc["samples"])
    check("units_terminal_pose_kept", abs(d["columns"]["x"][-1] - 3.0) < 2e-3, d["columns"]["x"][-3:])
    check("units_times_copied", doc["times"]["standard_time_s"] == 6.0 and doc["times"]["extreme_time_s"] == 10.4 and
          doc["times"]["referee"] == "vnext", doc["times"])
    check("units_static_clearance", abs(d["columns"]["clr_static"][0] - 3.5) < 2e-3 and
          abs(d["columns"]["clr_static"][-1] - 0.5) < 2e-3, [d["columns"]["clr_static"][0],
                                                             d["columns"]["clr_static"][-1]])
    check("units_action_null_at_start", d["columns"]["act_surge"][0] is None and d["columns"]["act_surge"][1] == 1.0)
    # failure isolation: a recorder error stops recording, never the evaluation
    env2, cert2 = Env(), Cert()
    t2 = U.attach(env2, cert2, out=str(root / "cert2.json"), environ={"USVB_TRACE": "1"})
    cert2.after_reset()
    env2.scene.env_origins = None                                      # only the recorder reads it: gather fails
    try:
        env2.step(1.0)
        raised = False
    except Exception:  # noqa: BLE001
        raised = True
    check("units_error_isolated", not raised and not t2.alive and t2.errors, t2.errors)
    off = U.attach(Env(), Cert(), out=str(root / "cert3.json"), environ={"USVB_TRACE": "off"})
    check("units_switch_off", off is None and not (root / "cert3.traces").exists())
    fails = [r["name"] for r in RESULTS if not r["ok"]]
    (root / "units_result.json").write_text(json.dumps({"results": RESULTS, "fails": fails}, indent=1, default=str),
                                            encoding="utf-8")
    print("USVB-TRACE-UNITS %d/%d PASS%s" % (len(RESULTS) - len(fails), len(RESULTS),
                                            "" if not fails else " FAIL: %s" % fails), flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(arm_main(sys.argv[2:]) if MODE == "arm" else units_main(sys.argv[2:]) if MODE == "units"
             else compare_main(sys.argv[2:]))
