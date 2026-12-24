"""A06 traces of the classical_baseline.py and classical_harbour.py evaluators (coordinator 2026-11-28, B13 finding).

B13 (4080, tree 1981701, USVB_TRACE=1): every classical_baseline.py cell (path following PID) wrote 0 episode traces
with the certificate intact ("[TRACE] 0 episode traces -> ...b13b_pid_pf_bb_calm.traces (0.0 MB gz, 0 inconsistent,
OK)"). Cause (classical_baseline.py): the evaluator wraps the env in isaaclab_rl's SkrlVecEnvWrapper and takes
``base = _base_env(env)``; skrl's wrapper forwards unknown attributes to the env (__getattr__), so
hasattr(wrapper, "episode_success") is true and _base_env returns the WRAPPER. usvb_trace.attach installed its step
hook as an instance attribute ``wrapper.journal_dones``, which the env never calls (it calls its own
self.journal_dones inside step) -> no step sample, no episode end, every cert.finish_episode found no recorded episode.
Fix (record only, scripts/usvb_trace.py): attach hooks the env that steps (usvb_trace.stepping_env: .unwrapped, else a
wrapper's _unwrapped / _env), never a forwarding wrapper; close() names a step hook that never fired.

One process per family arm (the CPU fixtures install family-specific isaaclab stubs), REAL family env on its CPU test
engine, REAL cert_v3.CertificateRun, and the evaluator's OWN loop code:
  * baseline arms (path_following, station_keeping, docking): classical_baseline.py's _base_env / _run_mission /
    _values_at / _completed_path_lengths / _initial_distances, taken from the evaluator source (ast), executed around
    a skrl-like forwarding wrapper (the SkrlVecEnvWrapper shape: _env, _unwrapped, __getattr__), env.step inside
    torch.inference_mode as in _run_mission; a test driver stands in for the controller (traces are the subject);
  * harbour arm: classical_harbour.py's _run_isaac_eval statements from env.reset() to usvb_trace.close (ast), with the
    REAL StagedHarbourController.
Checks per arm (2 envs x 1 episode = 2 records): one trace per record, index count = records, no recorder errors, the
trace's final outcome (termination_reason, success) and embedded record equal the certificate record.
Run: python -I -B -m pytest -p no:cacheprovider -q scripts/test_classical_traces.py
     python -I -B scripts/test_classical_traces.py arm FAMILY OUT_DIR      (one arm, prints ARM-RESULT json)
"""
from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
TREE = SCRIPTS.parent
FAMILIES = ("path_following", "station_keeping", "docking", "harbour")
TASK_IDS = {"path_following": "Isaac-USV-PathFollowing-BlueBoat-Journal-Direct-v1",
            "station_keeping": "Isaac-USV-StationKeeping-BlueBoat-Journal-Direct-v1",
            "docking": "Isaac-USV-Dock-BlueBoat-Journal-Direct-v1",
            "harbour": "Isaac-USV-HarbourMission-BlueBoat-Journal-Direct-v1"}
N = 2
MODES = {"path_following": "path_follow", "station_keeping": "station_keep", "docking": "docking"}   # classical_baseline.JOURNAL_TASK_MODES


# ----------------------------------------------------------------------------------------------- pytest --
def _arm(family, tmp_path):
    out = tmp_path / family
    r = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__)), "arm", family, str(out)],
                       capture_output=True, text=True, timeout=1800)
    line = [x for x in r.stdout.splitlines() if x.startswith("ARM-RESULT ")]
    assert r.returncode == 0 and line, (r.stdout[-3000:], r.stderr[-3000:])
    return json.loads(line[-1][len("ARM-RESULT "):])


def _check(res):
    assert res["records"] == N and res["index_count"] == N, res
    assert res["errors"] == [] and res["alive"] is True and res["inconsistent"] == 0, res
    assert res["step_samples"] > 0, res
    for row in res["rows"]:
        assert row["trace_file"] is not None, row
        assert row["trace_reason"] == row["cert_reason"] and row["trace_success"] == row["cert_success"], row
        assert row["embedded_env_ep"] == [row["env"], row["ep"]], row


def test_path_following_baseline_traces(tmp_path):
    res = _arm("path_following", tmp_path)
    assert res["hooked_type"] != res["base_type"]          # base is the forwarding wrapper, the hook is on the env
    _check(res)


def test_station_keeping_baseline_traces(tmp_path):
    _check(_arm("station_keeping", tmp_path))


def test_docking_baseline_traces(tmp_path):
    _check(_arm("docking", tmp_path))


def test_harbour_traces(tmp_path):
    _check(_arm("harbour", tmp_path))


def test_stepping_env_resolution():
    import usvb_trace as U

    class Env:
        num_envs = 1

    class GymLike:                         # gymnasium wrappers: .unwrapped property
        def __init__(self, env):
            self.env = env

        @property
        def unwrapped(self):
            return self.env

    env = Env()
    assert U.stepping_env(env) is env
    assert U.stepping_env(GymLike(env)) is env
    assert U.stepping_env(SkrlLikeWrapper(env)) is env
    assert U.stepping_env(SkrlLikeWrapper(GymLike(env))) is env


# ------------------------------------------------------------------------------------------ the wrapper --
class SkrlLikeWrapper:
    """The shape of skrl's env wrapper that isaaclab_rl.skrl.SkrlVecEnvWrapper returns: _env, _unwrapped and an
    attribute-forwarding __getattr__ (so hasattr(wrapper, "episode_success") is true)."""

    def __init__(self, env):
        self._env = env
        self._unwrapped = getattr(env, "unwrapped", env)

    def __getattr__(self, key):
        if key.startswith("__") or key in ("_env", "_unwrapped"):
            raise AttributeError(key)
        if hasattr(self._env, key):
            return getattr(self._env, key)
        if hasattr(self._unwrapped, key):
            return getattr(self._unwrapped, key)
        raise AttributeError(key)

    def reset(self):
        out = self._env.reset()
        return out if isinstance(out, tuple) else (out, {})

    def step(self, actions):
        obs, rew, term, trunc, info = self._env.step(actions)
        return obs, rew, term, trunc, info


# ------------------------------------------------------------------------------------------- fixtures --
def _shims(env):
    """test_usvb_trace.shims: header shims for fixture pools (not pinned release pools) + position views."""
    hdr = getattr(env, "dynamic_hazard_header", None)
    data = env.robot.data
    if isinstance(data, SimpleNamespace) and not hasattr(data, "root_com_pos_w"):
        class _Data(SimpleNamespace):
            @property
            def root_pos_w(self):
                return self.root_link_pose_w[:, :3]

            @property
            def root_com_pos_w(self):
                return self.root_link_pose_w[:, :3]
        env.robot.data = _Data(**vars(data))
    if isinstance(hdr, dict):
        if not isinstance(hdr.get("grid"), dict):
            hdr["grid"] = {"num_envs": N, "episodes": 8}
        if hdr.get("pool_pinned", True) is False:
            hdr["pool_pinned"] = True
        if hdr.get("pool_manifest_sha256") is None and getattr(env.cfg, "journal_d7_pool_manifest_sha256", None) is None \
                and getattr(env, "journal_d7_pool_manifest_sha256", None) is None:
            hdr["pool_manifest_sha256"] = "0" * 64


def _family_env(family, out_dir):
    if family == "path_following":
        sys.path.insert(0, str(TREE / "tasks" / "path_following" / "tests_journal"))
        import f3_fixtures as F
        F.install_isaaclab_stubs()
        F._POOL_DIR = out_dir / "_pools"
        env = F.make_env(F.journal_cfg("blueboat_v2", num_envs=N, episodes=6))
        return env, (lambda e, k: F.seek_actions(e))
    if family == "station_keeping":
        sys.path.insert(0, str(TREE / "tasks" / "station_keeping" / "tests_journal"))
        import station_journal_fixtures as F
        F.install_isaaclab_stubs()
        env = F.make_env(F.journal_cfg("blueboat_v2", num_envs=N))
        return env, (lambda e, k: F.hold_controller(e))
    if family == "docking":
        sys.path.insert(0, str(TREE / "tasks" / "docking"))
        import test_journal_docking_env as D
        env = D.make_env("blueboat_v2", num_envs=N)
        return env, (lambda e, k: D.actions(k, N))
    if family == "harbour":
        sys.path.insert(0, str(TREE / "tasks" / "harbor_mission"))
        import harbour_journal_fixtures as H
        return H.make_env("blueboat_v2", num_envs=N, pool_episodes=6), None
    raise SystemExit("unknown family " + family)


def _functions(path, names):
    """Source of the named top-level functions of an evaluator (it imports Isaac at module level: never imported)."""
    text = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(text)
    found = {n.name: ast.get_source_segment(text, n) for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name in names}
    missing = set(names) - set(found)
    if missing:
        raise SystemExit("evaluator %s lacks %s" % (path, sorted(missing)))
    return "\n\n".join(found[n] for n in names)


def _harbour_loop_source():
    """classical_harbour._run_isaac_eval: the statements from env.reset() through usvb_trace.close(usvb_tracer)."""
    path = SCRIPTS / "classical_harbour.py"
    text = path.read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "_run_isaac_eval")
    body = fn.body
    seg = [ast.get_source_segment(text, s) for s in body]
    start = next(i for i, s in enumerate(seg) if s.strip() == "env.reset()")
    end = next(i for i, s in enumerate(seg) if s.strip().startswith("usvb_trace.close("))
    import textwrap
    return "\n".join(textwrap.dedent(s) for s in seg[start:end + 1])


def arm_main(family, out_dir):
    import torch
    torch.set_num_threads(1)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(SCRIPTS))
    import cert_v3
    import usvb_trace
    cert_v3.utc_now = lambda: "2026-11-28T00:00:00Z"
    env, driver = _family_env(family, out_dir)
    _shims(env)
    ticks = [0]

    def clock():
        ticks[0] += 1
        return ticks[0] * 1e-4
    out = out_dir / "cert.json"
    evaluator = "classical_harbour.py" if family == "harbour" else "classical_baseline.py"
    environ = {"USVB_TRACE": "1"}
    if family == "harbour":
        import journal_controllers as jc
        import classical_harbour as ch
        base = env                                          # classical_harbour.py: base = env.unwrapped
        vessel = str(env.cfg.vehicle)
        gains = jc.load_gains(vessel)
        controller = ch.StagedHarbourController(base, gains=gains, max_range_m=jc.ray_max_range(env.cfg),
                                                scale=jc.length_scale(vessel), replan_every=60)
        wrapped = env
    else:
        wrapped = SkrlLikeWrapper(env)                      # classical_baseline.py: SkrlVecEnvWrapper(env)
        import statistics
        ns = {"torch": torch, "math": math, "statistics": statistics, "print": lambda *a, **k: None,
              "args_cli": SimpleNamespace(episodes=N, eval_steps=10),
              "episode_scenario_hashes_for": lambda _b, _e: None}   # journal ids: classical_baseline.py:268-272
        exec(compile(_functions(SCRIPTS / "classical_baseline.py",
                                ["_base_env", "_initial_distances", "_values_at", "_completed_path_lengths",
                                 "_run_mission"]), "classical_baseline.py(extract)", "exec"), ns)
        base = ns["_base_env"](wrapped)
        step_k = [0]

        class Driver:                                       # stands in for the PID (traces are the subject)
            def act(self, _obs):
                step_k[0] += 1
                return driver(env, step_k[0])

            def reset(self, _mask):
                return None
        controller = Driver()
    cert = cert_v3.CertificateRun(
        base=base, env_cfg=env.cfg, evaluator=str(SCRIPTS / evaluator), task=TASK_IDS[family],
        controller="test_controller", controller_config={"test": True}, checkpoint=None, eval_seed=42, level=0,
        episodes_requested=N, overrides=[], argv=["test_classical_traces.py", family],
        cli_args={"suite": [], "vessel": "blueboat"},
        runtime={"hostname": "cpu-test-engine", "gpu_device": "cpu", "note": "CPU stub engine (test)"},
        clock=clock, synchronize=lambda: None)
    if family == "harbour":
        loop_ns = {"env": env, "base": base, "cert": cert, "controller": controller, "torch": torch, "math": math,
                   "CONTROLLER_NAME": "staged_harbour", "task": TASK_IDS[family], "print": lambda *a, **k: None,
                   "usvb_trace": usvb_trace}
        # the evaluator's own attach line (classical_harbour.py:383), with the switch passed explicitly
        loop_ns["usvb_tracer"] = usvb_trace.attach(base, cert, out=str(out), evaluator=evaluator, environ=environ)
        tracer = loop_ns["usvb_tracer"]
        exec(compile(_harbour_loop_source(), "classical_harbour.py(extract)", "exec"), loop_ns)
        records = loop_ns["records"]
        index = json.loads((Path(str(out)[:-5] + ".traces") / "index.json").read_text(encoding="utf-8"))
    else:
        # classical_baseline.py:1218-1222 + _run_mission + :1317
        tracer = usvb_trace.attach(base, cert, out=str(out), evaluator=evaluator, environ=environ)
        obs, _ = wrapped.reset()
        cert.after_reset()
        _metrics, records = ns["_run_mission"](wrapped, base, controller, MODES[family], 1.0, torch.device("cpu"), obs, cert)
        index = usvb_trace.close(tracer)
    rows = []
    for r in records:
        hit = next((w for w in index["written"] if w["env"] == r["env"] and w["ep"] == r["ep"]), None)
        row = {"env": r["env"], "ep": r["ep"], "cert_reason": r.get("termination_reason"),
               "cert_success": bool(r.get("success")), "trace_file": None if hit is None else hit["file"]}
        if hit is not None:
            doc = usvb_trace.read_trace(tracer.dir / hit["file"])
            row.update(trace_reason=doc["outcome"].get("termination_reason"),
                       trace_success=bool(doc["outcome"].get("success")),
                       embedded_env_ep=[doc["record"]["env"], doc["record"]["ep"]])
        rows.append(row)
    res = {"family": family, "records": len(records), "index_count": index["count"], "errors": index["errors"],
           "alive": index["alive"], "inconsistent": index["inconsistent"], "step_samples": index["samples_steps"],
           "hooks": index["hooks"], "base_type": type(base).__name__, "hooked_type": type(tracer.base).__name__,
           "rows": rows}
    print("ARM-RESULT " + json.dumps(res, default=str), flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "arm":
        sys.exit(arm_main(sys.argv[2], sys.argv[3]))
    raise SystemExit(__doc__)
