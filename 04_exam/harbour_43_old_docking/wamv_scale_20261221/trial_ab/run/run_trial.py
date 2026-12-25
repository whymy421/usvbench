"""The steps of the formal harbour exam of one chain on this PC's 4090 (limits in local4090.py). Called by run_harbour_formal.py:
use_chain, precheck, record_chain, plan, drive.  Two chains only, 43-43-43 and 42-42-42 (splice/artifacts.py).
As children of itself:  python -B run_trial.py A --checks-child --chain 43|42           checks 1 / 3 / 4, no simulator
                        python -B run_trial.py A --replay-child <folder> --chain 43|42  check 2, on the recordings in that folder
There is no --run here any more: an exam starts only through the locks of run_harbour_formal.py."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CODE = HERE.parent                      # trial_ab
ROOT = CODE.parents[1]                  # the bundle (mirror of USVBench)
sys.path[:0] = [str(HERE), str(CODE)]
import local4090 as L  # noqa: E402
PY = sys.executable
WARP = L.python_path(ROOT)              # hydra 1.3.4, then warp
RECORD_STEPS, RECORD_LIMIT_S, DRIVE_LIMIT_S, SUB_S = 600, 1800, 7200, 900
DOCK_POOL = "docking_blueboat_v2_g2_s11002_64x2.json.xz"   # not inside the tree: handed over with --set d7_pool_dir
RECORD_TREE = CODE / "ring42_tree_aad52527"          # every switch of every policy is supported by this tree's launcher
SIM_TREE = CODE / "harbour_sim_tree"
FILTERS = {"dock_hide_rays_behind_x": 60.0, "exit_hide_rays_ahead_x": 15.0}       # frozen
CERT = "trial_run_NOT_a_policy_certificate.json"
# the observation switches of each policy's own training record
SWITCHES = {
    "reach": ["--a11-obs-clock", "on", "--a11-decision-hz", "10", "--a11-obs-speed-norm", "vessel_top"],
    "scatter": ["--a11-obs-clock", "on", "--a11-decision-hz", "10"],
    "docking": ["--a11-obs-clock", "on", "--a11-decision-hz", "10", "--a11-obs-speed-norm", "vessel_top",
                "--a11-obs-dock-motion", "on"],          # k table: clock values only, not the loader under test
}
SEED_ARGS = ["--num_envs", "64", "--episodes", "64", "--level", "0", "--eval-seed", "11002", "--seed-namespace",
             "selection", "--seed-block", "selection-02", "--run-purpose", "selection", "--device", "cuda:0", "--headless"]
# harbour pools: 11002 = recordings and smoke, 11001 = the gate, 41041 = the exam
HARBOUR_POOLS = ["harbour_mission_blueboat_v2_seed%d.json.gz" % s for s in (11002, 11001, 41041)]


class Stop(SystemExit):
    pass


def say(*a):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *a, flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def long_path(p):
    p = str(p)
    return "\\\\?\\" + p if os.name == "nt" and not p.startswith("\\\\?\\") else p


def check_bundle():
    manifest = ROOT / "bundle_manifest.tsv"
    if not manifest.is_file():
        raise Stop("REFUSE no bundle_manifest.tsv in %s" % ROOT)
    n = total = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        rel, size, digest = line.split("\t")
        f = long_path(ROOT / rel)
        if not os.path.isfile(f) or os.path.getsize(f) != int(size) or sha(f) != digest:
            raise Stop("REFUSE bundle file missing or changed: %s" % rel)
        n, total = n + 1, total + int(size)
    say("BUNDLE-OK %d files %.0f MB" % (n, total / 1e6))
    pins = json.loads((ROOT / "bundle_pins.json").read_text(encoding="utf-8"))
    for rel, want in pins["trees"].items():
        got = tree_id(ROOT / rel)
        if got != want:
            raise Stop("REFUSE tree %s: %s != %s" % (rel, got[:12], want[:12]))
    say("TREES-OK %d" % len(pins["trees"]))


def tree_id(tree):
    r = subprocess.run([PY, "-B", "-I", "-c", "import sys,pathlib;sys.path.insert(0,sys.argv[1]+'/scripts');"
                        "import code_tree;print(code_tree.manifest_from_tree(pathlib.Path(sys.argv[1]))[2])", str(tree)],
                       capture_output=True, text=True, timeout=SUB_S, creationflags=0x08000000)
    if r.returncode:
        raise Stop("REFUSE tree id of %s: %s" % (tree, r.stderr[-400:]))
    return r.stdout.strip()


def pool_pins():
    """The pool files against the pins of the tree that will read them, and the .sha256 file the harbour environment wants beside its own."""
    from splice import runsetup as R
    harbour = json.loads((SIM_TREE / "tasks/harbor_mission/d7_pools/POOL_MANIFEST.json").read_text(encoding="utf-8"))
    out = [(name, find_pin(harbour, name)) for name in HARBOUR_POOLS]
    hazard = json.loads((RECORD_TREE / "tasks/hazard_nav/d7_pools/MANIFEST.json").read_text(encoding="utf-8"))["seeds"]["11002"]["pools"]
    for t in R.POLICIES["A"]:
        if t == "docking":
            out.append((DOCK_POOL, find_pin(json.loads((RECORD_TREE / "tasks/docking/journal_pools/POOL_MANIFEST.json")
                                                       .read_text(encoding="utf-8")), DOCK_POOL)))
        else:
            name = "%s__blueboat_v2__seed11002.json.gz" % t
            out.append((name, hazard[name]["sha256"]))
    for name, want in out:
        f = CODE / "pools" / name
        if not want or not f.is_file() or sha(f) != want:
            raise Stop("REFUSE pool %s: not the pinned file" % name)
        side = Path(str(f) + ".sha256")
        if name in HARBOUR_POOLS and (not side.is_file() or side.read_text(encoding="ascii").split()[:1] != [want]):
            raise Stop("REFUSE pool %s: its .sha256 file is missing or names another file" % name)
        say("POOL-OK", name, want[:12])


def find_pin(doc, name):
    if isinstance(doc, dict):
        if name in doc and isinstance(doc[name], dict):
            e = doc[name]
            return e.get("file_sha256") or e.get("sha256")
        if doc.get("file") == name:
            return doc.get("file_sha256") or doc.get("sha256")
        for v in doc.values():
            got = find_pin(v, name)
            if got:
                return got
    if isinstance(doc, list):
        for v in doc:
            got = find_pin(v, name)
            if got:
                return got
    return None


def gpu_free(tries=10, wait_s=30):
    """No other USV program and enough free GPU memory; the program of the cell before may need a moment to give its memory back."""
    for i in range(tries):
        why = L.busy()
        if not why:
            say("GPU-OK, no other USV program")
            return
        if i + 1 < tries:
            time.sleep(wait_s)
    raise Stop("REFUSE " + why)


CHAIN_ARGS = []                         # handed on to the child processes


def use_chain(chain):
    """The three policies of one training seed in this process and its children; {task: facts}."""
    from splice import artifacts, runsetup as R
    try:
        facts = R.use_chain(chain)
    except artifacts.ChainRefused as exc:
        raise Stop("REFUSE chain: %s" % exc)
    CHAIN_ARGS[:] = ["--chain", str(chain)]
    say("CHAIN", chain, *("%s %s" % (t, f["sha256"][:12]) for t, f in facts.items()))
    return facts


def precheck():
    check_bundle()
    pool_pins()
    r = subprocess.run([PY, "-B", str(HERE / "run_trial.py"), "A", "--checks-child"] + CHAIN_ARGS, timeout=SUB_S,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                       stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONPATH=WARP, PYTHONDONTWRITEBYTECODE="1"), creationflags=0x08000000)
    print(r.stdout, flush=True)
    if r.returncode:
        raise Stop("REFUSE checks 1 / 3 / 4 failed")
    gpu_free()
    say("PRECHECK-OK", *CHAIN_ARGS)


def checks_child():
    from splice import checks, runsetup as R
    results = R.preflight_checks("A")
    for x in results:
        say("CHECK %-28s %-5s %s" % (x.name, x.status, x.message[:200]))
    checks.require(results, strict=True)


def env(trace, sa_rule=None):
    e = {k: v for k, v in os.environ.items() if not k.upper().startswith(("USVBENCH_", "USVB_"))}
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        e[k] = "3"
    e.update(USVBENCH_REFEREE="vnext", OMNI_KIT_ACCEPT_EULA="YES", PYTHONDONTWRITEBYTECODE="1", USVB_TRACE=trace,
             PYTHONPATH=WARP, USVBENCH_D7_POOL_DIR=str(CODE / "pools"))
    if sa_rule:
        e["USVBENCH_SA_RULE"] = sa_rule
    return e


def launch(name, cmd, out, limit, trace="0", sa_rule=None):
    """[PY, "-B", program, ...] through cap_run.py, under the limits of local4090.py."""
    log = out / (name + ".log")
    rc = L.watch(name, cmd[:2] + [str(HERE / "cap_run.py"), L.FRACTION] + cmd[2:], log, env(trace, sa_rule), out / "cwd", limit, say)
    if rc is None:
        raise Stop("STOP %s: over a limit" % name)
    if rc == 0 and not L.capped(log):
        raise Stop("STOP %s: no torch memory cap in its log" % name)
    say("END", name, "rc", rc)
    return rc


def checkpoint(task):
    from splice import runsetup as R
    return R.resolve(task)["checkpoint"]


def record(task, out):
    d = out / ("record_" + task)
    d.mkdir()
    npz = d / "obs.npz"
    cmd = [PY, "-B", str(HERE / "record_obs.py"), "--tree", str(RECORD_TREE), "--out", str(npz), "--steps",
           str(RECORD_STEPS), "--"] + SWITCHES[task] + ["--a11-script", str(RECORD_TREE / "scripts/eval_v6_frozen.py"),
           "--task", "journal:" + task, "--vessel", "blueboat"] + SEED_ARGS + [
           "--checkpoint", checkpoint(task), "--out", str(d / "unused_cert.json"), "--allow-env", "USVBENCH_REFEREE"]
    if task == "docking":
        cmd += ["--set", "d7_pool_dir=" + str(CODE / "pools")]
    rc = launch("record_" + task, cmd, out, RECORD_LIMIT_S)
    if rc != 0 or not npz.is_file():
        raise Stop("STOP record %s: rc %s, no recording" % (task, rc))
    return npz


def replay_child(out):
    from splice import checks, policy_io as P, runsetup as R
    import numpy as np
    import torch
    bad = []
    for task in R.POLICIES["A"]:
        npz = Path(out) / ("record_" + task) / "obs.npz"
        runner = None
        if npz.is_file():
            data = np.load(str(npz))
            torch.backends.cuda.matmul.allow_tf32 = bool(data["allow_tf32"])
            torch.set_float32_matmul_precision(str(data["matmul_precision"]))
            runner = P.TorchRunner(checkpoint(task), device="cuda:0")
        r = checks.check_replay_batched(npz, runner, name="replay[%s]" % task)
        say("CHECK %-28s %-5s %s" % (r.name, r.status, r.message))
        if not r.ok:
            bad.append(task)
    if bad:
        say("CHECK 2 FAILED", bad)
        sys.exit(3)


def record_chain(out):
    """Once per chain: what the original evaluator feeds each of the three policies (seed 11002, still water), then check 2, the replay.
    {task: {"file", "sha256"}} of the three recordings."""
    from splice import runsetup as R
    (out / "cwd").mkdir(parents=True, exist_ok=False)
    say("OUT", out)
    files = {task: record(task, out) for task in R.POLICIES["A"]}
    if launch("replay", [PY, "-B", str(HERE / "run_trial.py"), "A", "--replay-child", str(out)] + CHAIN_ARGS, out, SUB_S):
        raise Stop("STOP check 2 (recorded-observation replay) failed: this chain is not run")
    return {t: {"file": str(p), "sha256": sha(p)} for t, p in files.items()}


SA_RULE = "state_anchored_v4"           # the PID / MPPI certificates' rule (header.sa_rule.rule); a final_test needs it set
ALLOW = ["--allow-env", "USVBENCH_REFEREE", "--allow-env", "USVBENCH_SA_RULE"]


def smoke_args(out, suite):
    """Evaluator arguments of a smoke cell: seed 11002, 64 episodes. Not planned by run_cell: a selection cell there is the gate only."""
    return ["--task", "journal:harbour_mission", "--vessel", "blueboat"] + SEED_ARGS + [
        "--checkpoint", checkpoint("reach"), "--out", str(out / CERT)] + (["--suite"] + suite if suite else []) + ALLOW


def child(tag, request, folder):
    """plan_cell.py with this request, in the environment of the evaluator; the JSON after `tag` on its last line."""
    f = Path(folder) / ("%s_request_%s.json" % (request["mode"], time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())))
    with open(f, "x", encoding="utf-8") as h:
        json.dump(dict(request, tree=str(SIM_TREE)), h, indent=1)
    r = subprocess.run([PY, "-B", str(HERE / "plan_cell.py"), str(f)], timeout=SUB_S, stdin=subprocess.DEVNULL, capture_output=True,
                       encoding="utf-8", errors="replace", env=env("0", SA_RULE), cwd=str(folder), creationflags=0x08000000)
    last = [x for x in r.stdout.splitlines() if x.startswith(tag + " ")]
    if r.returncode or len(last) != 1:
        raise Stop("REFUSE %s by the tree's own rules (rc %s): %s" % (request["mode"], r.returncode, (r.stderr or r.stdout)[-1500:]))
    return json.loads(last[0][len(tag) + 1:])


def plan(folder, out, chain, seed_block, namespace, purpose, episodes, suite, ledger=None):
    """The evaluator arguments and the cell configuration run_cell.py gives for this cell; nothing is written into `out`."""
    args = ["--task", "journal:harbour_mission", "--vessel", "blueboat", "--controller", "ppo", "--checkpoint", checkpoint("reach"),
            "--training-seed", str(chain), "--eval-seed-block", seed_block, "--seed-namespace", namespace, "--run-purpose", purpose,
            "--level", "0", "--episodes", str(episodes), "--num-envs", "64", "--device", "cuda:0", "--out", str(out / CERT)] + ALLOW
    args += (["--suite"] + suite if suite else []) + (["--gate-ledger", str(ledger)] if ledger else [])
    return child("PLAN", {"mode": "plan", "args": args}, folder)


def drive(out, evaluator_args, rounds=1, cell=None):
    """One run of the chain into the NEW folder `out`."""
    from splice import runsetup as R
    (out / "cwd").mkdir(parents=True, exist_ok=False)
    say("OUT", out)
    if cell is not None:
        if Path(cell["cell_config_path"]).parent != out:
            raise Stop("STOP the planned cell belongs to another folder")
        with open(cell["cell_config_path"], "xb") as f:
            f.write(cell["cell_config_text"].encode("ascii"))
    with open(out / "setup.json", "x", encoding="utf-8") as f:
        json.dump(R.build_setup("A", **FILTERS), f)
    log = out / "episodes.jsonl"
    cmd = [PY, "-B", str(HERE / "drive.py"), "--setup", str(out / "setup.json"), "--tree", str(SIM_TREE), "--trial", "A", "--log",
           str(log)] + (["--rounds", "2"] if rounds == 2 else []) + ["--"] + evaluator_args
    rc = launch("drive", cmd, out, DRIVE_LIMIT_S, trace="1", sa_rule=SA_RULE)
    if rc != 0 or not log.is_file() or not (out / CERT).is_file():
        raise Stop("STOP drive rc %s, or no episodes, or no referee file" % rc)


def main(argv):
    if len(argv) == 4 and argv[:2] == ["A", "--checks-child"] and argv[2] == "--chain":
        use_chain(argv[3])
        checks_child()
    elif len(argv) == 5 and argv[:2] == ["A", "--replay-child"] and argv[3] == "--chain":
        use_chain(argv[4])
        replay_child(argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
