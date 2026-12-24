"""RUN20261211-16 (forced_crossing, 48 cells) / RUN20261211-17 (iceberg, 46 cells): the D2-mixture PPO models
FC42M2 / FC43M2 / FC44M2 and IB42M2 / IB43M2 / IB44M2 on the RUN20261209-09 cell tables, 64 episodes each, final_test /
final-01 (41041), on the rental 4090s (Linux). Copy of run_pfexam_m2.py (RUN20261211-02, sha a2185d4d...) with only:
  * the task comes from models.json (one task per models.json; its sha is pinned per task below); the code tree is the
    training tree of that task's M2 models (forced_crossing 35cb8cb = 0f25888f..., iceberg b77fd13 = 3fe051fc...),
    both already hold 463a64f's 11001 pool registration byte for byte; cell tables, pools, gate task id per task;
  * run_hzexam.py's task parts: observation flags --a11-obs-speed-norm vessel_top, no --a11-obs-line, no line rule;
    environment SCI0 + the cell's own env (calm_t3: USVBENCH_GEOMETRY_TIER=3), acceptance checks that env;
  * the control replay (总管 12-11): a model of role "parity" (a RUN20261209-09 control on its examined checkpoint) runs
    its gate and then only the replay cells (forced_crossing: calm, allsuites_no_intruder, cur_D4, calm_t3; iceberg:
    calm, allsuites_no_intruder, cur_D4 - the iceberg table has no calm_t3); each finished cell is compared episode by
    episode with the control's RUN20261209-09 certificate (parity_ref_<M>.json, sha pinned in models.json):
    success_vnext, on_time, termination_reason, outcome, referee_version identical; every scenario_hashes axis
    identical, except spawn_pose on the listed envs only (the 12-10 Windows / Linux heading last-bit release); the
    referee's direct / standard / extreme / frozen-deadline times equal within 1e-9 relative; actual_time_s is reported,
    not judged. ANY difference = STOP of the whole run (exit 3). All replay cells equal -> q_<M>/PARITY-OK.txt.
  * every exam model has "after_parity": P. Its cells start only with a valid PARITY-OK of P: either P is earlier in the
    same model list (the first box; --cells-dry then plans without it, --cells checks q_<P>/PARITY-OK.txt when it gets
    there), or --parity P=<sha256 of PARITY-OK_<P>.txt> is given and ../PARITY-OK_<P>.txt (copied from the first box)
    has that sha and a valid content. Otherwise the model is refused.
  * r2 (independent review 12-11): per-cell ACCEPTED / REJECTED marker files (FINISHED counts ACCEPTED only); per-task
    cell cap (forced_crossing 600 s, iceberg 1200 s) and --deadman-hours = ceil(((gate + cells) x cap + 7200 s) / 3600);
    600 s timeouts on every dry run, the code-tree check and the warp import (timeout = STOP); a missing field = STOP.
  * --dry-run / --gates / --cells-dry / --cells take the model list; only the listed models' files are checked.
  * v2 (12-12, 6723dd81 + scatter / reach; forced_crossing and iceberg unchanged): two more tasks, each with its own
    training tree (scatter faa6fb3 = ba28b11a..., reach 37064b7 = 99ff5aa9...), D01 BlueBoat cell table without
    dynamic / appearing (scatter 48 = byte copy of the forced_crossing table: a tier-3 and pair task; reach 46 = byte
    copy of the iceberg table), pools pinned by the tree's own d7_pools manifests, the gate task of the tree's journal
    ids. Differences that apply ONLY to these two tasks: (1) no control replay (never examined before: no parity
    model, no after_parity, no --parity); (2) the observation divisor flag follows the task's training (scatter was
    trained without --a11-obs-speed-norm, i.e. fixed2: the flag is not passed; reach vessel_top as before); (3) a
    model must be named <SC|RE><seed>M2 with run <SC|RE>-BB-<seed>M2[x<k>] and its training_record.json must say this
    task, this seed, blueboat, completed, the task's gate id and the exam tree id; (4) a task name the program does
    not know is refused before anything is read. models.json sha of the two new tasks is pinned at packing time;
    until then (empty pin) the precheck refuses.
  * v2.1 (总管 12-12, from v2 486f20b6; forced_crossing and iceberg unchanged): scatter / reach only. (1) a judge stage:
    --first-cell M=sha runs ONLY the model's first cell (calm, real, not a dry run), measures its wall time against the
    task's cap (over the cap = STOP of the run, exit 3, FIRST-CELL-OVER-CAP; the cap is never raised here) and writes
    q_<M>/FIRST-CELL.txt; (2) --cells of these tasks is refused unless --judge-release R=sha names ../JUDGE-RELEASE.json
    with that sha: the pinned judge (JUDGE_SHA; empty = refused) judged R's first cell, the certificate sha equals R's
    calm certificate on this box, and the verdict row has every field; (3) a model that ran --first-cell continues
    from its second cell (the first cell's files are the only ones allowed in its certs/).
Never overwrites, never deletes, never retries. Exclusive lock ../run_hzexam_m2.lock while it runs.
usage: python -B run_hzexam_m2.py --dry-run M,M | --gates M,M | --cells-dry M=sha,M=sha | --cells M=sha,M=sha
       | --deadman-hours M,M      [--parity P=sha]  [--local TREE RUNS_DIR]
       v2.1, scatter / reach: --first-cell M=sha ;  --cells M=sha,M=sha --judge-release R=sha"""
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
LOCAL = "--local" in sys.argv
MISSING_EXC = (KeyError, TypeError, AttributeError, ValueError)   # r3 (re-check): all of these are a STOP
BASE = HERE.parent
WIN = os.name == "nt"
TREE = Path(sys.argv[sys.argv.index("--local") + 1]) if LOCAL else BASE / "tree"
RUNS = Path(sys.argv[sys.argv.index("--local") + 2]) if LOCAL else BASE / "runs"
POOLS = HERE / "pools"
if LOCAL:
    PY = sys.executable
elif WIN:
    PY = r"C:\usvb\env\Scripts\python.exe"
else:
    PY = "/root/autodl-tmp/usvb/env/bin/python"
WARP_WIN = r"C:\usvb\env\Lib\site-packages\isaacsim\extscache\omni.warp.core-1.8.2+wx64"
WARP_LX = "/root/autodl-tmp/usvb/env/lib/python3.11/site-packages/isaacsim/extscache/omni.warp.core-1.8.2+lx64"
WARP = WARP_WIN if WIN else WARP_LX
TAG = "hzexamm2"
TREE_IDS = {"forced_crossing": "0f25888fed91f48bf8dfb0d6699693be18cfdc6e1d957cd5798d9c2f874d838e",
            "iceberg": "3fe051fce08282261e0daf266c5a5cba053e1cae657ad7096bdc5d66cec521e1",
            "scatter": "ba28b11ac54e6441a88a34cf8f26334c4b979e89d426e4c2c2e12a51e79070dc",     # v2: faa6fb3
            "reach": "99ff5aa9819a11a5172f3c9c8085972346a8fecef894789fe2c2a10baa704e9e"}       # v2: 37064b7
MODELS_SHAS = {"forced_crossing": "e51f6ae22840c82ff1eaa222872ccb761bbe9c56c55e25d2945562f2d29f52e4", "iceberg": "7b8283f25fdd6b47894f2cc08699daf692dd943cf7ae083490837d1ca90492e1",
               "scatter": "", "reach": "a04e42f6e622de79676cd0e3edf3e5164e53edd34f298f766068e6da70bb1401"}            # v2: pinned when the pack is built; empty = refused
GATE_TASKS = {"forced_crossing": "Isaac-USV-HazardCross-BlueBoat-Journal-Direct-v1",
              "iceberg": "Isaac-USV-Iceberg-BlueBoat-Journal-Direct-v1",
              "scatter": "Isaac-USV-HazardScatter-BlueBoat-Journal-Direct-v1",
              "reach": "Isaac-USV-Reach-BlueBoat-Journal-Direct-v1"}
NCELLS = {"forced_crossing": 48, "iceberg": 46, "scatter": 48, "reach": 46}
CELLS_SHAS = {"forced_crossing": "92ea1583b5093017a1322e201f9fd6f3637abdec36289871a97225063c28a91e",
              "iceberg": "1f655aac1a4d69faf3a01270059d5464b714d549e4939e475929126691d99bb3",
              "scatter": "92ea1583b5093017a1322e201f9fd6f3637abdec36289871a97225063c28a91e",   # = forced_crossing bytes
              "reach": "1f655aac1a4d69faf3a01270059d5464b714d549e4939e475929126691d99bb3"}     # = iceberg bytes
POOL_SHAS = {
    "forced_crossing": {
        "forced_crossing__blueboat_v2__seed11001.json.gz": "576d4a37bc0c41235eaa913754b56f5e6cfc3e5b8d6b0ca30e7542fc8f53b966",
        "forced_crossing__blueboat_v2__seed41041.json.gz": "3e9f148666710a5608ffac41857d370a4eaf13273bdbee444f37c44f206daada",
        "forced_crossing__blueboat_v2__seed41041__tier3.json.gz":
            "d5e4644365ee7fd420cef146f688a9fcd90c824ae6a7191f01ed591bfa1f623a"},
    "iceberg": {
        "iceberg__blueboat_v2__seed11001.json.gz": "bd3369e68b9bc69d6475e03b630d6fbf1dbfd4e129af032b71125d091cb6e6c1",
        "iceberg__blueboat_v2__seed41041.json.gz": "3f9e6abac2db1e0707c368557dda3c2f43dd3d17750b65cbfdf22126ddf8481d"},
    # v2: tasks/hazard_nav/d7_pools/MANIFEST.json and MANIFEST_tier3.json of the faa6fb3 and 37064b7 trees (identical)
    "scatter": {
        "scatter__blueboat_v2__seed11001.json.gz": "45f718be3f24d538abbdcc30f5a14631e79cd81ce6c807f777e67f9a7848e08a",
        "scatter__blueboat_v2__seed41041.json.gz": "17921562c46e28f559d505d5b75501aee978fd6992ea706f4a5498df98c30642",
        "scatter__blueboat_v2__seed41041__tier3.json.gz":
            "6f2093487e3cec3ef08287f5ffb724ff9556a9eeb9f19435c85679f9a89fb2fd"},
    "reach": {
        "reach__blueboat_v2__seed11001.json.gz": "a9bbd15ae438b62ef61c95e52c587e762013be7648914006576dc20a49be6b48",
        "reach__blueboat_v2__seed41041.json.gz": "85d03fbf7550d2c7b755e9047127e7b1b4a860966a1dbf7258f6a67032ab5fb3"}}
SPAWN_RELEASE = {"forced_crossing": [2, 9, 36], "iceberg": [4, 14, 61]}     # RUN20261209-09 补记 12-10
PARITY_CONDS_BY_TASK = {"forced_crossing": ["calm", "allsuites_no_intruder", "cur_D4", "calm_t3"],   # table order
                        "iceberg": ["calm", "allsuites_no_intruder", "cur_D4"],
                        "scatter": [], "reach": []}   # v2: no control replay
NO_PARITY_TASKS = ("scatter", "reach")                # v2: never examined before, no control model
# v2: --a11-obs-speed-norm per task, as each task's M2 models were trained (None = flag not passed = the tree default
# fixed2; scatter's training_args have no such flag, reach's have vessel_top)
OBS_SPEED_NORM = {"forced_crossing": "vessel_top", "iceberg": "vessel_top", "scatter": None, "reach": "vessel_top"}
NAME_RULE = {"scatter": ("SC", "SC-BB-"), "reach": ("RE", "RE-BB-")}       # v2: code <AB><seed>M2, run <prefix><seed>M2[x<k>]
NEW_SEEDS = (42, 43, 44)
# v2.1: the judge of the scatter / reach exam (sha of the judge script that wrote the release); empty = not pinned yet
# = --cells of these tasks refused. JUDGE_FIELDS = the verdict row fields the release must carry (judge_cells.csv).
JUDGE_SHA = "e15cf9d4ae4606345b45394c8ea99ddcd880fa88910feecb14fb95ee9874625f"
JUDGE_CLS = ("on_time", "late", "safe_failure", "abnormal_manoeuvre_timeout", "dangerous_terminal", "evidence_incomplete")
JUDGE_FIELDS = ("model", "task", "cond", "valid", "why", "n", "n_na", "success", "cert_sha256") + JUDGE_CLS
PARITY_OUTCOME = ("success_vnext", "on_time", "termination_reason", "outcome", "referee_version")
# per gate / cell cap (r2, review item 6). RUN20261209-09 certificate times (started_at..ended_at): forced_crossing on
# the 4080 max 133 s (gate 63 s); iceberg on the 5070 laptop max 1099 s (gate 582 s); a rental 4090 ~0.4x the 5070.
CELL_CAP_S = {"forced_crossing": 600, "iceberg": 1200,
              "scatter": 1200, "reach": 600}          # v2: C01 card-hours scatter 1.3 x forced_crossing, reach 0.4 x
DEADMAN_MARGIN_S = 7200                               # setup, dry runs, the ledger round trip
SUB_TIMEOUT_S = 600                                   # dry runs, code-tree check, warp import
SCI0 = {"USVBENCH_REFEREE": "vnext", "USVBENCH_SA_RULE": "state_anchored_v4"}
CFG = {"num_envs": 64, "episodes": 64, "seed": {"eval_seed": 41041, "seed_namespace": "final_test",
       "seed_block": "final-01", "run_purpose": "final_test"}, "env": {"USVBENCH_REFEREE": "vnext", "USVB_TRACE": "1"}}
GATE_MIN = 26
DOC = json.loads((HERE / "models.json").read_text(encoding="ascii"))
TASK = DOC["task"]
if not isinstance(TASK, str) or TASK not in TREE_IDS:                    # v2: before any per-task table is read
    raise SystemExit("REFUSE task %r in models.json (known: %s)" % (TASK, ", ".join(sorted(TREE_IDS))))
MODELS = DOC["models"]
TIMEOUT_S = CELL_CAP_S[TASK]
PARITY_CONDS = PARITY_CONDS_BY_TASK[TASK]
TREE_ID = TREE_IDS[TASK]
GATE_TASK = GATE_TASKS[TASK]
POOL_SHA = POOL_SHAS[TASK]
CELLS = json.loads((HERE / ("cells_%s.json" % TASK)).read_text(encoding="ascii"))
LOCK = BASE / "run_hzexam_m2.lock"


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(*a):
    print(utc(), *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class ModelStop(Exception):
    pass


def model(code):
    m = MODELS[code]
    run = RUNS / m["run"]
    return m, run, run / m["checkpoint"]


def out_dir(code):
    return BASE / ("q_" + code)


def cells_of(code):
    if MODELS[code]["role"] == "parity":
        return [c for c in CELLS if c["cond"] in PARITY_CONDS]
    return CELLS


def sci_of(cell):
    return dict(SCI0, **cell["env"])


def env(sci):
    e = {k: v for k, v in os.environ.items() if not k.upper().startswith(("USVBENCH_", "USVB_"))}
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        e[k] = "3"
    e.update(sci, OMNI_KIT_ACCEPT_EULA="YES", PYTHONDONTWRITEBYTECODE="1", USVBENCH_D7_POOL_DIR=str(POOLS))
    # r2 (review item 9): the trajectory traces are part of acceptance (Q.trace_index_errors); usvb_trace.py writes
    # them by default, but the switch is now set explicitly, as queue_lx does with CFG["env"] (not a scientific variable)
    e["USVB_TRACE"] = CFG["env"]["USVB_TRACE"]
    e["PYTHONPATH"] = WARP + (os.pathsep + os.environ["USVBEXAM_LOCAL_PYTHONPATH"]
                              if LOCAL and os.environ.get("USVBEXAM_LOCAL_PYTHONPATH") else "")
    return e


CALM = {"cond": "calm", "tokens": [], "env": {}}


def command(code, name, cell, gate=False):
    m, run, ck = model(code)
    out = out_dir(code)
    cmd = [PY, "-X", "usvbexec=" + TAG, "-X", "usvbcell=" + name, "-B", str(HERE / "run_cell_a11.py"),
           "--tree", str(TREE), "--a11-training-run", str(run), "--a11-obs-clock", "on", "--a11-decision-hz", "10"]
    if OBS_SPEED_NORM[TASK]:                          # v2: forced_crossing / iceberg / reach vessel_top, scatter none
        cmd += ["--a11-obs-speed-norm", OBS_SPEED_NORM[TASK]]
    cmd += ["--task", "journal:" + TASK, "--vessel", "blueboat", "--controller", "ppo",
            "--training-seed", str(m["seed"]), "--checkpoint", str(ck), "--level", "0",
            "--num-envs", "64", "--device", "cuda:0"]
    if gate:
        cmd += ["--seed-namespace", "selection", "--eval-seed-block", "selection-gate-01", "--run-purpose", "selection",
                "--episodes", "128", "--out", str(out / "gate" / "gate.json")]
    else:
        cmd += ["--seed-namespace", "final_test", "--eval-seed-block", "final-01", "--run-purpose", "final_test",
                "--gate-ledger", str(out / "gate_ledger.json"), "--episodes", "64",
                "--out", str(out / "certs" / (name + ".json"))]
    if cell["tokens"]:
        cmd += ["--suite"] + cell["tokens"]
    for k in sorted(sci_of(cell)):
        cmd += ["--allow-env", k]
    return cmd


def run_limited(cmd, what, **kw):
    """subprocess.run with SUB_TIMEOUT_S; a timeout is a STOP (r2, review item 7)."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=SUB_TIMEOUT_S, **kw)
    except subprocess.TimeoutExpired:
        stop("TIMEOUT %s after %d s" % (what, SUB_TIMEOUT_S))


def dry(code, name, cell, gate=False):
    r = run_limited(command(code, name, cell, gate) + ["--dry-run"], "dry run of %s" % name, env=env(sci_of(cell)))
    if r.returncode:
        raise ModelStop("REFUSE %s: %s" % (name, r.stderr[-900:]))
    got = json.loads(r.stdout)["command"]
    if cell["tokens"] and got[got.index("--suite") + 1:][:len(cell["tokens"])] != cell["tokens"]:
        raise ModelStop("REFUSE suite tokens %s" % name)


CLEANUP_FAILED = []


def group_live(pgid):
    """Linux: pids of the process group pgid that are not zombies (read from /proc; the leader is never reaped here,
    so the group id cannot be reused while we signal it)."""
    live = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % d, "rb") as f:
                s = f.read().decode("ascii", "replace")
        except OSError:
            continue
        rest = s[s.rfind(")") + 2:].split()
        if len(rest) > 2 and int(rest[2]) == pgid and rest[0] != "Z":
            live.append(int(d))
    return live


def end_child(p):
    """End only this child and its own children. True when they are gone."""
    if WIN:
        k = subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        try:
            p.wait(120)
        except subprocess.TimeoutExpired:
            return False
        return k.returncode == 0
    for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 60)):
        if not group_live(p.pid):
            break
        os.killpg(p.pid, sig)                         # leader not reaped yet: the group id is still ours
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline and group_live(p.pid):
            time.sleep(0.5)
    if group_live(p.pid):
        return False
    p.wait(60)                                        # only now reap the leader
    return True


def launch(code, name, cell, log, gate=False):
    extra = {"creationflags": 0x08000000} if WIN else {"start_new_session": True}
    with open(log, "x", encoding="utf-8") as f:
        p = subprocess.Popen(command(code, name, cell, gate), stdout=f, stderr=subprocess.STDOUT,
                             env=env(sci_of(cell)), cwd=str(out_dir(code) / "cwd"), stdin=subprocess.DEVNULL, **extra)
        say("START", name, p.pid)
        try:
            return p.wait(TIMEOUT_S)
        except subprocess.TimeoutExpired:
            if not end_child(p):
                CLEANUP_FAILED.append(name)
                stop("timeout of %s, its process tree could not be ended" % name)
            return "timeout"


def check(code, f, cell, want):
    """[reasons] a finished condition cell is not accepted: D01's own acceptance, then what is special here.
    want = the ledger sha256 approved by --cells (not re-read from disk)."""
    m, run, ck = model(code)
    for s in (str(TREE / "scripts"), str(TREE / "scripts" / "rental_lx")):
        if s not in sys.path:
            sys.path.insert(0, s)
    import a11_eval_policy_io as M
    import queue_lx as Q
    doc = json.loads(f.read_text(encoding="utf-8"))
    qcell = {"name": f.stem, "task": TASK, "vessel": "blueboat", "controller": "ppo", "role": "plain",
             "variant": None, "tokens": cell["tokens"], "env": cell["env"]}
    bad = list(Q.cert_acceptance(doc, qcell, CFG, 41041)) + list(Q.trace_index_errors(Q.trace_index_of(f), CFG))
    h = doc["header"]
    adm = h["cell_config"]["configuration"]["admission"]
    for label, got, exp in (("tree", h["code"].get("code_tree_sha256"), TREE_ID),
                            ("checkpoint", h["checkpoint"]["sha256"], m["checkpoint_sha256"]),
                            ("controller", h["controller"].get("name"), "learned"),
                            ("sci", h["scientific_environment"], sci_of(cell)),
                            ("tokens", h["suite_presets"]["journal_conditions"]["tokens"], cell["tokens"]),
                            ("admission", (adm["status"], adm["flag"], adm["ledger"]["sha256"]), ("admitted", "pass", want))):
        if got != exp:
            bad.append("%s %r != %r" % (label, got, exp))
    record = json.loads((run / "training_record.json").read_text(encoding="utf-8"))
    try:
        M.check_certificate(doc, f, M.expected_for_run(run, record), m["checkpoint_sha256"])
    except M.A11EvalError as exc:
        bad.append("A11 %s" % exc)
    return bad


def gate_successes(code):
    m, run, ck = model(code)
    g = out_dir(code) / "gate" / "gate.json"
    doc = json.loads(g.read_text(encoding="utf-8"))
    n = sum(r["success"] is True for r in doc["records"])
    h = doc["header"]
    ns, jc = h.get("seed_namespace") or {}, (h.get("suite_presets") or {}).get("journal_conditions") or {}
    bad = [x for x, b in (("records %d" % len(doc["records"]), len(doc["records"]) != 128),
                          ("tree", h["code"].get("code_tree_sha256") != TREE_ID),
                          ("environment", h["scientific_environment"] != SCI0),
                          ("checkpoint", h["checkpoint"]["sha256"] != m["checkpoint_sha256"]),
                          ("complete", h.get("complete") is not True or h.get("episodes_requested") != 128),
                          ("task", h.get("task_id") != GATE_TASK or h.get("vessel") != "blueboat_v2"),
                          ("seed block", (h.get("eval_seed"), ns.get("seed"), ns.get("block_id"), ns.get("namespace"),
                                          ns.get("purpose")) != (11001, 11001, "selection-gate-01", "selection",
                                                                 "selection")),
                          ("calm", jc.get("tokens") != [] or (jc.get("dynamic") or {}).get("enabled") is not False
                           or (h.get("suite_presets") or {}).get("suite") != [] or h.get("level") != 0),
                          ("training seed", h["cell_config"]["configuration"]["admission"].get("training_seed")
                           != m["seed"])) if b]
    return n, bad


def precheck_common():
    if TASK not in TREE_IDS or len(MODELS_SHAS[TASK]) != 64 or sha(HERE / "models.json") != MODELS_SHAS[TASK]:
        raise SystemExit("REFUSE models.json sha / task")
    if sha(HERE / ("cells_%s.json" % TASK)) != CELLS_SHAS[TASK]:
        raise SystemExit("REFUSE cells_%s.json sha" % TASK)
    r = run_limited([PY, "-B", "-I", "-c", "import sys,pathlib;sys.path.insert(0,sys.argv[1]+'/scripts');"
                     "import code_tree;print(code_tree.manifest_from_tree(pathlib.Path(sys.argv[1]))[2])", str(TREE)],
                    "code-tree check")
    tid = r.stdout.strip()
    if r.returncode or tid != TREE_ID:
        raise SystemExit("REFUSE tree id %s %s" % (tid, r.stderr[-300:]))
    if not LOCAL:
        r = run_limited([PY, "-B", "-c", "import sys;sys.path.insert(0,sys.argv[1]);import warp;"
                         "import reference_environment as E;E.require_official_match({'purpose':'final_test',"
                         "'namespace':'final_test'},E.reference_block());print(warp.__file__)",
                         str(TREE / "scripts")], "warp import / reference environment", env=env(SCI0))
        if r.returncode or not r.stdout.strip() or \
                not r.stdout.strip().splitlines()[-1].lower().startswith(WARP.lower()):
            raise SystemExit("REFUSE reference environment / warp: %s %s" % (r.stdout[-200:], r.stderr[-600:]))
    for k, v in POOL_SHA.items():
        if sha(POOLS / k) != v:
            raise SystemExit("REFUSE pool %s" % k)
    n = NCELLS[TASK]
    if len(CELLS) != n or CELLS[0]["cond"] != "calm" or len({c["cond"] for c in CELLS}) != n:
        raise SystemExit("REFUSE cells")
    if [c["cond"] for c in CELLS if c["cond"] in PARITY_CONDS] != PARITY_CONDS:
        raise SystemExit("REFUSE replay cells not in the table in this order")
    if TASK in NO_PARITY_TASKS:                       # v2: scatter / reach (forced_crossing / iceberg: the loop below)
        for code, m in MODELS.items():
            name_problems = new_task_name_problems(code, m)
            if name_problems:
                raise SystemExit("REFUSE models.json entry %s: %s" % (code, "; ".join(name_problems)))
        return
    for code, m in MODELS.items():
        if m["role"] not in ("exam", "parity") or (m["role"] == "parity") != ("parity_ref" in m) or \
                (m["role"] == "exam") != bool(m.get("after_parity")) or \
                (m.get("after_parity") and MODELS.get(m["after_parity"], {}).get("role") != "parity"):
            raise SystemExit("REFUSE models.json entry %s (every exam model needs after_parity)" % code)


def new_task_name_problems(code, m):
    """v2, scatter / reach only: [] when the models.json entry is an exam model whose code, run and seed agree."""
    ab, prefix = NAME_RULE[TASK]
    seed = m.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed not in NEW_SEEDS:
        return ["seed %r is not one of %s" % (seed, list(NEW_SEEDS))]
    out = []
    if m.get("role") != "exam" or "after_parity" in m or "parity_ref" in m or "parity_ref_sha256" in m:
        out.append("role must be exam, without after_parity / parity_ref (this task has no control replay)")
    if code != "%s%dM2" % (ab, seed):
        out.append("code %s does not match seed %d (want %s%dM2)" % (code, seed, ab, seed))
    run, stem = str(m.get("run")), "%s%dM2" % (prefix, seed)
    if not (run == stem or (run.startswith(stem + "x") and run[len(stem) + 1:].isdigit()
                            and run[len(stem) + 1:][:1] != "0")):
        out.append("run %r does not match seed %d (want %s or %sx<k>)" % (run, seed, stem, stem))
    ck = str(m.get("checkpoint"))
    if ck.startswith(("/", "\\")) or ".." in ck.replace("\\", "/").split("/") or ":" in ck:
        out.append("checkpoint %r is not a path inside the run folder" % ck)
    return out


def new_task_record_problems(m, record):
    """v2, scatter / reach only: the training record must be of this task, seed, vessel, gate id and exam tree."""
    out = []
    for label, got, exp in (("task", record.get("task"), TASK), ("training_seed", record.get("training_seed"), m["seed"]),
                            ("vessel", record.get("vessel"), "blueboat"), ("status", record.get("status"), "completed"),
                            ("journal_id", record.get("journal_id"), GATE_TASK),
                            ("code_tree_sha256", record.get("code_tree_sha256"), TREE_ID)):
        if got != exp or type(got) is not type(exp):
            out.append("training record %s %r != %r" % (label, got, exp))
    return out


def precheck_model(code):
    m, run, ck = model(code)
    if TASK in NO_PARITY_TASKS and not (ck.is_file() and (run / "training_record.json").is_file()):
        raise ModelStop("REFUSE %s: checkpoint %s or training record missing" % (code, ck))    # v2: a clean refusal
    if sha(ck) != m["checkpoint_sha256"] or sha(run / "training_record.json") != m["training_record_sha256"]:
        raise ModelStop("REFUSE checkpoint / training record of %s" % code)
    if TASK in NO_PARITY_TASKS:                       # v2: scatter / reach
        bad = new_task_name_problems(code, m) or \
            new_task_record_problems(m, json.loads((run / "training_record.json").read_text(encoding="utf-8")))
        if bad:
            raise ModelStop("REFUSE %s: %s" % (code, "; ".join(bad)))
    if m["role"] == "parity":
        parity_ref(code)


def stop(text):
    say("STOP", text)
    stem = "STOP_%s_%d" % (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), os.getpid())
    for i in range(1000):
        try:
            with open(BASE / ("%s_%d.txt" % (stem, i)), "x", encoding="ascii", errors="replace") as f:
                f.write("%s STOP %s\n" % (utc(), text))
            break
        except FileExistsError:
            continue
    raise SystemExit(3)


def unused(stem):
    for i in range(1000):
        p = BASE / ("%s_%d" % (stem, i))
        if not p.exists():
            return p
    raise SystemExit("no free name for %s" % stem)


def parse_codes(arg, with_sha):
    out = []
    for x in arg.split(","):
        code, _, s = x.partition("=")
        if code not in MODELS or code in [c for c, _ in out]:
            raise SystemExit("REFUSE model %r" % code)
        if with_sha and len(s) != 64:
            raise SystemExit("REFUSE %s: the ledger sha256 is required (M=sha)" % code)
        if not with_sha and s:
            raise SystemExit("REFUSE %s: no =sha here" % code)
        out.append((code, s))
    return out


# ---- control replay (parity) ---------------------------------------------------------------------------------------
def parity_ref(code):
    """parity_ref_<code>.json (make_pack_hzexam_m2.py, from the control's RUN20261209-09 certificates, read without
    editing them): {schema, task, control, checkpoint_sha256, release_spawn_envs, cells {cond: {source, source_sha256,
    tokens, env, episodes {"env:ep": {success_vnext, on_time, termination_reason, scenario_hashes, reference_times,
    actual_time_s}}}}}"""
    m = MODELS[code]
    p = HERE / m["parity_ref"]
    if not p.is_file() or sha(p) != m["parity_ref_sha256"]:
        raise ModelStop("REFUSE parity reference %s missing or sha != %s" % (p, m["parity_ref_sha256"]))
    ref = json.loads(p.read_text(encoding="ascii"))
    if ref.get("schema") != "hzexamm2.parity_ref/1" or ref.get("task") != TASK or ref.get("control") != code or \
            ref.get("checkpoint_sha256") != m["checkpoint_sha256"] or sorted(ref.get("cells") or {}) != sorted(PARITY_CONDS) \
            or ref.get("release_spawn_envs") != SPAWN_RELEASE[TASK]:
        raise ModelStop("REFUSE parity reference %s content" % p)
    for c in cells_of(code):
        rc = ref["cells"][c["cond"]]
        if rc.get("tokens") != c["tokens"] or rc.get("env") != c["env"] or len(rc.get("episodes") or {}) != 64:
            raise ModelStop("REFUSE parity reference cell %s" % c["cond"])
    return ref


def parity_problems(doc, ref_cell, want_ck, release):
    """[] when this replay certificate equals the control's per-episode results; else every difference."""
    if not isinstance(doc, dict) or doc.get("complete") is not True or (doc.get("header") or {}).get("complete") is not True or \
            ((doc.get("header") or {}).get("checkpoint") or {}).get("sha256") != want_ck:
        return ["certificate incomplete or not of the checkpoint %s" % want_ck[:12]]
    out = []
    recs = {}
    for r in doc.get("records") or []:
        k = "%s:%s" % (r.get("env"), r.get("ep"))
        if k in recs:
            out.append("episode %s twice" % k)
        recs[k] = r
    want = ref_cell["episodes"]
    if set(recs) != set(want):
        out.append("episode keys differ: only replay %s, only control %s"
                   % (sorted(set(recs) - set(want))[:5], sorted(set(want) - set(recs))[:5]))
    for k in sorted(set(recs) & set(want)):
        r, w = recs[k], want[k]
        v = r.get("referee_vnext") or {}
        got = {"success_vnext": v.get("success_vnext"), "on_time": v.get("on_time"),
               "termination_reason": r.get("termination_reason"), "outcome": r.get("outcome"),
               "referee_version": v.get("referee_version")}
        out += ["%s %s: %r, control %r" % (k, f, got[f], w.get(f, "<missing in reference>"))
                for f in PARITY_OUTCOME if f not in w or got[f] != w[f]]
        sh = r.get("scenario_hashes") or {}
        if set(sh) != set(w["scenario_hashes"]):
            out.append("%s scenario axes differ: %s" % (k, sorted(set(sh) ^ set(w["scenario_hashes"]))))
        for a, h in sorted(w["scenario_hashes"].items()):
            # 12-11 owner ruling (a): the waves fingerprint hashes float32 realisation bytes that differ by rounding
            # between Linux and Windows (addenda RUN20261211-16/-17 waves); like spawn_pose it is not compared.
            if sh.get(a) != h and not (a == "spawn_pose" and r.get("env") in release) and a != "waves":
                out.append("%s scenario %s differs" % (k, a))
        for f, x in sorted(w["reference_times"].items()):
            y = v.get(f)
            if x is None:                             # the control has no value (e.g. calm_t3 frozen deadline): same
                if y is not None or f not in v:
                    out.append("%s %s %r, control None" % (k, f, y))
                continue
            # r3 (re-check E): written as "not <=" so a NaN on either side is a difference
            if not isinstance(y, (int, float)) or isinstance(y, bool) or \
                    not (abs(y - x) <= 1e-9 * max(1.0, abs(x))):
                out.append("%s %s %r, control %r" % (k, f, y, x))
    return out


def parity_report(doc, ref_cell, release):
    """Reported, not judged."""
    recs = {"%s:%s" % (r.get("env"), r.get("ep")): r for r in doc.get("records") or []}
    diffs, spawn = [], []
    for k, w in ref_cell["episodes"].items():
        r = recs.get(k)
        if not r:
            continue
        a = (r.get("referee_vnext") or {}).get("actual_time_s")
        if isinstance(a, (int, float)) and isinstance(w.get("actual_time_s"), (int, float)):
            diffs.append(abs(a - w["actual_time_s"]))
        if (r.get("scenario_hashes") or {}).get("spawn_pose") != w["scenario_hashes"].get("spawn_pose"):
            spawn.append(k)
    return {"actual_time_max_abs_diff_s": max(diffs) if diffs else None,
            "actual_time_episodes_differing": sum(x > 1e-9 for x in diffs), "spawn_pose_released": spawn}


def parity_cell(code, cond, f):
    """after the acceptance check of a parity cell: compare with the control. r3 (re-check): returns the
    differences; the caller writes ACCEPTED only when there are none, else REJECTED and then STOP."""
    m = MODELS[code]
    ref = parity_ref(code)
    doc = json.loads(f.read_text(encoding="utf-8"))
    probs = parity_problems(doc, ref["cells"][cond], m["checkpoint_sha256"], SPAWN_RELEASE[TASK])
    rep = parity_report(doc, ref["cells"][cond], SPAWN_RELEASE[TASK])
    say("PARITY", code, cond, "differences %d" % len(probs), json.dumps(rep))
    if probs:
        (out_dir(code) / ("PARITY-DIFF_%s.txt" % cond)).write_text("\n".join(probs) + "\n", encoding="ascii",
                                                                     errors="replace")
    return ["PARITY-MISMATCH %d differences, first: %s" % (len(probs), " | ".join(probs[:5]))] if probs else []


def parity_ok(p):
    """True when q_<p>/PARITY-OK.txt is there and the replay certificates it names are on disk with those sha256."""
    f = out_dir(p) / "PARITY-OK.txt"
    if not f.is_file():
        return False
    for c in PARITY_CONDS:
        if not (out_dir(p) / "certs" / ("hz_%s_%s.json" % (p, c))).is_file():
            return False
    w = f.read_text(encoding="ascii").split()
    want = ["PARITY-OK", p] + [x for c in PARITY_CONDS for x in (c, sha(out_dir(p) / "certs" / ("hz_%s_%s.json" % (p, c))))]
    return w[1:] == want if len(w) == len(want) + 1 else False


def relayed_parity_ok(p, want_sha):
    """The first box's q_<p>/PARITY-OK.txt copied here as ../PARITY-OK_<p>.txt (remote_parity_relay_hzexam_m2.ps1):
    its sha256 must be the one given with --parity, its content one line 'utc PARITY-OK p cond sha ...' over all
    replay cells in table order, each sha 64 hex. A copy of this box's own q_<p>/PARITY-OK.txt is accepted too."""
    if not want_sha or len(want_sha) != 64:
        return False
    for f in (BASE / ("PARITY-OK_%s.txt" % p), out_dir(p) / "PARITY-OK.txt"):
        if not f.is_file() or sha(f) != want_sha:
            continue
        if f.name == "PARITY-OK.txt":
            return parity_ok(p)
        w = f.read_text(encoding="ascii").split()
        if len(w) != 3 + 2 * len(PARITY_CONDS) or w[1:3] != ["PARITY-OK", p]:
            return False
        pairs = w[3:]
        return pairs[0::2] == PARITY_CONDS and all(len(x) == 64 and all(ch in "0123456789abcdef" for ch in x)
                                                   for x in pairs[1::2])
    return False


# ---- phases ---------------------------------------------------------------------------------------------------------
def do_gate(code):
    out = out_dir(code)
    if out.exists():
        raise ModelStop("REFUSE exists %s" % out)
    precheck_model(code)
    dry(code, "gate_" + code, CALM, gate=True)
    for d in ("certs", "cwd", "gate"):
        (out / d).mkdir(parents=True)
    rc = launch(code, "gate_" + code, CALM, out / "gate" / "gate.log", gate=True)
    if rc != 0 or not (out / "gate" / "gate.json").is_file():
        raise ModelStop("gate rc %s" % rc)
    n, bad = gate_successes(code)
    say("GATE", code, "successes %d of 128 (needs %d)" % (n, GATE_MIN), " | ".join(bad))
    if bad or n < GATE_MIN:
        raise ModelStop("gate not passed")
    (out / "gate" / "GATE-OK.txt").write_text("%s %s %d %s\n" % (utc(), code, n, sha(out / "gate" / "gate.json")),
                                              encoding="ascii")
    say("GATE-OK", code, n, "gate.json sha256", sha(out / "gate" / "gate.json"))


def ledger_ok(code, want, after_first=False):
    out = out_dir(code)
    L, G, ok = out / "gate_ledger.json", out / "gate" / "gate.json", out / "gate" / "GATE-OK.txt"
    if not L.is_file() or sha(L) != want:
        raise ModelStop("ledger missing or sha != %s" % want)
    n, bad = gate_successes(code)
    if bad or n < GATE_MIN:
        raise ModelStop("gate recomputed: %d %s" % (n, bad))
    gsha = sha(G)
    if not ok.is_file() or ok.read_text(encoding="ascii").split()[1:] != [code, str(n), gsha]:
        raise ModelStop("GATE-OK.txt missing or not this model / successes / gate.json sha")
    rec = json.loads(L.read_text(encoding="ascii"))["records"]
    m = MODELS[code]
    if len(rec) != 1:
        raise ModelStop("ledger records %d" % len(rec))
    r, gc = rec[0], rec[0].get("gate_certificate") or {}
    for label, got, exp in (("gate sha", gc.get("sha256"), gsha), ("gate successes", gc.get("successes"), n),
                            ("gate block", (gc.get("seed_namespace"), gc.get("seed_block"), gc.get("episodes"),
                                            gc.get("complete")), ("selection", "selection-gate-01", 128, True)),
                            ("checkpoint", (r.get("checkpoint") or {}).get("sha256"), m["checkpoint_sha256"]),
                            ("training record", r.get("training_record_sha256"), m["training_record_sha256"]),
                            ("training seed", r.get("training_seed"), m["seed"]), ("task", r.get("task_id"), GATE_TASK),
                            ("vessel", r.get("vessel"), "blueboat"), ("verdict", r.get("verdict"), "pass")):
        if got != exp:
            raise ModelStop("ledger %s %r != %r" % (label, got, exp))
    if after_first:                                   # v2.1: only the first cell's files, its FIRST-CELL.txt
        first_cell_ok(code)
    elif any((out / "certs").iterdir()) or (out / "FINISHED.txt").exists() or (out / "FIRST-CELL.txt").exists():
        raise ModelStop("certs not empty / FINISHED.txt")


# ---- v2.1: first cell (judge stage), scatter / reach only ------------------------------------------------------------
def first_cell_ok(code):
    """v2.1: q_<M>/FIRST-CELL.txt says ACCEPTED with the sha of the calm certificate now on disk, its ACCEPTED marker
    names that sha, certs/ holds nothing but that cell's files, no FINISHED.txt. Returns the certificate sha."""
    out, name = out_dir(code), "hz_%s_%s" % (code, CELLS[0]["cond"])
    cert = out / "certs" / (name + ".json")
    fc = out / "FIRST-CELL.txt"
    if not fc.is_file() or not cert.is_file() or (out / "FINISHED.txt").exists():
        raise ModelStop("first cell of %s: FIRST-CELL.txt / certificate missing, or FINISHED.txt exists" % code)
    cs = sha(cert)
    w = fc.read_text(encoding="ascii").split()
    if w[1:4] != ["FIRST-CELL", code, CELLS[0]["cond"]] or w[-2:] != ["ACCEPTED", cs]:
        raise ModelStop("first cell of %s: FIRST-CELL.txt is not ACCEPTED %s" % (code, cs))
    acc = out / "certs" / (name + ".ACCEPTED.txt")
    if not acc.is_file() or acc.read_text(encoding="ascii").split()[1:4] != ["ACCEPTED", name, cs]:
        raise ModelStop("first cell of %s: ACCEPTED marker missing or not this certificate" % code)
    other = [p.name for p in (out / "certs").iterdir() if not p.name.startswith(name + ".")]
    if other:
        raise ModelStop("first cell of %s: certs/ holds other files %s" % (code, other[:5]))
    return cs


def do_first_cell(code, want):
    """v2.1: the model's first cell (calm), real; wall time against the cap; over the cap = STOP (never raised here)."""
    if TASK not in NO_PARITY_TASKS:
        raise ModelStop("REFUSE --first-cell is for %s only" % ", ".join(NO_PARITY_TASKS))
    precheck_model(code)
    ledger_ok(code, want)
    c, out = CELLS[0], out_dir(code)
    name = "hz_%s_%s" % (code, c["cond"])
    cert = out / "certs" / (name + ".json")
    dry(code, name, c)
    t0 = time.monotonic()
    rc = launch(code, name, c, out / "certs" / (name + ".log"))
    wall = time.monotonic() - t0
    if rc == "timeout" or wall > TIMEOUT_S:
        mark(out, name, ["over the cap: wall_s %.0f cap_s %d" % (wall, TIMEOUT_S)], cert)
        stop("FIRST-CELL-OVER-CAP %s %s wall_s %.0f cap_s %d: stop and report, the cap is not raised"
             % (code, c["cond"], wall, TIMEOUT_S))
    try:
        bad = check(code, cert, c, want) if rc == 0 else ["rc %s" % rc]
    except MISSING_EXC as exc:
        mark(out, name, ["missing field: %s %s" % (type(exc).__name__, str(exc)[:300])], cert)
        stop("MISSING-FIELD in the certificate of %s: %s %s" % (name, type(exc).__name__, str(exc)[:300]))
    except Exception as exc:  # noqa: BLE001
        bad = ["check raised %s: %s" % (type(exc).__name__, str(exc)[:300])]
    mark(out, name, bad, cert)
    kind, cs = ("REJECTED" if bad else "ACCEPTED"), (sha(cert) if cert.is_file() else "no-certificate")
    with open(out / "FIRST-CELL.txt", "x", encoding="ascii") as f:
        f.write("%s FIRST-CELL %s %s wall_s %.0f cap_s %d %s %s\n" % (utc(), code, c["cond"], wall, TIMEOUT_S, kind, cs))
    say("FIRST-CELL", code, c["cond"], "wall_s %.0f cap_s %d" % (wall, TIMEOUT_S), kind, cs, " | ".join(bad)[:900])
    if bad:
        raise ModelStop("first cell not accepted")


def judge_release_ok(rel):
    """v2.1: --judge-release R=sha -> ../JUDGE-RELEASE.json with that sha; written from the pinned judge's verdict on
    R's first cell: {task, model, cond, cert_sha256, judge_sha256, judge_cells_csv_sha256, row {JUDGE_FIELDS}}."""
    if len(JUDGE_SHA) != 64:
        raise SystemExit("REFUSE --cells of %s: the judge sha is not pinned in this program (JUDGE_SHA)" % TASK)
    if rel is None:
        raise SystemExit("REFUSE --cells of %s: --judge-release R=<sha256 of ../JUDGE-RELEASE.json> is required" % TASK)
    code, want = rel
    p = BASE / "JUDGE-RELEASE.json"
    if code not in MODELS or not p.is_file() or sha(p) != want:
        raise SystemExit("REFUSE judge release %s: model unknown, or ../JUDGE-RELEASE.json missing / sha != %s"
                         % (code, want))
    d = json.loads(p.read_text(encoding="ascii"))
    row = d.get("row") if isinstance(d, dict) else None
    try:
        cs = first_cell_ok(code)
    except ModelStop as exc:
        raise SystemExit("REFUSE judge release: %s" % exc)
    bad = []
    for label, got, exp in (("task", d.get("task"), TASK), ("model", d.get("model"), code),
                            ("cond", d.get("cond"), CELLS[0]["cond"]), ("cert", d.get("cert_sha256"), cs),
                            ("judge", d.get("judge_sha256"), JUDGE_SHA)):
        if got != exp:
            bad.append("%s %r != %r" % (label, got, exp))
    csv_sha = d.get("judge_cells_csv_sha256")
    if not isinstance(csv_sha, str) or len(csv_sha) != 64:
        bad.append("judge_cells_csv_sha256 missing")
    missing = list(JUDGE_FIELDS) if not isinstance(row, dict) else \
        [k for k in JUDGE_FIELDS if k not in row or (row[k] in (None, "") and k != "why")]
    if missing:
        bad.append("verdict row misses fields %s" % missing)
    else:
        ints = [row[k] for k in ("n", "n_na", "success") + JUDGE_CLS]
        if row["valid"] is not True or row["why"] != "" or (row["model"], row["task"], row["cond"], row["cert_sha256"]) \
                != (code, TASK, CELLS[0]["cond"], cs) or any(isinstance(x, bool) or not isinstance(x, int) or x < 0
                                                             for x in ints) or row["n"] < 1 or \
                sum(row[k] for k in JUDGE_CLS) != row["n"] or row["success"] != row["on_time"] + row["late"]:
            bad.append("verdict row not a complete valid verdict of this cell: %s" % json.dumps(row)[:400])
    if bad:
        raise SystemExit("REFUSE judge release: %s" % "; ".join(bad))
    say("JUDGE-RELEASE-OK", TASK, code, CELLS[0]["cond"], cs, "judge", JUDGE_SHA[:12], "release", want)


def parity_gate(code, earlier, parity_arg, run_them):
    """r2 (review items 1, 2): an exam model needs its control replay P's PARITY-OK. P earlier in this same list (the
    first box): the dry run plans without it; the real run checks q_<P>/PARITY-OK.txt now (P ran before in this run).
    Otherwise --parity P=<sha> and ../PARITY-OK_<P>.txt (or this box's own q_<P>/PARITY-OK.txt) with that sha."""
    p = MODELS[code].get("after_parity")
    if not p:
        return
    if p in earlier:
        if not run_them:
            say("PARITY-PENDING", code, "control replay %s runs earlier in this same list" % p)
            return
        if not parity_ok(p):
            raise ModelStop("the control replay %s ran earlier in this run but has no valid PARITY-OK.txt" % p)
        return
    if parity_arg.get(p) is None:
        raise ModelStop("REFUSE %s: --parity %s=<sha256 of PARITY-OK_%s.txt> is required (the replay is not in this list)"
                        % (code, p, p))
    if not relayed_parity_ok(p, parity_arg[p]):
        raise ModelStop("REFUSE %s: PARITY-OK of %s missing, sha != %s, or not valid" % (code, p, parity_arg[p]))
    say("PARITY-OK-CHECKED", code, p, parity_arg[p])


def mark(out, name, bad, cert):
    """r2 (review item 5): one marker per finished cell, never overwritten; FINISHED counts ACCEPTED markers."""
    kind = "REJECTED" if bad else "ACCEPTED"
    cs = sha(cert) if cert.is_file() else "no-certificate"
    with open(out / "certs" / ("%s.%s.txt" % (name, kind)), "x", encoding="ascii", errors="replace") as f:
        f.write("%s %s %s %s\n%s\n" % (utc(), kind, name, cs, "\n".join(bad)))


def do_cells(code, want, run_them, earlier=(), parity_arg=None):
    precheck_model(code)
    after_first = TASK in NO_PARITY_TASKS and (out_dir(code) / "FIRST-CELL.txt").exists()     # v2.1
    ledger_ok(code, want, after_first)
    m = MODELS[code]
    parity_gate(code, list(earlier), parity_arg or {}, run_them)
    cells = cells_of(code)
    for c in cells:
        dry(code, "hz_%s_%s" % (code, c["cond"]), c)
    say("CELLS-PLANNED", code, len(cells))
    if not run_them:
        return
    out = out_dir(code)
    for c in cells[1:] if after_first else cells:     # v2.1: the first cell already ran (--first-cell)
        name, t0 = "hz_%s_%s" % (code, c["cond"]), time.monotonic()
        rc = launch(code, name, c, out / "certs" / (name + ".log"))
        try:
            bad = check(code, out / "certs" / (name + ".json"), c, want) if rc == 0 else ["rc %s" % rc]
            if m["role"] == "parity" and not bad:     # r3 (re-check): compare with the control BEFORE the marker
                bad = parity_cell(code, c["cond"], out / "certs" / (name + ".json"))
        except MISSING_EXC as exc:
            mark(out, name, ["missing field: %s %s" % (type(exc).__name__, str(exc)[:300])], out / "certs" / (name + ".json"))
            stop("MISSING-FIELD in the certificate of %s: %s %s" % (name, type(exc).__name__, str(exc)[:300]))
        except Exception as exc:  # noqa: BLE001
            bad = ["check raised %s: %s" % (type(exc).__name__, str(exc)[:300])]
        mark(out, name, bad, out / "certs" / (name + ".json"))
        say("FAIL" if bad else "DONE", name, "wall_s %.0f" % (time.monotonic() - t0), " | ".join(bad)[:900])
        if m["role"] == "parity" and bad:
            stop("PARITY-MISMATCH %s %s: the replay cell was not accepted: %s" % (code, c["cond"], " | ".join(bad)[:600]))
        if bad and c["cond"] == "calm":
            (out / "FINISHED.txt").write_text("%s MODEL-STOP calm cell failed\n" % utc(), encoding="ascii")
            raise ModelStop("calm cell failed")
    if m["role"] == "parity":
        line = " ".join(["PARITY-OK", code] + [x for c in PARITY_CONDS for x in
                                               (c, sha(out / "certs" / ("hz_%s_%s.json" % (code, c))))])
        with open(out / "PARITY-OK.txt", "x", encoding="ascii") as f:
            f.write("%s %s\n" % (utc(), line))
        say(line)
    acc = sum((out / "certs" / ("hz_%s_%s.ACCEPTED.txt" % (code, c["cond"]))).is_file() for c in cells)
    rej = sum((out / "certs" / ("hz_%s_%s.REJECTED.txt" % (code, c["cond"]))).is_file() for c in cells)
    (out / "FINISHED.txt").write_text("%s ok %d of %d (ACCEPTED %d, REJECTED %d)\n" % (utc(), acc, len(cells), acc, rej),
                                      encoding="ascii")
    say("FINISHED", code, "ok %d of %d" % (acc, len(cells)), "ACCEPTED %d REJECTED %d" % (acc, rej))


def deadman_seconds(codes):
    """r2 (review item 6): this box's run, worst case: every gate and every cell up to the cap, plus the margin."""
    n = sum(1 + len(cells_of(c)) for c in codes)
    return n, n * TIMEOUT_S + DEADMAN_MARGIN_S


def parse_parity():
    """--parity P=sha (may be given more than once)."""
    out = {}
    for i, a in enumerate(sys.argv):
        if a == "--parity":
            if i + 1 >= len(sys.argv):
                raise SystemExit("REFUSE --parity needs P=sha")
            p, _, s = sys.argv[i + 1].partition("=")
            if MODELS.get(p, {}).get("role") != "parity" or len(s) != 64 or p in out:
                raise SystemExit("REFUSE --parity %r" % sys.argv[i + 1])
            out[p] = s
    return out


def parse_judge_release():
    """v2.1: --judge-release R=sha (at most once; scatter / reach only). None when not given."""
    idx = [i for i, a in enumerate(sys.argv) if a == "--judge-release"]
    if not idx:
        return None
    if len(idx) > 1 or TASK not in NO_PARITY_TASKS or idx[0] + 1 >= len(sys.argv):
        raise SystemExit("REFUSE --judge-release (once, R=sha, %s only)" % ", ".join(NO_PARITY_TASKS))
    r, _, s = sys.argv[idx[0] + 1].partition("=")
    if r not in MODELS or len(s) != 64:
        raise SystemExit("REFUSE --judge-release %r" % sys.argv[idx[0] + 1])
    return r, s


def main():
    modes = ("--dry-run", "--gates", "--cells-dry", "--cells", "--deadman-hours", "--first-cell")
    if len(sys.argv) < 3 or sys.argv[1] not in modes:
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    if LOCAL and not WIN:                             # r3 (re-check A): --local is the Windows home-PC mode only
        raise SystemExit("REFUSE --local is allowed only on Windows (os.name %s)" % os.name)
    if mode == "--deadman-hours":
        codes = [c for c, _ in parse_codes(sys.argv[2], False)]
        n, s = deadman_seconds(codes)
        h = -(-s // 3600)
        print("DEADMAN-HOURS %d seconds %d runs %d cap_s %d margin_s %d models %s"
              % (h, s, n, TIMEOUT_S, DEADMAN_MARGIN_S, ",".join(codes)), flush=True)
        return 0
    parity_arg = parse_parity()
    rel = parse_judge_release()                       # v2.1
    if mode == "--first-cell" and TASK not in NO_PARITY_TASKS:
        raise SystemExit("REFUSE --first-cell is for %s only" % ", ".join(NO_PARITY_TASKS))
    precheck_common()
    codes = parse_codes(sys.argv[2], mode in ("--cells-dry", "--cells", "--first-cell"))
    if TASK in NO_PARITY_TASKS and (mode == "--cells" or rel is not None):     # v2.1: before the lock, before any cell
        judge_release_ok(rel)
    if mode == "--dry-run":
        for code, _ in codes:
            try:
                precheck_model(code)
                if not out_dir(code).exists():
                    dry(code, "gate_" + code, CALM, gate=True)
            except ModelStop as exc:
                raise SystemExit(str(exc))
            except MISSING_EXC as exc:
                stop("MISSING-FIELD in the dry run of %s: %s %s" % (code, type(exc).__name__, str(exc)[:300]))
        say("PRECHECK-OK", TASK, ",".join(c for c, _ in codes))
        return 0
    try:
        fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("REFUSE lock %s exists (another run, or a stale lock: look before removing)" % LOCK)
    os.write(fd, ("%d %s\n" % (os.getpid(), utc())).encode())
    os.close(fd)
    finished, stopped = [], []
    try:
        for i, (code, s) in enumerate(codes):
            try:
                if mode == "--gates":
                    do_gate(code)
                elif mode == "--first-cell":          # v2.1
                    do_first_cell(code, s)
                else:
                    do_cells(code, s, mode == "--cells", [c for c, _ in codes[:i]], parity_arg)
                finished.append(code)
            except ModelStop as exc:
                say("MODEL-STOP", code, str(exc)[:900])
                stopped.append(code)
            except MISSING_EXC as exc:       # r2 (review item 10): a missing field is a STOP
                stop("MISSING-FIELD while running %s: %s %s" % (code, type(exc).__name__, str(exc)[:300]))
    finally:
        if CLEANUP_FAILED:                            # a child may still run: keep the live lock, no new run overlaps
            say("LOCK-KEPT", LOCK, "process tree of", CLEANUP_FAILED, "not confirmed ended")
        else:
            os.replace(str(LOCK), str(unused("run_hzexam_m2.lock.released_%d" % os.getpid())))
    say("ALL-FINISHED", mode, "finished", finished, "stopped", stopped)
    return 4 if stopped else 0


if __name__ == "__main__":
    try:
        rc = main()
    except MISSING_EXC as exc:              # r2 (review item 10): a missing field anywhere is a STOP
        stop("MISSING-FIELD: %s %s" % (type(exc).__name__, str(exc)[:300]))
    sys.exit(rc)
