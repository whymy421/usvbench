"""RUN20261211-16 (forced_crossing, 48 cells) / RUN20261211-17 (iceberg, 46 cells): the D2-mixture PPO models
FC42M2 / FC43M2 / FC44M2 and IB42M2 / IB43M2 / IB44M2 on the RUN20261209-09 cell tables, 64 episodes each, final_test /
final-01 (41041), on the rental 4090s (Linux). Copy of run_pfexam_m2.py (RUN20261211-02, sha a2185d4d...) with only:
  * the task comes from models.json (one task per models.json; its sha is pinned per task below); the code tree is the
    training tree of that task's M2 models (forced_crossing 35cb8cb = 0f25888f..., iceberg b77fd13 = 3fe051fc...),
    both already hold 463a64f's 11001 pool registration byte for byte; cell tables, pools, gate task id per task;
  * run_hzexam.py's task parts: observation flags --a11-obs-speed-norm vessel_top, no --a11-obs-line, no line rule;
    environment SCI0 + the cell's own env (calm_t3: USVBENCH_GEOMETRY_TIER=3), acceptance checks that env;
  * the control replay (总管 12-11): a model of role "parity" (a RUN20261209-09 control on its examined checkpoint) runs
    its gate and then only the cells calm and cur_D4; each finished cell is compared episode by episode with the
    control's RUN20261209-09 certificate (parity_ref_<M>.json, sha pinned in models.json): success_vnext, on_time,
    termination_reason identical; every scenario_hashes axis identical, except spawn_pose on the listed envs only (the
    12-10 Windows / Linux heading last-bit release); the referee's direct / standard / extreme / frozen-deadline times
    equal within 1e-9 relative; actual_time_s is reported, not judged. ANY difference = STOP of the whole run (exit 3),
    no further model runs. Both cells equal -> q_<M>/PARITY-OK.txt. A model with "after_parity": P starts its cells
    only if q_<P>/PARITY-OK.txt is there and names the two certificates as they are on disk.
  * --dry-run / --gates / --cells-dry / --cells take the model list; only the listed models' files are checked (each box
    gets only its own run folders).
Never overwrites, never deletes, never retries. Exclusive lock ../run_hzexam_m2.lock while it runs.
usage: python -B run_hzexam_m2.py --dry-run M,M | --gates M,M | --cells-dry M=sha,M=sha | --cells M=sha,M=sha
       [--local TREE RUNS_DIR]   (packing machine: --dry-run only)"""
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
            "iceberg": "3fe051fce08282261e0daf266c5a5cba053e1cae657ad7096bdc5d66cec521e1"}
MODELS_SHAS = {"forced_crossing": "d77f7b3df88e673fa1fdb7a20f441ecaee5ff2521544e10d2513a5d7821a60d3", "iceberg": "790bed0f958cf9b934435a508d37b8e6b19cc73a4ef02d2cd75f3abef9697dd9"}
GATE_TASKS = {"forced_crossing": "Isaac-USV-HazardCross-BlueBoat-Journal-Direct-v1",
              "iceberg": "Isaac-USV-Iceberg-BlueBoat-Journal-Direct-v1"}
NCELLS = {"forced_crossing": 48, "iceberg": 46}
CELLS_SHAS = {"forced_crossing": "92ea1583b5093017a1322e201f9fd6f3637abdec36289871a97225063c28a91e",
              "iceberg": "1f655aac1a4d69faf3a01270059d5464b714d549e4939e475929126691d99bb3"}
POOL_SHAS = {
    "forced_crossing": {
        "forced_crossing__blueboat_v2__seed11001.json.gz": "576d4a37bc0c41235eaa913754b56f5e6cfc3e5b8d6b0ca30e7542fc8f53b966",
        "forced_crossing__blueboat_v2__seed41041.json.gz": "3e9f148666710a5608ffac41857d370a4eaf13273bdbee444f37c44f206daada",
        "forced_crossing__blueboat_v2__seed41041__tier3.json.gz":
            "d5e4644365ee7fd420cef146f688a9fcd90c824ae6a7191f01ed591bfa1f623a"},
    "iceberg": {
        "iceberg__blueboat_v2__seed11001.json.gz": "bd3369e68b9bc69d6475e03b630d6fbf1dbfd4e129af032b71125d091cb6e6c1",
        "iceberg__blueboat_v2__seed41041.json.gz": "3f9e6abac2db1e0707c368557dda3c2f43dd3d17750b65cbfdf22126ddf8481d"}}
SPAWN_RELEASE = {"forced_crossing": [2, 9, 36], "iceberg": [4, 14, 61]}     # RUN20261209-09 补记 12-10
PARITY_CONDS = ["calm", "cur_D4"]
PARITY_OUTCOME = ("success_vnext", "on_time", "termination_reason")
SCI0 = {"USVBENCH_REFEREE": "vnext", "USVBENCH_SA_RULE": "state_anchored_v4"}
CFG = {"num_envs": 64, "episodes": 64, "seed": {"eval_seed": 41041, "seed_namespace": "final_test",
       "seed_block": "final-01", "run_purpose": "final_test"}, "env": {"USVBENCH_REFEREE": "vnext", "USVB_TRACE": "1"}}
TIMEOUT_S = 3600                                      # 4090: 60-200 s (fc), 150-450 s (iceberg) a cell; as RUN-09
GATE_MIN = 26
DOC = json.loads((HERE / "models.json").read_text(encoding="ascii"))
TASK = DOC["task"]
MODELS = DOC["models"]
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
    e["PYTHONPATH"] = WARP + (os.pathsep + os.environ["USVBEXAM_LOCAL_PYTHONPATH"]
                              if LOCAL and os.environ.get("USVBEXAM_LOCAL_PYTHONPATH") else "")
    return e


CALM = {"cond": "calm", "tokens": [], "env": {}}


def command(code, name, cell, gate=False):
    m, run, ck = model(code)
    out = out_dir(code)
    cmd = [PY, "-X", "usvbexec=" + TAG, "-X", "usvbcell=" + name, "-B", str(HERE / "run_cell_a11.py"),
           "--tree", str(TREE), "--a11-training-run", str(run), "--a11-obs-clock", "on", "--a11-decision-hz", "10",
           "--a11-obs-speed-norm", "vessel_top", "--task", "journal:" + TASK, "--vessel", "blueboat",
           "--controller", "ppo", "--training-seed", str(m["seed"]), "--checkpoint", str(ck), "--level", "0",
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


def dry(code, name, cell, gate=False):
    r = subprocess.run(command(code, name, cell, gate) + ["--dry-run"], capture_output=True, text=True,
                       env=env(sci_of(cell)))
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
    tid = subprocess.run([PY, "-B", "-I", "-c", "import sys,pathlib;sys.path.insert(0,sys.argv[1]+'/scripts');"
                          "import code_tree;print(code_tree.manifest_from_tree(pathlib.Path(sys.argv[1]))[2])", str(TREE)],
                         capture_output=True, text=True, check=True).stdout.strip()
    if tid != TREE_ID:
        raise SystemExit("REFUSE tree id %s" % tid)
    if not LOCAL:
        r = subprocess.run([PY, "-B", "-c", "import sys;sys.path.insert(0,sys.argv[1]);import warp;"
                            "import reference_environment as E;E.require_official_match({'purpose':'final_test',"
                            "'namespace':'final_test'},E.reference_block());print(warp.__file__)",
                            str(TREE / "scripts")], capture_output=True, text=True, env=env(SCI0))
        if r.returncode or not r.stdout.strip().splitlines()[-1].lower().startswith(WARP.lower()):
            raise SystemExit("REFUSE reference environment / warp: %s %s" % (r.stdout[-200:], r.stderr[-600:]))
    for k, v in POOL_SHA.items():
        if sha(POOLS / k) != v:
            raise SystemExit("REFUSE pool %s" % k)
    n = NCELLS[TASK]
    if len(CELLS) != n or CELLS[0]["cond"] != "calm" or len({c["cond"] for c in CELLS}) != n:
        raise SystemExit("REFUSE cells")
    if [c["cond"] for c in CELLS if c["cond"] in PARITY_CONDS] != PARITY_CONDS:
        raise SystemExit("REFUSE parity cells not in the table")
    for code, m in MODELS.items():
        if m["role"] not in ("exam", "parity") or (m["role"] == "parity") != ("parity_ref" in m) or \
                (m.get("after_parity") and MODELS.get(m["after_parity"], {}).get("role") != "parity"):
            raise SystemExit("REFUSE models.json entry %s" % code)


def precheck_model(code):
    m, run, ck = model(code)
    if sha(ck) != m["checkpoint_sha256"] or sha(run / "training_record.json") != m["training_record_sha256"]:
        raise ModelStop("REFUSE checkpoint / training record of %s" % code)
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
               "termination_reason": r.get("termination_reason")}
        out += ["%s %s: %r, control %r" % (k, f, got[f], w[f]) for f in PARITY_OUTCOME if got[f] != w[f]]
        sh = r.get("scenario_hashes") or {}
        if set(sh) != set(w["scenario_hashes"]):
            out.append("%s scenario axes differ: %s" % (k, sorted(set(sh) ^ set(w["scenario_hashes"]))))
        for a, h in sorted(w["scenario_hashes"].items()):
            if sh.get(a) != h and not (a == "spawn_pose" and r.get("env") in release):
                out.append("%s scenario %s differs" % (k, a))
        for f, x in sorted(w["reference_times"].items()):
            y = v.get(f)
            if not isinstance(y, (int, float)) or isinstance(y, bool) or abs(y - x) > 1e-9 * max(1.0, abs(x)):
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
    """after the acceptance check of a parity cell: compare; any difference = STOP of the whole run."""
    m = MODELS[code]
    ref = parity_ref(code)
    doc = json.loads(f.read_text(encoding="utf-8"))
    probs = parity_problems(doc, ref["cells"][cond], m["checkpoint_sha256"], SPAWN_RELEASE[TASK])
    rep = parity_report(doc, ref["cells"][cond], SPAWN_RELEASE[TASK])
    say("PARITY", code, cond, "differences %d" % len(probs), json.dumps(rep))
    if probs:
        (out_dir(code) / ("PARITY-DIFF_%s.txt" % cond)).write_text("\n".join(probs) + "\n", encoding="ascii",
                                                                     errors="replace")
        stop("PARITY-MISMATCH %s %s: %d differences, first: %s" % (code, cond, len(probs), " | ".join(probs[:5])))


def parity_ok(p):
    """True when q_<p>/PARITY-OK.txt is there and the two certificates it names are on disk with those sha256."""
    f = out_dir(p) / "PARITY-OK.txt"
    if not f.is_file():
        return False
    w = f.read_text(encoding="ascii").split()
    want = ["PARITY-OK", p] + [x for c in PARITY_CONDS for x in (c, sha(out_dir(p) / "certs" / ("hz_%s_%s.json" % (p, c))))]
    return w[1:] == want if len(w) == len(want) + 1 else False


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


def ledger_ok(code, want):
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
    if any((out / "certs").iterdir()) or (out / "FINISHED.txt").exists():
        raise ModelStop("certs not empty / FINISHED.txt")


def do_cells(code, want, run_them):
    precheck_model(code)
    ledger_ok(code, want)
    m = MODELS[code]
    if m.get("after_parity") and not parity_ok(m["after_parity"]):
        raise ModelStop("the control replay %s has no valid PARITY-OK.txt" % m["after_parity"])
    cells = cells_of(code)
    for c in cells:
        dry(code, "hz_%s_%s" % (code, c["cond"]), c)
    say("CELLS-PLANNED", code, len(cells))
    if not run_them:
        return
    out, ok = out_dir(code), 0
    for c in cells:
        name, t0 = "hz_%s_%s" % (code, c["cond"]), time.monotonic()
        rc = launch(code, name, c, out / "certs" / (name + ".log"))
        try:
            bad = check(code, out / "certs" / (name + ".json"), c, want) if rc == 0 else ["rc %s" % rc]
        except Exception as exc:  # noqa: BLE001
            bad = ["check raised %s: %s" % (type(exc).__name__, str(exc)[:300])]
        ok += not bad
        say("FAIL" if bad else "DONE", name, "wall_s %.0f" % (time.monotonic() - t0), " | ".join(bad)[:900])
        if m["role"] == "parity":
            if bad:
                stop("PARITY-MISMATCH %s %s: the replay cell was not accepted: %s" % (code, c["cond"], " | ".join(bad)[:600]))
            parity_cell(code, c["cond"], out / "certs" / (name + ".json"))
        if bad and c["cond"] == "calm":
            (out / "FINISHED.txt").write_text("%s MODEL-STOP calm cell failed\n" % utc(), encoding="ascii")
            raise ModelStop("calm cell failed")
    if m["role"] == "parity":
        line = " ".join(["PARITY-OK", code] + [x for c in PARITY_CONDS for x in
                                               (c, sha(out / "certs" / ("hz_%s_%s.json" % (code, c))))])
        with open(out / "PARITY-OK.txt", "x", encoding="ascii") as f:
            f.write("%s %s\n" % (utc(), line))
        say(line)
    (out / "FINISHED.txt").write_text("%s ok %d of %d\n" % (utc(), ok, len(cells)), encoding="ascii")
    say("FINISHED", code, "ok %d of %d" % (ok, len(cells)))


def main():
    modes = ("--dry-run", "--gates", "--cells-dry", "--cells")
    if len(sys.argv) < 3 or sys.argv[1] not in modes or (LOCAL and sys.argv[1] != "--dry-run"):
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    precheck_common()
    codes = parse_codes(sys.argv[2], mode in ("--cells-dry", "--cells"))
    if mode == "--dry-run":
        for code, _ in codes:
            try:
                precheck_model(code)
                if not out_dir(code).exists():
                    dry(code, "gate_" + code, CALM, gate=True)
            except ModelStop as exc:
                raise SystemExit(str(exc))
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
        for code, s in codes:
            try:
                if mode == "--gates":
                    do_gate(code)
                else:
                    do_cells(code, s, mode == "--cells")
                finished.append(code)
            except ModelStop as exc:
                say("MODEL-STOP", code, str(exc)[:900])
                stopped.append(code)
    finally:
        if CLEANUP_FAILED:                            # a child may still run: keep the live lock, no new run overlaps
            say("LOCK-KEPT", LOCK, "process tree of", CLEANUP_FAILED, "not confirmed ended")
        else:
            os.replace(str(LOCK), str(unused("run_hzexam_m2.lock.released_%d" % os.getpid())))
    say("ALL-FINISHED", mode, "finished", finished, "stopped", stopped)
    return 4 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
