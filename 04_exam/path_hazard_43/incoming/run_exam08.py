"""RUN20261218-08 stage 1: formal exam of ONE policy (task 11 path_hazard or moving_basin v2, BlueBoat, seeds 43 / 44).
= RUN20261217-06 / 07 run_t11exam.py (final pack fcbaa772 / 1897ddff) with these changes only:
  - the exam tree and the training tree are shared folders named in models.json "trees" (tree ids still pinned and checked);
  - the signature is the one file models.json "signed" (one signature for the whole sheet);
  - stage 1 runs NO hazard cell: the hazard cells (path_hazard dyn D3, D4 + appearing D1..D4; moving_basin appearing D1..D4)
    run in stage 2 on the clock-twin trees (clk_rollout8.py, as RUN20261218-07);
  - moving_basin: dynamic D1..D4 are plain cells (RUN20261217-07-ADD1: no calm twin, no sa key), so stage 1 = 47 + 4 cells;
  - models.json "calm_only": recheck, gate, ledger, then the calm cell only (moving_basin seed 44, optional);
  - hazard cells stay defined (cells(stage=2)) so stage 2 uses this module's own command / dry / check unchanged.
ADD1 (RUN20261218-08-ADD1): limit from models.json (7200 s on the 5070); a cell whose process ended by itself between the
  limit and taskkill is a timeout of that cell only (no queue stop); --resume (needs SIGNED_ADD1.txt): keeps a finished
  recheck (recomputed) and the ledger, skips cells with a verdict, judges a certificate left without a verdict if it was
  written within the old 1800 s limit, else moves that cell's files to certs/void_<cond>_<stamp>/ and runs it again.
The 06 text follows. Order, one cell at a time:
  1. recheck (v2): the chosen checkpoint on selection-02 (seed 11002, calm, 64 episodes), once with the TRAINING tree and once
     with THIS exam tree, on this machine; every episode must match between the two (outcome, success; time 1 ms; clearance,
     path length 1 mm). The training run's own selection certificate is compared too, for the report only (it may come from
     another machine / OS). The exam tree is the training tree plus the 11001 pin in the task's pool manifest (owner 12-17, A);
  2. gate: selection-gate-01 (seed 11001), 128 episodes, then the admission ledger (a11_gate_ledger.py);
  3. cells on final-01 (seed 41041), 64 episodes each: calm first (writes the calm twin), the other 46 cells of the 48-cell
     table (calm_t3 dropped: path_hazard has tier 2 only), then dynamic D3, D4 and appearing D1..D4 (placed on the calm twin).
No early stop inside a cell; a failed cell other than calm is logged and the queue goes on. No retry. Never overwrites.
usage: python -B run_t11exam.py --dry-run | --run"""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DOC = json.loads((HERE / "models.json").read_text(encoding="ascii"))
SHEET = DOC["sheet"]
T = DOC["task"]
M = DOC["model"]
CODE = M["code"]
PY = r"C:\usvb\env\Scripts\python.exe"
WARP = r"C:\usvb\env\Lib\site-packages\isaacsim\extscache\omni.warp.core-1.8.2+wx64"
TAG = DOC["tag"]
CFG = {"num_envs": 64, "episodes": 64, "seed": {"eval_seed": 41041, "seed_namespace": "final_test", "seed_block": "final-01",
       "run_purpose": "final_test"}, "env": {"USVBENCH_REFEREE": "vnext", "USVB_TRACE": "1"}}
SUB_S = 900
TREE = Path(DOC["trees"]["exam"])
TREE_TRAIN = Path(DOC["trees"]["train"])
SIGNED = Path(DOC["signed"])
RUN = BASE / "runs" / M["run"]
POOLS = HERE / "pools"
OUT = BASE / ("q_" + CODE)
LIMIT = int(T["limit_s"])


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(*a):
    t = utc() + " " + " ".join(map(str, a))
    print(t, flush=True)
    with open(BASE / "progress.txt", "a", encoding="ascii", errors="replace") as f:
        f.write(t + "\n")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cells(stage=1):
    """stage 1: the cells this program runs; stage 2: the hazard cells (run by clk_rollout8 on the clock-twin tree)."""
    c = []
    for x in json.loads((HERE / "cells_t11.json").read_text(encoding="ascii")):
        c.append((x["cond"], list(x["tokens"]), "calm" if x["cond"] == "calm" else "plain"))
    h = [("app_D%d" % k, ["appearing=D%d" % k], "hazard") for k in (1, 2, 3, 4)]
    if T["name"] == "moving_basin":     # ADD1: dynamic = plain, D1..D4
        c += [("dyn_D%d" % k, ["dynamic=D%d" % k], "plain") for k in (1, 2, 3, 4)]
    else:
        h = [("dyn_D%d" % k, ["dynamic=D%d" % k], "hazard") for k in (3, 4)] + h
    assert c[0][0] == "calm" and len({x[0] for x in c + h}) == len(c + h) == DOC["n_cells"], len(c + h)
    if stage == 2:
        return [] if DOC.get("calm_only") else h
    return c[:1] if DOC.get("calm_only") else c


def cert(cond):
    return OUT / "certs" / ("t11_%s_%s.json" % (CODE, cond))


def twin():
    return OUT / "certs" / ("t11_%s_calm.calm_twin.json" % CODE)


def env():
    e = {k: v for k, v in os.environ.items() if not k.upper().startswith(("USVBENCH_", "USVB_"))}
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        e[k] = "3"
    e.update(T["env"], OMNI_KIT_ACCEPT_EULA="YES", PYTHONDONTWRITEBYTECODE="1", USVB_TRACE="1", PYTHONPATH=WARP,
             USVBENCH_D7_POOL_DIR=str(POOLS))
    return e


def command(cond, tokens, role, kind="cell"):
    if kind == "recheck":   # run_cell refuses selection-02: the training run's own grid command (newmix eval_command)
        tr = TREE if cond == "exam" else TREE_TRAIN
        return [PY, "-X", "usvbexec=" + TAG, "-X", "usvbcell=%s_recheck_%s" % (CODE, cond), "-B", str(tr / "scripts" / "a11_eval_launch.py")] + \
            T["flags"] + ["--a11-training-run", str(RUN), "--a11-script", str(tr / "scripts" / "eval_v6_frozen.py"),
                          "--task", "journal:" + T["name"], "--vessel", "blueboat", "--num_envs", "64", "--episodes", "64", "--level", "0",
                          "--eval-seed", "11002", "--seed-namespace", "selection", "--seed-block", "selection-02", "--run-purpose",
                          "selection", "--device", "cuda:0", "--headless", "--checkpoint", str(RUN / M["checkpoint"]),
                          "--out", str(OUT / "recheck" / ("recheck_11002_%s.json" % cond))] + sum((["--allow-env", k] for k in sorted(T["env"])), [])
    cmd =[PY, "-X", "usvbexec=" + TAG, "-X", "usvbcell=%s_%s" % (CODE, cond), "-B", str(HERE / "run_cell_a11.py"), "--tree", str(TREE),
           "--a11-training-run", str(RUN)] + T["flags"] + [
           "--task", "journal:" + T["name"], "--vessel", "blueboat", "--controller", "ppo", "--training-seed", str(M["seed"]),
           "--checkpoint", str(RUN / M["checkpoint"]), "--level", "0", "--num-envs", "64", "--device", "cuda:0"]
    if kind == "gate":
        cmd += ["--seed-namespace", "selection", "--eval-seed-block", "selection-gate-01", "--run-purpose", "selection",
                "--episodes", "128", "--out", str(OUT / "gate" / "gate.json")]
    elif kind == "recheck":
        cmd += ["--seed-namespace", "selection", "--eval-seed-block", "selection-02", "--run-purpose", "selection",
                "--episodes", "64", "--out", str(OUT / "recheck" / "recheck_11002.json")]
    else:
        cmd += ["--seed-namespace", "final_test", "--eval-seed-block", "final-01", "--run-purpose", "final_test",
                "--gate-ledger", str(OUT / "gate_ledger.json"), "--episodes", "64", "--out", str(cert(cond))]
        if role == "hazard":
            cmd += ["--calm-twin", str(twin())]
    if tokens:
        cmd += ["--suite"] + tokens
    for k in sorted(T["env"]):
        cmd += ["--allow-env", k]
    return cmd


def dry(cond, tokens, role, kind="cell"):
    if kind == "recheck":   # as newmix checks its launcher: a11_eval_launch.prepare on the arguments after the script
        tr = TREE if cond == "exam" else TREE_TRAIN
        r = subprocess.run([PY, "-B", "-c", "import sys,json;sys.path.insert(0,sys.argv[1]);import a11_eval_launch as L;"
                            "L.prepare(json.loads(sys.argv[2]));print('ok')", str(tr / "scripts"),
                            json.dumps(command(cond, tokens, role, kind)[7:])], capture_output=True, text=True, env=env(),
                           timeout=SUB_S, cwd=str(OUT / "cwd"))
        return None if r.returncode == 0 and r.stdout.strip().endswith("ok") else "REFUSE recheck launcher: %s" % (r.stdout + r.stderr)[-700:]
    r =subprocess.run(command(cond, tokens, role, kind) + ["--dry-run"], capture_output=True, text=True, env=env(), timeout=SUB_S)
    if r.returncode:
        return "REFUSE %s: %s" % (cond, r.stderr[-700:])
    got = json.loads(r.stdout)["command"]
    if tokens and got[got.index("--suite") + 1:][:len(tokens)] != tokens:
        return "REFUSE suite %s" % cond
    if (role == "hazard") != ("--calm-twin" in got):
        return "REFUSE calm twin %s" % cond
    return None


def check(cond, tokens, role):
    """[reasons] a finished cell is not accepted (D01's acceptance, then this exam's own pins)."""
    p = [str(TREE / "scripts" / "rental_lx"), str(TREE / "scripts")]
    sys.path[:0] = p
    try:
        import a11_eval_policy_io as A
        import queue_lx as Q
        f = cert(cond)
        doc = json.loads(f.read_text(encoding="utf-8"))
        h = doc["header"]
        cell = {"name": f.stem, "task": T["name"], "vessel": "blueboat", "controller": "ppo", "role": role,
                "variant": None, "tokens": tokens, "env": {}}
        if role == "hazard":
            cell["calm_twin"] = str(twin())
        bad = list(Q.cert_acceptance(doc, cell, CFG, 41041)) + list(Q.trace_index_errors(Q.trace_index_of(f), CFG))
        if role == "calm" and not twin().is_file():
            bad.append("no calm twin")
        for label, got, exp in (("tree", h["code"].get("code_tree_sha256"), T["tree_id"]),
                                ("checkpoint", h["checkpoint"]["sha256"], M["checkpoint_sha256"]),
                                ("sci", h["scientific_environment"], T["env"]),
                                ("tokens", h["suite_presets"]["journal_conditions"]["tokens"], tokens),
                                ("kext table", sorted({str((r.get("referee_vnext") or {}).get("kext_table_sha256")) for r in doc["records"]}),
                                 [T["kext_sha256"]])):
            if got != exp:
                bad.append("%s %r != %r" % (label, got, exp))
        try:
            A.check_certificate(doc, f, A.expected_for_run(RUN, json.loads((RUN / "training_record.json").read_text(encoding="utf-8"))),
                                M["checkpoint_sha256"])
        except A.A11EvalError as exc:
            bad.append("A11 %s" % exc)
        return bad
    finally:
        for x in p:
            sys.path.remove(x)


def recheck_problems(new, ref):
    """the recheck certificate against the training run's own p090 certificate, episode by episode."""
    key = lambda d: {(r["env"], r["ep"]): r for r in d["records"]}
    a, b = key(new), key(ref)
    bad = [] if a.keys() == b.keys() else ["episode keys differ: %d vs %d" % (len(a), len(b))]
    for k in sorted(a.keys() & b.keys()):
        x, y = a[k], b[k]
        for f, tol in (("outcome", None), ("success", None), ("episode_elapsed_s", 1e-3), ("min_clearance_m", 1e-3),
                       ("path_length_m", 1e-3)):
            u, v = x.get(f), y.get(f)
            if tol is None or u is None or v is None:
                same = u == v
            else:
                same = abs(float(u) - float(v)) <= tol + 1e-9
            if not same:
                bad.append("%s %s: %r vs %r" % (k, f, u, v))
    return bad


def precheck():
    r = subprocess.run([PY, "-B", "-I", "-c", "import sys,pathlib;sys.path.insert(0,sys.argv[1]+'/scripts');"
                        "import code_tree;print(code_tree.manifest_from_tree(pathlib.Path(sys.argv[1]))[2])", str(TREE)],
                       capture_output=True, text=True, timeout=SUB_S)
    if r.stdout.strip() != T["tree_id"]:
        raise SystemExit("REFUSE tree %s %s" % (r.stdout.strip()[:16], r.stderr[-300:]))
    r = subprocess.run([PY, "-B", "-I", "-c", "import sys,pathlib;sys.path.insert(0,sys.argv[1]+'/scripts');"
                        "import code_tree;print(code_tree.manifest_from_tree(pathlib.Path(sys.argv[1]))[2])", str(TREE_TRAIN)],
                       capture_output=True, text=True, timeout=SUB_S)
    if r.stdout.strip() != T["training_tree_id"]:
        raise SystemExit("REFUSE training tree %s %s" % (r.stdout.strip()[:16], r.stderr[-300:]))
    for k, v in T["pool_sha"].items():
        if sha(POOLS / k) != v:
            raise SystemExit("REFUSE pool %s" % k)
    if sha(RUN / M["checkpoint"]) != M["checkpoint_sha256"] or sha(RUN / "training_record.json") != M["training_record_sha256"] \
            or sha(HERE / M["ref_cert"]) != M["ref_cert_sha256"]:
        raise SystemExit("REFUSE checkpoint / training record / reference certificate")
    for d in ("certs", "cwd", "gate", "recheck"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    bad = [x for x in [dry("train", [], "calm", "recheck"), dry("exam", [], "calm", "recheck"), dry("gate", [], "calm", "gate")] if x]
    r = subprocess.run([PY, "-B", str(HERE / "a11_gate_ledger.py"), "--help"], capture_output=True, text=True, timeout=SUB_S)
    if r.returncode != 0:                               # 12-17: the ledger step must load (it stopped try 3)
        raise SystemExit("REFUSE ledger does not load: %s" % r.stderr[-300:])
    for s in DOC["recheck_seed_files"]:                 # the 11002 pool files the recheck reads must be in the pack
        if not (POOLS / s).is_file():
            raise SystemExit("REFUSE recheck pool %s missing" % s)
    for x in bad:
        say(x)
    if bad:
        raise SystemExit("REFUSE %d dry runs" % len(bad))
    say("PRECHECK-OK tree", T["tree_id"][:12], "pools", len(T["pool_sha"]), "cells", len(cells()))


def launch(cond, tokens, role, log, limit, kind="cell"):
    with open(log, "x", encoding="utf-8") as f:
        p = subprocess.Popen(command(cond, tokens, role, kind), stdout=f, stderr=subprocess.STDOUT, env=env(),
                             cwd=str(OUT / "cwd"), stdin=subprocess.DEVNULL, creationflags=0x08000000)
        say("START", cond, p.pid)
        try:
            return p.wait(limit)
        except subprocess.TimeoutExpired:
            k = subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            try:
                p.wait(120)
            except subprocess.TimeoutExpired:
                raise SystemExit("EXAM-STOP process tree of %s could not be ended" % cond)
            if k.returncode and p.poll() is None:
                raise SystemExit("EXAM-STOP taskkill of %s failed" % cond)
            if k.returncode:                            # ADD1: it ended by itself between the time limit and taskkill
                say("TIMEOUT-RACE", cond, "ended by itself after the limit; counted as a timeout of this cell only")
            return "timeout"


def counts(f):
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    r = d["records"]
    return "episodes %d success %d crash %d" % (len(r), sum(bool(x.get("success")) for x in r),
                                                 sum(x.get("outcome") == "collision" for x in r))


ADD1 = "RUN20261218-08-ADD1"
OLD_LIMIT = 1800                                        # the limit of the first start (sheet 08)


def resumable_cell(cond, tok, role):
    """ADD1 resume: True = this cell already has a verdict (skip). A cell left without a verdict: if its certificate was
    written within the old limit, it is judged by the exam's own check (controller 12-18); accepted -> ACCEPTED; otherwise
    all its files are moved (renamed, never deleted) to certs/void_<stamp>/ and the cell is run again."""
    f = cert(cond)
    if f.with_suffix(".ACCEPTED").exists() or f.with_suffix(".REJECTED").exists():
        return True
    left = [p for p in (OUT / "certs").iterdir() if p.name.startswith(f.stem + ".") or p.name == f.stem]
    if not left:
        return False
    cj = Path(str(f) + ".a11_cell.json")
    if f.is_file() and cj.is_file() and f.stat().st_mtime - cj.stat().st_mtime <= OLD_LIMIT:
        try:
            bad = check(cond, tok, role)
        except Exception as exc:  # noqa: BLE001
            bad = ["check raised %s: %s" % (type(exc).__name__, str(exc)[:300])]
        if not bad:
            f.with_suffix(".ACCEPTED").write_text("accepted on resume (%s): certificate written %.0f s after the cell "
                                                  "started, within the old limit %d s\n" % (ADD1, f.stat().st_mtime
                                                                                             - cj.stat().st_mtime, OLD_LIMIT),
                                                  encoding="utf-8")
            say("RESUME-JUDGED", cond, "accepted", counts(f))
            return True
        say("RESUME-JUDGED", cond, "not accepted, run again:", " | ".join(bad)[:600])
    v = OUT / "certs" / ("void_%s_%s" % (cond, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())))
    v.mkdir()
    for p in left:
        os.replace(str(p), str(v / p.name))
    say("RESUME-VOIDED", cond, len(left), "files moved to", v.name)
    return False


def main():
    if sys.argv[1:] not in (["--dry-run"], ["--run"], ["--resume"]):
        raise SystemExit(__doc__)
    run = sys.argv[1] in ("--run", "--resume")
    resume = sys.argv[1] == "--resume"
    if run and not (SIGNED.is_file() and SIGNED.read_text(encoding="ascii").startswith(SHEET + " SIGNED")):
        raise SystemExit("REFUSE not signed")
    sa = SIGNED.parent / "SIGNED_ADD1.txt"
    if resume and not (sa.is_file() and sa.read_text(encoding="ascii").startswith(ADD1 + " SIGNED")):
        raise SystemExit("REFUSE ADD1 not signed")
    precheck()
    if not run:
        say("DRY-OK")
        return
    try:
        os.close(os.open(str(BASE / "exam.lock"), os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        if not resume:
            raise SystemExit("REFUSE exam.lock exists: started before")
        say("RESUME", ADD1, "limit_s", LIMIT)
    rf = {w: OUT / "recheck" / ("recheck_11002_%s.json" % w) for w in ("train", "exam")}
    if resume and all(f.is_file() for f in rf.values()) and (OUT / "recheck" / "RECHECK.txt").is_file():
        got = {w: json.loads(f.read_text(encoding="utf-8")) for w, f in rf.items()}
        if recheck_problems(got["exam"], got["train"]):
            say("EXAM-STOP resume: the kept recheck has differences")
            sys.exit(3)
        say("RESUME recheck kept: exam tree = training tree (recomputed)")
        if (OUT / "gate_ledger.json").is_file():
            say("RESUME gate kept: ledger sha256", sha(OUT / "gate_ledger.json"))
            return cells_part(resume)
        say("EXAM-STOP resume: recheck kept but no ledger; look at the gate first")
        sys.exit(3)
    elif resume and any(f.exists() for f in rf.values()):
        say("EXAM-STOP resume: recheck half done; look at it first")
        sys.exit(3)
    # 1. recheck on 11002: training tree, then exam tree, same machine; they must agree episode by episode
    got = {}
    for which in ("train", "exam"):
        rc = launch(which, [], "calm", OUT / "recheck" / ("recheck_%s.log" % which), LIMIT, kind="recheck")
        f = OUT / "recheck" / ("recheck_11002_%s.json" % which)
        if rc != 0 or not f.is_file():
            say("EXAM-STOP recheck %s rc %s" % (which, rc))
            sys.exit(3)
        got[which] = json.loads(f.read_text(encoding="utf-8"))
        say("RECHECK-RUN", which, counts(f))
    bad = recheck_problems(got["exam"], got["train"])
    ref = recheck_problems(got["exam"], json.loads((HERE / M["ref_cert"]).read_text(encoding="utf-8")))
    (OUT / "recheck" / "RECHECK.txt").write_text("exam vs training tree: %d differences\n%s\n\nexam vs the training run's own certificate "
                                                "(report only): %d differences\n%s\n" % (len(bad), "\n".join(bad[:200]), len(ref),
                                                                                         "\n".join(ref[:200])), encoding="utf-8")
    say("RECHECK-REF (report only) %d differences vs the training run's own certificate" % len(ref))
    if bad:
        say("EXAM-STOP recheck: exam tree vs training tree %d differences, first %s" % (len(bad), bad[0]))
        sys.exit(3)
    say("RECHECK-OK 11002 exam tree = training tree on this machine")
    # 2. gate + ledger
    g = OUT / "gate" / "gate.json"
    rc = launch("gate", [], "calm", OUT / "gate" / "gate.log", 2 * LIMIT, kind="gate")
    if rc != 0:
        say("EXAM-STOP gate rc %s" % rc)
        sys.exit(3)
    r = subprocess.run([PY, "-B", str(HERE / "a11_gate_ledger.py"), "build", "--tree", str(TREE), "--gate-certificate", str(g),
                        "--training-run", str(RUN), "--task", "journal:" + T["name"], "--vessel", "blueboat", "--training-seed",
                        str(M["seed"]), "--expect-checkpoint-sha256", M["checkpoint_sha256"], "--out", str(OUT / "gate_ledger.json")],
                       capture_output=True, text=True, env=env(), timeout=SUB_S)
    say("LEDGER", r.returncode, (r.stdout + r.stderr).strip()[-300:].replace("\n", " | "))
    if r.returncode or not (OUT / "gate_ledger.json").is_file():
        say("EXAM-STOP ledger rc %s (gate %s)" % (r.returncode, counts(g)))
        sys.exit(3)
    say("GATE-OK", counts(g))
    return cells_part(resume)


def cells_part(resume):
    bad = [x for x in (dry(c, t, ro) for c, t, ro in cells()) if x]
    if bad:
        say("EXAM-STOP cells dry: %s" % bad[0][:600])
        sys.exit(3)
    # 3. cells
    n = ok = 0
    for cond, tok, role in cells():
        f = cert(cond)
        if resume and resumable_cell(cond, tok, role):
            n, ok = n + 1, ok + f.with_suffix(".ACCEPTED").exists()
            if cond == "calm" and not f.with_suffix(".ACCEPTED").exists():
                say("EXAM-STOP calm cell not accepted")
                sys.exit(3)
            continue
        t0 = time.time()
        rc = launch(cond, tok, role, f.with_suffix(".log"), LIMIT)
        try:
            bad = check(cond, tok, role) if rc == 0 else ["rc %s" % rc]
        except Exception as exc:  # noqa: BLE001
            bad = ["check raised %s: %s" % (type(exc).__name__, str(exc)[:300])]
        n, ok = n + 1, ok + (not bad)
        f.with_suffix(".REJECTED" if bad else ".ACCEPTED").write_text(" | ".join(bad) + "\n", encoding="utf-8")
        say("FAIL" if bad else "DONE", cond, "wall_s %.0f" % (time.time() - t0), counts(f) if f.is_file() else "", " | ".join(bad)[:900])
        if bad and cond == "calm":
            say("EXAM-STOP calm cell not accepted")
            sys.exit(3)
    say("EXAM-FINISHED ok %d of %d" % (ok, n))


if __name__ == "__main__":
    main()
