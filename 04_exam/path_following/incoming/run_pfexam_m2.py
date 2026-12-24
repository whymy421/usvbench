"""RUN20261211-02: path-following PPO, the three D2-mixture models 42M2 / 43M2 / 44M2 and the two controls 43L2 / 44L2
(each its agent_32000.pt) on the 46 D01 BlueBoat path-following conditions (no dynamic / appearing), 64 episodes each,
final_test / final-01 (41041) - the exam of RUN20261208-03 (42L2), same cells, same commands, same acceptance.
Copy of PACK_PFEXAM_42L2_20261208/upload_4080/run_pfexam.py (sha 24425c22...) with only these changes:
  * several models, read from models.json (sha pinned below); one after another; a model that fails its gate, its
    ledger or its calm cell stops only itself (MODEL-STOP), the next one runs; the last line is ALL-FINISHED, exit 4
    if any model stopped (RUN20261209-09 run_hzexam.py did the same);
  * the tree is the training tree of the M2 models (992ca8a, tree 23e44b09...): it already holds 18fbe93's 11001
    path-following pool registration byte for byte;
  * runs on Linux (rental 4090, /root/autodl-tmp/usvb/env) or Windows (C:\\usvb\\env); on a timeout it ends only its own
    child: Linux = the child's own process group (SIGTERM, 60 s, SIGKILL), Windows = taskkill /T /F as before;
  * two phases, because the rental env has no jsonschema (the ledger tool needs it) and nothing is installed there:
      --gates  M,M     gate of each model (selection-gate-01, 11001, 128 calm, >= 26), certificate kept in q_<M>/gate/
      (the PC builds q_<M>/gate_ledger.json from that certificate with the pack's a11_gate_ledger.py, RUN20261209-09 B)
      --cells  M=sha,M=sha   recomputes each gate from its certificate, checks the ledger (sha given here, one record,
                       its gate certificate sha = this gate.json), then plans all 46 cells, then runs them, calm first
    --dry-run checks everything that needs no GPU; --cells-dry M=sha,... plans the 46 cells of each model and stops.
Never overwrites, never deletes, never retries. Exclusive lock ../run_pfexam_m2.lock while it runs.
usage: python -B run_pfexam_m2.py --dry-run | --gates M,M | --cells-dry M=sha,M=sha | --cells M=sha,M=sha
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
TAG = "pfexamm2"
TREE_ID = "23e44b0964663118ed906d4463104b8d0bf2a08198ea6016d289a20e52d4d85e"
MODELS_SHA = "dca7d5f2519a0fc4136492e57aef48010bf0af8a457091d2df9fb0e8bd3ca4c2"
POOL_SHA = {"d7_pool_path_following_blueboat_v2_seed11001.d7pool.xz":
            "5b0a0b48a45768895f4dfd4fe412db8d2c550eb4879bc6e66fcfca1ebe319993",
            "d7_pool_path_following_blueboat_v2_seed41041.d7pool.xz":
            "270d96d00f983eaf75d776cd27c3c43433dfca3be7ba8576e16d666b311fbd47"}
CELLS_SHA = "862755c6eaedb6192ffb1a6de228eb8ab5e6707b5f256efc5ca554ac31dc86c2"
SCI = {"USVBENCH_PATH_LINE_RULE": "line90_2m", "USVBENCH_REFEREE": "vnext", "USVBENCH_SA_RULE": "state_anchored_v4"}
CFG = {"num_envs": 64, "episodes": 64, "seed": {"eval_seed": 41041, "seed_namespace": "final_test",
       "seed_block": "final-01", "run_purpose": "final_test"}, "env": {"USVBENCH_REFEREE": "vnext", "USVB_TRACE": "1"}}
TIMEOUT_S = 3600                                      # 42L2 on the 4080: 90-160 s a cell; generous, as RUN-09
GATE_MIN = 26
GATE_TASK = "Isaac-USV-PathFollow-BlueBoat-Journal-Direct-v1"
CELLS = json.loads((HERE / "cells46.json").read_text(encoding="ascii"))
MODELS = json.loads((HERE / "models.json").read_text(encoding="ascii"))
LOCK = BASE / "run_pfexam_m2.lock"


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


def env():
    e = {k: v for k, v in os.environ.items() if not k.upper().startswith(("USVBENCH_", "USVB_"))}
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        e[k] = "3"
    e.update(SCI, OMNI_KIT_ACCEPT_EULA="YES", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=WARP,
             USVBENCH_D7_POOL_DIR=str(POOLS))
    return e


def command(code, name, tokens, gate=False):
    m, run, ck = model(code)
    out = out_dir(code)
    cmd = [PY, "-X", "usvbexec=" + TAG, "-X", "usvbcell=" + name, "-B", str(HERE / "run_cell_a11.py"),
           "--tree", str(TREE), "--a11-training-run", str(run), "--a11-obs-clock", "on", "--a11-decision-hz", "10",
           "--a11-obs-line", "on", "--task", "journal:path_following", "--vessel", "blueboat", "--controller", "ppo",
           "--training-seed", str(m["seed"]), "--checkpoint", str(ck), "--level", "0", "--num-envs", "64",
           "--device", "cuda:0"]
    if gate:
        cmd += ["--seed-namespace", "selection", "--eval-seed-block", "selection-gate-01", "--run-purpose", "selection",
                "--episodes", "128", "--out", str(out / "gate" / "gate.json")]
    else:
        cmd += ["--seed-namespace", "final_test", "--eval-seed-block", "final-01", "--run-purpose", "final_test",
                "--gate-ledger", str(out / "gate_ledger.json"), "--episodes", "64",
                "--out", str(out / "certs" / (name + ".json"))]
    if tokens:
        cmd += ["--suite"] + tokens
    for k in sorted(SCI):
        cmd += ["--allow-env", k]
    return cmd


def dry(code, name, tokens, gate=False):
    r = subprocess.run(command(code, name, tokens, gate) + ["--dry-run"], capture_output=True, text=True, env=env())
    if r.returncode:
        raise ModelStop("REFUSE %s: %s" % (name, r.stderr[-900:]))
    got = json.loads(r.stdout)["command"]
    if tokens and got[got.index("--suite") + 1:][:len(tokens)] != tokens:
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


def launch(code, name, tokens, log, gate=False):
    m, run, ck = model(code)
    extra = {"creationflags": 0x08000000} if WIN else {"start_new_session": True}
    with open(log, "x", encoding="utf-8") as f:
        p = subprocess.Popen(command(code, name, tokens, gate), stdout=f, stderr=subprocess.STDOUT, env=env(),
                             cwd=str(out_dir(code) / "cwd"), stdin=subprocess.DEVNULL, **extra)
        say("START", name, p.pid)
        try:
            return p.wait(TIMEOUT_S)
        except subprocess.TimeoutExpired:
            if not end_child(p):
                CLEANUP_FAILED.append(name)
                stop("timeout of %s, its process tree could not be ended" % name)
            return "timeout"


def check(code, f, tokens, want):
    """[reasons] a finished condition cell is not accepted: D01's own acceptance, then what is special here.
    want = the ledger sha256 approved by --cells (not re-read from disk)."""
    m, run, ck = model(code)
    for s in (str(TREE / "scripts"), str(TREE / "scripts" / "rental_lx")):
        if s not in sys.path:
            sys.path.insert(0, s)
    import a11_eval_policy_io as M
    import queue_lx as Q
    doc = json.loads(f.read_text(encoding="utf-8"))
    cell = {"name": f.stem, "task": "path_following", "vessel": "blueboat", "controller": "ppo", "role": "plain",
            "variant": None, "tokens": tokens, "env": {}}
    bad = list(Q.cert_acceptance(doc, cell, CFG, 41041)) + list(Q.trace_index_errors(Q.trace_index_of(f), CFG))
    h = doc["header"]
    adm = h["cell_config"]["configuration"]["admission"]
    for label, got, want in (("tree", h["code"].get("code_tree_sha256"), TREE_ID), ("checkpoint", h["checkpoint"]["sha256"], m["checkpoint_sha256"]),
                             ("controller", h["controller"].get("name"), "learned"), ("sci", h["scientific_environment"], SCI),
                             ("tokens", h["suite_presets"]["journal_conditions"]["tokens"], tokens),
                             ("admission", (adm["status"], adm["flag"], adm["ledger"]["sha256"]), ("admitted", "pass", want))):
        if got != want:
            bad.append("%s %r != %r" % (label, got, want))
    if any(r["journal_contract"]["journal_episode_results"]["path_line_rule"]["rule"] != "line90_2m" for r in doc["records"]):
        bad.append("line rule missing")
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
                          ("environment", h["scientific_environment"] != SCI),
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
    if sha(HERE / "models.json") != MODELS_SHA:
        raise SystemExit("REFUSE models.json sha")
    if sha(HERE / "cells46.json") != CELLS_SHA:
        raise SystemExit("REFUSE cells46.json sha")
    tid = subprocess.run([PY, "-B", "-I", "-c", "import sys,pathlib;sys.path.insert(0,sys.argv[1]+'/scripts');"
                          "import code_tree;print(code_tree.manifest_from_tree(pathlib.Path(sys.argv[1]))[2])", str(TREE)],
                         capture_output=True, text=True, check=True).stdout.strip()
    if tid != TREE_ID:
        raise SystemExit("REFUSE tree id %s" % tid)
    if not LOCAL:
        r = subprocess.run([PY, "-B", "-c", "import sys;sys.path.insert(0,sys.argv[1]);import warp;"
                            "import reference_environment as E;E.require_official_match({'purpose':'final_test',"
                            "'namespace':'final_test'},E.reference_block());print(warp.__file__)",
                            str(TREE / "scripts")], capture_output=True, text=True, env=env())
        if r.returncode or not r.stdout.strip().splitlines()[-1].lower().startswith(WARP.lower()):
            raise SystemExit("REFUSE reference environment / warp: %s %s" % (r.stdout[-200:], r.stderr[-600:]))
    for k, v in POOL_SHA.items():
        if sha(POOLS / k) != v:
            raise SystemExit("REFUSE pool %s" % k)
    if len(CELLS) != 46 or CELLS[0]["cond"] != "calm" or len({c["cond"] for c in CELLS}) != 46:
        raise SystemExit("REFUSE cells")
    for code, m in MODELS.items():
        _, run, ck = model(code)
        if sha(ck) != m["checkpoint_sha256"] or sha(run / "training_record.json") != m["training_record_sha256"]:
            raise SystemExit("REFUSE checkpoint / training record of %s" % code)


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
        out.append((code, s))
    return out


def do_gate(code):
    out = out_dir(code)
    if out.exists():
        raise ModelStop("REFUSE exists %s" % out)
    dry(code, "gate_" + code, [], gate=True)
    for d in ("certs", "cwd", "gate"):
        (out / d).mkdir(parents=True)
    rc = launch(code, "gate_" + code, [], out / "gate" / "gate.log", gate=True)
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
    ledger_ok(code, want)
    for c in CELLS:
        dry(code, "pf_bb_%s_%s" % (code, c["cond"]), c["tokens"])
    say("CELLS-PLANNED", code, len(CELLS))
    if not run_them:
        return
    out, ok = out_dir(code), 0
    for c in CELLS:
        name, t0 = "pf_bb_%s_%s" % (code, c["cond"]), time.time()
        rc = launch(code, name, c["tokens"], out / "certs" / (name + ".log"))
        try:
            bad = check(code, out / "certs" / (name + ".json"), c["tokens"], want) if rc == 0 else ["rc %s" % rc]
        except Exception as exc:  # noqa: BLE001
            bad = ["check raised %s: %s" % (type(exc).__name__, str(exc)[:300])]
        ok += not bad
        say("FAIL" if bad else "DONE", name, "wall_s %.0f" % (time.time() - t0), " | ".join(bad)[:900])
        if bad and c["cond"] == "calm":
            (out / "FINISHED.txt").write_text("%s MODEL-STOP calm cell failed\n" % utc(), encoding="ascii")
            raise ModelStop("calm cell failed")
    (out / "FINISHED.txt").write_text("%s ok %d of %d\n" % (utc(), ok, len(CELLS)), encoding="ascii")
    say("FINISHED", code, "ok %d of %d" % (ok, len(CELLS)))


def main():
    modes = ("--dry-run", "--gates", "--cells-dry", "--cells")
    if sys.argv[1:2] == [] or sys.argv[1] not in modes or (LOCAL and sys.argv[1] != "--dry-run"):
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    precheck_common()
    if mode == "--dry-run":
        for code in MODELS:
            if not out_dir(code).exists():
                try:
                    dry(code, "gate_" + code, [], gate=True)
                except ModelStop as exc:
                    raise SystemExit(str(exc))
        say("PRECHECK-OK", ",".join(MODELS))
        return 0
    try:
        fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("REFUSE lock %s exists (another run, or a stale lock: look before removing)" % LOCK)
    os.write(fd, ("%d %s\n" % (os.getpid(), utc())).encode())
    os.close(fd)
    finished, stopped = [], []
    try:
        for code, s in parse_codes(sys.argv[2], mode != "--gates"):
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
            os.replace(str(LOCK), str(unused("run_pfexam_m2.lock.released_%d" % os.getpid())))
    say("ALL-FINISHED", mode, "finished", finished, "stopped", stopped)
    return 4 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
