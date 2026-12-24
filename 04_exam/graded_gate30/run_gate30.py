r"""The narrow gate at six widths, 5 controllers, 30 cells of 64 episodes, on the 4080 (<HOST>).
<LOCAL>/env\Scripts\python.exe -I -B run_gate30.py <step>;  without a window: start_gate30.ps1 -Step <step>.  In this order:
  prepare    CPU only. Unpacks the two code trees, lays the narrow-gate files in, looks whether seed 21028 was ever used under <LOCAL>, builds the
             question pool of seed 21028 (and first the known one of 21001: it must come out the same), and proves that the generator's own rules
             accept every question at every width. One question refused: stop, nothing is swapped or left out; the message names every width with its
             yes or no. This step alone may run beside other programs of ours: idle priority, threads 12-13, no GPU. It still needs free memory.
  test       CPU only. test_gate30.py.
  check      reference environment, dry runs of all 5 + 30 cells, free machine. Starts no simulator. Writes the line to sign.
  smoke      one run per controller at 1.83 m, seed 21001, 64 boats. Outcomes neither printed nor counted. Above 9940 MB committed: stop, exam locked.
  exam       30 cells one after another, 2.93 m first. Needs the line in SIGNED.txt, a passed test and smoke. After every cell all checks; a cell that
             fails one is VOID, everything stops. Started again it goes on where it stopped.
  judge      after all 30 cells. Writes files, says nothing about outcomes.
  list       RESULTS_<time>.txt: the hashes of everything made here, for the way back.
PAUSE.txt beside this file stops before the next cell.  No early stop: every episode runs to its original limit.  A run that stopped without one
finished episode may be repeated once, after RETRY_<name>.txt names the cause ("CAUSE: ..."; after a memory stop also "RELEASED <sha256 of
MANIFEST.txt>" by the controller).  A run with any finished episode is never repeated.  Deletes nothing, overwrites nothing of anyone else."""
import argparse
import collections
import csv
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import lib_gate30 as G  # noqa: E402
import local4090 as L  # noqa: E402

NAME, PY = "GATE30-4080", sys.executable
HOME, HOST = r"<LOCAL>/gate30_4080_20261224", "<HOST>"
LOGS, RESULTS, TREES, PREP, POOLS = ROOT / "logs", ROOT / "results", ROOT / "trees", ROOT / "prep", ROOT / "incoming" / "pools"
EXAM, SMOKE = 21028, 21001
ZIP_IDS = {"fc": "83211eca75ea188495e73c88ed5363bbffb70789a01e4c786b2004dcb58c4464",       # the 120-cell pack's trees, as they come out of the zip
           "cl": "f46982181a3226d3d08914128f3ca1f365108a33ab325cc2f86988539ba67825"}
OVERLAY = {"hazard_nav_env.py": "%s/hazard_nav_env.py", "start_variants.py": "start_variants.py"}
QUIET_THREADS = [12, 13]
GUARD_S = {"tool": 3600, "scan": 1800, "test": 5400, "check": 900, "judge": 7200}


class Refuse(SystemExit):
    pass


def need(ok, text):
    if not ok:
        raise Refuse("REFUSE " + text)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rj(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def new_file(p, text):
    with open(p, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def new_json(p, doc):
    new_file(p, json.dumps(doc, indent=1) + "\n")


def lines(p):
    """The stripped lines of a small text file, whichever way PowerShell wrote it; [] when it is missing."""
    if not Path(p).is_file():
        return []
    raw = Path(p).read_bytes()
    text = raw.decode("utf-16", "replace") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig", "replace")
    return [x.strip() for x in text.splitlines() if x.strip()]


def stamp():
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def manifest_sha():
    return sha(ROOT / "MANIFEST.txt")


def ours(p):
    """The result file `p` when this pack wrote it; None when it is not there."""
    doc = rj(p)
    need(doc is not None or not Path(p).exists(), "%s is not readable" % p)
    need(doc is None or doc.get("manifest") == manifest_sha(), "%s is from another pack" % p)
    return doc


def once(name, make):
    """The answer of a part of the preparation: from logs\\<name>.ok.json, or made now and written there."""
    p = LOGS / (name + ".ok.json")
    doc = ours(p)
    if doc is None:
        doc = dict(make() or {}, manifest=manifest_sha())
        new_json(p, doc)
    return doc


# ---- programs
def environment(extra, threads="3"):
    e = {k: v for k, v in os.environ.items() if not k.upper().startswith(("USVBENCH_", "USVB_", "OBS_", "WAVE_", "SPAWN_"))}
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        e[k] = threads
    e.update(OMNI_KIT_ACCEPT_EULA="YES", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=L.python_path(ROOT), USVBENCH_D7_POOL_DIR=str(POOLS))
    e.update(extra)
    return e


def program(args, log, guard, codes=(0,)):
    """A program without the simulator (CPU); its output in a new file. Returns the text."""
    env = environment({}, "1")
    del env["PYTHONPATH"], env["USVBENCH_D7_POOL_DIR"]
    with open(log, "xb") as f:
        rc = subprocess.run([PY, "-I", "-B"] + [str(a) for a in args], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, timeout=guard, env=env,
                            cwd=str(ROOT), creationflags=0x08000000).returncode
    text = Path(log).read_text(encoding="utf-8", errors="replace")
    need(rc in codes, "%s ended with %s: %s" % (Path(str(args[0])).name, rc, text[-700:]))
    return text


def tree_id(tree):
    r = subprocess.run([PY, "-I", "-B", str(ROOT / "scene_gate30.py"), "id", str(tree)], capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL,
                       creationflags=0x08000000)
    need(r.returncode == 0, "code id of %s: %s" % (tree, r.stderr[-400:]))
    return r.stdout.strip()


def dry(cmd, env, what):
    r = subprocess.run(cmd + ["--dry-run"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600, env=env,
                       stdin=subprocess.DEVNULL, creationflags=0x08000000)
    need(r.returncode == 0, "dry run of %s: %s" % (what, r.stderr[-900:]))


def verify_pack():
    for x in (ROOT / "MANIFEST.txt").read_text(encoding="utf-8").splitlines():
        want, rel = x.split("  ", 1)
        need((ROOT / rel).is_file() and sha(ROOT / rel) == want, "%s is not the file of MANIFEST.txt" % rel)
    prep = ours(G.PREPARED)
    if prep:
        for t, want in prep["tree_ids"].items():                         # also finds files that are too many
            need(tree_id(TREES / t) == want, "code tree %s changed" % t)
        for p in prep["pools"]:
            need(sha(POOLS / p["file"]) == p["sha256"], "question pool %s changed" % p["file"])
        need(sha(ROOT / prep["expected"]) == prep["expected_sha256"], "the scene list changed")


# ---- prepare
def unpack(kind):
    """trees\\fc, trees\\cl = with the narrow gate; trees0\\... = as they come out of the zip, for the self-test."""
    top = TREES if kind == "new" else ROOT / "trees0"
    for t, want in ZIP_IDS.items():
        to = top / t
        need(not to.exists(), "%s is there from a stopped try: rename it and start again" % to)
        to.mkdir(parents=True)
        with zipfile.ZipFile(ROOT / ("tree_%s.zip" % t)) as z:
            need(not any(n.startswith("/") or ".." in n.split("/") or ":" in n for n in z.namelist()), "a path outside the tree in the zip")
            z.extractall(to)
        need(tree_id(to) == want, "the tree %s out of the zip is another one" % t)
        if kind == "new":
            for name, source in OVERLAY.items():
                shutil.copyfile(ROOT / "overlay" / (source % t if "%s" in source else source), to / "tasks" / "hazard_nav" / name)


def scan():
    out = PREP / ("SCAN_%s.json" % stamp())
    text = program([ROOT / "seed_scan.py", r"<LOCAL>", EXAM, "pilot-28", out, GUARD_S["scan"]], LOGS / ("scan_%s.log" % stamp()), GUARD_S["scan"] + 300, (0, 6, 7))
    doc = rj(out)
    need(doc and doc["finished"] and not doc["used_as_a_seed"] and "NOT-USED" in text,
         "seed %d on this machine: %s; read %s and tell the controller" % (EXAM, text.strip()[-200:], out))
    return {"report": str(out), "files": doc["files"], "not_readable": len(doc["not_readable"]), "number_seen_elsewhere": len(doc["number_seen_elsewhere"])}


def pool(seed):
    """admit_d7_tier_pools.py of the tree itself, as the 120-cell pack used it (one thread)."""
    out = PREP / ("pool_%d_%s" % (seed, stamp()))
    program([TREES / "cl" / "scripts" / "admit_d7_tier_pools.py", "--repo", TREES / "cl", "--out", out, "--seed", seed, "--tiers", "2", "--reproduce",
             "--tasks", G.TASK, "--vessels", "blueboat_v2"], LOGS / ("pool_%d_%s.log" % (seed, stamp())), GUARD_S["tool"])
    rec = json.loads((out / "admission_log.jsonl").read_text(encoding="ascii").splitlines()[-1])
    f = out / "reproduce" / rec["file"]
    need(rec["seed"] == seed and rec["keys_offered"] == 128 and sha(f) == rec["sha256"], "the pool of seed %d is not whole" % seed)
    if seed == SMOKE:
        need(rec["pool_digest_equal"] is True, "the known pool of seed 21001 comes out differently on this machine: stop, tell the controller")
    else:
        need(not (POOLS / f.name).exists(), "%s is there from a stopped try: rename it" % (POOLS / f.name))
        shutil.copyfile(f, POOLS / f.name)
        for t in ZIP_IDS:
            program([ROOT / "scene_gate30.py", "register", TREES / t, out / "admission_log.jsonl", POOLS / f.name], LOGS / ("register_%s_%s.log" % (t, stamp())), 300)
    return {"file": f.name, "sha256": sha(POOLS / f.name), "pool_digest": rec["pool_digest"], "task": G.TASK}


def by_width(rows):
    """(words for every width, True when every question at every width is admitted) of one admission table"""
    yes, no = [], []
    for width in dict.fromkeys(r["width_m"] for r in rows):
        mine = [r for r in rows if r["width_m"] == width]
        bad = [r for r in mine if r["admitted"] != "1"]
        why = collections.Counter(r["reasons"] for r in bad)
        (no if bad else yes).append("%s m (%d of %d%s)" % (width, len(mine) - len(bad), len(mine), "".join("; %d x %s" % (n, x) for x, n in why.most_common(3))))
    return "ADMITTED: %s. NOT ADMITTED: %s" % (", ".join(yes) or "none", ", ".join(no) or "none"), not no


def scenes():
    """The same 64 questions out of both trees, for both seeds, and the generator's own yes to each of them at every width."""
    s = stamp()
    files, words, good = {}, [], True
    for seed in (EXAM, SMOKE):                                           # first the generator's yes or no, both seeds and all six widths before any stop
        p = PREP / ("admission_%d_%s.csv" % (seed, s))
        program([ROOT / "scene_gate30.py", "admit", TREES / "fc", p, seed, 64], LOGS / ("admit_%d_%s.log" % (seed, s)), GUARD_S["tool"], (0, 3))
        with open(p, encoding="ascii", newline="") as f:
            rows = list(csv.DictReader(f))
        text, ok = by_width(rows)
        need(len(rows) == 384 and [float(w) for w in dict.fromkeys(r["width_m"] for r in rows)] == list(G.WIDTHS.values()), "%s does not hold 6 x 64 questions" % p)
        words.append("seed %d %s" % (seed, text))
        good = good and ok
        files[str(seed)] = {"file": str(p), "sha256": sha(p)}
    need(good, "the generator's rules do not accept every question. %s. Nothing is swapped or left out: tell the controller" % " | ".join(words))
    paths = {t: PREP / ("expected_%s_%s.json" % (t, s)) for t in ZIP_IDS}
    for t, p in paths.items():
        program([ROOT / "scene_gate30.py", "expected", TREES / t, p, "%d:64" % EXAM, "%d:64" % SMOKE], LOGS / ("expected_%s_%s.log" % (t, s)), GUARD_S["tool"])
    need(sha(paths["fc"]) == sha(paths["cl"]), "the two code trees build different questions")
    return {"expected": paths["fc"].relative_to(ROOT).as_posix(), "expected_sha256": sha(paths["fc"]), "admission": files}


def prepare(say):
    PREP.mkdir(exist_ok=True)
    if ours(G.PREPARED) is None:
        say("SEED", EXAM, once("scan", scan))
        once("unpacked", lambda: unpack("new"))
        once("unpacked0", lambda: unpack("old"))
        say("UNPACKED")
        pools = [once("pool_%d" % s, lambda s=s: pool(s)) for s in (SMOKE, EXAM)]
        say("POOLS", [p["file"] for p in pools], "the known one came out the same")
        doc = once("scenes", scenes)
        say("ADMITTED 384 of 384 exam questions and 384 of 384 smoke questions")
        new_json(G.PREPARED, dict({k: doc[k] for k in ("expected", "expected_sha256", "admission")}, manifest=manifest_sha(),
                                  tree_ids={t: tree_id(TREES / t) for t in ZIP_IDS}, pools=pools))
    say("PREPARED", ours(G.PREPARED)["tree_ids"])
    return 0


def prepared():
    need(ours(G.PREPARED), "the step prepare is not done")
    return ours(G.PREPARED)


def test(say):
    prepared()
    if ours(LOGS / "test.ok.json") is None:
        log = LOGS / ("selftest_%s.log" % stamp())
        text = program([ROOT / "test_gate30.py", "--pack"], log, GUARD_S["test"])
        need(re.search(r"^Ran \d+ tests", text, re.M) and text.rstrip().endswith("OK"), "the self-test did not pass, see %s" % log)
        new_json(LOGS / "test.ok.json", {"manifest": manifest_sha(), "log": str(log), "ran": re.search(r"^Ran (\d+) tests", text, re.M).group(1)})
    say("SELF-TEST PASSED,", ours(LOGS / "test.ok.json")["ran"], "tests")
    return 0


# ---- one run = one name (smoke_PID_fc, exam_PID_fc_gate_183 ...), one folder per try
def finished(out):
    """Finished episodes of a try: every one of them has left a trace file."""
    return len(list(Path(out).glob("*.traces/*.trace.json.gz")))


def tries(name):
    docs = [rj(p) for p in sorted(LOGS.glob("%s.try_*.json" % name))]
    need(all(docs), "a start file of %s is not readable" % name)
    return [d for d in docs if Path(d["out"]).is_dir()]


def whole(name):
    """(folder, certificate) of the try that ended well (DONE.json, unchanged certificate), or None."""
    for d in tries(name):
        done = rj(Path(d["out"]) / "DONE.json")
        if done:
            cert = Path(d["out"]) / done["certificate"]
            need(done["manifest"] == manifest_sha() and sha(cert) == done["sha256"], "%s changed after its run, or is from another pack" % cert)
            return Path(d["out"]), cert
    return None


def may_start(name):
    if name.startswith("smoke_"):
        return                                                           # nothing there counts; the memory line has its own lock
    before = tries(name)
    for d in before:
        n = finished(d["out"])
        need(n == 0, "%s already has %d finished episodes in %s: it is never repeated, tell the controller" % (name, n, d["out"]))
    need(len(before) < 2, "%s was already repeated once" % name)
    if before:
        note = lines(ROOT / ("RETRY_%s.txt" % name))
        need(any(re.match(r"CAUSE: \S.{9,}", x) for x in note), "%s stopped before: RETRY_%s.txt has to name the cause (CAUSE: ...)" % (name, name))
        last = rj(Path(before[-1]["out"]) / "STOPPED.json") or {}
        need(not last.get("memory") or "RELEASED " + manifest_sha() in note,
             "%s stopped for memory: the controller's line RELEASED <sha256 of MANIFEST.txt> is missing" % name)


def gpu_free():
    """No other program of ours and enough memory; the program that just ended gets two minutes to give its memory back."""
    for _ in range(12):
        why = L.busy()
        if why is None or "free, " not in why:
            break
        time.sleep(10)
    need(why is None, str(why))


def drive(out, name, cmd, env, limit, say):
    """One simulator run under the machine's limits, in out/cwd, its output in out/<name>.log (outcomes are in it: not to be read before the judging)."""
    (out / "cwd").mkdir(parents=True, exist_ok=True)
    log = out / (name + ".log")
    rc = L.watch(name, cmd, log, env, out / "cwd", limit, say)
    need(rc == 0, "%s ended with %s, see %s" % (name, "a stop for a limit" if rc is None else "exit code %s" % rc, log))
    need(L.capped(log), "%s ran without the cap on torch's memory" % name)


def one_run(name, u, cell, say):
    """(folder, certificate) of this name: an earlier good try, or a new one."""
    got = whole(name)
    if got:
        return got
    need(not (ROOT / "PAUSE.txt").exists(), "PAUSED before %s: rename PAUSE.txt and start the step again" % name)
    may_start(name)
    gpu_free()
    out = RESULTS / ("%s_%s" % (name, stamp()))
    cert = out / (name + ".json")
    new_json(LOGS / ("%s.try_%s.json" % (name, out.name[-16:])), {"name": name, "out": str(out), "manifest": manifest_sha()})
    L.MEMORY.clear()
    u.where[cell] = cert
    try:
        drive(out, name, u.command(cell), environment(dict(u.sci(cell), USVB_TRACE="1")), u.limit_s, say)
        doc = rj(cert)
        need(doc and doc.get("complete") is True and len(doc["records"]) == 64, "%s gave no whole certificate" % name)
    except BaseException as exc:
        if out.is_dir():
            new_json(out / "STOPPED.json", {"reason": str(exc), "memory": L.MEMORY})
            say("STOPPED after %d finished episodes" % finished(out), "- MEMORY: tell the controller first" if L.MEMORY else "")
        raise
    new_json(out / "DONE.json", {"manifest": manifest_sha(), "certificate": cert.name, "sha256": sha(cert)})
    return out, cert


def settled(name):
    """The certificate of this name when it is complete and passed every check; else None."""
    got = whole(name)
    doc = ours(got[0] / "CHECKED.json") if got else None
    need(doc is None or doc["sha256"] == sha(got[1]), "%s changed after its check" % name)
    return got[1] if doc else None


def settle(name, unit, cell, which, out, cert, base, say):
    """CHECKED.json or VOID.json for a finished cell: lib_gate30.py check, in its own process."""
    p = out / ("problems_%s.json" % stamp())
    program([ROOT / "lib_gate30.py", "check", unit, cell, which, cert, base or "-", p], out / ("check_%s.log" % stamp()), GUARD_S["check"])
    doc = rj(p)
    need(doc is not None, "%s: the check gave no answer" % name)
    h = rj(cert)["header"]
    bad = doc["bad"] + ([] if h["runtime"]["hostname"].upper() == HOST else ["made on another machine"]) + (
        ["an early stop in the command"] if "early" in json.dumps(h.get("command")) else [])
    new_json(out / ("VOID.json" if bad else "CHECKED.json"), {"manifest": manifest_sha(), "certificate": str(cert), "sha256": sha(cert), "refused": bad[:20]})
    if bad:
        say("VOID", name, *bad[:3])
        raise Refuse("STOP %s: this cell does not count, do not look at its outcomes; tell the controller" % name)


# ---- locks
def sign_line():
    return "%s EXAM 30 CELLS SEED %d SIGNED %s" % (NAME, EXAM, manifest_sha())


def over_memory():
    return sorted(p.name for p in LOGS.glob("over_memory_*.json") if (rj(p) or {}).get("manifest", manifest_sha()) == manifest_sha())


def no_voids():
    bad = [str(p) for p in RESULTS.glob("*/VOID.json")]
    need(not bad, "a cell is void: %s" % bad)


def memory_ok(name, say):
    """Every program of the last try of this name stayed under 9940 MB committed (local4090's samples, one per 10 s)."""
    out, limit = Path(tries(name)[-1]["out"]), L.MAX_COMMIT_MB - L.ROOM_MB
    seen = {p.name: [int(x.split(",")[2]) for x in p.read_text(encoding="ascii").splitlines()] for p in sorted(out.glob("*.use.csv"))}
    need(seen and all(seen.values()), "no memory reading in %s" % out)
    top = max(max(v) for v in seen.values())
    say("PEAK of", name, "%d MB committed" % top)
    if top <= limit and not L.MEMORY:
        return
    new_json(LOGS / ("over_memory_%s_%s.json" % (name, stamp())), {"manifest": manifest_sha(), "out": str(out), "commit_mb": top, "memory": L.MEMORY})
    raise Refuse("STOP: %s above %d MB committed. Tell the controller; the exam stays locked" % (name, limit))


# ---- check, smoke, exam
def check(say):
    prepared()
    need(ours(LOGS / "test.ok.json"), "the self-test is not passed")
    r = subprocess.run([PY, "-B", "-c", "import sys;sys.path.insert(0,sys.argv[1]);import warp;import reference_environment as E;"
                        "E.require_official_match({'purpose':'final_test','namespace':'final_test'},E.reference_block());print(warp.__file__)",
                        str(TREES / "cl" / "scripts")], capture_output=True, text=True, env=environment({}), timeout=600, stdin=subprocess.DEVNULL, creationflags=0x08000000)
    need(r.returncode == 0 and "omni.warp.core-1.8.2+wx64" in r.stdout, "reference environment: %s" % (r.stdout + r.stderr)[-900:])
    V, n = G.variants(), 0
    for smoke_run in (True, False):
        for name in G.UNITS:
            u = G.unit(V, name, smoke_run)
            V.files_ok(u)
            for cell in u.cells:
                u.where[cell] = RESULTS / "dry" / ("%s_%s.json" % (name, cell))
                dry(u.command(cell), environment(dict(u.sci(cell), USVB_TRACE="1")), "%s %s" % (name, cell))
                n += 1
    gpu_free()
    say("CHECK OK", n, "dry runs. TO SIGN:", sign_line())
    return 0


def smoke(say):
    prepared()
    need(ours(LOGS / "test.ok.json"), "the self-test is not passed")
    need(not over_memory(), "the smoke went above the memory line before: %s" % over_memory())
    need(ours(LOGS / "smoke.ok.json") is None, "the smoke is passed")
    V = G.variants()
    for unit in G.UNITS:
        name, u = "smoke_" + unit, G.unit(V, unit, True)
        if settled(name):
            say("SKIP", name)
            continue
        try:
            out, cert = one_run(name, u, G.SMOKE_CELL, say)
        except BaseException:
            if L.MEMORY:
                memory_ok(name, say)
            raise
        memory_ok(name, say)
        settle(name, unit, G.SMOKE_CELL, "smoke", out, cert, None, say)
        say("SMOKE OK", unit)
    new_json(LOGS / "smoke.ok.json", {"manifest": manifest_sha()})
    say("SMOKE PASSED (outcomes not counted). TO SIGN:", sign_line())
    return 0


def exam(say):
    need(sign_line() in lines(ROOT / "SIGNED.txt"), "SIGNED.txt has no line: " + sign_line())
    prepared()
    for p in ("test.ok.json", "smoke.ok.json"):
        need(ours(LOGS / p), "%s is missing" % p)
    need(not over_memory(), "the smoke went above the memory line")
    no_voids()
    V, n = G.variants(), 0
    units = {name: G.unit(V, name, False) for name in G.UNITS}
    for cell in G.WIDTHS:
        for unit, u in units.items():
            n += 1
            name = "exam_%s_%s" % (unit, cell)
            if settled(name):
                say("SKIP", name, "complete and checked")
                continue
            base = None if cell == "base" else settled("exam_%s_base" % unit)
            out, cert = one_run(name, u, cell, say)
            settle(name, unit, cell, "exam", out, cert, base, say)
            say("CELL DONE", n, "of 30", name)
    say("EXAM DONE", n, "cells")
    return 0


def judge(say):
    no_voids()
    need(ours(LOGS / "judge.ok.json") is None, "the 30 cells are judged")
    certs = {unit: {cell: settled("exam_%s_%s" % (unit, cell)) for cell in G.WIDTHS} for unit in G.UNITS}
    missing = [(a, b) for a, x in certs.items() for b, c in x.items() if c is None]
    need(not missing, "%d of 30 cells are not complete and checked" % len(missing))
    out = RESULTS / ("JUDGE_" + stamp())
    out.mkdir()
    new_json(out / "list.json", {a: {b: str(c) for b, c in x.items()} for a, x in certs.items()})
    program(["-X", "utf8", ROOT / "judge_gate30.py", out / "list.json", out], out / "judge.log", GUARD_S["judge"])
    files = {n: sha(out / n) for n in ("episodes.csv", "table.csv", "paired.csv", "table.md", "figure.svg")}
    new_json(LOGS / "judge.ok.json", {"manifest": manifest_sha(), "folder": str(out), "files": files})
    say("JUDGED", out)
    return 0


def listing(say):
    """sha256, size and name of everything made here (the running log is still open and stays out)."""
    mine = Path(sys.stdout.name).resolve() if sys.stdout is not sys.__stdout__ else None
    files = [p for d in (RESULTS, LOGS, PREP) for p in sorted(d.rglob("*")) if p.is_file() and p.resolve() != mine]
    out = ROOT / ("RESULTS_%s.txt" % stamp())
    new_file(out, "".join("%s  %d  %s\n" % (sha(p), p.stat().st_size, p.relative_to(ROOT).as_posix()) for p in files))
    say("LISTED", len(files), "files in", out)
    return 0


STEPS = {"prepare": prepare, "test": test, "check": check, "smoke": smoke, "exam": exam, "judge": judge, "list": listing}


def quiet():
    """The step prepare, and with it everything it starts: idle priority, threads 12-13 (the exams have 16-31)."""
    import psutil
    me = psutil.Process()
    me.nice(psutil.IDLE_PRIORITY_CLASS)
    me.cpu_affinity(QUIET_THREADS)
    need(sorted(me.cpu_affinity()) == QUIET_THREADS and me.nice() == psutil.IDLE_PRIORITY_CLASS, "not at idle priority on threads 12-13")


def this_pack_runs():
    """A reason not to start prepare: another step of this same pack is at work in this folder."""
    import psutil
    mine = {os.getpid()} | {p.pid for p in psutil.Process().parents()}
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        line = " ".join(p.info["cmdline"] or [])
        if p.info["pid"] not in mine and (p.info["name"] or "").lower().startswith("python") and "run_gate30.py" in line:
            return "another step of this pack runs: pid %d %s" % (p.info["pid"], line[:160])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=list(STEPS))
    step = ap.parse_args().step
    need(socket.gethostname().upper() == HOST and str(ROOT).lower() == HOME.lower(), "this pack runs on the 4080 in %s only" % HOME)
    LOGS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    with open(LOGS / ("%s.%s.log" % (step, stamp())), "x", encoding="utf-8", buffering=1) as f:
        sys.stdout = sys.stderr = f

        def say(*words):
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *words, flush=True)

        try:
            for k in [k for k in os.environ if k.upper().startswith(("USVBENCH_", "USVB_"))]:
                del os.environ[k]
            if step == "prepare":                                        # beside other programs of ours, whatever the GPU does
                quiet()
                why = this_pack_runs() or L.short_of_memory()
            else:
                L.lower()
                why = L.busy()
            need(why is None, str(why))
            verify_pack()
            rc = STEPS[step](say) or 0
            say("END", step, "ok" if rc == 0 else "NOT OK (%s)" % rc)
        except SystemExit as exc:
            say("END", step, "NOT OK:", exc)
            rc = 2
        except BaseException as exc:
            say("END", step, "NOT OK: %s: %s" % (type(exc).__name__, exc))
            rc = 9
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    return rc


if __name__ == "__main__":
    sys.exit(main())
