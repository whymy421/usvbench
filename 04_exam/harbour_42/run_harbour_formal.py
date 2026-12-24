r"""Formal harbour exam, seed 41041, of two spliced chains (43-43-43 and 42-42-42) on this PC's 4090: the 46 cells of the PID / MPPI table,
64 episodes each. Run sheet RUN20261224-04.  E:\anaconda\envs\isaaclab\python.exe -I -B run_harbour_formal.py <step> [--chain 43|42];
without a window: start_harbour_formal.ps1.  Each chain is signed and run by itself, 42 first.  One step at a time, in this order:
  check --chain C    all file hashes, tree ids, pools, checks 1 / 3 / 4, the 46 PID certificates, a free GPU
  smoke --chain C    seed 11002: the chain's three recordings + replay (once per chain, used by every later run), then still water and all
                     suites, 64 episodes each. Outcomes neither printed nor counted. Above 7892 MB committed in any program: stop, the
                     gate and the exam of this chain stay locked. Chain 43 comes second: it has to get the same 64 scenarios as chain 42.
  gate  --chain C    seed 11001, still water, 128 episodes; 26 successes let the chain into the exam. A threshold only: not for a table.
                     Needs this chain's smoke and this chain's own gate line in SIGNED.txt.
  exam  --chain C    seed 41041. Refused unless SIGNED.txt has this chain's exam line and this chain's smoke and gate are passed. Still
                     water, all suites, then the other 44 cells. After EVERY cell the 18 scenario hashes of all 64 episodes are compared
                     with the PID certificate of that cell; one difference: that cell is void, everything stops, no outcome is looked at.
                     Waves only: Linux and Windows round their frequencies differently in the last bit, so another wave fingerprint is
                     accepted when all wave parameters are equal and wave_rebuild.py gets both fingerprints back, 64 of 64, with every
                     wave component within 1e-6 (relative or absolute).  Started again it goes on where it stopped.
  rejudge --chain 42  only for the void cell named in ACCEPTED.json: that comparison once more on its unchanged files, no simulator.
                     Needs its own line in SIGNED.txt.  Same: MATCH.json and REJUDGED.json beside VOID.json, which stays.
Chain 43 has the new docking policy: its smoke, gate and exam also need CHECK_11004_4080.txt, which says that 11004 was never used on the
4080.  Chain 42 does not look at that file.
  judge --chain C    after all 46 cells: the verdicts under the bing table, by the unchanged program that settled the PID / MPPI verdicts
Results of the pack before this one count only when ACCEPTED.json names the file with its hash.
A run that stopped without one finished episode may be repeated once, after RETRY_<name>.txt names the cause ("CAUSE: ...", and after a
memory stop also the controller's "RELEASED <sha256 of MANIFEST.txt>").  A run with any finished episode is never repeated.
Deletes nothing, overwrites nothing."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
CODE = ROOT / "wamv_scale_20261221" / "trial_ab"
sys.path[:0] = [str(CODE / "run"), str(CODE)]
import local4090 as L  # noqa: E402

NAME, SEED, ENVS = "HARBFORMAL", 41041, 64
SMOKE_CONDS = ("calm", "allsuites_no_intruder")          # also the first two cells of the exam
GATE_EPISODES, GATE_NEEDED = 128, 26
SEGMENTS = ("reach", "scatter", "docking")
CERT = "trial_run_NOT_a_policy_certificate.json"
WAVE_PARTS = {"amplitude", "phase", "direction", "freqs", "k", "omega"}
LOGS, RUNS = ROOT / "logs", ROOT / "runs"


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


def verify_pack():
    """MANIFEST.txt names the programs beside it and bundle_manifest.tsv, which names every other file (checked by run_trial)."""
    for x in (ROOT / "MANIFEST.txt").read_text(encoding="ascii").splitlines():
        want, rel = x.split("  ", 1)
        need((ROOT / rel).is_file() and sha(ROOT / rel) == want, "%s is not the file of MANIFEST.txt" % rel)
    for rel, want in rj(ROOT / "ACCEPTED.json")["files"].items():
        need((ROOT / rel).is_file() and sha(ROOT / rel) == want, "%s is not the file of ACCEPTED.json" % rel)


def rel_name(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


def ours(p):
    """The result file `p` when this pack wrote it, or when ACCEPTED.json names this very file of the pack before; else None."""
    doc, old = rj(p), rj(ROOT / "ACCEPTED.json") or {}
    if not doc or doc.get("manifest") == manifest_sha():
        return doc
    want = old.get("files", {}).get(rel_name(p))
    return doc if want and doc.get("manifest") == old["manifest"] and sha(p) == want else None


# ---- what is examined
def chain_shas(chain):
    """{task: checkpoint sha256} of one chain, from CHAINS.json (the filled checkpoint list the signature names)."""
    doc = (rj(ROOT / "CHAINS.json") or {}).get("chains", {}).get(chain)
    need(doc and set(doc) == set(SEGMENTS), "chain %s is not in CHAINS.json" % chain)
    need({p["training_seed"] for p in doc.values()} == {int(chain)}, "chain %s: not one training seed for all three segments" % chain)
    return {t: doc[t]["checkpoint_sha256"] for t in SEGMENTS}


def use_chain(chain):
    import run_trial as RT
    got = {t: f["sha256"] for t, f in RT.use_chain(chain).items()}
    need(got == chain_shas(chain), "the program's chain %s is not that of CHAINS.json" % chain)
    return RT


def cells():
    doc = rj(ROOT / "CELLS.json")
    need(doc and len(doc["cells"]) == 46 and len({c["cond"] for c in doc["cells"]}) == 46, "CELLS.json does not list 46 cells")
    need(tuple(c["cond"] for c in doc["cells"][:2]) == SMOKE_CONDS, "CELLS.json does not begin with %s" % (SMOKE_CONDS,))
    return doc["cells"]


def suite_of(cond):
    return next(c["suite"] for c in cells() if c["cond"] == cond)


def pid_file(cell):
    need(Path(cell["pid_certificate"]).is_file() and sha(cell["pid_certificate"]) == cell["pid_sha256"],
         "the PID certificate of %s is missing or changed" % cell["cond"])
    return Path(cell["pid_certificate"])


# ---- signatures and locks
def sign_line(chain, what="EXAM"):
    """What the controller puts into SIGNED.txt for ONE chain: EXAM = seed 41041, GATE = seed 11001, REJUDGE = the void cell."""
    return "%s CHAIN %s %s SIGNED %s %s" % (NAME, chain, what, manifest_sha(), sha(ROOT / "CHAINS.json"))


def signed(chain, what="EXAM"):
    need(sign_line(chain, what) in lines(ROOT / "SIGNED.txt"), "SIGNED.txt has no line: " + sign_line(chain, what))


def settled_11004(chain):
    """Only chain 43 has the new docking policy, which is allowed only when seed 11004 was never used."""
    if chain != "42":
        why = checked_4080(lines(ROOT / "CHECK_11004_4080.txt"))
        need(why is None, str(why))


def checked_4080(rows):
    """None when `rows` (the output of check_11004_4080.ps1) says that the 4080 never had seed 11004; else what is wrong."""
    if not rows:
        return "11004 is not settled: no CHECK_11004_4080.txt (output of check_11004_4080.ps1, run on the 4080)"
    host = [x[5:].strip() for x in rows if x.startswith("HOST ")]
    gpu = [x for x in rows if x.startswith("GPU ")]
    done = [re.fullmatch(r"CHECKED (\d+) names under C:\\usvb, (\d+) with 11004, (\d+) unreadable, \d+ s", x) for x in rows]
    done = [m for m in done if m]
    if len(host) != 1 or not host[0] or host[0].lower() == socket.gethostname().lower() or len(gpu) != 1 or "4080" not in gpu[0]:
        return "the check was not run on the 4080: %s %s" % (host, gpu)
    if len(done) != 1:
        return "the check did not finish"
    names, hits, unreadable = (int(v) for v in done[0].groups())
    if names < 1000:
        return "only %d names seen: not a real look" % names
    seen = [x[4:].split("|", 2) for x in rows if x.startswith("HIT ")]
    if len(seen) != hits:
        return "%d hits announced, %d listed" % (hits, len(seen))
    # agent_11004.pt = a training step that happens to have this number, not the seed
    real = [x[-1] for x in seen if len(x) != 3 or not re.fullmatch(r"agent_11004(\.\w+)*", x[2].split("\\")[-1])]
    if real:
        return "11004 was found on the 4080: the new docking 43 is not allowed, the controller decides: %s" % real[:5]
    if unreadable and "UNREADABLE ACCEPTED %d" % unreadable not in rows:
        return "%d folders were not readable: the controller decides (line UNREADABLE ACCEPTED %d)" % (unreadable, unreadable)
    return None


# ---- one run = one name (smoke_43_calm, gate_42, exam_43_waves_D4 ...), one folder per try
def rows_of(out):
    p = Path(out) / "episodes.jsonl"
    return [x for x in p.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()] if p.is_file() else []


def finished(out):
    return len(rows_of(out))


def tries(name):
    """The run folders of this name that were really created (a start refused by the checks makes none)."""
    docs = [rj(p) for p in sorted(LOGS.glob("%s.try_*.json" % name))]
    need(all(docs), "a start file of %s is not readable" % name)
    return [d for d in docs if Path(d["out"]).is_dir()]


def whole(name, episodes):
    """The folder of the try that has all its episodes and the referee's file, or None."""
    for d in tries(name):
        if finished(d["out"]) == episodes and (Path(d["out"]) / CERT).is_file():
            return Path(d["out"])
    return None


def may_start(name):
    if name.startswith(("record_", "smoke_")):
        return                                                           # nothing there counts; the memory line has its own lock
    old = tries(name)
    for d in old:
        n = finished(d["out"])
        need(n == 0, "%s already has %d finished episodes in %s: it is never repeated, tell the controller" % (name, n, d["out"]))
    need(len(old) < 2, "%s was already repeated once" % name)
    if old:
        note = lines(ROOT / ("RETRY_%s.txt" % name))
        need(any(re.match(r"CAUSE: \S.{9,}", x) for x in note),
             "%s stopped before: RETRY_%s.txt has to name the cause (CAUSE: ...)" % (name, name))
        stop = rj(Path(old[-1]["out"]) / "STOPPED.json") or {}
        need(not stop.get("memory") or "RELEASED " + manifest_sha() in note,
             "%s stopped for memory: the controller's line RELEASED <sha256 of MANIFEST.txt> is missing" % name)


def start(name, out, run, say):
    """run() makes the folder `out`; whatever stops it is written down there."""
    may_start(name)
    new_json(LOGS / ("%s.try_%s.json" % (name, out.name[-16:])), {"name": name, "out": str(out)})
    L.MEMORY.clear()
    try:
        run()
    except BaseException as exc:
        if out.is_dir():
            new_json(out / "STOPPED.json", {"reason": str(exc), "memory": L.MEMORY})
            say("STOPPED after %d finished episodes" % finished(out), "- MEMORY: tell the controller first" if L.MEMORY else "")
        raise


def one_run(name, episodes, run, say):
    """The finished folder of this name: an earlier one, or a new try. run(out) does the work."""
    out = whole(name, episodes)
    if out is not None:
        return out
    out = RUNS / ("%s_%s" % (name, stamp()))
    start(name, out, lambda: run(out), say)
    need(whole(name, episodes) == out, "%s did not give %d episodes and the referee's file" % (name, episodes))
    return out


def certificate(out, chain, episodes):
    """The referee's records {(env, ep): record} and its header; every episode there once, driven by this chain's three checkpoints."""
    doc, want = rj(out / CERT), {(e, k) for e in range(ENVS) for k in range(episodes // ENVS)}
    need(doc and doc.get("complete") is True, "%s is not readable or not complete" % (out / CERT))
    rec = {(r["env"], r.get("ep", 0)): r for r in doc["records"]}
    rows = [json.loads(x) for x in rows_of(out)]
    need(len(doc["records"]) == episodes and set(rec) == want and {(r["env"], r.get("ep", 0)) for r in rows} == want and len(rows) == episodes,
         "%s: not the %d episodes, each once" % (out, episodes))
    three = chain_shas(chain)
    need(all(r.get("chain_sha256") == three and str(r.get("chain")) == chain for r in rows), "%s: not driven by the three checkpoints of chain %s" % (out, chain))
    need(all(r["scenario_hashes"] and rec[r["env"], r.get("ep", 0)]["scenario_hashes"] == r["scenario_hashes"] for r in rows),
         "%s: the episode log and the referee's file are not from one run" % out)
    return rec, doc["header"]


# ---- the recordings, once per chain
def recorded(chain):
    """logs/record_<chain>.ok.json with the three recordings unchanged, or a refusal."""
    doc = ours(LOGS / ("record_%s.ok.json" % chain))
    need(doc and doc["checkpoints"] == chain_shas(chain),
         "chain %s has no recordings that passed the replay with this pack (step smoke)" % chain)
    need(set(doc["files"]) == set(SEGMENTS), "the recordings of chain %s are not three" % chain)
    for t, f in doc["files"].items():
        need(Path(f["file"]).is_file() and sha(f["file"]) == f["sha256"], "the recording %s of chain %s changed" % (t, chain))
    return doc


def record(RT, chain, say):
    if (LOGS / ("record_%s.ok.json" % chain)).exists():
        recorded(chain)
        return
    name = "record_%s" % chain
    out, files = RUNS / ("%s_%s" % (name, stamp())), {}
    start(name, out, lambda: files.update(RT.record_chain(out)), say)
    new_json(LOGS / ("%s.ok.json" % name), {"manifest": manifest_sha(), "out": str(out), "files": files, "checkpoints": chain_shas(chain)})
    say("RECORDED chain", chain, "- replay passed")


# ---- smoke
def memory_ok(chain, name, say):
    """Every program in the last folder of this name stayed under 7892 MB committed (local4090's samples, *.use.csv, one per 10 s);
    else the gate and the exam of this chain are locked for this pack."""
    out, limit = Path(tries(name)[-1]["out"]), L.MAX_COMMIT_MB - L.ROOM_MB
    seen = {p.name: [int(x.split(",")[2]) for x in p.read_text(encoding="ascii").splitlines()] for p in sorted(out.glob("*.use.csv"))}
    need(seen and all(seen.values()), "no memory reading in %s" % out)
    tops = {k: max(v) for k, v in seen.items()}
    say("PEAK of", name, "%d MB committed" % max(tops.values()))
    if max(tops.values()) <= limit and not L.MEMORY:
        return True
    new_json(LOGS / ("over_memory_%s_%s.json" % (name, stamp())), {"manifest": manifest_sha(), "chain": chain, "out": str(out),
                                                                             "commit_mb": tops, "memory": L.MEMORY})
    say("STOP: above %d MB committed. Tell the controller; the gate and the exam of chain %s stay locked" % (limit, chain))
    return False


def over_memory(chain):
    docs = {p.name: rj(p) for p in LOGS.glob("over_memory_*.json")}
    packs = (manifest_sha(), (rj(ROOT / "ACCEPTED.json") or {}).get("manifest"))
    return [n for n, d in docs.items() if not d or d["manifest"] in packs and d["chain"] == chain]


def smoke_part(chain):
    doc = ours(LOGS / ("smoke_%s.ok.json" % chain))
    return doc if doc and set(doc["scenarios"]) == set(SMOKE_CONDS) else None


def smoke_ok(chain):
    """This chain is through and never was above the memory line."""
    return smoke_part(chain) is not None and not over_memory(chain)


def smoke(chain, say):
    settled_11004(chain)
    need(not over_memory(chain), "the smoke of chain %s went above the memory line: %s; the controller decides, a new pack is needed"
         % (chain, over_memory(chain)))
    need(not smoke_part(chain), "chain %s has passed its smoke" % chain)
    first = smoke_part("42") if chain == "43" else None
    need(chain == "42" or first, "the smoke of chain 42 comes first: chain 43 is compared with its scenarios")
    RT = use_chain(chain)
    RT.precheck()
    scenarios = {}

    def guarded(name, step):
        """step(); when it was ended for memory, the lock is written before the stop goes on."""
        try:
            out = step()
        except BaseException:
            if L.MEMORY:
                memory_ok(chain, name, say)
            raise
        return out, memory_ok(chain, name, say)

    if not guarded("record_%s" % chain, lambda: record(RT, chain, say))[1]:
        return 8
    for cond in SMOKE_CONDS:
        name = "smoke_%s_%s" % (chain, cond)
        RT.gpu_free()
        out, ok = guarded(name, lambda: one_run(name, ENVS, lambda d: RT.drive(d, RT.smoke_args(d, suite_of(cond))), say))
        if not ok:
            return 8
        rec, _ = certificate(out, chain, ENVS)
        if cond == "calm":                                               # the check the gate's certificate will have to pass, tried here
            RT.child("VALID", {"mode": "validate", "certificate": str(out / CERT)}, LOGS)
        scenarios[cond] = {"%d/%d" % k: r["scenario_hashes"] for k, r in sorted(rec.items())}
    need(first is None or first["scenarios"] == scenarios, "the two chains did not get the same smoke scenarios: stop, tell the controller")
    new_json(LOGS / ("smoke_%s.ok.json" % chain), {"manifest": manifest_sha(), "scenarios": scenarios})
    say("SMOKE PASSED (outcomes not counted)", chain, "- same scenarios as chain 42" if first else "")
    return 0


# ---- the gate
def gate_file(chain):
    return LOGS / ("gate_%s.json" % chain)


def gate(chain, say):
    signed(chain, "GATE")
    settled_11004(chain)
    need(smoke_ok(chain), "no passed smoke of chain %s with this pack" % chain)
    need(not gate_file(chain).exists(), "chain %s has its gate result; it is not repeated" % chain)
    RT = use_chain(chain)
    recorded(chain)
    name = "gate_%s" % chain

    def run(out):
        cell = RT.plan(LOGS, out, chain, "selection-gate-01", "selection", "selection", GATE_EPISODES, [])
        RT.drive(out, cell["command"][2:], rounds=2, cell=cell)

    if whole(name, GATE_EPISODES) is None:
        may_start(name)
        RT.precheck()
    out = one_run(name, GATE_EPISODES, run, say)
    rec, head = certificate(out, chain, GATE_EPISODES)
    three = chain_shas(chain)
    need(head["eval_seed"] == 11001 and head["checkpoint"]["sha256"] == three["reach"], "%s is not the gate run of chain %s" % (out, chain))
    ledger = out / "gate_ledger.json"
    if ledger.exists():                                                  # a stop between the ledger and gate_<chain>.json
        ledger = out / ("gate_ledger_%s.json" % stamp())
    got = RT.child("LEDGER", {"mode": "ledger", "certificate": str(out / CERT), "seed": int(chain), "chain_sha256": three, "out": str(ledger),
                              "training_record": str(ROOT / rj(ROOT / "CHAINS.json")["chains"][chain]["reach"]["training_record"])}, LOGS)
    ok = sum(1 for r in rec.values() if r["success"] is True)
    need(got["successes"] == ok and got["needed"] == GATE_NEEDED and got["episodes"] == GATE_EPISODES, "the ledger counts %s, the certificate %d" % (got, ok))
    passed = ok >= GATE_NEEDED and got["verdict"] == "pass" and got["delivered"] == [[int(chain), three["reach"], "pass"]]
    new_json(gate_file(chain), {"manifest": manifest_sha(), "chain": chain, "checkpoints": three, "seed": 11001, "episodes": GATE_EPISODES,
                                "successes": ok, "needed": GATE_NEEDED, "passed": passed, "out": str(out), "certificate_sha256": sha(out / CERT),
                                "ledger": str(ledger), "ledger_sha256": sha(ledger), "use": "threshold only; not for a table, not for tuning"})
    say("GATE", chain, "PASSED" if passed else "BELOW %d of %d: this chain is not examined, tell the controller" % (GATE_NEEDED, GATE_EPISODES))
    return 0 if passed else 7


def gate_ok(chain):
    """The gate record of this chain, with its evidence counted again; or a refusal."""
    doc = ours(gate_file(chain))
    need(doc and doc.get("chain") == chain, "chain %s has no gate result of this pack" % chain)
    need(doc["passed"] is True, "chain %s did not pass its gate" % chain)
    need(doc["checkpoints"] == chain_shas(chain), "the gate result is not that of the three checkpoints of chain %s" % chain)
    out = Path(doc["out"])
    need((out / CERT).is_file() and sha(out / CERT) == doc["certificate_sha256"] and Path(doc["ledger"]).is_file()
         and sha(doc["ledger"]) == doc["ledger_sha256"], "the gate certificate or ledger of chain %s changed" % chain)
    rec, head = certificate(out, chain, GATE_EPISODES)
    ok = sum(1 for r in rec.values() if r["success"] is True)
    need(head["eval_seed"] == 11001 and ok == doc["successes"] >= GATE_NEEDED, "the gate certificate of chain %s does not give its result" % chain)
    return doc


# ---- the exam
def matched(chain, cell):
    """The folder of this cell when it is complete and was compared, else None; a changed file is a refusal."""
    out = whole("exam_%s_%s" % (chain, cell["cond"]), ENVS)
    doc = rj(out / "MATCH.json") if out else None
    if not doc:
        return None
    need(ours(out / "MATCH.json") and doc["pid_sha256"] == cell["pid_sha256"] and doc["certificate_sha256"] == sha(out / CERT)
         and doc["episodes_sha256"] == sha(out / "episodes.jsonl"), "the finished cell %s changed after its comparison" % out)
    return out


def hashes(out, *names):
    return {n: sha(out / n) if (out / n).is_file() else None for n in names}


def voids():
    """The void cells that stop everything: all but those with a valid REJUDGED.json."""
    return [str(p) for p in RUNS.glob("exam_*/VOID.json") if not rejudged(p.parent)]


def rejudged(out):
    """Named in ACCEPTED.json, judged again with this pack, and none of its files changed since?"""
    doc = rj(out / "REJUDGED.json")
    named = [x for x in (rj(ROOT / "ACCEPTED.json") or {}).get("rejudge", []) if x["folder"] == rel_name(out)]
    return bool(doc and len(named) == 1 and doc.get("manifest") == manifest_sha() and named[0]["sha256"] == hashes(out, *named[0]["sha256"])
                and set(named[0]["sha256"]) == {"VOID.json", "episodes.jsonl", CERT}
                and doc.get("sha256") == hashes(out, "VOID.json", "MATCH.json", "episodes.jsonl", CERT))


def wave_side(r):
    """({every wave parameter of one episode}, its fingerprint)"""
    c = r["conditions"]
    parts = {"parameters": c["parameters"]["waves"], "resolved": c["context"]["resolved"]["waves"], "runtime": c["runtime"]["waves"]}
    flat = {"%s.%s" % (p, k): v for p, d in parts.items() for k, v in d.items()}
    flat["world_flow_to_rad"] = c["runtime"]["direction_stratum"]["world_flow_to_rad"]
    return flat, flat.pop("runtime.realisation_sha256")


def same_waves(name, rec, theirs, say):
    """Only the wave fingerprints differ. The same sea up to the last bit of its frequencies?  {"passed": ..., what was found}
    a. every wave parameter equal; b. both fingerprints rebuilt, 64 of 64, and every wave component within 1e-6."""
    try:
        mine, pid = ({k: wave_side(d[k]) for k in sorted(rec)} for d in (rec, theirs))
        first = mine[0, 0][0]
        sea = {k: v for k, v in first.items() if k.startswith(("parameters.", "resolved."))}
        other = {"%d/%d" % k: [i for i in sorted(set(a) | set(pid[k][0])) if a.get(i, "missing") != pid[k][0].get(i, "missing")] for k, (a, _) in mine.items()}
        other = {k: v for k, v in other.items() if v}
        odd = ["%d/%d" % k for k, (a, _) in mine.items() if any(a.get(i, "missing") != v for i, v in sea.items()) or a["runtime.realisation_key"]
               != {"env_index": k[0], "episode_index": k[1], "eval_seed": SEED, "group": "wave"}]
        if other or odd or len(mine) != ENVS or first["parameters.enabled"] is not True or not first["parameters.hs_m"] > 0:
            return {"passed": False, "parameters_different": other, "not_the_sea_of_this_seed": odd}
        request = {"seed": SEED, "parameters": {k[11:]: v for k, v in sea.items() if k.startswith("parameters.")},
                   "resolved": {k[9:]: v for k, v in sea.items() if k.startswith("resolved.")},
                   "world_flow_to_rad": [a["world_flow_to_rad"] for a, _ in mine.values()],
                   "mine": [m for _, m in mine.values()], "pid": [m for _, m in pid.values()]}
    except (KeyError, TypeError, AttributeError) as exc:
        return {"passed": False, "no_wave_record": repr(exc)}
    import run_trial as RT
    RT.gpu_free()                                                        # the drive program is gone and has given its memory back
    out = RUNS / ("WAVES_%s_%s" % (name, stamp()))
    (out / "cwd").mkdir(parents=True)
    new_json(out / "request.json", request)
    say("WAVES rebuilt in", out)
    rc = RT.launch("waves", [sys.executable, "-B", str(CODE / "run" / "wave_rebuild.py"), str(out / "request.json"), str(out / "waves.json")],
                   out, RT.SUB_S)
    got = rj(out / "waves.json")
    need(rc == 0 and got, "the wave rebuild in %s did not finish: no decision on this cell, start the step again" % out)
    passed = got["linux_equals_pid"] == got["windows_equals_this_cell"] == ENVS and set(got["parts"]) == WAVE_PARTS \
        and all(p["over"] == 0 and p["values"] >= ENVS for p in got["parts"].values())
    say("WAVES linux = PID %d, windows = this cell %d of %d, values over 1e-6: %d" % (
        got["linux_equals_pid"], got["windows_equals_this_cell"], ENVS, sum(p["over"] for p in got["parts"].values())))
    return {"passed": passed, "parameters": "%d wave parameters equal in %d episodes" % (len(first), ENVS), "rebuilt": got, "folder": str(out)}


def compare(chain, cell, out, say):
    """The same 64 episodes as PID?  Different: VOID.json, stop."""
    same, doc = scenarios(chain, cell, out, say)
    new_json(out / ("MATCH.json" if same else "VOID.json"), doc)
    if not same:
        raise Refuse("STOP %s: not the scenarios of the PID certificate; tell the controller" % cell["cond"])


def scenarios(chain, cell, out, say):
    """(True, what goes into MATCH.json) or (False, what goes into VOID.json).  All 18 scenario hashes of each episode have to be equal;
    where only `waves` differs, same_waves decides. No outcome is read or printed."""
    rec, head = certificate(out, chain, ENVS)
    pid = json.loads(pid_file(cell).read_text(encoding="utf-8"))
    theirs = {(r["env"], r.get("ep", 0)): r for r in pid["records"]}
    bad = {}
    for k in sorted(set(rec) | set(theirs)):
        a, b = ((d.get(k) or {}).get("scenario_hashes") or {} for d in (rec, theirs))
        items = sorted(i for i in set(a) | set(b) if a.get(i) != b.get(i)) if len(a) == len(b) == 18 else ["not 18 items: %d and %d" % (len(a), len(b))]
        if items:
            bad["%d/%d" % k] = items
    ns = head.get("seed_namespace") or {}
    facts = {"seed": head.get("eval_seed") == SEED, "final-01": (ns.get("purpose"), ns.get("block_id")) == ("final_test", "final-01"),
             "suite": list((head.get("suite_presets") or {}).get("suite") or []) == cell["suite"] == list((pid["header"].get("suite_presets") or {}).get("suite") or []),
             "sa_rule": (head.get("sa_rule") or {}).get("rule") == (pid["header"].get("sa_rule") or {}).get("rule"),
             "referee": (head.get("referee") or {}).get("id") == (pid["header"].get("referee") or {}).get("id")}
    waves = None
    if bad and all(facts.values()) and all(items == ["waves"] for items in bad.values()):
        waves = same_waves("%s_%s" % (chain, cell["cond"]), rec, theirs, say)
    if bad and not (waves and waves["passed"]) or not all(facts.values()):
        say("VOID", cell["cond"], "%d episodes with another scenario, facts %s: this cell does not count, do not look at its outcomes" % (len(bad), facts))
        return False, {"manifest": manifest_sha(), "cell": cell["cond"], "different": bad, "facts": facts, "waves": waves}
    basis = [{k: [(d[k].get("referee_vnext") or {}).get(f) for f in ("direct_run_time_s", "episode_runtime_cap_s")] for k in rec} for d in (rec, theirs)]
    clock = [k for k in rec if any(x != y and (x is None or y is None or abs(x - y) > 1e-6) for x, y in zip(basis[0][k], basis[1][k]))]
    say("SAME SCENARIOS AS PID", cell["cond"], "- waves by parameters and rebuild" if waves else "",
        "- WARNING: direct-run time or old limit differs in %d episodes" % len(clock) if clock else "")
    same = "18 scenario hashes of 64 episodes" if not waves else "17 scenario hashes of 64 episodes; waves by parameters and rebuild"
    return True, {"manifest": manifest_sha(), "chain": chain, "cell": cell["cond"], "pid_sha256": cell["pid_sha256"],
                  "certificate_sha256": sha(out / CERT), "episodes_sha256": sha(out / "episodes.jsonl"),
                  "same": same, "waves": waves, "episodes_with_another_clock_basis": len(clock)}


def rejudge(chain, say):
    """The void cells of this chain that ACCEPTED.json names, compared once more. Their files are only read; no simulator."""
    signed(chain, "REJUDGE")
    old = rj(ROOT / "ACCEPTED.json") or {}
    todo = [x for x in old.get("rejudge", []) if x["chain"] == chain]
    need(todo, "ACCEPTED.json names no void cell of chain %s" % chain)
    import run_trial as RT
    RT.check_bundle()
    for x in todo:
        out, cell = ROOT / x["folder"], next(c for c in cells() if c["cond"] == x["cell"])
        need(set(x["sha256"]) == {"VOID.json", "episodes.jsonl", CERT} and hashes(out, *x["sha256"]) == x["sha256"],
             "the void cell %s is not the one of ACCEPTED.json" % out)
        need(whole("exam_%s_%s" % (chain, x["cell"]), ENVS) == out, "%s is not the run of this cell" % out)
        if rejudged(out):
            say("SKIP", x["cell"], "judged again before")
            continue
        if matched(chain, cell) is None:                                 # else: stopped between the two files
            same, doc = scenarios(chain, cell, out, say)
            if not same:
                new_json(LOGS / ("rejudge_%s_%s.failed_%s.json" % (chain, x["cell"], stamp())), doc)
                raise Refuse("STOP %s stays void; tell the controller" % x["cell"])
            new_json(out / "MATCH.json", doc)
        new_json(out / "REJUDGED.json", {
            "why": x["why"], "decided_by": x["decided_by"], "signature": sign_line(chain, "REJUDGE"), "chain": chain, "cell": x["cell"],
            "manifest_before": old["manifest"], "manifest": manifest_sha(), "sha256": hashes(out, "VOID.json", "MATCH.json", "episodes.jsonl", CERT)})
        need(rejudged(out), "%s: REJUDGED.json does not hold" % out)
        say("REJUDGED", chain, x["cell"], "same scenarios as PID; VOID.json stays")
    return 0


def exam_cell(RT, chain, cell, ledger, say):
    name = "exam_%s_%s" % (chain, cell["cond"])
    if matched(chain, cell):
        say("SKIP", cell["cond"], "complete and compared")
        return

    def run(out):
        plan = RT.plan(LOGS, out, chain, "final-01", "final_test", "final_test", ENVS, cell["suite"], ledger)
        RT.drive(out, plan["command"][2:], cell=plan)

    if whole(name, ENVS) is None:
        may_start(name)
        recorded(chain)                                                  # the recordings, by hash, before every cell
        need({t: f["sha256"] for t, f in RT.use_chain(chain).items()} == chain_shas(chain), "chain %s changed" % chain)
        pid_file(cell)
        RT.gpu_free()
        say("CELL", chain, cell["cond"], *cell["suite"])
    out = one_run(name, ENVS, run, say)
    compare(chain, cell, out, say)
    say("CELL DONE", chain, cell["cond"], out)


def exam(chain, say):
    signed(chain)
    settled_11004(chain)
    need(smoke_ok(chain), "no passed smoke of chain %s with this pack" % chain)
    ledger = gate_ok(chain)["ledger"]
    recorded(chain)
    need(not voids(), "a cell is void: %s" % voids())
    todo = cells()
    for c in todo:
        pid_file(c)
    say("PID certificates OK", len(todo))
    RT = use_chain(chain)
    RT.precheck()
    for i, c in enumerate(todo):
        if i == 2:
            need(all(matched(chain, x) for x in todo[:2]), "still water and all suites have to be complete and compared first")
            say("THE OTHER 44 CELLS ARE OPEN", chain)
        exam_cell(RT, chain, c, ledger, say)
    say("EXAM DONE", chain, "%d cells" % len(todo))
    return 0


# ---- the verdicts under the bing table
def infeasible():
    """{(cond, env)}: current too strong for the boat, the 112 of the PID / MPPI table (safety_bing_20261215\\score_bing.py, labels():
    class a = U sin(max(0, angle - 15 deg)) > 0.3 m/s), from the PID certificates of the current cells."""
    def find(d):
        if isinstance(d, dict):
            v = d.get("direction_stratum")
            if isinstance(v, dict) and "class" in v:
                yield v
            for x in d.values():
                yield from find(x)
        elif isinstance(d, list):
            for x in d:
                yield from find(x)
    speed, out = {"1": .25, "2": .5, "3": 1., "4": 1.5}, set()
    for c in cells():
        if not c["cond"].startswith("cur_D"):
            continue                                                     # elsewhere at most 0.25 m/s: never class a
        for r in json.loads(pid_file(c).read_text(encoding="utf-8"))["records"]:
            cl = next(find(r))["class"]
            phi = 0. if cl in ("head", "following", "ahead", "astern", "bow", "stern") else 90. if "beam" in cl or "cross" in cl else \
                45. if "quarter" in cl or "oblique" in cl or "bow" in cl else None
            need(phi is not None, "unknown current direction %r" % cl)
            if speed[c["cond"][-1]] * math.sin(math.radians(max(0., phi - 15.))) > .3:
                out.add((c["cond"], r["env"]))
    return out


def judge(chain, say):
    need(not voids(), "a cell is void: %s" % voids())
    todo = cells()
    outs = {c["cond"]: matched(chain, c) for c in todo}
    need(all(outs.values()), "chain %s: %d of 46 cells are not complete and compared" % (chain, sum(not v for v in outs.values())))
    dest = RUNS / ("JUDGE_%s_%s" % (chain, stamp()))
    dest.mkdir()
    rows = []
    for cond, out in outs.items():
        want = sha(out / CERT)
        for e in range(ENVS):
            rows.append({"cell": cond, "env": e, "episode": 0, "cert_path": str(out / CERT), "cert_sha256": want,
                         "trace_path": str(out / CERT.replace(".json", ".traces") / ("e%03d_j000.trace.json.gz" % e))})
    with open(dest / "job_list.csv", "x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(dest / "judge.log", "xb") as f:                            # its lines carry the outcomes: this file only
        rc = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(ROOT / "judge" / "bing_trace_job.py"), str(dest / "job_list.csv"),
                             str(dest / "verdicts.csv"), "--decoder-dir", str(CODE / "harbour_sim_tree" / "scripts"), "--cap-s", "21000",
                             "--expect-cells", "46", "--expect-episodes", str(len(rows))], stdin=subprocess.DEVNULL, stdout=f,
                            stderr=subprocess.STDOUT, timeout=21600).returncode
    need(rc == 0, "the judge stopped (rc %s): %s" % (rc, dest / "judge.log"))
    new_json(dest / "table.json", table(dest / "verdicts.csv", chain))
    say("JUDGED", chain, dest)
    return 0


CLASSES = {"on_time": "on_time", "late": "late", "safe_failure": "stopped_safely", "abnormal_manoeuvre_timeout": "stopped_safely",
           "dangerous_terminal": "dangerous"}


def table(verdicts, chain):
    """Counts of the judge's own classes: 2942 episodes (without waves D4 envs 22 and 55, broken starts of PID and MPPI alike) and 2830."""
    broken = {(cond, e) for cond, envs in rj(ROOT / "CELLS.json")["broken_start"].items() for e in envs}
    hopeless, seen, groups, per = infeasible(), set(), {"all": {}, "without_infeasible": {}}, {}
    with open(verdicts, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            k = (r["cell"], int(r["env"]))
            need(k not in seen, "episode %s twice" % (k,))
            seen.add(k)
            if k in broken:
                continue
            for g in [per.setdefault(r["cell"], {}), groups["all"]] + ([] if k in hopeless else [groups["without_infeasible"]]):
                g[r["class"]] = g.get(r["class"], 0) + 1
    need(len(seen) == 46 * ENVS, "%d verdicts, not %d" % (len(seen), 46 * ENVS))
    n = {g: sum(v.values()) for g, v in groups.items()}
    need(n == {"all": 2942, "without_infeasible": 2830}, "episode counts %s, not 2942 and 2830" % n)

    def four(v):
        out = {"on_time": 0, "late": 0, "stopped_safely": 0, "dangerous": 0, "not_judged": 0}
        for c, k in v.items():
            out[CLASSES.get(c, "not_judged")] += k
        return dict(out, n=sum(v.values()))
    return {"chain": chain, "manifest": manifest_sha(), "verdicts_sha256": sha(verdicts), "removed": sorted(map(list, broken)),
            "counts": {g: four(v) for g, v in groups.items()}, "judge_classes": groups, "cells": {c: four(v) for c, v in per.items()}}


def check(chain, say):
    for c in cells():
        pid_file(c)
    RT = use_chain(chain)
    RT.precheck()
    say("CHECK OK", chain, "TO SIGN:", sign_line(chain, "GATE"), "|", sign_line(chain))
    return 0


def work(a, say):
    verify_pack()
    if a.step != "judge":
        why = L.busy()                                                   # before the long file check, and again inside it
        need(why is None, str(why))
    return {"check": check, "smoke": smoke, "gate": gate, "rejudge": rejudge, "exam": exam, "judge": judge}[a.step](a.chain, say)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("check", "smoke", "gate", "rejudge", "exam", "judge"))
    ap.add_argument("--chain", choices=("43", "42"), required=True)
    a = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    tag = "%s_%s" % (a.step, a.chain)
    with open(LOGS / ("%s.%s.log" % (tag, stamp())), "x", encoding="utf-8", buffering=1) as f:
        sys.stdout = sys.stderr = f

        def say(*words):
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *words, flush=True)

        try:
            for k in [k for k in os.environ if k.upper().startswith(("USVBENCH_", "USVB_"))]:
                del os.environ[k]
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                os.environ[k] = "3"
            L.lower()
            rc = work(a, say) or 0
            say("END", tag, "ok" if rc == 0 else "NOT OK (%s)" % rc)
        except SystemExit as exc:
            say("END", tag, "NOT OK:", exc)
            rc = 2
        except BaseException as exc:
            say("END", tag, "NOT OK: %s: %s" % (type(exc).__name__, exc))
            rc = 9
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    return rc


if __name__ == "__main__":
    sys.exit(main())
