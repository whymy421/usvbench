r"""Formal harbour exam, seed 41041, of chain 43OLD on the 4080 (<HOST>): reach 43 and scatter 43 of the finished chain 43 there, and the
OLD docking 43 (D02-DK-BB-43V2Cx3, step 10800) in the place of the new one (DK43S).  Recordings, smoke, gate and all 46 cells there.
(= the launcher of the finished chain 43, with another docking policy.)  <LOCAL>/env\Scripts\python.exe -I -B run_harbour_formal.py <step>;
without a window: start_harbour43old_4080.ps1.  One step at a time, in this order:
  check   all file hashes, tree ids, pools, checks 1 / 3 / 4, the 46 PID certificates, a free machine
  smoke   seed 11002: the chain's three recordings + replay (once, used by every later run), then still water and all suites, 64 episodes
          each. Outcomes neither printed nor counted. The same 64 scenarios as chain 42's smoke on this machine, and memory.
  gate    seed 11001, still water, 128 episodes; 26 successes let the chain into the exam. A threshold only: not for a table.
          Needs the smoke and the gate line in SIGNED.txt.
  exam    seed 41041. Needs the exam line, the smoke and the gate. Still water, all suites, then the other 44 cells. After EVERY cell the
          comparison with the PID certificate (scene_compare.py, wave_rebuild.py on this GPU); one that is not the same: void, everything stops.
          PAUSE.txt beside this file ends the step before the next cell; started again it goes on.
  judge   after all 46 cells: the verdicts under the bing table, by the unchanged program; every row and the table name the machine.  Then
          every cell against the finished exam of chain 43 (CHAIN_43NEW.json, read only): all 18 scenario hashes of all 64 episodes exactly
          equal, and then the pairs, episode by episode, 4 x 4 outcomes (pairs.json, pairs.csv)
  list    RESULTS_<time>.txt: the hashes of everything made here, for the way back
Smoke, gate and exam start only after chain 42 is examined and judged in its own folder on this machine (CHAIN_42.json names folder and pack);
check, smoke, exam and judge also want the finished exam of chain 43 unchanged in its folder,
and only when seed 11004 was never used here: the look of 2026-12-23 and a new look through all names under <LOCAL> at every such step.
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
import scene_compare as S  # noqa: E402

NAME, SEED, ENVS, CHAIN = "HARBFORMAL4080", 41041, 64, "43OLD"
TRAINED = "43"                                           # the training seed of all three: the chain's name inside run_trial.py and splice
MACHINES = {"4080": ("<HOST>", "RTX 4080")}                      # host name, GPU name in the certificates
HOME = r"<LOCAL>/harbour43olddock_4080_20261225"
LOOK = r"<LOCAL>"                                        # where seed 11004 must not turn up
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


def ours(p):
    """The result file `p` when this pack wrote it, else None."""
    doc = rj(p)
    return doc if doc and doc.get("manifest") == manifest_sha() else None


# ---- chain 42 first
def chain_42():
    """{cond: scenarios} of chain 42's smoke on this machine, or a refusal: its 46 cells have to be examined and judged by its own pack. Its
    counts are neither printed nor kept."""
    was = rj(ROOT / "CHAIN_42.json")
    top = Path(was["folder"])
    need((top / "MANIFEST.txt").is_file() and sha(top / "MANIFEST.txt") == was["manifest"], "chain 42's pack is not in %s" % top)
    doc = rj(top / "logs" / "smoke_42.ok.json")
    need(doc and doc.get("manifest") == was["manifest"] and doc.get("machine") == "4080" and set(doc["scenarios"]) == set(SMOKE_CONDS),
         "chain 42 has no passed smoke on this machine")
    for p in sorted((top / "runs").glob("JUDGE_42_*/table.json")):
        t = rj(p) or {}
        if (t.get("manifest"), t.get("chain")) == (was["manifest"], "42") and len(t.get("cells") or {}) == 46 \
                and (p.parent / "verdicts.csv").is_file() and sha(p.parent / "verdicts.csv") == t.get("verdicts_sha256"):
            return doc["scenarios"]
    raise Refuse("REFUSE chain 42 comes first: its 46 cells are not judged yet in %s" % top)


# ---- the finished exam of chain 43 with the new docking
def new_43():
    """The judge's folder of that exam on this machine, or a refusal: its pack, table, verdicts and job list have to be the ones that were
    fetched (CHAIN_43NEW.json). Only read; nothing of it is printed."""
    was = rj(ROOT / "CHAIN_43NEW.json")
    top = Path(was["folder"])
    need((top / "MANIFEST.txt").is_file() and sha(top / "MANIFEST.txt") == was["manifest"], "the pack of the finished chain 43 is not in %s" % top)
    done = top / "runs" / was["judge"]
    need(all((done / n).is_file() and sha(done / n) == s for n, s in was["files"].items()), "the verdicts of the finished chain 43 changed: %s" % done)
    return done


# ---- seed 11004 (the new docking policy of this chain is allowed only when it was never used)
def look(top):
    """Every name under `top` (files and folders, hidden ones too; a link's own name, not what is behind it), in the form of the look of
    2026-12-23. Names only, no file is opened."""
    t0, n, hits, unreadable, todo = time.time(), 0, [], [], ["\\\\?\\" + str(top)]
    while todo:
        folder = todo.pop()
        try:
            with os.scandir(folder) as it:
                for e in it:
                    n += 1
                    if "11004" in e.name:
                        hits.append("HIT 1|-|" + e.path[4:])
                    if e.is_dir(follow_symlinks=False) and not e.stat(follow_symlinks=False).st_file_attributes & 0x400:
                        todo.append(e.path)
        except OSError:
            unreadable.append("UNREADABLE " + folder[4:])
    r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=120, creationflags=0x08000000)
    return ["HOST " + socket.gethostname(), "GPU " + "; ".join(r.stdout.split("\n")).strip("; "), "UTC " + stamp()] + hits + unreadable + [
        "CHECKED %d names under %s, %d with 11004, %d unreadable, %d s" % (n, top, len(hits), len(unreadable), time.time() - t0)]


def settled_11004(say):
    """The look of 2026-12-23 (in MANIFEST.txt) and one made now, by the same rule. SEED_CHECK_ACCEPTED.txt: only the controller's line
    UNREADABLE ACCEPTED <n>, as before."""
    why = checked_4080(lines(ROOT / "SEED_CHECK_20261223.txt"))
    need(why is None, "the look of 2026-12-23: %s" % why)
    rows = look(LOOK)
    new_file(LOGS / ("seed_check_%s.txt" % stamp()), "\n".join(rows) + "\n")
    why = checked_4080(rows + [x for x in lines(ROOT / "SEED_CHECK_ACCEPTED.txt") if x.startswith("UNREADABLE ACCEPTED ")])
    say(rows[-1])
    need(why is None, "the look now: %s" % why)


def checked_4080(rows):
    """None when `rows` (a look through the names) says that the 4080 never had seed 11004; else what is wrong."""
    if not rows:
        return "11004 is not settled: no look"
    host = [x[5:].strip() for x in rows if x.startswith("HOST ")]
    gpu = [x for x in rows if x.startswith("GPU ")]
    done = [re.fullmatch(r"CHECKED (\d+) names under <LOCAL>, (\d+) with 11004, (\d+) unreadable, \d+ s", x) for x in rows]
    done = [m for m in done if m]
    if len(host) != 1 or host[0].upper() != MACHINES["4080"][0] or len(gpu) != 1 or "4080" not in gpu[0]:
        return "the check was not run on the 4080: %s %s" % (host, gpu)
    if len(done) != 1:
        return "the check did not finish"
    names, hits, unreadable = (int(v) for v in done[0].groups())
    if names < 1000:
        return "only %d names seen: not a real look" % names
    seen = [x[4:].split("|", 2) for x in rows if x.startswith("HIT ")]
    if len(seen) != hits:
        return "%d hits announced, %d listed" % (hits, len(seen))
    # agent_11004.pt = a training step that happens to have this number; 11004 inside a longer number (T110041Z) = a time, not the seed
    real = [x[-1] for x in seen if len(x) != 3 or not re.fullmatch(r"agent_11004(\.\w+)*", x[2].split("\\")[-1])
            and re.search(r"(?<![0-9])11004(?![0-9])", x[2])]
    if real:
        return "11004 was found on the 4080: the controller decides: %s" % real[:5]
    if unreadable and "UNREADABLE ACCEPTED %d" % unreadable not in rows:
        return "%d folders were not readable: the controller decides (line UNREADABLE ACCEPTED %d)" % (unreadable, unreadable)
    return None


# ---- certificates
def machine_of(head):
    r = head.get("runtime") or {}
    return next((m for m, (host, gpu) in MACHINES.items() if str(r.get("hostname")).upper() == host and gpu in str(r.get("gpu_name"))), None)


def same_programs(head):
    """The harbour tree and the eight versions (RE-1) as the certificate itself names them."""
    want = rj(ROOT / "bundle_pins.json")["trees"]["wamv_scale_20261221/trial_ab/harbour_sim_tree"]
    r = (head.get("runtime") or {}).get("reference_environment") or {}
    return (head.get("code") or {}).get("code_tree_sha256") == want and r.get("match") is True


# ---- what is examined
def chain_shas(chain):
    """{task: checkpoint sha256} of one chain, from CHAINS.json (the filled checkpoint list the signature names)."""
    doc = (rj(ROOT / "CHAINS.json") or {}).get("chains", {}).get(chain)
    need(doc and set(doc) == set(SEGMENTS), "chain %s is not in CHAINS.json" % chain)
    need({p["training_seed"] for p in doc.values()} == {int(TRAINED)}, "chain %s: not one training seed for all three segments" % chain)
    return {t: doc[t]["checkpoint_sha256"] for t in SEGMENTS}


def use_chain(chain):
    import run_trial as RT
    got = {t: f["sha256"] for t, f in RT.use_chain(TRAINED).items()}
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
    p = ROOT / cell["pid_certificate"]
    need(p.is_file() and sha(p) == cell["pid_sha256"], "the PID certificate of %s is missing or changed" % cell["cond"])
    return p


# ---- signature
def sign_line(chain, what="EXAM"):
    """What the controller puts into SIGNED.txt, on the 4080: EXAM = seed 41041, 46 cells; GATE = seed 11001."""
    return "%s CHAIN %s %s SIGNED %s %s DOCKING %s" % (NAME, chain, what, manifest_sha(), sha(ROOT / "CHAINS.json"), chain_shas(chain)["docking"])


def signed(chain, what="EXAM"):
    need(sign_line(chain, what) in lines(ROOT / "SIGNED.txt"), "SIGNED.txt has no line: " + sign_line(chain, what))


# ---- one run = one name (smoke_43OLD_calm, gate_43OLD, exam_43OLD_waves_D4 ...), one folder per try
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
    new_json(LOGS / ("%s.try_%s.json" % (name, out.name[-16:])), {"name": name, "machine": "4080", "out": str(out)})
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
    need(all(r.get("chain_sha256") == three and str(r.get("chain")) == TRAINED for r in rows), "%s: not driven by the three checkpoints of chain %s" % (out, chain))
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
    """Every program in the last folder of this name stayed under 9940 MB committed (local4090's samples, *.use.csv, one per 10 s);
    else the gate and the exam are locked for this pack."""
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
    return [n for n, d in docs.items() if not d or d["manifest"] == manifest_sha() and d["chain"] == chain]


def smoke_part(chain):
    doc = ours(LOGS / ("smoke_%s.ok.json" % chain))
    return doc if doc and set(doc["scenarios"]) == set(SMOKE_CONDS) else None


def smoke_ok(chain):
    """This chain is through and never was above the memory line."""
    return smoke_part(chain) is not None and not over_memory(chain)


def smoke(chain, say):
    first = chain_42()
    new_43()
    settled_11004(say)
    need(not over_memory(chain), "the smoke of chain %s went above the memory line: %s; the controller decides, a new pack is needed"
         % (chain, over_memory(chain)))
    need(not smoke_part(chain), "chain %s has passed its smoke" % chain)
    RT = use_chain(chain)
    RT.precheck()
    scenes = {}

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
        rec, head = certificate(out, chain, ENVS)
        need(machine_of(head) == "4080" and same_programs(head), "%s: not this machine, tree or versions in the certificate" % out)
        if cond == "calm":                                               # the check the gate's certificate will have to pass, tried here
            RT.child("VALID", {"mode": "validate", "certificate": str(out / CERT)}, LOGS)
        scenes[cond] = {"%d/%d" % k: r["scenario_hashes"] for k, r in sorted(rec.items())}
    need(scenes == first, "the smoke scenarios are not those of chain 42: stop, tell the controller")
    new_json(LOGS / ("smoke_%s.ok.json" % chain), {"manifest": manifest_sha(), "machine": "4080", "scenarios": scenes})
    say("SMOKE PASSED (outcomes not counted)", chain, "- same scenarios as chain 42")
    return 0


# ---- the gate
def gate_file(chain):
    return LOGS / ("gate_%s.json" % chain)


def gate(chain, say):
    signed(chain, "GATE")
    chain_42()
    settled_11004(say)
    need(smoke_ok(chain), "no passed smoke of chain %s with this pack" % chain)
    need(not gate_file(chain).exists(), "chain %s has its gate result; it is not repeated" % chain)
    RT = use_chain(chain)
    recorded(chain)
    name = "gate_%s" % chain

    def run(out):
        cell = RT.plan(LOGS, out, TRAINED, "selection-gate-01", "selection", "selection", GATE_EPISODES, [])
        RT.drive(out, cell["command"][2:], rounds=2, cell=cell)

    if whole(name, GATE_EPISODES) is None:
        may_start(name)
        RT.precheck()
    out = one_run(name, GATE_EPISODES, run, say)
    rec, head = certificate(out, chain, GATE_EPISODES)
    three = chain_shas(chain)
    need(head["eval_seed"] == 11001 and head["checkpoint"]["sha256"] == three["reach"] and machine_of(head) == "4080" and same_programs(head),
         "%s is not the gate run of chain %s" % (out, chain))
    ledger = out / "gate_ledger.json"
    if ledger.exists():                                                  # a stop between the ledger and gate_<chain>.json
        ledger = out / ("gate_ledger_%s.json" % stamp())
    got = RT.child("LEDGER", {"mode": "ledger", "certificate": str(out / CERT), "seed": int(TRAINED), "chain_sha256": three, "out": str(ledger),
                              "training_record": str(ROOT / rj(ROOT / "CHAINS.json")["chains"][chain]["reach"]["training_record"])}, LOGS)
    ok = sum(1 for r in rec.values() if r["success"] is True)
    need(got["successes"] == ok and got["needed"] == GATE_NEEDED and got["episodes"] == GATE_EPISODES, "the ledger counts %s, the certificate %d" % (got, ok))
    passed = ok >= GATE_NEEDED and got["verdict"] == "pass" and got["delivered"] == [[int(TRAINED), three["reach"], "pass"]]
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
    """(folder, machine) of this cell when it is complete and was compared, else None; a changed file is a refusal."""
    out = whole("exam_%s_%s" % (chain, cell["cond"]), ENVS)
    doc = rj(out / "MATCH.json") if out else None
    if not doc:
        return None
    need(ours(out / "MATCH.json") and doc["machine"] == "4080" and doc["pid_sha256"] == cell["pid_sha256"] and doc["certificate_sha256"] == sha(out / CERT)
         and doc["episodes_sha256"] == sha(out / "episodes.jsonl"), "the finished cell %s changed after its comparison" % out)
    return out, "4080"


def voids():
    """The void cells: one stops everything."""
    return [str(p) for p in RUNS.glob("exam_*/VOID.json")]


def compare(chain, cell, out, say):
    """The same 64 episodes as PID?  Different, or no way to tell: VOID.json, stop."""
    same, doc = scenarios(chain, cell, out, "4080", say)
    new_json(out / ("MATCH.json" if same else "VOID.json"), doc)
    if not same:
        raise Refuse("STOP %s: %s; tell the controller" % (cell["cond"], "not the scenarios of the PID certificate" if doc["verdict"] == "NOT THE SAME"
                                                            else "cannot be compared with the PID certificate"))


def scenarios(chain, cell, out, machine, say):
    """(True, what goes into MATCH.json) or (False, what goes into VOID.json).  All 18 scenario hashes of each episode are compared; where one
    differs, the numbers behind it decide (scene_compare.py, wave_rebuild.py). No outcome is read or printed."""
    rec, head = certificate(out, chain, ENVS)
    pid = json.loads(pid_file(cell).read_text(encoding="utf-8"))
    theirs = {(r["env"], r.get("ep", 0)): r for r in pid["records"]}
    bad, f = {}, S.Found()
    for k in sorted(set(rec) | set(theirs)):
        a, b = ((d.get(k) or {}).get("scenario_hashes") or {} for d in (rec, theirs))
        items = sorted(i for i in set(a) | set(b) if a.get(i) != b.get(i)) if len(a) == len(b) == 18 else ["not 18 items: %d and %d" % (len(a), len(b))]
        if items:
            bad["%d/%d" % k] = items
    ns = head.get("seed_namespace") or {}
    facts = {"seed": head.get("eval_seed") == SEED, "final-01": (ns.get("purpose"), ns.get("block_id")) == ("final_test", "final-01"),
             "suite": list((head.get("suite_presets") or {}).get("suite") or []) == cell["suite"] == list((pid["header"].get("suite_presets") or {}).get("suite") or []),
             "sa_rule": (head.get("sa_rule") or {}).get("rule") == (pid["header"].get("sa_rule") or {}).get("rule"),
             "referee": (head.get("referee") or {}).get("id") == (pid["header"].get("referee") or {}).get("id"),
             "header": S.header(head) == S.header(pid["header"]), "machine": machine_of(head) == machine, "tree and versions": same_programs(head)}
    P = S.load_pairing(CODE / "harbour_sim_tree")
    try:
        for k in sorted(set(rec) & set(theirs)):
            f.settings(k, rec[k], theirs[k], SEED)
            f.items(P, k, rec[k], theirs[k], bad.get("%d/%d" % k, []))
    except (KeyError, TypeError, AttributeError) as exc:
        f.cannot.append("a record has not the expected form: %r" % exc)
    where = {}
    for k, items in bad.items():
        for i in items:
            where.setdefault(i, []).append(k)
    f.cannot += ["%s: %d episodes have another fingerprint and there is no way to open it" % (i, len(v)) for i, v in sorted(where.items())
                 if i not in P.CONDITION_PRIMITIVES and i not in S.PLACES]
    f.wrong += ["%s is not what it has to be" % n for n, ok in facts.items() if not ok]
    rebuilt = None
    if not f.wrong and not f.cannot and ("waves" in where or set(where) & set(S.PLACES)):
        rebuilt = rebuild("%s_%s" % (chain, cell["cond"]), rec, theirs, where, f, say)
    seen = {"different_fingerprints": {i: len(v) for i, v in sorted(where.items())}, "largest_differences": f.largest, "rebuilt": rebuilt}
    if f.wrong or f.cannot:
        verdict = "NOT THE SAME" if f.wrong else "CANNOT COMPARE"
        say("VOID", cell["cond"], verdict, "%d and %d reasons; %d episodes with another fingerprint: this cell does not count, do not look at its outcomes"
            % (len(f.wrong), len(f.cannot), len(bad)), *(f.wrong + f.cannot)[:3])
        return False, dict(seen, manifest=manifest_sha(), machine=machine, cell=cell["cond"], verdict=verdict, different=bad, facts=facts,
                           not_the_same=f.wrong[:60], cannot_compare=f.cannot[:60], reasons=[len(f.wrong), len(f.cannot)])
    basis = [{k: [(d[k].get("referee_vnext") or {}).get(q) for q in ("direct_run_time_s", "episode_runtime_cap_s")] for k in rec} for d in (rec, theirs)]
    clock = [k for k in rec if any(x != y and (x is None or y is None or abs(x - y) > 1e-6) for x, y in zip(basis[0][k], basis[1][k]))]
    say("SAME SCENARIOS AS PID", cell["cond"], "- opened: %s" % seen["different_fingerprints"] if where else "",
        "- WARNING: direct-run time or old limit differs in %d episodes" % len(clock) if clock else "")
    return True, dict(seen, manifest=manifest_sha(), machine=machine, chain=chain, cell=cell["cond"], pid_sha256=cell["pid_sha256"],
                      certificate_sha256=sha(out / CERT), episodes_sha256=sha(out / "episodes.jsonl"), episodes_with_another_clock_basis=len(clock),
                      same="18 scenario hashes of 64 episodes" if not where else "settings and unopened hashes exactly, the numbers behind the other hashes within 1e-6")


def rebuild(name, rec, theirs, where, f, say):
    """The waves and the places whose fingerprints differ, rebuilt for both sides in a program of its own; what it finds goes into `f`."""
    keys, request = sorted(rec), {}
    try:
        if "waves" in where:
            one = {who: [{"parameters": d[k]["conditions"]["parameters"]["waves"], "resolved": d[k]["conditions"]["context"]["resolved"]["waves"]}
                         for k in keys] for who, d in (("mine", rec), ("pid", theirs))}
            p = one["mine"][0]
            if any(x != p for x in one["mine"] + one["pid"]) or p["parameters"]["enabled"] is not True or not p["parameters"]["hs_m"] > 0:
                f.cannot.append("waves: not one sea state for all episodes of both certificates")
                return None
            rt = {who: [d[k]["conditions"]["runtime"] for k in keys] for who, d in (("mine", rec), ("pid", theirs))}
            request["waves"] = dict(p, seed=SEED, world_flow_to_rad={w: [r["direction_stratum"]["world_flow_to_rad"] for r in v] for w, v in rt.items()},
                                    **{w: [r["waves"]["realisation_sha256"] for r in v] for w, v in rt.items()})
        items = {i: {who: {k.split("/")[0]: d[tuple(map(int, k.split("/")))]["scenario_hashes"][i] for k in where[i]}
                     for who, d in (("mine", rec), ("pid", theirs))} for i in S.PLACES if i in where}
        if items:
            c, vessel = S.contract(rec[keys[0]]), rec[keys[0]]["conditions"]["context"]["vehicle"]
            if any(S.contract(rec[k]) != c for k in keys) or None in c.values():
                f.cannot.append("places: no single tier and start phase in the records")
                return None
            request["places"] = dict(c, vessel=vessel, seed=SEED, items=items)
    except (KeyError, TypeError, AttributeError) as exc:
        f.cannot.append("nothing to rebuild from: %r" % exc)
        return None
    import run_trial as RT
    RT.gpu_free()                                                        # the drive program is gone and has given its memory back
    out = RUNS / ("WAVES_%s_%s" % (name, stamp()))
    (out / "cwd").mkdir(parents=True)
    new_json(out / "request.json", request)
    say("REBUILD", *sorted(request), "in", out)
    rc = RT.launch("waves", [sys.executable, "-B", str(CODE / "run" / "wave_rebuild.py"), str(out / "request.json"), str(out / "waves.json")],
                   out, RT.SUB_S)
    got = rj(out / "waves.json")
    need(rc == 0 and got and set(got) == set(request), "the rebuild in %s did not finish: no decision on this cell, start the step again" % out)
    if "waves" in got:
        w = got["waves"]
        say("WAVES linux = PID %d, windows = this cell %d of %d, values over 1e-6: %d" % (
            w["linux_equals_pid"], w["windows_equals_this_cell"], ENVS, sum(p["over"] for p in w["parts"].values())))
        if not w["linux_equals_pid"] == w["windows_equals_this_cell"] == ENVS or set(w["parts"]) != WAVE_PARTS or any(p["values"] < ENVS for p in w["parts"].values()):
            f.cannot.append("waves: the rebuilt seas do not give both fingerprints, 64 of 64")
        f.wrong += ["waves %s: %d numbers differ by more than 1e-6, up to %.3g" % (q, p["over"], p["max_abs"]) for q, p in w["parts"].items() if p["over"]]
    for i, p in got.get("places", {}).items():
        say("PLACE", i, "PID found %d, this cell found %d of %d" % (p["pid_found"], p["mine_found"], p["episodes"]))
        if not p["pid_found"] == p["mine_found"] == p["episodes"] == len(where[i]) or not p["difference"]:
            f.cannot.append("%s: the rebuilt numbers do not give both fingerprints in all %d episodes" % (i, len(where[i])))
        elif p["difference"]["over"]:
            f.wrong.append("%s: %d numbers differ by more than 1e-6, up to %.3g" % (i, p["difference"]["over"], p["difference"]["max_abs"]))
    if set(got.get("places", {})) != set(items):
        f.cannot.append("places: not every item was rebuilt")
    return dict(got, folder=str(out))


def exam_cell(RT, chain, cell, ledger, say):
    name = "exam_%s_%s" % (chain, cell["cond"])
    if matched(chain, cell):
        say("SKIP", cell["cond"], "complete and compared")
        return

    def run(out):
        plan = RT.plan(LOGS, out, TRAINED, "final-01", "final_test", "final_test", ENVS, cell["suite"], ledger)
        RT.drive(out, plan["command"][2:], cell=plan)

    if whole(name, ENVS) is None:
        may_start(name)
        recorded(chain)                                                  # the recordings, by hash, before every cell
        need({t: f["sha256"] for t, f in RT.use_chain(TRAINED).items()} == chain_shas(chain), "chain %s changed" % chain)
        pid_file(cell)
        RT.gpu_free()
        say("CELL", chain, cell["cond"], *cell["suite"])
    out = one_run(name, ENVS, run, say)
    compare(chain, cell, out, say)
    say("CELL DONE", chain, cell["cond"], out)


def exam(chain, say):
    signed(chain)
    chain_42()
    new_43()
    settled_11004(say)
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
        if (ROOT / "PAUSE.txt").exists():
            say("PAUSED before", c["cond"], "- rename PAUSE.txt and start the step again")
            return 5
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
    new_43()
    todo = cells()
    outs = {c["cond"]: matched(chain, c) for c in todo}                  # {cond: (folder, machine)}
    need(all(outs.values()), "chain %s: %d of 46 cells are not complete and compared" % (chain, sum(not v for v in outs.values())))
    dest = RUNS / ("JUDGE_%s_%s" % (chain, stamp()))
    dest.mkdir()
    rows = []
    for cond, (out, _) in outs.items():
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
                            stderr=subprocess.STDOUT, timeout=21600, creationflags=0x08000000).returncode
    need(rc == 0, "the judge stopped (rc %s): %s" % (rc, dest / "judge.log"))
    where = {cond: machine for cond, (_, machine) in outs.items()}
    new_json(dest / "table.json", table(dest / "verdicts.csv", chain, where))
    with open(dest / "verdicts.csv", encoding="utf-8", newline="") as f, open(dest / "verdicts_with_machine.csv", "x", encoding="utf-8", newline="") as g:
        r = csv.DictReader(f)
        w = csv.DictWriter(g, ["machine"] + r.fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(dict(x, machine=where[x["cell"]]) for x in r)
    say("JUDGED", chain, dest)
    same = against_43(outs, dest, say)
    listing(chain, say)
    return 0 if same else 6


def against_43(outs, dest, say):
    """Every cell against the finished exam of chain 43 with the new docking: the same 64 episodes? Same machine and programs, so all 18 scenario
    hashes have to be exactly equal. Then pairs.json (4 x 4: rows = the old docking, columns = the new one) and pairs.csv, by the judge's
    classes. When one episode is another one: no pairs, not_the_same_as_43.json, the controller decides; the verdicts stay. No outcome is printed."""
    done, other = new_43(), {}
    with open(done / "job_list.csv", encoding="utf-8", newline="") as f:
        theirs = {r["cell"]: (Path(r["cert_path"]), r["cert_sha256"]) for r in csv.DictReader(f)}
    need(set(theirs) == set(outs), "the finished chain 43 has other cells")
    for cond, (out, _) in outs.items():
        p, want = theirs[cond]
        need(p.is_file() and sha(p) == want, "the certificate of the finished chain 43 is missing or changed: %s" % p)
        a, b = ({(r["env"], r.get("ep", 0)): r.get("scenario_hashes") for r in rj(q)["records"]} for q in (out / CERT, p))
        bad = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) or len(a.get(k) or {}) != 18)
        if bad or len(a) != ENVS:
            other[cond] = {"%d/%d" % k: sorted(i for i in set(a.get(k) or {}) | set(b.get(k) or {}) if (a.get(k) or {}).get(i) != (b.get(k) or {}).get(i))
                           for k in bad}
    if other:
        new_json(dest / "not_the_same_as_43.json", {"manifest": manifest_sha(), "compared_with": str(done), "different": other})
        say("NOT THE SAME EPISODES as the finished chain 43 in", *other, "- no pairs; tell the controller")
        return False
    say("SAME EPISODES as the finished chain 43:", len(outs), "cells")
    pairs(dest, done, say)
    return True


def pairs(dest, done, say):
    """pairs.csv: one row per episode, both outcomes; pairs.json: the 4 x 4 counts, together and by cell. The same episodes as in the tables."""
    def classes(p):
        with open(p, encoding="utf-8", newline="") as f:
            return {(r["cell"], int(r["env"])): CLASSES.get(r["class"], "not_judged") for r in csv.DictReader(f)}
    old, new, hopeless = classes(dest / "verdicts.csv"), classes(done / "verdicts.csv"), infeasible()
    broken = {(cond, e) for cond, envs in rj(ROOT / "CELLS.json")["broken_start"].items() for e in envs}
    need(set(old) == set(new) and len(old) == 46 * ENVS, "the two verdict lists do not name the same %d episodes" % (46 * ENVS))
    kinds = ["on_time", "late", "stopped_safely", "dangerous"] + (["not_judged"] if "not_judged" in set(old.values()) | set(new.values()) else [])

    def grid(keys):
        return {a: {b: sum(1 for k in keys if (old[k], new[k]) == (a, b)) for b in kinds} for a in kinds}
    keys = [k for k in old if k not in broken]
    groups = {"all": keys, "without_infeasible": [k for k in keys if k not in hopeless]}
    need([len(v) for v in groups.values()] == [2942, 2830], "episode counts %s, not 2942 and 2830" % [len(v) for v in groups.values()])
    new_json(dest / "pairs.json", {"rows": "this chain, docking 43 old", "columns": "the finished chain 43, docking 43 new", "manifest": manifest_sha(),
                                   "verdicts_sha256": sha(dest / "verdicts.csv"), "their_verdicts_sha256": sha(done / "verdicts.csv"),
                                   "groups": {g: {"n": len(v), "pairs": grid(v)} for g, v in groups.items()},
                                   "cells": {c: grid([k for k in keys if k[0] == c]) for c in dict.fromkeys(k[0] for k in keys)}})
    with open(dest / "pairs.csv", "x", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["cell", "env", "docking_old", "docking_new", "infeasible"])
        w.writerows([*k, old[k], new[k], int(k in hopeless)] for k in keys)
    say("PAIRED", len(keys), "episodes in", dest / "pairs.json")


CLASSES = {"on_time": "on_time", "late": "late", "safe_failure": "stopped_safely", "abnormal_manoeuvre_timeout": "stopped_safely",
           "dangerous_terminal": "dangerous"}


def table(verdicts, chain, where):
    """Counts of the judge's own classes, each cell with its machine: 2942 episodes (without waves D4 envs 22 and 55, broken starts of PID and MPPI alike) and 2830."""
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
            "counts": {g: four(v) for g, v in groups.items()}, "judge_classes": groups, "cells": {c: dict(four(v), machine=where[c]) for c, v in per.items()}}


def check(chain, say):
    new_43()
    for c in cells():
        pid_file(c)
    RT = use_chain(chain)
    RT.precheck()
    say("CHECK OK", chain, "TO SIGN:", sign_line(chain, "GATE"), "|", sign_line(chain))
    return 0


def listing(chain, say):
    """sha256, size and name of everything made here (the running log is still open and stays out)."""
    mine = Path(sys.stdout.name).resolve() if sys.stdout is not sys.__stdout__ else None
    files = [p for d in (RUNS, LOGS) for p in sorted(d.rglob("*")) if p.is_file() and p.resolve() != mine]
    out = ROOT / ("RESULTS_%s.txt" % stamp())
    new_file(out, "".join("%s  %d  %s\n" % (sha(p), p.stat().st_size, os.path.relpath(p, ROOT).replace("\\", "/")) for p in files))
    say("LISTED", len(files), "files in", out)
    return 0


def work(a, say):
    need(socket.gethostname().upper() == MACHINES["4080"][0] and str(ROOT).lower() == HOME.lower(), "this pack runs on the 4080 in %s only" % HOME)
    verify_pack()
    if a.step not in ("judge", "list"):
        why = L.busy()                                                   # before the long file check, and again inside it
        need(why is None, str(why))
    return {"check": check, "smoke": smoke, "gate": gate, "exam": exam, "judge": judge, "list": listing}[a.step](CHAIN, say)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("check", "smoke", "gate", "exam", "judge", "list"))
    a = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    tag = "%s_%s" % (a.step, CHAIN)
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
