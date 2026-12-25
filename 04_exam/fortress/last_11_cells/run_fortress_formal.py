r"""Formal exam of the small boat's fortress: reach policy 43 for the whole course (kind B), 46 cells, seed 41041, on the 4080 (sheet RUN20261224-21).
<LOCAL>/env\Scripts\python.exe -I -B run_fortress_formal.py <step>;  without a window: start_formal_4080.ps1.  One step at a time, in this order:
  check   file hashes, code tree, question sets, the relay files = those of pack ee3534e0, the 46 PID certificates, the time an episode may run
          against the paper's limit in every cell; prints the lines to sign
  smoke   seed 11002, calm and all suites, 64 episodes each, outcomes neither printed nor counted: the same scenes as the diagnosis, the inputs,
          the scene and sea rebuild on this machine, memory
  gate    seed 11001, calm, 128 episodes (two per boat). The program's own release line: at least 26 of 128. Needs its two signed lines
  exam    seed 41041, the 46 cells. Refused unless signed, the smoke is passed, the pass exam (40 of 64) AND the gate (26 of 128) are passed, and no
          cell would run shorter than the paper's limit. After EVERY cell the comparison with PID's certificate: the same 64 episodes?
          PAUSE.txt beside this file ends the step before the next cell; started again it goes on
  judge   the 46 cells under the paper's table (2397dd92) by the unchanged judge; beside it the count by the referee in the certificates (5.4), named
          as such; the table of crash places
  list    RESULTS_<time>.txt: the hashes of everything made here, for the way back
A run that stopped without one finished episode may be repeated once, after RETRY_<name>.txt names the cause ("CAUSE: ...", and after a memory stop
also the controller's "RELEASED <sha256 of MANIFEST.txt>").  A run with any finished episode is never repeated.
No outcome is printed before the judge step.  Deletes nothing, overwrites nothing."""
import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seg2_common as C  # noqa: E402   (unchanged: hashes, GPU and memory check, child process with memory watch)
import scene_compare as S  # noqa: E402

SHEET, LOG, HOME, HOST, GPU = "RUN20261224-21", "formal.log", r"<LOCAL>/fortress_formal46_20261224", "<HOST>", "RTX 4080"
C.ZIP, C.CODE, C.LIMIT_S = "tree_splice_ed7bced.zip", "9f9bdc3f5387bbe144f5488c7fe4704dfac806aefece444e9e42bdd41420d1c5", 3600
ROOT = C.HERE
SEED, ENVS, CELLS, TIER, VESSEL, TASK = 41041, 64, 46, 2, "blueboat_v2", "journal:fortress"
POLICY = ("reach43_agent_32000.pt", "761066a9559ca1f75cdcbdb4ad89d17ffefb7a21eb219265f2130c918559f145", 43)
RELAY = "ee3534e0dd7a2f0580888f071b51135ce4eee37ed7f84d18c573aa22f7b80fd3"          # MANIFEST of the pack that was diagnosed and took the pass exam
# 2026-12-24, by the controller: exam_pbias_D2 was stopped twice by the memory of the machine with no finished episode and may be run once more.
# What pack EARLIER made (smoke, gate, 35 finished cells) stays valid: this pack differs from it in this file alone.
EARLIER, THIRD_TRY = "af2fe5a66f38d745e62f95666e89a5d17144c4e3a8d74450d4ac427cc6098c1d", "exam_pbias_D2"
RELAY_FILES = ("whole_run.py", "whole_points.py", "point_run.py", "follow_line.py", "seg2_common.py", "tree_splice_ed7bced.zip", "reach43_agent_32000.pt",
               "fortress__blueboat_v2__seed11001.json.gz", "fortress__blueboat_v2__seed11002.json.gz")
PASS_FILE, PASS_LINE = Path(r"<LOCAL>/fortress_relay_whole_20261224\PASS_RESULT.json"), 40
GATE_EPISODES, GATE_LINE = 128, 26
BLOCKS = {"smoke": (11002, "selection-02", "selection"), "gate": (11001, "selection-gate-01", "selection"), "cell": (SEED, "final-01", "final_test")}
SMOKE_CONDS = ("calm", "allsuites_no_intruder")
REFERENCE = "reference/diag_B_11002_certificate.json"
CERT, TRACES = "x_NOT_a_policy_certificate.json", "x_NOT_a_policy_certificate.traces"
PAPER = ("judge/referee_kext_bing_v1.json", "2397dd92547b63967a5e48c91682e87351aee39e6ff08e742bb437e34ae99a5a")
ITEMS, TICK_S = 17, 1.0 / 60.0                                               # fingerprints of a fortress episode; one control tick
WAVE_PARTS = {"amplitude", "phase", "direction", "freqs", "k", "omega"}
FIVE4 = "second count, by the referee written in the certificates (5.4 x the direct run in every cell); not the paper's count"
OWN_ENVIRONMENT = C.environment
need = C.need


def runs():
    return ROOT / "runs"


def logs():
    return ROOT / "logs"


def say(*words):
    C.say(LOG, " ".join(str(w) for w in words))


def rj(p):
    try:
        return C.rj(p)
    except (OSError, ValueError):
        return None


def stamp():
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def manifest_sha():
    return C.sha(ROOT / "MANIFEST.txt")


def lines(p):
    """The stripped lines of a small text file, whichever way PowerShell wrote it; [] when it is missing."""
    if not Path(p).is_file():
        return []
    raw = Path(p).read_bytes()
    text = raw.decode("utf-16", "replace") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig", "replace")
    return [x.strip() for x in text.splitlines() if x.strip()]


def ours(p):
    """The result file `p` when this pack wrote it, else None."""
    doc = rj(p)
    return doc if doc and doc.get("manifest") in (manifest_sha(), EARLIER) else None


# ---------------------------------------------------------------- what must be right before anything runs
def cells():
    doc = rj(ROOT / "CELLS.json")
    need(doc and doc["seed"] == SEED and len(doc["cells"]) == CELLS == len({c["cond"] for c in doc["cells"]}), "CELLS.json does not list %d cells" % CELLS)
    need(tuple(c["cond"] for c in doc["cells"][:2]) == SMOKE_CONDS, "CELLS.json does not begin with %s" % (SMOKE_CONDS,))
    return doc["cells"]


def broken():
    """Episodes that sink at the first tick for every controller: out of the counts, as for PID and MPPI (envs 14 and 47 of waves D4)."""
    return {(cond, e) for cond, envs in rj(ROOT / "CELLS.json")["broken_start"].items() for e in envs}


def pid(cell):
    p = ROOT / cell["pid_certificate"]
    need(p.is_file() and C.sha(p) == cell["pid_sha256"], "the PID certificate of %s is missing or changed" % cell["cond"])
    return C.rj(p)


def pool(seed):
    return "fortress__%s__seed%d.json.gz" % (VESSEL, seed)


def verify():
    C.FILES = len(lines(ROOT / "MANIFEST.txt"))
    C.verify_pack()
    old = ROOT / "reference" / "relay_MANIFEST_ee3534e0.txt"
    need(C.sha(old) == RELAY, "the list of the relay pack is not that of %s" % RELAY[:8])
    was = dict(reversed(x.split("  ", 1)) for x in old.read_text(encoding="utf-8").splitlines() if x)
    for name in RELAY_FILES:
        need(was[name] == C.sha(ROOT / name), "%s is not the file of the pass exam" % name)
    need(C.sha(ROOT / POLICY[0]) == POLICY[1], "policy %s" % POLICY[0])
    tree = C.verify_tree()
    pins = C.rj(tree / "tasks" / "hazard_nav" / "d7_pools" / "MANIFEST.json")["seeds"]
    for seed, _, _ in BLOCKS.values():
        need(C.sha(ROOT / pool(seed)) == pins[str(seed)]["pools"][pool(seed)]["sha256"], "question set %d is not the pinned file" % seed)
    need(C.sha(ROOT / PAPER[0]) == PAPER[1], "the paper's table")
    return tree


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- how long an episode may run, against the paper's limit
def parts(components):
    return [(a, int(d)) for a, _, d in (str(c).rpartition("_D") for c in components or [])]


class Limits:
    """run = the tree's own function that sets the end of an episode (journal_referee_vnext.runtime_deadline_s, called at every reset,
    journal_env_mixin.py:1031), with the tree's table.  paper = k of table 2397dd92 x the direct run, as the judge does it
    (failmode_krefit.py:326, krefit_apply)."""

    def __init__(self, tree):
        self.R = module("tree_referee", Path(tree) / "tasks" / "_shared" / "journal_referee_vnext.py")
        self.J = module("judge_referee", ROOT / "judge" / "referee" / "journal_referee_vnext.py")
        self.table, self.paper_table = self.R.load_table(), self.J.load_table(str(ROOT / PAPER[0]), expected_sha256=PAPER[1])

    def paper(self, rv):
        named = self.paper_table.get("named_combination_components") or {}
        have = sorted(rv["components"] or [])
        combos = tuple(sorted(n for n, v in named.items() if have and sorted(v) == have))
        return self.J.k_extreme(parts(rv["components"]), task="fortress", table=self.paper_table, combinations=combos)[0] * float(rv["direct_run_time_s"])

    def run(self, rv):
        """Seconds.  Where the record has no admitted deadline (28 of the 64 scenes: no intruder question could be made for them) the length of
        the shortest way stands in; it is never longer than the way the deadline is made from, so the result is a lower bound."""
        frozen = rv["frozen_deadline_s"] if rv["frozen_deadline_s"] is not None else 2.0 * float(rv["route_length_m"])
        return self.R.runtime_deadline_s(task="fortress", vessel=VESSEL, frozen_deadline_s=float(frozen), components=parts(rv["components"]),
                                         table=self.table, control_dt_s=TICK_S)[0]


def limit_table(tree):
    """One row per cell, from PID's certificates (the same 64 scenes): may every episode run at least as long as the paper's limit?"""
    L, rows = Limits(tree), []
    for c in cells():
        doc = pid(c)
        got = []
        for r in doc["records"]:
            rv = r["referee_vnext"]
            run, paper = L.run(rv), L.paper(rv)
            if rv.get("episode_runtime_cap_s") is not None:
                need(abs(run - rv["episode_runtime_cap_s"]) < 1.0e-6, "%s boat %d: the run limit %.4f is not the one PID had, %.4f" % (
                    c["cond"], r["env"], run, rv["episode_runtime_cap_s"]))
            got.append((run, paper, rv.get("episode_runtime_cap_s") is not None))
        need(len(got) == ENVS and max(g[0] for g in got) <= float(doc["header"]["resolved_deadline_s"]) + 1.0e-6,
             "%s: a run limit lies above the environment's own end %.2f s" % (c["cond"], doc["header"]["resolved_deadline_s"]))
        rows.append({"cell": c["cond"], "episodes": ENVS, "run_limit_s_min": round(min(g[0] for g in got), 3), "run_limit_s_max": round(max(g[0] for g in got), 3),
                     "paper_limit_s_min": round(min(g[1] for g in got), 3), "paper_limit_s_max": round(max(g[1] for g in got), 3),
                     "smallest_run_over_paper": round(min(g[0] / g[1] for g in got), 4), "smallest_spare_s": round(min(g[0] - g[1] for g in got), 3),
                     "shorter_than_the_paper": sum(g[0] < g[1] for g in got), "read_from_the_record": sum(g[2] for g in got)})
    return rows


def limits_ok(tree):
    rows = limit_table(tree)
    p = logs() / ("limits_%s_%06d.csv" % (stamp(), time.time_ns() // 1000 % 1000000))
    with open(p, "x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    bad = [r["cell"] for r in rows if r["shorter_than_the_paper"]]
    need(not bad, "episodes would end before the paper's limit in %s; see %s, tell the controller" % (bad, p.name))
    say("RUN LIMIT >= PAPER LIMIT in all", len(rows), "cells; the smallest ratio", min(r["smallest_run_over_paper"] for r in rows), "-", p.name)


def cut_early(L, rec):
    """Episodes of a finished run that were ended by the clock before the paper's limit, or whose own limit was shorter."""
    bad = []
    for k, r in sorted(rec.items()):
        rv = r["referee_vnext"]
        paper, cap = L.paper(rv), rv.get("episode_runtime_cap_s")
        if cap is not None and cap < paper or r["truncated"] is True and r["success"] is not True and float(r["episode_elapsed_s"]) < paper - 1.0e-9:
            bad.append("%d/%d" % k)
    return bad


# ---------------------------------------------------------------- signatures
def sign_lines(step):
    seed = BLOCKS["gate" if step == "gate" else "cell"][0]
    return ["%s FORTRESS-%s SIGNED %s" % (SHEET, "GATE %d" % GATE_EPISODES if step == "gate" else "EXAM %d CELLS" % CELLS, manifest_sha()),
            "%s SPLICE-EXAM SIGNED splice seed %d handover-by estimate %s" % (SHEET, seed, " ".join([POLICY[1]] * 3))]


def signed(step):
    have = lines(ROOT / "SIGNED.txt")
    for line in sign_lines(step):
        need(line in have, "SIGNED.txt has no line: " + line)


# ---------------------------------------------------------------- one run = one name (smoke_calm, gate, exam_waves_D1 ...), one folder per try
def rows_of(out):
    p = Path(out) / "episodes.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()] if p.is_file() else []


def tries(name):
    docs = [rj(p) for p in sorted(logs().glob("%s.try_*.json" % name))]
    need(all(docs), "a start file of %s is not readable" % name)
    return [d for d in docs if Path(d["out"]).is_dir()]


def finished(out):
    """Finished episodes of a try: lines of the log, a cut last line counts too."""
    p = Path(out) / "episodes.jsonl"
    return len([x for x in p.read_bytes().splitlines() if x.strip()]) if p.is_file() else 0


def whole(name, episodes):
    """The folder of the try that has all its episodes, the summary and the referee's file, or None."""
    for d in tries(name):
        out = Path(d["out"])
        if finished(out) == episodes and (out / CERT).is_file() and (out / "episodes.jsonl.summary.json").is_file():
            return out
    return None


def may_start(name):
    old = tries(name)
    for d in old:
        n = finished(d["out"])
        need(n == 0 or name.startswith("smoke_") and rj(Path(d["out"]) / "STOPPED.json"),
             "%s already has %d finished episodes in %s: it is never repeated, tell the controller" % (name, n, d["out"]))
    need(len(old) < (3 if name == THIRD_TRY else 2), "%s was already repeated as often as allowed" % name)
    if old:
        note = lines(ROOT / ("RETRY_%s.txt" % name))
        need(any(re.match(r"CAUSE: \S.{9,}", x) for x in note), "%s stopped before: RETRY_%s.txt has to name the cause (CAUSE: ...)" % (name, name))
        stop = rj(Path(old[-1]["out"]) / "STOPPED.json") or {}
        need(not stop.get("memory") or "RELEASED " + manifest_sha() in note,
             "%s stopped for memory: the controller's line RELEASED <sha256 of MANIFEST.txt> is missing" % name)


def environment():
    e = OWN_ENVIRONMENT()
    e.update(USVBENCH_D7_POOL_DIR=str(ROOT), USVB_TRACE="1")
    return e


def child(tag, request, tree):
    """plan_cell.py with this request, in the environment of the evaluator; the JSON after `tag` on its one line."""
    f = logs() / ("%s_request_%s_%d.json" % (request["mode"], stamp(), time.time_ns() % 1000000))
    C.write_new(f, dict(request, tree=str(tree)))
    r = subprocess.run([sys.executable, "-B", str(ROOT / "plan_cell.py"), str(f)], timeout=900, stdin=subprocess.DEVNULL, capture_output=True,
                       encoding="utf-8", errors="replace", env=environment(), cwd=str(logs()), creationflags=0x08000000)
    got = [x for x in r.stdout.splitlines() if x.startswith(tag + " ")]
    need(r.returncode == 0 and len(got) == 1, "%s by the tree's own rules (exit %s): %s" % (request["mode"], r.returncode, (r.stderr or r.stdout)[-1200:]))
    return json.loads(got[0][len(tag) + 1:])


def plan(tree, out, kind, suite=(), ledger=None):
    """What run_cell.py itself plans for this run: the evaluator's arguments and the cell configuration. Nothing is written into `out`."""
    _, block, purpose = BLOCKS[kind]
    args = ["--task", TASK, "--vessel", "blueboat", "--controller", "ppo", "--checkpoint", str(ROOT / POLICY[0]), "--training-seed", str(POLICY[2]),
            "--eval-seed-block", block, "--seed-namespace", "final_test" if kind == "cell" else "selection", "--run-purpose", purpose, "--level", "0",
            "--episodes", str(GATE_EPISODES if kind == "gate" else ENVS), "--num-envs", str(ENVS), "--device", "cuda:0", "--out", str(Path(out) / CERT),
            "--allow-env", "USVBENCH_REFEREE", "--allow-env", "USVBENCH_SA_RULE"]
    args += (["--suite"] + list(suite) if suite else []) + (["--gate-ledger", str(ledger)] if ledger else [])
    got = child("PLAN", {"mode": "plan", "args": args}, tree)
    need(Path(got["cell_config_path"]) == Path(str(Path(out).resolve() / CERT) + ".cell.json"), "the planned cell belongs to another folder")
    rest = got["command"][2:]                                                # the splice program wants the short name; both mean the same task
    need(rest[0] == "--task" and "HazardFortress-BlueBoat" in rest[1], "run_cell planned another task: %s" % rest[:2])
    return dict(got, evaluator=["--task", TASK] + rest[2:])


def smoke_arguments(out, suite):
    """Not planned by run_cell: a selection cell there is the gate only. (= whole_test.py's command, and the suites)"""
    seed, block, purpose = BLOCKS["smoke"]
    return ["--task", TASK, "--vessel", "blueboat", "--num_envs", str(ENVS), "--episodes", str(ENVS), "--level", "0", "--eval-seed", str(seed),
            "--seed-namespace", "selection", "--seed-block", block, "--run-purpose", purpose, "--device", "cuda:0", "--headless",
            "--checkpoint", str(ROOT / POLICY[0]), "--out", str(Path(out) / CERT)] + (["--suite"] + list(suite) if suite else []) + [
            "--allow-env", "USVBENCH_REFEREE", "--allow-env", "USVBENCH_SA_RULE"]


def command(tree, mode, out, evaluator):
    """formal_run.py with kind B's own arguments, as whole_test.py gives them."""
    own = ["--mode", "splice", "--centre-sha256", POLICY[1], "--log", str(Path(out) / "episodes.jsonl")]
    for name in ("gate", "lane"):
        own += ["--" + name, str(ROOT / POLICY[0]), "--%s-sha256" % name, POLICY[1], "--%s-norm" % name, "vessel_top"]
    own += ["--handover-by", "estimate"] + ([] if mode == "smoke" else ["--signed", str(ROOT / "SIGNED.txt")])
    launcher = ["--a11-script", str(Path(tree) / "scripts" / "eval_v6_frozen.py"), "--a11-obs-clock", "on", "--a11-decision-hz", "10",
                "--a11-obs-speed-norm", "vessel_top"]
    return [sys.executable, "-B", str(ROOT / "formal_run.py"), str(tree), mode] + own + ["--"] + launcher + list(evaluator)


def one_run(tree, name, mode, suite=(), ledger=None):
    """The finished folder of this name: an earlier one, or a new try."""
    episodes = GATE_EPISODES if mode == "gate" else ENVS
    out = whole(name, episodes)
    if out is not None:
        return out
    may_start(name)
    problem = C.machine_problem()
    need(problem is None, problem)
    out = runs() / ("%s_%s" % (name, stamp()))
    planned = None if mode == "smoke" else plan(tree, out, mode, suite, ledger)
    out.mkdir()
    C.write_new(logs() / ("%s.try_%s.json" % (name, out.name[-16:])), {"name": name, "out": str(out), "manifest": manifest_sha()})
    if planned:
        with open(planned["cell_config_path"], "xb") as f:
            f.write(planned["cell_config_text"].encode("ascii"))
    rc, wall = C.run_exam(command(tree, mode, out, planned["evaluator"] if planned else smoke_arguments(out, suite)), tree, out / "run.log")
    if rc:
        C.write_new(out / "STOPPED.json", {"utc": C.utc(), "exit": rc, "seconds": round(wall), "memory": rc == 125})
        raise C.Stop("%s: exit %s after %.0f s with %d finished episodes%s; report it" % (
            out.name, rc, wall, finished(out), ", MEMORY: tell the controller first" if rc == 125 else ""), 8)
    need(whole(name, episodes) == out, "%s did not give %d episodes, the summary and the referee's file" % (name, episodes))
    C.write_new(out / "END.json", {"utc": C.utc(), "exit": 0, "seconds": round(wall)})
    return out


def certificate(out, kind):
    """(the referee's records {(env, ep): record}, its header, the episode log {(env, ep): row}); every episode there once, driven by kind B."""
    episodes = GATE_EPISODES if kind == "gate" else ENVS
    doc, rows, x = rj(out / CERT), rows_of(out), rj(out / "episodes.jsonl.summary.json")
    want = {(e, k) for e in range(ENVS) for k in range(episodes // ENVS)}
    need(doc and doc.get("complete") is True and x, "%s is not readable or not complete" % out)
    rec, log = {(r["env"], r["ep"]): r for r in doc["records"]}, {(r["env"], r["ep"]): r for r in rows}
    need(len(doc["records"]) == len(rows) == x["episodes"] == episodes and set(rec) == set(log) == want, "%s: not the %d episodes, each once" % (out, episodes))
    head, (seed, block, purpose) = doc["header"], BLOCKS[kind]
    ns, code, rt = head.get("seed_namespace") or {}, head.get("code") or {}, head.get("runtime") or {}
    facts = {"kind B": x.get("kind") == "B" and all(r["kind"] == "B" for r in rows), "lead point 2.5 m": (x.get("lead_m"), x.get("d0_m")) == (2.5, 20.0),
             "handover by the estimate": all(r["handover_by"] == "estimate" for r in rows),
             "policy": [p["sha256"] for p in x["policies"]] == [POLICY[1]] * 3 and head["checkpoint"]["sha256"] == POLICY[1],
             "one run": all(r["scenario_hashes"] and log[k]["scenario_hashes"] == r["scenario_hashes"] for k, r in rec.items()),
             "log = referee": all(log[k]["arrived"] is r["success"] for k, r in rec.items()),
             "a place for every crash": all((r["termination_reason"] == "collision") == (r["hit"] is not None) for r in rows),
             "question set": (head.get("eval_seed"), ns.get("block_id"), ns.get("purpose")) == (seed, block, purpose),
             "code tree": code.get("code_tree_sha256") == C.CODE, "versions": (rt.get("reference_environment") or {}).get("match") is True,
             "machine": str(rt.get("hostname")).upper() == HOST and GPU in str(rt.get("gpu_name"))}
    bad = [k for k, v in facts.items() if not v]
    need(not bad, "%s is not what it has to be: %s" % (out, bad))
    return rec, head, log


# ---------------------------------------------------------------- smoke
def smoke_file():
    return logs() / "smoke.ok.json"


def smoke(tree):
    need(not smoke_file().exists(), "the smoke is passed already")
    first = {(r["env"], r["ep"]): r["scenario_hashes"] for r in rj(ROOT / REFERENCE)["records"]}
    L, seen = Limits(tree), {}
    for cond in SMOKE_CONDS:
        suite = next(c["suite"] for c in cells() if c["cond"] == cond)
        out = one_run(tree, "smoke_" + cond, "smoke", suite)
        rec, head, _ = certificate(out, "smoke")
        x = rj(out / "smoke_inputs.json")
        need(x and not x["faults"], "smoke %s: the inputs are not as the sheet says: %s" % (cond, x and x["faults"]))
        same = [i for i in next(iter(first.values())) if all(rec[k]["scenario_hashes"].get(i) == first[k][i] for k in first)]
        want = set(next(iter(first.values()))) if cond == "calm" else set(S.PLACES) | {"d7_assignment", "direction_stratum"}
        need(len(next(iter(rec.values()))["scenario_hashes"]) == ITEMS and want <= set(same), "smoke %s: not the scenes of the diagnosis: %s" % (cond, sorted(want - set(same))))
        need(list((head.get("suite_presets") or {}).get("suite") or []) == suite, "smoke %s: other suites" % cond)
        need(not cut_early(L, rec), "smoke %s: an episode ended before the paper's limit" % cond)
        mem = [v.split(",") for v in (out / "run.log.mem.csv").read_text(encoding="ascii").splitlines()[1:]]
        seen[cond] = {"folder": out.name, "seconds": (rj(out / "END.json") or {}).get("seconds"), "least_free_commit_gb": min((float(v[1]) for v in mem), default=None),
                      "most_gpu_mib": max((int(v[2]) for v in mem), default=None)}
        say("SMOKE", cond, "ok:", json.dumps(seen[cond]))
        if cond != "calm":
            rehearsal(tree, rec)
    C.write_new(smoke_file(), {"manifest": manifest_sha(), "utc": C.utc(), "runs": seen, "note": "outcomes not counted"})
    say("SMOKE PASSED (outcomes not counted)")


def rehearsal(tree, rec):
    """The rebuild of the comparison, tried on this machine's own smoke: the seas and the places have to give the fingerprints that were written."""
    where = {i: sorted(rec) for i in S.PLACES + ("waves",)}
    got = rebuild(tree, "smoke", rec, rec, where, S.Found(), BLOCKS["smoke"][0], judge_it=False)
    need(got["waves"]["windows_equals_this_cell"] == ENVS and all(p["mine_found"] == ENVS for p in got["places"].values()),
         "the rebuilt seas or places are not those of the run: waves %d of 64, places %s" % (
             got["waves"]["windows_equals_this_cell"], {i: p["mine_found"] for i, p in got["places"].items()}))
    say("REBUILD on this machine gives the fingerprints of the seas and places, 64 of 64")


# ---------------------------------------------------------------- the two lines that were fixed before
def pass_exam():
    """The line set with the design: at least 40 of 64 (question set 11001, calm)."""
    x = rj(PASS_FILE)
    need(x, "no result of the pass exam at %s" % PASS_FILE)
    want = {"manifest_sha256": RELAY, "kind": "B", "seed": BLOCKS["gate"][0], "passed": True, "report_first": False}
    bad = ["%s is %r" % (k, x.get(k)) for k, v in want.items() if x.get(k) != v]
    need(not bad and int(x["success_5p4"]) >= PASS_LINE and [p[1] for p in x["policies"]] == [POLICY[1]] * 3, "the pass exam does not release the exam: %s" % (bad or "count or policies"))
    return C.sha(PASS_FILE)


def gate_file():
    return logs() / "gate.json"


def gate(tree):
    signed("gate")
    need(ours(smoke_file()), "no passed smoke of this pack")
    pass_exam()
    need(not gate_file().exists(), "the gate has its result; it is not repeated")
    out = one_run(tree, "gate", "gate")
    rec, head, _ = certificate(out, "gate")
    need(not cut_early(Limits(tree), rec), "gate: an episode ended before the paper's limit")
    ledger = out / "gate_ledger.json"
    if ledger.exists():                                                      # a stop between the ledger and gate.json
        ledger = out / ("gate_ledger_%s.json" % stamp())
    got = child("LEDGER", {"mode": "ledger", "certificate": str(out / CERT), "seed": POLICY[2], "checkpoint_sha256": POLICY[1], "out": str(ledger),
                           "training_record": str(ROOT / "reference" / "reach43_training_record.json")}, tree)
    ok = sum(r["success"] is True for r in rec.values())
    need((got["successes"], got["needed"], got["episodes"]) == (ok, GATE_LINE, GATE_EPISODES), "the ledger counts %s, the certificate %d" % (got, ok))
    passed = ok >= GATE_LINE and got["verdict"] == "pass" and got["delivered"] == [[POLICY[2], POLICY[1], "pass"]]
    C.write_new(gate_file(), {"manifest": manifest_sha(), "policy": POLICY[1], "seed": BLOCKS["gate"][0], "episodes": GATE_EPISODES, "successes": ok, "needed": GATE_LINE,
                              "passed": passed, "folder": out.name, "certificate_sha256": C.sha(out / CERT), "ledger": ledger.name, "ledger_sha256": C.sha(ledger),
                              "use": "release line of the evaluation program only; not for a table, not for tuning"})
    if not passed:
        raise C.Stop("GATE BELOW %d of %d: no exam, tell the controller" % (GATE_LINE, GATE_EPISODES), 7)
    say("GATE PASSED (at least %d of %d)" % (GATE_LINE, GATE_EPISODES))
    dry_plan(tree, ledger)


def gate_ok():
    """The gate's ledger, with its evidence counted again; or a refusal."""
    doc = ours(gate_file())
    need(doc and doc["passed"] is True and doc["policy"] == POLICY[1], "no passed gate (%d of %d) of this pack" % (GATE_LINE, GATE_EPISODES))
    out = runs() / doc["folder"]
    ledger = out / doc["ledger"]
    need(C.sha(out / CERT) == doc["certificate_sha256"] and C.sha(ledger) == doc["ledger_sha256"], "the gate's certificate or ledger changed")
    rec, _, _ = certificate(out, "gate")
    need(sum(r["success"] is True for r in rec.values()) == doc["successes"] >= GATE_LINE, "the gate's certificate does not give its result")
    return ledger


def dry_plan(tree, ledger):
    """run_cell.py plans all 46 cells with this ledger; nothing is run. A refusal shows here and not in the middle of the exam."""
    for c in cells():
        plan(tree, runs() / "dry_plan_nothing_here", "cell", c["suite"], ledger)
    say("PLANNED all", CELLS, "cells with the gate's ledger (nothing run)")


# ---------------------------------------------------------------- the exam
def matched(cell):
    """The folder of this cell when it is complete and was compared, else None; a changed file is a refusal."""
    out = whole("exam_" + cell["cond"], ENVS)
    doc = rj(out / "MATCH.json") if out else None
    if not doc:
        return None
    need(ours(out / "MATCH.json") and doc["pid_sha256"] == cell["pid_sha256"] and doc["certificate_sha256"] == C.sha(out / CERT)
         and doc["episodes_sha256"] == C.sha(out / "episodes.jsonl"), "the finished cell %s changed after its comparison" % out)
    return out


def voids():
    return [p.parent.name for p in runs().glob("exam_*/VOID.json")]


def compare(tree, cell, out):
    """The same 64 episodes as PID, none cut off early?  If not, or no way to tell: VOID.json, stop."""
    same, doc = scenarios(tree, cell, out)
    C.write_new(out / ("MATCH.json" if same else "VOID.json"), doc)
    if not same:
        raise C.Stop("%s is VOID: %s; this cell does not count, do not look at its outcomes, tell the controller" % (cell["cond"], doc["verdict"]), 8)


def scenarios(tree, cell, out):
    """(True, what goes into MATCH.json) or (False, what goes into VOID.json).  All 17 fingerprints of each episode are compared; where one differs,
    the numbers behind it decide (scene_compare.py, wave_rebuild.py). No outcome is printed."""
    rec, head, log = certificate(out, "cell")
    his = pid(cell)
    theirs = {(r["env"], r.get("ep", 0)): r for r in his["records"]}
    bad, f = {}, S.Found()
    for k in sorted(set(rec) | set(theirs)):
        a, b = ((d.get(k) or {}).get("scenario_hashes") or {} for d in (rec, theirs))
        items = sorted(i for i in set(a) | set(b) if a.get(i) != b.get(i)) if len(a) == len(b) == ITEMS else ["not %d items: %d and %d" % (ITEMS, len(a), len(b))]
        if items:
            bad["%d/%d" % k] = items
    suite = [list((h.get("suite_presets") or {}).get("suite") or []) for h in (head, his["header"])]
    facts = {"suite": suite[0] == cell["suite"] == suite[1], "sa_rule": (head.get("sa_rule") or {}).get("rule") == (his["header"].get("sa_rule") or {}).get("rule"),
             "referee": head.get("referee") == his["header"].get("referee"), "header": S.header(head) == S.header(his["header"]),
             "PID's question set": his["header"].get("eval_seed") == SEED}
    P = S.load_pairing(tree)
    try:
        for k in sorted(set(rec) & set(theirs)):
            f.settings(k, rec[k], theirs[k], SEED)
            f.items(P, k, rec[k], theirs[k], bad.get("%d/%d" % k, []))
    except (KeyError, TypeError, AttributeError) as exc:
        f.cannot.append("a record has not the expected form: %r" % exc)
    where = {}
    for k, items in bad.items():
        for i in items:
            where.setdefault(i, []).append(tuple(map(int, k.split("/"))))
    f.cannot += ["%s: %d episodes have another fingerprint and there is no way to open it" % (i, len(v)) for i, v in sorted(where.items())
                 if i not in P.CONDITION_PRIMITIVES and i not in S.PLACES]
    f.wrong += ["%s is not what it has to be" % n for n, ok in facts.items() if not ok]
    early = cut_early(Limits(tree), rec)
    f.wrong += ["episodes that ended before the paper's limit: %s" % early] if early else []
    rebuilt = None
    if not f.wrong and not f.cannot and ("waves" in where or set(where) & set(S.PLACES)):
        rebuilt = rebuild(tree, cell["cond"], rec, theirs, where, f, SEED)
    doc = {"manifest": manifest_sha(), "cell": cell["cond"], "pid_sha256": cell["pid_sha256"], "different_fingerprints": {i: len(v) for i, v in sorted(where.items())},
           "largest_differences": f.largest, "rebuilt": rebuilt}
    if f.wrong or f.cannot:
        return False, dict(doc, verdict="NOT THE SAME" if f.wrong else "CANNOT COMPARE", different=bad, facts=facts, not_the_same=f.wrong[:60],
                           cannot_compare=f.cannot[:60], reasons=[len(f.wrong), len(f.cannot)])
    clock = [k for k in rec if any((x is None) != (y is None) or x is not None and abs(x - y) > 1.0e-6 * max(1.0, abs(y)) for x, y in (
        [d[k]["referee_vnext"].get(q) for d in (rec, theirs)] for q in ("direct_run_time_s", "episode_runtime_cap_s")))]
    say("SAME SCENARIOS AS PID", cell["cond"], "- opened: %s" % doc["different_fingerprints"] if where else "",
        "- WARNING: direct-run time or run limit differs in %d episodes" % len(clock) if clock else "")
    return True, dict(doc, certificate_sha256=C.sha(out / CERT), episodes_sha256=C.sha(out / "episodes.jsonl"), episodes_with_another_clock_basis=len(clock),
                      log_and_referee_differ_at_5p4=sum(not r["referee_agrees"] for r in log.values()), no_episode_ended_before_the_papers_limit=True,
                      same="17 scenario hashes of 64 episodes" if not where else "settings and unopened hashes exactly, the numbers behind the other hashes within 1e-6")


def rebuild(tree, name, rec, theirs, where, f, seed, judge_it=True):
    """The waves and the places whose fingerprints differ, rebuilt for both sides in a program of its own; what it finds goes into `f`."""
    keys, request, items = sorted(rec), {}, {}
    try:
        if "waves" in where:
            one = {who: [{"parameters": d[k]["conditions"]["parameters"]["waves"], "resolved": d[k]["conditions"]["context"]["resolved"]["waves"]}
                         for k in keys] for who, d in (("mine", rec), ("pid", theirs))}
            p = one["mine"][0]
            if any(x != p for x in one["mine"] + one["pid"]) or p["parameters"]["enabled"] is not True or not p["parameters"]["hs_m"] > 0:
                f.cannot.append("waves: not one sea state for all episodes of both certificates")
                return None
            rt = {who: [d[k]["conditions"]["runtime"] for k in keys] for who, d in (("mine", rec), ("pid", theirs))}
            request["waves"] = dict(p, seed=seed, world_flow_to_rad={w: [r["direction_stratum"]["world_flow_to_rad"] for r in v] for w, v in rt.items()},
                                    **{w: [r["waves"]["realisation_sha256"] for r in v] for w, v in rt.items()})
        items = {i: {who: {str(k[0]): d[k]["scenario_hashes"][i] for k in where[i]} for who, d in (("mine", rec), ("pid", theirs))} for i in S.PLACES if i in where}
        if items:
            request["places"] = {"geometry_tier": TIER, "vessel": VESSEL, "seed": seed, "items": items}
    except (KeyError, TypeError, AttributeError) as exc:
        f.cannot.append("nothing to rebuild from: %r" % exc)
        return None
    problem = C.machine_problem()                                            # the evaluation is gone and has given its memory back
    need(problem is None, problem)
    out = runs() / ("REBUILD_%s_%s" % (name, stamp()))
    out.mkdir()
    C.write_new(out / "request.json", request)
    rc, _ = C.run_exam([sys.executable, "-B", str(ROOT / "wave_rebuild.py"), str(out / "request.json"), str(out / "result.json")], out, out / "run.log")
    got = rj(out / "result.json")
    need(rc == 0 and got and set(got) == set(request), "the rebuild in %s did not finish: no decision on this cell, start the step again" % out)
    if not judge_it:
        return dict(got, folder=out.name)
    if "waves" in got:
        w = got["waves"]
        say("WAVES", name, "linux = PID %d, windows = this cell %d of %d, values over 1e-6: %d" % (
            w["linux_equals_pid"], w["windows_equals_this_cell"], ENVS, sum(p["over"] for p in w["parts"].values())))
        if not w["linux_equals_pid"] == w["windows_equals_this_cell"] == ENVS or set(w["parts"]) != WAVE_PARTS or any(p["values"] < ENVS for p in w["parts"].values()):
            f.cannot.append("waves: the rebuilt seas do not give both fingerprints, 64 of 64")
        f.wrong += ["waves %s: %d numbers differ by more than 1e-6, up to %.3g" % (q, p["over"], p["max_abs"]) for q, p in w["parts"].items() if p["over"]]
    for i, p in got.get("places", {}).items():
        say("PLACE", name, i, "PID found %d, this cell found %d of %d" % (p["pid_found"], p["mine_found"], p["episodes"]))
        if not p["pid_found"] == p["mine_found"] == p["episodes"] == len(where[i]) or not p["difference"]:
            f.cannot.append("%s: the rebuilt numbers do not give both fingerprints in all %d episodes" % (i, len(where[i])))
        elif p["difference"]["over"]:
            f.wrong.append("%s: %d numbers differ by more than 1e-6, up to %.3g" % (i, p["difference"]["over"], p["difference"]["max_abs"]))
    if set(got.get("places", {})) != set(items):
        f.cannot.append("places: not every item was rebuilt")
    return dict(got, folder=out.name)


def exam(tree):
    signed("exam")
    need(ours(smoke_file()), "no passed smoke of this pack")
    was = pass_exam()
    ledger = gate_ok()
    say("RELEASED BY BOTH LINES: pass exam at least %d of 64 (%s), gate at least %d of %d" % (PASS_LINE, was[:12], GATE_LINE, GATE_EPISODES))
    need(not voids(), "a cell is void: %s" % voids())
    limits_ok(tree)                                                          # reads and hashes all 46 PID certificates
    for c in cells():
        if matched(c):
            continue
        if (ROOT / "PAUSE.txt").exists():
            raise C.Stop("PAUSED before %s: rename PAUSE.txt and start the step again" % c["cond"], 5)
        name = "exam_" + c["cond"]
        if whole(name, ENVS) is None:
            say("CELL", c["cond"], *c["suite"])
        out = one_run(tree, name, "cell", c["suite"], ledger)
        compare(tree, c, out)
        say("CELL DONE", c["cond"], out.name)
    say("EXAM DONE", CELLS, "cells")


# ---------------------------------------------------------------- the verdicts
CLASSES = {"on_time": "on_time", "late": "late", "safe_failure": "stopped_safely", "abnormal_manoeuvre_timeout": "stopped_safely", "dangerous_terminal": "dangerous"}
FOUR = ("on_time", "late", "stopped_safely", "dangerous", "not_judged")


def table(verdicts, records):
    """The paper's count from the judge's classes, 2942 episodes (without boats 14 and 47 of waves D4); beside it the referee's own at 5.4."""
    out_of_it, seen = broken(), set()
    per = {c["cond"]: {"paper": dict.fromkeys(FOUR, 0), "referee_5p4": dict.fromkeys(("on_time", "late", "not_within_5p4"), 0)} for c in cells()}
    with open(verdicts, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            k = (r["cell"], int(r["env"]))
            need(k not in seen, "episode %s twice" % (k,))
            seen.add(k)
            if k in out_of_it:
                continue
            per[k[0]]["paper"][CLASSES.get(r["class"], "not_judged")] += 1
            rv = records[k[0]][k[1], 0]["referee_vnext"]
            per[k[0]]["referee_5p4"]["on_time" if rv["on_time"] else "late" if rv["late"] else "not_within_5p4"] += 1
    need(len(seen) == CELLS * ENVS, "%d verdicts, not %d" % (len(seen), CELLS * ENVS))
    total = {q: {c: sum(v[q][c] for v in per.values()) for c in next(iter(per.values()))[q]} for q in ("paper", "referee_5p4")}
    need(sum(total["paper"].values()) == sum(total["referee_5p4"].values()) == CELLS * ENVS - len(out_of_it), "episode counts")
    return {"manifest": manifest_sha(), "verdicts_sha256": C.sha(verdicts), "removed": sorted(map(list, out_of_it)), "paper_table": PAPER[1],
            "about_referee_5p4": FIVE4, "total": total, "cells": per}


def judge(tree):
    need(not voids(), "a cell is void: %s" % voids())
    outs = {c["cond"]: matched(c) for c in cells()}
    need(all(outs.values()), "%d of %d cells are not complete and compared" % (sum(not v for v in outs.values()), CELLS))
    dest, jobs = runs() / ("JUDGE_%s" % stamp()), []
    dest.mkdir()
    for cond, out in outs.items():
        want = C.sha(out / CERT)
        jobs += [{"cell": cond, "env": e, "episode": 0, "cert_path": str(out / CERT), "cert_sha256": want,
                  "trace_path": str(out / TRACES / ("e%03d_j000.trace.json.gz" % e))} for e in range(ENVS)]
    with open(dest / "job_list.csv", "x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(jobs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(jobs)
    e = {k: v for k, v in os.environ.items() if not k.startswith(("USVBENCH_", "USVB_", "PYTHON"))}
    with open(dest / "judge.log", "xb") as f:                                # its lines carry the outcomes: this file only
        rc = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(ROOT / "judge" / "bing_trace_job.py"), str(dest / "job_list.csv"), str(dest / "verdicts.csv"),
                             "--decoder-dir", str(Path(tree) / "scripts"), "--cap-s", "21000", "--expect-cells", str(CELLS), "--expect-episodes", str(len(jobs))],
                            stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, timeout=21600, env=e, creationflags=0x08000000).returncode
    need(rc == 0, "the judge stopped (exit %s): %s" % (rc, dest / "judge.log"))
    C.write_new(dest / "crash_request.json", {"tree": str(tree), "seed": SEED, "tier": TIER, "vessel": VESSEL, "broken": sorted(map(list, broken())),
                                              "cells": {cond: str(out) for cond, out in outs.items()}, "certificate": CERT, "out": str(dest)})
    with open(dest / "crash_table.log", "xb") as f:
        rc = subprocess.run([sys.executable, "-B", str(ROOT / "crash_table.py"), str(dest / "crash_request.json")], stdin=subprocess.DEVNULL, stdout=f,
                            stderr=subprocess.STDOUT, timeout=7200, env=environment(), cwd=str(dest), creationflags=0x08000000).returncode
    need(rc == 0, "the crash table stopped (exit %s): %s" % (rc, dest / "crash_table.log"))
    doc = table(dest / "verdicts.csv", {cond: certificate(out, "cell")[0] for cond, out in outs.items()})
    C.write_new(dest / "table.json", doc)
    with open(dest / "TABLE.csv", "x", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["cell"] + ["paper_%s" % c for c in FOUR] + ["n"] + ["second_count_5p4_%s" % c for c in doc["total"]["referee_5p4"]])
        for cond, v in list(doc["cells"].items()) + [("ALL", doc["total"])]:
            w.writerow([cond] + list(v["paper"].values()) + [sum(v["paper"].values())] + list(v["referee_5p4"].values()))
    say("JUDGED", dest.name, "- paper's table", PAPER[1][:8], "- see TABLE.csv, crashes.csv, crash_places.csv")
    if doc["total"]["paper"]["not_judged"]:
        raise C.Stop("%d episodes got no verdict from the judge: tell the controller" % doc["total"]["paper"]["not_judged"], 8)
    listing(tree)


def check(tree):
    limits_ok(tree)
    say("CHECK OK, code tree", C.CODE)
    for step in ("gate", "exam"):
        for line in sign_lines(step):
            say("TO SIGN for the %s: %s" % (step, line))


def listing(tree=None):
    """sha256, size and name of everything made here."""
    files = [p for d in (runs(), logs()) for p in sorted(d.rglob("*")) if p.is_file()]
    out = ROOT / ("RESULTS_%s.txt" % stamp())
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write("".join("%s  %d  %s\n" % (C.sha(p), p.stat().st_size, os.path.relpath(p, ROOT).replace("\\", "/")) for p in files))
    say("LISTED", len(files), "files in", out.name)


def place_problem():
    ok = socket.gethostname().upper() == HOST and str(ROOT).lower() == HOME.lower()
    return None if ok else "this pack runs on the 4080 in %s only" % HOME


def work(step):
    problem = place_problem()
    need(problem is None, problem)
    runs().mkdir(exist_ok=True)
    logs().mkdir(exist_ok=True)
    C.environment = environment
    say("STEP", step)
    tree = verify()
    {"check": check, "smoke": smoke, "gate": gate, "exam": exam, "judge": judge, "list": listing}[step](tree)
    say("END", step, "ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("check", "smoke", "gate", "exam", "judge", "list"))
    a = ap.parse_args()
    return C.main(lambda: work(a.step), LOG)


if __name__ == "__main__":
    sys.exit(main())
