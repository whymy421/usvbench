r"""Walk-through of run_harbour_formal.py without simulator, GPU, real certificates or real results.
The new wave tests are WRITTEN, NOT RUN YET (2026-12-23: the 4090 was in use).  Run it only when the controller says the PC is free:
    E:\anaconda\envs\isaaclab\python.exe -I -B test_walk_formal.py
Everything is written to new folders under the system's temp folder and left there."""
import csv
import functools
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "wamv_scale_20261221" / "trial_ab" / "run"), str(HERE / "wamv_scale_20261221" / "trial_ab")]
import numpy as np  # noqa: E402
import local4090 as L  # noqa: E402
import run_harbour_formal as H  # noqa: E402
import wave_rebuild as W  # noqa: E402

GOOD = ["HOST OTHERPC", "GPU NVIDIA GeForce RTX 4080", "UTC 2026-12-23T10:00:00Z",
        "HIT 400000|2026-12-20T01:02:03|C:\\usvb\\x\\agent_11004.pt",
        "CHECKED 50000 names under C:\\usvb, 1 with 11004, 0 unreadable, 60 s"]
SHAS = {c: {t: (c + t).encode().hex().ljust(64, "0")[:64] for t in H.SEGMENTS} for c in ("43", "42")}
SAID, CLOCK = [], [0]


def say(*a):
    SAID.append(" ".join(map(str, a)))


def refused(fn, word):
    try:
        fn()
    except SystemExit as exc:
        assert word in str(exc), (word, str(exc))
        return
    raise AssertionError("not refused: " + word)


def wavy(cond):
    return cond == "allsuites_no_intruder" or cond.startswith("waves_")


@functools.lru_cache(None)
def sea(cond, linux):
    """A small made-up sea; Linux and Windows differ as the real ones do: last digits, and one tiny amplitude by 1.1e-5 of itself."""
    rng = np.random.default_rng(len(cond) + 100 * ord(cond[-1]))
    s = {q: rng.uniform(1, 3, (64, 8)).astype(np.float32) for q in W.PARTS}
    s["amplitude"][0, 0] = 0.002
    if linux:
        for q in ("freqs", "k", "omega"):
            s[q] = np.nextafter(s[q], np.float32(9))
        s["amplitude"][0, 0] *= np.float32(1 + 1.1e-5)
    return s


@functools.lru_cache(None)
def mark(cond, env, linux):
    return W.digest(sea(cond, linux), env)


def scenario(cond, env, ep=0, linux=False):
    return dict({"item%02d" % i: "%s-%d-%d-%d" % (cond, env, ep, i) for i in range(17)}, waves=mark(cond, env, linux) if wavy(cond) else "calm")


def direction(cond, env):                       # 112 hopeless ones: cur_D4 all beam (1.5 m/s), cur_D3 48 beam (1 m/s)
    return "beam" if cond == "cur_D4" or cond == "cur_D3" and env < 48 else "head"


def head(seed, suite, three=None):
    final = seed == 41041
    return {"eval_seed": seed, "seed_namespace": {"purpose": "final_test" if final else "selection", "block_id": "final-01" if final else "x"},
            "suite_presets": {"suite": suite}, "sa_rule": {"rule": "state_anchored_v4"}, "referee": {"id": "referee-vnext-1"},
            "checkpoint": {"sha256": three["reach"] if three else None}}


def conditions(cond, e, k, linux):
    on = wavy(cond)
    return {"parameters": {"waves": {"enabled": on, "hs_m": 0.125 if on else 0.0, "tp_s": 4.0}},
            "context": {"resolved": {"waves": {"n_components": 8, "band_min_over_fp": 0.2, "band_max_over_fp": 8.29}}},
            "runtime": {"direction_stratum": {"class": direction(cond, e), "world_flow_to_rad": e * 0.1}, "waves": {
                "tp_s": 4.0, "mean_direction_rad": e * 0.1, "realisation_sha256": mark(cond, e, linux) if on else "calm",
                "realisation_key": {"env_index": e, "episode_index": k, "eval_seed": 41041, "group": "wave"}}}}


def records(cond, episodes, success, linux=False):
    return [{"env": e, "ep": k, "scenario_hashes": scenario(cond, e, k, linux), "success": success, "conditions": conditions(cond, e, k, linux),
             "referee_vnext": {"direct_run_time_s": 25.0, "episode_runtime_cap_s": 154.0}} for e in range(64) for k in range(episodes // 64)]


class RT:
    """Stands in for run_trial.py: writes the files of a run, no program is started."""
    mode, success, other_scenario, driven, commit, facts = "ok", True, None, [], 7000, SHAS
    wave_fault, rebuilt, SUB_S = None, [], 900

    @staticmethod
    def use_chain(chain):
        RT.chain = str(chain)
        return {t: {"sha256": s} for t, s in RT.facts[RT.chain].items()}

    precheck = gpu_free = check_bundle = staticmethod(lambda: None)

    @staticmethod
    def launch(name, cmd, out, limit):
        """The rebuild without a GPU: made-up seas, but the real fingerprints and the real comparison of wave_rebuild.py."""
        assert name == "waves" and Path(cmd[2]).name == "wave_rebuild.py" and (out / "cwd").is_dir()
        asked = H.rj(cmd[3])
        assert "success" not in json.dumps(asked) and asked["seed"] == 41041
        cond = next(c["cond"] for c in H.cells() if out.name[9:].startswith(c["cond"] + "_2"))
        RT.rebuilt.append(cond)
        windows, linux = ({q: v.copy() for q, v in sea(cond, plat).items()} for plat in (False, True))
        if RT.wave_fault == "component":                                 # not in the fingerprint, 1e-5 of itself
            linux["k"][5, 3] = windows["k"][5, 3] * np.float32(1 + 1e-5)
        if RT.wave_fault in ("pid", "mine"):
            s = linux if RT.wave_fault == "pid" else windows
            s["phase"][3, 0] = np.nextafter(s["phase"][3, 0], np.float32(9))
        if RT.wave_fault == "crash":
            return 1
        H.new_json(cmd[4], W.result(asked, windows, linux))
        return 0

    @staticmethod
    def files(out):
        out.mkdir(parents=True)
        (out / "drive.log.use.csv").write_text("t,2000,%d,3\n" % RT.commit, encoding="ascii")

    @staticmethod
    def record_chain(out):
        RT.files(out)
        got = {}
        for t in H.SEGMENTS:
            (out / (t + ".npz")).write_bytes(t.encode())
            got[t] = {"file": str(out / (t + ".npz")), "sha256": H.sha(out / (t + ".npz"))}
        return got

    @staticmethod
    def smoke_args(out, suite):
        return [11002, suite]

    @staticmethod
    def plan(folder, out, chain, block, namespace, purpose, episodes, suite, ledger=None):
        assert (block, purpose) == (("final-01", "final_test") if ledger else ("selection-gate-01", "selection"))
        return {"command": ["py", "eval", 41041 if ledger else 11001, suite]}

    @staticmethod
    def drive(out, args, rounds=1, cell=None):
        seed, suite = args
        cond = next(c["cond"] for c in H.cells() if c["suite"] == suite)
        RT.driven.append((seed, RT.chain, cond))
        RT.files(out)
        rec = records(cond, 64 * rounds, RT.success)
        if RT.other_scenario == cond:
            rec[7]["scenario_hashes"]["item03"] = "something else"
        if RT.wave_fault == "parameter" and seed == 41041 and wavy(cond):
            rec[5]["conditions"]["runtime"]["waves"]["tp_s"] = 4.1
        n = {"ok": len(rec), "five": 5, "none": 0, "memory": 0}[RT.mode]
        rows = [{"env": r["env"], "ep": r["ep"], "scenario_hashes": r["scenario_hashes"], "chain": int(RT.chain),
                 "chain_sha256": SHAS[RT.chain]} for r in rec[:n]]
        (out / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        if RT.mode == "memory":
            L.MEMORY.append("9000 MB of committed memory")
        if RT.mode != "ok":
            raise SystemExit("STOP drive")
        (out / H.CERT).write_text(json.dumps({"complete": True, "header": head(seed, suite, SHAS[RT.chain]), "records": rec}), encoding="utf-8")

    @staticmethod
    def child(tag, q, folder):
        if q["mode"] != "ledger":
            return {}
        ok = sum(r["success"] for r in H.rj(q["certificate"])["records"])
        Path(q["out"]).write_text("{}", encoding="ascii")
        verdict = "pass" if ok >= 26 else "fail"
        return {"successes": ok, "episodes": 128, "needed": 26, "verdict": verdict,
                "delivered": [[q["seed"], q["chain_sha256"]["reach"], "pass" if ok >= 26 else "below_gate"]]}


def setup():
    """A pack in a new temp folder: the real CELLS.json with made-up PID certificates, made-up checkpoints."""
    root = Path(tempfile.mkdtemp(prefix="harb_formal_walk_"))
    H.ROOT, H.LOGS, H.RUNS = root, root / "logs", root / "runs"
    for d in (H.LOGS, H.RUNS, root / "pid"):
        d.mkdir()
    doc = json.loads((HERE / "CELLS.json").read_text(encoding="utf-8"))
    for c in doc["cells"]:
        p = root / "pid" / (c["cond"] + ".json")
        p.write_text(json.dumps({"header": head(41041, c["suite"]), "records": records(c["cond"], 64, False, linux=True)}), encoding="utf-8")
        c.update(pid_certificate=str(p), pid_sha256=H.sha(p))
    (root / "CELLS.json").write_text(json.dumps(doc), encoding="utf-8")
    (root / "CHAINS.json").write_text(json.dumps({"chains": {c: {t: {"checkpoint_sha256": s, "training_seed": int(c), "training_record": "r"}
                                                                 for t, s in x.items()} for c, x in SHAS.items()}}), encoding="utf-8")
    (root / "MANIFEST.txt").write_text("x\n", encoding="ascii")
    RT.mode, RT.success, RT.other_scenario, RT.driven, RT.commit, RT.facts = "ok", True, None, [], 7000, SHAS
    RT.wave_fault, RT.rebuilt = None, []
    L.MEMORY.clear()
    SAID.clear()
    sys.modules["run_trial"] = RT

    def stamp():
        CLOCK[0] += 1
        return "20261224T%06dZ" % CLOCK[0]
    H.stamp = stamp
    return root


def ready(root, chains=("43", "42")):
    """Everything signed and passed up to the exam."""
    text = "".join(H.sign_line(c, w) + "\r\n" for c in ("42", "43") for w in ("GATE", "EXAM"))
    (root / "SIGNED.txt").write_bytes(text.encode("utf-16"))             # as PowerShell's > writes
    (root / "CHECK_11004_4080.txt").write_text("\n".join(GOOD), encoding="utf-8-sig")
    for c in ("42", "43"):
        assert H.smoke(c, say) == 0
    for c in chains:
        assert H.gate(c, say) == 0
    RT.driven = []


def test_4080():
    assert H.checked_4080(GOOD) is None
    for i, row, word in ((0, "HOST " + H.socket.gethostname(), "not run on the 4080"), (1, "GPU RTX 4090", "not run on the 4080"),
                         (3, "HIT 9|2026|C:\\usvb\\pools\\harbour_mission_blueboat_v2_seed11004.json.gz", "was found"),
                         (4, "CHECKED 50000 names under C:\\usvb, 1 with 11004, 7 unreadable, 60 s", "not readable")):
        rows = list(GOOD)
        rows[i] = row
        assert word in str(H.checked_4080(rows)), word
    assert "not settled" in H.checked_4080([]) and H.checked_4080(GOOD[:3])


def test_locks():
    root = setup()
    exam, gate = (lambda: H.exam("43", say)), (lambda: H.gate("43", say))
    refused(exam, "SIGNED.txt has no line")                              # not signed
    refused(gate, "SIGNED.txt has no line")
    (root / "SIGNED.txt").write_text(H.sign_line("43", "GATE") + "\n", encoding="ascii")
    refused(exam, "SIGNED.txt has no line")                              # the gate's line does not open the exam
    (root / "SIGNED.txt").write_text(H.sign_line("43") + "\n", encoding="ascii")
    refused(gate, "SIGNED.txt has no line")                              # and the exam's not the gate
    (root / "SIGNED.txt").write_text(H.sign_line("43").rsplit(" ", 1)[0] + " " + "0" * 64 + "\n", encoding="ascii")
    refused(exam, "SIGNED.txt has no line")                              # another checkpoint list
    ready(root, chains=("42",))
    (root / "CHECK_11004_4080.txt").rename(root / "away.txt")
    refused(exam, "11004 is not settled")
    (root / "CHECK_11004_4080.txt").write_text("\n".join(GOOD).replace("agent_11004.pt", "seed11004.json.gz"), encoding="utf-8")
    refused(exam, "11004 was found")
    (root / "CHECK_11004_4080.txt").write_text("\n".join(GOOD), encoding="utf-8")
    refused(exam, "chain 43 has no gate result")
    RT.success = False
    assert H.gate("43", say) == 7                                        # 0 of 128
    refused(exam, "did not pass its gate")
    refused(gate, "is not repeated")
    (root / "MANIFEST.txt").write_text("y\n", encoding="ascii")          # the pack changed after the signature
    refused(exam, "SIGNED.txt has no line")
    assert not [d for d in RT.driven if d[0] == 41041]


def test_chain():
    root = setup()
    doc = json.loads((root / "CHAINS.json").read_text(encoding="utf-8"))
    doc["chains"]["43"]["reach"] = doc["chains"]["42"]["reach"]          # a mixed chain
    (root / "CHAINS.json").write_text(json.dumps(doc), encoding="utf-8")
    refused(lambda: H.chain_shas("43"), "not one training seed")
    root = setup()
    ready(root)
    RT.facts = {"43": dict(SHAS["43"], scatter=SHAS["42"]["scatter"]), "42": SHAS["42"]}
    refused(lambda: H.exam("43", say), "is not that of CHAINS.json")
    RT.facts = SHAS
    g = json.loads(H.gate_file("43").read_text(encoding="utf-8"))
    g["checkpoints"] = SHAS["42"]
    H.gate_file("43").write_text(json.dumps(g), encoding="utf-8")
    refused(lambda: H.exam("43", say), "not that of the three checkpoints")


def sign(root, *pairs):
    (root / "SIGNED.txt").write_text("".join(H.sign_line(c, w) + "\n" for c, w in pairs), encoding="ascii")


def settled(root):
    (root / "CHECK_11004_4080.txt").write_text("\n".join(GOOD), encoding="utf-8")


def test_one_chain_alone():
    """Chain 42 from the smoke to the last cell with its own lines, without any 11004 file and without chain 43."""
    root = setup()
    assert H.smoke("42", say) == 0 and H.smoke_ok("42") and not H.smoke_ok("43")
    sign(root, ("42", "GATE"))
    assert H.gate("42", say) == 0
    refused(lambda: H.exam("42", say), "SIGNED.txt has no line")         # the gate's line does not open the exam
    sign(root, ("42", "GATE"), ("42", "EXAM"))
    assert not (root / "CHECK_11004_4080.txt").exists()
    assert H.exam("42", say) == 0 and sum(d[0] == 41041 for d in RT.driven) == 46
    # still without the 11004 file: chain 43 is refused at every step, although everything is signed
    sign(root, ("42", "GATE"), ("42", "EXAM"), ("43", "GATE"), ("43", "EXAM"))
    for step in (H.smoke, H.gate, H.exam):
        refused(lambda: step("43", say), "11004 is not settled")
    assert {d[1] for d in RT.driven} == {"42"}


def test_signature_of_the_other_chain():
    for mine, other in (("42", "43"), ("43", "42")):
        root = setup()
        ready(root)                                                      # smokes and gates of both chains are passed
        sign(root, (mine, "GATE"), (mine, "EXAM"))
        refused(lambda: H.gate(other, say), "SIGNED.txt has no line: HARBFORMAL CHAIN %s GATE" % other)
        refused(lambda: H.exam(other, say), "SIGNED.txt has no line: HARBFORMAL CHAIN %s EXAM" % other)
        assert RT.driven == []
        assert H.exam(mine, say) == 0 and {d[1] for d in RT.driven} == {mine}


def test_smoke():
    root = setup()
    settled(root)
    sign(root, ("42", "GATE"), ("42", "EXAM"))
    refused(lambda: H.smoke("43", say), "chain 42 comes first")
    RT.commit = 7893                                                     # one above 8192 - 300
    assert H.smoke("42", say) == 8
    RT.commit = 7000
    refused(lambda: H.smoke("42", say), "above the memory line")
    refused(lambda: H.gate("42", say), "no passed smoke of chain 42")
    refused(lambda: H.exam("42", say), "no passed smoke of chain 42")
    settled(setup())
    assert H.smoke("42", say) == 0
    RT.commit = 7893                                                     # chain 43 too big: chain 42 stays open
    assert H.smoke("43", say) == 8 and H.smoke_ok("42") and not H.smoke_ok("43")
    settled(setup())
    assert H.smoke("42", say) == 0
    RT.other_scenario = "allsuites_no_intruder"
    refused(lambda: H.smoke("43", say), "same smoke scenarios")

def test_order_and_resume():
    root = setup()
    ready(root)
    conds = [c["cond"] for c in H.cells()]
    real = RT.drive

    def drive(out, args, rounds=1, cell=None):
        if len(RT.driven) == 3:                                          # the fourth cell ends with five episodes
            RT.mode = "five"
        real(out, args, rounds, cell)
    H_exam = lambda: H.exam("43", say)  # noqa: E731
    RT.drive = staticmethod(drive)
    try:
        refused(H_exam, "STOP drive")
        assert [d[2] for d in RT.driven] == conds[:4]                    # still water, all suites, then the list
        RT.mode, RT.driven = "ok", ["", "", "", ""]
        refused(H_exam, "already has 5 finished episodes")               # outcomes: never again
        assert RT.driven == ["", "", "", ""] and sum(x.startswith("SKIP") for x in SAID) == 3
    finally:
        RT.drive = staticmethod(real)
    npz = next(H.RUNS.glob("record_43_*/reach.npz"))
    npz.write_bytes(b"changed")
    refused(H_exam, "recording reach of chain 43 changed")
    # the other chain in one go; started again it runs nothing
    RT.driven = []
    assert H.exam("42", say) == 0 and [d[2] for d in RT.driven] == conds and {d[0] for d in RT.driven} == {41041}
    RT.driven = []
    assert H.exam("42", say) == 0 and RT.driven == []
    out = H.matched("42", H.cells()[5])
    (out / "episodes.jsonl").write_text((out / "episodes.jsonl").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    refused(lambda: H.exam("42", say), "changed after its comparison")


def test_retry_and_memory():
    root = setup()
    ready(root)
    exam, name = (lambda: H.exam("43", say)), "exam_43_calm"
    RT.mode = "memory"
    refused(exam, "STOP drive")                                          # no episode, ended for memory
    refused(exam, "has to name the cause")
    (root / ("RETRY_%s.txt" % name)).write_text("CAUSE: memory above the limit\n", encoding="ascii")
    refused(exam, "stopped for memory")
    (root / ("RETRY_%s.txt" % name)).write_text("CAUSE: memory above the limit\nRELEASED %s\n" % H.manifest_sha(), encoding="ascii")
    RT.mode = "none"
    refused(exam, "STOP drive")                                          # the one repeat
    refused(exam, "already repeated once")


def test_other_scenario():
    root = setup()
    ready(root)
    RT.other_scenario = "calm"
    refused(lambda: H.exam("43", say), "not the scenarios of the PID certificate")
    assert [d[2] for d in RT.driven] == ["calm"]
    void = json.loads(next(H.RUNS.glob("exam_43_calm_*/VOID.json")).read_text(encoding="utf-8"))
    assert void["different"] == {"7/0": ["item03"]} and "success" not in json.dumps(void)
    RT.other_scenario = None
    refused(lambda: H.exam("43", say), "a cell is void")
    refused(lambda: H.exam("42", say), "a cell is void")


VOIDED = "allsuites_no_intruder"


def test_waves_pass():
    """Last digits differ (and a tiny amplitude by 1.1e-5 of itself, 2.2e-8): the same sea. Only the five cells with waves are rebuilt."""
    ready(setup(), chains=("42",))
    assert H.exam("42", say) == 0 and RT.rebuilt == [VOIDED, "waves_D1", "waves_D2", "waves_D3", "waves_D4"]
    m = json.loads(next(H.RUNS.glob("exam_42_%s_*/MATCH.json" % VOIDED)).read_text(encoding="utf-8"))
    got = m["waves"]["rebuilt"]
    assert m["waves"]["passed"] and got["linux_equals_pid"] == got["windows_equals_this_cell"] == 64 and set(got["parts"]) == H.WAVE_PARTS
    a = got["parts"]["amplitude"]
    assert a["over"] == 0 and a["max_rel"] > 1e-6 > a["max_abs"] > 0 and got["parts"]["freqs"]["max_abs"] > 0
    assert m["same"].startswith("17 scenario hashes") and "success" not in json.dumps(m)
    m = json.loads(next(H.RUNS.glob("exam_42_calm_*/MATCH.json")).read_text(encoding="utf-8"))
    assert m["waves"] is None and m["same"].startswith("18 scenario hashes")


def test_waves_stop():
    """Each one alone: void, everything stops, nothing goes on."""
    for fault, rebuilt in (("parameter", 0), ("component", 1), ("pid", 1), ("mine", 1), ("item", 0)):
        ready(setup(), chains=("42",))
        RT.wave_fault, RT.other_scenario = fault, VOIDED if fault == "item" else None
        refused(lambda: H.exam("42", say), "not the scenarios of the PID certificate")
        void = json.loads(next(H.RUNS.glob("exam_42_%s_*/VOID.json" % VOIDED)).read_text(encoding="utf-8"))
        assert len(RT.rebuilt) == rebuilt and len(RT.driven) == 2 and not list(H.RUNS.glob("exam_42_%s_*/MATCH.json" % VOIDED)), fault
        w = void["waves"]
        if fault == "parameter":
            assert not w["passed"] and w["parameters_different"] == {"5/0": ["runtime.tp_s"]}
        elif fault == "component":
            assert w["rebuilt"]["linux_equals_pid"] == w["rebuilt"]["windows_equals_this_cell"] == 64
            assert {q: p["over"] for q, p in w["rebuilt"]["parts"].items() if p["over"]} == {"k": 1}
        elif fault == "item":                                            # waves AND something else: no second look
            assert w is None and void["different"]["7/0"] == ["item03", "waves"]
        else:
            assert (w["rebuilt"]["linux_equals_pid"], w["rebuilt"]["windows_equals_this_cell"]) == ((63, 64) if fault == "pid" else (64, 63))
        RT.wave_fault = RT.other_scenario = None
        refused(lambda: H.exam("42", say), "a cell is void")             # VOID without REJUDGED.json
        refused(lambda: H.judge("42", say), "a cell is void")
    ready(setup(), chains=("42",))
    RT.wave_fault = "crash"                                              # no answer is no verdict: neither VOID nor MATCH, asked again later
    refused(lambda: H.exam("42", say), "did not finish")
    assert not list(H.RUNS.glob("exam_*/VOID.json")) and not list(H.RUNS.glob("exam_42_%s_*/MATCH.json" % VOIDED))
    RT.wave_fault = None
    assert H.exam("42", say) == 0 and len([d for d in RT.driven if d[2] == VOIDED]) == 1


def before(root):
    """What the pack before left: chain 42's smoke, gate, still water, and all suites void for its waves; then the new pack's MANIFEST."""
    ready(root, chains=("42",))
    RT.wave_fault = "pid"
    refused(lambda: H.exam("42", say), "not the scenarios of the PID certificate")
    RT.wave_fault, RT.driven, RT.rebuilt, old = None, [], [], H.manifest_sha()
    (root / "MANIFEST.txt").write_text("the new pack\n", encoding="ascii")
    sign(root, ("42", "EXAM"))
    out = next(H.RUNS.glob("exam_42_%s_*" % VOIDED))
    calm = next(H.RUNS.glob("exam_42_calm_*"))
    files = [H.LOGS / "record_42.ok.json", H.LOGS / "smoke_42.ok.json", H.gate_file("42"), calm / "MATCH.json"]
    doc = {"manifest": old, "files": {H.rel_name(p): H.sha(p) for p in files}, "rejudge": [
        {"chain": "42", "cell": VOIDED, "folder": H.rel_name(out), "why": "w", "decided_by": "d", "sha256": H.hashes(out, "VOID.json", "episodes.jsonl", H.CERT)}]}
    return out, doc


def accept(root, doc):
    (root / "ACCEPTED.json").write_text(json.dumps(doc), encoding="utf-8")


def test_accepted():
    """Results of the pack before: file by file, by hash."""
    root = setup()
    out, doc = before(root)
    exam = lambda: H.exam("42", say)  # noqa: E731
    refused(exam, "no passed smoke")                                     # no list: nothing of the old pack counts
    for name, word in (("smoke_42", "no passed smoke"), ("gate_42", "no gate result"), ("record_42", "no recordings"), ("MATCH", None)):
        accept(root, dict(doc, files={k: v for k, v in doc["files"].items() if name not in k}))
        if word:
            refused(exam, word)
        else:
            refused(lambda: H.matched("42", H.cells()[0]), "changed after its comparison")
        accept(root, dict(doc, files={k: "0" * 64 if name in k else v for k, v in doc["files"].items()}))
        if word:
            refused(exam, word)
    accept(root, doc)
    refused(exam, "a cell is void")                                      # everything is accepted, but not the void cell
    assert RT.driven == [] and H.matched("42", H.cells()[0])


def test_rejudge():
    root = setup()
    out, doc = before(root)
    accept(root, doc)
    kept = H.hashes(out, "VOID.json", "episodes.jsonl", H.CERT)
    again, exam = (lambda: H.rejudge("42", say)), (lambda: H.exam("42", say))
    refused(again, "SIGNED.txt has no line: HARBFORMAL CHAIN 42 REJUDGE")   # the exam's line does not open it
    sign(root, ("42", "REJUDGE"), ("43", "REJUDGE"))
    refused(lambda: H.rejudge("43", say), "names no void cell of chain 43")
    accept(root, dict(doc, rejudge=[dict(doc["rejudge"][0], sha256=dict(kept, **{"episodes.jsonl": "0" * 64}))]))
    refused(again, "is not the one of ACCEPTED.json")
    accept(root, doc)
    RT.wave_fault = "component"
    refused(again, "stays void")
    assert not (out / "MATCH.json").exists() and not (out / "REJUDGED.json").exists() and list(H.LOGS.glob("rejudge_42_*.failed_*.json"))
    RT.wave_fault = None
    assert again() == 0 and RT.driven == [] and H.hashes(out, *kept) == kept and H.voids() == []
    record = json.loads((out / "REJUDGED.json").read_text(encoding="utf-8"))
    assert record["manifest_before"] == doc["manifest"] and record["manifest"] == H.manifest_sha() and record["why"] == "w" and record["decided_by"] == "d"
    n = len(RT.rebuilt)
    assert again() == 0 and len(RT.rebuilt) == n                         # a second start does nothing
    refused(exam, "SIGNED.txt has no line: HARBFORMAL CHAIN 42 EXAM")    # nor does its line open the exam
    sign(root, ("42", "EXAM"))
    good = (out / "REJUDGED.json").read_bytes()
    for change in ({"manifest": doc["manifest"]}, {"sha256": dict(record["sha256"], **{H.CERT: "0" * 64})}):
        (out / "REJUDGED.json").write_text(json.dumps(dict(record, **change)), encoding="utf-8")
        refused(exam, "a cell is void")
    (out / "REJUDGED.json").write_bytes(good)
    accept(root, dict(doc, rejudge=[]))                                  # a record nobody named
    refused(exam, "a cell is void")
    accept(root, doc)
    other = H.RUNS / "exam_42_wind_D1_x"
    other.mkdir()
    (other / "VOID.json").write_text("{}", encoding="ascii")
    (other / "REJUDGED.json").write_bytes(good)
    refused(exam, "a cell is void")                                      # another void cell, with a copied record
    (other / "VOID.json").rename(other / "away.json")
    assert exam() == 0 and len(RT.driven) == 44 and not {"calm", VOIDED} & {d[2] for d in RT.driven}


def test_table():
    root = setup()
    p = root / "verdicts.csv"
    with open(p, "x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "env", "class"])
        for c in H.cells():
            for e in range(64):
                broken = c["cond"] == "waves_D4" and e in (22, 55)
                w.writerow([c["cond"], e, "dangerous_terminal" if broken else "safe_failure" if direction(c["cond"], e) == "beam" else "on_time"])
    t = H.table(p, "43")
    assert t["counts"]["all"]["n"] == 2942 and t["counts"]["without_infeasible"]["n"] == 2830
    assert t["counts"]["all"]["dangerous"] == 0 and t["cells"]["waves_D4"]["n"] == 62           # the two broken starts are out
    assert t["counts"]["all"]["stopped_safely"] == 112 and t["counts"]["without_infeasible"]["stopped_safely"] == 0
    refused(lambda: H.judge("43", say), "46 of 46 cells are not complete")


if __name__ == "__main__":
    for t in (test_4080, test_locks, test_chain, test_one_chain_alone, test_signature_of_the_other_chain, test_smoke, test_order_and_resume,
              test_retry_and_memory, test_other_scenario, test_waves_pass, test_waves_stop, test_accepted, test_rejudge, test_table):
        t()
        print("ok", t.__name__, flush=True)
