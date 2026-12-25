r"""Walk-through of run_harbour_formal.py for chain 43OLD, without simulator and GPU, on made-up results: the 23 tests of the finished chain 43's
pack and three more.  On the 4080, after unpack43old_4080.py, processor only, while no other step runs:  start_harbour43old_4080.ps1 -Step test
(output: test_walk43old_4080.<time>.txt).  Everything is written to new folders under the system's temp folder and left there.  Six tests read real
files: the programs' syntax, the real lists, PID's certificates (two) and the harbour tree.  No outcome is read or printed."""
import copy
import csv
import functools
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUN = HERE / "wamv_scale_20261221" / "trial_ab" / "run"
sys.path[:0] = [str(HERE), str(RUN), str(RUN.parent)]
import numpy as np  # noqa: E402
import local4090 as L  # noqa: E402
import run_harbour_formal as H  # noqa: E402
import scene_compare as S  # noqa: E402
import wave_rebuild as W  # noqa: E402

TREE = RUN.parent / "harbour_sim_tree"
LOOK = H.look
P = S.load_pairing(TREE)
SHAS = {"43": {t: ("43" + t).encode().hex().ljust(64, "0")[:64] for t in H.SEGMENTS}}
GOOD = ["HOST <HOST>", "GPU NVIDIA GeForce RTX 4080 Laptop GPU", "UTC 2026-12-23T10:00:00Z",
        "HIT 400000|2026-12-20T01:02:03|<LOCAL>/x\\agent_11004.pt",
        "CHECKED 50000 names under <LOCAL>, 1 with 11004, 0 unreadable, 60 s"]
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


VOIDED = "allsuites_no_intruder"


def wavy(cond):
    return cond == VOIDED or cond.startswith("waves_")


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


def jsha(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()


def build(env):
    """Made-up places; wave_rebuild's own search works on them."""
    c = {i: {"item": i, "x": [1.5 + env, 2.25]} for i in ("layout", "route", "berth")}
    c["spawn_pose"] = {"xy": [0.0, 0.0], "heading_rad": 0.3 + env * 0.01, "spawn_phase": 0, "com_datum_z_m": 0.06}
    return {i: (v, jsha, lambda v: True) for i, v in c.items()}


def rehash(r):
    r["scenario_hashes"].update(P.condition_primitive_hashes(r["conditions"]))


def direction(cond, env):                       # 112 hopeless ones: cur_D4 all beam (1.5 m/s), cur_D3 48 beam (1 m/s)
    return "beam" if cond == "cur_D4" or cond == "cur_D3" and env < 48 else "head"


def head(seed, suite, three=None, machine="4080"):
    final = seed == 41041
    host, gpu = {"4080": ("<HOST>", "RTX 4080"), "4090": ("<HOST>", "RTX 4090")}[machine]
    return {"eval_seed": seed, "seed_namespace": {"purpose": "final_test" if final else "selection", "block_id": "final-01" if final else "x"},
            "suite_presets": {"suite": suite}, "sa_rule": {"rule": "state_anchored_v4"}, "referee": {"id": "referee-vnext-1"},
            "checkpoint": {"sha256": three["reach"] if three else None}, "code": {"code_tree_sha256": "tree"},
            "runtime": {"hostname": host, "gpu_name": "NVIDIA GeForce %s Laptop GPU" % gpu, "reference_environment": {"match": True}}}


@functools.lru_cache(None)
def record(cond, e, k, linux):
    """One episode in the certificates' own form; the 13 condition fingerprints are made by the tree's pairing.py."""
    every, a = cond == VOIDED, e * 0.1
    on = {q: every or cond.startswith(q + "_") for q in ("waves", "wind", "cur", "pbias")}
    r = {"env": e, "ep": k, "journal_contract": {"journal_contract_record": {"geometry_tier": 2, "spawn_phase": 0}}, "conditions": {
        "schema": "usvbench.conditions/3",
        "parameters": {"seed": 41041, "direction_strata": "compass8_v1", "presets": ["a", "b"] if linux else ["b", "a"],
                       "waves": {"enabled": on["waves"], "hs_m": 0.125 if on["waves"] else 0.0, "tp_s": 4.0}, "wind": {"enabled": on["wind"], "u10_mps": 3.0},
                       "current": {"enabled": on["cur"], "speed_mps": 0.25, "speed_table": []}, "actuator": {"enabled": False},
                       "perception": {"enabled": on["pbias"], "pos_noise_sigma_m": 0.0, "pos_noise_correlation_s": 0.2, "pos_bias_m": 0.05,
                                      "vel_noise_sigma_mps": 0.0, "yaw_rate_noise_sigma_rad_s": 0.0, "ray_noise_sigma_m": 0.0}},
        "context": {"vehicle": "blueboat_v2", "resolved": {"waves": {"n_components": 8, "band_min_over_fp": 0.2, "band_max_over_fp": 8.29}}},
        "runtime": {"env_index": e, "episode_index": k, "direction_stratum": {"class": direction(cond, e), "index": e % 8, "world_flow_to_rad": a, "reference_axis_rad": 0.0},
                    "waves": {"tp_s": 4.0, "mean_direction_rad": a, "n_components": 8, "realisation_sha256": mark(cond, e, linux) if on["waves"] else "calm",
                              "realisation_key": {"env_index": e, "episode_index": k, "eval_seed": 41041, "group": "wave"}},
                    "wind": {"episode_index": k, "rng_protocol": "v2", "world_flow_to_rad": a, "applied_vessel_height_speed_mps": 1.7007758957443433},
                    "current": {"world_flow_to_rad": a}, "perception": {"bias_direction_world_rad": a, "latency_frames": 0, "outage_frames": 0}}},
         "scenario_hashes": dict({i: jsha(c) for i, (c, _, _) in build(e).items()}, d7_assignment="d7-%d-%d" % (e, k)),
         "referee_vnext": {"direct_run_time_s": 25.0, "episode_runtime_cap_s": 154.0}}
    rehash(r)
    assert len(r["scenario_hashes"]) == 18
    return r


def records(cond, episodes, success, linux=False):
    return [dict(copy.deepcopy(record(cond, e, k, linux)), success=success, termination_reason="x") for e in range(64) for k in range(episodes // 64)]


def spoil(rec, fault):
    """One change on this cell's side of the all-suites cell, its fingerprints made again."""
    def rt(e):
        return rec[e]["conditions"]["runtime"]
    if fault == "digits":                                                # last places; and a direction that is 0 there and a full turn here
        rt(9)["wind"]["applied_vessel_height_speed_mps"] = math.nextafter(1.7007758957443433, 9)
        rt(0)["current"]["world_flow_to_rad"] = math.tau
        rt(3)["direction_stratum"]["reference_axis_rad"] = 2.2e-16
        rt(8)["perception"]["bias_direction_world_rad"] = math.nextafter(rt(8)["perception"]["bias_direction_world_rad"], 9)
        c = build(4)["spawn_pose"][0]
        rec[4]["scenario_hashes"]["spawn_pose"] = jsha(dict(c, heading_rad=math.nextafter(c["heading_rad"], 9)))
    elif fault == "wind":
        rt(9)["wind"]["applied_vessel_height_speed_mps"] *= 1 + 1e-5
    elif fault == "current":
        rt(9)["current"]["world_flow_to_rad"] += 1e-5
    elif fault == "bias":
        rt(9)["perception"]["bias_direction_world_rad"] += 1e-5
    elif fault == "axis":
        rt(9)["direction_stratum"]["reference_axis_rad"] = 1e-5
    elif fault == "parameter":
        rec[9]["conditions"]["parameters"]["wind"]["u10_mps"] = 3.0 + 1e-12
    elif fault == "waves":
        rt(5)["waves"]["tp_s"] = 4.0 + 1e-12
    elif fault == "key":
        rt(9)["waves"]["realisation_key"]["eval_seed"] = 41042
    elif fault == "episode":
        rt(9)["wind"]["episode_index"] = 1
    for r in rec:
        rehash(r)
    if fault == "silent":                                                # another fingerprint, but the numbers do not give it
        rec[9]["scenario_hashes"]["wind"] = "0" * 64
    elif fault in S.PLACES + ("d7_assignment",):
        rec[9]["scenario_hashes"][fault] = "0" * 64


def write_run(out, rec, seed, suite, machine, n=None):
    """The two result files of one run."""
    rows = [{"env": r["env"], "ep": r["ep"], "scenario_hashes": r["scenario_hashes"], "chain": 43, "chain_sha256": SHAS["43"]} for r in rec[:n]]
    (out / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if n is None:
        (out / H.CERT).write_text(json.dumps({"complete": True, "header": head(seed, suite, SHAS["43"], machine), "records": rec}), encoding="utf-8")


class RT:
    """Stands in for run_trial.py: writes the files of a run, no program is started."""
    SUB_S = 900

    @staticmethod
    def reset():
        RT.mode, RT.other_scenario, RT.driven, RT.commit, RT.facts, RT.machine = "ok", None, [], 7000, SHAS, "4080"
        RT.wave_fault, RT.fault, RT.rebuilt, RT.success, RT.look = None, None, [], True, GOOD

    @staticmethod
    def use_chain(chain):
        return {t: {"sha256": s} for t, s in RT.facts[chain].items()}

    precheck = gpu_free = staticmethod(lambda: None)

    @staticmethod
    def launch(name, cmd, out, limit):
        """The rebuild without a GPU: made-up seas and places, but the real fingerprints, search and comparison of wave_rebuild.py."""
        assert name == "waves" and Path(cmd[2]).name == "wave_rebuild.py" and (out / "cwd").is_dir()
        asked, doc = H.rj(cmd[3]), {}
        assert "success" not in json.dumps(asked) and all(p["seed"] == 41041 for p in asked.values())
        cond = next(c["cond"] for c in H.cells() if out.name[12:].startswith(c["cond"] + "_2"))
        RT.rebuilt.append(cond)
        if RT.wave_fault == "crash":
            return 1
        if "waves" in asked:
            windows, linux = ({q: v.copy() for q, v in sea(cond, plat).items()} for plat in (False, True))
            if RT.wave_fault == "component":                             # not in the fingerprint, 1e-5 of itself
                linux["k"][5, 3] = windows["k"][5, 3] * np.float32(1 + 1e-5)
            if RT.wave_fault in ("pid", "mine"):
                s = linux if RT.wave_fault == "pid" else windows
                s["phase"][3, 0] = np.nextafter(s["phase"][3, 0], np.float32(9))
            doc["waves"] = W.result(asked["waves"], windows, linux)
        if "places" in asked:
            assert (asked["places"]["geometry_tier"], asked["places"]["spawn_phase"], asked["places"]["vessel"]) == (2, 0, "blueboat_v2")
            doc["places"] = W.places(asked["places"], build)
        H.new_json(cmd[4], doc)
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
        assert (chain, block, purpose, episodes) == (("43", "final-01", "final_test", 64) if ledger else ("43", "selection-gate-01", "selection", 128))
        assert ledger is None or Path(ledger).is_file()
        return {"command": ["py", "eval", 41041 if ledger else 11001, suite]}

    @staticmethod
    def drive(out, args, rounds=1, cell=None):
        seed, suite = args
        cond = next(c["cond"] for c in H.cells() if c["suite"] == suite)
        RT.driven.append((seed, cond))
        RT.files(out)
        rec = records(cond, 64 * rounds, RT.success)
        if RT.other_scenario == cond:
            rec[7]["scenario_hashes"]["d7_assignment"] = "something else"
        if RT.fault and seed == 41041 and cond == VOIDED:
            spoil(rec, RT.fault)
        n = {"ok": None, "five": 5, "none": 0, "memory": 0}[RT.mode]
        write_run(out, rec, seed, suite, RT.machine, n)
        if RT.mode == "memory":
            L.MEMORY.append("11000 MB of committed memory")
        if RT.mode != "ok":
            raise SystemExit("STOP drive")

    @staticmethod
    def child(tag, q, folder):
        if tag == "VALID":
            assert q["mode"] == "validate"
            return {}
        assert (tag, q["mode"], q["seed"]) == ("LEDGER", "ledger", 43) and q["training_record"] == str(H.ROOT / "r")
        ok = sum(r["success"] for r in H.rj(q["certificate"])["records"])
        Path(q["out"]).write_text("{}", encoding="ascii")
        verdict = "pass" if ok >= 26 else "fail"
        return {"successes": ok, "episodes": 128, "needed": 26, "verdict": verdict,
                "delivered": [[43, q["chain_sha256"]["reach"], "pass" if ok >= 26 else "below_gate"]]}


def setup():
    """A pack in a new temp folder: the real CELLS.json with made-up PID certificates, and a made-up folder of chain 42, examined and judged."""
    root = Path(tempfile.mkdtemp(prefix="harb43old_4080_walk_"))
    H.ROOT, H.LOGS, H.RUNS = root, root / "logs", root / "runs"
    for d in ("logs", "runs", "pid", "chain42/logs", "chain42/runs/JUDGE_42_x", "chain43/runs/JUDGE_43_x"):
        (root / d).mkdir(parents=True)
    doc = json.loads((HERE / "CELLS.json").read_text(encoding="utf-8"))
    for c in doc["cells"]:
        p = root / c["pid_certificate"]
        p.write_text(json.dumps({"header": head(41041, c["suite"]), "records": records(c["cond"], 64, False, linux=True)}), encoding="utf-8")
        c.update(pid_sha256=H.sha(p))
    (root / "CELLS.json").write_text(json.dumps(doc), encoding="utf-8")
    (root / "CHAINS.json").write_text(json.dumps({"chains": {"43OLD": {t: {"checkpoint_sha256": s, "training_seed": 43, "training_record": "r"}
                                                                     for t, s in SHAS["43"].items()}}}), encoding="utf-8")
    (root / "bundle_pins.json").write_text(json.dumps({"trees": {"wamv_scale_20261221/trial_ab/harbour_sim_tree": "tree"}}), encoding="utf-8")
    (root / "MANIFEST.txt").write_text("%s  CELLS.json\n" % H.sha(root / "CELLS.json"), encoding="ascii")
    (root / "SEED_CHECK_20261223.txt").write_text("\n".join(GOOD), encoding="utf-8")
    first = root / "chain42"
    (first / "MANIFEST.txt").write_text("the pack of chain 42\n", encoding="ascii")
    of42 = H.sha(first / "MANIFEST.txt")
    H.new_json(root / "CHAIN_42.json", {"folder": str(first), "manifest": of42})
    H.new_json(first / "logs/smoke_42.ok.json", {"manifest": of42, "machine": "4080", "scenarios": {
        c["cond"]: {"%d/0" % r["env"]: r["scenario_hashes"] for r in records(c["cond"], 64, True)} for c in doc["cells"][:2]}})
    judged = first / "runs/JUDGE_42_x"
    (judged / "verdicts.csv").write_text("x\n", encoding="ascii")
    H.new_json(judged / "table.json", {"manifest": of42, "chain": "42", "verdicts_sha256": H.sha(judged / "verdicts.csv"), "cells": {c["cond"]: {} for c in doc["cells"]}})
    done = root / "chain43/runs/JUDGE_43_x"
    (root / "chain43/MANIFEST.txt").write_text("the pack of the finished chain 43\n", encoding="ascii")
    for n in ("table.json", "verdicts.csv", "job_list.csv"):
        (done / n).write_text("made up\n", encoding="ascii")
    pin43(root)
    RT.reset()
    L.MEMORY.clear()
    SAID.clear()
    sys.modules["run_trial"] = RT
    H.look = lambda top: list(RT.look)

    def stamp():
        CLOCK[0] += 1
        return "20261224T%06dZ" % CLOCK[0]
    H.stamp = stamp
    H.verify_pack()
    return root


def pin43(root):
    done = root / "chain43/runs/JUDGE_43_x"
    (root / "CHAIN_43NEW.json").write_text(json.dumps({"folder": str(root / "chain43"), "manifest": H.sha(root / "chain43/MANIFEST.txt"), "judge": done.name,
                                                       "files": {n: H.sha(done / n) for n in ("table.json", "verdicts.csv", "job_list.csv")}}), encoding="utf-8")


def sign(root, *what):
    text = "".join(H.sign_line("43OLD", w) + "\r\n" for w in what or ("GATE", "EXAM"))
    (root / "SIGNED.txt").write_bytes(text.encode("utf-16"))             # as PowerShell's > writes


def smoke():
    return H.smoke("43OLD", say)


def gate():
    return H.gate("43OLD", say)


def exam():
    return H.exam("43OLD", say)


def ready(root):
    """Signed, smoke and gate passed."""
    sign(root)
    assert smoke() == 0 and gate() == 0
    RT.driven, RT.rebuilt = [], []
    return root


def names():
    return [c["cond"] for c in H.cells()]


def real_cells():
    return json.loads((HERE / "CELLS.json").read_text(encoding="utf-8"))["cells"]


def edit(p, **new):
    p.write_text(json.dumps(dict(H.rj(p), **new)), encoding="utf-8")

def test_syntax():
    """Every program of this pack is at least readable for python (nobody has run them before)."""
    files = [HERE / "run_harbour_formal.py", HERE / "test_walk43old_4080.py", RUN.parent / "splice" / "artifacts.py"] + sorted(RUN.glob("*.py"))
    assert len(files) >= 10
    for p in files:
        compile(p.read_text(encoding="utf-8"), str(p), "exec")


def test_real_lists():
    """The real lists of this pack: 46 cells, chain 43OLD's three policies, and the 4080's real answer of 2026-12-23 about seed 11004."""
    H.ROOT = HERE
    assert len(H.cells()) == 46 and [c["cond"] for c in H.cells() if any("waves=" in s for s in c["suite"])] == [c for c in names() if wavy(c)]
    assert H.chain_shas("43OLD") == {"reach": "761066a9559ca1f75cdcbdb4ad89d17ffefb7a21eb219265f2130c918559f145", "scatter": "b313241aea5fc0a678a2d3c90e324819cce0e4a5b190f28efbc56ca350a8b603",
                                     "docking": "16014efb98dde355ecfb8e0653fb35cc0efbfdd566de9393562d21a37e49a337"}
    assert H.checked_4080(H.lines(HERE / "SEED_CHECK_20261223.txt")) is None
    assert H.rj(HERE / "CHAIN_42.json") == {"folder": r"<LOCAL>/harbour_formal_4080_20261224",
                                            "manifest": "d576468808cb4f6ed0731172686d628468bfae6f1091e312c0b7277deacceb09"}

def test_limits():
    assert (L.MAX_GPU_MB, L.MAX_COMMIT_MB, L.FRACTION, L.THREADS) == (4096, 10240, "0.25", list(range(16, 32)))
    assert all(Path(p).is_dir() for p in L.python_path(HERE).split(";"))
    train = r"<LOCAL>/env\Scripts\python.exe -I -B run_train2.py train2"
    assert L.USV.search(train) and L.OURS.search(train) and L.OURS.search("python <LOCAL>/x.py")
    assert not L.USV.search(r"pythonw.exe D:\x\note.py serve") and not L.OURS.search(r"pythonw.exe D:\x\note.py serve")


def test_seed_check():
    """The rule for a look through the names: pack_v3's cases, only the machine is now this one."""
    assert H.checked_4080(GOOD) is None
    for i, row, word in ((0, "HOST <HOST>", "not run on the 4080"), (1, "GPU RTX 4090", "not run on the 4080"),
                         (3, "HIT 9|2026|<LOCAL>/pools\\harbour_mission_blueboat_v2_seed11004.json.gz", "was found"),
                         (4, "CHECKED 999 names under <LOCAL>, 1 with 11004, 0 unreadable, 60 s", "not a real look"),
                         (4, "CHECKED 50000 names under <LOCAL>, 2 with 11004, 0 unreadable, 60 s", "announced"),
                         (4, "CHECKED 50000 names under <LOCAL>/x, 1 with 11004, 0 unreadable, 60 s", "did not finish"),
                         (4, "CHECKED 50000 names under <LOCAL>, 1 with 11004, 7 unreadable, 60 s", "not readable")):
        rows = list(GOOD)
        rows[i] = row
        assert word in str(H.checked_4080(rows)), word
    assert H.checked_4080(GOOD[:4] + ["CHECKED 50000 names under <LOCAL>, 1 with 11004, 7 unreadable, 60 s", "UNREADABLE ACCEPTED 7"]) is None
    assert "not settled" in H.checked_4080([]) and H.checked_4080(GOOD[:3])

    def hit(name):
        return H.checked_4080(GOOD[:3] + ["HIT 1|-|<LOCAL>/" + name] + GOOD[4:])
    for name in ("v2kit_pull_dose_4080_20261010T110041Z_cf96b8", "x_211004", "agent_11004.pt", "20261010T211004Z"):
        assert hit(name) is None, name                                   # 11004 inside a longer number; the old exception
    for name in ("run_11004", "_11004_x", "x11004y", "seed11004.json.gz", "seed11004", "11004", "T110041Z_seed11004", "T110041Z_11004\\x.json"):
        assert "was found" in str(hit(name)), name


def test_look():
    """The look itself on a small folder: every name, with hidden and nested ones, counted and listed; an unreadable place is announced."""
    top = Path(tempfile.mkdtemp(prefix="harb43_look_"))
    (top / "a" / "b").mkdir(parents=True)
    for n in ("a/one.txt", "a/b/made_up_by_test_walk43old_11004.txt", "a/b/T110041Z.log"):
        (top / n).write_text("", encoding="ascii")
    rows = LOOK(top)
    assert rows[0] == "HOST " + H.socket.gethostname() and rows[1].startswith("GPU ") and "4080" in rows[1], rows[:2]
    assert sorted(x for x in rows if x.startswith("HIT ")) == ["HIT 1|-|%s" % (top / "a" / "b" / n) for n in ("T110041Z.log", "made_up_by_test_walk43old_11004.txt")]
    assert rows[-1].startswith("CHECKED 5 names under %s, 2 with 11004, 0 unreadable, " % top), rows[-1]
    rows = LOOK(top / "not_there")
    assert rows[-1].startswith("CHECKED 0 names") and "1 unreadable" in rows[-1] and "UNREADABLE %s" % (top / "not_there") in rows


def test_chain_42_first():
    """No step before chain 42 is examined and judged by the very pack that was signed, on this machine."""
    for change in ("no judge", "45 cells", "other verdicts", "other pack", "table of another pack", "no smoke", "smoke of the 4090"):
        root = setup()
        first = root / "chain42"
        table, passed = first / "runs/JUDGE_42_x/table.json", first / "logs/smoke_42.ok.json"
        sign(root)
        if change == "no judge":
            table.rename(root / "away.json")
        elif change == "45 cells":
            edit(table, cells={c: {} for c in names()[1:]})
        elif change == "other verdicts":
            (table.parent / "verdicts.csv").write_text("y\n", encoding="ascii")
        elif change == "other pack":
            (first / "MANIFEST.txt").write_text("another pack\n", encoding="ascii")
        elif change == "table of another pack":
            edit(table, manifest="0" * 64)
        elif change == "no smoke":
            passed.rename(root / "away.json")
        else:
            edit(passed, machine="4090")
        for step in (smoke, gate, exam):
            refused(step, "chain 42")
        assert RT.driven == [], change


def test_from_start_to_end():
    root = setup()
    kept42 = {p: H.sha(p) for p in (root / "chain42").rglob("*") if p.is_file()}
    assert smoke() == 0 and RT.driven == [(11002, c) for c in H.SMOKE_CONDS]
    sign(root, "GATE")
    RT.driven = []
    assert gate() == 0 and RT.driven == [(11001, "calm")] and H.rj(H.gate_file("43OLD"))["episodes"] == 128
    refused(exam, "SIGNED.txt has no line")
    sign(root)
    RT.driven = []
    assert exam() == 0 and RT.driven == [(41041, c) for c in names()] and len(RT.driven) == 46
    assert RT.rebuilt == [VOIDED, "waves_D1", "waves_D2", "waves_D3", "waves_D4"]
    assert len(list(H.LOGS.glob("seed_check_*.txt"))) == 3               # a look at each of the three steps
    kept = {p: H.sha(p) for p in root.rglob("*") if p.is_file()}
    RT.driven = []
    assert exam() == 0 and RT.driven == [] and all(H.sha(p) == s for p, s in kept.items())
    where = {c["cond"]: H.matched("43OLD", c) for c in H.cells()}
    assert [m for _, m in where.values()] == ["4080"] * 46
    m = H.rj(where["pdrop_D4"][0] / "MATCH.json")
    assert m["machine"] == "4080" and m["same"].startswith("18 scenario hashes") and "success" not in json.dumps(m)
    assert H.listing("43OLD", say) == 0
    rows = [x.split("  ", 2) for x in next(root.glob("RESULTS_*.txt")).read_text(encoding="utf-8").splitlines()]
    assert all(H.sha(root / n) == s and (root / n).stat().st_size == int(z) for s, z, n in rows) and not any("chain42" in n for _, _, n in rows)
    assert all(H.sha(p) == s for p, s in kept42.items())
    p = where["actcap_D1"][0] / "episodes.jsonl"
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    refused(exam, "changed after its comparison")


def test_locks():
    root = setup()
    for step in (gate, exam):
        refused(step, "SIGNED.txt has no line")                          # not signed
    sign(root, "GATE")
    refused(exam, "SIGNED.txt has no line: HARBFORMAL4080 CHAIN 43OLD EXAM")  # the gate's line does not open the exam
    sign(root, "EXAM")
    refused(gate, "SIGNED.txt has no line: HARBFORMAL4080 CHAIN 43OLD GATE")  # and the exam's not the gate
    for wrong in (H.sign_line("43OLD").rsplit(" ", 1)[0] + " " + "0" * 64, H.sign_line("43OLD").replace("HARBFORMAL4080", "HARBFORMAL"),
                  H.sign_line("43OLD").replace("43OLD", "43"), H.sign_line("43OLD").split(" DOCKING ")[0]):
        (root / "SIGNED.txt").write_text(wrong + "\n", encoding="ascii")  # another docking policy, the 4090's packs, the finished chain
        refused(exam, "SIGNED.txt has no line")
    sign(root)
    refused(gate, "no passed smoke")
    refused(exam, "no passed smoke")
    assert smoke() == 0
    refused(exam, "chain 43OLD has no gate result")
    RT.success = False
    assert gate() == 7                                                   # 0 of 128
    refused(exam, "did not pass its gate")
    refused(gate, "is not repeated")
    ready(setup())
    ledger = Path(H.rj(H.gate_file("43OLD"))["ledger"])
    ledger.write_text("{} ", encoding="ascii")
    refused(exam, "the gate certificate or ledger")
    (H.ROOT / "MANIFEST.txt").write_text("y\n", encoding="ascii")        # the pack changed after the signature
    refused(exam, "SIGNED.txt has no line")
    assert RT.driven == []


def test_seed_locks():
    """A name with seed 11004, now or in the look of 2026-12-23, closes every step; it is looked for again at every step."""
    root, bad = setup(), GOOD[:3] + ["HIT 1|-|<LOCAL>/pools\\seed11004.json.gz"] + GOOD[4:]
    sign(root)
    RT.look = bad
    for step in (smoke, gate, exam):
        refused(step, "the look now: 11004 was found")
    RT.look = GOOD[:4] + ["CHECKED 50000 names under <LOCAL>, 1 with 11004, 2 unreadable, 60 s"]
    refused(smoke, "2 folders were not readable")
    (root / "SEED_CHECK_ACCEPTED.txt").write_text("UNREADABLE ACCEPTED 2\n" + "\n".join(GOOD), encoding="utf-8")
    assert smoke() == 0
    (root / "SEED_CHECK_ACCEPTED.txt").write_text("UNREADABLE ACCEPTED 1\n", encoding="utf-8")
    refused(gate, "2 folders were not readable")
    RT.look = GOOD
    (root / "SEED_CHECK_20261223.txt").write_text("\n".join(bad), encoding="utf-8")
    refused(gate, "the look of 2026-12-23: 11004 was found")
    ready(setup())
    RT.look = bad
    refused(exam, "the look now: 11004 was found")
    assert RT.driven == []


def test_chain():
    root = setup()
    doc = H.rj(root / "CHAINS.json")
    doc["chains"]["43OLD"]["reach"]["training_seed"] = 42                   # a mixed chain
    (root / "CHAINS.json").write_text(json.dumps(doc), encoding="utf-8")
    refused(lambda: H.chain_shas("43OLD"), "not one training seed")
    ready(setup())
    RT.facts = {"43": dict(SHAS["43"], scatter="0" * 64)}
    refused(exam, "is not that of CHAINS.json")
    RT.facts = SHAS
    edit(H.gate_file("43OLD"), checkpoints=dict(SHAS["43"], reach="0" * 64))
    refused(exam, "not that of the three checkpoints")


def test_other_machine():
    """A certificate that names another machine is neither smoke nor gate nor cell of this pack."""
    setup()
    RT.machine = "4090"
    refused(smoke, "not this machine")
    sign(setup())
    assert smoke() == 0
    RT.machine = "4090"
    refused(gate, "is not the gate run")
    ready(setup())
    RT.machine = "4090"
    refused(exam, "tell the controller")
    void = H.rj(next(H.RUNS.glob("exam_43OLD_calm_*/VOID.json")))
    assert void["facts"]["machine"] is False and void["facts"]["tree and versions"] is True


def test_smoke_stops():
    root = setup()
    sign(root)
    RT.other_scenario = VOIDED
    refused(smoke, "are not those of chain 42")
    refused(gate, "no passed smoke")
    sign(setup())
    RT.commit = 9941                                                     # one above 10240 - 300
    assert smoke() == 8
    RT.commit = 7000
    refused(smoke, "above the memory line")
    refused(gate, "no passed smoke")
    refused(exam, "no passed smoke")


def test_pause_and_resume():
    root = ready(setup())
    real = RT.drive

    def drive(out, args, rounds=1, cell=None):
        real(out, args, rounds, cell)
        if len(RT.driven) == 3:
            (root / "PAUSE.txt").write_text("", encoding="ascii")
    RT.drive = staticmethod(drive)
    try:
        assert exam() == 5 and [c for _, c in RT.driven] == names()[:3]
        (root / "PAUSE.txt").rename(root / "PAUSE_1.txt")
        assert exam() == 0 and [c for _, c in RT.driven] == names()      # each once
    finally:
        RT.drive = staticmethod(real)
    npz = next(H.RUNS.glob("record_43OLD_*/reach.npz"))
    npz.write_bytes(b"changed")
    refused(exam, "recording reach of chain 43OLD changed")


def test_retry_and_memory():
    root = ready(setup())
    name = "exam_43OLD_calm"
    RT.mode = "memory"
    refused(exam, "STOP drive")                                          # no episode, ended for memory
    refused(exam, "has to name the cause")
    (root / ("RETRY_%s.txt" % name)).write_text("CAUSE: memory above the limit\n", encoding="ascii")
    refused(exam, "stopped for memory")
    (root / ("RETRY_%s.txt" % name)).write_text("CAUSE: memory above the limit\nRELEASED %s\n" % H.manifest_sha(), encoding="ascii")
    RT.mode = "none"
    refused(exam, "STOP drive")                                          # the one repeat
    refused(exam, "already repeated once")
    ready(setup())
    RT.mode = "five"
    refused(exam, "STOP drive")
    RT.mode = "ok"
    refused(exam, "already has 5 finished episodes")                     # outcomes: never again


def test_other_scenario():
    ready(setup())
    RT.other_scenario = "calm"
    refused(exam, "cannot be compared with the PID certificate")
    void = H.rj(next(H.RUNS.glob("exam_43OLD_calm_*/VOID.json")))
    assert void["different"] == {"7/0": ["d7_assignment"]} and "success" not in json.dumps(void) and len(RT.driven) == 1
    RT.other_scenario = None
    refused(exam, "a cell is void")
    refused(lambda: H.judge("43OLD", say), "a cell is void")


def result_of(name, cond=VOIDED):
    return H.rj(next(H.RUNS.glob("exam_43OLD_%s_*/%s.json" % (cond, name))))


def test_waves_pass():
    """Last digits of the sea differ (and a tiny amplitude by 1.1e-5 of itself, 2.2e-8): the same sea."""
    ready(setup())
    assert exam() == 0
    m = result_of("MATCH")
    got = m["rebuilt"]["waves"]
    assert got["linux_equals_pid"] == got["windows_equals_this_cell"] == 64 and set(got["parts"]) == H.WAVE_PARTS
    a = got["parts"]["amplitude"]
    assert a["over"] == 0 and a["max_rel"] > 1e-6 > a["max_abs"] > 0 and got["parts"]["freqs"]["max_abs"] > 0
    assert m["different_fingerprints"] == {"waves": 64} and m["largest_differences"] == {} and "success" not in json.dumps(m)
    m = result_of("MATCH", "calm")
    assert m["rebuilt"] is None and m["different_fingerprints"] == {}


def test_digits_pass():
    """Last digits of wind, current, direction, position bias and start pose: the same scenario, with the largest difference written down."""
    ready(setup())
    RT.fault = "digits"
    assert exam() == 0
    m = result_of("MATCH")
    assert m["different_fingerprints"] == {"current": 1, "direction_stratum": 1, "perception.bias": 1, "spawn_pose": 1, "waves": 64, "wind": 1}
    big = m["largest_differences"]
    assert set(big) == {"direction_stratum reference_axis_rad", "perception.bias direction_world_rad", "wind applied_vessel_height_speed_mps"}
    assert all(v["different"] == 1 and 0 < v["max_abs"] < 1e-15 for v in big.values())       # a full turn is no difference
    p = m["rebuilt"]["places"]["spawn_pose"]
    assert p["pid_found"] == p["mine_found"] == p["episodes"] == 1 and 0 < p["difference"]["max_abs"] < 1e-15 and p["difference"]["over"] == 0


def stops(fault, wave_fault=None):
    ready(setup())
    RT.fault, RT.wave_fault = fault, wave_fault
    refused(exam, "tell the controller")
    void = result_of("VOID")
    assert len(RT.driven) == 2 and not list(H.RUNS.glob("exam_43OLD_%s_*/MATCH.json" % VOIDED)) and "success" not in json.dumps(void), fault
    RT.fault = RT.wave_fault = None
    refused(exam, "a cell is void")
    return void

def test_numbers_stop():
    """1e-5, or a parameter, key or episode number by the smallest bit: not the same. No rebuild is asked for."""
    for fault, word in (("wind", "wind applied_vessel_height_speed_mps"), ("current", "current world_flow_to_rad"), ("bias", "perception.bias direction_world_rad"),
                        ("axis", "direction_stratum reference_axis_rad"), ("parameter", "parameters u10_mps"), ("waves", "waves tp_s"),
                        ("key", "waves eval_seed"), ("episode", "wind episode")):
        void = stops(fault)
        assert void["verdict"] == "NOT THE SAME" and RT.rebuilt == [] and any(x.startswith(word) for x in void["not_the_same"]), (fault, void["not_the_same"])


def test_cannot_compare_stops():
    for fault, wave_fault, word, rebuilt in (("silent", None, "wind, episode 9/0", 0), ("d7_assignment", None, "d7_assignment", 0), ("berth", None, "berth", 1),
                                             ("layout", None, "layout", 1), ("route", None, "route", 1), (None, "pid", "waves", 1), (None, "mine", "waves", 1)):
        void = stops(fault, wave_fault)
        assert void["verdict"] == "CANNOT COMPARE" and len(RT.rebuilt) == rebuilt and void["cannot_compare"][0].startswith(word), (fault, wave_fault)
    void = stops(None, "component")
    w = void["rebuilt"]["waves"]
    assert void["verdict"] == "NOT THE SAME" and w["linux_equals_pid"] == w["windows_equals_this_cell"] == 64
    assert {q: p["over"] for q, p in w["parts"].items() if p["over"]} == {"k": 1}
    ready(setup())
    RT.wave_fault = "crash"                                              # no answer is no verdict: neither VOID nor MATCH, asked again later
    refused(exam, "did not finish")
    assert not list(H.RUNS.glob("exam_*/VOID.json")) and not list(H.RUNS.glob("exam_43OLD_%s_*/MATCH.json" % VOIDED))
    RT.wave_fault = None
    assert exam() == 0 and [c for _, c in RT.driven].count(VOIDED) == 1

def test_search():
    """The search for last digits, and the limit itself."""
    c = {"a": [1.5, -1.5], "b": 0.3, "n": 3, "t": "x"}
    for steps in ({}, {0.3: 4}, {1.5: -2}, {0.3: 1, 1.5: -1}):
        want = W.moved(c, steps)
        assert W.found(c, jsha, jsha(want)) == want
    assert W.moved(c, {1.5: 1})["a"] == [math.nextafter(1.5, 9), -math.nextafter(1.5, 9)] and W.moved(c, {1.5: 1})["n"] == 3
    assert W.found(c, jsha, jsha(dict(c, b=0.3 + 1e-12))) is None and W.found(c, jsha, jsha(dict(c, n=4))) is None
    assert W.found(c, jsha, jsha(W.moved(c, {0.3: 1})), lambda v: v > 1) is None
    assert [W.difference([x], [y])["over"] for x, y in ((100.00001, 100.0), (1e-7, 0.0), (1.00001, 1.0), (math.nan, 1.0))] == [0, 0, 1, 1]
    assert W.difference([math.tau - 1e-9], [0.0], True)["over"] == 0 < W.difference([math.tau - 1e-9], [0.0])["over"]


def test_real_conditions():
    """Reads PID's 46 real certificates: the tree's pairing.py gives all 13 condition fingerprints of all 2,944 episodes from their numbers."""
    H.ROOT = HERE
    for c in real_cells():
        doc = json.loads(H.pid_file(c).read_text(encoding="utf-8"))
        f = S.Found()
        for r in doc["records"]:
            k = (r["env"], r["ep"])
            f.settings(k, r, r, 41041)
            f.items(P, k, r, r, P.CONDITION_PRIMITIVES)
            assert S.contract(r) == {"geometry_tier": 2, "spawn_phase": 0}
            assert set(r["scenario_hashes"]) == set(P.CONDITION_PRIMITIVES) | set(S.PLACES) | {"d7_assignment"}
        assert not f.wrong and not f.cannot and not f.largest, (c["cond"], f.wrong[:2], f.cannot[:2])


def test_real_places():
    """The tree's own layout code gives layout, route, berth and start pose of PID's 64 real episodes; one moved digit is found again."""
    H.ROOT = HERE
    doc = json.loads(H.pid_file(real_cells()[0]).read_text(encoding="utf-8"))
    at = {str(r["env"]): r["scenario_hashes"] for r in doc["records"]}
    sides = {e: h for e, h in at.items()}
    asked = {"vessel": "blueboat_v2", "geometry_tier": 2, "spawn_phase": 0, "seed": 41041,
             "items": {i: {w: {e: h[i] for e, h in sides.items()} for w in ("mine", "pid")} for i in S.PLACES}}
    make = W.harbour(asked)
    got = W.places(asked, make)
    for i in S.PLACES:
        assert got[i]["pid_found"] == got[i]["mine_found"] == 64 and got[i]["difference"]["max_abs"] == 0.0, (i, got[i])
    for i in ("route", "berth", "spawn_pose"):
        c, fingerprint, movable = make(5)[i]
        v = max(abs(x) for x in W.numbers(c))
        want = W.moved(c, {v: 1})
        assert fingerprint(want) != at["5"][i] and list(W.numbers(W.found(c, fingerprint, fingerprint(want), movable))) == list(W.numbers(want))


def test_table():
    root = setup()
    p, where = root / "verdicts.csv", dict.fromkeys(names(), "4080")
    with open(p, "x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "env", "class"])
        for c in H.cells():
            for e in range(64):
                broken = c["cond"] == "waves_D4" and e in (22, 55)
                w.writerow([c["cond"], e, "dangerous_terminal" if broken else "safe_failure" if direction(c["cond"], e) == "beam" else "on_time"])
    t = H.table(p, "43OLD", where)
    assert t["counts"]["all"]["n"] == 2942 and t["counts"]["without_infeasible"]["n"] == 2830
    assert t["counts"]["all"]["dangerous"] == 0 and t["cells"]["waves_D4"]["n"] == 62           # the two broken starts are out
    assert t["counts"]["all"]["stopped_safely"] == 112 and t["counts"]["without_infeasible"]["stopped_safely"] == 0
    assert {c: v["machine"] for c, v in t["cells"].items()} == where
    refused(lambda: H.judge("43OLD", say), "46 of 46 cells are not complete")


def test_finished_43():
    """No step without the finished exam of chain 43 (new docking) as it was fetched: its pack, table, verdicts and job list."""
    for name in ("MANIFEST.txt", "runs/JUDGE_43_x/table.json", "runs/JUDGE_43_x/verdicts.csv", "runs/JUDGE_43_x/job_list.csv"):
        root = ready(setup())
        (root / "chain43" / name).write_text("changed\n", encoding="ascii")
        for step in (exam, lambda: H.judge("43OLD", say), lambda: H.check("43OLD", say), smoke):
            refused(step, "of the finished chain 43")
        assert RT.driven == []


def test_pairs():
    """After the verdicts: the same episodes as the finished chain 43, then 4 x 4; one other episode: no pairs; a changed certificate: refused."""
    kinds = ["on_time", "late", "safe_failure", "dangerous_terminal"]
    for fault in (None, "wind", "changed"):
        root = setup()
        done, dest, outs, jobs = root / "chain43/runs/JUDGE_43_x", root / "runs/JUDGE_43OLD_x", {}, []
        dest.mkdir()
        for c in H.cells():
            mine, theirs = root / "runs" / ("exam_43OLD_" + c["cond"]), root / "chain43/runs" / ("exam_43_" + c["cond"])
            for p in (mine, theirs):
                p.mkdir()
                rec = [{"env": e, "ep": 0, "scenario_hashes": dict(record(c["cond"], e, 0, False)["scenario_hashes"])} for e in range(64)]
                if fault == "wind" and p is theirs and c["cond"] == "wind_D2":
                    rec[7]["scenario_hashes"]["wind"] = "another"
                (p / H.CERT).write_text(json.dumps({"records": rec}), encoding="utf-8")
            outs[c["cond"]] = (mine, "4080")
            jobs += [[c["cond"], e, 0, str(theirs / H.CERT), H.sha(theirs / H.CERT)] for e in range(64)]
        for folder, step in ((dest, 1), (done, 4)):                      # old: by env; new: by env // 4: every pair the same number of times
            with open(folder / "verdicts.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["cell", "env", "class"])
                w.writerows([c["cond"], e, kinds[e // step % 4]] for c in H.cells() for e in range(64))
        with open(done / "job_list.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["cell", "env", "episode", "cert_path", "cert_sha256"])
            w.writerows(jobs)
        pin43(root)
        if fault == "changed":
            p = Path(jobs[-1][3])
            p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
            refused(lambda: H.against_43(outs, dest, say), "missing or changed")
            continue
        assert H.against_43(outs, dest, say) is (fault is None)
        if fault:
            assert H.rj(dest / "not_the_same_as_43.json")["different"] == {"wind_D2": {"7/0": ["wind"]}} and not (dest / "pairs.json").exists()
            continue
        got = H.rj(dest / "pairs.json")
        g = got["groups"]["all"]["pairs"]
        assert got["groups"]["all"]["n"] == 2942 == sum(sum(v.values()) for v in g.values()) and got["groups"]["without_infeasible"]["n"] == 2830
        assert got["cells"]["calm"] == {a: dict.fromkeys(g, 4) for a in g} and list(g) == ["on_time", "late", "stopped_safely", "dangerous"]
        want = {(a, b): 4 * 46 for a in g for b in g}                    # without waves D4 22 and 55: (2, 5 % 4) and (3, 13 % 4)
        want["stopped_safely", "late"] -= 1
        want["dangerous", "late"] -= 1
        assert {(a, b): n for a, v in g.items() for b, n in v.items()} == want
        with open(dest / "pairs.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2942 and sum(int(r["infeasible"]) for r in rows) == 112 and not any("on_time" in x for x in SAID)


def test_real_docking():
    """The real files: run_trial's chain 43 of this pack has the old docking policy, and its own training record asks for exactly the inputs the
    splice gives (width, clock, ticks, speed and yaw-rate scale, motion numbers, k table)."""
    from splice import artifacts, checks, config, policy_io
    facts = artifacts.check_chain(43)["docking"]
    assert (facts["run"], facts["timestep"], facts["sha256"]) == ("D02-DK-BB-43V2Cx3", 10800, H.rj(HERE / "CHAINS.json")["chains"]["43OLD"]["docking"]["checkpoint_sha256"])
    res = artifacts.resolve("docking", 43)
    ck = policy_io.load_checkpoint(res["checkpoint"])
    r = checks.check_training_config(config.SPECS["docking"], res["ppo_fix"], ck, ck.normalizer)
    assert r.ok and len(r.details["compared"]) == 11 and all(b is not None and a == b for _, a, b in r.details["compared"]), r.details
    assert not (HERE / "chains" / "DK43S").exists()


TESTS = (test_syntax, test_real_lists, test_limits, test_seed_check, test_look, test_chain_42_first, test_from_start_to_end, test_locks, test_seed_locks,
         test_chain, test_other_machine, test_smoke_stops, test_pause_and_resume, test_retry_and_memory, test_other_scenario, test_waves_pass,
         test_digits_pass, test_numbers_stop, test_cannot_compare_stops, test_search, test_real_conditions, test_real_places, test_table, test_finished_43,
         test_pairs, test_real_docking)

if __name__ == "__main__":
    import traceback
    L.lower()
    bad = 0
    with open(HERE / ("test_walk43old_4080.%s.txt" % time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())), "x", encoding="utf-8", buffering=1) as f:
        for one in TESTS:
            try:
                one()
                print("ok", one.__name__, file=f)
            except BaseException:  # noqa: BLE001
                bad += 1
                print("FAILED", one.__name__, traceback.format_exc(), file=f)
        print("ALL %d TESTS OK" % len(TESTS) if not bad else "%d OF %d TESTS FAILED" % (bad, len(TESTS)), file=f)
    sys.exit(1 if bad else 0)
