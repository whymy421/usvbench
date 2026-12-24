"""python -B build_t11exam.py SHEET: the formal exam pack of task 11 seed 42 M2 (PHT11D-BB-42M2 agent_14400).
Exam tree = the training tree 3d91c168 (pack_pht11d_873887a tree.zip) + ONE change: seeds["11001"] added to
tasks/path_hazard/journal_d7/d7_pool_manifest.json (owner 12-17 A), from poolwork/out_11001 made by the G48 tool
tools_path_hazard/admit_d7_pool.py on that same tree (the same tool reproduced the pinned 11002 files byte for byte)."""
import difflib, glob, hashlib, json, shutil, sys, zipfile
from pathlib import Path
SHEET = sys.argv[1]
U = Path(r"E:\Storage\Projects\USVBench"); N = U / "t11exam_20261217"; W = N / "poolwork"; P = N / "pack"; I = P / "incoming"
G49 = Path(r"E:\Storage\Projects\D_Consolidated_20260929\claude code\codex_tasks\20261014_g49_v265\work\bundle_g49")
FC = U / "fc_exam_20261215" / "pack" / "common" / "incoming"
TRAIN_TREE = "3d91c168a66aeb02e2e6914e08fd98e7258d8e885591529445c64dd76738dc13"
BING = "2397dd92547b63967a5e48c91682e87351aee39e6ff08e742bb437e34ae99a5a"
REL = "tasks/path_hazard/journal_d7/d7_pool_manifest.json"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not P.exists()
sys.path.insert(0, str(W / "repo" / "scripts")); import code_tree
assert code_tree.manifest_from_tree(W / "repo")[2] == TRAIN_TREE
# 1. exam tree
T = P / "tree"; shutil.copytree(W / "repo", T)
raw = (T / REL).read_bytes(); man = json.loads(raw)
assert (json.dumps(man, indent=1, sort_keys=True) + "\n").encode("ascii") == raw, "manifest layout"
assert "11001" not in man["seeds"]
ev = json.loads((W / "out_11001" / "d7_pool_manifest.json").read_text())
assert ev["eval_seed"] == 11001 and ev["envs"] == 64 and ev["episodes"] == 2 and ev["tier"] == 2
v = {k: x for k, x in ev["vessels"]["blueboat_v2"].items() if k not in ("failed_dose_histogram", "total_bytes")}
assert sorted(v) == sorted(man["seeds"]["11002"]["vessels"]["blueboat_v2"]), sorted(v)
pools = {}
I.mkdir(parents=True); (I / "pools").mkdir()
for d, f in v["files"].items():
    src = W / "out_11001" / f["file"]; name = f["file"].replace(".json.gz", "_seed11001.json.gz")
    assert sha(src) == f["sha256"]; shutil.copyfile(src, I / "pools" / name); f["file"] = name; pools[name] = f["sha256"]
man["seeds"]["11001"] = {"eval_seed": 11001, "envs": 64, "episodes": 2, "tier": 2, "vessels": {"blueboat_v2": v}}
new = (json.dumps(man, indent=1, sort_keys=True) + "\n").encode("ascii"); (T / REL).write_bytes(new)
diff = list(difflib.unified_diff(raw.decode().splitlines(), new.decode().splitlines(), "train/" + REL, "exam/" + REL, lineterm="", n=0))
tid = code_tree.manifest_from_tree(T)[2]
# 2. 41041 pools (pins of the tree) + appearing 41041
for d, f in man["seeds"]["41041"]["vessels"]["blueboat_v2"]["files"].items():
    assert sha(G49 / f["file"]) == f["sha256"], f["file"]; shutil.copyfile(G49 / f["file"], I / "pools" / f["file"]); pools[f["file"]] = f["sha256"]
TP = U / "task11_seg3_20261216" / "pack_pht11d_873887a" / "upload" / "pools"   # 11002 for the recheck (try 2: missing in try 1)
for d, f in man["seeds"]["11002"]["vessels"]["blueboat_v2"]["files"].items():
    assert sha(TP / f["file"]) == f["sha256"], f["file"]; shutil.copyfile(TP / f["file"], I / "pools" / f["file"]); pools[f["file"]] = f["sha256"]
am = json.loads((T / "tasks/path_hazard/appearing_pools/MANIFEST.json").read_text())["pools"]["path_hazard__blueboat_v2__s41041.json.xz"]
assert sha(G49 / am["file"]) == am["sha256"]; shutil.copyfile(G49 / am["file"], I / "pools" / am["file"]); pools[am["file"]] = am["sha256"]
# 3. tree zip (forward slashes, bytes as they are), then drop the folder
with zipfile.ZipFile(P / "tree.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(T.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            z.write(p, p.relative_to(T).as_posix())
shutil.rmtree(T)
# 4. run, reference certificate, wrapper, ledger tool, cells, program
R = P / "runs" / "PHT11D-BB-42M2"; shutil.copytree(N / "pull" / "PHT11D-BB-42M2", R)
CK = "skrl/ppo_path_hazard_blueboat_s42_mixture/checkpoints/agent_14400.pt"
rec = json.loads((R / "training_record.json").read_text()); hit = [c for c in rec["checkpoints"] if c["timestep"] == 14400]
assert len(hit) == 1 and hit[0]["sha256"] == sha(R / CK) and sha(R / CK).startswith("4b1a03bee1cb")
shutil.copyfile(N / "pull" / "ref_p090.json", I / "ref_p090.json")
for f in ("run_cell_a11.py", "a11_gate_ledger.py", "d01dock_common.py"):   # 12-17: the ledger imports d01dock_common
    shutil.copyfile(FC / f, I / f)
cl = json.loads((U / "ring44_exam_20261217" / "pack" / "incoming" / "cells_ring.json").read_text())
cl = [c for c in cl if c["cond"] != "calm_t3"]; assert len(cl) == 47
(I / "cells_t11.json").write_bytes((json.dumps(cl, indent=1) + "\n").encode("ascii"))
prog = (N / "src" / "run_t11exam.py").read_bytes().replace(b"@SHEET@", SHEET.encode()); (I / "run_t11exam.py").write_bytes(prog)
doc = {"sheet": SHEET, "n_cells": 53,
       "task": {"name": "path_hazard", "tree_id": tid, "training_tree_id": TRAIN_TREE, "pool_sha": pools, "kext_sha256": BING, "limit_s": 1800,
                "flags": ["--a11-obs-clock", "on", "--a11-decision-hz", "10", "--a11-obs-speed-norm", "vessel_top",
                          "--a11-obs-yawrate-norm", "vessel_rmax", "--a11-kext-table", "bing"],
                "env": {"USVBENCH_REFEREE": "vnext", "USVBENCH_SA_RULE": "state_anchored_v4"}},
       "model": {"code": "PHT42M2", "seed": 42, "run": "PHT11D-BB-42M2", "checkpoint": CK, "checkpoint_sha256": hit[0]["sha256"],
                 "training_record_sha256": sha(R / "training_record.json"), "ref_cert_sha256": sha(I / "ref_p090.json"),
                 "selected": "p090 agent_14400 (calm 11002: 62 reached / 54 on time / 2 crashes)"}}
(I / "models.json").write_bytes((json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("ascii"))
shutil.copyfile(U / "task11_seg3_20261216" / "pack_pht11d_873887a" / "upload" / "tree.zip", P / "tree_train.zip")   # recheck v2
doc["recheck_seed_files"] = sorted(k for k in pools if "seed11002" in k)
(I / "models.json").write_bytes((json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("ascii"))
(P / "exam_t11.py").write_bytes((N / "src" / "exam_t11.py").read_bytes())
(N / "diff_exam_tree.txt").write_text("\n".join(diff) + "\n", encoding="utf-8")
L = [p for p in sorted(P.rglob("*")) if p.is_file() and p.name != "MANIFEST.txt"]
(P / "MANIFEST.txt").write_bytes("".join("%s  %s\n" % (sha(p), p.relative_to(P).as_posix()) for p in L).encode())
print(len(L), "files | exam tree", tid, "| train tree", TRAIN_TREE[:12], "| diff lines", sum(1 for d in diff if d[:1] in "+-" and d[:3] not in ("+++", "---")),
      "| MANIFEST", sha(P / "MANIFEST.txt"), "| program", sha(I / "run_t11exam.py"), "| models", sha(I / "models.json"))
