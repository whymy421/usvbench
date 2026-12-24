"""A10 moving basin v2: full CPU check on the 128 keys of seed 41041 (envs 0-63 x episodes 0-1), both vessels.

  python -B scripts/moving_basin_v2_check.py --out <json> [--reference <v1 fingerprints json>] [--vessel V]

Per vessel: the ruler table (tasks/_shared/moving_basin_v2.tier_table), then for every key the v2 layout
(build_layout(moving_basin_version=2)), every mover's displacement over 1 s at every dose, and the timed passage
witness at every dose (found, independently verified, arrival time, k = arrival / direct run). With --reference,
also the v1 fingerprint of every key (default switch) against the pre-A10 reference. One thread, CPU only.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "tasks" / "_shared"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


L = load("a10_check_layouts", SHARED / "journal_layouts_v2.py")
MB = load("a10_check_mbv2", SHARED / "moving_basin_v2.py")
T = load("a10_check_tests", SHARED / "test_moving_basin_v2.py")     # key_rng (torch-free scenario stream)
cfg = L.cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference")
    ap.add_argument("--vessel", action="append")
    ap.add_argument("--envs", type=int, default=64)
    a = ap.parse_args()
    os.environ.pop(MB.ENV_VAR, None)
    ref = json.loads(Path(a.reference).read_text(encoding="ascii"))["fingerprints"] if a.reference else None
    vessels = a.vessel or ["blueboat_v2", "wamv_vrx_v2_opt1"]
    out = {"schema": "usvbench.a10.moving_basin_v2_check/1", "seed": T.SEED, "tier": 2,
           "keys": "envs 0-%d x episodes 0-1" % (a.envs - 1), "ruler": MB.RULER, "rule": MB.RULE_NAME,
           "horizon_k": MB.HORIZON_K, "module_sha256": hashlib.sha256((SHARED / "moving_basin_v2.py").read_bytes()).hexdigest(),
           "vessels": {}}
    t_start = time.time()
    for vessel in vessels:
        rec = cfg.vessel_record(vessel)
        p = cfg.resolve_task_geometry("moving_basin", 2, vessel)
        table = MB.tier_table(p, rec.geometry)
        ladder = MB.PINNED_LADDER[vessel]
        assert table["ladder"] == ladder, (table["ladder"], ladder)
        vout = {"tier_table": table, "keys": {}, "v1_identical": None}
        v1_ok = 0
        for env in range(a.envs):
            for ep in range(2):
                tag = "%d/%d" % (env, ep)
                rowk = {}
                if ref is not None:
                    v1 = L.build_layout("moving_basin", 2, vessel, T.key_rng(env, ep))
                    same = MB.layout_fingerprint(v1) == ref["%s/%s" % (vessel, tag)]
                    rowk["v1_identical"] = same
                    v1_ok += int(same)
                lay = L.build_layout("moving_basin", 2, vessel, T.key_rng(env, ep), moving_basin_version=2)
                m = lay.extras["moving"]
                ids = list(m["base_slots"])
                kinds = np.asarray(m["kind"])
                rowk.update(attempts=int(lay.attempts), geometry_hash=lay.geometry_hash,
                            deadline_s=float(lay.deadline_s), disc_y0_m=float(lay.centers[m["disc_slot"], 1]),
                            doses=[])
                for dose, mu in enumerate(ladder):
                    params = np.array(m["params"], dtype=np.float64)
                    params[ids, 5] = mu * m["top_speed_m_s"]
                    a0 = L.moving_positions(lay.centers, kinds, params, 0.0)
                    a1 = L.moving_positions(lay.centers, kinds, params, 1.0)
                    moved = np.linalg.norm(a1[ids] - a0[ids], axis=1)
                    res = MB.timed_passage(lay, rec.geometry, mu)
                    rowk["doses"].append(dict(
                        dose=dose, mu=mu, min_mover_displacement_1s_m=float(moved.min()),
                        all_movers_move=bool(np.all(moved > 0.0)), found=res["found"], verified=res["verified"],
                        arrival_s=res["arrival_s"], k_direct=res["k_direct"],
                        verify_min_clearance_m=res["verify_min_clearance_m"],
                        witness=[list(map(float, q)) for q in res["trajectory"]] if res["trajectory"] else None))
                vout["keys"][tag] = rowk
                print(vessel, tag, "%.0fs" % (time.time() - t_start),
                      [(r["found"] and r["verified"], None if r["k_direct"] is None else round(r["k_direct"], 3))
                       for r in rowk["doses"]], flush=True)
        if ref is not None:
            vout["v1_identical"] = "%d/%d" % (v1_ok, 2 * a.envs)
        summ = []
        for dose in range(5):
            rows = [k["doses"][dose] for k in vout["keys"].values()]
            ks = sorted(r["k_direct"] for r in rows if r["found"] and r["verified"])
            summ.append(dict(dose=dose, mu=ladder[dose], keys=len(rows),
                             verified=sum(1 for r in rows if r["found"] and r["verified"]),
                             movers_move=sum(1 for r in rows if r["all_movers_move"]),
                             k_min=ks[0] if ks else None, k_median=ks[len(ks) // 2] if ks else None,
                             k_max=ks[-1] if ks else None,
                             within_1_5=sum(1 for k in ks if k <= 1.5), within_2_6=sum(1 for k in ks if k <= 2.6),
                             min_clearance_m=min((r["verify_min_clearance_m"] for r in rows
                                                  if r["verify_min_clearance_m"] is not None), default=None)))
        vout["summary"] = summ
        out["vessels"][vessel] = vout
        Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    out["elapsed_s"] = time.time() - t_start
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
