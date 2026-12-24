"""A10 moving basin v2: its own D7 pool file name and pin table (2026-11-26 night), CPU, no simulator.

Run: python -B tasks/hazard_nav/test_moving_basin_v2_pools.py   (CPU, 1 thread)

Before this change a v2 pool had the v1 tier-2 name (moving_basin__<vessel>[__seed<seed>].json.gz) and the env only
accepted the v1 pins of MANIFEST.json, so a v2 pool was refused at runtime. Now a v2 env reads
moving_basin__<vessel>__seed<seed>__mb2.json.gz pinned in d7_pools/MANIFEST_moving_basin2.json, and only when the
pin and the pool carry the ladder stamp of its own runtime ladder (the v2 geometry hash does not include the speeds).
The real-pool test loads the pinned seed-41041 pools from pool_directory() (USVBENCH_D7_POOL_DIR) and is skipped
when they are not deployed there.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
HERE = Path(__file__).resolve().parent
TASKS = HERE.parent
NS = "_mb2pools"
if NS not in sys.modules:
    _pkg = ModuleType(NS)
    _pkg.__path__ = [str(TASKS)]
    sys.modules[NS] = _pkg
    for _folder in TASKS.iterdir():
        if _folder.is_dir() and _folder.name != "__pycache__":
            _sub = ModuleType(NS + "." + _folder.name)
            _sub.__path__ = [str(_folder)]
            sys.modules[NS + "." + _folder.name] = _sub
J = importlib.import_module(NS + ".hazard_nav.journal_hazard_nav")
MB_ENV = "USVBENCH_MOVING_BASIN_VERSION"
VESSELS = ("blueboat_v2", "wamv_vrx_v2_opt1")
SEED = 41041


def cfg(vessel="blueboat_v2", seed=SEED, tier=2, pool=None, task="moving_basin"):
    return SimpleNamespace(journal_task=task, vehicle=vessel, seed=seed, journal_geometry_tier=tier,
                           journal_d7_pool=pool, journal_d7_pool_dir=None, hazard_wall_version=1)


def v2():
    return mock.patch.dict(os.environ, {MB_ENV: "2"})


def v1():
    return mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if k != MB_ENV}, clear=True)


class Names(unittest.TestCase):
    def test_own_name_never_the_v1_name(self):
        for vessel in VESSELS:
            name = J.pool_file_name_mb2(vessel, SEED)
            self.assertEqual(name, "moving_basin__%s__seed41041__mb2.json.gz" % vessel)
            self.assertNotEqual(name, J.pool_file_name("moving_basin", vessel, SEED))
            self.assertNotEqual(name, J.pool_file_name("moving_basin", vessel))
        self.assertNotIn(J.MB2_POOL_MANIFEST, ("MANIFEST.json", "MANIFEST_T29.json", "MANIFEST_wall2.json"))

    def test_stamp_is_the_runtime_ladder(self):
        MB = J.moving_basin_v2_module()
        for vessel in VESSELS:
            s = J.mb2_ladder_stamp(vessel)
            self.assertEqual(s["ladder_mu"], list(MB.PINNED_LADDER[vessel]))
            self.assertEqual((s["ladder_version"], s["ruler"], s["rule"], s["tier"], s["moving_basin_version"]),
                             (MB.LADDER_VERSION, MB.RULER, MB.RULE_NAME, 2, 2))
        with self.assertRaises(ValueError):
            J.mb2_ladder_stamp("not_a_journal_vessel")


class Pins(unittest.TestCase):
    def test_in_repo_pin_file(self):
        m = J.load_mb2_pool_manifest()
        self.assertEqual(m["schema"], J.MB2_POOL_SCHEMA)
        pools = m["seeds"][str(SEED)]["pools"]
        self.assertEqual(sorted(pools), sorted(J.pool_file_name_mb2(v, SEED) for v in VESSELS))
        for seed in (SEED, 42):                                   # A10 follow-up: seed 42 pinned for B04
            pools = m["seeds"][str(seed)]["pools"]
            self.assertEqual(sorted(pools), sorted(J.pool_file_name_mb2(v, seed) for v in VESSELS))
            for vessel in VESSELS:
                e = pools[J.pool_file_name_mb2(vessel, seed)]
                self.assertEqual(e["moving_basin_v2"], J.mb2_ladder_stamp(vessel))
                self.assertEqual(e["admission"], J.MB2_ADMISSION)
                self.assertEqual(e["keys_offered"], 128)
                for level, (offered, admitted, missing) in enumerate(e["per_dose_counts"]):
                    self.assertEqual((offered, offered - admitted), (128, missing))
                    self.assertEqual(missing, sum(1 for d, _, _ in e["level_not_applicable"] if d == level))
        for vessel in VESSELS:                                     # 41041: levels 0-3 admit every key (RESULT 11.1)
            e = m["seeds"][str(SEED)]["pools"][J.pool_file_name_mb2(vessel, SEED)]
            self.assertEqual([row[1] for row in e["per_dose_counts"]], [128, 128, 128, 128, 120])
        for seed, last in ((11002, 122), (11001, 123)):             # WAM-V, pinned 2026-12-22 (大脑 12-22 item 3)
            e = m["seeds"][str(seed)]["pools"][J.pool_file_name_mb2("wamv_vrx_v2_opt1", seed)]
            self.assertEqual(e["moving_basin_v2"], J.mb2_ladder_stamp("wamv_vrx_v2_opt1"))
            self.assertEqual([row[1] for row in e["per_dose_counts"]], [128, 128, 128, 128, last])

    def test_pin_file_of_another_ladder_version_is_refused(self):
        m = J.load_mb2_pool_manifest()
        for field, bad in (("ladder_version", "owner_4level_v1"), ("schema", "x"), ("ruler", "x"),
                           ("moving_basin_version", 1), ("admission", "joint"),
                           ("schema", "usvbench.g77.d7_pool_manifest_moving_basin2/1")):
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / J.MB2_POOL_MANIFEST).write_text(json.dumps(dict(m, **{field: bad})), encoding="ascii")
                with self.assertRaises(ValueError):
                    J.load_mb2_pool_manifest(tmp)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                J.load_mb2_pool_manifest(tmp)


class Resolve(unittest.TestCase):
    def test_v2_env_goes_to_its_own_pins_v1_unchanged(self):
        with v2(), mock.patch.object(J, "resolve_d7_pool_mb2", return_value=("pool", "meta")) as hit:
            self.assertEqual(J.resolve_d7_pool(cfg()), ("pool", "meta"))
            self.assertEqual(hit.call_count, 1)
            with self.assertRaises(ValueError):            # an explicit (e.g. v1) path is refused under v2
                J.resolve_d7_pool(cfg(pool="moving_basin__blueboat_v2.json.gz"))
            try:
                J.resolve_d7_pool(cfg(task="reach"))          # other tasks never take the v2 branch
            except (ValueError, FileNotFoundError):
                pass
        self.assertEqual(hit.call_count, 1)
        with v1(), mock.patch.object(J, "resolve_d7_pool_mb2") as miss:
            try:
                J.resolve_d7_pool(cfg())
            except (ValueError, FileNotFoundError):
                pass
            miss.assert_not_called()
        in_memory = object()
        with v2():
            self.assertIs(J.resolve_d7_pool(cfg(pool=in_memory))[0], in_memory)

    def test_v2_refuses_other_tiers_unpinned_seeds_and_another_ladder(self):
        with v2():
            with self.assertRaises(ValueError):
                J.resolve_d7_pool_mb2(cfg(tier=1))
            with self.assertRaises(ValueError):
                J.resolve_d7_pool_mb2(cfg(seed=11003))              # no pin for this seed
            with self.assertRaises(ValueError):                    # 11001: wamv only (2026-12-22)
                J.resolve_d7_pool_mb2(cfg(vessel="blueboat_v2", seed=11001))
            MB = J.moving_basin_v2_module()
            old = MB.PINNED_LADDER["blueboat_v2"]
            try:
                MB.PINNED_LADDER["blueboat_v2"] = old[:4] + (0.5712600810841268,)   # the straight ladder's D4
                with self.assertRaises(ValueError) as ctx:
                    J.resolve_d7_pool_mb2(cfg())
                self.assertIn("another moving-basin-v2 ladder", str(ctx.exception))
            finally:
                MB.PINNED_LADDER["blueboat_v2"] = old

    def test_real_pinned_pools_load(self):
        for seed, vessels in ((SEED, VESSELS), (42, VESSELS), (11002, ("blueboat_v2",))):   # 11002: 2026-12-11
            for vessel in vessels:
                path = J.pool_directory(None) / J.pool_file_name_mb2(vessel, seed)
                if not path.is_file():
                    self.skipTest("moving basin v2 pools not deployed in %s (set USVBENCH_D7_POOL_DIR)" % path.parent)
                with v2():
                    pool, meta = J.resolve_d7_pool(cfg(vessel, seed=seed))
                entry = J.load_mb2_pool_manifest()["seeds"][str(seed)]["pools"][path.name]
                self.assertTrue(pool.per_level)
                self.assertEqual(pool.pool_digest, entry["pool_digest"])
                self.assertEqual(pool.keys_admitted, entry["keys_admitted"])
                self.assertEqual([list(r) for r in pool.per_dose_counts], entry["per_dose_counts"])
                self.assertEqual(sorted([d, k.env, k.episode] for (k, d) in pool.level_records),
                                 entry["level_not_applicable"])
                self.assertEqual(meta["provenance"]["moving_basin_v2"], J.mb2_ladder_stamp(vessel))
                self.assertTrue(meta["pool_manifest_path"].endswith(J.MB2_POOL_MANIFEST))


if __name__ == "__main__":
    unittest.main()
