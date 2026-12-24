"""A10 follow-up (controller decision 2026-11-26): moving basin v2 admitted PER LEVEL; a level a key does not admit
is NOT APPLICABLE (never frozen-pillar scoring). CPU, 1 thread, no simulator (the env test runs the REAL HazardNavEnv
on the journal_test_support stub).

Run: python -B tasks/hazard_nav/test_moving_basin_v2_level_na.py

Keys: seed 41041, BlueBoat, envs 0..6 x episode 0. Key 41041/6/0 is rejected at level 4 only
(RESULT_moving_basin_v2_20261127.md 11.1: BlueBoat level-4 rejections 6/0 10/0 15/1 26/1 34/0 42/1 52/0 63/1); every
other key admits all five levels. Before this change (joint ladder) key 6/0 ran with frozen pillars at EVERY level.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
MB_ENV = "USVBENCH_MOVING_BASIN_VERSION"
os.environ[MB_ENV] = "2"                      # this whole file is about the v2 basin (layouts are built under it)
HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent / "scripts"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SCRIPTS))
import torch  # noqa: E402

torch.set_num_threads(1)
import journal_test_support as S  # noqa: E402

RESTORE = S.install_isaaclab_stubs()
FAM = S.load_family()
J = FAM.journal
D = FAM.dynamic
import d7_exposure  # noqa: E402

CERTIFICATE = importlib.import_module(S.ROOT + "._shared.conditions.certificate")
TASK, VESSEL, SEED, TIER = "moving_basin", "blueboat_v2", 41041, 2
ENVS, NA_ENV = 7, 6
_CACHE = {}


def ladders():
    if "ladders" not in _CACHE:
        suite = D.DynamicSuiteConfig(enabled=True, vessel_id=VESSEL)
        out, scenarios = [], {}
        for env in range(ENVS):
            sc = J.build_scenario(TASK, VESSEL, TIER, SEED, env, 0)
            k = J.d7_key(sc)
            scenarios[k] = sc
            out.append((k, D.build_ladder(J.d7_context(sc), k, suite)))
        _CACHE.update(ladders=out, scenarios=scenarios, suite=suite)
    return _CACHE["ladders"]


def e4(joint):
    name = "joint" if joint else "per_level"
    if name not in _CACHE:
        _CACHE[name] = D.admit_ladders(ladders(), joint=joint)
    return _CACHE[name]


def key(env):
    return D.EpisodeKey(SEED, env, 0, "d7_" + TASK)


def per_level_pool():
    return J.HazardD7Pool.from_admission(e4(False), per_level=True)


def stamp_of(assignment):
    row = J.NotAdmittedBridge._new_row(None, assignment, _CACHE["scenarios"][assignment.key])
    return J.not_admitted_stamp(row, assignment.key.env, "timeout", 1.0 / 60.0)


class PerLevelPool(unittest.TestCase):
    def test_rejected_only_at_level4_keeps_moving_pillars_at_levels_0_to_3(self):
        pool = per_level_pool()
        for dose in range(4):
            a = pool.assignment(key(NA_ENV), dose)
            self.assertNotIsInstance(a, J.NotAdmittedAssignment)
            encounter = a.candidate.request.encounter
            self.assertEqual(encounter.dose, dose)
            self.assertEqual(encounter.meta("moving_basin_version"), 2)
            movers = [o for o in encounter.intruders if o.kind == "translate"]
            self.assertTrue(movers and all(o.speed_bound_mps > 0.0 for o in movers))
        na = pool.assignment(key(NA_ENV), 4)
        self.assertIsInstance(na, J.NotAdmittedAssignment)
        self.assertTrue(na.level_not_applicable)
        self.assertEqual({r[0] for r in na.reasons}, {4})              # the level's own rejection, no joint echo
        self.assertEqual(na.record.primary_reason().split(":")[0], "no_witness_in_frozen_search")
        self.assertEqual(na.record.geometry_id, _CACHE["scenarios"][key(NA_ENV)].geometry_id)
        self.assertEqual(set(pool.level_records), {(key(NA_ENV), 4)})
        self.assertEqual(pool.per_dose_counts, ((ENVS, ENVS, 0),) * 4 + ((ENVS, ENVS - 1, 1),))
        self.assertEqual((pool.keys_admitted, pool.keys_not_admitted), (ENVS, 0))
        for env in range(ENVS - 1):                                      # every other key: all five levels
            for dose in range(5):
                self.assertNotIsInstance(pool.assignment(key(env), dose), J.NotAdmittedAssignment)

    def test_joint_pool_unchanged(self):
        pool = J.HazardD7Pool.from_admission(e4(True))
        self.assertFalse(pool.per_level)
        self.assertEqual(pool.level_records, {})
        for dose in range(5):
            a = pool.assignment(key(NA_ENV), dose)
            self.assertIsInstance(a, J.NotAdmittedAssignment)
            self.assertFalse(a.level_not_applicable)
        self.assertEqual(pool.per_dose_counts, ((ENVS, ENVS - 1, 1),) * 5)
        with self.assertRaises(ValueError):
            J.HazardD7Pool.from_admission(e4(True), per_level=True)
        with self.assertRaises(ValueError):
            J.HazardD7Pool.from_admission(e4(False))                  # a per-dose pool is never read as joint

    def test_document_round_trip_and_refusals(self):
        suite = _CACHE.get("suite") or (ladders() and _CACHE["suite"])
        offered = [k for k, _ in ladders()]
        grid = {"num_envs": ENVS, "episodes": [0], "seed": SEED, "tier": TIER}
        geometry = {k: s.geometry_id for k, s in _CACHE["scenarios"].items()}
        with tempfile.TemporaryDirectory() as tmp:
            doc = J.pool_document(e4(False), task=TASK, vessel=VESSEL, tier=TIER, seed=SEED, suite=suite,
                                  offered=offered, grid=grid, provenance={}, geometry_ids=geometry, per_level=True)
            self.assertEqual((doc["admission"], doc["joint"]), (J.MB2_ADMISSION, False))
            path = Path(tmp) / "per_level.json.gz"
            sha = J.write_pool_file(doc, path)
            pool = J.load_d7_pool(path, task=TASK, vessel=VESSEL, tier=TIER, seed=SEED, suite=suite,
                                  expected_sha256=sha, per_level=True)
            self.assertEqual(pool.pool_digest, e4(False).pool_digest)
            self.assertEqual(pool.level_records, per_level_pool().level_records)
            with self.assertRaises(ValueError):
                J.load_d7_pool(path, task=TASK, vessel=VESSEL, tier=TIER, seed=SEED, expected_sha256=sha)
            joint = J.pool_document(e4(True), task=TASK, vessel=VESSEL, tier=TIER, seed=SEED, suite=suite,
                                    offered=offered, grid=grid, provenance={}, geometry_ids=geometry)
            self.assertNotIn("admission", joint)                          # every joint document unchanged
            jpath = Path(tmp) / "joint.json.gz"
            jsha = J.write_pool_file(joint, jpath)
            J.load_d7_pool(jpath, task=TASK, vessel=VESSEL, tier=TIER, seed=SEED, expected_sha256=jsha)
            with self.assertRaises(ValueError):
                J.load_d7_pool(jpath, task=TASK, vessel=VESSEL, tier=TIER, seed=SEED, expected_sha256=jsha,
                               per_level=True)
            with self.assertRaises(ValueError):
                J.pool_document(e4(True), task=TASK, vessel=VESSEL, tier=TIER, seed=SEED, suite=suite,
                                offered=offered, grid=grid, provenance={}, per_level=True)

    def test_not_applicable_stamp_label(self):
        na = per_level_pool().assignment(key(NA_ENV), 4)
        envelope = stamp_of(na)
        CERTIFICATE.verify_dynamic_hazard_stamp(envelope)
        payload = envelope["payload"]
        self.assertEqual(payload["not_admitted"]["not_applicable"],
                         {"level": 4, "admission": J.MB2_ADMISSION, "scored": False})
        self.assertEqual(payload["not_admitted"]["rule"], J.MB2_LEVEL_NA_RULE)
        self.assertEqual(payload["semantics"]["moving_basin_v2_level"], J.MB2_LEVEL_NA_RULE)
        self.assertEqual(J.mb2_level_not_applicable(envelope), payload["not_admitted"]["not_applicable"])
        kind, reasons = d7_exposure.exposure_of(envelope)                # the D16 wire form every reader knows
        self.assertEqual(kind, d7_exposure.NOT_ADMITTED)
        self.assertEqual(reasons[0].split(":")[0], "no_witness_in_frozen_search")
        self.assertIsNone(d7_exposure.runtime_exposure(envelope))
        self.assertEqual(d7_exposure.exposure_summary([envelope], 4)["not_admitted"], 1)
        # a joint pool's not-admitted stamp carries none of it (D16 rule unchanged)
        old = stamp_of(J.HazardD7Pool.from_admission(e4(True)).assignment(key(NA_ENV), 4))
        self.assertNotIn("not_applicable", old["payload"]["not_admitted"])
        self.assertNotIn("moving_basin_v2_level", old["payload"]["semantics"])
        self.assertEqual(old["payload"]["not_admitted"]["rule"], J.D16_RULE)
        self.assertIsNone(J.mb2_level_not_applicable(old))

    def test_header_block_only_for_per_level_pools(self):
        block = J.pool_header_extra(per_level_pool())["moving_basin_v2"]
        self.assertEqual(block["admission"], J.MB2_ADMISSION)
        self.assertEqual(block["per_level_counts"][4], [ENVS, ENVS - 1, 1])
        self.assertNotIn("moving_basin_v2", J.pool_header_extra(J.HazardD7Pool.from_admission(e4(True))))


class Certificate(unittest.TestCase):
    """cert_v3's A10 helpers on records of a per-level cell (the writer calls exactly these)."""

    def setUp(self):
        import cert_v3
        self.C = cert_v3

    def test_vnext_rate_denominator_is_applicable_records(self):
        """GPT code audit 2026-11-29 item 2: an APPLICABLE record without a v-next verdict must not shrink the
        denominator (before: 3 of 5 judged = 0.6 instead of the 3 of 6 applicable); the rate is null then."""
        C = self.C
        app = {"level": 4, "applicable": True}
        recs = [{"env": e, "ep": 0, "success": e % 2 == 0, "termination_reason": "x", C.MB2_LEVEL_FIELD: dict(app),
                 "referee_vnext": {"success_vnext": e % 2 == 0}} for e in range(6)]
        cell = C.mb2_level_cell(recs, 4, True)
        self.assertEqual((cell["success_vnext"], cell["success_vnext_unjudged"], cell["success_vnext_rate"]),
                         (3, 0, 0.5))
        recs[1]["referee_vnext"] = {"verdict": None}                     # applicable, no verdict (writer gave up)
        cell = C.mb2_level_cell(recs, 4, True)
        self.assertEqual((cell["success_vnext"], cell["success_vnext_judged"], cell["success_vnext_unjudged"]),
                         (3, 5, 1))
        self.assertIsNone(cell["success_vnext_rate"])                    # never 3 / 5
        self.assertIn("applicable records", cell["success_vnext_denominator"])

    def test_level_blocks_cell_and_vnext(self):
        C = self.C
        pool = per_level_pool()
        na = stamp_of(pool.assignment(key(NA_ENV), 4))
        kind, reasons = d7_exposure.exposure_of(na)
        block = C.mb2_level_block(na, kind, reasons, 4)
        self.assertEqual((block["level"], block["applicable"], block["rule"]), (4, False, J.MB2_LEVEL_NA_RULE))
        with self.assertRaises(ValueError):
            C.mb2_level_block(na, kind, reasons, 3)                     # a level-4 label in a level-3 cell
        old = stamp_of(J.HazardD7Pool.from_admission(e4(True)).assignment(key(NA_ENV), 4))
        with self.assertRaises(ValueError):                              # a bare D16 stamp in a per-level cell
            C.mb2_level_block(old, *d7_exposure.exposure_of(old), 4)
        self.assertEqual(C.mb2_level_block({"payload": {}}, d7_exposure.ADMITTED, (), 4),
                         {"level": 4, "applicable": True})
        records = [{"env": e, "ep": 0, "success": e % 2 == 0, "termination_reason": "success" if e % 2 == 0
                    else "collision", C.MB2_LEVEL_FIELD: {"level": 4, "applicable": True},
                    "referee_vnext": {"success_vnext": e % 2 == 0}} for e in range(6)]
        records.append({"env": NA_ENV, "ep": 0, "success": True, "termination_reason": "success",
                        C.MB2_LEVEL_FIELD: block, "referee_vnext": {"verdict": None}})
        cell = C.mb2_level_cell(records, 4, True)
        self.assertEqual((cell["records"], cell["applicable"], cell["not_applicable"]), (7, 6, 1))
        self.assertEqual(cell["not_applicable_keys"], [[NA_ENV, 0]])
        self.assertEqual((cell["success"], cell["success_rate"]), (3, 0.5))      # the N/A success is not counted
        self.assertEqual((cell["success_vnext"], cell["success_vnext_judged"], cell["success_vnext_rate"]), (3, 6, 0.5))
        self.assertEqual(cell["termination_reasons_applicable"], {"collision": 3, "success": 3})
        with self.assertRaises(ValueError):
            C.mb2_level_cell(records[:-1] + [{"env": 6, "ep": 0}], 4, False)   # a record without its block
        unverified = []
        verdict = C.referee_vnext_fields({"env": NA_ENV, "ep": 0, "success": True},
                                         {"task_id": "Isaac-Journal-MovingBasin-BlueBoat-v0"}, unverified,
                                         not_applicable=block)
        self.assertIsNone(verdict["verdict"])
        self.assertEqual(verdict["not_applicable"], block)
        self.assertEqual(unverified, [])                                 # by design, never an unverified note
        import validate_cert_v3                                          # the explicit no-verdict record passes
        self.assertEqual(validate_cert_v3.referee_vnext_record_errors({"referee_vnext": verdict, "success": True}),
                         [])


class EnvRows(unittest.TestCase):
    """The REAL HazardNavEnv: key 41041/6/0 moves at level 3 and is not applicable at level 4."""

    def make(self, level):
        cfg = S.journal_cfg(FAM, TASK, VESSEL, tokens=("dynamic=D%d" % level,), seed=SEED, num_envs=ENVS,
                            pool=per_level_pool())
        env = S.make_env(FAM, cfg)
        env.robot.integrate = lambda dt: None
        env.reset()
        return env

    def test_level3_moves_level4_not_applicable(self):
        env = self.make(3)
        self.assertFalse(any(env._d7_bridge.is_not_admitted(i) for i in range(ENVS)))
        episode = env._d7_bridge.adapter.episodes[NA_ENV]
        self.assertEqual(episode.assignment.candidate.request.encounter.dose, 3)
        movers = [o for o in episode.objects if o.kind == "translate"]
        self.assertTrue(movers and all(o.speed_bound_mps > 0.0 for o in movers))
        self.assertEqual(env.dynamic_hazard_header["moving_basin_v2"]["admission"], J.MB2_ADMISSION)
        env = self.make(4)
        self.assertEqual([env._d7_bridge.is_not_admitted(i) for i in range(ENVS)], [False] * NA_ENV + [True])
        env.step(S.zero_action(env))
        envelope = env._d7_bridge.finish(NA_ENV, "timeout")
        self.assertEqual(J.mb2_level_not_applicable(envelope),
                         {"level": 4, "admission": J.MB2_ADMISSION, "scored": False})
        self.assertEqual(d7_exposure.exposure_of(envelope)[0], d7_exposure.NOT_ADMITTED)


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        RESTORE()
