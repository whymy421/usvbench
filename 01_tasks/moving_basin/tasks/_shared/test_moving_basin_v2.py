"""A10 moving basin task version 2: CPU tests (no torch, no simulator).

Run from the tree root:  python -B -m unittest tasks/_shared/test_moving_basin_v2.py -v
MB_V2_FULL=1 runs the bit-identity and timed-passage tests on all 128 keys of seed 41041 (envs 0-63 x
episodes 0-1) for both vessels (slow: ~10 s per layout); the default runs a subset. The full 128-key run is
scripts/moving_basin_v2_check.py (its JSON output is cited in R/RESULT_moving_basin_v2_20261127.md).
"""
from dataclasses import replace
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
FULL = os.environ.get("MB_V2_FULL") == "1"
REF = HERE / "moving_basin_v1_reference_41041.json"
SEED, GROUP = 41041, "journal_v2_layout.moving_basin"


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


L = load("a10_test_layouts", HERE / "journal_layouts_v2.py")
MB = load("a10_test_moving_basin_v2", HERE / "moving_basin_v2.py")
cfg = L.cfg
DYN_DIR = HERE / "conditions" / "dynamic"
if "dynamic_cpu" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("dynamic_cpu", DYN_DIR / "__init__.py",
                                                   submodule_search_locations=[str(DYN_DIR)])
    _m = importlib.util.module_from_spec(_spec)
    sys.modules["dynamic_cpu"] = _m
    _spec.loader.exec_module(_m)
d = sys.modules["dynamic_cpu"]
REGISTRY = d.load_registry_by_path(HERE)

_NS = b"usvbench/scenario_rng/key/v1"      # scenario_rng._KEY_NAMESPACE (frozen), protocol version 2


def key_rng(env, episode, seed=SEED, group=GROUP, protocol=2):
    """scenario_rng.numpy_generator re-implemented without torch (checked against it when torch is present)."""
    raw = group.encode("utf-8")
    payload = b"".join((_NS, protocol.to_bytes(8, "little", signed=True), seed.to_bytes(8, "little", signed=True),
                        env.to_bytes(8, "little", signed=True), episode.to_bytes(8, "little", signed=True),
                        len(raw).to_bytes(4, "little"), raw))
    stream = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")
    return np.random.default_rng(np.random.SeedSequence(stream))


def keys():
    if FULL:
        return [(e, ep) for e in range(64) for ep in range(2)]
    return [(0, 0), (1, 1), (37, 0)]


_V2 = {}


def v2_layout(vessel, env, ep):
    k = (vessel, env, ep)
    if k not in _V2:
        _V2[k] = L.build_layout("moving_basin", 2, vessel, key_rng(env, ep), moving_basin_version=2)
    return _V2[k]


def clean_env():
    return mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if k != MB.ENV_VAR}, clear=True)


class KeyStreamTests(unittest.TestCase):
    def test_key_rng_matches_scenario_rng(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch not importable: scenario_rng cannot be loaded")
        R = load("a10_test_scenario_rng", HERE / "scenario_rng.py")
        for env, ep in ((0, 0), (63, 1), (17, 0)):
            a = key_rng(env, ep).uniform(size=4)
            b = R.numpy_generator(R.SCENARIO_PROTOCOL_VERSION, SEED, env, ep, GROUP).uniform(size=4)
            self.assertTrue(np.array_equal(a, b))


class LadderTests(unittest.TestCase):
    def test_pinned_ladder_is_the_ruler_recomputed_from_cfg(self):
        for vessel in cfg.VESSELS:
            p = cfg.resolve_task_geometry("moving_basin", MB.PINNED_TIER, vessel)
            lad = MB.ladder_from_geometry(p, cfg.vessel_record(vessel).geometry)
            self.assertEqual(lad, MB.PINNED_LADDER[vessel], vessel)

    def test_default_reading_is_the_owner_four_level_ladder_20261126_night(self):
        """Owner, final instruction 2026-11-26 night: D0 0.08; D1 = the old D1; D2 = NEW, geometric mean of the old
        D1 and D2; D3 = the old D2; D4 = the measured top level (>= 120 / 128 joint admission, both vessels, seed
        41041; R/RESULT_moving_basin_v2_20261127.md section 11). Same mu for both vessels."""
        self.assertEqual(MB.DEFAULT_READING, "owner4")
        self.assertEqual(MB.RULER, "owner_4level_admission_capped_v2")
        self.assertEqual(MB.RULER_STRAIGHT_V1, "gap_window_over_row_passage_straight_v1")
        self.assertEqual(MB.LADDER_VERSION, "owner_4level_v2_20261126")
        self.assertEqual(MB.RULE_NAME, "moving_basin_v2_rows_disc_native_moving/ladder2")
        want = (0.08, 0.1785, 0.2061, 0.2380, 0.3198)
        for vessel in cfg.VESSELS:
            p = cfg.resolve_task_geometry("moving_basin", MB.PINNED_TIER, vessel)
            geom = cfg.vessel_record(vessel).geometry
            self.assertEqual(MB.ladder_from_geometry(p, geom), MB.ladder_from_geometry(p, geom, reading="owner4"))
            for got, w in zip(MB.PINNED_LADDER[vessel], want):
                self.assertAlmostEqual(got, w, delta=5e-5, msg=vessel)
            lad, old = MB.PINNED_LADDER[vessel], MB.PINNED_LADDER_STRAIGHT_V1[vessel]
            self.assertEqual((lad[0], lad[1], lad[3]), (old[0], old[1], old[2]))   # D0, old D1, old D2 kept
            self.assertEqual(lad[2], math.sqrt(old[1] * old[2]))                     # new level between them
            self.assertEqual(lad[4], MB.TOP_LEVEL_MU)
            self.assertTrue(old[2] < lad[4] < old[3])                                # above old D2, below old D3
            # the straight ladder of 2026-11-26 is kept as a reference and still recomputes from the cfg
            self.assertEqual(MB.ladder_from_geometry(p, geom, reading="straight"), MB.PINNED_LADDER_STRAIGHT_V1[vessel])
            for got, w in zip(old, (0.08, 0.179, 0.238, 0.357, 0.571)):
                self.assertAlmostEqual(got, w, delta=5e-4, msg=vessel)
            # the tracking proposal is kept as a reference only and reproduces d76dbb3's ladder
            self.assertEqual(MB.ladder_from_geometry(p, geom, reading="tracking"), MB.PINNED_LADDER_TRACKING[vessel])
            with self.assertRaises(ValueError):
                MB.ladder_from_geometry(p, geom, reading="crab")
        a, b = MB.PINNED_LADDER["blueboat_v2"], MB.PINNED_LADDER["wamv_vrx_v2_opt1"]
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=12)          # geometric similarity: same ladder for both vessels
        for vessel in MB.PINNED_LADDER:
            for dose in range(5):
                self.assertEqual(MB.native_ratio(dose, vessel), MB.PINNED_LADDER[vessel][dose])

    def test_ratios_and_code_checks(self):
        for vessel in cfg.VESSELS:
            p = cfg.resolve_task_geometry("moving_basin", 2, vessel)
            g = MB.basin_geometry(p, cfg.vessel_record(vessel).geometry)
            table = MB.tier_table(p, cfg.vessel_record(vessel).geometry)
            rows = table["rows"]
            self.assertEqual(rows[0]["mu"], 0.08)
            # owner4: straight ratios 4, sqrt(12), 3 and the measured top level (about 2.23)
            top_ratio = MB.mu_for_row_ratio_straight(1.0, g["gap_m"], g["beam_m"], g["depth_m"]) / MB.TOP_LEVEL_MU
            for row, ratio in zip(rows[1:], (4.0, math.sqrt(12.0), 3.0, top_ratio)):
                self.assertAlmostEqual(row["row_ratio_straight"], ratio, places=12)
                self.assertGreater(row["row_ratio"], ratio)    # tracking reading is looser at the same mu
            self.assertAlmostEqual(top_ratio, 2.233, delta=1e-3)
            mus = [r["mu"] for r in rows]
            self.assertEqual(mus, sorted(set(mus)))
            for row in rows:
                self.assertTrue(row["check_row_tracking"] and row["check_row_straight"] and row["check_disc_window"]
                                and row["feasible"], (vessel, row))
            straight = MB.tier_table(p, cfg.vessel_record(vessel).geometry,
                                     ladder=MB.PINNED_LADDER_STRAIGHT_V1[vessel])
            for row, ratio in zip(straight["rows"][1:], MB.TIER_RATIOS):
                self.assertAlmostEqual(row["row_ratio_straight"], ratio, places=12)
            # under the tracking ladder the straight check fails at D4 (report section 3: 0.90 / 0.93)
            track = MB.tier_table(p, cfg.vessel_record(vessel).geometry, ladder=MB.PINNED_LADDER_TRACKING[vessel])
            for row, ratio in zip(track["rows"][1:], MB.TIER_RATIOS):
                self.assertAlmostEqual(row["row_ratio"], ratio, places=12)
            self.assertFalse(track["rows"][4]["check_row_straight"])
            self.assertFalse(track["rows"][4]["feasible"])

    def test_v1_ruler_reading_of_the_old_fastest_dose(self):
        # rule 1.10: "the current fastest 0.30 x top speed is roughly 5x" (BlueBoat)
        p = cfg.resolve_task_geometry("moving_basin", 2, "blueboat_v2")
        g = MB.basin_geometry(p, cfg.vessel_record("blueboat_v2").geometry)
        self.assertAlmostEqual(MB.row_ratio(0.30, g["period_m"], g["depth_m"]), 5.14, delta=0.01)


class SwitchTests(unittest.TestCase):
    def test_resolve_version(self):
        with clean_env():
            self.assertEqual(MB.resolve_version(), 1)
            self.assertEqual(MB.resolve_version(2), 2)
            for bad in (3, 0, "x", True, "2.0"):
                with self.assertRaises(ValueError):
                    MB.resolve_version(bad)
        with mock.patch.dict(os.environ, {MB.ENV_VAR: "2"}):
            self.assertEqual(MB.resolve_version(), 2)
            self.assertEqual(MB.resolve_version(1), 1)

    def test_switch_is_a_registered_scientific_variable(self):
        text = (HERE.parents[1] / "scripts" / "eval_protocol.py").read_text(encoding="utf-8")
        head = text.split("KNOWN_SCIENTIFIC_ENV = (", 1)[1].split("\n)", 1)[0]
        self.assertIn('"%s"' % MB.ENV_VAR, head)

    def test_native_speeds_v1_unchanged_and_v2_ladder(self):
        for vessel in ("blueboat_v2", "wamv_vrx_v2_opt1"):
            env = d.envelope_from_spec_v2(REGISTRY.get_vehicle_v2(vessel))[0]
            with clean_env():
                for dose in range(5):
                    mu, nu, rs, os_ = d.native.native_speeds(dose, env)
                    self.assertEqual((mu, nu), (d.NATIVE_RATIOS[dose], d.NATIVE_RATIOS[dose]))
                    self.assertEqual(rs, d.NATIVE_RATIOS[dose] * env.top_speed_mps)
            with mock.patch.dict(os.environ, {MB.ENV_VAR: "2"}):
                for dose in range(5):
                    mu, nu, rs, _ = d.native.native_speeds(dose, env)
                    self.assertEqual(mu, MB.PINNED_LADDER[vessel][dose])
                    self.assertGreater(rs, 0.0)
                with self.assertRaises(ValueError):
                    d.native.native_speeds(0, env, nu_policy="fixed")

    def test_dose_table_native_speeds_follow_the_switch(self):
        """dose_table.native_speeds_mps (the published pillar-speed field): v1 = NATIVE_RATIOS x top speed, bit
        for bit as before; v2 = the pinned straight-through ladder x top speed of the same vessel."""
        for vessel in ("blueboat_v2", "wamv_vrx_v2_opt1"):
            env = d.envelope_from_spec_v2(REGISTRY.get_vehicle_v2(vessel))[0]
            top = env.top_speed_mps
            v1 = tuple(mu * top for mu in d.NATIVE_RATIOS)
            for patch in (clean_env(), mock.patch.dict(os.environ, {MB.ENV_VAR: "1"})):
                with patch:
                    self.assertEqual(d.dose_table.native_speeds_mps(env), v1)
            with mock.patch.dict(os.environ, {MB.ENV_VAR: "2"}):
                got = d.dose_table.native_speeds_mps(env)
                self.assertEqual(got, tuple(mu * top for mu in MB.PINNED_LADDER[vessel]))
                self.assertEqual(got, tuple(d.native.native_speeds(k, env)[2] for k in range(5)))
                self.assertNotEqual(got, v1)
                for a, b in zip(got, (0.08, 0.1785, 0.2061, 0.2380, 0.3198)):
                    self.assertAlmostEqual(a / top, b, places=4)
                with self.assertRaises(ValueError):          # no ladder for an unknown vessel: fail closed
                    d.dose_table.native_speeds_mps(replace(env, vessel_id="not_a_journal_vessel"))

    def test_vessel_dose_table_field_follows_the_switch(self):
        env = d.envelope_from_spec_v2(REGISTRY.get_vehicle_v2("blueboat_v2"))[0]
        with clean_env():
            t1 = d.vessel_dose_table(env)
        with mock.patch.dict(os.environ, {MB.ENV_VAR: "2"}):
            t2 = d.vessel_dose_table(env)
        self.assertEqual(t1["native_speeds_mps"], tuple(mu * env.top_speed_mps for mu in d.NATIVE_RATIOS))
        self.assertEqual(t2["native_speeds_mps"],
                         tuple(mu * env.top_speed_mps for mu in MB.PINNED_LADDER["blueboat_v2"]))
        self.assertEqual({k: v for k, v in t1.items() if k != "native_speeds_mps"},
                         {k: v for k, v in t2.items() if k != "native_speeds_mps"})


class BitIdentityTests(unittest.TestCase):
    """Version 1 (default, explicit, env var '1') reproduces the layouts fingerprinted BEFORE the A10 edit."""

    def test_v1_layouts_bit_identical_to_pre_a10_reference(self):
        ref = json.loads(REF.read_text(encoding="ascii"))["fingerprints"]
        n = 0
        for vessel in ("blueboat_v2", "wamv_vrx_v2_opt1"):
            for i, (env, ep) in enumerate(keys()):
                want = ref["%s/%d/%d" % (vessel, env, ep)]
                with clean_env():
                    a = L.build_layout("moving_basin", 2, vessel, key_rng(env, ep))
                self.assertEqual(MB.layout_fingerprint(a), want, (vessel, env, ep))
                if i == 0:
                    b = L.build_layout("moving_basin", 2, vessel, key_rng(env, ep), moving_basin_version=1)
                    with mock.patch.dict(os.environ, {MB.ENV_VAR: "1"}):
                        c = L.build_layout("moving_basin", 2, vessel, key_rng(env, ep))
                    self.assertEqual(MB.layout_fingerprint(b), want)
                    self.assertEqual(MB.layout_fingerprint(c), want)
                n += 1
        self.assertEqual(n, 2 * len(keys()))


class V2LayoutTests(unittest.TestCase):
    def test_v2_keeps_v1_rows_and_replaces_the_orbit_by_a_disc(self):
        for vessel in ("blueboat_v2", "wamv_vrx_v2_opt1"):
            v2 = v2_layout(vessel, 0, 0)
            with clean_env():
                v1 = L.build_layout("moving_basin", 2, vessel, key_rng(0, 0))
            self.assertEqual(v1.attempts, 1)
            self.assertEqual(v2.attempts, 1)
            n = v1.obstacle_count
            self.assertEqual(v2.obstacle_count, n)
            self.assertTrue(np.array_equal(v1.centers[:n - 1], v2.centers[:n - 1]))   # walls + both rows
            self.assertEqual(v1.start_heading_rad, v2.start_heading_rad)
            m = v2.extras["moving"]
            self.assertEqual(m["moving_basin_version"], 2)
            self.assertEqual(v2.extras["moving_basin_version"], 2)
            self.assertNotEqual(v1.geometry_hash, v2.geometry_hash)
            disc = m["disc_slot"]
            self.assertEqual(disc, n - 1)
            self.assertTrue(all(k == L.KIND_TRANSLATE for k in np.asarray(m["kind"])[list(m["base_slots"])]))
            self.assertAlmostEqual(v2.centers[disc, 0], m["disc_x_m"])
            self.assertLessEqual(abs(v2.centers[disc, 1]), m["disc_amplitude_m"] + 1e-9)
            self.assertEqual(m["v2_ladder_mu"], MB.PINNED_LADDER[vessel])
            self.assertEqual(m["ruler"], "owner_4level_admission_capped_v2")
            self.assertEqual(m["ladder_version"], MB.LADDER_VERSION)

    def test_every_mover_moves_at_every_dose(self):
        """Layout law and runtime NativeMotion (the objects the D7 bridge samples) both move at D0..D4."""
        for vessel in ("blueboat_v2", "wamv_vrx_v2_opt1"):
            lay = v2_layout(vessel, 0, 0)
            m = lay.extras["moving"]
            kinds = np.asarray(m["kind"])
            ids = list(m["base_slots"])
            top = m["top_speed_m_s"]
            env = d.envelope_from_spec_v2(REGISTRY.get_vehicle_v2(vessel))[0]
            templates = []
            for slot in ids:
                q = m["params"][slot]
                templates.append(d.NativeMotion("translate", q[0], q[1], float(lay.radii[slot]), 0.0, dx=q[2], dy=q[3],
                                                span_m=q[6], phase_m=q[4]))
            for dose, mu in enumerate(MB.PINNED_LADDER[vessel]):
                params = np.array(m["params"], dtype=np.float64)
                params[ids, 5] = mu * top
                a = L.moving_positions(lay.centers, kinds, params, 0.0)
                b = L.moving_positions(lay.centers, kinds, params, 1.0)
                moved = np.linalg.norm(b[ids] - a[ids], axis=1)
                self.assertTrue(np.all(moved > 0.5 * mu * top), (vessel, dose))
                self.assertTrue(np.array_equal(a[ids], lay.centers[ids]))
                with mock.patch.dict(os.environ, {MB.ENV_VAR: "2"}):
                    enc = d.native_encounter(d.EpisodeKey(SEED, 0, 0, "d7_moving_basin"), dose, env, tuple(templates),
                                             60.0)
                self.assertEqual(enc.meta("moving_basin_version"), 2)
                self.assertEqual(enc.meta("mu"), mu)
                for obj, slot in zip(enc.intruders, ids):
                    self.assertEqual(obj.speed_mps, mu * env.top_speed_mps)
                    p0, p1 = obj.position(0.0), obj.position(1.0)
                    self.assertGreater(math.hypot(p1[0] - p0[0], p1[1] - p0[1]), 0.5 * mu * env.top_speed_mps)
                    self.assertAlmostEqual(p0[0], lay.centers[slot, 0], places=9)
                    self.assertAlmostEqual(p0[1], lay.centers[slot, 1], places=9)
                with clean_env():          # v1 runtime rejects nothing but still freezes D0 (unchanged)
                    enc1 = d.native_encounter(d.EpisodeKey(SEED, 0, 0, "d7_moving_basin"), 0, env, tuple(templates),
                                              60.0)
                self.assertTrue(all(o.speed_mps == 0.0 for o in enc1.intruders))

    def test_v2_speeds_reject_an_orbiting_population(self):
        env = d.envelope_from_spec_v2(REGISTRY.get_vehicle_v2("blueboat_v2"))[0]
        orbit = (d.NativeMotion("orbit", 30.0, 0.0, 0.8, 0.0, orbit_radius_m=6.0),)
        with mock.patch.dict(os.environ, {MB.ENV_VAR: "2"}):
            with self.assertRaises(ValueError):
                d.native_encounter(d.EpisodeKey(SEED, 0, 0, "d7_moving_basin"), 0, env, orbit, 60.0)

    def test_timed_passage_exists_at_every_dose(self):
        for vessel in ("blueboat_v2", "wamv_vrx_v2_opt1"):
            geom = cfg.vessel_record(vessel).geometry
            for env, ep in (keys() if FULL else keys()[:2]):
                lay = v2_layout(vessel, env, ep)
                for dose, mu in enumerate(MB.PINNED_LADDER[vessel]):
                    res = MB.timed_passage(lay, geom, mu)
                    self.assertTrue(res["found"] and res["verified"], (vessel, env, ep, dose, res.get("arrival_s")))
                    self.assertGreaterEqual(res["verify_min_clearance_m"], 0.0)
                    lower = (float(np.linalg.norm(lay.goal - lay.start)) - lay.params["goal_radius_m"]) \
                        / lay.extras["moving"]["top_speed_m_s"]
                    self.assertGreaterEqual(res["arrival_s"], lower - 1e-9)      # no faster than a straight dash

    def test_witness_verifier_catches_a_collision(self):
        lay = v2_layout("blueboat_v2", 0, 0)
        geom = cfg.vessel_record("blueboat_v2").geometry
        x1 = lay.extras["moving"]["params"][lay.extras["moving"]["base_slots"][0]][0]
        # sit on the row-1 centreline for 30 s: a mover must sweep through the boat
        pts = [(0.0, 0.0, 0.0), (2.0, x1, 0.0), (32.0, x1, 0.0)]
        clearance, _ = MB.verify_trajectory(lay, geom, 0.08, pts)
        self.assertLess(clearance, 0.0)


if __name__ == "__main__":
    unittest.main()
