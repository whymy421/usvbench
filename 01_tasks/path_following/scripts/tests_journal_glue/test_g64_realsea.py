"""G64: real-sea replay (R5), constant small sensor noise, wind direction inside its compass-8 sector.

CPU only (real schema-3 layer, real HydroV2Runtime, FakeJournalEnv closed loop); run:
    python -B scripts/tests_journal_glue/test_g64_realsea.py
* switches off (absent or explicit neutral) -> the G63 classes and parameters (the byte-level proof against
  tree_g63 is W/g64_realsea_checks/identity_dump.py);
* realsea=<case>: pinned case file, token round trip, declared conflicts, stamp provenance, config_from_stamp,
  the tabulated SeaState (grid / draws / renormalisation of C2, density from the table), the green-water mirror,
  the measured relative directions of wind and current, the main-table current option;
* wind.direction_sampling: offsets uniform in [-22.5, 22.5) deg, keyed per scenario (paired), refusals;
* perception.noise_floor: the sensor-bundle D1 sigmas on the consumed groups only, bit-identical estimates to
  perception.bundle=D1 where both apply, max() with a larger bundle dose, pairing primitive.
"""
from __future__ import annotations

from dataclasses import asdict
import math
import sys
from pathlib import Path
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import glue_fixtures as G  # noqa: E402

JC = G.journal_config
OG = G.observation_groups
config_v3 = G.shared("conditions.config_v3")
realsea = G.shared("conditions.realsea")
stamp_module = G.shared("conditions.stamp")
sea_state = G.shared("sea_state")
green_water = G.shared("conditions.green_water")
gwf = G.shared("conditions.green_water_formula")
runtime_module = G.shared("hydro_v2_runtime")
journal_vehicle = G.shared("journal_vehicle")
strata = G.shared("conditions.strata")
VESSELS = ("blueboat_v2", "wamv_vrx_v2_opt1")
TYPICAL, ROUGH = "hayling_20251017T16", "hayling_20250606T15"


def built(tokens=(), *, task="reach", vessel="blueboat_v2", n=4, seed=G.SEED, axis=0.25):
    cfg = G.journal_cfg(vessel, task=task, tokens=tokens, seed=seed)
    family = OG.JOURNAL_TASK_CONTRACTS[task][0]
    layer = G.conditions.build_conditions(cfg, n, "cpu", family=family)
    rt = runtime_module.HydroV2Runtime(journal_vehicle.resolve_journal_vehicle(vessel).hydro_profile, n,
                                       torch.device("cpu"), G.DT, engine_gravity=(0.0, 0.0, -9.81))
    layer.bind_runtime(rt)
    return layer, rt


def reset(layer, rt, axis=0.25, episodes=1):
    ids = torch.arange(layer.num_envs)
    for _ in range(episodes):
        rt.reset(ids)
        layer.reset_runtime(ids, reference_axis_rad=torch.full((ids.numel(),), axis, dtype=torch.float64),
                            task_episode_ids=layer.scenario.episode_indices()[ids] + 1,
                            reference_duration_s=torch.full((ids.numel(),), 40.0, dtype=torch.float64))
        layer.configure_runtime(rt, ids)
    return ids


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class SwitchesOff(unittest.TestCase):
    def test_default_and_explicit_neutral_resolve_to_the_g63_classes(self):
        pairs = [(("waves=D2",), ("waves=D2", 'waves.spectrum=""')),
                 (("wind=D2",), ("wind=D2", 'wind.direction_sampling=""')),
                 (("perception=D2",), ("perception=D2", 'perception.noise_floor=""')),
                 ((), ('perception.noise_floor=""',))]
        for plain, neutral in pairs:
            with self.subTest(plain=plain):
                a = JC.resolve_journal_conditions(presets=plain, seed=7)
                b = JC.resolve_journal_conditions(presets=neutral, seed=7)
                for suite in ("waves", "wind", "current", "actuator", "perception"):
                    self.assertIs(type(getattr(b.conditions, suite)), config_v3.SUITES_V3[suite])
                self.assertEqual(asdict(a.conditions), asdict(b.conditions))
                self.assertEqual(a.stamp()["conditions_parameters_sha256"], b.stamp()["conditions_parameters_sha256"])
                self.assertIsNone(b.realsea)
                self.assertNotIn("realsea", a.stamp())

    def test_extension_fields_without_their_switch_are_refused(self):
        for tokens in (("waves=D2", 'waves.spectrum_case="hayling_20251017T16"'),
                       ("waves=D2", 'waves.spectrum_tail="none"')):
            with self.subTest(tokens=tokens), self.assertRaises(JC.SuiteConflict):
                JC.resolve_journal_conditions(presets=tokens, seed=7)


class RealSeaResolution(unittest.TestCase):
    def test_cases_are_pinned_and_internally_consistent(self):
        for case_id in realsea.CASES:
            case = realsea.load_case(case_id)
            self.assertEqual(case["spectrum"]["status"], "MEASURED")      # G64-REALSEA-b
            self.assertTrue(case["missing"])
            w = case["schema3"]["waves"]
            self.assertAlmostEqual(w["hs_m"], case["derived"]["waves"]["hm0_m"], places=6)
            self.assertAlmostEqual(case["spectrum"]["table_hm0_m"], w["hs_m"], delta=1e-3)
        saved = dict(realsea.CASES)
        try:
            realsea.CASES[TYPICAL] = "0" * 64
            realsea._CACHE.pop(TYPICAL, None)
            with self.assertRaises(realsea.RealSeaError):
                realsea.load_case(TYPICAL)
        finally:
            realsea.CASES.update(saved)
            realsea._CACHE.pop(TYPICAL, None)

    def test_tokens_round_trip_and_stamp(self):
        for tokens in ((f"realsea={TYPICAL}",), (f"realsea={ROUGH}", "realsea.current=D2", "actuator=D1"),
                       (f"realsea={ROUGH}", "perception.noise_floor=bundle_d1_v1", "dynamic=D2")):
            with self.subTest(tokens=tokens):
                r = JC.resolve_journal_conditions(presets=tokens, seed=11)
                again = JC.resolve_journal_conditions(presets=r.tokens(), seed=11)
                self.assertEqual(r.stamp(), again.stamp())
                self.assertIs(type(r.conditions.waves), config_v3.WavesTabulatedV3)
                stamp = r.stamp()
                self.assertEqual(stamp["realsea"]["case_id"], r.realsea[0])
                self.assertEqual(stamp["realsea"]["spectrum_status"], "MEASURED")      # G64-REALSEA-b
                block = stamp_module.stamp_conditions_v3(r.conditions)
                self.assertEqual(stamp_module.config_from_stamp({"conditions": block}), r.conditions)
        r = JC.resolve_journal_conditions(presets=(f"realsea={ROUGH}", "realsea.current=D3"), seed=1)
        self.assertEqual(r.conditions.current.speed_mps, 1.0)
        case = realsea.load_case(ROUGH)
        self.assertAlmostEqual(r.conditions.current.direction_offset_rad,
                               case["schema3"]["current"]["direction_offset_rad"])
        r = JC.resolve_journal_conditions(presets=(f"realsea={TYPICAL}",), seed=1)
        self.assertAlmostEqual(r.conditions.wind.u10_mps, realsea.load_case(TYPICAL)["derived"]["wind"]["u10_mps"],
                               places=5)

    def test_declared_conflicts(self):
        cases = {"C1": [(f"realsea={TYPICAL}", "waves=D2"), (f"realsea={TYPICAL}", "wind=D1"),
                        (f"realsea={TYPICAL}", "current=D1"), (f"realsea={TYPICAL}", "journal.combo.wave_wind.D2"),
                        (f"realsea={TYPICAL}", "wind.offset_deg=30"),
                        (f"realsea={TYPICAL}", "wind.direction_sampling=sector_uniform_v1"),
                        (f"realsea={TYPICAL}", f"realsea={ROUGH}")],
                 "C2": [("realsea.current=D2",)],
                 "C6": [("realsea=nowhere_2025",), (f"realsea={TYPICAL}", "realsea.current=D9"),
                        (f"realsea={TYPICAL}", "realsea.speed=1")]}
        for code, token_sets in cases.items():
            for tokens in token_sets:
                with self.subTest(tokens=tokens):
                    with self.assertRaises(JC.SuiteConflict) as caught:
                        JC.resolve_journal_conditions(presets=tokens, seed=1)
                    self.assertEqual(caught.exception.code, code, str(caught.exception))


class TabulatedWaves(unittest.TestCase):
    def test_table_of_a_jonswap_reproduces_the_jonswap_sea_state(self):
        hs, tp, gamma = 0.5, 4.0, 3.3
        f = np.arange(0.01, 6.0, 0.0005)
        s = sea_state.jonswap_spectrum(torch.as_tensor(f, dtype=torch.float64), hs, tp, gamma).numpy()
        cfg = sea_state.SeaStateCfg(enable=True, hs_range=(hs, hs), tp_range=(tp, tp), gamma_range=(gamma, gamma),
                                    direction_spread_rad=math.pi / 4, n_components=1024,
                                    v2_f_min_over_fp=0.2, v2_f_max_over_fp=4.0)
        torch.manual_seed(3)
        a = sea_state.SeaState(cfg, 3, torch.device("cpu"), physics_version=2)
        torch.manual_seed(3)
        b = realsea.TabulatedSeaState(cfg, 3, torch.device("cpu"), f_table=f, s_table=s, tail="f-5")
        for name in ("phase", "direction", "freqs", "omega", "k", "hs", "tp", "mean_direction"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)
        rel = (b.amplitude - a.amplitude).abs().max() / a.amplitude.max()
        self.assertLess(float(rel), 2e-3)
        hs_b = 4 * torch.sqrt((b.amplitude.double() ** 2 / 2).sum(1))
        self.assertTrue(torch.allclose(hs_b, torch.full_like(hs_b, hs), rtol=1e-5))

    def test_layer_realisation_matches_the_green_water_mirror_and_measured_hs(self):
        for case_id in realsea.CASES:
            for vessel in VESSELS:
                with self.subTest(case=case_id, vessel=vessel):
                    layer, rt = built((f"realsea={case_id}",), vessel=vessel)
                    reset(layer, rt)
                    w = layer.cfg.waves
                    res = layer.context["resolved"]["waves"]
                    self.assertEqual(res["spectrum_table"]["sha256"], w.spectrum_sha256)
                    f, e = realsea.midpoint_variance(w, (res["band_min_over_fp"], res["band_max_over_fp"]),
                                                     res["n_components"])
                    amp = layer.sea.amplitude[0].double()
                    self.assertTrue(np.allclose((amp ** 2 / 2).numpy(), e, rtol=1e-4, atol=1e-12))
                    self.assertTrue(np.allclose(layer.sea.freqs[0].double().numpy(), f, rtol=1e-6))
                    self.assertAlmostEqual(float(4 * math.sqrt(e.sum())), w.hs_m, places=9)
                    monitor = green_water.monitor_for(layer, rt)
                    inputs = monitor.header()["formula"]["inputs"]
                    self.assertEqual(inputs["spectrum_sha256"], w.spectrum_sha256)
                    self.assertIn("tabulated", inputs["spectrum"])
                    self.assertEqual(inputs["hs_m"], w.hs_m)

    def test_directions_keep_the_measured_relative_angles(self):
        for case_id in realsea.CASES:
            case = realsea.load_case(case_id)
            layer, rt = built((f"realsea={case_id}",), vessel="wamv_vrx_v2_opt1", n=8)
            reset(layer, rt, axis=-0.7)
            d = case["derived"]["directions"]
            for i in range(8):
                stamp = layer.episode_stamp(i)["runtime"]
                wave = stamp["waves"]["mean_direction_rad"]
                self.assertAlmostEqual(wrap(stamp["wind"]["world_flow_to_rad"] - wave),
                                       math.radians(d["wind_offset_ccw_deg"]), places=5)
                self.assertAlmostEqual(wrap(stamp["current"]["world_flow_to_rad"] - wave),
                                       math.radians(d["current_offset_ccw_deg"]), places=5)
                self.assertAlmostEqual(stamp["wind"]["applied_vessel_height_speed_mps"],
                                       layer.context["resolved"]["wind"]["applied_vessel_height_speed_mps"])
            self.assertAlmostEqual(layer.cfg.wind.gust_intensity, case["derived"]["wind"]["gust_intensity"], places=5)
            current = layer.current_velocity_world()
            self.assertTrue(torch.allclose(current[:, :2].norm(dim=1).double(),
                                           torch.full((8,), case["derived"]["current"]["speed_mps"],
                                                      dtype=torch.float64), atol=1e-5))

    def test_pairing_hashes_and_closed_loop(self):
        for case_id in realsea.CASES:
            for vessel in VESSELS:
                with self.subTest(case=case_id, vessel=vessel):
                    cfg = G.journal_cfg(vessel, task="reach", tokens=(f"realsea={case_id}",))
                    env = G.run(cfg, 45, num_envs=2, deadline_s=0.5)
                    for obs in env.observations:
                        self.assertTrue(bool(torch.isfinite(obs).all()))
                    record = env.journal_episode_record(0)
                    hashes = G.pairing.condition_primitive_hashes(record["conditions"])
                    self.assertEqual(hashes, {k: v for k, v in record["scenario_hashes"].items() if k in hashes})
                    header = env.journal_certificate_header()
                    self.assertIn("tabulated", header["green_water_header"]["formula"]["inputs"]["spectrum"])
                    self.assertEqual(header["conditions"]["parameters"]["waves"]["spectrum_case"], case_id)


class WindSector(unittest.TestCase):
    TOKENS = ("wind=D2", "wind.direction_sampling=sector_uniform_v1")

    def test_offsets_are_inside_the_sector_uniform_and_paired(self):
        n = 64
        layer, rt = built(self.TOKENS, n=n, vessel="wamv_vrx_v2_opt1")
        twin, rt2 = built(self.TOKENS + ("actuator=D3", "perception=D2"), n=n, vessel="wamv_vrx_v2_opt1")
        plain, rt3 = built(("wind=D2",), n=n, vessel="wamv_vrx_v2_opt1")
        offsets = []
        for episode in range(8):
            for l, r in ((layer, rt), (twin, rt2), (plain, rt3)):
                reset(l, r, axis=0.3)
            a = torch.tensor([layer.episode_stamp(i)["runtime"]["wind"]["sector_offset_rad"] for i in range(n)])
            b = torch.tensor([twin.episode_stamp(i)["runtime"]["wind"]["sector_offset_rad"] for i in range(n)])
            self.assertTrue(torch.equal(a, b))                  # same scenario -> same angle, other suites aside
            world = layer.wind.direction_rad.double()
            self.assertTrue(torch.allclose(world - a.double(), plain.wind.direction_rad.double(), atol=1e-12))
            for i in range(n):
                self.assertNotIn("sector_offset_rad", plain.episode_stamp(i)["runtime"]["wind"])
            offsets.append(a)
        u = torch.cat(offsets) / config_v3.WIND_SECTOR_WIDTH_RAD + 0.5
        self.assertTrue(bool(((u > 0) & (u < 1)).all()))
        counts = torch.histc(u, bins=4, min=0, max=1)
        self.assertTrue(bool((counts > 0.15 * u.numel()).all()), counts)    # 512 draws, each quarter ~128
        other, rt4 = built(self.TOKENS, n=n, vessel="wamv_vrx_v2_opt1", seed=G.SEED + 1)
        reset(other, rt4, axis=0.3)
        c = torch.tensor([other.episode_stamp(i)["runtime"]["wind"]["sector_offset_rad"] for i in range(n)])
        self.assertFalse(torch.equal(c, offsets[0]))
        self.assertIn("direction_sampling", layer.context["resolved"]["wind"])

    def test_refusals(self):
        with self.assertRaises(JC.SuiteConflict) as caught:
            JC.resolve_journal_conditions(presets=("wind.direction_sampling=sector_uniform_v1",), seed=1)
        self.assertEqual(caught.exception.code, "C2")
        with self.assertRaises(JC.SuiteConflict) as caught:
            JC.resolve_journal_conditions(presets=("wind.enabled=true", "wind.u10_mps=6", 'wind.direction_mode="fixed"',
                                                   "wind.direction_sampling=sector_uniform_v1"), seed=1)
        self.assertEqual(caught.exception.code, "C3")
        with self.assertRaises(JC.SuiteConflict):
            JC.resolve_journal_conditions(presets=("wind=D2", "wind.direction_sampling=uniform"), seed=1)


class NoiseFloor(unittest.TestCase):
    FLOOR = ("perception.noise_floor=bundle_d1_v1",)

    def _estimates(self, tokens, task, vessel="blueboat_v2", n=256):
        layer, rt = built(tokens, task=task, vessel=vessel, n=n)
        reset(layer, rt)
        vel = torch.zeros((n, 3))
        rays = torch.full((n, 36), 10.0)
        out = {}
        if "vel" in layer.contract.groups:
            out["vel"] = layer.estimate_velocity(vel)
        out["ray"] = layer.estimate_rays(rays) - rays
        return layer, out

    def test_floor_equals_bundle_d1_where_consumed(self):
        layer, floor = self._estimates(self.FLOOR, "reach")
        _, bundle = self._estimates(("perception.bundle=D1",), "reach")
        self.assertTrue(torch.equal(floor["vel"], bundle["vel"]))
        self.assertTrue(torch.equal(floor["ray"], bundle["ray"]))
        self.assertAlmostEqual(float(floor["vel"][:, :2].std()), 0.02, delta=0.002)
        self.assertEqual(float(floor["vel"][:, 2].abs().max()), 0.0)           # yaw rate stays exact
        self.assertAlmostEqual(float(floor["ray"].std()), 0.01, delta=0.001)
        self.assertEqual(layer.context["resolved"]["perception"]["noise_floor"]["applied"], {"vel": True, "ray": True})
        self.assertFalse(layer.cfg.perception.enabled)                          # the declaration is unchanged
        fresh, rt = built(self.FLOOR, n=4)
        reset(fresh, rt)
        fresh_b, rt_b = built(("perception.bundle=D1",), n=4)
        reset(fresh_b, rt_b)
        h_floor = G.pairing.condition_primitive_hashes(fresh.episode_stamp(3))
        h_bundle = G.pairing.condition_primitive_hashes(fresh_b.episode_stamp(3))
        self.assertEqual(h_floor["perception.bundle"], h_bundle["perception.bundle"])
        _, none = self._estimates((), "reach")
        self.assertEqual(float(none["ray"].abs().max()), 0.0)

    def test_floor_skips_unconsumed_velocity_and_yields_to_larger_doses(self):
        layer, est = self._estimates(self.FLOOR, "path_following")
        report = layer.context["resolved"]["perception"]["noise_floor"]
        self.assertEqual(report["applied"], {"vel": False, "ray": True})   # path following: no surge/sway
        self.assertEqual(report["vel_noise_sigma_mps"], 0.0)
        with self.assertRaises(JC.SuiteConflict):           # the bundle itself stays a C4 there (never implied)
            JC.admit_journal_conditions(G.journal_cfg("blueboat_v2", task="path_following",
                                                      tokens=("perception.bundle=D1",)),
                                        JC.resolve_journal_conditions(presets=("perception.bundle=D1",), seed=G.SEED))
        self.assertAlmostEqual(float(est["ray"].std()), 0.01, delta=0.001)
        _, big = self._estimates(self.FLOOR + ("perception.bundle=D3",), "reach")
        _, d3 = self._estimates(("perception.bundle=D3",), "reach")
        self.assertTrue(torch.equal(big["vel"], d3["vel"]))
        self.assertTrue(torch.equal(big["ray"], d3["ray"]))
        _, both = self._estimates(self.FLOOR + ("perception.noise=D2",), "reach")
        self.assertAlmostEqual(float(both["ray"].std()), 0.01, delta=0.001)

    def test_unknown_floor_and_training_refused(self):
        with self.assertRaises(JC.SuiteConflict):
            JC.resolve_journal_conditions(presets=("perception.noise_floor=bundle_d9",), seed=1)
        layer, _ = built(self.FLOOR)
        with self.assertRaises(ValueError):
            layer.perception.attach_training_gates()


if __name__ == "__main__":
    unittest.main(verbosity=2)
