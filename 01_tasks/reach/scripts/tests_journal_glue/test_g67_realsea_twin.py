"""G67: synthetic twin of a real-sea case (realsea_twin=<case>).

CPU only (real schema-3 layer, real HydroV2Runtime, FakeJournalEnv closed loop); run:
    python -B scripts/tests_journal_glue/test_g67_realsea_twin.py
* the twin builds the main-table generator (plain WavesV3 = JONSWAP gamma 3.3, presets_v3 recipe) at the case
  Hs / Tp / measured spreading, and the case wind (U10, gust intensity, offset) and current (speed, offset);
* the measured relative angles (wind / current vs the mean wave direction) hold per episode under the
  compass-8 rotation;
* twin and replay (realsea=<case>) are paired draw for draw: phases, directions, frequencies, wave numbers,
  Hs, Tp, mean directions, wind and current episode stamps equal; only the amplitudes (spectral shape) differ;
* declared conflicts: C1 with any waves / wind / current level, preset or parameter and with realsea=; C6
  unknown case or sub-field;
* admission on docking and station keeping for both vessels; a closed loop runs and stamps the twin.
"""
from __future__ import annotations

from dataclasses import asdict
import math
import sys
from pathlib import Path
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

import glue_fixtures as G  # noqa: E402

JC = G.journal_config
OG = G.observation_groups
config_v3 = G.shared("conditions.config_v3")
presets_v3 = G.shared("conditions.presets_v3")
realsea = G.shared("conditions.realsea")
sea_state = G.shared("sea_state")
runtime_module = G.shared("hydro_v2_runtime")
journal_vehicle = G.shared("journal_vehicle")
VESSELS = ("blueboat_v2", "wamv_vrx_v2_opt1")
TYPICAL, ROUGH = "hayling_20251017T16", "hayling_20250606T15"
# owner brief 2026-11-06 / NC 73 section 2 (relative to the wave direction, deg)
EXPECTED = {TYPICAL: dict(hs=0.51, tp=4.65, u10=6.06, gust=0.068, cur=0.376, wind_deg=18.7, cur_deg=-113.5,
                          spread_deg=32.9),
            ROUGH: dict(hs=0.985, tp=3.45, u10=13.81, gust=0.067, cur=0.405, wind_deg=-21.2, cur_deg=-36.5,
                        spread_deg=38.1)}


def built(tokens=(), *, task="reach", vessel="blueboat_v2", n=4, seed=G.SEED):
    cfg = G.journal_cfg(vessel, task=task, tokens=tokens, seed=seed)
    family = OG.JOURNAL_TASK_CONTRACTS[task][0]
    layer = G.conditions.build_conditions(cfg, n, "cpu", family=family)
    rt = runtime_module.HydroV2Runtime(journal_vehicle.resolve_journal_vehicle(vessel).hydro_profile, n,
                                       torch.device("cpu"), G.DT, engine_gravity=(0.0, 0.0, -9.81))
    layer.bind_runtime(rt)
    return layer, rt


def reset(layer, rt, axis=0.25):
    ids = torch.arange(layer.num_envs)
    rt.reset(ids)
    layer.reset_runtime(ids, reference_axis_rad=torch.full((ids.numel(),), axis, dtype=torch.float64),
                        task_episode_ids=layer.scenario.episode_indices()[ids] + 1,
                        reference_duration_s=torch.full((ids.numel(),), 40.0, dtype=torch.float64))
    layer.configure_runtime(rt, ids)
    return ids


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class TwinResolution(unittest.TestCase):
    def test_intended_values(self):
        for case_id, want in EXPECTED.items():
            with self.subTest(case=case_id):
                r = JC.resolve_journal_conditions(presets=(f"realsea_twin={case_id}",), seed=11)
                w, wd, c = r.conditions.waves, r.conditions.wind, r.conditions.current
                self.assertIs(type(w), config_v3.WavesV3)
                self.assertIs(type(wd), config_v3.WindV3)
                self.assertIs(type(c), config_v3.CurrentV3)
                self.assertTrue(w.enabled and wd.enabled and c.enabled)
                self.assertAlmostEqual(w.hs_m, want["hs"], places=6)
                self.assertAlmostEqual(w.tp_s, want["tp"], places=6)
                self.assertEqual(w.gamma, presets_v3.GAMMA)
                self.assertEqual(w.gamma, 3.3)
                self.assertAlmostEqual(math.degrees(w.spreading_rad), want["spread_deg"], delta=0.05)
                self.assertEqual(w.direction_mode, "strata")
                self.assertEqual(w.direction_offset_rad, 0.0)
                self.assertAlmostEqual(wd.u10_mps, want["u10"], delta=0.005)
                self.assertAlmostEqual(wd.gust_intensity, want["gust"], delta=0.0005)
                self.assertEqual(wd.gust_correlation_time_s, 2.0)
                self.assertEqual(wd.reference, "u10")
                self.assertAlmostEqual(c.speed_mps, want["cur"], delta=0.0005)
                self.assertAlmostEqual(math.degrees(wd.direction_offset_rad), want["wind_deg"], delta=0.05)
                self.assertAlmostEqual(math.degrees(c.direction_offset_rad), want["cur_deg"], delta=0.05)
                self.assertIsNone(r.realsea)
                self.assertEqual(r.realsea_twin, case_id)

    def test_twin_is_the_main_table_recipe(self):
        for case_id in EXPECTED:
            with self.subTest(case=case_id):
                r = JC.resolve_journal_conditions(presets=(f"realsea_twin={case_id}",), seed=11)
                recipe = presets_v3._waves(r.conditions.waves.hs_m, r.conditions.waves.tp_s)["waves"]
                recipe["spreading_rad"] = realsea.load_case(case_id)["schema3"]["waves"]["spreading_rad"]
                want = asdict(config_v3.WavesV3(**recipe))
                self.assertEqual(asdict(r.conditions.waves), want)
                # same object as spelling every field with plain parameter tokens
                case = realsea.load_case(case_id)["schema3"]
                tokens = [f"waves.{k}={v!r}".replace("'", '"') for k, v in recipe.items()]
                tokens = [t.replace("True", "true") for t in tokens]
                for suite in ("wind", "current"):
                    tokens += [f"{suite}.{k}={v!r}".replace("'", '"').replace("True", "true")
                               for k, v in case[suite].items()]
                p = JC.resolve_journal_conditions(presets=tokens, seed=11)
                self.assertEqual(asdict(p.conditions), asdict(r.conditions))
                self.assertEqual(p.stamp()["conditions_parameters_sha256"],
                                 r.stamp()["conditions_parameters_sha256"])

    def test_twin_differs_from_the_replay_only_in_the_spectrum(self):
        for case_id in EXPECTED:
            with self.subTest(case=case_id):
                t = JC.resolve_journal_conditions(presets=(f"realsea_twin={case_id}",), seed=11)
                s = JC.resolve_journal_conditions(presets=(f"realsea={case_id}",), seed=11)
                for suite in ("wind", "current", "actuator", "perception"):
                    self.assertEqual(asdict(getattr(t.conditions, suite)), asdict(getattr(s.conditions, suite)))
                tw, sw = asdict(t.conditions.waves), asdict(s.conditions.waves)
                diff = sorted(k for k in set(tw) | set(sw) if tw.get(k) != sw.get(k))
                self.assertEqual(diff, sorted(["gamma", *realsea.TWIN_WAVE_DROP]))

    def test_tokens_round_trip_and_stamp(self):
        for tokens in ((f"realsea_twin={TYPICAL}",), (f"realsea_twin={ROUGH}", "actuator=D1", "dynamic=D2")):
            with self.subTest(tokens=tokens):
                r = JC.resolve_journal_conditions(presets=tokens, seed=11)
                again = JC.resolve_journal_conditions(presets=r.tokens(), seed=11)
                self.assertEqual(r.stamp(), again.stamp())
                self.assertIn(f"realsea_twin={r.realsea_twin}", r.tokens())
                stamp = r.stamp()
                self.assertEqual(stamp["realsea_twin"]["case_id"], r.realsea_twin)
                self.assertEqual(stamp["realsea_twin"]["version"], realsea.TWIN_VERSION)
                self.assertNotIn("realsea", stamp)

    def test_declared_conflicts(self):
        cases = {"C1": [(f"realsea_twin={TYPICAL}", "waves=D2"), (f"realsea_twin={TYPICAL}", "wind=D1"),
                        (f"realsea_twin={TYPICAL}", "current=D1"),
                        (f"realsea_twin={TYPICAL}", "journal.combo.wave_wind.D2"),
                        (f"realsea_twin={TYPICAL}", "wind.offset_deg=30"),
                        (f"realsea_twin={TYPICAL}", "waves.gamma=1.0"),
                        (f"realsea_twin={TYPICAL}", f"realsea={TYPICAL}"),
                        (f"realsea_twin={TYPICAL}", f"realsea_twin={ROUGH}")],
                 "C6": [("realsea_twin=nowhere_2025",), (f"realsea_twin.current=D2",)]}
        for code, token_sets in cases.items():
            for tokens in token_sets:
                with self.subTest(tokens=tokens):
                    with self.assertRaises(JC.SuiteConflict) as caught:
                        JC.resolve_journal_conditions(presets=tokens, seed=1)
                    self.assertEqual(caught.exception.code, code, str(caught.exception))

    def test_admission_docking_and_station_keeping(self):
        for case_id in EXPECTED:
            for task in ("docking", "station_keeping"):
                for vessel in VESSELS:
                    with self.subTest(case=case_id, task=task, vessel=vessel):
                        tokens = (f"realsea_twin={case_id}",)
                        cfg = G.journal_cfg(vessel, task=task, tokens=tokens)
                        JC.admit_journal_conditions(cfg, cfg.journal_conditions)


class TwinRealisation(unittest.TestCase):
    def test_sea_state_is_jonswap_at_case_hs_and_paired_with_the_replay(self):
        for case_id, want in EXPECTED.items():
            for vessel in VESSELS:
                with self.subTest(case=case_id, vessel=vessel):
                    twin, rt = built((f"realsea_twin={case_id}",), vessel=vessel, n=8)
                    rep, rt2 = built((f"realsea={case_id}",), vessel=vessel, n=8)
                    reset(twin, rt, axis=-0.7)
                    reset(rep, rt2, axis=-0.7)
                    self.assertIs(type(twin.sea), sea_state.SeaState)
                    self.assertIs(type(rep.sea), realsea.TabulatedSeaState)
                    for name in ("phase", "direction", "freqs", "omega", "k", "hs", "tp", "mean_direction"):
                        self.assertTrue(torch.equal(getattr(twin.sea, name), getattr(rep.sea, name)), name)
                    self.assertFalse(torch.equal(twin.sea.amplitude, rep.sea.amplitude))
                    hs = 4 * torch.sqrt((twin.sea.amplitude.double() ** 2 / 2).sum(1))
                    self.assertTrue(torch.allclose(hs, torch.full_like(hs, want["hs"]), rtol=1e-5))
                    # amplitudes follow JONSWAP gamma 3.3 at the case Tp (shape check, before renormalisation)
                    f = twin.sea.freqs[0].double()
                    dens = sea_state.jonswap_spectrum(f, want["hs"], want["tp"], 3.3).double()
                    var = twin.sea.amplitude[0].double() ** 2 / 2
                    ratio = var / torch.clamp(dens, min=1e-30)
                    big = dens > 1e-3 * dens.max()
                    self.assertLess(float(ratio[big].std() / ratio[big].mean()), 2e-3)
                    for i in range(8):
                        a, b = twin.episode_stamp(i)["runtime"], rep.episode_stamp(i)["runtime"]
                        self.assertEqual(a["wind"], b["wind"])
                        self.assertEqual(a["current"], b["current"])
                        self.assertEqual(a["waves"]["mean_direction_rad"], b["waves"]["mean_direction_rad"])
                    self.assertTrue(torch.equal(twin.current_velocity_world(), rep.current_velocity_world()))

    def test_relative_angles_per_episode(self):
        for case_id, want in EXPECTED.items():
            layer, rt = built((f"realsea_twin={case_id}",), vessel="wamv_vrx_v2_opt1", n=8)
            reset(layer, rt, axis=-0.7)
            seen = set()
            for i in range(8):
                stamp = layer.episode_stamp(i)["runtime"]
                wave = stamp["waves"]["mean_direction_rad"]
                seen.add(round(wrap(wave + 0.7), 6))
                self.assertAlmostEqual(math.degrees(wrap(stamp["wind"]["world_flow_to_rad"] - wave)),
                                       want["wind_deg"], delta=0.05)
                self.assertAlmostEqual(math.degrees(wrap(stamp["current"]["world_flow_to_rad"] - wave)),
                                       want["cur_deg"], delta=0.05)
            self.assertEqual(len(seen), 8)            # 8 envs, 8 different compass-8 strata

    def test_closed_loop_stamps_the_twin(self):
        for case_id in EXPECTED:
            cfg = G.journal_cfg("blueboat_v2", task="reach", tokens=(f"realsea_twin={case_id}",))
            env = G.run(cfg, 45, num_envs=2, deadline_s=0.5)
            for obs in env.observations:
                self.assertTrue(bool(torch.isfinite(obs).all()))
            header = env.journal_certificate_header()
            params = header["conditions"]["parameters"]["waves"]
            self.assertNotIn("spectrum_case", params)
            self.assertEqual(params["gamma"], 3.3)
            record = env.journal_episode_record(0)
            hashes = G.pairing.condition_primitive_hashes(record["conditions"])
            self.assertEqual(hashes, {k: v for k, v in record["scenario_hashes"].items() if k in hashes})


if __name__ == "__main__":
    unittest.main(verbosity=2)
