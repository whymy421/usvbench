"""train_mix_d2: training mixture mode "d1_d2" (calm 30 %, single-suite D1 35 %, single-suite D2 35 %). CPU only.

Run: python -B tasks/_shared/conditions/tests/test_training_mixture_d1_d2.py
Covers:
  * Unchanged (mandatory): the DEFAULT mixture (mode d1) against the golden snapshot written from commit 463a64f
    (fixtures/training_mixture_golden_463a64f.json, mixture_golden.py), and the condition layer of 463a64f run SIDE
    BY SIDE with this tree (git archive of tasks/_shared at 463a64f loaded as a second package): with the default
    mixture attached and without a mixture, every physics input, runtime configure call, perception output and
    episode stamp is identical (skipped only when git or the commit is unavailable).
  * Mode d1_d2 sampler: exact shares per block (7 suites: 6 + 7 + 7 = 20; 6 suites: 5 + 6 + 6 = 17), the J10
    exceptions and exceptions_calm, sub-axis cycles per level, determinism and reset-order independence, hazard
    dose levels, gate levels, stamp contents, digest recomputation, refusals.
  * Mode d1_d2 layer: every (component, level) row equals a layer built directly with that single preset at that
    level (physics inputs, runtime degradation, perception outputs, stamped values); calm rows equal a calm layer;
    the validation stand-in (CalmMixture) runs every row calm; the route-anchored training pool refuses a D2 dose.
"""
from __future__ import annotations

import collections
from fractions import Fraction
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
import zipfile

sys.dont_write_bytecode = True
import numpy as np
import torch

import e3_fixtures as F
import mixture_golden

tm = importlib.import_module(F.PACKAGE + ".conditions.training_mixture")
jc = importlib.import_module(F.PACKAGE + ".conditions.journal_config")
TH = importlib.import_module(F.PACKAGE + ".training_hazards")
A11C = importlib.import_module(F.PACKAGE + ".a11_curriculum")

BASE_COMMIT = "463a64f"
SEED = 1001
D1_PRESETS = ("journal.waves.D1", "journal.wind.D1", "journal.current.D1",
              "journal.actuator.cap.D1", "journal.actuator.gain.D1", "journal.actuator.lag.D1",
              "journal.actuator.resistance.D1", "journal.perception.noise.D1",
              "journal.perception.bias.D1", "journal.perception.latency.D1",
              "journal.perception.dropout.D1")
LAYER_COMPONENTS = ("waves", "wind", "current", "actuator.cap", "actuator.gain", "actuator.lag",
                    "actuator.resistance", "perception.noise", "perception.bias", "perception.latency",
                    "perception.dropout")
AXIS = 0.3
OUTAGE_START_S = 0.05          # task critical-phase start (frame 3): the outage happens inside a short test


SA_CORE = importlib.import_module(F.PACKAGE + ".conditions.sa_hazard.core")
PAIRING = importlib.import_module(F.PACKAGE + ".conditions.pairing")
STAMP = importlib.import_module(F.PACKAGE + ".conditions.stamp")
RULE = SA_CORE.RULE_VERSION                 # the SA rule this process selected (USVBENCH_SA_RULE, default v3)


def mix(mode="d1_d2", appearing=True, seed=SEED, task="scatter", vessel="blueboat_v2", **kwargs):
    if mode != "d1":
        kwargs.setdefault("hazard_rule", RULE)
    return tm.TrainingMixture(seed=seed, task=task, vessel=vessel, appearing_wired=appearing, mode=mode, **kwargs)


# ============================================================== unchanged (mandatory)
class UnchangedGolden(unittest.TestCase):
    def test_default_mixture_equals_the_463a64f_golden(self):
        golden = json.loads(mixture_golden.GOLDEN.read_text(encoding="ascii"))
        now = json.loads(json.dumps(mixture_golden.snapshot(tm), sort_keys=True))
        self.assertEqual(golden["source_commit"], BASE_COMMIT)
        self.assertEqual(sorted(now["configs"]), sorted(golden["configs"]))
        for label in golden["configs"]:
            self.assertEqual(now["configs"][label], golden["configs"][label], label)

    def test_default_component_level_is_the_463a64f_referee_label(self):
        """journal_referee_vnext.episode_components / ppo_vnext_a11.components_for now read component_level; in
        mode d1 it is the 463a64f label level(suite) (golden component_levels_sha256)."""
        golden = json.loads(mixture_golden.GOLDEN.read_text(encoding="ascii"))
        for label, kwargs in mixture_golden.CONFIGS:
            for seed in mixture_golden.SEEDS:
                m = tm.TrainingMixture(seed=seed, **kwargs)
                levels = [[m.component_level(env, k) for k in range(mixture_golden.EPISODES)]
                          for env in range(mixture_golden.ENVS)]
                self.assertEqual(mixture_golden._sha(levels),
                                 golden["configs"][label]["per_seed"][str(seed)]["component_levels_sha256"], label)
                gl = m.gate_levels([3] * 40, list(range(40)))
                g = m.gates([3] * 40, list(range(40)))
                for name in tm.GATES:
                    self.assertTrue(np.array_equal(gl[name] > 0, g[name]), (label, name))

    def test_default_constructor_fields(self):
        m = tm.TrainingMixture(seed=SEED, task="scatter", vessel="blueboat_v2", appearing_wired=True)
        self.assertEqual((m.mode, m.calm_slots, m.block_length, m.slot_levels), ("d1", 3, 10, (1,)))
        self.assertNotIn("mode", m.spec())
        self.assertEqual(tm.default_calm_slots("d1", False), 3)
        self.assertEqual(m.stamp(), m.stamp(None, None))


def _profile(pkg):
    vehicles = importlib.import_module(pkg + ".vehicles_v2")
    hydro = importlib.import_module(pkg + ".hydro_v2")
    mixer = importlib.import_module(pkg + ".thruster_mixer")
    spec = vehicles.get_vehicle_v2("blueboat_v2")
    return SimpleNamespace(name="blueboat_v2_e3_test_profile", status="test (D5 registry adapters only)",  # = F.profile
                           hydro=hydro.HydroSpec(**vehicles.to_d3_hydro_kwargs(spec)),
                           thrusters=mixer.ThrusterSpec(**vehicles.to_d3_thruster_kwargs(spec)),
                           com_offset_actor_m=(0.0, 0.0, 0.0), actor_to_hull=F.IDENTITY)


def _load_package(name, shared):
    parent = ModuleType(name)
    parent.__path__ = [str(shared)]
    sys.modules[name] = parent
    spec = importlib.util.spec_from_file_location(name + ".conditions", shared / "conditions" / "__init__.py",
                                                  submodule_search_locations=[str(shared / "conditions")])
    api = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = api
    spec.loader.exec_module(api)
    return api


def _canonical(value):
    return json.dumps(value, sort_keys=True, default=repr)


class UnchangedSideBySide(unittest.TestCase):
    """The 463a64f condition layer and this tree's, driven identically (default mixture / no mixture)."""
    PKG = "_mixd2_base463"
    N = 32
    STEPS = 60

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="mixd2_base_")
        archive = Path(cls.tmp) / "base.zip"
        try:
            subprocess.run(["git", "-c", "core.autocrlf=false", "archive", "--format=zip", "-o", str(archive),
                            BASE_COMMIT, "tasks/_shared"], cwd=str(F.REPO), check=True, capture_output=True,
                           timeout=600)
        except (OSError, subprocess.SubprocessError) as exc:
            shutil.rmtree(cls.tmp, ignore_errors=True)
            raise unittest.SkipTest("git archive %s unavailable: %s" % (BASE_COMMIT, exc))
        with zipfile.ZipFile(archive) as z:
            z.extractall(cls.tmp)
        cls.old_api = _load_package(cls.PKG, Path(cls.tmp) / "tasks" / "_shared")
        cls.old_tm = importlib.import_module(cls.PKG + ".conditions.training_mixture")
        cls.old_profile = _profile(cls.PKG)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def build(self, old, presets, mixture_kwargs=None):
        api = self.old_api if old else F.api
        cfg = F.env_cfg("station_keeping", condition_presets=tuple(presets), conditions=None, seed=SEED,
                        vehicle="blueboat_v2")
        layer = api.build_conditions(cfg, self.N, "cpu", family="station_keeping")
        rt = F.FakeRuntime(self.old_profile if old else F.profile("blueboat_v2"), self.N)
        layer.bind_runtime(rt)
        if mixture_kwargs is not None:
            module = self.old_tm if old else tm
            layer.attach_training_mixture(module.TrainingMixture(seed=SEED, **mixture_kwargs))
        return layer, rt

    def drive(self, layer, rt, resets, steps=40):
        generator = torch.Generator().manual_seed(17)
        n = self.N
        out = []
        for k in range(steps):
            if k in resets:
                ids = torch.as_tensor(resets[k])
                rt.reset(ids)
                layer.reset_runtime(ids, reference_axis_rad=torch.full((ids.numel(),), AXIS, dtype=torch.float64),
                                    task_episode_ids=F.task_episode_ids(layer, ids),
                                    outage_start_s=torch.full((ids.numel(),), OUTAGE_START_S))
                layer.configure_runtime(rt, ids)
                out.append(("stamps-after-reset", [_canonical(layer.episode_stamp(i)) for i in range(n)]))
                out.append(("components", [layer.training_component(i) for i in range(n)]))
                # GPT r1 item 1: the scenario hashes (each tree's own pairing module) are identical too
                out.append(("hashes-after-reset", [layer.scenario_hashes(i) for i in range(n)]))
            position = torch.randn((n, 3), generator=generator)
            velocity = torch.randn((n, 6), generator=generator) * 0.5
            quat = F.quaternion_yaw(torch.randn(n, generator=generator))
            for _ in range(F.DECIMATION):
                inputs = layer.physics_inputs(velocity, quat)
                waves = inputs.waves
                out.append(("inputs", inputs.current_velocity_w.clone(),
                            None if inputs.wind_force_w is None else inputs.wind_force_w.clone(),
                            None if inputs.wind_torque_w is None else inputs.wind_torque_w.clone(),
                            None if waves is None else tuple(t.clone() for t in (
                                waves.amplitude, waves.omega, waves.k, waves.direction, waves.phase))))
                rt.step(torch.zeros((n, 2)), position, velocity, quat, torch.zeros((n, 3)), **inputs.as_kwargs())
            x = torch.randn((n, 2), generator=generator)
            v = torch.randn((n, 3), generator=generator)
            out.append(("perception", layer.observation_out("pos", x).clone(), layer.observation_out("vel", v).clone(),
                        layer.measurement_age_s("pos").clone()))
        out.append(("final-stamps", [_canonical(layer.episode_stamp(i)) for i in range(n)]))
        out.append(("final-hashes", [layer.scenario_hashes(i) for i in range(n)]))
        out.append(("context", _canonical(layer.context)))
        configure = [c for c in rt.calls if c[0] == "configure"]
        out.append(("configure", configure))
        return out

    def assert_same(self, a, b, where=""):
        self.assertEqual(type(a), type(b), where)
        if isinstance(a, torch.Tensor):
            self.assertTrue(a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), where)
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b), where)
            for k, (x, y) in enumerate(zip(a, b)):
                self.assert_same(x, y, "%s/%d" % (where, k))
        else:
            self.assertEqual(a, b, where)

    def run_both(self, presets, mixture_kwargs):
        """Both trees through the same resets (full and partial, in shuffled row order); returns the components
        the new layer ran (every layer component must occur, so no gate path goes untested)."""
        resets = {0: tuple(range(self.N))}
        for k in range(3, self.STEPS - 2, 3):
            rows = list(range(k % 2, self.N, 2)) if k % 9 else list(range(self.N))
            resets[k] = tuple(reversed(rows)) if k % 6 == 0 else tuple(rows)
        results = []
        for old in (True, False):
            layer, rt = self.build(old, presets, mixture_kwargs)
            results.append(self.drive(layer, rt, resets, steps=self.STEPS))
        self.assert_same(results[0], results[1], "old vs new")
        return {name for item in results[1] if item[0] == "components" for name in item[1]}

    def test_default_mixture_layer_is_identical_to_463a64f(self):
        seen = set()
        for kwargs in (dict(task="scatter", vessel="blueboat_v2", appearing_wired=True),
                       dict(task="scatter", vessel="blueboat_v2", appearing_wired=True, calm_slots=0),
                       dict(task="station_keeping", vessel="blueboat_v2", appearing_wired=True, exceptions_calm=True)):
            with self.subTest(**kwargs):
                seen |= self.run_both(D1_PRESETS, kwargs)
        self.assertTrue(set(LAYER_COMPONENTS) | {"calm", "dynamic", "appearing"} <= seen, sorted(seen))

    def test_no_mixture_layer_is_identical_to_463a64f(self):
        for presets in (D1_PRESETS, ("journal.waves.D2", "journal.wind.D3", "journal.current.D2",
                                     "journal.actuator.gain.D2", "journal.perception.latency.D2",
                                     "journal.perception.dropout.D2", "journal.perception.noise.D3")):
            with self.subTest(presets=presets):
                self.run_both(presets, None)

    def test_old_and_new_mixture_stamps_and_digests_agree(self):
        for label, kwargs in mixture_golden.CONFIGS:
            for seed in (SEED, 90001):
                old = self.old_tm.TrainingMixture(seed=seed, **kwargs)
                new = tm.TrainingMixture(seed=seed, **kwargs)
                self.assertEqual(_canonical(old.stamp({"calm": 1})), _canonical(new.stamp({"calm": 1})), label)
                self.assertEqual(old.digest(), new.digest(), label)


# ============================================================== mode d1_d2: sampler
class Sampler(unittest.TestCase):
    def test_fortress_five_family_blocks(self):
        # 史进 12-10 R7: four calm episodes and each eligible family once at each dose.
        schedule = mix(task="fortress")
        expected = [("calm", 0)] * 4 + [
            (family, dose) for family in ("waves", "wind", "current", "actuator", "perception") for dose in (1, 2)]
        self.assertEqual(schedule.block_length, len(expected))
        for env in range(4):
            for start in (0, 14, 28):
                actual = [(schedule.component(env, k).split(".")[0], schedule.component_level(env, k))
                          for k in range(start, start + 14)]
                self.assertCountEqual(actual, expected)

    def test_blocks_7_suites_calm6_d1_7_d2_7(self):
        m = mix()
        self.assertEqual((m.calm_slots, m.block_length), (6, 20))
        for env in range(10):
            for block in range(8):
                slots = [m._slot_d1_d2(env, block * 20 + p) for p in range(20)]
                self.assertEqual(sum(1 for n, k in slots if n == "calm"), 6)
                for suite in m.suites:
                    for level in (1, 2):
                        got = [n for n, k in slots if n.split(".")[0] == suite and k == level]
                        self.assertEqual(len(got), 1, (env, block, suite, level, slots))

    def test_blocks_6_suites_calm5_d1_6_d2_6(self):
        m = mix(appearing=False, task="path_following")
        self.assertEqual((m.calm_slots, m.block_length, m.suites[-1]), (5, 17, "dynamic"))
        for env in range(10):
            for block in range(8):
                slots = [m._slot_d1_d2(env, block * 17 + p) for p in range(17)]
                self.assertEqual(sum(1 for n, k in slots if n == "calm"), 5)
                self.assertEqual(sum(1 for n, k in slots if k == 1), 6)
                self.assertEqual(sum(1 for n, k in slots if k == 2), 6)
                self.assertNotIn("appearing", [n for n, k in slots])

    def test_exact_weights_and_realised_shares(self):
        for appearing, b, calm in ((True, 20, 6), (False, 17, 5)):
            m = mix(appearing=appearing)
            w, lw = m.weights(), m.level_weights()
            self.assertEqual(sum(w.values()), 1)
            self.assertEqual(sum(lw.values()), 1)
            self.assertEqual(w["calm"], Fraction(calm, b))
            self.assertEqual(lw["waves@D1"], Fraction(1, b))
            self.assertEqual(lw["waves@D2"], Fraction(1, b))
            self.assertEqual(lw["actuator.lag@D2"], Fraction(1, 4 * b))
            d1 = sum(v for k, v in lw.items() if k.endswith("@D1"))
            d2 = sum(v for k, v in lw.items() if k.endswith("@D2"))
            self.assertEqual((d1, d2), (Fraction(len(m.suites), b), Fraction(len(m.suites), b)))
            counts = {}
            episodes = 4 * b                         # one full sub-axis cycle per level
            for env in range(12):
                for k in range(episodes):
                    key = "%s@D%d" % (m.component(env, k), m.component_level(env, k))
                    counts[key] = counts.get(key, 0) + 1
            self.assertEqual({k: Fraction(v, 12 * episodes) for k, v in counts.items()},
                             {k: v for k, v in lw.items() if v})
        seven = mix()
        self.assertEqual([seven.level_weights()[k] for k in ("calm@D0",)], [Fraction(3, 10)])
        self.assertEqual(sum(v for k, v in seven.level_weights().items() if k.endswith("@D1")), Fraction(7, 20))

    def test_calm_slots_are_configurable(self):
        m = mix(calm_slots=3)
        self.assertEqual((m.block_length, m.weights()["calm"]), (17, Fraction(3, 17)))
        self.assertEqual(mix(calm_slots=0).block_length, 14)

    def test_axis_cycles_per_level(self):
        m = mix()
        for env in range(6):
            for suite, axes in tm.AXIS_SUITES.items():
                for level in (1, 2):
                    seen = [m.component(env, k) for k in range(m.block_length * 8)
                            if m.component(env, k).startswith(suite + ".") and m.component_level(env, k) == level]
                    self.assertEqual(len(seen), 8)
                    for cycle in range(2):
                        self.assertEqual(sorted(s.split(".")[1] for s in seen[4 * cycle:4 * cycle + 4]), sorted(axes))

    def test_pure_function_of_the_key_and_reset_order(self):
        a, b = mix(), mix()
        keys = [(e, k) for e in range(6) for k in range(45)]
        forward = [(a.component(e, k), a.component_level(e, k)) for e, k in keys]
        backward = [(b.component(e, k), b.component_level(e, k)) for e, k in reversed(keys)][::-1]
        self.assertEqual(forward, backward)
        self.assertNotEqual([(mix(seed=2003).component(e, k)) for e, k in keys], [f[0] for f in forward])
        state = np.random.get_state()[1].copy()
        torch_state = torch.random.get_rng_state().clone()
        mix().gate_levels([3, 1], [17, 40])
        self.assertTrue(np.array_equal(state, np.random.get_state()[1]))
        self.assertTrue(torch.equal(torch_state, torch.random.get_rng_state()))
        # batched reads (layer reset rows in any order) equal the single reads
        ids, eps = np.array([5, 0, 3, 3]), np.array([7, 19, 0, 33])
        gl = mix().gate_levels(ids, eps)
        for row, (i, e) in enumerate(zip(ids, eps)):
            name, level = a.component(i, e), a.component_level(i, e)
            on = {g: int(gl[g][row]) for g in tm.GATES if gl[g][row]}
            self.assertEqual(on, {} if name == "calm" else {name: level})

    def test_new_stream_groups_and_digest(self):
        d1, d12 = mix(mode="d1"), mix()
        self.assertNotEqual(d1.digest(), d12.digest())
        self.assertEqual(d12.spec()["stream_groups"], [tm.STREAM_GROUP_D1_D2, tm.AXIS_STREAM_GROUP_D1_D2])
        self.assertNotIn(tm.STREAM_GROUP_D1_D2, (tm.STREAM_GROUP, tm.AXIS_STREAM_GROUP))

    def test_hazard_doses_and_exceptions(self):
        m = mix()
        for env in range(4):
            for k in range(60):
                name, level = m.component(env, k), m.component_level(env, k)
                for suite in ("dynamic", "appearing"):
                    self.assertEqual(m.hazard_dose(suite, env, k), level if name == suite else 0)
        self.assertEqual(mix(appearing=False).hazard_dose("appearing", 0, 3), 0)
        # 史进 12-10: neither hazard has a slot for station keeping, including with exceptions_calm.
        for exceptions in (False, True):
            sk = mix(task="station_keeping", exceptions_calm=exceptions)
            self.assertEqual(sk.block_length, 14)
            self.assertEqual(sk.level_weights()["calm@D0"], Fraction(4, 14))
            self.assertEqual(sk.spec()["mixture_mode"]["slot_doses"], {s: [1, 2] for s in tm.SUITE_ORDER[:5]})
        dock = mix(task="docking")
        self.assertEqual(dock.spec()["mixture_mode"]["slot_doses"]["appearing"], [2, 2])
        self.assertEqual(dock.spec()["mixture_mode"]["slot_doses"]["dynamic"], [1, 2])

    def test_stamp_contents(self):
        m = mix()
        s = m.stamp({"calm": 2}, {"calm@D0": 2})
        self.assertEqual(s["mode"], "d1_d2")
        self.assertEqual(s["sampler"], tm.SAMPLER_PROTOCOL_D1_D2)
        self.assertEqual(s["calm_slots"], 6)
        self.assertEqual(s["block_length"], 20)
        self.assertEqual(s["required_tokens"], m.slot_tokens(1))
        mm = s["mixture_mode"]
        self.assertEqual(mm["slot_tokens"]["D2"], ["waves=D2", "wind=D2", "current=D2", "actuator=D2",
                                                    "perception=D2", "dynamic=D2", "appearing=D2"])
        self.assertEqual(s["presets"]["waves"]["values"]["waves"]["hs_m"], 0.125)
        d2 = mm["slot_presets"]["D2"]
        self.assertEqual(d2["waves"]["values"]["waves"]["hs_m"], 0.25)
        self.assertEqual(d2["wind"]["values"]["wind"]["u10_mps"], 6.0)
        self.assertEqual(d2["current"]["values"]["current"]["speed_mps"], 0.5)
        self.assertEqual(d2["actuator.cap"]["values"]["actuator"]["thrust_cap"], 0.75)
        self.assertEqual(d2["perception.dropout"]["values"]["perception"]["outage_s"], 0.3)
        self.assertEqual(d2["dynamic"]["level"], 2)
        self.assertIn("journal.perception.noise.D2", mm["slot_preset_names"]["D2"])
        self.assertEqual(mm["level_weights"]["calm@D0"], "3/10")
        self.assertEqual(s["assigned_episode_starts_by_level"], {"calm@D0": 2})
        self.assertNotIn("realised_hazard_delivery", s)
        self.assertEqual(s["mixture_sha256"], mix().digest())
        # GPT r1 item 2: the hazard slots are described by the active SA rule (not the legacy appearing gap)
        self.assertEqual(s["hazard_rule"], RULE)
        for slot, block in ((1, s["presets"]), (2, d2)):
            for suite, key, ratios in (("dynamic", "ttc_ratio", SA_CORE.TTC_RATIOS),
                                       ("appearing", "headway_ratio", SA_CORE.HEADWAY_RATIOS)):
                rec = block[suite]
                self.assertEqual((rec["rule"], rec["level"], rec["values"]), (RULE, slot, {key: float(ratios[slot])}))
                self.assertNotIn("ladder", rec)
                self.assertEqual(rec["definition"], tm.SA_HAZARD_RULES[RULE])
        self.assertEqual(set(tm.SA_HAZARD_RULES), set(SA_CORE.RULE_VERSIONS))
        other = [r for r in SA_CORE.RULE_VERSIONS if r != RULE][0]
        self.assertNotEqual(mix(hazard_rule=other).digest(), mix().digest())
        with_delivery = m.stamp({"calm": 2}, {"calm@D0": 2}, {"dynamic@D2": {"assigned": 1}})
        self.assertEqual(with_delivery["realised_hazard_delivery"], {"dynamic@D2": {"assigned": 1}})
        self.assertEqual(with_delivery["mixture_sha256"], m.digest())

    def test_digest_recomputes_from_the_stamp(self):
        sys.path.insert(0, str(F.REPO / "scripts"))
        try:
            R = importlib.import_module("ppo_training_record")
        finally:
            sys.path.pop(0)
        for m in (mix(), mix(appearing=False), mix(task="station_keeping", exceptions_calm=True), mix(mode="d1")):
            stamp = json.loads(json.dumps(m.stamp({"calm": 1})))
            self.assertEqual(R.recompute_mixture_digest(stamp), m.digest())
        stamp = json.loads(json.dumps(mix().stamp()))
        stamp["mixture_mode"]["slot_doses"]["waves"] = [1, 3]
        with self.assertRaises(R.RecordError):
            R.recompute_mixture_digest(stamp)

    def test_record_checks_level_counts_delivery_and_preflight(self):
        """GPT r1 item 3: ppo_training_record.check_mixture_d1_d2 / check_preflight_mixture accept a consistent
        mode-d1_d2 stamp and refuse missing or inconsistent per-level counts, delivery entries and a preflight
        whose mixture digest / mode / hazard rule differ."""
        sys.path.insert(0, str(F.REPO / "scripts"))
        try:
            R = importlib.import_module("ppo_training_record")
        finally:
            sys.path.pop(0)
        m = mix()
        n = 40
        levels, counts = {}, {}
        for e in range(n):
            for k in range(3):
                name, level = m.component(e, k), m.component_level(e, k)
                key = "%s@D%d" % (name, level)
                levels[key] = levels.get(key, 0) + 1
                counts[name] = counts.get(name, 0) + 1
        delivery = {}
        for key, value in levels.items():
            if key.split("@")[0] in tm.HAZARD_SUITES:
                gone = value // 3
                delivery[key] = {"assigned": value, "unavailable": gone,
                                 "unavailable_reasons": {"beyond_sensing_range": gone} if gone else {},
                                 "available": value - gone, "released": 1, "not_released": value - gone - 2,
                                 "aborted": 0, "open": 1}
        good = json.loads(json.dumps(m.stamp(counts, levels, delivery)))
        rule = {"rule": RULE}
        self.assertTrue(R.check_mixture_d1_d2(good, rule))

        def refused(edit, sa_rule=rule):
            bad = json.loads(json.dumps(good))
            edit(bad)
            with self.assertRaises(R.RecordError):
                R.check_mixture_d1_d2(bad, sa_rule)

        hazard = sorted(delivery)[0]
        refused(lambda s: s.pop("assigned_episode_starts_by_level"))
        refused(lambda s: s.pop("realised_hazard_delivery"))
        refused(lambda s: s["assigned_episode_starts_by_level"].update({"waves@D1": levels["waves@D1"] + 1}))
        refused(lambda s: s["assigned_episode_starts_by_level"].update({"waves@D3": 1}))       # not a slot dose
        refused(lambda s: s["assigned_episode_starts_by_level"].update({"calm@D1": 1}))
        refused(lambda s: s["realised_episode_starts"].update({"wind": counts["wind"] + 1}))
        refused(lambda s: s["realised_hazard_delivery"].pop(hazard))
        refused(lambda s: s["realised_hazard_delivery"][hazard].update(assigned=delivery[hazard]["assigned"] + 1))
        refused(lambda s: s["realised_hazard_delivery"][hazard].update(released=2))           # no longer adds up
        refused(lambda s: s["realised_hazard_delivery"][hazard].pop("open"))
        refused(lambda s: s["realised_hazard_delivery"][hazard].update(unavailable_reasons={}))
        refused(lambda s: None, {"rule": [r for r in SA_CORE.RULE_VERSIONS if r != RULE][0]})
        refused(lambda s: s.update(mode="d1"))
        # GPT r2 item 3: sa_rule required; non-canonical or unknown count keys refused
        refused(lambda s: None, None)
        refused(lambda s: None, {})

        def rekey(s, old, new):
            s["assigned_episode_starts_by_level"][new] = s["assigned_episode_starts_by_level"].pop(old)

        refused(lambda s: rekey(s, "waves@D1", "waves@D01"))
        refused(lambda s: rekey(s, "waves@D1", "waves@D+1"))
        refused(lambda s: rekey(s, "calm@D0", "calm@D00"))
        refused(lambda s: s["realised_episode_starts"].update({"waves2": 0}))
        self.assertEqual(R.recompute_mixture_digest(good), m.digest())
        preflight = {"mixture": json.loads(json.dumps(m.stamp())), "mixture_mode": "d1_d2"}
        self.assertTrue(R.check_preflight_mixture(preflight, good))
        for edit in (lambda p: p["mixture"].update(mixture_sha256="0" * 64), lambda p: p.update(mixture_mode="d1"),
                     lambda p: p["mixture"].update(hazard_rule="x"), lambda p: p.pop("mixture")):
            bad = json.loads(json.dumps(preflight))
            edit(bad)
            with self.assertRaises(R.RecordError):
                R.check_preflight_mixture(bad, good)
        other = json.loads(json.dumps(mix(hazard_rule=[r for r in SA_CORE.RULE_VERSIONS if r != RULE][0]).stamp()))
        with self.assertRaises(R.RecordError):
            R.check_preflight_mixture({"mixture": other, "mixture_mode": "d1_d2"}, good)
        # GPT r2 item 3: the mode is read from the preflight too; a legacy D1 stamp swapped into a D2 run is refused
        legacy = json.loads(json.dumps(mix(mode="d1").stamp({"calm": 1})))
        admission = {"stack_tokens": ["journal.waves.D2"], "stack_parameters_sha256": "0" * 64, "admission": {}}
        planned_d2 = dict(preflight, admission_d2=admission)          # what train_journal_ppo writes in d1_d2
        self.assertEqual(R.preflight_mixture_mode(planned_d2), "d1_d2")
        self.assertEqual(R.preflight_mixture_mode({"mixture": legacy}), "d1")
        self.assertEqual(R.preflight_mixture_mode({"mixture": None}), "d1")
        self.assertEqual(R.preflight_mixture_mode({}), "d1")
        for planned in (planned_d2, {"mixture": preflight["mixture"]}, {"mixture_mode": "d1_d2", "mixture": legacy}):
            with self.assertRaises(R.RecordError):
                R.check_preflight_mixture(planned, legacy)
        # GPT r3 item 3: D2 admission must agree with BOTH mode declarations; every partial / contradictory set is
        # refused, incl. GPT's case (mixture_mode "d1" next to admission_d2, legacy mixture)
        for contradictory in ({"mixture": legacy, "mixture_mode": "d1", "admission_d2": admission},        # GPT
                              {"mixture": preflight["mixture"], "mixture_mode": "d1", "admission_d2": admission},
                              {"mixture": legacy, "admission_d2": admission},
                              {"mixture": legacy, "admission_d2": {}},
                              {"mixture": legacy, "mixture_mode": "d1"},
                              {"mixture": legacy, "mixture_mode": "d1_d2", "admission_d2": admission},
                              {"mixture": preflight["mixture"], "mixture_mode": "d1_d2"},          # no admission
                              {"mixture": preflight["mixture"], "admission_d2": admission},        # no mixture_mode
                              {"mixture": preflight["mixture"]},
                              dict(planned_d2, admission_d2={}), dict(planned_d2, admission_d2=None),
                              dict(planned_d2, mixture_mode="d2"), {"mixture": "x"}, []):
            with self.assertRaises(R.RecordError, msg=contradictory if isinstance(contradictory, list) else
                                   sorted(contradictory)):
                R.preflight_mixture_mode(contradictory)

    def test_refusals(self):
        with self.assertRaises(tm.MixtureError):
            mix(mode="d2")
        with self.assertRaises(tm.MixtureError):
            mix(calm_slots=-1)
        with self.assertRaises(tm.MixtureError):
            mix(purpose="final_test")
        with self.assertRaises(tm.MixtureError):
            mix().component_level(-1, 0)
        with self.assertRaises(tm.MixtureError):
            mix(mode="d1").slot_dose("waves", 2)
        with self.assertRaises(tm.MixtureError):
            tm.default_calm_slots("x")
        with self.assertRaises(tm.MixtureError):              # GPT r1: d1_d2 names the SA rule; d1 takes none
            mix(hazard_rule=None)
        with self.assertRaises(tm.MixtureError):
            mix(hazard_rule="state_anchored_v9")
        with self.assertRaises(tm.MixtureError):
            mix(mode="d1", hazard_rule=RULE)


# ============================================================== mode d1_d2: condition layer
def reset_rows(layer, rt, ids):
    ids = torch.as_tensor(ids, dtype=torch.long)
    rt.reset(ids)
    layer.reset_runtime(ids, reference_axis_rad=torch.full((ids.numel(),), AXIS, dtype=torch.float64),
                        task_episode_ids=F.task_episode_ids(layer, ids),
                        outage_start_s=torch.full((ids.numel(),), OUTAGE_START_S))
    layer.configure_runtime(rt, ids)


class LayerLevels(unittest.TestCase):
    N = 16
    STEPS = 26            # control steps per episode: the D2 outage (frames 3 .. 21) ends inside

    def coverage(self, m):
        """Episodes needed so that every (layer component, level) occurs on some row of the first N envs."""
        want = {(c, k) for c in LAYER_COMPONENTS for k in (1, 2)}
        seen, episodes = set(), 0
        while not want <= seen:
            for env in range(self.N):
                name = m.component(env, episodes)
                if name != "calm" and name in LAYER_COMPONENTS:
                    seen.add((name, m.component_level(env, episodes)))
            episodes += 1
            self.assertLess(episodes, 200)
        return episodes

    def test_every_level_row_equals_a_layer_built_at_that_level(self):
        m = mix()
        episodes = self.coverage(m)
        layer, rt = F.build(D1_PRESETS, n=self.N, seed=SEED)
        layer.attach_training_mixture(m)
        direct = {(c, k): F.build(("journal.%s.D%d" % (c, k),), n=self.N, seed=SEED)
                  for c in LAYER_COMPONENTS for k in (1, 2)}
        calm = F.build((), n=self.N, seed=SEED)
        everyone = [(layer, rt), calm] + list(direct.values())
        generator = torch.Generator().manual_seed(29)
        checked = set()
        calm_rows = 0
        for episode in range(episodes):
            for lay, r in everyone:
                reset_rows(lay, r, range(self.N))
            rows = {i: (layer.training_component(i), layer.training_component_level(i)) for i in range(self.N)}
            for i, (name, level) in rows.items():
                self.assertEqual((name, level), (m.component(i, episode), m.component_level(i, episode)))
            outs = {id(lay): [] for lay, _ in everyone}
            for _ in range(self.STEPS):
                position = torch.randn((self.N, 3), generator=generator)
                velocity = torch.randn((self.N, 6), generator=generator) * 0.5
                quat = F.quaternion_yaw(torch.randn(self.N, generator=generator))
                x = torch.randn((self.N, 2), generator=generator)
                v = torch.randn((self.N, 3), generator=generator)
                for lay, r in everyone:
                    record = outs[id(lay)]
                    for _ in range(F.DECIMATION):
                        inputs = lay.physics_inputs(velocity, quat)
                        record.append(("current", inputs.current_velocity_w.clone()))
                        record.append(("wind", None if inputs.wind_force_w is None else
                                       torch.cat((inputs.wind_force_w, inputs.wind_torque_w), -1).clone()))
                        w = inputs.waves
                        record.append(("waves", None if w is None else
                                       torch.cat((w.amplitude, w.omega, w.k, w.direction, w.phase), -1).clone()))
                        r.step(torch.zeros((self.N, 2)), position, velocity, quat, torch.zeros((self.N, 3)),
                               **inputs.as_kwargs())
                    record.append(("pos", lay.observation_out("pos", x).clone()))
                    record.append(("vel", lay.observation_out("vel", v).clone()))
                    record.append(("age", lay.measurement_age_s("pos").clone()))
            for i, (name, level) in rows.items():
                if name == "calm":
                    ref = calm[0]
                    calm_rows += 1
                elif name in LAYER_COMPONENTS:
                    ref = direct[(name, level)][0]
                    checked.add((name, level))
                else:
                    continue                                  # hazard rows: the layer runs calm for them
                    # (the hazard itself is the SA bridge's, tested through hazard_dose)
                self.compare_row(layer, ref, outs[id(layer)], outs[id(ref)], i, name, level)
            # hazard rows are calm in the layer
            for i, (name, level) in rows.items():
                if name in ("dynamic", "appearing"):
                    self.compare_row(layer, calm[0], outs[id(layer)], outs[id(calm[0])], i, name, level)
        self.assertEqual(checked, {(c, k) for c in LAYER_COMPONENTS for k in (1, 2)})
        self.assertGreater(calm_rows, 0)
        counts = layer.training_mixture_level_counts()
        self.assertEqual(sum(counts.values()), self.N * episodes)

    def test_staggered_resets_match_direct_layers(self):
        """GPT r1 item 4: rows end their episodes at DIFFERENT control steps (lengths 5 .. 22 steps, varying per
        row and episode; reset batches in shuffled order), so D1, D2 and calm rows run side by side and reset next
        to each other. Every row at every step (physics inputs, perception output and age), and every finished
        episode (latched actuator values, stamped runtime values, scenario hashes) equals the layer built
        directly at that row's (component, level); hazard and calm rows equal the calm layer."""
        n, total = self.N, 150
        m = mix()
        layer, rt = F.build(D1_PRESETS, n=n, seed=SEED)
        layer.attach_training_mixture(m)
        direct = {(c, k): F.build(("journal.%s.D%d" % (c, k),), n=n, seed=SEED)
                  for c in LAYER_COMPONENTS for k in (1, 2)}
        calm = F.build((), n=n, seed=SEED)
        everyone = [(layer, rt), calm] + list(direct.values())
        generator = torch.Generator().manual_seed(31)
        episode = [0] * n
        ends = [5 + (7 * i) % 11 for i in range(n)]
        current = {}
        seen, finished, mixed_steps = set(), 0, 0

        def reference(i):
            name, level = current[i]
            return direct[(name, level)][0] if name in LAYER_COMPONENTS else calm[0]

        def reset(ids):
            for lay, r in everyone:
                reset_rows(lay, r, ids)
            for i in ids:
                current[i] = (layer.training_component(i), layer.training_component_level(i))
                self.assertEqual(current[i], (m.component(i, episode[i]), m.component_level(i, episode[i])))
                seen.add(current[i])

        reset(list(range(n)))
        for step in range(1, total + 1):
            due = [i for i in range(n) if ends[i] == step]
            if due:
                for i in due:                       # the finished episode first (stamp before its reset)
                    name, level = current[i]
                    self.compare_episode(layer, reference(i), i, name, level, (i, episode[i], name, level))
                    finished += 1
                    episode[i] += 1
                    ends[i] = step + 5 + (7 * i + 3 * episode[i]) % 18
                reset(list(reversed(due)) if step % 2 else due)
            levels = {current[i][1] for i in range(n)}
            mixed_steps += int({0, 1, 2} <= levels)
            position = torch.randn((n, 3), generator=generator)
            velocity = torch.randn((n, 6), generator=generator) * 0.5
            quat = F.quaternion_yaw(torch.randn(n, generator=generator))
            x = torch.randn((n, 2), generator=generator)
            v = torch.randn((n, 3), generator=generator)
            outs = {}
            for lay, r in everyone:
                record = outs[id(lay)] = []
                for _ in range(F.DECIMATION):
                    inputs = lay.physics_inputs(velocity, quat)
                    record.append(("current", inputs.current_velocity_w.clone()))
                    record.append(("wind", None if inputs.wind_force_w is None else
                                   torch.cat((inputs.wind_force_w, inputs.wind_torque_w), -1).clone()))
                    w = inputs.waves
                    record.append(("waves", None if w is None else
                                   torch.cat((w.amplitude, w.omega, w.k, w.direction, w.phase), -1).clone()))
                    r.step(torch.zeros((n, 2)), position, velocity, quat, torch.zeros((n, 3)), **inputs.as_kwargs())
                record.append(("pos", lay.observation_out("pos", x).clone()))
                record.append(("vel", lay.observation_out("vel", v).clone()))
                record.append(("age", lay.measurement_age_s("pos").clone()))
            for i in range(n):
                self.compare_outputs(outs[id(layer)], outs[id(reference(i))], i, (i, step, current[i]))
        self.assertGreater(finished, 3 * n)
        self.assertGreater(mixed_steps, total // 2)             # calm, D1 and D2 rows side by side
        self.assertGreaterEqual(len({k for _, k in seen}), 3)
        counts = layer.training_mixture_level_counts()
        self.assertEqual(sum(counts.values()), n + finished)
        # GPT r1 item 1: the pairing recomputes the effective blocks; a stamp whose effective values or level-2
        # parameters were edited is refused (never hashed)
        row = next(i for i in range(n) if current[i][1] == 2 and current[i][0] in ("waves", "wind", "current"))
        stamp = json.loads(json.dumps(layer.episode_stamp(row)))
        block = current[row][0]
        for edit in (lambda s: s["runtime"]["training_mixture"]["effective_parameters"][block].update(enabled=False),
                     lambda s: s["context"]["parameters_level2"][block].update(enabled=False),
                     lambda s: s["runtime"]["training_mixture"].update(gates_level2=[]),
                     lambda s: s["context"].pop("parameters_level2")):
            bad = json.loads(json.dumps(stamp))
            edit(bad)
            with self.assertRaises(PAIRING.PairingError):
                PAIRING.condition_primitive_hashes(bad)

    def test_perception_runtime_must_be_the_exact_effective_settings(self):
        """GPT r2 item 1: a mode-d1_d2 stamp whose perception runtime disagrees with the effective settings in ANY
        amount is refused (latency 6 -> 1 frames was accepted in r1): frames = effective seconds / control period,
        the outage window that long, the bias of the effective magnitude, the axes = the mixture gates."""
        n = self.N
        layer, rt = F.build(D1_PRESETS, n=n, seed=SEED)
        layer.attach_training_mixture(mix())
        found = {}
        reset_rows(layer, rt, list(range(n)))
        for _ in range(40):
            for i in range(n):
                label = (layer.training_component(i), layer.training_component_level(i))
                if label[0] in ("perception.latency", "perception.dropout", "perception.bias") \
                        and label not in found:
                    found[label] = json.loads(json.dumps(layer.episode_stamp(i)))
            if len(found) == 6:
                break
            reset_rows(layer, rt, list(range(n)))
        self.assertEqual(len(found), 6, sorted(found))
        lat2 = found[("perception.latency", 2)]["runtime"]["perception"]
        self.assertGreater(lat2["latency_frames"], 1)
        edits = {
            ("perception.latency", 2): [lambda p: p.update(latency_frames=1),
                                        lambda p: p.update(latency_frames=p["latency_frames"] + 1),
                                        lambda p: p.update(latency_frames=0),
                                        lambda p: p.pop("control_dt_s"),
                                        lambda p: p.update(control_dt_s=p["control_dt_s"] * 2)],
            ("perception.latency", 1): [lambda p: p.update(latency_frames=p["latency_frames"] + 1)],
            ("perception.dropout", 2): [lambda p: p.update(outage_frames=p["outage_frames"] - 1),
                                        lambda p: p.update(outage_end_frame=p["outage_end_frame"] + 1),
                                        lambda p: p.update(training_level2_axes=[])],
            ("perception.dropout", 1): [lambda p: p.update(outage_frames=p["outage_frames"] + 1),
                                        lambda p: p.update(latency_frames=1)],
            ("perception.bias", 2): [lambda p: p.update(bias_vector_world_m=[v * 0.5 for v in
                                                                             p["bias_vector_world_m"]]),
                                     lambda p: p.update(training_axes_on=["bias", "noise"])],
            ("perception.bias", 1): [lambda p: p.update(bias_vector_world_m=[0.0, 0.0])],
        }
        # GPT r3 item 1: the frames follow the EPISODE's control period (context), not the runtime clock
        def rescale(p, k):                       # every runtime field consistent with a k-times longer clock
            p["control_dt_s"] = p["control_dt_s"] * k
            for field in ("latency_frames", "outage_frames"):
                p[field] = p[field] // k
            if "outage_start_frame" in p:
                p["outage_end_frame"] = p["outage_start_frame"] + p["outage_frames"]
                p["outage_start_s"] = p["outage_start_frame"] * p["control_dt_s"]

        edits[("perception.latency", 2)] += [
            lambda p: p.update(control_dt_s=p["control_dt_s"] * p["latency_frames"], latency_frames=1),  # GPT's case
            lambda p: rescale(p, 2), lambda p: p.update(control_dt_s=True)]
        edits[("perception.dropout", 2)] += [
            lambda p: p.pop("outage_start_frame"), lambda p: p.pop("outage_end_frame"),
            lambda p: p.update(outage_start_frame=None, outage_end_frame=None),
            lambda p: p.update(outage_start_s=p["outage_start_s"] + p["control_dt_s"]),
            lambda p: p.pop("outage_start_s"), lambda p: rescale(p, 2),
            lambda p: p.update(outage_start_frame=-1, outage_end_frame=p["outage_frames"] - 1)]
        edits[("perception.dropout", 1)] += [lambda p: p.pop("outage_end_frame"), lambda p: rescale(p, 3)]
        edits[("perception.bias", 2)] += [lambda p: p.pop("training_axes_on"),
                                          lambda p: p.pop("training_level2_axes")]
        # GPT r4 (minor): a hand-edited NaN / inf skipped the comparison (abs(nan - x) > tol is False)
        for label in (("perception.dropout", 2), ("perception.dropout", 1)):
            edits[label] += [lambda p: p.update(outage_start_s=float("nan")),
                             lambda p: p.update(outage_start_s=float("inf"))]
        edits[("perception.bias", 2)] += [lambda p: p.update(bias_vector_world_m=[float("nan"), 0.0])]
        for label, stamp in found.items():
            PAIRING.condition_primitive_hashes(stamp)                        # the real stamp is accepted
            for k, edit in enumerate(edits[label]):
                bad = json.loads(json.dumps(stamp))
                edit(bad["runtime"]["perception"])
                with self.assertRaises(PAIRING.PairingError, msg=(label, k)):
                    PAIRING.condition_primitive_hashes(bad)
        stamp = found[("perception.latency", 2)]
        for edit in (lambda c: c.update(control_dt_s=c["control_dt_s"] * 1.5),      # not whole physics steps
                     lambda c: c.pop("control_dt_s"), lambda c: c.update(physics_dt_s=0.0)):
            bad = json.loads(json.dumps(stamp))
            edit(bad["context"])
            with self.assertRaises(PAIRING.PairingError):
                PAIRING.condition_primitive_hashes(bad)
        # the clock moved in BOTH places (context and runtime, frames to match): a stamp that is consistent on its
        # own, but no longer pairs with the run's honest stamps (validate_pair compares the context clock)
        bad = json.loads(json.dumps(stamp))
        k = bad["runtime"]["perception"]["latency_frames"]
        bad["context"]["control_dt_s"] *= k
        bad["runtime"]["perception"].update(control_dt_s=bad["context"]["control_dt_s"], latency_frames=1)
        record = {"conditions": stamp, "scenario_hashes": PAIRING.condition_primitive_hashes(stamp)}
        moved = {"conditions": bad, "scenario_hashes": PAIRING.condition_primitive_hashes(bad)}
        with self.assertRaisesRegex(PAIRING.PairingError, "control_dt_s"):
            PAIRING.validate_pair(record, moved, "perception")

    def compare_row(self, layer, ref, mine, theirs, i, name, level):
        where = (i, name, level)
        self.compare_outputs(mine, theirs, i, where)
        self.compare_episode(layer, ref, i, name, level, where)

    def compare_episode(self, layer, ref, i, name, level, where):
        """Latched actuator values, the stamped runtime values and (GPT r1 item 1) every condition primitive hash of
        row i equal those of the layer built directly at that single preset (calm / hazard rows: the calm layer)."""
        for key in ("thrust_cap", "motor_gain", "additional_lag_s"):     # latched by configure_runtime (every layer)
            mine_t = getattr(layer.runtime.degradation, key)[i]
            ref_t = getattr(ref.runtime.degradation, key)[i]
            self.assertTrue(torch.equal(mine_t, ref_t), (where, key, mine_t, ref_t))
        self.assertTrue(torch.equal(layer.runtime.resistance_scale[i], ref.runtime.resistance_scale[i]), where)
        stamp, ref_stamp = layer.episode_stamp(i), ref.episode_stamp(i)
        self.compare_stamp(stamp["runtime"], ref_stamp["runtime"], name, level, where)
        self.assertEqual(stamp["parameters_sha256"],                       # still the header's D1 stack digest
                         STAMP.stamp_conditions_v3(layer.cfg)["parameters_sha256"], where)
        mine_h, ref_h = layer.scenario_hashes(i, stamp), ref.scenario_hashes(i, ref_stamp)
        self.assertEqual(mine_h, ref_h, (where, sorted(k for k in mine_h if mine_h[k] != ref_h.get(k))))
        self.assertEqual(mine_h, PAIRING.condition_primitive_hashes(json.loads(json.dumps(stamp))), where)

    def compare_outputs(self, mine, theirs, i, where):
        self.assertEqual(len(mine), len(theirs))
        for (kind, a), (kind_b, b) in zip(mine, theirs):
            self.assertEqual(kind, kind_b)
            if kind == "waves":
                a_row = None if a is None or not bool(a[i, :a.shape[1] // 5].abs().sum() > 0) else a[i]
                b_row = None if b is None else b[i]
                if b_row is None:
                    self.assertIsNone(a_row, where)
                else:
                    self.assertTrue(a_row is not None and torch.equal(a_row, b_row), (where, kind))
                continue
            if kind == "wind":
                a_row = torch.zeros(6) if a is None else a[i]
                b_row = torch.zeros(6) if b is None else b[i]
                self.assertTrue(torch.equal(a_row.to(b_row.dtype), b_row), (where, kind, a_row, b_row))
                continue
            self.assertTrue(torch.equal(a[i], b[i]), (where, kind, a[i], b[i]))

    def compare_stamp(self, mine, ref, name, level, where):
        suite = name.split(".")[0]
        block = mine["training_mixture"]
        self.assertEqual((block["component"], block["level"], block["mode"]), (name, level, "d1_d2"))
        self.assertEqual(block["gates_level2"], [name] if level == 2 and name in LAYER_COMPONENTS else [])
        if suite == "waves":
            for key in ("hs_m", "realisation_sha256", "mean_direction_rad"):
                self.assertEqual(mine["waves"][key], ref["waves"][key], (where, key))
        elif suite == "wind":
            for key in ("applied_vessel_height_speed_mps", "gust_mps_at_stamp", "world_flow_to_rad"):
                self.assertEqual(mine["wind"][key], ref["wind"][key], (where, key))
        elif suite == "current":
            self.assertEqual(mine["current"]["speed_mps"], ref["current"]["speed_mps"], where)
        elif suite == "actuator":
            for key in ("thrust_cap", "motor_gain_port_starboard", "additional_lag_s", "resistance_scale"):
                self.assertEqual(mine["actuator"][key], ref["actuator"][key], (where, key))
            if name == "actuator.gain":
                self.assertEqual(mine["actuator"]["failing_side"], ref["actuator"]["failing_side"], where)
        elif suite == "perception":
            p, q = mine["perception"], ref["perception"]
            axis = name.split(".")[1]
            self.assertEqual(p["training_level2_axes"], [axis] if level == 2 else [])
            if axis == "latency":
                self.assertEqual(p["latency_frames"], q["latency_frames"], where)
            elif axis == "dropout":
                for key in ("outage_frames", "outage_start_frame", "outage_end_frame"):
                    self.assertEqual(p[key], q[key], (where, key))
            elif axis == "bias":
                self.assertEqual(p["bias_vector_world_m"], q["bias_vector_world_m"], where)

    def test_stand_in_runs_every_row_calm(self):
        m = mix()
        layer, rt = F.build(D1_PRESETS, n=8, seed=SEED)
        layer.attach_training_mixture(m)
        layer._mixture = A11C.CalmMixture(m)
        reset_rows(layer, rt, range(8))
        for name in layer.LAYER_GATES:
            self.assertFalse(bool(layer._gates[name].any()), name)
            self.assertFalse(bool(layer._gates2[name].any()), name)
        self.assertEqual([layer.training_component_level(i) for i in range(8)], [0] * 8)
        self.assertEqual(layer.validation_starts(), 8)
        self.assertEqual(layer.training_mixture_level_counts(), {})
        self.assertEqual(float(layer.runtime.degradation.thrust_cap.min()), 1.0)

    def test_stamps_context_and_certificate_refusal(self):
        m = mix()
        layer, rt = F.build(D1_PRESETS, n=4, seed=SEED)
        layer.attach_training_mixture(m)
        reset_rows(layer, rt, range(4))
        with self.assertRaises(RuntimeError):
            layer.certificate_stamp()
        self.assertEqual(layer.context["training_mixture"]["mixture_sha256"], m.digest())
        level2 = layer.context["resolved_level2"]
        self.assertEqual(level2["waves"]["hs_m"], 0.25)
        self.assertEqual(level2["wind"]["u10_mps"], 6.0)
        self.assertEqual(level2["current"]["speed_mps"], 0.5)
        self.assertEqual(level2["actuator"]["thrust_cap"], 0.75)
        self.assertEqual((level2["perception"]["latency_frames"], level2["perception"]["outage_frames"]), (6, 18))
        for i in range(4):
            block = layer.episode_stamp(i)["runtime"]["training_mixture"]
            self.assertEqual(block["mixture_sha256"], m.digest())
            self.assertFalse(block["certificate_eligible"])

    def test_attach_order_and_guards(self):
        m = mix()
        # factory order: mixture attached before the runtime is bound (journal envs)
        cfg = F.env_cfg(condition_presets=D1_PRESETS, seed=SEED)
        cfg.journal_training_mixture = m
        cfg.journal_conditions = jc.resolve_journal_conditions(m.required_tokens(), seed=SEED)
        early = F.api.build_conditions(cfg, 4, "cpu", family="station_keeping")
        self.assertIsNone(early._sea2)
        early.bind_runtime(F.FakeRuntime(F.profile("blueboat_v2"), 4))
        self.assertIsNotNone(early._sea2)
        self.assertIsNotNone(early._wind2)
        late, rt = F.build(D1_PRESETS, n=4, seed=SEED)
        late.attach_training_mixture(mix())
        self.assertEqual(early.context["resolved_level2"], late.context["resolved_level2"])
        # the layer must be built with the D1 stack
        wrong, _ = F.build(("journal.waves.D2",) + D1_PRESETS[1:], n=4, seed=SEED)
        with self.assertRaises(tm.MixtureError):
            wrong.attach_training_mixture(mix())
        # level-2 perception gates are required exactly when the level-2 parameters exist
        with self.assertRaises(RuntimeError):
            late.perception.set_training_gates([0], {a: [False] for a in late.perception.TRAINING_AXES})
        with self.assertRaises(ValueError):
            late.perception.set_training_gates([0], {a: [False] for a in late.perception.TRAINING_AXES},
                                               gates2={a: [True] for a in late.perception.TRAINING_AXES})

    def test_layer_config_at_level_2(self):
        resolved = jc.resolve_journal_conditions(mix().required_tokens(), seed=SEED)
        cfg2 = tm.layer_config_at(mix(), resolved.conditions, 2)
        self.assertIs(tm.layer_config_at(mix(), resolved.conditions, 1), resolved.conditions)
        self.assertEqual((cfg2.waves.hs_m, cfg2.wind.u10_mps, cfg2.current.speed_mps), (0.25, 6.0, 0.5))
        self.assertEqual((cfg2.actuator.thrust_cap, cfg2.actuator.motor_gain_one_sided,
                          cfg2.actuator.additional_lag_s, cfg2.actuator.resistance_scale), (0.75, 0.85, 0.1, 1.25))
        self.assertEqual((cfg2.perception.pos_noise_sigma_m, cfg2.perception.pos_bias_m,
                          cfg2.perception.latency_s, cfg2.perception.outage_s), (0.1, 0.2, 0.1, 0.3))
        self.assertEqual(cfg2.seed, SEED)
        # the D2 slot stack resolves (the entry point admits it beside the D1 stack)
        d2 = jc.resolve_journal_conditions(mix().slot_tokens(2), seed=SEED)
        self.assertEqual(d2.conditions.waves.hs_m, 0.25)
        self.assertEqual((d2.dynamic_dose, d2.appearing_dose), (2, 2))


class Hazards(unittest.TestCase):
    def gate(self, mixture, task="moving_basin"):
        gate = TH.TrainingHazardGate.__new__(TH.TrainingHazardGate)
        gate.mixture, gate.training_suite, gate.level, gate.sa_replaced = mixture, "dynamic", 1, False
        gate.slot_doses = (1,)                                     # what __init__ sets everywhere but MW-P2
        return gate

    def key(self, env, episode):
        return SimpleNamespace(env=env, episode=episode, eval_seed=SEED, hazard_group="g")

    def test_moving_basin_ladder_mixed_and_legacy_d1(self):
        m = mix(task="moving_basin")
        gate = self.gate(m)
        gate.task, gate.slot_doses = "moving_basin", (1, 2)       # what __init__ sets for this pool (MW-P2)
        # MW-P2 (史进 12-11, share 总管 12-11): the v2 ladder is the 7th category, L1 = dynamic D1, L2 = dynamic D2;
        # every block 6 / 7 / 7 with each category exactly once per level, no rotating pair
        self.assertEqual(m.suites, ("waves", "wind", "current", "actuator", "perception", "dynamic", "appearing"))
        self.assertFalse(m.rotating_pair)
        self.assertEqual((m.block_length, m.calm_slots), (20, 6))
        self.assertEqual(m.level_weights()["dynamic@D1"], Fraction(1, 20))
        self.assertEqual(m.level_weights()["dynamic@D2"], Fraction(1, 20))
        self.assertEqual(m.spec()["mixture_mode"]["decision"], tm.MW_P2_DECISION)
        self.assertEqual(m.spec()["mixture_mode"]["slot_tokens"]["D2"][5], "dynamic=D2")
        self.assertEqual(m.preset_records(2)["dynamic"]["rule"], "moving_basin_v2 ladder L2")
        for env in range(4):
            for block in range(8):
                doses, served = [], []
                for episode in range(20 * block, 20 * (block + 1)):
                    doses.append(m._slot_d1_d2(env, episode))
                    served.append(gate.component_dose(self.key(env, episode)))
                self.assertEqual([[d for _, d in doses].count(i) for i in range(3)], [6, 7, 7])
                for level in (1, 2):
                    names = sorted(c.split(".")[0] for c, d in doses if d == level)
                    self.assertEqual(names, sorted(m.suites), (env, block, level))   # one slot per category
                self.assertEqual(sorted(s for s in served if s), [1, 2])             # L1 and L2 served
                self.assertEqual([s for s in served if s],
                                 [d for c, d in doses if c == "dynamic"])
        d1 = self.gate(mix(mode="d1", task="moving_basin"))
        for episode in range(30):
            d1.component_on(self.key(1, episode))      # mode d1 never raises
        other = self.gate(mix(task="scatter"))         # every other pool still serves D1 only
        with self.assertRaises(TH.TrainingHazardError):
            for episode in range(40):
                other.component_on(self.key(0, episode))

    def test_entry_point_refuses_d1_d2_where_the_dynamic_suite_is_not_state_anchored(self):
        sys.path.insert(0, str(F.REPO / "scripts"))
        try:
            T = importlib.import_module("train_journal_ppo")
        except Exception as exc:                       # noqa: BLE001 (optional trainer dependencies)
            raise unittest.SkipTest("train_journal_ppo not importable here: %s" % exc)
        finally:
            sys.path.pop(0)
        mods = SimpleNamespace(mixture=tm)
        old = os.environ.get("USVBENCH_MOVING_BASIN_VERSION")
        try:                                           # MW-P2: the ladder L1 / L2 on version 2 only
            os.environ["USVBENCH_MOVING_BASIN_VERSION"] = "2"
            self.assertIsNone(T.d2_hazard_problem(mods, "moving_basin", mix(task="moving_basin")))
            os.environ["USVBENCH_MOVING_BASIN_VERSION"] = "1"
            self.assertIn("MW-P2", T.d2_hazard_problem(mods, "moving_basin", mix(task="moving_basin")))
            os.environ.pop("USVBENCH_MOVING_BASIN_VERSION")       # unset = version 1: refused
            self.assertIn("MW-P2", T.d2_hazard_problem(mods, "moving_basin", mix(task="moving_basin")))
            for bad in ("x", "2.0", " "):                           # malformed: a clean refusal, never a crash
                os.environ["USVBENCH_MOVING_BASIN_VERSION"] = bad
                self.assertIn("invalid", T.d2_hazard_problem(mods, "moving_basin", mix(task="moving_basin")))
        finally:
            if old is None:
                os.environ.pop("USVBENCH_MOVING_BASIN_VERSION", None)
            else:
                os.environ["USVBENCH_MOVING_BASIN_VERSION"] = old
        for task in ("forced_crossing", "iceberg", "ring", "path_following", "path_hazard", "docking",
                     "station_keeping", "harbour_mission"):
            self.assertIsNone(T.d2_hazard_problem(mods, task, mix(task=task)), task)
        self.assertIsNone(T.d2_hazard_problem(mods, "moving_basin", mix(mode="d1", task="moving_basin")))
        args = T.build_parser().parse_args(["--task", "journal:iceberg", "--vessel", "blueboat", "--training-seed",
                                            "90001", "--out", "x"])
        self.assertEqual((args.mixture_mode, args.calm_slots), ("d1", None))


class MwP2Review(unittest.TestCase):
    """MW-P2 review 12-11: the gate constructor, the per-dose admission log and the record reconciliation."""

    def real_gate(self, task, mode="d1_d2", cache=None):
        seed, purpose = 90001, "training_smoke"
        m = mix(mode=mode, task=task, seed=seed, purpose=purpose)
        try:
            return TH.TrainingHazardGate(suite="dynamic", mixture=m, task=task, vessel="blueboat_v2", seed=seed,
                                         num_envs=4, hazard_group="d7_" + task,
                                         cache=cache or TH.TrainingHazardCache(), purpose=purpose)
        except TH.TrainingHazardError as exc:
            if "seed" in str(exc) or "registry" in str(exc):
                raise unittest.SkipTest("training seed registry unavailable here: %s" % exc)
            raise

    def test_constructor_chooses_slot_doses(self):
        self.assertEqual(self.real_gate("moving_basin").slot_doses, (1, 2))
        self.assertEqual(self.real_gate("moving_basin", mode="d1").slot_doses, (1,))
        self.assertEqual(self.real_gate("scatter").slot_doses, (1,))

    def test_cache_counts_per_dose_only_when_asked(self):
        cache = TH.TrainingHazardCache()
        key = collections.namedtuple("Key", "env episode")       # hashable, like the real EpisodeKey
        ok = lambda v: (v, [] if v else ["blocked"])                 # noqa: E731
        cache.get("dynamic", key(0, 1), lambda: True, ok, dose=1)
        cache.get("dynamic", key(0, 2), lambda: False, ok, dose=2)
        cache.get("dynamic", key(0, 2), lambda: False, ok, dose=2)     # served once per key
        cache.get("dynamic", key(1, 3), lambda: True, ok, dose=2)
        cache.get("appearing", key(0, 4), lambda: True, ok)
        log = cache.admission_log()["suites"]
        self.assertEqual(log["dynamic"]["by_dose"], {"D1": {"served": 1, "admitted": 1, "not_admitted": 0},
                                                     "D2": {"served": 2, "admitted": 1, "not_admitted": 1}})
        self.assertEqual(log["dynamic"]["keys_served_d1"], 3)
        self.assertNotIn("by_dose", log["appearing"])                  # every other pool: log unchanged

    def record_module(self):
        sys.path.insert(0, str(F.REPO / "scripts"))
        try:
            return importlib.import_module("ppo_training_record")
        finally:
            sys.path.pop(0)

    def stamp_for(self, m, n=40):
        levels, counts = {}, {}
        for e in range(n):
            for k in range(3):
                name, level = m.component(e, k), m.component_level(e, k)
                key = "%s@D%d" % (name, level)
                levels[key] = levels.get(key, 0) + 1
                counts[name] = counts.get(name, 0) + 1
        delivery = {k: {"assigned": v, "unavailable": 0, "unavailable_reasons": {}, "available": v, "released": v,
                        "not_released": 0, "aborted": 0, "open": 0}
                    for k, v in levels.items() if k.split("@")[0] in tm.HAZARD_SUITES
                    and not (m.task == "moving_basin" and k.startswith("dynamic@"))}
        return json.loads(json.dumps(m.stamp(counts, levels, delivery))), levels

    def test_record_reconciles_the_ladder_with_the_pool(self):
        R = self.record_module()
        m = mix(task="moving_basin")
        good, levels = self.stamp_for(m)
        l1, l2 = levels.get("dynamic@D1", 0), levels.get("dynamic@D2", 0)
        self.assertGreater(l1 * l2, 0)
        adm = {"suites": {"dynamic": {"keys_served_d1": l1 + l2, "by_dose": {"D1": {"served": l1, "admitted": l1 - 1, "not_admitted": 1},
                                                  "D2": {"served": l2, "admitted": l2, "not_admitted": 0}}}}}
        rule = {"rule": RULE}
        self.assertTrue(R.check_mixture_d1_d2(good, rule, adm))
        bad = json.loads(json.dumps(adm))
        bad["suites"]["dynamic"]["by_dose"]["D2"].update(served=l2 - 1, admitted=l2 - 1)   # an L2 row lost
        for broken in (None, {}, {"suites": {"dynamic": {}}}, bad):
            with self.assertRaises(R.RecordError):
                R.check_mixture_d1_d2(good, rule, broken)
        bad = json.loads(json.dumps(adm))
        bad["suites"]["dynamic"]["by_dose"]["D1"]["admitted"] = l1         # does not add up
        with self.assertRaises(R.RecordError):
            R.check_mixture_d1_d2(good, rule, bad)
        bad = json.loads(json.dumps(adm))
        bad["suites"]["dynamic"]["keys_served_d1"] = l1 + l2 + 1          # review 2 (b): D1 + D2 = all served keys
        with self.assertRaises(R.RecordError):
            R.check_mixture_d1_d2(good, rule, bad)
        with self.assertRaises(tm.MixtureError):                          # review 2 (a): no ladder, clean refusal
            mix(task="moving_basin", vessel="no_such_vessel").spec()
        # negative: on any other task the dynamic slots stay in the SA delivery book (the MW-P2 exclusion is MB only)
        other = mix(task="scatter")
        stamp, levels = self.stamp_for(other)
        dyn = sorted(k for k in levels if k.startswith("dynamic@") and levels[k] > 0)
        self.assertTrue(dyn)
        self.assertTrue(R.check_mixture_d1_d2(stamp, rule))
        stamp["realised_hazard_delivery"].pop(dyn[0])
        with self.assertRaises(R.RecordError):
            R.check_mixture_d1_d2(stamp, rule)


if __name__ == "__main__":
    unittest.main(verbosity=2)
