"""总管 12-11 (station keeping, already-holding starts face the incoming flow): HydroV2ConditionLayer.preview_flow is
READ ONLY and gives, per row, the component (current / wind / None) and the flow-to direction that the next
reset_runtime of those rows gives them. On the REAL condition layer with the REAL d1_d2 training mixture. CPU only.

Run: python -B tasks/_shared/conditions/tests/test_preview_flow.py
"""
from __future__ import annotations

import importlib
import math
import sys
import unittest

sys.dont_write_bytecode = True
import torch

import e3_fixtures as F

tm = importlib.import_module(F.PACKAGE + ".conditions.training_mixture")
SA_CORE = importlib.import_module(F.PACKAGE + ".conditions.sa_hazard.core")

SEED = 1001
N = 16
D1_PRESETS = ("journal.waves.D1", "journal.wind.D1", "journal.current.D1",
              "journal.actuator.cap.D1", "journal.actuator.gain.D1", "journal.actuator.lag.D1",
              "journal.actuator.resistance.D1", "journal.perception.noise.D1",
              "journal.perception.bias.D1", "journal.perception.latency.D1",
              "journal.perception.dropout.D1")


def layer_with_mixture(seed=SEED):
    m = tm.TrainingMixture(seed=seed, task="station_keeping", vessel="blueboat_v2", appearing_wired=True,
                           mode="d1_d2", hazard_rule=SA_CORE.RULE_VERSION)
    layer, rt = F.build(D1_PRESETS, n=N, seed=seed)
    layer.attach_training_mixture(m)
    return layer, rt


def reset(layer, rt, ids, axis):
    rt.reset(ids)
    layer.reset_runtime(ids, reference_axis_rad=axis, task_episode_ids=F.task_episode_ids(layer, ids),
                        outage_start_s=torch.full((ids.numel(),), 0.05))
    layer.configure_runtime(rt, ids)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class PreviewFlow(unittest.TestCase):
    def test_preview_equals_what_the_reset_starts_and_moves_nothing(self):
        layer, rt = layer_with_mixture()
        g = torch.Generator().manual_seed(7)
        ids = torch.arange(N, dtype=torch.long)
        seen = {"current": 0, "wind": 0, None: 0}
        for _ in range(12):
            axis = (torch.rand(N, generator=g, dtype=torch.float64) * 2 - 1) * math.pi
            episodes = F.task_episode_ids(layer, ids)
            before = layer.scenario.episode_indices().clone()
            got = layer.preview_flow(ids, episodes, axis)
            self.assertEqual(got, layer.preview_flow(ids, episodes, axis))             # repeatable
            self.assertTrue(torch.equal(before, layer.scenario.episode_indices()))     # no counter moved
            reset(layer, rt, ids, axis)
            current = layer._current_direction_world()
            for i, (component, flow_to) in enumerate(got):
                on_c, on_w = bool(layer._gates["current"][i]), bool(layer._gates["wind"][i])
                seen[component] += 1
                if component == "current":
                    self.assertTrue(on_c)
                    self.assertAlmostEqual(wrap(flow_to - float(current[i])), 0.0, places=12)
                elif component == "wind":
                    self.assertTrue(on_w and not on_c)
                    self.assertAlmostEqual(wrap(flow_to - float(layer.wind.direction_rad[i])), 0.0, places=12)
                else:
                    self.assertFalse(on_c or on_w, (i, layer.training_component(i)))
                    self.assertIsNone(flow_to)
        self.assertGreater(seen["current"], 0, seen)
        self.assertGreater(seen["wind"], 0, seen)
        self.assertGreater(seen[None], 0, seen)

    def test_no_mixture_gives_none_and_a_wrong_counter_raises(self):
        layer, rt = F.build(D1_PRESETS, n=N, seed=SEED)
        ids = torch.arange(N, dtype=torch.long)
        axis = torch.zeros(N, dtype=torch.float64)
        self.assertEqual(layer.preview_flow(ids, F.task_episode_ids(layer, ids), axis), [(None, None)] * N)
        layer, rt = layer_with_mixture()
        with self.assertRaises(ValueError):
            layer.preview_flow(ids, F.task_episode_ids(layer, ids) + 1, axis)


if __name__ == "__main__":
    unittest.main()
