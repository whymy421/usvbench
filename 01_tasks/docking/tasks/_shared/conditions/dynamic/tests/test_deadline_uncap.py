"""Deadline uncap (owner decision 2026-11-26): the D7 runtime check against the frozen encounter deadline.

Run: python -B tasks/_shared/conditions/dynamic/tests/test_deadline_uncap.py   (CPU, no Isaac)

* default adapter (referee v1): a clock past the frozen deadline raises, exactly as before;
* allow_runtime_past_frozen_deadline (set by the journal env only under the referee v-next): an episode with no live
  intruder (route task D0, moving basin v1 D0 = every mover frozen) may run past it and finishes normally;
* a live intruder (route task D >= 1, moving basin D >= 1 movers) still raises: its trajectory / witness are admitted
  only up to the frozen deadline (no re-admission, no bypass);
* up to the frozen deadline the stamp is byte-identical with and without the switch.
"""
import unittest

import fixtures as f

d = f.d
BB, WAMV, _ = f.VESSELS
DT = 1.0 / 120.0


def admitted(task, vessel):
    env = f.envelope(vessel)
    ctx = f.context(task, env)
    key = f.key(task, env=0, episode=0)
    ladder = d.build_ladder(ctx, key, f.suite(env))
    return ctx, key, d.admit_ladders([(key, ladder)])


def bridge_for(task, allow):
    adapter = d.make_adapter(task)
    if allow:
        adapter.allow_runtime_past_frozen_deadline = True
    return d.HazardBridge(adapter, d.DynamicRuntimeConfig(motion_rule=d.release.RUNTIME_RULE_VERSION), DT, 3.0)


def run(task, ctx, assignment, allow, until_s, stride=60):
    """Step the row with the ship parked at its start pose every ``stride`` physics ticks up to ``until_s``."""
    bridge = bridge_for(task, allow)
    bridge.reset_rows((0,), {0: assignment})
    end = int(round(until_s / DT))
    for tick in list(range(0, end, stride)) + [end]:
        bridge.step({0: tick}, {0: ctx.initial_pose})
    return bridge


class TestFrozenDeadlineCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reach = admitted("reach", WAMV)
        cls.basin = admitted("moving_basin", WAMV)

    def deadline(self, pool_tuple, dose):
        ctx, key, pool = pool_tuple
        a = pool.assignment(key, dose)
        return ctx, a, a.candidate.request.encounter.duration_s

    def test_default_adapter_still_raises_past_the_deadline(self):
        for dose in (0, 2):
            ctx, a, duration = self.deadline(self.reach, dose)
            with self.assertRaisesRegex(ValueError, "^runtime exceeded the frozen encounter deadline$"):
                run("reach", ctx, a, False, duration + 1.2 * 2.0)
        self.assertFalse(d.make_adapter("reach").allow_runtime_past_frozen_deadline)

    def test_no_live_intruder_runs_past_the_deadline_under_vnext(self):
        ctx, a, duration = self.deadline(self.reach, 0)
        bridge = run("reach", ctx, a, True, 1.2 * duration)          # 1.2 x the frozen deadline (WAM-V current D4)
        self.assertFalse(bridge.contact(0))
        stamp = bridge.finish(0, "timeout")
        self.assertGreater(stamp["payload"]["runtime"]["last_time_s"], duration)
        self.assertEqual(stamp["payload"]["runtime"]["first_detection_s"], None)

    def test_live_intruder_still_raises_under_vnext(self):
        ctx, a, duration = self.deadline(self.reach, 2)
        with self.assertRaisesRegex(ValueError, "live intruder"):
            run("reach", ctx, a, True, duration + 0.5)

    def test_moving_basin_frozen_movers_pass_moving_ones_raise(self):
        ctx, a, duration = self.deadline(self.basin, 0)
        self.assertTrue(all(o.speed_bound_mps == 0.0 for o in a.candidate.request.encounter.intruders))
        bridge = run("moving_basin", ctx, a, True, 1.2 * duration)
        bridge.finish(0, "timeout")
        ctx, a, duration = self.deadline(self.basin, 1)
        self.assertTrue(any(o.speed_bound_mps > 0.0 for o in a.candidate.request.encounter.intruders))
        with self.assertRaisesRegex(ValueError, "live intruder"):
            run("moving_basin", ctx, a, True, duration + 0.5)

    def test_stamp_identical_up_to_the_deadline(self):
        for dose in (0, 2):
            ctx, a, duration = self.deadline(self.reach, dose)
            stamps = [run("reach", ctx, a, allow, duration).finish(0, "timeout") for allow in (False, True)]
            self.assertEqual(stamps[0]["sha256"], stamps[1]["sha256"])
            self.assertEqual(stamps[0]["payload"], stamps[1]["payload"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
