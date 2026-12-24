"""Two-stage ring (大脑 2026-12-22, = the small boat's ring 43 / 44): switch rw_late_drop, on (default) = a late success gets
LATE_DROP less, off = stage 1, no drop. CPU tests on the stage-1 harness (scripted motion = plumbing, not physics).
Run: python -B -m pytest -q -p no:cacheprovider tasks/hazard_nav/test_a11_late_drop.py"""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_a11_wamv_scale as W  # noqa: E402
from test_a11_wamv_scale import A, A11T, ATTRS, C17, FB, M, NEW, R, TASK, WAMV, torch  # noqa: E402

OFF = ["--a11-rw-late-drop", "off"]


def play(vehicle, attrs, speeds, ticks):
    """[(tick, row, tier, value, time)] of every ended episode, the lines at the end, and every reward."""
    torch.manual_seed(0)
    env = W.make_env(vehicle, attrs, 8)
    C17.StartAwareScript(env, [FB.along(env, v) for v in speeds])
    env.reset()
    a, ends, rewards = env._a11, [], []
    for k in range(ticks):
        tick = (env.episode_length_buf + 1).tolist()
        lines = [(float(a.direct[i]), float(a.standard[i]), float(a.extreme[i])) for i in range(8)]
        rewards.append(env.step(torch.zeros(8, 2))[1].detach().to(torch.float64).clone())
        for i in range(8):
            if int(env.episode_length_buf[i]) != tick[i]:
                o = a.last_outcome[i]
                ends.append((k, i, o["tier"], o["value"], o["time_to_success_s"], lines[i]))
    return a, ends, torch.stack(rewards)


class LateDrop(unittest.TestCase):
    def test_tables(self):
        self.assertEqual((A.SWITCHES["rw_late_drop"], A.DEFAULTS["rw_late_drop"]), (("on", "off"), "on"))
        self.assertEqual(A11T.STAGE3_VALUES["rw_late_drop"], ("on", "off"))
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["rw_late_drop"], "on")
        self.assertIn("rw_late_drop", A.EN_ROUTE)
        self.assertEqual([c for c, names in A.CARRIES.items() if "rw_late_drop" in names], ["hazard_nav"])
        self.assertEqual(R.LATE_DROP, {"ring": 15.0})

    def test_plan_states_the_value(self):
        on, said, off = (W.preflight(W.ARGS + NEW + x) for x in ([], ["--a11-rw-late-drop", "on"], OFF))
        self.assertEqual([p["a11"]["switches"]["rw_late_drop"] for p in (on, said, off)], ["on", "on", "off"])
        self.assertEqual(on["a11"]["switches"], said["a11"]["switches"])
        d = {k for k in on["a11"]["switches"] if on["a11"]["switches"][k] != off["a11"]["switches"][k]}
        self.assertEqual(d, {"rw_late_drop"})
        for k in ("gamma_vnext", "a11_vessel_scale", "budget", "rw_terminal_dangerous", "obs_dim"):
            self.assertEqual(on["a11"][k], off["a11"][k], k)
        self.assertEqual((on["agent"]["planned_config_sha256"], on["mixture"]), (off["agent"]["planned_config_sha256"], off["mixture"]))

    def test_refusals(self):
        no_table = [x for x in W.RB.MIX] + OFF
        for args, vessel, task, why in ((no_table, "blueboat", TASK, "only together with rw_route=on and kext_table=bing or wamv"),
                                        (FB.ARGS + FB.BING + OFF, "blueboat", "forced_crossing", "is defined for ring only")):
            with self.assertRaises(C17.T.TrainingRefusal) as e:
                W.preflight(args, vessel=vessel, task=task)
            self.assertIn(why, str(e.exception))
        with self.assertRaises(M.A11EvalError):
            M.configure_cfg(types.SimpleNamespace(rw_late_drop="off"), M.policy_io("on", 10))

    def one_vessel(self, vehicle, attrs, speeds, ticks):
        """off = the arrival line itself (the small tree aad52527's rule); nothing but the late arrivals differs from on."""
        a_on, on, r_on = play(vehicle, attrs, speeds, ticks)
        a_off, off, r_off = play(vehicle, dict(attrs, rw_late_drop="off"), speeds, ticks)
        self.assertEqual([repr(e[:3] + e[4:]) for e in on], [repr(e[:3] + e[4:]) for e in off])   # same episodes, tiers, times (nan = no arrival)
        want, late, on_time = torch.zeros_like(r_on), 0, 0
        for (k, i, tier, v_on, t, lines), (_, _, _, v_off, _, _) in zip(on, off):
            if tier in ("on_time", "late"):
                self.assertAlmostEqual(v_off, R.arrival_bing(t, *lines), places=9)
            self.assertAlmostEqual(v_off - v_on, 15.0 if tier == "late" else 0.0, places=9)
            want[k, i] = v_off - v_on
            late, on_time = late + (tier == "late"), on_time + (tier == "on_time")
        self.assertTrue(late and on_time)
        self.assertLess(float((r_off - r_on - want).abs().max()), 1e-4)                         # float32 rewards
        self.assertTrue(torch.equal(r_on[want == 0], r_off[want == 0]))                        # every other tick bit for bit
        self.assertEqual((a_on.summary()["late_drop"], a_off.summary()["late_drop"]),
                         ({"switch": "on", "points": 15.0}, {"switch": "off", "points": 0.0}))
        print("\n  %s: %d on time, %d late; off - on = 15 on the late ones only" % (vehicle, on_time, late))

    def test_wamv(self):
        self.one_vessel(WAMV, ATTRS, (2.2, 1.9, 1.7, 1.6, 1.4, 1.2, 1.1, 1.0), 12000)

    def test_blueboat(self):
        self.one_vessel("blueboat_v2", FB.NEW, (2.4, 2.0, 1.9, 1.8, 1.7, 1.6, 1.4, 1.2), 6000)

    def test_record_field(self):
        import json
        import ppo_training_record as TR
        schema = json.loads(TR.SCHEMA_FILE.read_text(encoding="utf-8"))
        self.assertEqual(TR.LATE_DROP_RECORD_FIELDS, ("a11_late_drop",))
        self.assertIn("a11_late_drop", schema["properties"])
        rec = {name: None for name in TR.RECORD_FIELDS}
        for value, ok in (({"switch": "on", "points": 15.0}, True), ({"switch": "off", "points": 0.0}, True),
                          ({"switch": "off", "points": 15.0}, False), ({"switch": "on", "points": 0.0}, False), ("on", False)):
            with self.assertRaises(TR.RecordError) as e:                                        # the empty record fails later
                TR.validate(dict(rec, a11_late_drop=value))
            self.assertEqual("a11_late_drop" not in str(e.exception), ok, value)


if __name__ == "__main__":
    unittest.main(verbosity=2)