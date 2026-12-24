"""史进 12-11 astern rules on STATION KEEPING (总管 12-11: SK not trained yet, both rules go in), CPU tests.

The REAL StationKeepingEnv on its CPU fixture, the REAL preflight and trainer pieces (a11_family_test_support Pipeline;
scripted motion = plumbing, not physics); returns from what the skrl-like recorder receives.
- SK runs rw_astern vnext (NEW_TERMS) together with rw_astern_event vnext;
- rw_astern_success_cap on: a long astern followed by a success keeps exactly 15 of the event, the rest paid back
  only on the success tick (base A11Family.post_settle, the docking rev_cap_success method); a long astern without a
  success is unchanged; every other row bit for bit; cap off = no switch, bit for bit.

Run: python -B tasks/station_keeping/tests_journal/test_a11_sk_astern_cap.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a11_station_keeping as SK  # noqa: E402   (installs the stubs)

H, A, TM, TASK = SK.H, SK.A, SK.TM, SK.TASK
EVENT = ["--a11-rw-astern-event", "vnext"]
CAP = ["--a11-rw-astern-success-cap", "on"]
BASE = SK.FULL_SK + EVENT
LONG, SPEED = 8.0, 0.3
SUCCESS = ("on_time", "late")


# the abnormal TIER needs one continuous astern run over the vessel's limit; the long-astern EVENT joins runs across
# forward gaps under 1 s (spec 17.1 hysteresis). Station keeping settles a long CONTINUOUS astern as abnormal even after
# an entry, so the success row uses joined short runs (each under the limit): 2 x 2.2 s astern, a 0.4 s forward gap
# (joined 4.8 s > 3 s: the event fires; the CPU fixture's lines are short, T_ext - 80 is about 9 s, so the whole
# astern + approach must enter by then)
CHAIN = [(2.2, -SPEED), (0.4, SPEED), (2.2, -SPEED)]
CONT = 6.0      # one continuous astern run over the BlueBoat limit (the 5 s row of FiveTiers is abnormal)
# a success outranks the abnormal verdict (terminal_tier): 6 s continuous then an entry in time is LATE and capped;
# 8 s continuous then the same approach enters too late on the CPU fixture: the referee says abnormal, cap untouched


def plan_chain(chain=CHAIN):
    """Bow at the spawn heading, moving along it by the (seconds, signed speed) segments, then stopped."""
    total = sum(s for s, _ in chain)

    def f(t, inf):
        c, s = math.cos(inf["yaw"]), math.sin(inf["yaw"])
        pos, left, v = 0.0, min(t, total), 0.0
        for seconds, speed in chain:
            step = min(left, seconds)
            pos += speed * step
            if left < seconds:
                v = speed
                break
            left -= seconds
        if t >= total:
            v = 0.0
        return inf["start"][0] + c * pos, inf["start"][1] + s * pos, inf["yaw"], c * v, s * v
    return f, total


def plan_astern_then_hold(chain=CHAIN, fraction=0.6):
    """The chained astern, then straight into the circle (entry ``fraction`` x (T_std - 80) after it ends) and hold at
    the centre."""
    back, seconds = plan_chain(chain)

    def f(t, inf):
        if t < seconds:
            return back(t, inf)
        x0, y0 = back(seconds, inf)[:2]
        c, r = inf["station"], inf["radius"]
        d0 = math.hypot(c[0] - x0, c[1] - y0)
        ux, uy = (c[0] - x0) / d0, (c[1] - y0) / d0
        a = fraction * (inf["lines"]["standard_time_s"] - 80.0)
        v = (d0 - r) / a
        yaw = math.atan2(uy, ux)
        dist = v * (t - seconds)
        if dist < d0 - r:
            return x0 + ux * dist, y0 + uy * dist, yaw, ux * v, uy * v
        entry = (x0 + ux * (d0 - r), y0 + uy * (d0 - r))
        k = min(1.0, (t - seconds - a) / 1.0)
        return entry[0] + k * (c[0] - entry[0]), entry[1] + k * (c[1] - entry[1]), yaw, 0.0, 0.0
    return f

PLANS = [plan_astern_then_hold(), plan_chain()[0], H.plan_astern(LONG, SPEED), SK.plan_hold(0.6), H.plan_stay(),
         plan_astern_then_hold([(LONG, -SPEED)]), plan_astern_then_hold([(CONT, -SPEED)], fraction=0.2)]
LABELS = ["chained astern 2 x 2.2 s then hold", "chained astern, no arrival", "astern 8 s, no arrival", "hold", "stay",
          "astern 8 s continuous, then into the circle", "astern 6 s continuous, then hold"]


def run(args):
    pipe = H.Pipeline(TASK, "blueboat", args, SK.build(len(PLANS)), PLANS, SK.info)
    try:
        rewards, flags, outcome = pipe.run_first_episodes(max_steps=6000)
        values = [H.discounted(r, pipe.gamma) / pipe.scale() for r in rewards]
        switches = dict(pipe.plan["a11"]["switches"])
        summary = pipe.installed.summary()
    finally:
        pipe.close()
    return [list(map(float, r)) for r in rewards], values, outcome, switches, summary


class SkAsternCap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.none = run(BASE)
        cls.off = run(BASE + ["--a11-rw-astern-success-cap", "off"])
        cls.on = run(BASE + CAP)

    def test_switches(self):
        sw = self.on[3]
        self.assertEqual((sw["rw_astern"], sw["rw_astern_event"], sw["rw_astern_success_cap"]), ("vnext", "vnext", "on"))
        self.assertIn("station_keeping", A.ASTERN_SUCCESS_CAP_TASKS)
        self.assertTrue(self.on[4]["consistent"], self.on[4]["problems"])

    def test_off_is_no_switch_bit_for_bit(self):
        self.assertEqual(self.none[0], self.off[0])
        self.assertEqual(repr(self.none[2]), repr(self.off[2]))

    def test_success_keeps_exactly_15_refunded_on_the_success_tick(self):
        r_on, v_on, o_on = self.on[:3]
        r_off, v_off, o_off = self.off[:3]
        print("\n  SK astern cap: tiers %s" % [o["tier"] for o in o_on])
        for i, label in enumerate(LABELS):
            print("  %-24s %-17s on %9.4f off %9.4f  charged %.3f" % (label, o_on[i]["tier"], v_on[i], v_off[i],
                                                                      o_on[i]["astern_event"]["charged"]))
        ev = o_on[0]["astern_event"]
        self.assertIn(o_on[0]["tier"], SUCCESS)
        self.assertGreater(ev["charged"], TM.ASTERN_SUCCESS_CAP + 0.5)
        self.assertEqual(ev["net_charged"], TM.ASTERN_SUCCESS_CAP)
        self.assertGreater(ev["success_cap_refund_paid"], 0.0)
        self.assertEqual(len(r_on[0]), len(r_off[0]))
        diff = [a - b for a, b in zip(r_on[0], r_off[0])]
        self.assertTrue(all(abs(d) < 1e-6 for d in diff[:-1]), "refund only on the success tick")
        self.assertGreater(diff[-1], 0.0)
        # discounted: the success keeps exactly 15 of the event (raw points; float32 env reward)
        self.assertGreater(v_on[0], v_off[0])
        # never below the same astern without arriving
        self.assertGreater(v_on[0], max(v_on[1], v_on[2]))
        for i in (1, 2, 3, 4):                                   # no success with astern / no astern: bit for bit
            self.assertEqual(r_on[i], r_off[i], LABELS[i])
            self.assertEqual(o_on[i]["tier"], o_off[i]["tier"])
        self.assertNotIn(o_on[1]["tier"], SUCCESS)
        self.assertNotIn("success_cap", o_on[1]["astern_event"])
        self.assertNotIn("success_cap", o_on[2]["astern_event"])
        self.assertNotIn(o_on[2]["tier"], SUCCESS)
        self.assertGreater(o_on[1]["astern_event"]["charged"], TM.ASTERN_SUCCESS_CAP + 0.5)   # the event joined them

    def test_discounted_net_charge_is_15(self):
        """event on vs off (cap on): the success row's discounted difference = the discounted 15 kept, within the
        float32 tolerance: off(event) - on(event+cap) = 15 x gamma^k at the charge ticks <= 15."""
        r_on, v_on, o_on = self.on[:3]
        no_event = run(SK.FULL_SK)
        kept = no_event[1][0] - v_on[0]
        self.assertEqual(o_on[0]["tier"], no_event[2][0]["tier"])
        self.assertGreater(kept, 0.0)
        self.assertLessEqual(kept, TM.ASTERN_SUCCESS_CAP / 1.0 + 2e-3)  # never more than 15 (discounted <= 15)
        self.assertGreater(kept, 0.8 * TM.ASTERN_SUCCESS_CAP)


    def test_abnormal_tier_is_not_affected_by_the_cap(self):
        """总管 12-11: the abnormal tier is the referee's verdict (the same for PPO, PID and MPPI); the cap only touches
        the astern charge of an episode judged a success. 8 s of CONTINUOUS astern, then into the circle: abnormal, and
        cap on = cap off, bit for bit. (6 s continuous then an entry in time: the referee says late - a success outranks
        the abnormal verdict - and the cap applies like any success.)"""
        r_on, v_on, o_on = self.on[:3]
        r_off, v_off, o_off = self.off[:3]
        self.assertEqual(o_on[5]["tier"], "abnormal_timeout", o_on[5])
        self.assertEqual(o_off[5]["tier"], "abnormal_timeout")
        self.assertEqual(r_on[5], r_off[5])
        self.assertNotIn("success_cap", o_on[5]["astern_event"])
        self.assertIn(o_on[6]["tier"], SUCCESS)
        self.assertEqual(o_on[6]["astern_event"]["net_charged"], TM.ASTERN_SUCCESS_CAP)


class EvalAccepts(unittest.TestCase):
    def test_sk_run_with_the_cap_is_accepted(self):
        import json
        import tempfile
        import a11_eval_policy_io as M
        plan = H.preflight(TASK, "blueboat", BASE + CAP)
        self.assertEqual(plan["a11"]["switches"]["rw_astern_success_cap"], "on")
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "preflight.json").write_text(json.dumps(plan, default=str), encoding="utf-8")
            run_ = M.read_training_run(tmp)
            io = M.policy_io("on", 10, obs_sk_timer="on", task="journal:station_keeping")
            io["obs_dim"] = run_["io"].get("obs_dim")
            self.assertEqual(M.run_problems(io, run_), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
