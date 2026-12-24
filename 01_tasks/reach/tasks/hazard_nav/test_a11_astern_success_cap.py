"""史进 12-11, two astern changes, CPU tests on the REAL HazardNavEnv (CPU stub) through the REAL preflight and trainer
pieces (tasks/hazard_nav/test_a11_vnext_stage1 Pipeline; scripted motion = plumbing, not physics). Every return is
recomputed FROM THE REWARDS THE SKRL-LIKE RECORDER RECEIVES (what PPO is fed).

(A) rw_astern vnext (run-spec change, no code change): the old reverse-throttle tax 0.05 x dt x relu(-a0)^2 is taken
    out and the spec-5.3 astern-distance term (cap 2, only after 0.5 hull lengths astern) is the ONLY addition.
(B) rw_astern_success_cap on (needs rw_astern_event vnext; new-arrival tasks only): a SUCCESS keeps at most 15 of the
    long-astern event charges, the part above 15 is paid back on the success tick (discount-compensated, docking 42r1
    rev_cap_success method), exactly once. Off (the default) = the run before, bit for bit.

Run: python -B tasks/hazard_nav/test_a11_astern_success_cap.py   (CPU, 1 thread)
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import random
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import test_a11_vnext_stage1 as ST1  # noqa: E402   (installs the stubs, loads the family)
import test_a11_astern_event as EV  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
S, A = ST1.S, ST1.A
TM = importlib.import_module(S.ROOT + "._shared.ppo_vnext_a11_terms")
FAMILY = importlib.import_module(S.ROOT + "._shared.a11_family")
assert EV.FULL[-len(EV.EVENT):] == EV.EVENT
FULL_NOEV = EV.FULL[:-len(EV.EVENT)]                   # the same run without the event
CAP = ["--a11-rw-astern-success-cap", "on"]
TOL = 2e-4      # raw points: the env reward is float32

LONG = 7.0      # s astern at 0.3 m/s: the event's 15 at 3 s, then 4 s of 0.3 per 1 % of T_direct -> above 15
# 总管 12-11 check: runs each under 3 s, forward gaps under 1 s: the EVENT joins them (spec 17.1 hysteresis,
# ppo_vnext_a11_terms.AsternEvent.step), the abnormal TIER does not (continuous run only: a11_hazard_nav.astern_step,
# a11_family.astern_step), so without an arrival the tier is the safe failure and the event is paid back
CHAIN = [(2.5, -0.3), (0.5, 0.3), (2.5, -0.3), (0.5, 0.3), (2.5, -0.3), (0.5, 0.3), (2.5, -0.3)]   # joined 11.5 s
PLANS = [EV.astern_then_go(LONG, 0.3, 1.3), ST1.plan_astern(LONG, 0.3), EV.astern_then_go(3.5, 0.3, 0.9),
         ST1.plan_stay(), ST1.plan_go(1.3), EV.plan_segments(CHAIN, then_go=1.3), EV.plan_segments(CHAIN)]
LABELS = ["late + astern 7 s", "astern 7 s, no arrival", "on_time + astern 3.5 s", "safe (stay)", "late",
          "late + chained astern 4 x 2.5 s (gaps 0.5 s)", "chained astern, no arrival"]
TIERS = ["late", "abnormal_timeout", "on_time", "safe_failure", "late", "late", "safe_failure"]


def run(args, plans=PLANS, actions=None, task="reach"):
    """(raw fed rewards per row, discounted returns / scale, plain sums / scale, outcomes)."""
    pipe = ST1.Pipeline(task, list(plans), args)
    try:
        if actions is None:
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=60000)
        else:
            rewards, flags, outcome = run_with_actions(pipe, actions)
        values = [A.discounted_return(r, pipe.gamma) / pipe.scale() for r in rewards]
        plain = [sum(float(v) for v in r) / pipe.scale() for r in rewards]
        return rewards, values, plain, outcome
    finally:
        pipe.close()


def run_with_actions(pipe, actions, max_steps=60000):
    """Pipeline.run_first_episodes with a fixed action per row (the old reverse tax reads env.actions[:, 0])."""
    env = pipe.env
    env.reset()
    n = env.num_envs
    rewards, flags, outcome = [[] for _ in range(n)], [None] * n, [None] * n
    act = torch.as_tensor(actions, dtype=torch.float32).reshape(n, 2)
    for _ in range(max_steps):
        out = pipe.wrapped.step(act)
        pipe.agent.record_transition(states=None, actions=act, rewards=out[1], next_states=None,
                                     terminated=out[2], truncated=out[3], infos=None, timestep=0, timesteps=1)
        fed, term, trunc = pipe.agent.fed[-1]
        for i in range(n):
            if flags[i] is not None:
                continue
            rewards[i].append(float(fed.reshape(-1)[i]))
            if bool(term.reshape(-1)[i]) or bool(trunc.reshape(-1)[i]):
                flags[i] = True
                outcome[i] = dict(env._a11.last_outcome[i])
        if all(f is not None for f in flags):
            break
    pipe.monitor.close()
    return rewards, flags, outcome


# ------------------------------------------------------------------ (B) formula layer
class Formula(unittest.TestCase):
    def test_tail_refund_cancels_the_discounted_charges_above_15_once(self):
        rng = random.Random(11)
        for gamma in (1.0, 0.99998, 0.9993):
            n, ticks = 6, 3000
            ev = TM.AsternEvent(n)
            kept = torch.zeros(n, dtype=torch.float64)          # discounted charges minus the discounted refund
            cum = torch.zeros(n, dtype=torch.float64)
            want = torch.zeros(n, dtype=torch.float64)          # discounted charges counted only up to 15
            ends = [rng.randrange(500, ticks) for _ in range(n)]
            for k in range(ticks):
                c = torch.tensor([rng.random() * 2.0 if rng.random() < 0.02 and k <= ends[i] else 0.0
                                  for i in range(n)], dtype=torch.float64)
                ev.total = ev.total + c                         # as step() does before carry()
                ev.carry(c, gamma)
                below = torch.minimum(cum + c, torch.full_like(c, 15.0)) - torch.minimum(cum, torch.full_like(c, 15.0))
                want += below * gamma ** k
                cum += c
                kept += c * gamma ** k
                rows = [i for i in range(n) if ends[i] == k]
                pay = ev.success_refund(rows)
                kept -= pay * gamma ** k
                again = ev.success_refund(rows)                 # a second call pays nothing
                self.assertEqual(float(again.abs().sum()), 0.0)
            for i in range(n):
                self.assertAlmostEqual(float(kept[i]), float(want[i]), places=9)
                self.assertTrue(bool(ev.success_refunded[i]))
        ev.reset(torch.tensor([0]))
        self.assertEqual((float(ev.tail_owed[0]), bool(ev.success_refunded[0]), float(ev.success_refund_paid[0])),
                         (0.0, False, 0.0))

    def test_switch_table_and_refusals(self):
        self.assertEqual(A.SWITCHES["rw_astern_success_cap"], ("off", "on"))
        self.assertEqual(TM.ASTERN_SUCCESS_CAP, 15.0)
        sw = {name: values[0] for name, values in A.SWITCHES.items()}
        sw.update(rw_terminal="tiers5", rw_astern_success_cap="on")
        self.assertTrue(any("rw_astern_event vnext" in p for p in A.combination_problems(sw)))
        sw["rw_astern_event"] = "vnext"
        self.assertEqual(A.combination_problems(sw), [])
        self.assertEqual(A.family_problems("hazard_nav", "reach", sw), [])
        self.assertTrue(A.family_problems("hazard_nav", "forced_crossing", sw))          # old arrival rule
        # reach line (RUN20261211-25 port of beb8c3f): the cap is defined for reach only (ASTERN_SUCCESS_CAP_TASKS =
        # ARRIVE_TASKS); the family carriers that beb8c3f's line opens (rw_route new arrival) are refused here
        self.assertEqual(A.ASTERN_SUCCESS_CAP_TASKS, ("reach",))
        for carrier, task in (("hazard_nav", "scatter"), ("path_hazard", "path_hazard"),
                              ("station_keeping", "station_keeping"), ("harbor_mission", "harbour_mission")):
            self.assertTrue(A.family_problems(carrier, task, sw), task)
        self.assertTrue(A.family_problems("docking", "docking", sw))                     # docking: its own cap
        sw["rw_terminal"] = "old"
        self.assertTrue(any("rw_astern_success_cap" in p for p in A.combination_problems(sw)))


# ------------------------------------------------------------------ (B) the REAL env, 10 Hz, every new term
class SuccessCap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cap = run(EV.FULL + CAP)
        cls.event = run(EV.FULL)
        cls.noev = run(FULL_NOEV)
        cls.off = run(EV.FULL + ["--a11-rw-astern-success-cap", "off"])

    def test_tiers(self):
        for row, tier in enumerate(TIERS):
            for name, res in (("cap", self.cap), ("event", self.event), ("noev", self.noev)):
                self.assertEqual(res[3][row]["tier"], tier, (name, LABELS[row]))

    def test_late_arrival_with_long_astern_beats_the_same_astern_without_arrival(self):
        v_cap, v_ev, v_no = self.cap[1], self.event[1], self.noev[1]
        rec = self.cap[3][0]["astern_event"]
        self.assertGreater(rec["charged"], 15.0 + 1e-3, rec)                 # the cap really bit
        self.assertGreater(rec["success_cap_refund_paid"], 0.0)
        self.assertEqual(rec["net_charged"], 15.0)
        self.assertGreater(v_cap[0], v_cap[1])                               # arrival above no arrival
        self.assertGreater(v_cap[0], v_ev[0] + 1e-3)                         # the refund is in the PPO feed
        gap = v_no[0] - v_cap[0]                                             # what the event still costs: <= 15
        self.assertLessEqual(gap, 15.0 + TOL)
        self.assertGreater(gap, 14.0)
        self.assertGreater(v_no[0] - v_ev[0], 15.0 + 1e-3)                    # without the cap it cost more
        print("\n  rw_astern_success_cap (reach BlueBoat, 10 Hz, from the PPO feed): late+astern 7 s cap %.4f / event "
              "%.4f / no event %.4f; astern 7 s no arrival cap %.4f; charged %.4f, paid back %.4f"
              % (v_cap[0], v_ev[0], v_no[0], v_cap[1], rec["charged"], rec["success_cap_refund_paid"]))

    def test_refund_once_on_the_success_tick(self):
        for row in (0, 2, 5):                                                # 3.5 s: 15 at 3 s + 0.5 s of rate > 15
            self.assertGreater(self.cap[3][row]["astern_event"]["charged"], 15.0, LABELS[row])
            r_cap, r_ev = self.cap[0][row], self.event[0][row]
            self.assertEqual(len(r_cap), len(r_ev))
            diff = [i for i, (a, b) in enumerate(zip(r_cap, r_ev)) if a != b]
            self.assertEqual(diff, [len(r_cap) - 1], LABELS[row])           # only the success (last) step differs

    def test_chained_short_runs_join_the_event_but_not_the_tier(self):
        chain, alone = self.cap[3][5]["astern_event"], self.cap[3][6]["astern_event"]
        for rec in (chain, alone):
            self.assertTrue(rec["fired"], rec)                               # joined run > 3 s: the event fires
            self.assertGreater(rec["longest_joined_run_s"], 11.0)           # 4 x 2.5 + 3 x 0.5 s
        self.assertLess(self.cap[3][6]["longest_astern_s"], 3.0)            # every continuous run < 3 s
        self.assertEqual(self.cap[3][6]["tier"], "safe_failure")             # not abnormal
        self.assertTrue(alone["refunded"])                                   # failure tier: paid back in full
        self.assertLess(abs(self.cap[1][6] - self.noev[1][6]), TOL)
        self.assertGreater(chain["charged"], 15.0 + 1e-3, chain)             # success: the cap bites on the chain too
        self.assertEqual(chain["net_charged"], 15.0)
        self.assertGreater(chain["success_cap_refund_paid"], 0.0)
        self.assertLessEqual(self.noev[1][5] - self.cap[1][5], 15.0 + TOL)
        self.assertGreater(self.cap[1][5], self.cap[1][6])                   # the arrival scores above no arrival
        print("\n  chained astern: late arrival cap %.4f / event %.4f / no event %.4f; no arrival cap %.4f (tier %s)"
              % (self.cap[1][5], self.event[1][5], self.noev[1][5], self.cap[1][6], self.cap[3][6]["tier"]))

    def test_other_rows_unchanged_bit_for_bit(self):
        for row in (1, 3, 4, 6):                                             # failure tiers / no astern
            self.assertEqual(self.cap[0][row], self.event[0][row], LABELS[row])
        self.assertNotIn("success_cap", self.event[3][0]["astern_event"])

    def test_switch_off_is_bit_identical(self):
        for row in range(len(PLANS)):
            self.assertEqual(self.off[0][row], self.event[0][row], LABELS[row])
            a, b = self.off[3][row], self.event[3][row]
            self.assertEqual(sorted(a), sorted(b), LABELS[row])
            self.assertEqual({k: repr(a[k]) for k in a if repr(a[k]) != repr(b[k])}, {}, LABELS[row])


# ------------------------------------------------------------------ reach line: the cap with the smooth arrival (RUN20261211-25)
def _no_clawback(args):
    out = list(args)
    k = out.index("--a11-rw-progress-clawback")
    out[k + 1] = "off"                                                   # the -25 recipe: clawback off
    return out


SMOOTH_ARGS = _no_clawback(EV.FULL) + ["--a11-rw-arrive", "smooth"]
SMOOTH_NOEV = _no_clawback(FULL_NOEV) + ["--a11-rw-arrive", "smooth"]


def astern_then_arrive_at(seconds, speed, line_key, share):
    """EV.astern_then_go, but the arrival is placed at share x lines[line_key] (e.g. 0.98 x the v1 extreme)."""
    def f(t, sc, lines):
        if t < seconds:
            return EV._pose(sc, -speed * t, -speed)
        r, start = -speed * seconds, seconds
        s, g, d, u = ST1._axes(sc)
        arrive = share * lines[line_key]
        target = d - 0.5 * float(sc.goal_radius_m)
        v = (target - r) / max(arrive - start, 1.0e-6)
        x = min(r + v * (t - start), d)
        return EV._pose(sc, x, v if x < d else 0.0)
    return f


# row 0: astern 7 s, then late arrival at 1.3 x T_std; row 1: the same astern, no arrival; row 2: astern 7 s, then an
# arrival at 0.98 x the v1 extreme = after the v2 extreme, where the smooth arrival value is at its floor 10
SMOOTH_PLANS = [EV.astern_then_go(LONG, 0.3, 1.3), ST1.plan_astern(LONG, 0.3),
                astern_then_arrive_at(LONG, 0.3, "extreme_time_s", 0.98)]
SMOOTH_LABELS = ["late (1.3 T_std) + astern 7 s", "astern 7 s, no arrival", "after v2 (0.98 v1) + astern 7 s"]


def _arrive_check(case, out):
    """The arrival record of a success row is the smooth arrive_value of its own time; returns (t, band, value)."""
    line, t = out["arrive"], out["time_to_success_s"]
    want = A.arrive_value(t, line["direct_s"], line["standard_s"], line["extreme_v2_s"], ST1.DT,
                          extreme_s=line["extreme_s"], smooth=True)
    case.assertAlmostEqual(out["value"], want, places=9)
    case.assertEqual(line["band"], "after_v2" if t > line["extreme_v2_s"] else
                     ("standard_v2" if t > line["standard_s"] else ("direct_standard" if t > line["direct_s"]
                                                                     else "le_direct")))
    return t, line["band"], out["value"]


class ReachSmoothCap(unittest.TestCase):
    """总管 12-11 (RUN20261211-25): reach with rw_arrive smooth AND rw_astern_success_cap on: a long astern (7 s) then a
    late arrival keeps exactly 15 of the event charges (net_charged 15, the rest paid back on the success tick only),
    and it still scores above the same astern without an arrival. Review 2026-12-11T21:36:49Z: the band of the 1.3 T_std
    arrival is asserted; a row after the v2 extreme (value floor 10): uncapped 10 - 30 = -20 is below the safe failure
    -15, capped 10 - 15 = -5 is above it; the cap off (and absent) = the event-only run, bit for bit."""

    @classmethod
    def setUpClass(cls):
        cls.cap = run(SMOOTH_ARGS + CAP, SMOOTH_PLANS)
        cls.event = run(SMOOTH_ARGS, SMOOTH_PLANS)
        cls.noev = run(SMOOTH_NOEV, SMOOTH_PLANS)
        cls.off = run(SMOOTH_ARGS + ["--a11-rw-astern-success-cap", "off"], SMOOTH_PLANS)

    def test_late_arrival_band(self):
        t, band, value = _arrive_check(self, self.cap[3][0])
        line = self.cap[3][0]["arrive"]
        print("\n  reach smooth row 0 (1.3 T_std after 7 s astern): t %.2f s, standard %.2f, v2 extreme %.2f, v1 %.2f -> "
              "band %s, value %.3f" % (t, line["standard_s"], line["extreme_v2_s"], line["extreme_s"], band, value))
        # measured 12-11 (BlueBoat reach, harness scenario): t 12.77 s > v2 extreme 10.70 s -> after_v2, on the smooth
        # slope (25.29), not yet at the floor 10 (reached at v2 + (v1 - v2) / 2 = 14.04 s)
        self.assertEqual(band, "after_v2")
        self.assertTrue(A.ARRIVE_AFTER_V2 < value < 50.0, value)
        self.assertEqual(self.cap[3][0]["arrive"]["band"], self.event[3][0]["arrive"]["band"])   # the cap moves no band

    def test_after_v2_floor_minus_20_becomes_minus_5(self):
        out = self.cap[3][2]
        self.assertEqual(out["tier"], "late")
        t, band, value = _arrive_check(self, out)
        self.assertEqual(band, "after_v2")
        self.assertEqual(value, A.ARRIVE_AFTER_V2)                           # the floor 10
        self.assertEqual(value, 10.0)
        rec, rec_ev = out["astern_event"], self.event[3][2]["astern_event"]
        self.assertEqual(rec_ev["charged"], TM.ASTERN_EVENT_CAP)            # 7 s astern: the event is at its cap 30
        self.assertEqual(rec_ev["net_charged"], 30.0)
        self.assertEqual(rec["net_charged"], 15.0)
        safe = A.ARRIVE_SAFE_FAILURE
        self.assertEqual(safe, -15.0)
        self.assertLess(value - rec_ev["net_charged"], safe)                # uncapped: 10 - 30 = -20 < -15
        self.assertGreater(value - rec["net_charged"], safe)                # capped:   10 - 15 = -5  > -15
        self.assertEqual((value - rec_ev["net_charged"], value - rec["net_charged"]), (-20.0, -5.0))
        r_cap, r_ev = self.cap[0][2], self.event[0][2]
        self.assertEqual([i for i, (a, b) in enumerate(zip(r_cap, r_ev)) if a != b], [len(r_cap) - 1])
        gap = self.cap[1][2] - self.event[1][2]                              # the payback in the discounted return
        self.assertGreater(gap, 14.0)
        self.assertLessEqual(gap, 15.0 + TOL)
        self.assertGreater(self.cap[1][2], self.cap[1][1])                  # still above the same astern, no arrival
        print("\n  reach smooth row 2 (after v2, floor): t %.2f s, value %.1f, event %.1f -> kept %.1f; uncapped %.1f / "
              "capped %.1f vs safe failure %.1f; return cap %.4f / event %.4f / astern no arrival %.4f"
              % (t, value, rec_ev["charged"], rec["net_charged"], value - rec_ev["net_charged"],
                 value - rec["net_charged"], safe, self.cap[1][2], self.event[1][2], self.cap[1][1]))

    def test_cap_off_is_the_event_run_bit_for_bit(self):
        for row in range(len(SMOOTH_PLANS)):
            self.assertEqual(self.off[0][row], self.event[0][row], SMOOTH_LABELS[row])
            a, b = self.off[3][row], self.event[3][row]
            self.assertEqual({k: repr(a[k]) for k in set(a) | set(b) if repr(a.get(k)) != repr(b.get(k))}, {},
                             SMOOTH_LABELS[row])
            self.assertNotIn("success_cap", a.get("astern_event", {}))

    def test_long_astern_then_late_arrival_keeps_exactly_15(self):
        self.assertEqual(self.cap[3][0]["tier"], "late")
        self.assertEqual(self.cap[3][1]["tier"], "abnormal_timeout")
        rec = self.cap[3][0]["astern_event"]
        self.assertGreater(rec["charged"], 15.0 + 1e-3, rec)                 # the event charged more than 15
        self.assertEqual(rec["net_charged"], 15.0, rec)                      # exactly 15 kept
        self.assertEqual(rec["success_cap"], 15.0)
        self.assertGreater(rec["success_cap_refund_paid"], 0.0)
        r_cap, r_ev = self.cap[0][0], self.event[0][0]
        self.assertEqual(len(r_cap), len(r_ev))
        self.assertEqual([i for i, (a, b) in enumerate(zip(r_cap, r_ev)) if a != b], [len(r_cap) - 1])   # success tick only
        self.assertEqual(self.cap[0][1], self.event[0][1])                   # no arrival: unchanged bit for bit
        v_cap, v_no = self.cap[1], self.noev[1]
        self.assertGreater(v_cap[0], v_cap[1])                               # arrival above the same astern, no arrival
        gap = v_no[0] - v_cap[0]                                             # discounted cost of the kept 15
        self.assertLessEqual(gap, 15.0 + TOL)
        self.assertGreater(gap, 14.0)
        print("\n  reach smooth + cap: late+astern 7 s %.4f, astern 7 s no arrival %.4f, no event %.4f; charged %.4f, "
              "net %.1f, paid back %.4f" % (v_cap[0], v_cap[1], v_no[0], rec["charged"], rec["net_charged"],
                                            rec["success_cap_refund_paid"]))


# ------------------------------------------------------------------ (A) rw_astern vnext
class AsternVnext(unittest.TestCase):
    """Two runs that differ ONLY in rw_astern (old / vnext); every other term as the run specs (event on, cap off).
    Row 0 drives astern 7 s with throttle -0.5 (the old tax is non-zero), row 1 goes forward with throttle +0.5."""

    @classmethod
    def setUpClass(cls):
        terms = list(EV.NEW_TERMS)
        k = terms.index("--a11-rw-astern")
        old = terms[:k] + terms[k + 2:]
        base = EV.FULL[:EV.FULL.index("--a11-rw-progress-amp")]
        plans = [ST1.plan_astern(LONG, 0.3), ST1.plan_go(1.3)]
        actions = [[-0.5, 0.0], [0.5, 0.0]]
        cls.vnext = run(base + terms + EV.EVENT, plans, actions)
        cls.old = run(base + old + EV.EVENT, plans, actions)

    def test_only_the_tax_out_and_the_capped_distance_term_in(self):
        for row in (0, 1):
            t_new = self.vnext[3][row]["stage3_terms_raw"]
            t_old = self.old[3][row]["stage3_terms_raw"]
            tax = -(t_new["old_removed"] - t_old["old_removed"])             # the old reverse tax taken out (> 0)
            charge = t_new["astern"]                                         # the spec-5.3 term
            self.assertEqual(t_old["astern"], 0.0)
            self.assertLessEqual(charge, 2.0 + 1e-9)                         # cap 2
            for name in ("progress", "time", "obstacle", "circle", "astern_event"):
                self.assertEqual(t_new[name], t_old[name], name)             # nothing else moved
            # plain (undiscounted) return difference = + tax - charge
            self.assertAlmostEqual(self.vnext[2][row] - self.old[2][row], tax - charge, delta=TOL * len(self.vnext[0][row]))
            if row == 0:
                ticks = len(self.vnext[0][row])
                self.assertGreater(tax, 0.0)
                self.assertGreater(charge, 0.0)                              # 2.1 m astern > 0.5 L
                print("\n  rw_astern vnext vs old (astern 7 s at throttle -0.5): old tax taken out %.5f, cap-2 term "
                      "%.5f, return diff %.5f (%d ticks)" % (tax, charge, self.vnext[2][0] - self.old[2][0], ticks))
            else:
                self.assertEqual(tax, 0.0)                                   # forward throttle: no tax
                self.assertEqual(charge, 0.0)                                # never astern: no term
                self.assertEqual(self.vnext[0][1], self.old[0][1])           # bit for bit

    def test_distance_term_waits_for_half_a_hull_length(self):
        L, f64 = 1.0, dict(dtype=torch.float64)
        u = torch.tensor([-0.3], **f64)
        d, h = TM.astern_step(torch.tensor([0.0], **f64), u, u, 2.0, L, 1.0)
        self.assertEqual(float(h), 0.0)                                      # 0.24 m < 0.5 L
        d, h = TM.astern_step(d, u, u, 2.0, L, 1.0)
        self.assertEqual(float(h), 0.0)                                      # 0.48 m
        d, h = TM.astern_step(d, u, u, 2.0, L, 1.0)
        self.assertAlmostEqual(float(h), (0.3 - 0.06) / 2.0, places=12)      # past 0.5 L: rate / U
        self.assertEqual(TM.CAPS["astern"], 2.0)


# ------------------------------------------------------------------ evaluation accepts a run trained with the cap on
class EvalAccepts(unittest.TestCase):
    """总管 12-11: a run trained with rw_astern_success_cap on (and rw_astern_event vnext) is ACCEPTED by the selection /
    exam evaluation, which grades with both off; the switch is training-only, never compared as an eval mismatch."""

    def test_training_run_with_the_cap_is_accepted_and_graded_off(self):
        import json
        import tempfile
        import types
        import a11_eval_policy_io as M
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["rw_astern_success_cap"], "off")
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["rw_astern_event"], "off")
        self.assertNotIn("rw_astern_success_cap", M.RUN_IO_KEYS)              # never an IO mismatch
        pipe = ST1.Pipeline("reach", [ST1.plan_stay()], EV.FULL + CAP)       # the REAL preflight of such a run
        try:
            plan = pipe.plan
        finally:
            pipe.close()
        self.assertEqual(plan["a11"]["switches"]["rw_astern_success_cap"], "on")
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "preflight.json").write_text(json.dumps(plan, default=str), encoding="utf-8")
            run = M.read_training_run(tmp)                                   # no record yet: preflight only
            task = plan["a11"].get("task")
            io = M.policy_io("on", 10, task=task if M.task_key(task) is not None else None)   # the eval's own flags
            io["obs_dim"] = run["io"]["obs_dim"]
            self.assertEqual(M.run_problems(io, run), [])
            cfg = types.SimpleNamespace()                                    # the evaluation's env cfg: switch absent
            M.configure_cfg(cfg, io)
            self.assertEqual(getattr(cfg, "rw_astern_success_cap", "off"), "off")
            bad = types.SimpleNamespace(rw_astern_success_cap="on")          # an eval env that would run it: refused
            with self.assertRaises(M.A11EvalError):
                M.configure_cfg(bad, io)

    def test_version_guard_wants_the_training_only_switches_off(self):
        """Installed (the eval-side guard): seen = the env's A11 switches incl. every training-only one it carries; want =
        their TRAINING_ONLY_SWITCHES values. An eval env with the cap off matches; on would be refused there."""
        import a11_eval_policy_io as M
        src = Path(M.__file__).read_text(encoding="utf-8")
        self.assertIn("k for k in TRAINING_ONLY_SWITCHES if k in self.state.switches", src)
        sw = {name: values[0] for name, values in A.SWITCHES.items()}
        keys = tuple(k for k in M.TRAINING_ONLY_SWITCHES if k in sw and k != "rw_terminal")
        self.assertIn("rw_astern_success_cap", keys)
        self.assertEqual({k: sw[k] for k in keys}, {k: M.TRAINING_ONLY_SWITCHES[k] for k in keys})
        sw["rw_astern_success_cap"] = "on"
        self.assertNotEqual({k: sw[k] for k in keys}, {k: M.TRAINING_ONLY_SWITCHES[k] for k in keys})


if __name__ == "__main__":
    unittest.main(verbosity=2)
