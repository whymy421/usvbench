"""Dock reward v2c (总管 12-15, after the 43V2B early stop; option B): CPU tests of the BEHIND-SCHEDULE charge
(dock_r1_params lag_rate / lag_allow_m / lag_cap; a11_dock_r1.lag_step; a11_docking.stage3_delta) and of the
A11-START-OUTCOMES progress record the 43 auto-stop v3 reads (entered + route share by 18 s).
  * reference progress = min(own route, pace t), pace = the FORMAL full-start route / T_std (every start kind);
  * a billed tick (not a referee hold-conjunction tick) more than lag_allow_m (x scale) behind pays lag_rate x dt;
    the episode's sum is capped at lag_cap; lag_rate 0 = v2b bit for bit.
Hand values (10 Hz ticks, formal median route 19.2 m, T_std 14.82 s, 丙 T_ext 18.087 s -> the training end tick 181):
  * still at the formal start: behind = 1.29555 t > 4 from tick 31 (3.1 s) -> 151 ticks -> 15.1 -> cap 15.0;
  * creeping at 0.23 m/s (43V2B agent_8640): (1.29555 - 0.23) t > 4 from tick 38 -> 144 ticks -> 14.4;
  * still at a near-door start 2 m out (own route 9 m, the same formal pace): from tick 31 -> cap 15.0.
These are the ledger v2c-B rows (ledger_v2c.py, option B): formal still -2 - 10 - 15 = -27.0, near still -27.0.
Scripted episodes on the stub harness of test_dock_r1_20261203.py (plumbing, not physics).
Run: python -B tasks/docking/tests_journal/test_dock_v2c_lag_20261215.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import types
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_dock_r4_20261205 as R4  # noqa: E402  (installs the stubs)
import test_dock_v2b_bing_20261215 as V2BT  # noqa: E402
import torch  # noqa: E402

T = R4.T
R1, AD, A = T.R1, T.AD, T.A
V2B = V2BT.V2B
V2C = dict(V2B, lag_rate=1.0, lag_allow_m=4.0, lag_cap=15.0)       # 总管 12-15 option B

L_FORMAL, T_STD, T_EXT, DT = 19.2, 14.82, 18.087, 0.1
END_TICK = int(math.ceil(T_EXT / DT - 1e-9))                            # 181


def episode_lag(route, full, v, start_progress=0.0, navigating=True, ticks=END_TICK, dt=DT, rate=1.0, allow=4.0,
                cap=15.0):
    """Sum of lag_step over ticks 1..ticks of a boat moving at v m/s along its route (pure function only)."""
    paid = torch.zeros(1, dtype=torch.float64)
    for k in range(1, ticks + 1):
        prog = torch.tensor([min(route, start_progress + v * k * dt)], dtype=torch.float64)
        paid = paid + R1.lag_step(prog, [route], [full], [T_STD], k * dt, torch.tensor([navigating]), paid, rate,
                                  allow, cap, dt)
    return float(paid[0])


class LagHand(unittest.TestCase):
    def test_single_ticks(self):
        f = lambda prog, route, t, nav=True, paid=0.0: float(R1.lag_step(  # noqa: E731
            torch.tensor([prog], dtype=torch.float64), [route], [L_FORMAL], [T_STD], t, torch.tensor([nav]),
            torch.tensor([paid], dtype=torch.float64), 1.0, 4.0, 15.0, DT)[0])
        pace = L_FORMAL / T_STD                                          # 1.29555 m/s
        self.assertAlmostEqual(pace, 1.2955465587, places=9)
        self.assertEqual(f(0.0, L_FORMAL, 3.0), 0.0)                    # ref 3.887 m: inside the 4 m allowance
        self.assertAlmostEqual(f(0.0, L_FORMAL, 3.1), 0.1, places=12)   # ref 4.016 m > 4: one tick = 1.0 x 0.1
        self.assertEqual(f(0.0, L_FORMAL, 3.1, nav=False), 0.0)         # hold (dwell) tick: never charged
        self.assertAlmostEqual(f(0.0, L_FORMAL, 10.0, paid=14.95), 0.05, places=12)   # the cap
        self.assertEqual(f(0.0, L_FORMAL, 10.0, paid=15.0), 0.0)
        self.assertEqual(f(L_FORMAL, L_FORMAL, 17.0), 0.0)              # arrived: never behind
        self.assertEqual(f(15.2, L_FORMAL, 17.0), 0.0)                  # ref = 19.2 (saturated), behind 4.0: not > 4
        self.assertAlmostEqual(f(15.1, L_FORMAL, 17.0), 0.1, places=12)
        # near-door: own route 9 m, the FORMAL pace
        self.assertAlmostEqual(f(0.0, 9.0, 3.1), 0.1, places=12)        # ref min(9, 4.016)
        self.assertEqual(f(0.0, 9.0, 3.0), 0.0)
        self.assertAlmostEqual(f(4.9, 9.0, 10.0), 0.1, places=12)       # ref = 9 (own route), behind 4.1
        self.assertEqual(f(5.1, 9.0, 10.0), 0.0)

    def test_episode_sums(self):
        self.assertEqual(END_TICK, 181)
        self.assertAlmostEqual(episode_lag(L_FORMAL, L_FORMAL, 0.0), 15.0, places=9)        # 151 ticks, capped
        self.assertAlmostEqual(episode_lag(L_FORMAL, L_FORMAL, 0.0, cap=99.0), 15.1, places=9)
        self.assertAlmostEqual(episode_lag(L_FORMAL, L_FORMAL, 0.23), 14.4, places=9)       # 144 ticks
        self.assertAlmostEqual(episode_lag(9.0, L_FORMAL, 0.0), 15.0, places=9)             # near 2 m out
        self.assertAlmostEqual(episode_lag(L_FORMAL, L_FORMAL, 0.0, navigating=False), 0.0)  # dwell never pays
        # on the on-time pace (or faster) the boat is never charged
        self.assertEqual(episode_lag(L_FORMAL, L_FORMAL, L_FORMAL / T_STD), 0.0)
        self.assertEqual(episode_lag(L_FORMAL, L_FORMAL, 2.0), 0.0)
        # ledger v2c-B rows (formal still / creep 0.23 / near still): -2 time - 10 timeout - lag (F unchanged)
        self.assertAlmostEqual(-2.0 - 10.0 - episode_lag(L_FORMAL, L_FORMAL, 0.0), -27.0, places=9)
        self.assertAlmostEqual(-2.0 - 10.0 - episode_lag(9.0, L_FORMAL, 0.0), -27.0, places=9)

    def test_params(self):
        p = R1.check_params(V2B)
        self.assertEqual((p["lag_rate"], p["lag_allow_m"], p["lag_cap"]), (0.0, 4.0, 15.0))   # default off
        q = R1.check_params(V2C)
        self.assertEqual((q["lag_rate"], q["lag_allow_m"], q["lag_cap"]), (1.0, 4.0, 15.0))
        for bad in (dict(V2C, lag_rate=-1.0), dict(V2C, lag_cap=-1.0), dict(V2C, lag_allow_m=-0.5)):
            with self.assertRaises(R1.R1Error):
                R1.check_params(bad)
        s = "crash=-25,timeout=-10,lag_rate=1.0,lag_allow_m=4,lag_cap=15"
        self.assertEqual(R1.check_params(s)["lag_rate"], 1.0)


def mix_env(params, plans, n=None):
    import test_dock_v2_20261213 as V2T
    attrs = dict(V2T.FORMAL, dock_r1_params=params, kext_table="bing", obs_clock="on")
    env = V2T.start_mix_env("f70n30", attrs, len(plans) if n is None else n)
    T.H.Script(env, plans, T.TD.info)
    R4.with_yaw_rate(env)
    env.reset()
    return env


def run_first(env, seconds=40.0):
    a = env._a11
    n = env.num_envs
    first = [None] * n
    for _ in range(int(seconds / a.control_dt)):
        _, _, te, tr, _ = env.step(torch.zeros(n, 2))
        for i in (te | tr).reshape(-1).nonzero().flatten().tolist():
            if first[i] is None:
                first[i] = dict(a.last_outcome[i] or {})
        if all(x is not None for x in first):
            break
    return first


class LagEnv(unittest.TestCase):
    """The charge on scripted episodes (stub env) = the pure function on the env's own lines and routes."""

    def expected_still(self, a, i, arc0):
        dt = float(a.control_dt)
        ticks = int(round(float(a.deadline[i]) / dt))
        pace = float(a.lag_full_total[i]) / float(a.standard[i])
        route = float(a.route_total[i])
        n = sum(1 for k in range(1, ticks + 1) if min(route, pace * k * dt) - arc0 > 4.0 * a.scale)
        return min(15.0, 1.0 * dt * n)

    def test_still_formal_and_near(self):
        n = 12
        env = mix_env(V2C, [T.H.plan_stay()] * n)
        a = env._a11
        self.assertTrue(a.lag_on())
        kinds = list(a.row_kind)
        arc0 = a.progress_now()["progressed_m"].tolist()                 # a still boat keeps its start progress
        want = [self.expected_still(a, i, arc0[i]) for i in range(n)]
        full = a.lag_full_total.tolist()
        route = a.route_total.tolist()
        first = run_first(env)
        seen = {AD.KIND_FULL: 0, AD.KIND_NEAR: 0}
        for i, o in enumerate(first):
            self.assertIn("lag_paid", o, i)
            self.assertAlmostEqual(o["lag_paid"], want[i], places=9, msg=i)
            self.assertGreater(o["lag_paid"], 5.0, i)
            seen[kinds[i]] += 1
            if kinds[i] == AD.KIND_NEAR:
                self.assertLess(route[i], full[i])                       # own route shorter, formal pace kept
        self.assertGreater(seen[AD.KIND_FULL], 0)
        self.assertGreater(seen[AD.KIND_NEAR], 0)
        print("\n  still rows: kinds %s lag %s" % (kinds, [round(o["lag_paid"], 2) for o in first]))

    def test_v2b_unchanged_and_hold_exempt(self):
        env = mix_env(V2B, [T.H.plan_stay()] * 4)
        a = env._a11
        self.assertFalse(a.lag_on())
        for o in run_first(env):
            self.assertNotIn("lag_paid", o)
        # the dwell exemption through the env: every tick a hold tick -> nothing is charged
        env = mix_env(V2C, [T.H.plan_stay()] * 4)
        a = env._a11
        a.navigating = lambda: torch.zeros(a.n, dtype=torch.bool, device=a.device)
        for o in run_first(env):
            self.assertEqual(o["lag_paid"], 0.0)

    def test_on_time_arrival_not_charged(self):
        fr = (0.6, 0.8, 1.0)                                             # arrival before T_std - dwell (= on time)
        plans = [T.plan_arrive(lambda inf, f=f: f * (inf["lines"]["standard_time_s"] - 5.0)) for f in fr] * 2
        env = mix_env(V2C, plans)
        a = env._a11
        kinds = list(a.row_kind)
        first = run_first(env)
        for i, o in enumerate(first):
            if kinds[i] == AD.KIND_FULL:
                self.assertEqual(o["tier"], "on_time", i)
                self.assertEqual(o["lag_paid"], 0.0, i)
        print("\n  arrivals: kinds %s tiers %s lag %s" % (kinds, [o["tier"] for o in first],
                                                       [o["lag_paid"] for o in first]))

    def test_ledger_row_through_reward(self):
        """Ledger v2c-B through the real reward: a still row's undiscounted episode return = the v2b still return
        minus its lag charge (the only difference between v2b and v2c on the same row)."""
        n = 6
        rets = {}
        for name, params in (("v2b", V2B), ("v2c", V2C)):
            env = mix_env(params, [T.H.plan_stay()] * n)
            a = env._a11
            first = run_first(env)
            rows = list(a.episode_ledger)
            self.assertGreaterEqual(len(rows), n)
            rets[name] = ([r[3] for r in rows[:n]], [o.get("lag_paid", 0.0) for o in first], list(a.row_kind))
        (rb, _, kb), (rc, lag, kc) = rets["v2b"], rets["v2c"]
        self.assertEqual(kb, kc)
        # the ledger rows carry no row index (settle order): compare the sums over the n first episodes
        self.assertAlmostEqual(sum(rc), sum(rb) - sum(lag), places=5)
        self.assertGreater(sum(lag), 5.0 * n)
        print("\n  still returns v2b %s -> v2c %s (lag %s)" % ([round(x, 2) for x in rb], [round(x, 2) for x in rc],
                                                             [round(x, 2) for x in lag]))


class ProgressBook(unittest.TestCase):
    def test_share_bin(self):
        self.assertEqual([AD.share_bin(x) for x in (0.0, 0.049, 0.05, 0.29, 0.5, 0.999, 1.0)],
                         [0, 0, 1, 5, 10, 19, 20])
        self.assertEqual((AD.PROGRESS_BY_S, AD.SHARE_BINS), (18.0, 20))

    def test_book_line(self):
        fr = (0.6, 1.0)
        plans = [T.plan_arrive(lambda inf, f=f: f * (inf["lines"]["standard_time_s"] - 5.0)) for f in fr]
        plans += [T.H.plan_stay()] * 4
        env = mix_env(V2C, plans)
        a = env._a11
        book0 = a.start_code_book
        self.assertEqual(set(book0), {"formal", "near_door"})
        for c in book0.values():
            self.assertEqual(c["entered"], 0)
            self.assertEqual(c["share20"], [0] * 21)
        kinds = list(a.row_kind)
        first = run_first(env)
        f = a.start_code_book["formal"]
        ends = sum(f[k] for k in ("success", "collision", "timeout", "other"))
        self.assertEqual(sum(f["share20"]), ends)
        arrived = sum(1 for i, o in enumerate(first) if kinds[i] == AD.KIND_FULL and o["tier"] in ("on_time", "late"))
        self.assertEqual(f["share20"][20], arrived)                     # whole route by 18 s
        self.assertEqual(f["entered"], arrived)
        still_formal = sum(1 for i in range(len(plans)) if kinds[i] == AD.KIND_FULL and i >= 2)
        self.assertEqual(f["share20"][0], still_formal)
        # v2b: the book keeps its v2b keys only
        env = mix_env(V2B, [T.H.plan_stay()] * 2)
        self.assertEqual(set(env._a11.start_code_book["formal"]), {"success", "collision", "timeout", "other"})
        print("\n  formal book %s" % f)


if __name__ == "__main__":
    unittest.main(verbosity=2)
