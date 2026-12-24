"""Dock reward v2 (史进 12-13 via 总管; 大脑答_靠泊移动水域奖励_20261213 items 1-3 + the v2 page's points 3 / 7): CPU tests
of dock_r1_params a_funnel / crash_take_b / e_stop_ctr, the start mix USVBENCH_DOCK_START_MIX=f60n10i30 (inside-the-gate
starts with the legal-entry latch) and the train_deadline switch (ported from harbour 6d2e5fb, docking only here).
Every default = 43M2SM bit for bit (the old-tree comparison is the separate equivalence script of the v2 notes).

Scripted episodes on the harness of test_dock_r1_20261203.py / test_dock_r4_20261205.py (stubbed Isaac Lab; scripted
motion = plumbing, not physics).
Run: python -B tasks/docking/tests_journal/test_dock_v2_20261213.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import random
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_dock_r4_20261205 as R4  # noqa: E402  (installs the stubs)
import torch  # noqa: E402

T = R4.T
R1, AD, A = T.R1, T.AD, T.A
# 43M2SM's --a11-dock-r1-params (train_env_D02-DK-BB-43M2SM.json line 63)
P43 = {"crash": -5.0, "gate": "r2", "c_from": "mouth", "circle_excl_s": 1.0, "e_yaw": "rate", "e_rate_tol": 0.05,
       "e_rate_hi": 0.5, "h_weight": 20.0, "h_keep": "success", "s_std": 40.0, "s_ext": 15.0, "e_mode": "brake",
       "e_brake_w": 10.0, "e_stop_w": 8.0, "e_depth_pow": 1.5, "e_stop_full": "zero", "e_vallow": "r6",
       "e_stop_out": 1.0, "e_stop_band": 0.5, "e_stop_radial": "on"}
OFF = {"a_funnel": "off", "crash_take_b": "off", "e_stop_ctr": 0.0}
V2 = dict(P43, crash=-25.0, a_funnel="on", crash_take_b="on", gate_soft_m=1.47, e_stop_ctr=0.5)
G = 0.9999


def run(params, plans, dangerous=5.0, ticks=3000, watch=None, extra=None):
    attrs = dict(T.R1_ATTRS, dock_r1_params=params, rw_terminal_dangerous=dangerous, **(extra or {}))
    env = T.env_with(attrs, len(plans))
    T.H.Script(env, plans, T.TD.info)
    R4.with_yaw_rate(env)
    env.reset()
    a = env._a11
    first = [None] * len(plans)
    rewards = [[] for _ in plans]
    seen = [[] for _ in plans]
    for _ in range(ticks):
        _, r, te, tr, _ = env.step(torch.zeros(len(plans), 2))
        done = (te | tr).reshape(-1)
        for i in range(len(plans)):
            if first[i] is None:
                rewards[i].append(float(r.reshape(-1)[i]))
                if watch is not None:
                    seen[i].append(watch(a, i))
                if bool(done[i]):
                    first[i] = dict(a.last_outcome[i])
        if all(f is not None for f in first):
            break
    return env, first, rewards, seen


def watch_a(a, i):
    r1 = a.r1
    com = r1.h._com()
    lx, ly = float(r1.h._berth_local_x(com)[i]), float(r1.h._berth_local_y(com)[i])
    d = float(torch.linalg.vector_norm(com[i] - r1.h.berth_centre[i]))
    return {"A": float(r1.parts["A"][i]), "B": float(r1.parts["B"][i]), "E": float(r1.parts["E"][i]),
            "Es": float(r1.e_stop[i]), "lx": lx, "ly": ly, "d": d, "ok": bool(r1.ok_now[i]),
            "L": float(r1.full_total_mouth()[i]), "xm": float(r1.h.berth_opening[i]), "sc": float(r1.scale),
            "v": float(r1.v_now[i]), "yr": float(a.env.robot.data.root_com_vel_w[i, 5]),
            "gap": float(r1.e_ctr_gap[i])}


def plan_random(seed):
    """formal start -> a random point 1-5 m outside the mouth (|y| <= 3) -> a random point inside or outside, held."""
    rng = random.Random(seed)
    p1 = (lambda inf, u=rng.uniform(1.0, 5.0), y=rng.uniform(-3.0, 3.0): (T.O_(inf) - u, y))
    p2 = (lambda inf, u=rng.uniform(-2.0, 6.5), y=rng.uniform(-1.2, 1.2): (T.O_(inf) + u, y))
    t1, t2 = rng.uniform(3.0, 6.0), rng.uniform(1.5, 5.0)
    return T.plan_legs(lambda inf: [p1(inf), p2(inf)], lambda inf: [t1, t1 + t2])


def plan_stop_xy(x_local, y_local, t1=4.0, t2=7.0):
    return T.plan_legs(lambda inf: [(T.O_(inf) - 2.0, 0.0), (x_local(inf), y_local)], lambda inf: [t1, t2])


class Params(unittest.TestCase):
    def test_defaults_and_values(self):
        p = R1.check_params(None)
        self.assertEqual((p["a_funnel"], p["crash_take_b"], p["e_stop_ctr"], p["gate_soft_m"]), ("off", "off", 0.0, 0.4))
        self.assertEqual((p["a_funnel_w0"], p["a_funnel_slope"], p["a_funnel_k"]), (0.5, 0.2, 3.0))
        q = R1.check_params(V2)
        self.assertEqual((q["crash"], q["a_funnel"], q["crash_take_b"], q["gate_soft_m"], q["e_stop_ctr"]),
                         (-25.0, "on", "on", 1.47, 0.5))

    def test_refusals(self):
        for bad in ("a_funnel=on", "gate=r2,a_funnel=maybe", "gate=r2,a_funnel=on,a_funnel_w0=0",
                    "gate=r2,a_funnel=on,a_funnel_slope=-0.1", "gate=r2,a_funnel=on,a_funnel_k=0.5",
                    "crash_take_b=yes", "e_stop_ctr=0.5", "gate=r2,e_mode=brake,e_stop_ctr=1.5",
                    "gate=r2,e_mode=brake,e_stop_ctr=-0.1", "gate_soft_m=0"):
            with self.assertRaises(R1.R1Error, msg=bad):
                R1.check_params(bad)

    def test_crash_needs_equal_dangerous(self):
        # a11_docking.py: rw_terminal_dangerous must equal -crash (a code-9 row is booked as -dangerous)
        for crash, dangerous, ok in ((-20.0, 5.0, False), (-20.0, 20.0, True), (-25.0, 20.0, False), (-25.0, 25.0, True),
                                     (-5.0, 25.0, False), (-5.0, 5.0, True)):
            attrs = dict(T.R1_ATTRS, dock_r1_params=dict(V2, crash=crash), rw_terminal_dangerous=dangerous)
            if ok:
                T.env_with(attrs, 1)
            else:
                with self.assertRaises(A.A11Error, msg=(crash, dangerous)):
                    T.env_with(attrs, 1)


class Formulas(unittest.TestCase):
    def test_funnel_lateral(self):
        f = lambda y, out: float(R1.funnel_lateral(torch.tensor(y, dtype=torch.float64),  # noqa: E731
                                                   torch.tensor(out, dtype=torch.float64), 0.5, 0.2, 3.0))
        self.assertAlmostEqual(f(0.0, 0.0), 0.0, places=12)
        self.assertAlmostEqual(f(0.4, 0.0), 0.4, places=12)          # inside the 0.5 m mouth width: 1 for 1
        self.assertAlmostEqual(f(1.0, 0.0), 0.5 + 3 * 0.5, places=12)
        self.assertAlmostEqual(f(2.0, 1.0), 0.7 + 3 * 1.3, places=12)  # (-8, +2): 4.6
        self.assertAlmostEqual(f(2.0, 10.0), 2.0, places=12)          # 10 m out: width 2.5
        self.assertAlmostEqual(f(1.0, -1.0), 0.5 + 3 * 0.5, places=12)  # negative 'out' clipped to 0

    def test_brain_table_points(self):
        # A = 20 (1 - r / L), r = (xm - qx) + sqrt((x - qx)^2 + y_eff^2), L ~ 12.2 m (the brain's rough table)
        L, xm, xa = 12.2, -7.0, -9.0

        def a(x, y, on):
            qx = min(max(x, xa), xm)
            ye = float(R1.funnel_lateral(torch.tensor(abs(y)), torch.tensor(xm - x), 0.5, 0.2, 3.0)) if on else abs(y)
            return 20.0 * max(0.0, 1.0 - ((xm - qx) + math.hypot(x - qx, ye)) / L)
        self.assertAlmostEqual(a(-8.0, 0.0, True), a(-8.0, 0.0, False), places=12)   # on the axis: unchanged (18.4)
        self.assertAlmostEqual(a(-8.0, 2.0, False), 20.0 * (1 - 3.0 / L), places=9)   # 15.1
        self.assertAlmostEqual(a(-8.0, 2.0, True), 20.0 * (1 - 5.6 / L), places=9)    # 10.8 ('about 11')
        self.assertAlmostEqual(a(-7.0, 0.0, True), 20.0, places=12)

    def test_centre_weight(self):
        for d, want in ((0.0, 1.0), (1.0, 1 - 0.5 * 0.16), (2.0, 1 - 0.5 * 0.64), (2.5, 0.5), (4.0, 0.5)):
            self.assertAlmostEqual(float(R1.centre_weight(torch.tensor(d), 2.5, 0.5)), want, places=12)
            self.assertEqual(float(R1.centre_weight(torch.tensor(d), 2.5, 0.0)), 1.0)
        # v = 0: E_stop 8 at the centre, 7.36 at 1 m, 5.44 at 2 m, 4 at the circle edge (the v2 page)
        for d, es in ((0.0, 8.0), (1.0, 7.36), (2.0, 5.44), (2.5, 4.0)):
            self.assertAlmostEqual(8.0 * float(R1.centre_weight(torch.tensor(d), 2.5, 0.5)), es, places=9)


class Episodes(unittest.TestCase):
    """Defaults written out = no params, bit for bit; each switch on its formula on scripted episodes."""

    @classmethod
    def setUpClass(cls):
        cls.plans = ([T.plan_arrive(lambda inf: 8.0),                                  # 0 success
                      plan_stop_xy(lambda inf: T.O_(inf) - 1.0, 2.0),                  # 1 stops in front of the wall head
                      plan_stop_xy(lambda inf: T.O_(inf) + 3.5, 0.0),                  # 2 stops halfway in
                      T.plan_arrive_then_ram(8.0, 10.0, 0.3),                          # 3 docks, creeps into the back wall
                      T.H.plan_stay(),                                                 # 4 never moves
                      plan_stop_xy(lambda inf: -1.6, 0.6, 4.0, 9.0),                   # 5 success off-centre (d ~1.7)
                      plan_stop_xy(lambda inf: T.O_(inf) - 1.5, 3.0)]                  # 6 beside the wall, outside
                     + [plan_random(s) for s in range(9)])                             # 7.. random legs
        cls.p43 = run(P43, cls.plans)
        cls.p43x = run(dict(P43, **OFF), cls.plans)
        cls.v2 = run(V2, cls.plans, dangerous=25.0, watch=watch_a)
        cls.v2b0 = run(dict(V2, e_stop_ctr=0.0), cls.plans, dangerous=25.0)

    def test_explicit_defaults_bit_for_bit(self):
        _, f0, w0, _ = self.p43
        _, fx, wx, _ = self.p43x
        for i in range(len(self.plans)):
            self.assertEqual(w0[i], wx[i], i)
            self.assertEqual(f0[i]["tier"], fx[i]["tier"], i)

    def test_funnel_a_follows_formula(self):
        _, first, _, seen = self.v2
        n = 0
        for i in range(len(self.plans)):
            for x in seen[i][:-1]:
                if x["ok"] or x["lx"] > x["xm"]:
                    continue
                xm, xa = x["xm"], x["xm"] - 2.0 * x["sc"]
                qx = min(max(x["lx"], xa), xm)
                ye = min(abs(x["ly"]), 0.5 * x["sc"] + 0.2 * (xm - x["lx"]))
                ye += 3.0 * max(0.0, abs(x["ly"]) - (0.5 * x["sc"] + 0.2 * (xm - x["lx"])))
                r = (xm - qx) + math.hypot(x["lx"] - qx, ye)
                self.assertAlmostEqual(x["A"], 20.0 * min(1.0, max(0.0, 1.0 - r / x["L"])), places=6)
                n += 1
        self.assertGreater(n, 1000)
        # the wall-head stop (row 1, y = 2 m, 1 m out) ends far lower than without the funnel
        a_v2 = seen[1][-2]["A"]
        self.assertLess(a_v2, 12.0)
        print("\n  A at the wall-head stop with the funnel %.2f (%d front ticks checked)" % (a_v2, n))

    def test_gate_soft_b_current(self):
        _, first, _, seen = self.v2
        late = [x for x in seen[2][600:-1] if x["ok"]]                     # halfway stop on the axis: B = 5 x l(0)
        self.assertTrue(late)                                               # (x (1 - |y| / 1.47): the script's tiny |y|)
        self.assertAlmostEqual(late[-1]["B"], 5.0 * (1.0 - abs(late[-1]["ly"]) / 1.47), delta=0.02)
        self.assertGreater(late[-1]["B"], 4.95)
        r = first[5]["dock_r1"]                                             # success at |y| = 0.6: B = 5 l (1 - 0.6/1.47)
        self.assertIn(first[5]["tier"], ("on_time", "late"))
        # the script ends at |y| ~ 0.6 (+- a few cm of scripted drift): B = 5 l (1 - |y| / 1.47), not the latched 5 l
        self.assertAlmostEqual(r["F_end"]["B"], 5.0 * r["lat_weight"] * (1.0 - 0.6 / 1.47), delta=0.04)
        self.assertLess(r["F_end"]["B"], 0.7 * 5.0 * r["lat_weight"])

    def test_crash_takes_b(self):
        _, first, _, seen = self.v2
        o = first[3]
        self.assertEqual(o["tier"], "dangerous")
        r = o["dock_r1"]
        f = r["F_end"]
        want = -G * (f["B"] + f["C"] + f["D"] + f["E"] - r["crash_keep"] + f["H"])
        self.assertAlmostEqual(r["crash_void"], want, places=6)
        self.assertGreater(f["B"], 1.0)
        self.assertEqual(o["value"], -25.0)
        _, f43, _, _ = self.p43
        r43 = f43[3]["dock_r1"]
        self.assertAlmostEqual(r43["crash_void"], -G * (r43["F_end"]["C"] + r43["F_end"]["D"] + r43["F_end"]["E"]
                                                        - r43["crash_keep"] + r43["F_end"]["H"]), places=6)

    def test_e_stop_ctr_kept_out_of_topup(self):
        _, first, rew, seen = self.v2
        _, f0, rew0, _ = self.v2b0
        for i in (0, 5):
            self.assertIn(first[i]["tier"], ("on_time", "late"), i)
            x = seen[i][-2]
            q = min(1.0, x["d"] / 2.5)
            gap = 8.0 * 0.5 * q * q
            self.assertAlmostEqual(x["gap"], gap, places=6)
            # the whole episode pays about gap less (potential, discounted ~ G per tick)
            diff = sum(rew0[i]) - sum(rew[i])
            self.assertAlmostEqual(diff, gap, delta=0.05 + 0.02 * gap, msg=i)
            print("\n  row %d success at d %.2f: E_stop gap %.3f, return difference %.3f" % (i, x["d"], gap, diff))
        # stopped in the circle at rest: E_stop = 8 x (1 - 0.5 q^2)
        x = [y for y in seen[5][:-1] if y["ok"] and y["d"] <= 2.5 and y["v"] < 1e-6 and abs(y["yr"]) < 0.05]
        self.assertTrue(x)
        self.assertAlmostEqual(x[-1]["Es"], 8.0 * (1 - 0.5 * (x[-1]["d"] / 2.5) ** 2), places=6)


def start_mix_env(mode, attrs, n):
    old = os.environ.get(AD.START_MIX_ENV)
    os.environ[AD.START_MIX_ENV] = mode
    try:
        return T.env_with(attrs, n)
    finally:
        if old is None:
            os.environ.pop(AD.START_MIX_ENV, None)
        else:
            os.environ[AD.START_MIX_ENV] = old


FORMAL = dict(T.R1_ATTRS, dock_r1_params=V2, rw_terminal_dangerous=25.0, obs_dock_motion="on",
              dock_curriculum="formal", dock_promote_count="referee", dock_promote_by="validation",
              dock_promote_on="success")


class StartMix(unittest.TestCase):
    def test_kind_table(self):
        self.assertEqual([AD.start_mix_kind(u, "near20") for u in (0.0, 0.19, 0.2, 0.99)],
                         [AD.KIND_NEAR, AD.KIND_NEAR, AD.KIND_FULL, AD.KIND_FULL])
        self.assertEqual([AD.start_mix_kind(u, "f60n10i30") for u in (0.0, 0.099, 0.1, 0.399, 0.4, 0.99)],
                         [AD.KIND_NEAR, AD.KIND_NEAR, AD.KIND_GATE_IN, AD.KIND_GATE_IN, AD.KIND_FULL, AD.KIND_FULL])

    def test_refusals(self):
        with self.assertRaises(A.A11Error):
            start_mix_env("f60n10i30", dict(FORMAL, dock_curriculum="inside5"), 2)
        with self.assertRaises(A.A11Error):
            start_mix_env("f60n20i20", FORMAL, 2)
        env = start_mix_env("f60n10i30", dict(T.R1_ATTRS, dock_r1_params=V2, rw_terminal_dangerous=25.0), 2)
        self.assertFalse(env._a11.curriculum_on)          # no curriculum (an evaluation): the mix has no effect
        self.assertFalse(getattr(env._a11, "start_mix", False))

    def test_draws(self):
        n, resets = 32, 300
        env = start_mix_env("f60n10i30", FORMAL, n)
        env.reset()
        a = env._a11
        host = list(range(n))
        sc = env._jd_scenarios
        berths = [s.berth for s in sc]
        heads = [float(h) for h in env._jd_heading[:n].tolist()]
        start0 = torch.tensor([list(s.start_xy) for s in sc], dtype=torch.float64)
        yaw0 = torch.tensor([float(s.start_heading_rad) for s in sc], dtype=torch.float64)
        count = {}
        band = {"in": [], "y": [], "yaw": [], "v": [], "near_v": []}
        for _ in range(resets):
            s, y, v = a.curriculum_starts(host, start0, yaw0, berths, heads)
            for k in host:
                kind = a.row_kind[k]
                count[kind] = count.get(kind, 0) + 1
                c, h = berths[k]["center_xy"], heads[k]
                dx, dy = float(s[k, 0]) - c[0], float(s[k, 1]) - c[1]
                xl, yl = math.cos(h) * dx + math.sin(h) * dy, -math.sin(h) * dx + math.cos(h) * dy
                if kind == AD.KIND_GATE_IN:
                    band["in"].append((xl - float(berths[k]["opening_x_m"])) / a.scale)
                    band["y"].append(yl / a.scale)
                    band["yaw"].append(math.degrees(math.atan2(math.sin(float(y[k]) - h), math.cos(float(y[k]) - h))))
                    band["v"].append(float(v[k]))
                elif kind == AD.KIND_NEAR:
                    band["near_v"].append(float(v[k]))
                else:
                    self.assertEqual(kind, AD.KIND_FULL)
                    self.assertEqual((float(s[k, 0]), float(s[k, 1]), float(v[k])),
                                     (float(start0[k, 0]), float(start0[k, 1]), 0.0))
        tot = n * resets
        share = {k: c / tot for k, c in count.items()}
        self.assertAlmostEqual(share[AD.KIND_FULL], 0.6, delta=0.02)
        self.assertAlmostEqual(share[AD.KIND_NEAR], 0.1, delta=0.015)
        self.assertAlmostEqual(share[AD.KIND_GATE_IN], 0.3, delta=0.02)
        self.assertTrue(0.5 <= min(band["in"]) and max(band["in"]) <= 3.0)
        self.assertTrue(-0.4 <= min(band["y"]) and max(band["y"]) <= 0.4)
        self.assertTrue(-10.0 <= min(band["yaw"]) and max(band["yaw"]) <= 10.0)
        self.assertTrue(0.3 <= min(band["v"]) and max(band["v"]) <= 1.0)
        self.assertTrue(0.0 <= min(band["near_v"]) and max(band["near_v"]) <= 2.0 and max(band["near_v"]) > 1.8)
        a.validating = True
        _, _, vv = a.curriculum_starts(host, start0, yaw0, berths, heads)
        self.assertEqual({a.row_kind[i] for i in host}, {AD.KIND_FULL})
        self.assertEqual(float(vv.abs().max()), 0.0)
        a.validating = False
        print("\n  f60n10i30 shares %s, inside-gate in %.2f..%.2f m, y %.2f..%.2f, v %.2f..%.2f; near v max %.2f"
              % ({AD.KIND_NAMES[k]: round(v, 3) for k, v in share.items()}, min(band["in"]), max(band["in"]),
                 min(band["y"]), max(band["y"]), min(band["v"]), max(band["v"]), max(band["near_v"])))

    def test_inside_gate_reset_latch_and_scripted_drive(self):
        # the brain's free check 2 (plumbing only, scripted motion, NOT physics): from each inside-the-gate start drive
        # straight to the centre and stop -> success; the start is a legal entry (referee + estimate twin latched),
        # A full and unpaid, V counts nothing, the first tick pays about nothing
        n = 48
        env = start_mix_env("f60n10i30", FORMAL, n)
        T.H.Script(env, [T.plan_to_centre(6.0) for _ in range(n)], T.TD.info)
        R4.with_yaw_rate(env)
        env.reset()
        a = env._a11
        gate_rows = [i for i in range(n) if a.row_kind[i] == AD.KIND_GATE_IN]
        self.assertGreater(len(gate_rows), 5)
        for i in gate_rows:
            self.assertTrue(bool(env._jd_oracle.entered[i]))
            self.assertTrue(bool(env._jd_oracle.has_entry[i]))
            if env._jd_memory is not None:
                self.assertTrue(bool(env._jd_memory.entered[i]))
            self.assertEqual(int(a.segment[i]), 2)
        for i in range(n):
            if a.row_kind[i] != AD.KIND_GATE_IN:
                self.assertFalse(bool(env._jd_oracle.entered[i]), i)
        first = [None] * n
        rewards = [[] for _ in range(n)]
        for _ in range(4000):
            _, r, te, tr, _ = env.step(torch.zeros(n, 2))
            done = (te | tr).reshape(-1)
            for i in range(n):
                if first[i] is None:
                    rewards[i].append(float(r.reshape(-1)[i]))
                    if bool(done[i]):
                        first[i] = dict(a.last_outcome[i])
            if all(f is not None for f in first):
                break
        ok = 0
        for i in gate_rows:
            o = first[i]
            rec = o["dock_r1"]
            ok += o["tier"] in ("on_time", "late")
            self.assertEqual(rec["V_counted_parts"], [False, False, False])
            self.assertEqual(rec["mouth_in"], 0)
            self.assertTrue(rec["referee_entered"])
            self.assertLess(abs(rewards[i][0]), 0.5)
            self.assertAlmostEqual(rec["F_end"]["A"], 20.0, places=9)
        self.assertGreaterEqual(ok / len(gate_rows), 0.9)
        book = a.start_code_book
        self.assertEqual(set(book), {"formal", "near_door", "inside_gate"})
        # the book counts every settled episode (rows that finished early start new ones): every inside-gate episode
        # ends with the legal-entry latch, and at least the first episodes above are in it
        ends = sum(book["inside_gate"][k] for k in ("success", "timeout", "collision", "other"))
        self.assertGreaterEqual(ends, len(gate_rows))
        self.assertEqual(book["inside_gate"]["entered"], ends)
        print("\n  inside-gate scripted drive: %d / %d success; book %s" % (ok, len(gate_rows), book))


class TrainDeadline(unittest.TestCase):
    def test_tables(self):
        self.assertEqual(A.SWITCHES["train_deadline"], ("extreme", "exam"))
        self.assertEqual(A.DEFAULTS["train_deadline"], "extreme")
        self.assertIn("train_deadline", A.CARRIES["docking"])
        self.assertEqual(A.FAMILY_ONLY["train_deadline"], ("docking",))
        sw = dict(A.DEFAULTS, train_deadline="exam")
        self.assertTrue(any("train_deadline" in p for p in A.combination_problems(sw)))
        sw["rw_terminal"] = "tiers5"
        self.assertFalse(any("train_deadline" in p for p in A.combination_problems(sw)))

    def test_verdict(self):
        v = {"success_vnext": False, "on_time": False, "late": False}
        self.assertIs(A.exam_deadline_verdict(v, False, None, 45.0), v)
        self.assertIs(A.exam_deadline_verdict(v, True, 45.01, 45.0), v)
        w = A.exam_deadline_verdict(v, True, 30.0, 45.0)
        self.assertEqual((w["late"], w["success_vnext"], w["late_after_extreme"]), (True, True, True))
        self.assertFalse(v["late"])
        on = {"success_vnext": True, "on_time": True, "late": False}
        self.assertIs(A.exam_deadline_verdict(on, True, 10.0, 45.0), on)

    def test_deadlines(self):
        base = dict(T.R1_ATTRS, dock_r1_params=P43, rw_terminal_dangerous=5.0, referee_version="vnext")
        out = {}
        for mode in (None, "extreme", "exam"):
            attrs = dict(base) if mode is None else dict(base, train_deadline=mode)
            env = T.env_with(attrs, 8)
            env.reset()
            a = env._a11
            out[mode] = ([float(x) for x in a.deadline.tolist()], [float(x) for x in a.extreme.tolist()],
                         [float(x) for x in env._jd_oracle.deadline_s.tolist()] if hasattr(env._jd_oracle, "deadline_s")
                         else None)
        self.assertEqual(out[None], out["extreme"])
        for d, e in zip(out["extreme"][0], out["extreme"][1]):
            self.assertAlmostEqual(d, A.extreme_deadline(e, 1e9, a.control_dt, uncapped=True), places=9)
        for d, e in zip(out["exam"][0], out["exam"][1]):
            self.assertGreater(d, e + 1.0)
        print("\n  deadlines extreme %s / exam %s"
              % ([round(x, 2) for x in out["extreme"][0][:4]], [round(x, 2) for x in out["exam"][0][:4]]))

    def test_exam_needs_vnext(self):
        attrs = dict(T.R1_ATTRS, dock_r1_params=P43, rw_terminal_dangerous=5.0, referee_version="v1",
                     train_deadline="exam")
        with self.assertRaises(A.A11Error):
            T.env_with(attrs, 1)


class KextTable(unittest.TestCase):
    """kext_table (总管 12-13): the training lines on the exam's v2 k table; the clock observation stays on v1."""

    def test_tables(self):
        self.assertEqual(A.SWITCHES["kext_table"][:2], ("v1", "v2"))      # v2b added "bing" (its own test file)
        self.assertEqual(A.DEFAULTS["kext_table"], "v1")
        self.assertIn("kext_table", A.CARRIES["docking"])
        self.assertEqual(A.FAMILY_ONLY["kext_table"], ("docking",))
        self.assertNotIn("kext_table", A.OBS_SWITCHES)
        sw = dict(A.DEFAULTS, kext_table="v2")
        self.assertTrue(any("kext_table" in p for p in A.combination_problems(sw)))
        sw["rw_terminal"] = "tiers5"
        self.assertFalse(any("kext_table" in p for p in A.combination_problems(sw)))
        v1, v2 = A.load_train_table("v1"), A.load_train_table("v2")
        self.assertEqual(v1["_sha256"][:8], "d696b50e")
        self.assertEqual(v2["_sha256"], A.KEXT_V2_TABLE_SHA256)
        self.assertEqual((v1["k_extreme"]["calm"]["0"], v2["k_extreme"]["calm"]["0"]), (2.6, 1.6))
        self.assertEqual(v1["k_standard"], v2["k_standard"])
        with self.assertRaises(A.A11Error):
            A.load_train_table("v3")

    def test_lines_deadline_clock(self):
        base = dict(T.R1_ATTRS, dock_r1_params=P43, rw_terminal_dangerous=5.0)
        got = {}
        for mode in (None, "v1", "v2"):
            attrs = dict(base) if mode is None else dict(base, kext_table=mode)
            env = T.env_with(attrs, 8)
            obs, _ = env.reset()
            a = env._a11
            o = obs["policy"] if isinstance(obs, dict) else obs
            o2 = env.step(torch.zeros(8, 2))[0]
            o2 = o2["policy"] if isinstance(o2, dict) else o2
            got[mode] = dict(std=[float(x) for x in a.standard], ext=[float(x) for x in a.extreme],
                             dl=[float(x) for x in a.deadline], obs=o.clone(), obs2=o2.clone(),
                             lines=[dict(x) for x in a.lines], sha=a.table["_sha256"], dt=a.control_dt)
        self.assertEqual(got[None]["ext"], got["v1"]["ext"])
        self.assertEqual(got[None]["dl"], got["v1"]["dl"])
        self.assertTrue(torch.equal(got[None]["obs2"], got["v1"]["obs2"]))
        self.assertEqual(got["v2"]["sha"], A.KEXT_V2_TABLE_SHA256)
        self.assertEqual(got["v2"]["std"], got["v1"]["std"])                 # k_standard 1.5 in both
        for s, e1, e2, d2, ln in zip(got["v1"]["std"], got["v1"]["ext"], got["v2"]["ext"], got["v2"]["dl"],
                                     got["v2"]["lines"]):
            t_d = (s - 5.0) / 1.5                                              # docking dwell 5 s
            self.assertAlmostEqual(e1, 5.0 + 2.6 * t_d, places=6)
            self.assertAlmostEqual(e2, 5.0 + 1.6 * t_d, places=6)
            self.assertAlmostEqual(d2, A.extreme_deadline(e2, 1e9, got["v2"]["dt"], uncapped=True), places=9)
            self.assertEqual(ln["kext_table"], "v2")
            self.assertAlmostEqual(ln["extreme_time_s_v1"], e1, places=9)
        # the clock observation (and the whole observation) is the v1 one: the evaluator replays v1
        self.assertTrue(torch.equal(got["v2"]["obs2"], got["v1"]["obs2"]))
        print("\n  kext v1 T_std %s T_ext %s / v2 T_ext %s"
              % ([round(x, 2) for x in got["v1"]["std"][:4]], [round(x, 2) for x in got["v1"]["ext"][:4]],
                 [round(x, 2) for x in got["v2"]["ext"][:4]]))

    def test_v2_verdict_late_line(self):
        """A success between the v2 and the v1 T_ext: LATE under v1, a failure (safe failure tier) under v2."""
        base = dict(T.R1_ATTRS, dock_r1_params=P43, rw_terminal_dangerous=5.0)
        fracs = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4]      # arrival scheduled at f x (T_std - dwell)
        plans = [T.plan_arrive(lambda inf, f=f: f * (inf["lines"]["standard_time_s"] - 5.0)) for f in fracs]
        res = {}
        for mode in ("v1", "v2"):
            env = T.env_with(dict(base, kext_table=mode), len(plans))
            T.H.Script(env, plans, T.TD.info)
            R4.with_yaw_rate(env)
            env.reset()
            a = env._a11
            ext = [float(x) for x in a.extreme]
            first = [None] * len(plans)
            for _ in range(int(60 / 0.02)):
                _, _, te, tr, _ = env.step(torch.zeros(len(plans), 2))
                for i in (te | tr).reshape(-1).nonzero().flatten().tolist():
                    if first[i] is None:
                        first[i] = dict(a.last_outcome[i] or {})
                if all(x is not None for x in first):
                    break
            res[mode] = (ext, first)
        ext1, out1 = res["v1"]
        ext2, out2 = res["v2"]
        moved = 0
        for i in range(len(plans)):
            t1, tier1, tier2 = out1[i].get("time_to_success_s"), out1[i].get("tier"), out2[i].get("tier")
            if tier1 in ("on_time", "late") and t1 is not None and float(t1) <= ext2[i] - 0.05:
                self.assertEqual(tier2, tier1, (i, t1, ext2[i]))
            if tier1 == "late" and t1 is not None and float(t1) > ext2[i] + 0.05:
                self.assertNotIn(tier2, ("on_time", "late"), (i, t1, ext2[i]))     # past the v2 line: no success
                moved += 1
        self.assertGreater(moved, 0)
        print("\n  v1 tiers %s\n  v2 tiers %s\n  T_ext v1 %.2f v2 %.2f; tts %s"
              % ([o.get("tier") for o in out1], [o.get("tier") for o in out2], ext1[0], ext2[0],
                 [None if o.get("time_to_success_s") is None else round(float(o["time_to_success_s"]), 2)
                  for o in out1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
