"""Docking speed-handover start mix (12-22): USVBENCH_DOCK_START_MIX=f<F>n<N>h<H> = formal / near door / speed handover
percent of the training starts, on both boats. CPU: trainer preflight and the REAL DockingEnv on the CPU stub (scripted
motion = plumbing, not physics). The bit-for-bit comparison of the old values with commit 50077ad is a separate script.
Run: python -B tasks/docking/tests_journal/test_dock_speed_handover_20261222.py"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import types
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a11_wamv_scale as WS  # noqa: E402  (installs the stubs)
import torch  # noqa: E402

T, H, D, TD, R4, AD, A, A11T, TRAIN = WS.T, WS.H, WS.D, WS.TD, WS.R4, WS.AD, WS.A, WS.A11T, WS.TRAIN
SMALL, WAMV = "blueboat_v2", WS.WAMV
ATTRS = {SMALL: WS.FORMAL, WAMV: WS.BIG}
S = {SMALL: 1.0, WAMV: WS.S}
V = {SMALL: (1.5, 2.8), WAMV: (1.5 * WS.SPEED, 2.8 * WS.SPEED)}
MIX = "f40n25h35"                       # a test value, not a proposal
BAD = ("f50n30h21", "f50n30h19", "f50n30", "f50h20n30", "f50n30h20 ", " f50n30h20", "f50n30h20\n", "F50N30H20", "f050n30h20",
       "f50.0n30h20", "f-10n90h20", "f50n30i20", "f60n20i20", "h20", "f50n30h20h0", "f\u0665\u0660n30h20", "near21", "on", "50/30/20")


class Mix:
    """$USVBENCH_DOCK_START_MIX = value (None = unset) inside the block."""

    def __init__(self, value):
        self.value = value

    def __enter__(self):
        self.old = os.environ.pop(AD.START_MIX_ENV, None)
        if self.value is not None:
            os.environ[AD.START_MIX_ENV] = self.value

    def __exit__(self, *exc):
        os.environ.pop(AD.START_MIX_ENV, None)
        if self.old is not None:
            os.environ[AD.START_MIX_ENV] = self.old


def make(vehicle, mode, n, attrs=None, plans=None):
    with Mix(mode):
        cfg = D.CFG_CLASS[vehicle]()
        cfg.berth_walls, cfg.scene.num_envs, cfg.visual.enable_water = True, n, False
        cfg.sim.gravity = (0.0, 0.0, -9.81)
        D.JC.apply_journal_conditions(cfg, D.JC.resolve_journal_conditions(presets=[], seed=D.SEED))
        cfg.journal_d7_pool = TD.pool(n, vehicle)
        for key, value in (ATTRS[vehicle] if attrs is None else attrs).items():
            setattr(cfg, key, value)
        env = D.docking_env.DockingEnv(cfg)
    H.Script(env, plans or [H.plan_stay()] * n, TD.info)
    R4.with_yaw_rate(env)
    env.reset()
    return env


def scene(env):
    sc = env._jd_scenarios
    return (list(range(len(sc))), torch.tensor([list(s.start_xy) for s in sc], dtype=torch.float64),
            torch.tensor([float(s.start_heading_rad) for s in sc], dtype=torch.float64), [s.berth for s in sc],
            [float(s.berth_heading_rad) for s in sc])


def berth_frame(xy, h):
    c, s = math.cos(h), math.sin(h)
    return c * xy[0] + s * xy[1], -s * xy[0] + c * xy[1]


def off_axis(yaw, h):
    return math.degrees(math.atan2(math.sin(yaw - h), math.cos(yaw - h)))


def spawn(env):
    """The state the env wrote at the reset: COM (env-local), yaw, world velocity."""
    pose = env.robot.data.root_link_pose_w.to(torch.float64)
    xy = pose[:, :2] - env.scene.env_origins[:, :2].to(torch.float64)
    yaw = 2.0 * torch.atan2(pose[:, 6], pose[:, 3])
    return xy, yaw, env.robot.data.root_com_vel_w[:, :2].to(torch.float64)


def pos_tol(env):
    """The simulator state is float32 in WORLD metres (env origin + local): 4 float32 steps at the largest coordinate."""
    return 4.0 * 2.0 ** -23 * float(env.robot.data.root_link_pose_w[:, :2].abs().max())


def pf(vehicle, mode, *extra, scale="on"):
    vessel = "wamv" if vehicle == WAMV else "blueboat"
    a = WS.args("wamv", scale, 113250) if vehicle == WAMV and scale else WS.args()
    with Mix(mode):
        return H.preflight("journal:docking", vessel, a + list(extra))


class Values(unittest.TestCase):
    def test_good(self):
        self.assertEqual(A.dock_handover_shares("f50n30h20"), (50, 30, 20))
        self.assertEqual(A.dock_handover_shares("f0n0h100"), (0, 0, 100))
        self.assertEqual(A.dock_handover_shares("f100n0h0"), (100, 0, 0))
        for mode in ("off", "near20", "f60n10i30", "f70n30"):
            self.assertIsNone(A.dock_handover_shares(mode))
        near, hand, full = AD.KIND_NEAR, AD.KIND_HANDOVER, AD.KIND_FULL
        self.assertEqual([AD.start_mix_kind(u, MIX) for u in (0.0, 0.2499, 0.25, 0.5999, 0.6, 0.9999)],
                         [near, near, hand, hand, full, full])
        self.assertEqual({AD.start_mix_kind(u / 1000.0, "f0n0h100") for u in range(1000)}, {hand})
        self.assertEqual({AD.start_mix_kind(u / 1000.0, "f100n0h0") for u in range(1000)}, {full})

    def test_bad_refused_everywhere(self):
        for mode in BAD:
            with self.assertRaises(A.A11Error, msg=mode) as e:
                A.dock_handover_shares(mode)
            self.assertIn("sum 100", str(e.exception))
        for vehicle in (SMALL, WAMV):
            for mode in ("f50n30h21", "f50n30", "f050n30h20", "on"):
                with self.assertRaises(A.A11Error, msg=mode) as e:
                    make(vehicle, mode, 2)
                self.assertIn("sum 100", str(e.exception))
                with self.assertRaises(TRAIN.TrainingRefusal, msg=mode) as e:
                    pf(vehicle, mode)
                self.assertIn("sum 100", str(e.exception))


class Starts(unittest.TestCase):
    def test_ranges_shares_bounds_walls(self):
        from importlib import import_module
        clearance = import_module(D.docking_env.__name__.rsplit(".", 1)[0] + ".journal_kernels").polygon_circle_clearance
        for vehicle in (SMALL, WAMV):
            with self.subTest(vehicle):
                n, s, lim = 32, S[vehicle], V[vehicle]
                env = make(vehicle, MIX, n)
                a = env._a11
                self.assertAlmostEqual(a.scale, s, places=9)
                count, seen, edge, wall = {}, {"out": [], "y": [], "yaw": [], "v": []}, [], []
                every = torch.arange(n)
                for _ in range(8):                                     # 8 x 32 scenarios, 40 draws on each
                    env._journal_reset_idx(every)
                    host, start0, yaw0, berths, heads = scene(env)
                    for j in range(40):
                        xy, yaw, v = a.curriculum_starts(host, start0, yaw0, berths, heads)
                        clear = clearance(xy, yaw, env._jd_hull, env._jd_wall_centers, env._jd_wall_radii)
                        for k in host:
                            kind = a.row_kind[k]
                            count[kind] = count.get(kind, 0) + 1
                            if kind == AD.KIND_FULL:
                                self.assertTrue(torch.equal(xy[k], start0[k]) and float(yaw[k]) == float(yaw0[k]))
                                self.assertEqual(float(v[k]), 0.0)
                            if kind != AD.KIND_HANDOVER:
                                continue
                            x, y = berth_frame(xy[k].tolist(), heads[k])
                            seen["out"].append((float(berths[k]["opening_x_m"]) - x) / s)
                            seen["y"].append(y / s)
                            seen["yaw"].append(off_axis(float(yaw[k]), heads[k]))
                            seen["v"].append(float(v[k]))
                            x0, x1, y0, y1 = env._jd_bounds[k].tolist()
                            edge.append(min(x - x0, x1 - x, y - y0, y1 - y))
                            wall.append(float(clear[k]))
                    for k in host:                                     # the corners of the range on every scenario
                        for ux in (0.0, 1.0):
                            for uy in (0.0, 1.0):
                                for ua in (0.0, 0.25, 0.5, 0.75, 1.0):
                                    p, w = AD.handover_pose(berths[k]["center_xy"], heads[k],
                                                            float(berths[k]["opening_x_m"]), a.scale, ux, uy, ua)
                                    x, y = berth_frame(p, heads[k])
                                    x0, x1, y0, y1 = env._jd_bounds[k].tolist()
                                    edge.append(min(x - x0, x1 - x, y - y0, y1 - y))
                                    wall.append(float(clearance(
                                        torch.tensor([p], dtype=torch.float64), torch.tensor([w], dtype=torch.float64),
                                        env._jd_hull, env._jd_wall_centers[k:k + 1], env._jd_wall_radii[k:k + 1])[0]))
                total = sum(count.values())
                share = {k: c / total for k, c in count.items()}
                self.assertEqual(set(share), {AD.KIND_FULL, AD.KIND_NEAR, AD.KIND_HANDOVER})
                for kind, want in ((AD.KIND_FULL, 0.40), (AD.KIND_NEAR, 0.25), (AD.KIND_HANDOVER, 0.35)):
                    self.assertAlmostEqual(share[kind], want, delta=0.02)
                for key, lo, hi in (("out", 11.0, 13.0), ("y", -3.0, 3.0), ("yaw", -85.0, 85.0), ("v",) + lim):
                    got, pad = (min(seen[key]), max(seen[key])), 0.03 * (hi - lo)
                    self.assertTrue(lo - 1e-9 <= got[0] <= lo + pad and hi - pad <= got[1] <= hi + 1e-9, (key, got))
                self.assertGreater(min(edge), 0.0)
                self.assertGreater(min(wall), 0.0)
                print("\n  %s: %d draws, shares %s; handover out %.2f..%.2f s, y %.2f..%.2f s, yaw %.1f..%.1f deg, v %.3f..%.3f "
                      "m/s; smallest distance to the bounds %.2f m, to a wall %.2f m"
                      % ((vehicle, total, {AD.KIND_NAMES[k]: round(x, 3) for k, x in share.items()})
                         + tuple(f(seen[k]) for k in ("out", "y", "yaw", "v") for f in (min, max)) + (min(edge), min(wall))))

    def test_env_reset_speed_and_route(self):
        """Through the real reset: the boat leaves along its bow at the drawn speed; no entry latch; the progress route starts
        at the actual start (arc 0) and nothing is paid for where the boat starts."""
        for vehicle in (SMALL, WAMV):
            with self.subTest(vehicle):
                n = 24
                env = make(vehicle, "f20n20h60", n)
                a = env._a11
                rows = [i for i in range(n) if a.row_kind[i] == AD.KIND_HANDOVER]
                self.assertGreater(len(rows), 5)
                self.assertEqual(a.inside_positions(list(range(n))), [])
                xy, yaw, _ = spawn(env)
                host, start0, yaw0, berths, heads = scene(env)
                state = env.robot.data.root_com_vel_w[:, :2].to(torch.float64)
                arc = a.progress_now()["progressed_m"]
                for i in rows:
                    v = float(torch.linalg.vector_norm(state[i]))
                    self.assertTrue(V[vehicle][0] - 1e-5 <= v <= V[vehicle][1] + 1e-5, v)
                    self.assertAlmostEqual(float(state[i, 0]), v * math.cos(float(yaw[i])), places=4)
                    self.assertAlmostEqual(float(state[i, 1]), v * math.sin(float(yaw[i])), places=4)
                    self.assertFalse(bool(env._jd_oracle.entered[i]))
                    self.assertEqual(int(a.segment[i]), 1)
                    self.assertGreater(float(torch.linalg.vector_norm(xy[i] - start0[i])), 1e-3)
                    self.assertLess(float((a.waypoints[i, 0] - xy[i]).abs().max()), pos_tol(env))
                    x, y = berth_frame(a.waypoints[i, 0].tolist(), heads[i])
                    opening = float(berths[i]["opening_x_m"])
                    own = math.hypot(opening - 2.0 * S[vehicle] - x, y) + 2.0 * S[vehicle] - opening
                    self.assertAlmostEqual(float(a.route_total[i]), own, places=6)
                    self.assertLess(abs(float(arc[i])), 2.0 * pos_tol(env))
                _, r, _, _, _ = env.step(torch.zeros(n, 2))
                first = [float(r.reshape(-1)[i]) for i in rows]
                self.assertLess(max(abs(x) for x in first), 0.5)
                print("\n  %s: %d handover rows through the reset, first-tick reward %.4f..%.4f"
                      % (vehicle, len(rows), min(first), max(first)))


class NeverOutsideTraining(unittest.TestCase):
    def check_formal(self, env):
        xy, yaw, vel = spawn(env)
        _, start0, yaw0, _, _ = scene(env)
        self.assertLess(float((xy - start0).abs().max()), pos_tol(env))
        self.assertLess(pos_tol(env), 0.01)
        self.assertLess(float(torch.sin(yaw - yaw0).abs().max()), 1e-5)
        self.assertEqual(float(vel.abs().max()), 0.0)

    def test_validation(self):
        for vehicle in (SMALL, WAMV):
            with self.subTest(vehicle):
                n = 16
                env = make(vehicle, "f0n0h100", n)                    # every training start is a handover start
                a = env._a11
                self.assertEqual(set(a.row_kind), {AD.KIND_HANDOVER})
                starts, mix_state = list(a.curr_starts), a.mix_rng.get_state()
                a.begin_validation()
                for _ in range(10):
                    env._journal_reset_idx(torch.arange(n))
                    self.assertEqual(set(a.row_kind), {AD.KIND_FULL})
                    self.check_formal(env)
                a.end_validation()
                self.assertEqual(a.curr_starts, starts)
                self.assertTrue(torch.equal(a.mix_rng.get_state(), mix_state))
                env._journal_reset_idx(torch.arange(n))
                self.assertEqual(set(a.row_kind), {AD.KIND_HANDOVER})

    def test_evaluation(self):
        """An evaluation has no dock curriculum: the variable, even when set, changes nothing (and scripts/eval_protocol.py
        refuses an ambient USVBENCH_* variable that is not allowed by name)."""
        for vehicle in (SMALL, WAMV):
            with self.subTest(vehicle):
                off = {k: v for k, v in ATTRS[vehicle].items()
                       if k not in ("dock_curriculum", "dock_promote_count", "dock_promote_by", "dock_promote_on")}
                seen = []
                for mode in (None, "f0n0h100"):
                    env = make(vehicle, mode, 8, attrs=off)
                    self.assertFalse(env._a11.start_mix)
                    self.assertIsNone(env._a11.handover_shares)
                    got = []
                    for _ in range(5):
                        env._journal_reset_idx(torch.arange(8))
                        self.check_formal(env)
                        got += [x.clone() for x in spawn(env)]
                    seen.append(got)
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(*seen)))


class Books(unittest.TestCase):
    def test_outcomes_apart(self):
        for vehicle in (SMALL, WAMV):
            with self.subTest(vehicle):
                n = 24
                env = make(vehicle, MIX, n)
                a = env._a11
                names = {AD.KIND_FULL: "formal", AD.KIND_NEAR: "near_door", AD.KIND_HANDOVER: "speed_handover"}
                self.assertEqual(set(a.start_code_book), set(names.values()))
                row = {k: a.row_kind.index(k) for k in names}
                base = type(a).__mro__[1]
                cases = ((1, "on_time", "success"), (2, "dangerous", "collision"), (3, "safe_failure", "timeout"))
                held = base.settle
                host, start0, yaw0, berths, heads = scene(env)
                try:
                    for kind, i in row.items():
                        for code, tier, end in cases:
                            a.row_kind[i] = kind
                            out = {"code": code, "tier": tier, "time_to_success_s": 20.0 if code == 1 else None}
                            base.settle = lambda self, rows, o=out, i=i: self.last_outcome.__setitem__(i, dict(o))
                            before = {c: dict(b) for c, b in a.start_code_book.items()}
                            hist = {k: len(v) for k, v in a.curr_success.items()}
                            a.settle([i])
                            for c, b in a.start_code_book.items():
                                delta = {k: b[k] - before[c][k] for k in ("success", "collision", "timeout", "other")}
                                self.assertEqual(delta, {k: int(c == names[kind] and k == end) for k in delta}, (c, kind))
                            # the next reset moves the outcome into the start kind's own history (the promotion's source)
                            a.curriculum_starts([i], start0[i:i + 1], yaw0[i:i + 1], [berths[i]], [heads[i]])
                            grown = {k: len(v) - hist[k] for k, v in a.curr_success.items()}
                            self.assertEqual({k for k, g in grown.items() if g}, {kind})
                            self.assertIs(a.curr_success[kind][-1], tier == "on_time")
                finally:
                    base.settle = held
                self.assertNotIn(AD.KIND_HANDOVER, a.own_kinds)       # the validation book never counts it

    def test_validation_book_ignores_handover(self):
        env = make(SMALL, "f0n0h100", 4)
        a = env._a11
        before, base = repr(a.book.summary()), type(a).__mro__[1]
        held = base.settle
        try:
            base.settle = lambda self, rows: self.last_outcome.__setitem__(0, {"code": 1, "tier": "on_time",
                                                                               "time_to_success_s": 20.0})
            a.settle([0])
        finally:
            base.settle = held
        env._journal_reset_idx(torch.arange(4))
        self.assertEqual(repr(a.book.summary()), before)
        self.assertEqual(a.start_code_book["speed_handover"]["success"], 1)

    def test_summary(self):
        for vehicle in (SMALL, WAMV):
            with self.subTest(vehicle):
                s = make(vehicle, MIX, 4)._a11.summary()
                rec = s["docking"]["curriculum"]["start_mix"]
                self.assertEqual((rec["env"], rec["share"]), ("USVBENCH_DOCK_START_MIX=" + MIX, 0.25))
                hand = rec["speed_handover"]
                self.assertEqual((hand["share"], hand["out_m"], hand["y_m"], hand["yaw_deg"]), (0.35, [11.0, 13.0], 3.0, 85.0))
                for have, want in zip(hand["speed_mps"], V[vehicle]):
                    self.assertAlmostEqual(have, want, places=9)
                self.assertEqual(s["docking"]["curriculum"]["kind_names"][AD.KIND_HANDOVER], "speed_handover_mix")
                self.assertEqual("vessel_scale" in s, vehicle == WAMV)
                if vehicle == WAMV:
                    self.assertEqual(s["vessel_scale"]["handover_speed_mps"]["small"], [1.5, 2.8])


class Preflight(unittest.TestCase):
    def test_plan(self):
        for vehicle in (SMALL, WAMV):
            with self.subTest(vehicle):
                for mode in (None, "off", "near20", "f60n10i30", "f70n30"):
                    self.assertNotIn("a11_dock_start_mix", pf(vehicle, mode)["a11"], mode)
                rec = pf(vehicle, MIX)["a11"]["a11_dock_start_mix"]
                self.assertEqual((rec["mode"], rec["percent"]), (MIX, {"formal": 40, "near_door": 25, "speed_handover": 35}))
                s, val = S[vehicle], rec["speed_handover"]["value"]
                for have, want in zip(val["out_m"] + [val["y_m"], val["yaw_deg"]] + val["speed_mps"],
                                      (11.0 * s, 13.0 * s, 3.0 * s, 85.0) + V[vehicle]):
                    self.assertAlmostEqual(have, want, places=8)
                print("\n  %s plan: %s" % (vehicle, val))

    def test_refusals(self):
        for vehicle, args in ((SMALL, WS.args()), (WAMV, WS.args("wamv", "on", 113250))):
            a = list(args)
            for flag in ("--a11-dock-curriculum", "--a11-dock-promote-by", "--a11-dock-promote-count", "--a11-dock-promote-on",
                         "--a11-dock-promote-min", "--a11-dock-promote-streak", "--a11-dock-validate-always",
                         "--a11-curriculum-validate-every"):
                k = a.index(flag)
                del a[k:k + 2]
            with Mix("f50n30h20"), self.assertRaises(TRAIN.TrainingRefusal) as e:       # it would silently do nothing
                H.preflight("journal:docking", "wamv" if vehicle == WAMV else "blueboat", a)
            self.assertIn("needs dock_curriculum formal", str(e.exception))
        with Mix("f50n30h20"), self.assertRaises(TRAIN.TrainingRefusal) as e:           # small-boat speeds on the big boat
            H.preflight("journal:docking", "wamv", WS.args("v1"))
        self.assertIn("needs vessel_scale on", str(e.exception))
        with self.assertRaises(A.A11Error) as e:
            make(WAMV, "f50n30h20", 2, attrs=dict(WS.FORMAL, kext_table="v1"))
        self.assertIn("needs vessel_scale on", str(e.exception))
        with Mix("f50n30h21"):                                                          # another task does not read it
            H.preflight("journal:reach", "blueboat", [])

    def test_installed(self):
        for vehicle in (SMALL, WAMV):
            with self.subTest(vehicle):
                plan = pf(vehicle, MIX)
                cfg = types.SimpleNamespace()
                A11T.configure(cfg, plan["a11"])

                def install(mode, p):
                    env = make(vehicle, mode, 2, attrs=dict(vars(cfg), referee_version="vnext"))
                    env.single_observation_space = H.FakeDict({"policy": H.FakeBox(shape=(44,))})
                    env.observation_space = H.FakeDict({"policy": H.FakeBox(shape=(2, 44))})
                    p["a11"]["obs_dim"] = p["a11"]["obs_base"] = None
                    return A11T.install_env(env, p, gym=H.FAKE_GYM)
                install(MIX, plan)
                for mode in ("f50n30h20", "f70n30", None):
                    with self.assertRaises(A11T.A11TrainerError) as e:
                        install(mode, plan)
                    self.assertIn("start mix", str(e.exception))
                with self.assertRaises(A11T.A11TrainerError):
                    install(MIX, pf(vehicle, "f70n30"))
                install("f70n30", pf(vehicle, "f70n30"))


if __name__ == "__main__":
    unittest.main(verbosity=2)