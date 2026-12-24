"""A11 stage 3: CPU tests of the per-step reward terms and observation normalisers (tasks/_shared/ppo_vnext_a11_terms.py;
spec reward_audit_20261112/SPEC_ppo_reward_v_next_20261125.md sections 3, 4, 5, 8, 11, 13, 15, 16).

These test the FORMULA LAYER (the module is not wired into any env yet). The spec-13 items that need the env and the
trainer (13.1 bit identity, 13.2 / 13.3 from the reward the trainer actually sends) are covered here only at the
formula level (marked 'formula level' below) and must be repeated after the wiring.

Run: python -B tasks/_shared/test_a11_vnext_stage3_terms.py   (CPU, 1 thread)
"""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
import random
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

torch.set_num_threads(1)
from tasks._shared import ppo_vnext_a11_terms as K  # noqa: E402

_spec = importlib.util.spec_from_file_location("_a11s3_journal_kernels", ROOT / "tasks" / "docking" / "journal_kernels.py")
JK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(JK)

DT = 1.0 / 60.0
TAU = 2.0 * math.pi
F64 = torch.float64
BB, WV = "blueboat_v2", "wamv_vrx_v2_opt1"
TIERS5 = {"on_time": 60.0, "late": 35.0, "safe_failure": -5.0, "abnormal_timeout": -25.0, "dangerous": -60.0}
SPEC4_INTERVALS = {"on_time": (37.0, 60.0), "late": (17.0, 35.0), "safe_failure": (-16.0, -4.0),
                   "abnormal_timeout": (-36.0, -20.0), "dangerous": (-71.0, -48.0)}


def t(x):
    return torch.as_tensor(x, dtype=F64)


class Constants(unittest.TestCase):
    def test_vessel_constants_match_spec_1_and_15(self):
        bb, wv = K.vessel_constants(BB), K.vessel_constants(WV)
        self.assertAlmostEqual(bb["stop_time_s"], 0.81, delta=0.005)          # spec 1: t_stop 0.81 / 1.93
        self.assertAlmostEqual(wv["stop_time_s"], 1.93, delta=0.005)
        self.assertAlmostEqual(bb["top_speed_mps"], 3.000, delta=0.001)       # spec 1: U 3.000 / 2.259
        self.assertAlmostEqual(wv["top_speed_mps"], 2.259, delta=0.001)
        self.assertAlmostEqual(bb["length_scale"], 1.0, places=9)             # spec 1: s 1 / 4.478
        self.assertAlmostEqual(wv["length_scale"], 4.478, delta=0.001)
        self.assertAlmostEqual(bb["hull_length_m"], 1.2008, delta=1e-4)       # stage 2 L
        self.assertAlmostEqual(wv["hull_length_m"], 5.3772, delta=1e-4)
        self.assertAlmostEqual(bb["r_max_rps"], 1.5825, delta=1e-4)           # manoeuvre table max in range
        self.assertAlmostEqual(wv["r_max_rps"], 0.3453, delta=1e-4)
        for c in (bb, wv):                                                     # polygon CCW (signed area > 0)
            v = c["vertices_com"]
            area = 0.5 * sum(v[i][0] * v[(i + 1) % len(v)][1] - v[(i + 1) % len(v)][0] * v[i][1]
                             for i in range(len(v)))
            self.assertGreater(area, 0.0)

    def test_switch_table(self):
        self.assertEqual(K.DEFAULTS3["rw_progress_amp"], "old")
        self.assertEqual(K.DEFAULTS3["obs_speed_norm"], "fixed2")
        self.assertEqual(K.DEFAULTS3["obs_yawrate_norm"], "fixed")
        with self.assertRaises(K.TermsError):
            K.check_switch3("rw_obstacle", "new")
        with self.assertRaises(K.TermsError):
            K.check_switch3("rw_unknown", "old")
        self.assertEqual(sum(v for k, v in K.CAPS.items()), K.CAP_TOTAL)       # spec 5: caps sum to 11


class Progress(unittest.TestCase):
    def test_fraction_clipped_spec_16_1(self):
        p = K.progress_fraction(t([12.0, 10.0, 5.0, 0.0, -1.0, math.inf]), t([10.0] * 6))
        self.assertEqual(p[:5].tolist(), [0.0, 0.0, 0.5, 1.0, 1.0])            # farther than the start -> 0, not < 0
        self.assertTrue(math.isnan(float(p[5])))
        for r in (12.0, 10.0, 5.0, 0.0, -1.0):
            self.assertEqual(K.progress_fraction_ref(r, 10.0), float(K.progress_fraction(t(r), t(10.0))))

    def test_clawback_and_telescoping_spec_3(self):
        gamma = 0.8 ** (1.0 / (60.0 * 45.53))                                  # reach BlueBoat order of magnitude
        rng = random.Random(3)
        phis = [0.0] + [min(20.0, max(0.0, 20.0 * k / 400.0 + rng.uniform(-0.3, 0.3))) for k in range(1, 401)]
        for clawback in (False, True):
            total, factor = 0.0, 1.0
            for k in range(400):
                end = k == 399
                r, _ = K.progress_reward_ref(phis[k], phis[k + 1], gamma, end, clawback)
                rt, _ = K.progress_reward(t(phis[k]), t(phis[k + 1]), gamma, torch.tensor(end), clawback)
                self.assertEqual(r, float(rt))
                total += factor * r
                factor *= gamma
            expect = 0.0 if clawback else gamma ** 400 * phis[400] - phis[0]
            self.assertAlmostEqual(total, expect, places=9)                    # clawback on: progress nets to 0

    def test_hold_merge_equals_one_ppo_step_spec_6(self):
        """6 ticks merged with gamma_tick^j = one PPO step's gamma Phi(end) - Phi(start) (10 Hz vs 60 Hz, formula
        level of spec 13.8 for the progress term)."""
        gamma_ppo = 0.8 ** (1.0 / (10.0 * 45.53))
        g = gamma_ppo ** (1.0 / 6.0)
        phis = [0.0, 0.3, 0.7, 0.71, 1.2, 1.9, 2.5]
        merged = sum(g ** j * K.progress_reward_ref(phis[j], phis[j + 1], g, False, True)[0] for j in range(6))
        self.assertAlmostEqual(merged, gamma_ppo * phis[6] - phis[0], places=12)

    def test_fallback_holds_phi_no_jump(self):
        r, after = K.progress_reward(t([5.0]), t([math.nan]), 0.999, torch.tensor([False]), True)
        self.assertEqual(float(after[0]), 5.0)
        self.assertAlmostEqual(float(r[0]), (0.999 - 1.0) * 5.0, places=12)


def _polygon(vehicle=BB):
    return torch.tensor(K.vessel_constants(vehicle)["vertices_com"], dtype=F64)


def _brute_tau(p, v, verts, r, horizon=30.0, step=1e-3):
    k = 0
    while k * step <= horizon:
        q = p + v * (k * step)
        if float(K.polygon_disk_clearance(q.view(1, 1, 2), verts, t([[r]]))[0, 0]) <= 0.0:
            return k * step
        k += 1
    return math.inf


class Obstacle(unittest.TestCase):
    def test_clearance_equals_journal_kernel(self):
        verts = _polygon()
        gen = torch.Generator().manual_seed(5)
        pts = (torch.rand((50, 2), generator=gen, dtype=F64) - 0.5) * 6.0
        rad = torch.rand((50,), generator=gen, dtype=F64) * 0.8 + 0.05
        xy = t([[0.7, -0.3]])
        yaw = t([0.6])
        world = xy.view(1, 1, 2) + torch.stack((math.cos(0.6) * pts[:, 0] - math.sin(0.6) * pts[:, 1],
                                                math.sin(0.6) * pts[:, 0] + math.cos(0.6) * pts[:, 1]), -1).view(1, 50, 2)
        mine = K.polygon_disk_clearance(K.to_body(world, xy, yaw), verts, rad.view(1, 50))[0]
        for j in range(50):                                                   # the kernel returns the min: one disk
            theirs = JK.polygon_circle_clearance(xy, yaw, verts, world[:, j:j + 1], rad.view(1, 50)[:, j:j + 1])
            self.assertAlmostEqual(float(mine[j]), float(theirs[0]), places=12)

    def test_contact_time_vs_brute_force(self):
        verts = _polygon()
        rng = random.Random(11)
        checked = finite = 0
        for _ in range(60):
            ang = rng.uniform(-math.pi, math.pi)
            dist = rng.uniform(1.0, 5.0)
            p = t([dist * math.cos(ang), dist * math.sin(ang)])
            aim = t([rng.uniform(-0.6, 0.6), rng.uniform(-0.5, 0.5)]) - p
            v = aim / torch.linalg.vector_norm(aim) * rng.uniform(0.3, 3.0)
            if rng.random() < 0.25:
                v = -v                                                        # moving away
            r = rng.uniform(0.1, 0.9)
            tau = float(K.hull_disk_contact_time(p.view(1, 1, 2), v.view(1, 1, 2), verts, t([[r]]))[0, 0])
            brute = _brute_tau(p, v, verts, r, horizon=12.0, step=5e-4)
            if math.isinf(brute):
                self.assertTrue(math.isinf(tau) or tau > 12.0 - 1e-3, (tau, brute))
            else:
                finite += 1
                self.assertLessEqual(tau, brute + 1e-9)                         # never later than the sampled hit
                self.assertGreater(tau, brute - 5e-4 - 1e-9)                    # within one sample before it
            checked += 1
        self.assertEqual(checked, 60)
        self.assertGreater(finite, 20)

    def test_contact_time_edge_cases(self):
        verts = _polygon()
        inside = K.hull_disk_contact_time(t([[[0.1, 0.0]]]), t([[[0.0, 0.0]]]), verts, t([[0.2]]))
        self.assertEqual(float(inside), 0.0)
        still = K.hull_disk_contact_time(t([[[3.0, 0.0]]]), t([[[0.0, 0.0]]]), verts, t([[0.2]]))
        self.assertTrue(math.isinf(float(still)))
        miss = K.hull_disk_contact_time(t([[[3.0, 3.0]]]), t([[[-1.0, 0.0]]]), verts, t([[0.2]]))
        self.assertTrue(math.isinf(float(miss)))                                # passes 3 m to the side

    def test_intensities_spec_5_2(self):
        ts = 0.81
        h = K.contact_intensity(t([0.0, ts, 2 * ts, 5.0, math.inf]), ts).tolist()
        self.assertEqual(h[0], 1.0)
        self.assertAlmostEqual(h[1], 0.25, places=12)
        self.assertEqual(h[2:], [0.0, 0.0, 0.0])
        e = K.edge_intensity(t([-0.1, 0.0, 0.1, 0.2, 1.0]), 1.0).tolist()
        self.assertAlmostEqual(e[0], 0.1, places=12)
        self.assertAlmostEqual(e[1], 0.1, places=12)
        self.assertAlmostEqual(e[2], 0.1 * 0.25, places=12)
        self.assertEqual(e[3:], [0.0, 0.0])
        self.assertAlmostEqual(float(K.edge_intensity(t(0.2 * 4.478 / 2.0), 4.478)), 0.025, places=12)  # band x s

    def test_max_not_sum_and_detection(self):
        verts = _polygon()
        com, yaw = t([[0.0, 0.0]]), t([0.0])
        vel = t([[1.5, 0.0]])
        one = t([[[4.0, 0.9]]])
        two = t([[[4.0, 0.9], [4.0, -0.9]]])                                    # a narrow gate: both sides
        r1, r2 = t([[0.3]]), t([[0.3, 0.3]])
        h1, _ = K.obstacle_intensity(com, yaw, vel, verts, one, r1, torch.zeros(1, 1, 2, dtype=F64),
                                     torch.ones(1, 1, dtype=torch.bool), 0.81, 1.0)
        h2, d2 = K.obstacle_intensity(com, yaw, vel, verts, two, r2, torch.zeros(1, 2, 2, dtype=F64),
                                      torch.ones(1, 2, dtype=torch.bool), 0.81, 1.0)
        self.assertEqual(float(h1), float(h2))                                  # max, not the sum of both sides
        hn, _ = K.obstacle_intensity(com, yaw, vel, verts, two, r2, torch.zeros(1, 2, 2, dtype=F64),
                                     torch.zeros(1, 2, dtype=torch.bool), 0.81, 1.0)
        self.assertEqual(float(hn), 0.0)                                         # undetected obstacles do not count
        self.assertTrue(bool((d2["h_per_obstacle"] >= 0).all()) and bool((d2["h_per_obstacle"] <= 1).all()))

    def test_first_hit_mask_matches_ray_kernel(self):
        gen = torch.Generator().manual_seed(9)
        n, m, rays = 4, 7, 36
        origins = torch.zeros(n, 2, dtype=F64)
        centers = (torch.rand((n, m, 2), generator=gen, dtype=F64) - 0.5) * 30.0
        radii = torch.rand((n, m), generator=gen, dtype=F64) * 1.5 + 0.2
        active = torch.rand((n, m), generator=gen) > 0.2
        yaw = torch.zeros(n, dtype=F64)
        angles = JK.fan_angles(yaw, rays)
        dirs = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
        mask = K.first_hit_mask(origins, dirs, centers, radii, 10.0, active)
        ranges = JK.ray_circle_ranges(origins, angles, centers, radii, 10.0, active)
        for i in range(n):
            for j in range(m):
                solo = JK.ray_circle_ranges(origins[i:i + 1], angles[i:i + 1], centers[i:i + 1, j:j + 1],
                                            radii[i:i + 1, j:j + 1], 10.0, active[i:i + 1, j:j + 1])[0]
                first = bool(((solo < 10.0) & (solo == ranges[i])).any())
                self.assertEqual(bool(mask[i, j]), first, (i, j))
        # occlusion: a disk directly behind another on the only ray toward it is not seen
        c = t([[[3.0, 0.0], [6.0, 0.0]]])
        rr = t([[0.5, 0.5]])
        one_ray = t([[[1.0, 0.0]]])
        occ = K.first_hit_mask(torch.zeros(1, 2, dtype=F64), one_ray, c, rr, 10.0, torch.ones(1, 2, dtype=torch.bool))
        self.assertEqual(occ.tolist(), [[True, False]])


class Astern(unittest.TestCase):
    U, L = 3.0, 1.2008

    def run_ref(self, ug, uw, seconds):
        d, hs = 0.0, []
        for _ in range(int(round(seconds / DT))):
            d, h = K.astern_step_ref(d, ug, uw, self.U, self.L, DT)
            hs.append(h)
        return d, hs

    def test_spec_13_5(self):
        d, hs = self.run_ref(0.8, 0.8, 5.0)                     # coasting forward while braking astern: u > 0
        self.assertEqual((d, max(hs)), (0.0, 0.0))
        d, hs = self.run_ref(-0.5, 0.2, 5.0)                    # pushed back by a current: water surge > 0
        self.assertEqual((d, max(hs)), (0.0, 0.0))
        d, hs = self.run_ref(-0.6, -0.6, 3.0)                   # real astern: free until 0.5 L, then charged
        rate = 0.6 - 0.03 * self.U
        free_ticks = sum(1 for h in hs if h == 0.0)
        self.assertEqual(free_ticks, math.floor(0.5 * self.L / (rate * DT)))  # D crosses 0.5 L after this many ticks
        self.assertAlmostEqual(max(hs), rate / self.U, places=12)
        self.assertAlmostEqual(d, rate * 3.0, places=9)

    def test_tensor_equals_reference(self):
        rng = random.Random(4)
        d_t, d_r = t([0.0]), 0.0
        for _ in range(600):
            ug, uw = rng.uniform(-1.5, 1.0), rng.uniform(-1.5, 1.0)
            d_t, h_t = K.astern_step(d_t, t([ug]), t([uw]), self.U, self.L, DT)
            d_r, h_r = K.astern_step_ref(d_r, ug, uw, self.U, self.L, DT)
            self.assertEqual(float(h_t[0]), h_r)
        self.assertAlmostEqual(float(d_t[0]), d_r, places=9)


class Circle(unittest.TestCase):
    L = 1.2008

    def play(self, yaws, prog, spawn):
        term = K.CircleTerm(1, self.L)
        term.reset(torch.tensor([0]), spawn)
        out = [float(term.step(t([p]), t([y]))[0]) for y, p in zip(yaws, prog)]
        self.assertEqual(out, K.circle_h_ref(yaws, prog, self.L, spawn_yaw=spawn))
        return out

    def test_spec_13_6(self):
        n = 600
        uturn = [math.pi * min(1.0, k / 90.0) for k in range(1, n + 1)]          # 180 deg start U-turn
        self.assertEqual(max(self.play(uturn, [0.0] * n, 0.0)), 0.0)
        half = [math.pi * min(1.0, k / 300.0) for k in range(1, n + 1)]          # half way round a pillar
        self.assertEqual(max(self.play(half, [0.0] * n, 0.0)), 0.0)
        spin = [TAU * 2.2 * k / n for k in range(1, n + 1)]                     # two turns in place
        h = self.play(spin, [0.0] * n, 0.0)
        first = h.index(1.0)
        self.assertTrue(all(v == 0.0 for v in h[:first]) and all(v == 1.0 for v in h[first:]))
        self.assertAlmostEqual(spin[first], TAU, delta=TAU * 2.2 / n + 1e-12)
        moving = self.play(spin, [3.0 * self.L * k / n * 10 for k in range(1, n + 1)], 0.0)   # spinning while
        self.assertEqual(max(moving), 0.0)                                       # making progress: reset each 0.5 L

    def test_excluded_rows(self):
        term = K.CircleTerm(2, self.L)
        term.reset(torch.tensor([0, 1]), 0.0)
        h = None
        for k in range(1, 500):
            h = term.step(t([0.0, 0.0]), t([TAU * 2 * k / 400] * 2), excluded=torch.tensor([False, True]))
        self.assertEqual(h.tolist(), [1.0, 0.0])


class Caps(unittest.TestCase):
    def test_each_term_at_most_its_cap_spec_13_7(self):
        t_ext = 45.53
        ticks = int(math.ceil(t_ext / DT - 1e-9))
        for name, cap in K.CAPS.items():
            if name in ("sk_window", "dock_entry"):
                continue
            total = sum(K.step_charge(cap, 1.0, DT, t_ext) for _ in range(ticks))
            self.assertLessEqual(total, cap * (1.0 + DT / t_ext) + 1e-12, name)  # one tick over at most
            self.assertAlmostEqual(total, cap, delta=cap * DT / t_ext + 1e-12)

    def test_sk_window_and_dock_entry_spec_11(self):
        radius = 2.0
        total = 0.0
        failed_any = False
        succeeded_at = None
        a = 10.0
        for k in range(int(100 / DT)):
            now = k * DT
            c, f, s = K.sk_window_step(t([now]), t([a]), t([radius * 2.0]), radius, DT)  # always outside (r=2R)
            total += float(c[0])
            failed_any |= bool(f[0])
        self.assertTrue(failed_any)                                              # leaving in the window = failure
        total = 0.0
        for k in range(int(100 / DT)):
            now = k * DT
            c, f, s = K.sk_window_step(t([now]), t([a]), t([radius]), radius, DT)            # on the rim: h = 1
            total += float(c[0])
            self.assertFalse(bool(f[0]))
            if bool(s[0]) and succeeded_at is None:
                succeeded_at = now
        self.assertAlmostEqual(total, 2.0, delta=2.0 * DT / 60.0 + 1e-9)          # cap 2 over the 60 s window
        self.assertAlmostEqual(succeeded_at, a + 80.0, delta=DT + 1e-9)
        c, f, s = K.sk_window_step(t([50.0]), t([math.nan]), t([0.0]), radius, DT)
        self.assertEqual((float(c[0]), bool(f[0]), bool(s[0])), (0.0, False, False))
        d = K.dock_entry_charge(t([0.5, 0.75, 1.125, 1.5, 3.0]), 3.0).tolist()
        self.assertEqual(d[0], 0.0)
        self.assertEqual(d[1], 0.0)
        self.assertAlmostEqual(d[2], 0.25, places=12)
        self.assertEqual(d[3:], [1.0, 1.0])

    def test_offline(self):
        h = K.offline_h(t([0.0, 1.0, 2.0, 5.0, 5.0]), 2.0, in_corridor=torch.tensor([False] * 4 + [True])).tolist()
        self.assertEqual(h, [0.0, 0.25, 1.0, 1.0, 0.0])


class Ordering(unittest.TestCase):
    """Formula level of spec 4 / 13.2 / 13.3: constructed episodes, reward = progress (clawback on) + every hazard_nav
    per-step term at its WORST (h = 1 for the whole episode: time 2, obstacle 2, astern 2, circle 1) + the tier, at the
    60 Hz tick with gamma_tick from spec 6. Not the trainer's reward (the wiring is not done)."""

    def episode(self, ticks, phis, tier, t_ext, gamma):
        total, factor = 0.0, 1.0
        per_step = sum(K.step_charge(K.CAPS[n], 1.0, DT, t_ext) for n in ("time", "obstacle", "astern", "circle"))
        for k in range(ticks):
            end = k == ticks - 1
            r, _ = K.progress_reward_ref(phis[k], phis[k + 1], gamma, end, True)
            r -= per_step
            if end:
                r += TIERS5[tier]
            total += factor * r
            factor *= gamma
        return total

    def test_tiers_inside_spec_4_intervals(self):
        t_std, t_ext, t_ext_max = 21.0, 37.5, 45.53
        gamma = 0.8 ** (1.0 / (t_ext_max * 60.0))
        out = {}
        n_std, n_ext = int(round(t_std / DT)), int(math.ceil(t_ext / DT - 1e-9))
        ramp = lambda n, frac=1.0: [20.0 * frac * min(1.0, k / n) for k in range(n + 1)]  # noqa: E731
        out["on_time (slowest)"] = ("on_time", self.episode(n_std, ramp(n_std), "on_time", t_ext, gamma))
        out["late (fastest)"] = ("late", self.episode(n_std + 1, ramp(n_std + 1), "late", t_ext, gamma))
        out["late (slowest)"] = ("late", self.episode(n_ext, ramp(n_ext), "late", t_ext, gamma))
        out["safe failure (stops at 90 %)"] = ("safe_failure", self.episode(n_ext, ramp(n_ext // 2, 0.9) +
                                                                            [18.0] * (n_ext - n_ext // 2),
                                                                            "safe_failure", t_ext, gamma))
        out["abnormal (90 %)"] = ("abnormal_timeout", self.episode(n_ext, ramp(n_ext, 0.9), "abnormal_timeout",
                                                                   t_ext, gamma))
        out["dangerous (last tick, 99 %)"] = ("dangerous", self.episode(n_std, ramp(n_std, 0.99), "dangerous",
                                                                        t_ext, gamma))
        for name, (tier, value) in out.items():
            lo, hi = SPEC4_INTERVALS[tier]
            self.assertTrue(lo <= value <= hi, "%s: %.3f not in [%g, %g]" % (name, value, lo, hi))
        print("\n  formula-level returns:", ", ".join("%s %.2f" % (k, v[1]) for k, v in out.items()))


class Observation(unittest.TestCase):
    def test_divisors_and_features(self):
        self.assertEqual(K.speed_divisor("fixed2", 3.0), 2.0)
        self.assertEqual(K.speed_divisor("vessel_top", 3.0), 3.0)
        self.assertEqual(K.yaw_rate_divisor("fixed", 1.0, 1.58), 1.0)
        self.assertEqual(K.yaw_rate_divisor("vessel_rmax", 1.0, 1.58), 1.58)
        meas = t([[2.6, -0.4, 1.3], [-3.0, 0.1, -0.2]]).to(torch.float32)
        old = (torch.clamp(meas[:, 0:1] / 2.0, min=-1.0, max=1.0), torch.clamp(meas[:, 1:2] / 2.0, min=-1.0, max=1.0),
               torch.clamp(meas[:, 2:3] / 1.0, min=-1.0, max=1.0))             # HazardNavEnv._body_motion_observation
        new = K.body_motion_features(meas, K.speed_divisor("fixed2", 3.0), K.yaw_rate_divisor("fixed", 1.0, 1.58))
        for a, b in zip(old, new):
            self.assertTrue(torch.equal(a, b))                                 # old divisors: identical bits
        top = K.body_motion_features(meas, 3.0, 1.58)
        self.assertAlmostEqual(float(top[0][0]), 2.6 / 3.0, places=6)          # no longer saturated at 2.6 m/s
        self.assertEqual(float(old[0][0]), 1.0)                                # the old one is (2.6 / 2.0 > 1)

    def test_sk_timer(self):
        f = K.sk_timer_feature(t([5.0, 50.0, 90.0]), t([math.nan, 10.0, 10.0])).tolist()
        self.assertEqual(f, [-1.0, 0.5, 1.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
