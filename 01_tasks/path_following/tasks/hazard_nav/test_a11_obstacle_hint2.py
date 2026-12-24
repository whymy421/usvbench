"""A11 rw_obstacle = hint2 (spec 21, controller 2026-11-27; the calibration's candidate S0.5 of
R/RESULT_obstacle_hint_calibration_20261127.md, implemented as analysed there for the B11 contrast training): CPU tests.

1. Formula layer (tasks/_shared/ppo_vnext_a11_terms.py): h = max(hint1's [max(0, 1 - d / (0.5 L))]^2, max over the
   detected disks of [max(0, 1 - tau_j / t_stop)]^2), tau_j = d_j / the closing speed of the hull's closest boundary
   point (own surge / sway + yaw rate x that point) towards disk j's centre, disks fixed; hint1's payment unchanged
   (0.75 x rise of the encounter's peak, new encounter once d > 1 L and h = 0, cap 2). Tensor = scalar reference on
   random geometry (both hulls, inside / outside, turning); hand cases; the payment stepper = its reference.
2. The REAL HazardNavEnv on the CPU stub (scripted motion = plumbing, not physics), with a script that also writes the
   yaw rate: every tick the env's tau / clearance / h equal the scalar reference recomputed from the env's own pose,
   COM velocity and yaw rate and its detected disks; the reward differs from tiers5 alone by exactly (old ray-log term
   taken out) - (the hint2 charge from the reference); hint2 starts charging earlier than hint1 on the same run; no
   obstacle near = bit-identical to tiers5 alone; the five tiers from the trainer's ACTUAL reward (every stage-3 reward
   switch on, rw_obstacle hint2, 10 Hz, 1/50, gamma vnext) stay inside the spec-4 intervals and ordered; 10 Hz and
   60 Hz give the same episode hint totals.
3. rw_obstacle old / vnext / hint1 and obs_frames 1 / 3 unchanged: bit-identical reward + observation digests before /
   after this change (R/OH_hint2_impl_20261127/bitident2_digest.py, 14 configurations; SPEC section 21).

Run: python -B tasks/hazard_nav/test_a11_obstacle_hint2.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import random
import sys
import types
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import test_a11_vnext_stage1 as ST1  # noqa: E402   (installs the stubs, loads the family)
import torch  # noqa: E402
import importlib  # noqa: E402

torch.set_num_threads(1)
S, FAM, T, A11T, A = ST1.S, ST1.FAM, ST1.T, ST1.A11T, ST1.A
TM = importlib.import_module(S.ROOT + "._shared.ppo_vnext_a11_terms")
import test_a11_vnext_stage3_wiring as W  # noqa: E402

DT = ST1.DT
BB, WV = "blueboat_v2", "wamv_vrx_v2_opt1"
HINT2_TERMS = ["--a11-rw-progress-amp", "vnext", "--a11-rw-progress-clawback", "on", "--a11-rw-time-cost", "vnext",
               "--a11-rw-obstacle", "hint2", "--a11-rw-astern", "vnext", "--a11-rw-circle", "on"]
FULL = ["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz",
        "10", "--a11-rw-scale", "vnext", "--budget-timesteps", "16000"] + HINT2_TERMS


def constants(vehicle):
    c = TM.vessel_constants(vehicle)
    return c["vertices_com"], c["hull_length_m"], c["stop_time_s"]


# ------------------------------------------------------------------ 1. formula layer
class Formula(unittest.TestCase):
    def test_switch_tables(self):
        self.assertEqual(A.SWITCHES["rw_obstacle"], ("old", "vnext", "hint1", "hint2"))
        self.assertEqual(A.DEFAULTS["rw_obstacle"], "old")
        self.assertEqual(A11T.STAGE3_VALUES["rw_obstacle"], ("old", "vnext", "hint1", "hint2"))
        self.assertEqual((TM.HINT2_TAU_STOP_MULTIPLE, TM.HINT2_CLOSING_EPS_MPS), (1.0, 1.0e-9))
        self.assertEqual((TM.HINT_ZONE_L, TM.HINT_PAY, TM.HINT_RESET_L, TM.HINT_CAP), (0.5, 0.75, 1.0, 2.0))
        sw = dict(A.read_switches(types.SimpleNamespace()), rw_obstacle="hint2")
        self.assertTrue(A.env_active(sw))
        self.assertNotEqual(A.combination_problems(sw), [])                 # tiers5 only (owner answer 8)
        self.assertEqual(A.combination_problems(dict(sw, rw_terminal="tiers5")), [])
        for carrier, tasks in A.CARRIED.items():
            for task in tasks:
                problems = A.family_problems(carrier, task, dict(sw, rw_terminal="tiers5"))
                self.assertEqual(problems == [], "rw_obstacle" in A.CARRIES[carrier], (carrier, task, problems))

    def test_constants_are_the_calibration_ones(self):
        """tau0 = t_stop (manoeuvre table stop_s at top speed) = oh_lib VES t_stop of the calibration."""
        _, L_bb, t_bb = constants(BB)
        _, L_wv, t_wv = constants(WV)
        self.assertAlmostEqual(t_bb, 0.8081965538534877, places=12)
        self.assertAlmostEqual(t_wv, 1.9297493313586451, places=12)
        self.assertAlmostEqual(L_bb, 1.200825846195221, places=9)
        self.assertAlmostEqual(L_wv, 5.377196119874436, places=9)

    def test_time_intensity(self):
        t = 0.8
        for tau, want in ((0.0, 1.0), (0.2, 0.5625), (0.4, 0.25), (0.8, 0.0), (5.0, 0.0), (math.inf, 0.0)):
            got = float(TM.hint2_time_intensity(torch.tensor([tau], dtype=torch.float64), t)[0])
            self.assertAlmostEqual(got, want, places=12)
            self.assertAlmostEqual(TM.hint2_intensity_ref([10.0], [tau], 1.2, t), want, places=12)

    def test_hand_cases(self):
        """BlueBoat at 2 m/s straight at a disk ahead; abeam disk passed at speed (not closing); turning in place
        next to a disk (the bow corner closes through the yaw rate)."""
        verts, L, t_stop = constants(BB)
        bow = max(v[0] for v in verts)
        # ahead on the centre line, surface 1.0 m ahead of the bow
        d, tau = TM.hint2_geometry_ref((bow + 1.0 + 0.3, 0.0), verts, 0.3, 2.0, 0.0, 0.0)
        self.assertAlmostEqual(d, 1.0, places=12)
        self.assertAlmostEqual(tau, 0.5, places=12)
        h = TM.hint2_intensity_ref([d], [tau], L, t_stop)
        self.assertAlmostEqual(h, (1.0 - 0.5 / t_stop) ** 2, places=12)
        self.assertEqual(TM.hint_intensity_ref(d, L), 0.0)                  # hint1 sees nothing yet (1.0 m > 0.6 m)
        # abeam (port), boat running straight ahead: closing speed 0 -> tau inf
        port = max(v[1] for v in verts)
        d, tau = TM.hint2_geometry_ref((0.0, port + 0.5 + 0.3), verts, 0.3, 2.0, 0.0, 0.0)
        self.assertAlmostEqual(d, 0.5, places=12)
        self.assertEqual(tau, math.inf)
        # moving away (astern) from the disk ahead: tau inf
        _, tau = TM.hint2_geometry_ref((bow + 1.3, 0.0), verts, 0.3, -1.0, 0.0, 0.0)
        self.assertEqual(tau, math.inf)
        # turning in place (r = +1 rad/s, CCW) with a disk off the starboard bow corner: the corner sweeps towards it
        corner = (bow, min(v[1] for v in verts))
        centre = (corner[0] + 0.2, corner[1] - 0.2 - 0.0)
        d, tau = TM.hint2_geometry_ref(centre, verts, 0.05, 0.0, 0.0, -1.0)
        self.assertTrue(0.0 < tau < math.inf, (d, tau))
        _, tau_other_way = TM.hint2_geometry_ref(centre, verts, 0.05, 0.0, 0.0, 1.0)
        self.assertEqual(tau_other_way, math.inf)
        # contact: tau 0, h 1
        d, tau = TM.hint2_geometry_ref((bow + 0.2, 0.0), verts, 0.3, 0.0, 0.0, 0.0)
        self.assertLess(d, 0.0)
        self.assertEqual(tau, 0.0)
        self.assertEqual(TM.hint2_intensity_ref([d], [tau], L, t_stop), 1.0)

    def test_tensor_equals_reference_random_geometry(self):
        rng = random.Random(11)
        for vehicle in (BB, WV):
            verts, L, t_stop = constants(vehicle)
            vt = torch.tensor(verts, dtype=torch.float64)
            n, m = 64, 5
            pts = torch.tensor([[[rng.uniform(-3, 3) * L, rng.uniform(-3, 3) * L] for _ in range(m)] for _ in range(n)],
                               dtype=torch.float64)
            radii = torch.tensor([[rng.uniform(0.05, 0.6) * L for _ in range(m)] for _ in range(n)],
                                 dtype=torch.float64)
            vel = torch.tensor([[rng.uniform(-1, 3), rng.uniform(-1, 1)] for _ in range(n)], dtype=torch.float64)
            r = torch.tensor([rng.uniform(-1.5, 1.5) if k % 3 else 0.0 for k in range(n)], dtype=torch.float64)
            detected = torch.tensor([[rng.random() < 0.7 for _ in range(m)] for _ in range(n)])
            clearance = TM.polygon_disk_clearance(pts, vt, radii)
            tau = TM.hint2_closing_time(pts, vt, clearance, vel, r)
            dmin = TM.min_detected_clearance(clearance, detected)
            h, h_tau = TM.hint2_intensity(dmin, tau, detected, L, t_stop)
            worst_d = worst_tau = worst_h = 0.0
            inside = infinite = 0
            for i in range(n):
                ds, taus = [], []
                for j in range(m):
                    d_ref, tau_ref = TM.hint2_geometry_ref(pts[i, j].tolist(), verts, float(radii[i, j]),
                                                           float(vel[i, 0]), float(vel[i, 1]), float(r[i]))
                    worst_d = max(worst_d, abs(d_ref - float(clearance[i, j])))
                    got = float(tau[i, j])
                    if math.isinf(tau_ref):
                        infinite += 1
                        self.assertTrue(math.isinf(got), (vehicle, i, j, got))
                    else:
                        worst_tau = max(worst_tau, abs(got - tau_ref) / max(1.0, tau_ref))
                    inside += int(d_ref <= 0.0)
                    if bool(detected[i, j]):
                        ds.append(d_ref)
                        taus.append(tau_ref)
                worst_h = max(worst_h, abs(TM.hint2_intensity_ref(ds, taus, L, t_stop) - float(h[i])))
            self.assertLess(worst_d, 1e-12)
            self.assertLess(worst_tau, 1e-12)
            self.assertLess(worst_h, 1e-12)
            self.assertGreater(inside, 0)
            self.assertGreater(infinite, 0)
            # h >= hint1's h everywhere (the max with the time zone)
            self.assertTrue(bool((h >= TM.hint_intensity(dmin, L)).all()))
            self.assertTrue(bool((h_tau <= h).all()))

    def test_payment_tensor_equals_reference(self):
        rng = random.Random(5)
        verts, L, t_stop = constants(BB)
        n, ticks = 6, 900
        hint = TM.ObstacleHint(n, L)
        hs = [[] for _ in range(n)]
        ds = [[] for _ in range(n)]
        dist = [rng.uniform(0.0, 3.0) for _ in range(n)]
        got = torch.zeros(n, ticks, dtype=torch.float64)
        for k in range(ticks):
            dist = [max(-0.05, x + rng.gauss(0.0, 0.04)) for x in dist]
            speed = [rng.uniform(-0.5, 3.0) for _ in range(n)]
            h_row = []
            for i in range(n):
                tau = 0.0 if dist[i] <= 0 else (dist[i] / speed[i] if speed[i] > 1e-9 else math.inf)
                h_row.append(TM.hint2_intensity_ref([dist[i]], [tau], L, t_stop))
                hs[i].append(h_row[-1])
                ds[i].append(dist[i])
            got[:, k] = hint.step(torch.tensor(h_row, dtype=torch.float64), torch.tensor(dist, dtype=torch.float64))
        for i in range(n):
            want = torch.tensor(TM.obstacle_hint_pay_ref(hs[i], ds[i], L), dtype=torch.float64)
            self.assertLess(float((got[i] - want).abs().max()), 1e-15)
        self.assertTrue(bool((hint.total <= TM.HINT_CAP + 1e-12).all()))
        # hint1's reference is the pay reference on hint1's h series (the refactor keeps both identical)
        series = ds[0]
        self.assertEqual(TM.obstacle_hint_ref(series, L),
                         TM.obstacle_hint_pay_ref([TM.hint_intensity_ref(d, L) for d in series], series, L))


# ------------------------------------------------------------------ 2. the real env (CPU stub)
class TurnScript(ST1.Script):
    """ST1.Script that also writes the yaw rate (plans return x, y, yaw, vx, vy, wz)."""

    def integrate(self, dt):
        data = self.robot.data
        pose = data.root_link_pose_w.clone()
        vel = data.root_com_vel_w.clone()
        for i in range(self.env.num_envs):
            self.sub[i] += 1
            t = self.sub[i] * self.dt
            scenario = self.env._journal_scenarios[i]
            lines = self.env._a11.lines[i] if getattr(self.env, "_a11", None) is not None else None
            x, y, yaw, vx, vy, wz = self.plans[i](t, scenario, lines)
            origin = self.env.scene.env_origins[i]
            pose[i, 0] = origin[0] + x
            pose[i, 1] = origin[1] + y
            pose[i, 3] = math.cos(0.5 * yaw)
            pose[i, 4:6] = 0.0
            pose[i, 6] = math.sin(0.5 * yaw)
            vel[i] = torch.tensor([vx, vy, 0.0, 0.0, 0.0, wz])
        data.root_link_pose_w = pose
        data.root_com_vel_w = vel


def plan_weave(speed, amp=0.5, freq=1.5):
    """Along the start->goal axis at ``speed`` while the bow weaves yaw = axis + amp sin(freq t) (yaw rate written)."""
    def f(t, sc, lines):
        s, g, d, u = ST1._axes(sc)
        r = speed * t
        yaw = math.atan2(u[1], u[0]) + amp * math.sin(freq * t)
        return s[0] + u[0] * r, s[1] + u[1] * r, yaw, u[0] * speed, u[1] * speed, amp * freq * math.cos(freq * t)
    return f


def plan_line6(speed):
    base = W.plan_line(speed)

    def f(t, sc, lines):
        return tuple(base(t, sc, lines)) + (0.0,)
    return f


def reference_tick(env):
    """(h, d_min, worst |clearance diff|, worst tau rel diff) recomputed from the env's pose / COM velocity / yaw rate
    and its detected disks with the scalar references."""
    a = env._a11
    detail = a.obstacle_detail
    pose = env.robot.data.root_link_pose_w[0].to(torch.float64)
    w, z = float(pose[3]), float(pose[6])
    yaw = math.atan2(2.0 * (w * z), 1.0 - 2.0 * z * z)
    vel = env.robot.data.root_com_vel_w[0].to(torch.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    u = c * float(vel[0]) + s * float(vel[1])
    v = -s * float(vel[0]) + c * float(vel[1])
    r = float(vel[5])
    verts = env._journal_vertices.to(torch.float64).tolist()
    ds, taus, worst_d, worst_tau = [], [], 0.0, 0.0
    centers = env.obstacle_centers[0].to(torch.float64)
    radii = env.obstacle_radii[0].to(torch.float64)
    for j in range(centers.shape[0]):
        if not bool(detail["detected"][0, j]):
            continue
        rx, ry = float(centers[j, 0]) - float(pose[0]), float(centers[j, 1]) - float(pose[1])
        point = (c * rx + s * ry, -s * rx + c * ry)
        d, tau = TM.hint2_geometry_ref(point, verts, float(radii[j]), u, v, r)
        worst_d = max(worst_d, abs(d - float(detail["clearance_m"][0, j])))
        got = float(detail["tau_s"][0, j])
        if math.isinf(tau) or math.isinf(got):
            worst_tau = max(worst_tau, 0.0 if math.isinf(tau) and math.isinf(got) else math.inf)
        else:
            worst_tau = max(worst_tau, abs(got - tau) / max(1.0, tau))
        ds.append(d)
        taus.append(tau)
    h = TM.hint2_intensity_ref(ds, taus, a.hull_length, a.stop_time)
    return h, (min(ds) if ds else math.inf), worst_d, worst_tau, r


class EnvDecomposition(unittest.TestCase):
    def run_pair(self, plan, script=TurnScript, ticks=1500):
        env = W.make_env("scatter", {"rw_terminal": "tiers5", "rw_obstacle": "hint2"})
        script(env, [plan])
        env.reset()
        base = W.make_env("scatter", {"rw_terminal": "tiers5"})
        script(base, [plan])
        base.reset()
        cfg = env.cfg
        hs, ds, charged = [], [], []
        worst = worst_d = worst_tau = worst_h = 0.0
        rates, code, led_ticks = [], None, 0
        for k in range(ticks):
            _, r1, te, tr, _ = env.step(torch.zeros(1, 2))
            _, r0, _, _, _ = base.step(torch.zeros(1, 2))
            if bool(te | tr):
                code = int(env.termination_reason[0])
                break
            h_ref, dmin_ref, wd, wt, yaw_rate = reference_tick(env)
            detail = env._a11.obstacle_detail
            worst_d, worst_tau = max(worst_d, wd), max(worst_tau, wt)
            worst_h = max(worst_h, abs(h_ref - float(detail["h"][0])))
            rates.append(abs(float(detail["yaw_rate"][0]) - yaw_rate))
            hs.append(float(detail["h"][0]))
            ds.append(float(detail["dmin"][0]))
            led_ticks += int(float(detail["h_tau"][0]) > TM.hint_intensity_ref(ds[-1], env._a11.hull_length))
            charge = TM.obstacle_hint_pay_ref(hs, ds, env._a11.hull_length)[-1]
            charged.append(charge)
            rays = env._ray_ranges_m()
            cap = cfg.safe_clearance_m + cfg.half_beam_m
            old = float(-cfg.reward_prox_scale * env.control_step_s
                        * torch.log(rays.clamp(cfg.prox_ray_floor_m, cap) / cap).mean(dim=-1)[0])
            worst = max(worst, abs(float(r1[0] - r0[0]) - (old - charge)))
        return env, dict(code=code, worst=worst, worst_d=worst_d, worst_tau=worst_tau, worst_h=worst_h,
                         rate_err=max(rates) if rates else 0.0, charged=charged, hs=hs, ds=ds, ticks=len(hs),
                         led_ticks=led_ticks)

    def test_straight_at_the_pillar(self):
        env, out = self.run_pair(plan_line6(2.0))
        self.assertEqual(out["code"], 2)                                    # the pillar
        self.assertLess(out["worst"], 2e-6)
        self.assertLess(out["worst_d"], 1e-9)
        self.assertLess(out["worst_tau"], 1e-9)
        self.assertLess(out["worst_h"], 1e-9)
        self.assertGreater(out["led_ticks"], 0)                             # the time zone led some ticks
        rec = env._a11.last_outcome[0]["obstacle_hint"]
        self.assertEqual(rec["variant"], "hint2")
        self.assertAlmostEqual(rec["charged"], env._a11.last_outcome[0]["stage3_terms_raw"]["obstacle"], places=12)
        self.assertGreater(rec["tau_led_charged"], 0.0)
        self.assertLessEqual(rec["tau_led_charged"], rec["charged"] + 1e-12)
        # hint1 on the same run starts charging later
        first2 = next(i for i, c in enumerate(out["charged"]) if c > 0)
        h1 = [TM.hint_intensity_ref(d, env._a11.hull_length) for d in out["ds"]]
        c1 = TM.obstacle_hint_pay_ref(h1, out["ds"], env._a11.hull_length)
        first1 = next(i for i, c in enumerate(c1) if c > 0)
        self.assertLess(first2, first1)
        print("\n  hint2 on scatter (2 m/s straight at the pillar): %d ticks before contact, first charge %.2f s before "
              "contact (hint1 on the same run %.2f s), charged before the contact tick %.3f (time-zone-led %.3f), "
              "worst |diff - want| %.2e, tau rel err %.1e"
              % (out["ticks"], (out["ticks"] - first2) * DT, (out["ticks"] - first1) * DT, sum(out["charged"]),
                 rec["tau_led_charged"], out["worst"], out["worst_tau"]))

    def test_weaving_approach_reads_the_yaw_rate(self):
        env, out = self.run_pair(plan_weave(1.5))
        self.assertLess(out["rate_err"], 1e-6)                              # the env reads the written yaw rate
        self.assertLess(out["worst"], 2e-6)
        self.assertLess(out["worst_tau"], 1e-9)
        self.assertLess(out["worst_h"], 1e-9)
        self.assertGreater(sum(out["charged"]), 0.0)
        print("\n  hint2 weaving approach (1.5 m/s, yaw 0.5 sin 1.5 t): %d ticks, code %s, charged %.3f, worst diff "
              "%.2e" % (out["ticks"], out["code"], sum(out["charged"]), out["worst"]))

    def test_no_obstacle_near_is_bit_identical(self):
        rs = []
        for attrs in ({"rw_terminal": "tiers5"}, {"rw_terminal": "tiers5", "rw_obstacle": "hint2"}):
            env, out = W.env_rewards("reach", attrs, [W.plan_line(1.5)], 600)
            rs.append(torch.stack(out))
        self.assertTrue(torch.equal(rs[0], rs[1]))

    def test_summary_names_the_rule(self):
        env = W.make_env("scatter", {"rw_terminal": "tiers5", "rw_obstacle": "hint2"})
        self.assertEqual(env._a11.summary()["stage3"]["obstacle_hint"], TM.HINT2_RULE)
        env1 = W.make_env("scatter", {"rw_terminal": "tiers5", "rw_obstacle": "hint1"})
        self.assertEqual(env1._a11.summary()["stage3"]["obstacle_hint"], TM.HINT_RULE)


class FiveTiersHint2(unittest.TestCase):
    """Spec 13 items 2, 3, 7 with every stage-3 reward switch on and rw_obstacle hint2: the discounted return
    recomputed from what PPO is fed falls inside the spec-4 interval of its tier, ordered, each term under its cap."""

    def test_tiers(self):
        reach = ST1.Pipeline("reach", [ST1.plan_go(0.6), ST1.plan_go(1.3), ST1.plan_stay(), ST1.plan_astern(5.0),
                                       ST1.plan_out_at(lambda lines: 30), W.plan_go_then_out(0.99), W.plan_spin(1.0)],
                             FULL)
        scatter = ST1.Pipeline("scatter", [ST1.plan_go_speed(2.0)], FULL)
        try:
            rewards, flags, outcome = reach.run_first_episodes()
            s_rewards, s_flags, s_outcome = scatter.run_first_episodes()
        finally:
            reach.close()
            scatter.close()
        rows = [(reach, rewards, flags, outcome, i, tier) for i, tier in
                enumerate(("on_time", "late", "safe_failure", "abnormal_timeout", "dangerous", "dangerous",
                           "abnormal_timeout"))] + [(scatter, s_rewards, s_flags, s_outcome, 0, "dangerous")]
        values = []
        print("\n  hint2, every stage-3 reward switch on (10 Hz, 1/50, gamma vnext):")
        for pipe, rw, fl, oc, row, tier in rows:
            o = oc[row]
            self.assertEqual(o["tier"], tier, o)
            full = A.discounted_return(rw[row], pipe.gamma) / pipe.scale()
            lo, hi = ST1.SPEC_INTERVALS[tier]
            terms = o["stage3_terms_raw"]
            print("    %-17s code %d return %8.3f  [%6.1f, %6.1f]  obstacle %.4f" % (tier, o["code"], full, lo, hi,
                                                                                   terms["obstacle"]))
            self.assertTrue(lo <= full <= hi, (tier, full))
            self.assertLessEqual(terms["obstacle"], TM.HINT_CAP + 1e-12)
            values.append(full)
        on_time, late, safe, abnormal, danger, far, spin, crash = values
        self.assertTrue(on_time > late > safe > max(abnormal, spin) > max(danger, far, crash))
        self.assertGreater(s_outcome[0]["stage3_terms_raw"]["obstacle"], 0.5)     # the pillar crash paid the hint
        self.assertEqual(s_outcome[0]["obstacle_hint"]["variant"], "hint2")


class TenVersusSixtyHint2(unittest.TestCase):
    def test_same_trajectory(self):
        """Same trajectories at 10 Hz and 60 Hz (gamma vnext at each rate): the episode hint totals are equal (the env
        charges per 60 Hz control tick in both) and the returns within 1 % (spec 13.8)."""
        out = {}
        for hz in ("10", "60"):
            args = ["--a11-rw-terminal", "tiers5", "--a11-gamma-rule", "vnext", "--a11-decision-hz", hz,
                    "--a11-rw-scale", "vnext", "--budget-timesteps", "16000" if hz == "10" else "96000"] + HINT2_TERMS
            pipe = ST1.Pipeline("scatter", [ST1.plan_go_speed(2.0), ST1.plan_go_speed(1.0)], args)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=60000)
                out[hz] = ([A.discounted_return(r, pipe.gamma) / pipe.scale() for r in rewards],
                           [o["stage3_terms_raw"]["obstacle"] for o in outcome], [o["tier"] for o in outcome])
            finally:
                pipe.close()
        self.assertEqual(out["10"][2], out["60"][2])
        for a, b in zip(out["10"][1], out["60"][1]):
            self.assertEqual(a, b)
        for a, b in zip(out["10"][0], out["60"][0]):
            self.assertLessEqual(abs(a - b), 0.01 * max(abs(a), abs(b)), (a, b))
        print("\n  hint2 10 Hz vs 60 Hz: hint totals %s vs %s; returns %s vs %s; tiers %s"
              % (out["10"][1], out["60"][1], ["%.4f" % v for v in out["10"][0]], ["%.4f" % v for v in out["60"][0]],
                 out["10"][2]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
