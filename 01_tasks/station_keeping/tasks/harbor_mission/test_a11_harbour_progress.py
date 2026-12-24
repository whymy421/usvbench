"""A11 v6, spec 18 (2026-11-26 night): the harbour progress p (tasks/harbor_mission/a11_harbour.py) and spec 17 on the
family engine (tasks/_shared/a11_family.py). CPU tests.

The REAL HarborMissionEnv on its CPU fixture (harbour_journal_fixtures; scripted motion = plumbing, not physics), the
REAL preflight and trainer pieces (scripts/a11_family_test_support.py). Every return of the tier / wait / reverse tests
is recomputed FROM THE REWARDS THE SKRL-LIKE RECORDER RECEIVES (= what PPO is fed). Comparisons of two trajectories
always use the SAME row of two pipelines with the same row count (= the same scenario key, the same layout).

Run: python -B tasks/harbor_mission/test_a11_harbour_progress.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import torch  # noqa: E402

torch.set_num_threads(1)
import harbour_journal_fixtures as F  # noqa: E402

F.install_isaaclab_stubs()
import a11_family_test_support as H  # noqa: E402

A = F.load("_shared.ppo_vnext_a11")
TM = F.load("_shared.ppo_vnext_a11_terms")
AH = F.load("harbor_mission.a11_harbour")
hj = F.hj
DT = H.CONTROL_DT
TASK = "journal:harbour_mission"
HOLD_S = 5.0
PROGRESS = ["--a11-rw-progress-amp", "vnext", "--a11-rw-progress-clawback", "on"]
SKELETON = ["--a11-rw-time-cost", "vnext", "--a11-rw-obstacle", "vnext", "--a11-rw-astern", "vnext",
            "--a11-rw-circle", "on"]
EVENT = ["--a11-rw-astern-event", "vnext"]
FULL = H.FULL_BASE + PROGRESS + SKELETON + EVENT
CAPS = {"time": 2.0, "obstacle": 2.0, "astern": 2.0, "circle": 1.0}


# ------------------------------------------------------------------ scripted tracks (env-local frame)
class Track:
    """Piecewise motion: go along points at a speed, wait, move astern / ahead along the current heading."""

    def __init__(self, x, y, yaw):
        self.pieces = []                       # (t0, t1, fn(t) -> (x, y, yaw, vx, vy))
        self.t, self.x, self.y, self.yaw = 0.0, float(x), float(y), float(yaw)

    def go(self, points, speed):
        pts = [(self.x, self.y)] + [tuple(map(float, p)) for p in points]
        pts = [p for k, p in enumerate(pts) if k == 0 or math.hypot(p[0] - pts[k - 1][0], p[1] - pts[k - 1][1]) > 0]
        length = H.polyline_length(pts)
        if length <= 0.0:
            return self
        t0 = self.t
        self.pieces.append((t0, t0 + length / speed, lambda t, pts=pts, t0=t0: H.polyline_motion(pts, speed, t - t0)))
        a, b = pts[-2], pts[-1]
        self.t += length / speed
        self.x, self.y, self.yaw = b[0], b[1], math.atan2(b[1] - a[1], b[0] - a[0])
        return self

    def wait(self, seconds):
        x, y, yaw, t0 = self.x, self.y, self.yaw, self.t
        self.pieces.append((t0, t0 + seconds, lambda t: (x, y, yaw, 0.0, 0.0)))
        self.t += seconds
        return self

    def straight(self, metres, speed):
        """Along the current heading: metres > 0 ahead, < 0 astern (bow unchanged), at |speed|."""
        x, y, yaw, t0 = self.x, self.y, self.yaw, self.t
        sign = 1.0 if metres >= 0 else -1.0
        c, s = math.cos(yaw), math.sin(yaw)
        v = sign * abs(speed)
        self.pieces.append((t0, t0 + abs(metres) / abs(speed),
                            lambda t: (x + c * v * (t - t0), y + s * v * (t - t0), yaw, c * v, s * v)))
        self.t += abs(metres) / abs(speed)
        self.x, self.y = x + c * metres, y + s * metres
        return self

    def at(self, t):
        for t0, t1, fn in self.pieces:
            if t < t1:
                return fn(t)
        return self.x, self.y, self.yaw, 0.0, 0.0


def plan(build):
    def f(t, info):
        if "track" not in info:
            env, i = info["env"], info["row"]
            layout = env._jlayouts[i]
            witness = [tuple(map(float, v)) for v in layout.witness.vertices_m]
            lines = env._a11.lines[i] if env._a11 is not None else None
            track = Track(info["start"][0], info["start"][1], info["yaw"])
            info["track"] = build(track, witness, lines, layout)
        return info["track"].at(t)
    return f


def witness_speed(witness, lines, fraction, lost_s=0.0, extra_m=0.0):
    """The speed reaching the berth centre at fraction x (T_std - hold) (then the 5 s hold), after lost_s seconds."""
    return (H.polyline_length(witness) + extra_m) / (fraction * (lines["standard_time_s"] - HOLD_S) - lost_s)


def plan_witness(fraction):
    return plan(lambda tr, w, lines, lay: tr.go(w[1:], witness_speed(w, lines, fraction)))


def plan_astern_then_witness(seconds, speed, fraction):
    def build(tr, w, lines, lay):
        tr.straight(-speed * seconds, speed)
        return tr.go(w[1:], witness_speed(w, lines, fraction, lost_s=seconds, extra_m=speed * seconds))
    return plan(build)


def plan_wait_then_cross(wait_s, fraction=0.6):
    """Along the witness to the transit field entry (the witness vertex at field_start_x), wait, then on."""
    def build(tr, w, lines, lay):
        fs = float(lay.params["field_start_x_m"])
        k = next(j for j, v in enumerate(w) if abs(v[0] - fs) < 1e-9)
        speed = witness_speed(w, lines, fraction)
        return tr.go(w[1:k + 1], speed).wait(wait_s).go(w[k + 1:], speed)
    return plan(build)


def plan_rush_straight(speed=2.5):
    """'Rush': straight along the gate axis (y = 0) through the transit field (its blocker sits on the axis)."""
    return plan(lambda tr, w, lines, lay: tr.go([(0.0, 0.0), (float(lay.goal[0]), 0.0)], speed))


def plan_reverse_at(x_stop, metres, speed=0.6, fraction=0.6):
    """Along the witness to the first point at x = x_stop (fraction of the transit leg), then ``metres`` astern and
    back ahead at ``speed`` (metres = 0: wait for the same time instead), then on to the berth."""
    def build(tr, w, lines, lay):
        pts, rest = [], []
        for a, b in zip(w[:-1], w[1:]):
            if rest:
                rest.append(b)
            elif a[0] <= x_stop <= b[0] and b[0] > a[0]:
                f = (x_stop - a[0]) / (b[0] - a[0])
                stop = (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
                pts.append(stop)
                rest.append(b)
            else:
                pts.append(b)
        v = witness_speed(w, lines, fraction, lost_s=2.0 * 1.5 / speed)
        tr.go(pts, v)
        if metres > 0.0:
            tr.straight(-metres, speed).straight(metres, speed)
        else:
            tr.wait(2.0 * 1.5 / speed)
        return tr.go(rest, v)
    return plan(build)


# ------------------------------------------------------------------ env helpers
def make_cfg(n, attrs=None, vessel="blueboat_v2"):
    cfg = F.journal_cfg(vessel, num_envs=n)
    for key, value in (attrs or {}).items():
        setattr(cfg, key, value)
    return cfg


def make(cfg, vessel="blueboat_v2"):
    spec = F.vehicles_v2.get_vehicle_v2(vessel)
    F.FakeRigidObject.MASS = spec.mass_kg
    F.FakeRigidObject.INERTIA = spec.inertia_com_kg_m2
    return F.env_module().HarborMissionEnv(cfg)


def build(n):
    def f(blk):
        cfg = make_cfg(n)
        H.A11T.configure(cfg, blk)
        return make(cfg)
    return f


def ref_geometry(layout, spawn_phase=0):
    """Independent spec-18 geometry of a layout (python floats): legs (target kind, data), reference lengths."""
    gates = hj.gate_table(layout)
    sx, sy, _ = hj.spawn_pose(layout, spawn_phase)
    mids = [tuple(map(float, gates["midpoints"][k])) for k in range(3)]
    nrms = [tuple(map(float, gates["normals"][k])) for k in range(3)]
    halves = [float(gates["half_widths"][k]) for k in range(3)]
    berth = tuple(float(v) for v in layout.extras["berth"]["center_xy"])
    pts = [(sx, sy)] + mids + [berth]
    ref = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])]
    return {"spawn": (sx, sy), "mids": mids, "nrms": nrms, "halves": halves, "berth": berth, "ref": ref}


def seg_dist(p, mid, nrm, half):
    tx, ty = -nrm[1], nrm[0]
    a = (mid[0] - half * tx, mid[1] - half * ty)
    b = (mid[0] + half * tx, mid[1] + half * ty)
    ex, ey = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / (ex * ex + ey * ey)))
    return math.hypot(p[0] - (a[0] + t * ex), p[1] - (a[1] + t * ey))


class RefProgress:
    """Scalar spec-18 p of one row from the oracle's own pass records (gate_times, transit_time, success)."""

    def __init__(self, geo):
        self.geo = geo
        total = sum(geo["ref"])
        self.w = [r / total for r in geo["ref"]]
        self.lo = [sum(self.w[:k]) for k in range(4)]
        self.leg = 0
        self.d0 = self.dist(geo["spawn"], 0)

    def dist(self, p, leg):
        g = self.geo
        if leg <= 2:
            return seg_dist(p, g["mids"][leg], g["nrms"][leg], g["halves"][leg])
        return math.hypot(p[0] - g["berth"][0], p[1] - g["berth"][1])

    def step(self, p, oracle, i):
        gt = oracle.gate_times[i]
        if bool(oracle.success[i]):
            leg = 4
        elif not math.isnan(float(oracle.transit_time[i])):
            leg = 3
        elif not math.isnan(float(gt[1])):
            leg = 2
        elif not math.isnan(float(gt[0])):
            leg = 1
        else:
            leg = 0
        if leg == 4:
            self.leg = 4
            return 1.0
        d = self.dist(p, leg)
        if leg != self.leg:
            self.leg, self.d0 = leg, max(d, 1e-9)
        q = min(1.0, max(0.0, 1.0 - d / self.d0))
        share = 1.0 - AH.HOLD_FRACTION if leg == 3 else 1.0
        return min(1.0, max(0.0, self.lo[leg] + self.w[leg] * share * q))


def local_xy(env, i):
    p = env.robot.data.root_link_pose_w[i, :2].double() - env.scene.env_origins[i, :2].double()
    return float(p[0]), float(p[1])


# ------------------------------------------------------------------ tests
class Preflight(unittest.TestCase):
    def test_progress_now_carried(self):
        plan_ = H.preflight(TASK, "blueboat", FULL)
        sw = plan_["a11"]["switches"]
        self.assertEqual((sw["rw_progress_amp"], sw["rw_progress_clawback"], sw["rw_astern_event"]),
                         ("vnext", "on", "vnext"))
        H.preflight(TASK, "wamv", ["--a11-rw-progress-amp", "vnext"])              # amp alone: no tiers5 needed
        for extra in (["--a11-rw-terminal", "tiers5", "--a11-rw-offline", "on"],
                      ["--a11-rw-terminal", "tiers5", "--a11-rw-dock-entry", "on"],
                      ["--a11-rw-astern-event", "vnext"]):                         # spec 17.6: tiers5 only
            with self.assertRaises(H.T.TrainingRefusal, msg=str(extra)):
                H.preflight(TASK, "blueboat", extra)


class ProgressShape(unittest.TestCase):
    """Spec 18.1-18.4 on the env (no trainer): p from the env equals the test's independent scalar p tick for tick;
    leg switches happen exactly on the oracle's pass ticks with p = the interval boundary; along the witness p never
    decreases and moves at most one tick of motion per tick; the berth's last 20 % comes only with the success."""

    def test_shape_along_the_witness(self):
        g = 0.99999
        env = make(make_cfg(2, {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", A.PROGRESS_GAMMA_FIELD: g}))
        H.Script(env, [plan_witness(0.6), plan_witness(1.3)])
        env.reset()
        a = env._a11
        refs = [RefProgress(ref_geometry(env._jlayouts[i])) for i in range(2)]
        for i in range(2):
            self.assertEqual(float(env._oracle.tol[i, 3]), HOLD_S)            # the task's hold = spec 18.4's 5 s
            for k in range(4):
                self.assertAlmostEqual(float(a.hb_w[i, k]), refs[i].w[k], places=12)
        done, prev, worst, switches, jumps, hold_p = [False, False], [0.0, 0.0], [0.0, 0.0], [[], []], [], [[], []]
        speeds = [None, None]
        last_leg = [0, 0]
        for tick in range(1, 6000):
            _, _, te, tr, _ = env.step(torch.zeros(2, 2))
            for i in range(2):
                if done[i]:
                    continue
                if bool(te[i] | tr[i]):                   # the row was reset inside this step (success expected)
                    done[i] = True
                    o = a.last_outcome[i]
                    self.assertTrue(o["success"], o)
                    switches[i].append((tick, last_leg[i], 4, None))
                    continue
                p_env = float(a.p_now[i])
                p_ref = refs[i].step(local_xy(env, i), env._oracle, i)
                self.assertAlmostEqual(p_env, p_ref, places=9)                   # the independent scalar p
                leg = int(a.hb_leg[i])
                if leg != last_leg[i]:
                    switches[i].append((tick, last_leg[i], leg, p_env))
                    if leg < 4:
                        self.assertAlmostEqual(p_env, float(a.hb_lo[i, leg]), places=12)   # 18.3: the boundary
                        jumps.append(abs(p_env - prev[i]))
                    last_leg[i] = leg
                if leg == 3 and float(a.hb_d_now[i]) < 1e-3:
                    hold_p[i].append((p_env, float(a.hb_d_now[i]), float(a.hb_d0[i])))
                self.assertGreaterEqual(p_env, prev[i] - 1e-12, (i, tick))               # never decreases here
                if speeds[i] is None:
                    speeds[i] = env.robot.data.root_com_vel_w[i, :2].norm().item()
                total = sum(refs[i].geo["ref"])
                worst[i] = max(worst[i], (p_env - prev[i]) / (speeds[i] * DT / total))
                prev[i] = p_env
            if all(done):
                break
        self.assertTrue(all(done))
        for i in range(2):
            legs = [s[2] for s in switches[i]]
            self.assertEqual(legs, [1, 2, 3, 4], switches[i])
            self.assertGreater(len(hold_p[i]), int(HOLD_S / DT) - 5)             # the 5 s hold in the berth
            w3 = float(a.hb_w[i, 3])
            for p, d, d0 in hold_p[i]:                                            # held at 1 - 0.2 w3 until success
                self.assertAlmostEqual(p, 1.0 - AH.HOLD_FRACTION * w3 - 0.8 * w3 * d / d0, places=9)
                self.assertLess(abs(p - (1.0 - AH.HOLD_FRACTION * w3)), 1e-4)
            self.assertLess(worst[i], 1.05)
        self.assertLess(max(jumps), 0.002)
        summary = a.summary()["stage3"]["harbour_progress"]
        self.assertFalse(summary["distance_field_used"])
        print("\n  spec 18 shape: legs %s / %s; worst per-tick p step %.3f / %.3f x (v dt / route); max jump at a pass "
              "%.5f p (= %.4f points); berth hold p = 1 - 0.2 w3 = %.4f, success p = 1"
              % ([s[0] for s in switches[0]], [s[0] for s in switches[1]], worst[0], worst[1], max(jumps),
                 20.0 * max(jumps), 1.0 - 0.2 * float(a.hb_w[0, 3])))


class Decomposition(unittest.TestCase):
    """Spec 18.5: with rw_progress_amp vnext the old per-metre progress, the milestone bonuses and the stage bonus are
    OUT and gamma Phi' - Phi (Phi = 20 p) is IN: the env reward minus the same env with those four old coefficients
    set to ZERO (and no new progress) = gamma Phi(s') - Phi(s), Phi from the test's independent scalar p, tick for
    tick, for both harbour reward versions."""

    def run_pair(self, version):
        g = 0.99995
        attrs_new = {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", A.PROGRESS_GAMMA_FIELD: g,
                     "harbour_reward_version": version}
        attrs_zero = {"rw_terminal": "tiers5", "reward_progress_scale": 0.0, "reward_milestone_bonus": 0.0,
                      "reward_stage_goal_bonus": 0.0, "reward_stage_time_bonus": 0.0,
                      "harbour_reward_version": version}
        envs = []
        for attrs in (attrs_new, attrs_zero):
            env = make(make_cfg(2, attrs))
            H.Script(env, [plan_witness(0.6), plan_astern_then_witness(3.5, 0.3, 0.9)])
            env.reset()
            envs.append(env)
        self.assertEqual(envs[0]._jreward_version, version)
        refs = [RefProgress(ref_geometry(envs[0]._jlayouts[i])) for i in range(2)]
        phi_prev = [0.0, 0.0]
        done = [False, False]
        worst, ticks, removed = 0.0, 0, 0.0
        for _ in range(6000):
            outs = [env.step(torch.zeros(2, 2)) for env in envs]
            r_new, r_zero = outs[0][1].double(), outs[1][1].double()
            ended = outs[0][2] | outs[0][3]
            self.assertTrue(torch.equal(ended, outs[1][2] | outs[1][3]))
            for i in range(2):
                if done[i]:
                    continue
                if bool(ended[i]):
                    phi = 20.0                                       # success: p = 1 (no claw-back in this test)
                    self.assertTrue(envs[0]._a11.last_outcome[i]["success"])
                    done[i] = True
                else:
                    phi = 20.0 * refs[i].step(local_xy(envs[0], i), envs[0]._oracle, i)
                want = g * phi - phi_prev[i]
                worst = max(worst, abs(float(r_new[i] - r_zero[i]) - want))
                phi_prev[i] = phi
                ticks += 1
            if all(done):
                break
        self.assertTrue(all(done))
        removed = sum(o["stage3_terms_raw"]["old_removed"] for o in envs[0]._a11.last_outcome if o)
        return worst, ticks, removed

    def test_both_versions(self):
        out = {}
        for version in (2, 1):
            worst, ticks, removed = self.run_pair(version)
            out[version] = (worst, ticks, removed)
            self.assertLess(worst, 2e-4, version)
        print("\n  spec 18.5 decomposition: version 2 worst |diff - (g Phi' - Phi)| %.2e over %d ticks (old terms "
              "removed %.1f raw over 2 episodes); version 1 %.2e over %d ticks (removed %.1f)"
              % (out[2][0], out[2][1], out[2][2], out[1][0], out[1][1], out[1][2]))


class TierOrdering(unittest.TestCase):
    """Tier ordering from the trainer's ACTUAL reward (every new term + harbour p + claw-back + the spec-17 event, gamma
    vnext, 10 Hz, 1/50) with scripted harbour missions INCLUDING successes."""

    def test_order(self):
        plans = [plan_witness(0.6), plan_astern_then_witness(3.5, 0.3, 0.9), plan_witness(1.3), H.plan_stay(),
                 H.plan_astern(5.0, speed=0.3), plan_rush_straight()]
        labels = ["on_time", "on_time+astern 3.5 s", "late", "safe (stay)", "abnormal (astern 5 s)",
                  "dangerous (rush, blocker)"]
        tiers = ["on_time", "on_time", "late", "safe_failure", "abnormal_timeout", "dangerous"]
        pipe = H.Pipeline(TASK, "blueboat", FULL, build(len(plans)), plans)
        try:
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=8000)
            values, rows = [], []
            for row, (label, tier) in enumerate(zip(labels, tiers)):
                o = outcome[row]
                self.assertEqual(o.get("tier"), tier, (label, o))
                self.assertEqual(flags[row], (True, False), label)
                full = H.discounted(rewards[row], pipe.gamma) / pipe.scale()
                values.append(full)
                lo, hi = H.SPEC_INTERVALS[tier]
                terms = o["stage3_terms_raw"]
                t_ext = o["extreme_time_s"]
                for name, cap in CAPS.items():
                    self.assertLessEqual(terms[name], cap * (1.0 + 2.0 * DT / t_ext) + 1e-9, (label, name))
                rows.append((label, tier, o["code"], len(rewards[row]), full, lo, hi, lo <= full <= hi,
                             terms["progress"], terms["old_removed"], terms["astern_event"]))
            summary = pipe.installed.summary()
        finally:
            pipe.close()
        on, on_a, late, safe, abnormal, danger = values
        self.assertTrue(on > on_a >= late > safe > abnormal > danger, values)
        for row in (0, 2, 3, 5):                                                  # the spec-4 intervals hold here
            self.assertTrue(rows[row][7], rows[row])
        self.assertEqual(outcome[5]["code"], 2)                                   # the rush hits the blocker
        self.assertTrue(summary["consistent"], summary["problems"])
        print("\n  harbour tiers (BlueBoat, every new term + spec-18 p + claw-back + spec-17 event, 10 Hz, from the PPO "
              "feed):")
        print("  %-26s %-17s code  PPO steps  return(raw)  spec-4 interval  inside  progress  old removed  event"
              % ("trajectory", "tier"))
        for r in rows:
            print("  %-26s %-17s %4d  %9d  %10.3f  [%6.1f, %6.1f]  %-6s %8.3f  %10.1f  %6.3f" % r)


class WaitVersusRush(unittest.TestCase):
    """Spec 18.6 (GPT's risk): the same scenario, 'safe wait, then cross' against 'rush'. The rush straight through the
    transit field hits its blocker: the wait must not return less. Against a rush ALONG the witness (no wait, also a
    success) the return difference must be the time cost and the terminal timing only: with the claw-back on, the
    discounted progress part of every episode is exactly gamma^K x 0 - Phi(start) = 0 (potential telescoping)."""

    def episode(self, plans, args):
        pipe = H.Pipeline(TASK, "blueboat", args, build(len(plans)), plans)
        ticks = []
        a = pipe.env._a11
        inner = a.stage3_delta

        def spy(snap, progress, done):
            before = a.ep_terms["progress"].clone()
            out = inner(snap, progress, done)
            ticks.append(((a.ep_terms["progress"] - before).clone(), done.clone()))
            return out
        a.stage3_delta = spy
        try:
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=12000)
            gamma_tick = pipe.gamma ** (1.0 / 6.0)
        finally:
            pipe.close()
        n = len(plans)
        prog = [0.0] * n
        factor = [1.0] * n
        ended = [False] * n
        for values, done in ticks:
            for i in range(n):
                if ended[i]:
                    continue
                prog[i] += factor[i] * float(values[i])
                factor[i] *= gamma_tick
                ended[i] = bool(done[i])
        returns = [H.discounted(r, pipe.gamma) / pipe.scale() for r in rewards]
        return returns, [o["tier"] for o in outcome], prog, outcome

    def test_wait_vs_rush(self):
        args = FULL
        wait, tiers_w, prog_w, out_w = self.episode([plan_wait_then_cross(10.0), plan_wait_then_cross(10.0)], args)
        rush, tiers_r, prog_r, out_r = self.episode([plan_rush_straight(), plan_witness(0.6)], args)
        self.assertEqual(tiers_r[0], "dangerous")
        self.assertIn(tiers_w[0], ("on_time", "late"))
        self.assertGreater(wait[0], rush[0])                                      # 18.6: the wait is not lower
        for value in prog_w + prog_r:
            self.assertLess(abs(value), 1e-6)                                      # claw-back: progress part = 0
        # row 1: both succeed; the difference is the time cost + the terminal timing only
        t_w = out_w[1]["stage3_terms_raw"]
        t_r = out_r[1]["stage3_terms_raw"]
        # without the claw-back the progress part is gamma^K x 20 at a success: an earlier success keeps more of it
        nc = H.FULL_BASE + ["--a11-rw-progress-amp", "vnext"] + SKELETON + EVENT
        wait_nc, _, prog_w_nc, _ = self.episode([plan_wait_then_cross(10.0), plan_wait_then_cross(10.0)], nc)
        rush_nc, _, prog_r_nc, _ = self.episode([plan_rush_straight(), plan_witness(0.6)], nc)
        self.assertGreater(wait_nc[0], rush_nc[0])
        print("\n  spec 18.6 wait vs rush (same scenario, row 0): wait 10 s then cross %.3f (%s) vs rush through the "
              "field %.3f (%s)" % (wait[0], tiers_w[0], rush[0], tiers_r[0]))
        print("  row 1: wait 10 s then cross %.3f (%s, time term %.3f) vs rush along the witness %.3f (%s, time term "
              "%.3f); discounted progress parts (claw-back on) wait %s rush %s"
              % (wait[1], tiers_w[1], t_w["time"], rush[1], tiers_r[1], t_r["time"],
                 ["%.1e" % v for v in prog_w], ["%.1e" % v for v in prog_r]))
        print("  claw-back OFF: row 0 wait %.3f vs rush %.3f; row 1 wait %.3f vs rush %.3f; discounted progress parts "
              "wait %s rush %s" % (wait_nc[0], rush_nc[0], wait_nc[1], rush_nc[1],
                                   ["%.3f" % v for v in prog_w_nc], ["%.3f" % v for v in prog_r_nc]))


class ReverseCost(unittest.TestCase):
    """Spec 18.6: reversing 1.5 m costs less than 1 point. (a) the progress charge paid while backing 1.5 m (raw, the
    ticks of the astern part, from the env's progress term) and (b) the whole-episode return difference (trainer feed,
    discounted, raw) between 'back 1.5 m and return' and 'wait the same time' at the same place, in the transit leg
    and in the berth leg; (c) the per-1.5 m price 20 x 1.5 x w_k / d0_k over 10 layouts per vessel."""

    def test_reverse_costs_less_than_one_point(self):
        stops = (32.0, 58.0)
        res = {}
        for metres in (0.0, 1.5):
            plans = [plan_reverse_at(x, metres) for x in stops]
            pipe = H.Pipeline(TASK, "blueboat", FULL, build(len(plans)), plans)
            a = pipe.env._a11
            inner = a.stage3_delta
            local = [0.0] * len(plans)

            def spy(snap, progress, done):
                before = a.ep_terms["progress"].clone()
                out = inner(snap, progress, done)
                back = (a.u_ground < -0.05) & (a.u_water < -0.05)
                for i in back.nonzero().flatten().tolist():
                    local[i] += float(a.ep_terms["progress"][i] - before[i])
                return out
            a.stage3_delta = spy
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=12000)
            finally:
                pipe.close()
            res[metres] = ([H.discounted(r, pipe.gamma) / pipe.scale() for r in rewards], [o["tier"] for o in outcome],
                           list(local), outcome)
        diff = [res[0.0][0][k] - res[1.5][0][k] for k in range(len(stops))]
        for k in range(len(stops)):
            self.assertEqual(res[0.0][1][k], res[1.5][1][k])
            self.assertLess(abs(res[1.5][2][k]), 1.0)                     # (a) the charge while backing 1.5 m
            self.assertGreater(-res[1.5][2][k], 0.0)
            self.assertLess(abs(diff[k]), 1.0)                            # (b) the whole episode
        prices = {}
        for vessel in ("blueboat_v2", "wamv_vrx_v2_opt1"):
            worst = 0.0
            for env_i in range(2):
                for ep in range(5):
                    geo = ref_geometry(hj.journal_layout(vessel, 2, F.SEED, env_i, ep))
                    total = sum(geo["ref"])
                    for k, length in enumerate(geo["ref"]):
                        share = 1.0 - AH.HOLD_FRACTION if k == 3 else 1.0
                        worst = max(worst, 20.0 * 1.5 * (length / total) * share / length)
            prices[vessel] = worst
            self.assertLess(worst, 1.0, vessel)                            # (c)
        print("\n  spec 18.6 reverse 1.5 m (BlueBoat): progress charge while backing: transit leg %.3f, berth leg %.3f "
              "(raw); whole-episode return 'wait' - 'back 1.5 m and return': %.3f / %.3f (tiers %s); worst analytic "
              "price per 1.5 m over 10 layouts: BlueBoat %.3f, WAM-V %.3f"
              % (-res[1.5][2][0], -res[1.5][2][1], diff[0], diff[1], res[1.5][1], prices["blueboat_v2"],
                 prices["wamv_vrx_v2_opt1"]))


class TenVersusSixty(unittest.TestCase):
    def test_same_trajectory_returns(self):
        plans = [plan_witness(0.6), plan_astern_then_witness(3.5, 0.3, 0.9)]
        out = {}
        for hz, budget in (("10", "16000"), ("60", "96000")):
            args = ["--a11-rw-terminal", "tiers5", "--a11-gamma-rule", "vnext", "--a11-decision-hz", hz,
                    "--a11-rw-scale", "vnext", "--budget-timesteps", budget] + PROGRESS + SKELETON + EVENT
            pipe = H.Pipeline(TASK, "blueboat", args, build(len(plans)), plans)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=60000)
                out[hz] = ([H.discounted(r, pipe.gamma) / pipe.scale() for r in rewards],
                           [o["tier"] for o in outcome], [len(r) for r in rewards])
            finally:
                pipe.close()
        r10, r60 = out["10"][0], out["60"][0]
        self.assertEqual(out["10"][1], out["60"][1])
        for a, b in zip(r10, r60):
            self.assertLessEqual(abs(a - b), 0.01 * max(abs(a), abs(b)), (a, b))
        print("\n  harbour spec 18 + 17, 10 Hz vs 60 Hz returns (raw): %s vs %s; tiers %s; PPO steps %s vs %s"
              % (["%.4f" % v for v in r10], ["%.4f" % v for v in r60], out["10"][1], out["10"][2], out["60"][2]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
