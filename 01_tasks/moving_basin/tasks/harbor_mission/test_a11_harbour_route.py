"""Harbour rw_route max / route_starts (2026-12-10, 18 item 6 nos. 3, 9, 10, 13; a11_harbour_route.py): CPU tests on the
REAL HarborMissionEnv CPU fixture (scripted motion = plumbing, not physics).

Run: python -B tasks/harbor_mission/test_a11_harbour_route.py   (CPU, 1 thread)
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
import test_a11_harbour_progress as P  # noqa: E402   (installs the stubs, loads the family)
import numpy as np  # noqa: E402
import torch  # noqa: E402

F, H, A, hj = P.F, P.H, P.A, P.hj
HR = F.load("harbor_mission.a11_harbour_route")
ROUTE = F.load("hazard_nav.a11_route")
PLANS = F.load("_shared.journal_cfg_v2")
TASK = P.TASK
G = 0.99999
ROUTE_ARGS = ["--a11-rw-progress-amp", "vnext", "--a11-rw-progress-clawback", "off", "--a11-rw-route", "max"]


def attrs(**extra):
    out = {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", "rw_progress_clawback": "off", "rw_route": "max",
           A.PROGRESS_GAMMA_FIELD: G}
    out.update(extra)
    return out


def spy_progress(env):
    """Per tick: (ep progress, gate sum, rt_paid) of every row, recorded after each stage3_delta."""
    a = env._a11
    inner = a.stage3_delta
    log = []

    def spy(snap, progress, done):
        out = inner(snap, progress, done)
        log.append((a.ep_terms["progress"].clone(), a.gate_sum.clone(), a.rt_paid.clone(), done.clone()))
        return out
    a.stage3_delta = spy
    return log


def first_episode(log, i, k):
    """Row i's values (column k of the log) up to and with its first done tick (after it the row is a new episode)."""
    out = []
    for entry in log:
        out.append(float(entry[k][i]))
        if bool(entry[3][i]):
            break
    return out


def plan_rest_of_witness(speed=1.2):
    """From the actual start: back sideways to the witness (the start's jitter line, checked clear by draw_start), then
    along the rest of the witness to the berth point, then hold."""
    def build(tr, w, lines, lay):
        best = None
        for k, (a, b) in enumerate(zip(w[:-1], w[1:])):
            ax, ay, bx, by = a[0], a[1], b[0], b[1]
            ex, ey = bx - ax, by - ay
            t = max(0.0, min(1.0, ((tr.x - ax) * ex + (tr.y - ay) * ey) / max(ex * ex + ey * ey, 1e-12)))
            p = (ax + t * ex, ay + t * ey)
            d = math.hypot(p[0] - tr.x, p[1] - tr.y)
            if best is None or d < best[0]:
                best = (d, k, p)
        _, k, p = best
        return tr.go([p] + [tuple(v) for v in w[k + 1:]], speed).wait(20.0)
    return P.plan(build)


class Tables(unittest.TestCase):
    def test_preflight(self):
        plan = H.preflight(TASK, "blueboat", H.FULL_BASE + ROUTE_ARGS + ["--a11-route-starts", "on"])
        sw = plan["a11"]["switches"]
        self.assertEqual((sw["rw_route"], sw["route_starts"]), ("max", "on"))
        for extra, why in ((["--a11-rw-progress-amp", "vnext", "--a11-rw-route", "on"], "max only"),
                           (H.FULL_BASE + ["--a11-rw-progress-amp", "vnext", "--a11-rw-progress-clawback", "on",
                                           "--a11-rw-route", "max"], "rw_progress_clawback"),
                           (H.FULL_BASE + ["--a11-rw-progress-amp", "vnext", "--a11-route-starts", "on"],
                            "route_starts")):
            with self.assertRaises(H.T.TrainingRefusal) as e:
                H.preflight(TASK, "blueboat", extra)
            self.assertIn(why, str(e.exception))

    def test_prices(self):
        self.assertEqual((HR.PROGRESS, HR.GATE_PRICE, HR.BERTH_PRICE, HR.FORMAL_SHARE), (30.0, 4.0, 5.0, 0.4))
        self.assertEqual(len(HR.SEGMENTS), 4)


class Fields(unittest.TestCase):
    def test_legs(self):
        """Every target has a value; C_k adds up; R = 0 at the berth point; R0 > the straight start -> berth distance;
        along the witness the running maximum of 1 - R / R0 (leg switched at each gate line crossing) reaches 1."""
        rec = PLANS.vessel_record("blueboat_v2")
        hull = np.asarray(rec.footprint.vertices_m, dtype=np.float64)
        reach = 0.95 * ROUTE.inner_radius(hull)
        for env_i in range(3):
            for ep in range(2):
                lay = hj.journal_layout("blueboat_v2", 2, F.SEED, env_i, ep)
                built = HR.build_fields(lay, rec.geometry.lateral_half_extent_m, rec.beam_m, reach)
                tg = HR.targets(lay)
                self.assertLess(HR.remaining(built, tg[3], 3), 0.15)
                sx, sy, _ = hj.spawn_pose(lay, 0)
                r0 = HR.remaining(built, (sx, sy), 0)
                self.assertGreater(r0, float(np.hypot(*(tg[3] - (sx, sy)))) - 0.2)
                w = np.asarray(lay.witness.vertices_m, dtype=np.float64)
                lines = HR.gate_lines(lay)
                best, leg = 0.0, 0
                for a, b in zip(w[:-1], w[1:]):
                    for t in np.linspace(0.0, 1.0, 60):
                        q = a + t * (b - a)
                        while leg < 3 and q[0] > lines[leg]:
                            leg += 1
                        r = HR.remaining(built, q, leg)
                        if math.isfinite(r):
                            best = max(best, 1.0 - r / r0)
                self.assertGreater(best, 0.97, (env_i, ep, best))


class Episodes(unittest.TestCase):
    def test_witness_mission(self):
        """Along the witness to a success: the progress never decreases, ends at ~30 (R ~ 0 in the berth), the three
        virtual gates + 4 each and the berth + 5 each paid once (17 in all), the tier value = the arrival value."""
        env = P.make(P.make_cfg(2, attrs()))
        H.Script(env, [P.plan_witness(0.6), P.plan_witness(1.3)])
        log = spy_progress(env)
        env.reset()
        a = env._a11
        done = [False, False]
        firsts = [None, None]
        for _ in range(8000):
            _, _, te, tr, _ = env.step(torch.zeros(2, 2))
            for i in range(2):
                if not done[i] and bool(te[i] | tr[i]):
                    done[i] = True
                    firsts[i] = dict(env._a11.last_outcome[i])
            if all(done):
                break
        self.assertTrue(all(done))
        for i in range(2):
            o = firsts[i]
            self.assertTrue(o["success"], o)
            self.assertEqual(o["gate_sum"], 17.0)
            self.assertEqual(o["gates_paid"], [True] * 4)
            self.assertEqual(o["arrival_family"], "new")             # 2026-12-10: harbour takes the 06 rule
            self.assertAlmostEqual(o["arrival_direct_s"], o["direct_time_s"] + 5.0, places=12)
            want = ROUTE.arrival_new(o["time_to_success_s"], o["arrival_direct_s"], o["standard_time_s"],
                                     o["v2_line_s"], o["extreme_time_s"])
            self.assertAlmostEqual(o["value"], want, places=9)
            prog = first_episode(log, i, 0)
            steps = [y - x for x, y in zip(prog, prog[1:])]
            self.assertGreaterEqual(min(steps), -1e-12)
            self.assertGreater(o["stage3_terms_raw"]["progress"], 0.97 * HR.PROGRESS, o["stage3_terms_raw"])
            self.assertLessEqual(o["stage3_terms_raw"]["progress"], HR.PROGRESS + 1e-6)
            gates = first_episode(log, i, 1)
            jumps = sorted(round(y - x, 9) for x, y in zip(gates, gates[1:]) if y != x)
            self.assertEqual(jumps, [4.0, 4.0, 4.0, 5.0])
        print("\n  harbour rw_route max along the witness: progress %s, gates %s, tiers %s, values %s"
              % ([round(firsts[i]["stage3_terms_raw"]["progress"], 3) for i in range(2)],
                 [firsts[i]["gate_sum"] for i in range(2)], [firsts[i]["tier"] for i in range(2)],
                 [round(firsts[i]["value"], 3) for i in range(2)]))

    def test_reverse_pays_nothing_back(self):
        """Backing 1.5 m and coming back: the progress term never goes down, so the backing costs nothing and the
        same ground is never paid twice."""
        env = P.make(P.make_cfg(2, attrs()))
        H.Script(env, [P.plan_reverse_at(32.0, 1.5), P.plan_reverse_at(58.0, 1.5)])
        log = spy_progress(env)
        env.reset()
        done = [False, False]
        firsts = [None, None]
        for _ in range(12000):
            _, _, te, tr, _ = env.step(torch.zeros(2, 2))
            for i in range(2):
                if not done[i] and bool(te[i] | tr[i]):
                    done[i] = True
                    firsts[i] = dict(env._a11.last_outcome[i])
            if all(done):
                break
        self.assertTrue(all(done))
        for i in range(2):
            o = firsts[i]
            prog = first_episode(log, i, 0)
            self.assertGreaterEqual(min(y - x for x, y in zip(prog, prog[1:])), -1e-12)
            self.assertLessEqual(o["stage3_terms_raw"]["progress"], HR.PROGRESS + 1e-6)
            self.assertEqual(o["gate_sum"], 17.0, o)


class Starts(unittest.TestCase):
    def test_route_starts(self):
        """40 % formal (none of the 16 rows here is an intruder episode), the others on the four segments: the hull
        clear of every disk by 1.5 m, past exactly the passed gates, before the mouth; the oracle has those gates
        latched at time 0, the legacy phase fields agree, a passed gate is never paid, the clock and the deadline are
        moved by the offset, Phi starts at 30 (1 - R / R0)."""
        n = 16
        env = P.make(P.make_cfg(n, attrs(route_starts="on", obs_clock="on")))
        H.Script(env, [H.plan_stay()] * n)
        env.reset()
        a = env._a11
        book = a.route_book
        print("\n  harbour route starts: %s" % book)
        self.assertGreater(book["route"], 0)
        self.assertGreater(book["formal"], 0)
        self.assertEqual(sum(book["segments"]), book["route"] + book["no_point"])
        o = env._oracle
        for i in range(n):
            ov = a.start_override.get(i)
            if ov is None:
                self.assertEqual(float(a.clock_offset[i]), 0.0)
                self.assertTrue(bool(torch.isnan(o.gate_times[i]).all()))
                continue
            x, y, yaw, done, rem, factor, seg = ov
            lay = env._jlayouts[i]
            self.assertEqual(done, HR.SEGMENT_PASSED[seg])
            hull = ROUTE.hull_at(a.hull_np, x, y, yaw)
            c, r = np.asarray(lay.centers), np.asarray(lay.radii)
            self.assertGreaterEqual(ROUTE.hull_clearance(hull, c, r), ROUTE.CLEARANCE_M - 1e-9)
            lines = HR.gate_lines(lay)
            self.assertEqual([bool((hull[:, 0] > gx).all()) for gx in lines], [j < done for j in range(4)])
            self.assertEqual(int((~torch.isnan(o.gate_times[i])).sum()), min(done, 2))
            self.assertEqual(not math.isnan(float(o.transit_time[i])), done >= 3)
            self.assertEqual(int(env.phase[i]), int(o.stage()[i]))
            self.assertEqual(a.rt_paid[i].tolist(), [j < done for j in range(3)] + [False])
            self.assertGreater(float(a.clock_offset[i]), 0.0)
            self.assertAlmostEqual(float(a.phi_best[i]), HR.PROGRESS * (1.0 - rem / float(a.rt_start[i])), places=9)
            self.assertAlmostEqual(float(o.deadline_s[i]) + float(a.clock_offset[i]), float(a.deadline[i]), places=6)
        clock_before = a.clock_obs().clone()
        for _ in range(30):
            env.step(torch.zeros(n, 2))
        self.assertTrue(bool((a.gate_sum == 0.0).all()))                        # standing still: nothing paid
        rows = [i for i in range(n) if i in a.start_override]
        # float32 root pose: R moves by ~1e-6 m standing still
        self.assertTrue(all(abs(float(a.ep_terms["progress"][i])) < 1e-5 for i in rows),
                        [float(a.ep_terms["progress"][i]) for i in rows])
        self.assertFalse(torch.equal(clock_before[rows], a.clock_obs()[rows]))

    def test_mid_route_start_finishes(self):
        """A mid-route start sailed along the rest of the witness succeeds (the pre-latched transit keeps the entry
        order valid), pays only the gates ahead (4 per virtual gate + 5 berth) and counts the clock offset."""
        n = 16
        env = P.make(P.make_cfg(n, attrs(route_starts="on")))
        H.Script(env, [plan_rest_of_witness()] * n)
        env.reset()
        a = env._a11
        starts = {i: a.start_override[i] for i in range(n) if i in a.start_override}
        self.assertTrue(starts)
        done = [False] * n
        firsts = [None] * n
        for _ in range(12000):
            _, _, te, tr, _ = env.step(torch.zeros(n, 2))
            for i in range(n):
                if not done[i] and bool(te[i] | tr[i]):
                    done[i] = True
                    firsts[i] = dict(env._a11.last_outcome[i])
            if all(done):
                break
        self.assertTrue(all(done))
        seen = {}
        for i, ov in starts.items():
            o = firsts[i]
            self.assertTrue(o["success"], (i, o))
            self.assertEqual(o["gate_sum"], 4.0 * (3 - ov[3]) + 5.0, o)
            self.assertGreater(o["clock_offset_s"], 0.0)
            self.assertTrue(o["route_start"].startswith("route_"))
            seen[o["route_start"]] = seen.get(o["route_start"], 0) + 1
        print("\n  harbour mid-route starts sailed to the berth: %s; outcomes %s" % (seen, a.route_outcomes))


class DirectArrival(unittest.TestCase):
    def test_direct_arrival_scores_65(self):
        """2026-12-10 (总管): the arrival anchor is T_direct + the required 5 s hold (the env's required hold = the
        referee dwell), so an arrival at T_direct + 5 s (the earliest a straight run at top speed can settle) scores 65;
        with the old anchor (no hold) it scored less. Past the v2 line: 10."""
        env = P.make(P.make_cfg(2, attrs()))
        H.Script(env, [P.plan_witness(0.6)] * 2)
        env.reset()
        a = env._a11
        self.assertAlmostEqual(float(env.cfg.required_hold_time_s), 5.0)
        self.assertEqual(ROUTE.required_dwell_s(a.task), float(env.cfg.required_hold_time_s))
        self.assertEqual(ROUTE.arrival_family(a.task), "new")
        tier = sorted(sys.modules[type(a).__module__].F.SUCCESS_TIERS)[0]     # the family module a11_harbour uses
        for i in range(2):
            direct = float(a.direct[i])
            self.assertAlmostEqual(a.arrival_direct[i], direct + 5.0, places=12)
            self.assertLess(a.arrival_direct[i], float(a.standard[i]))
            t_d = (float(a.lines[i]["standard_time_s"]) - 5.0) / float(a.lines[i]["k_standard"])
            self.assertAlmostEqual(a.arrival_v2[i], 5.0 + 1.6 * t_d, places=9)      # calm fixture, v2 table
            vals = {}
            for name, t in (("direct", direct + 5.0), ("early", direct), ("v2", a.arrival_v2[i]),
                            ("past_v2", a.arrival_v2[i] + 1.0)):
                a.outcome = lambda row, t=t: (True, t)
                vals[name] = a.settled(i, tier, 0.0)[1]
            del a.outcome
            self.assertEqual((vals["direct"], vals["early"], vals["v2"], vals["past_v2"]), (65.0, 65.0, 50.0, 10.0), vals)
            old = ROUTE.arrival(direct + 5.0, direct, float(a.standard[i]), float(a.extreme[i]))
            self.assertLess(old, 65.0)                                  # the mismatch the fix removes
        print("\n  harbour direct arrival: T_direct %.2f + 5 s hold -> 65 (old anchor gave %.2f)" % (direct, old))


class OracleDefault(unittest.TestCase):
    def test_passed_none_is_the_contract_reset(self):
        lay = hj.journal_layout("blueboat_v2", 2, F.SEED, 0, 0)
        gates = hj.gate_table(lay)
        rec = lay.extras["berth"]
        kw = dict(com_xy=[hj.spawn_pose(lay, 0)[:2]], deadline_s=[100.0],
                  berth=[(rec["center_xy"][0], rec["center_xy"][1], rec["heading_rad"], rec["opening_x_m"],
                          rec["back_x_m"], rec["half_width_m"])], tolerances=[(0.5, 0.3, 0.3, 5.0)], spawn_phase=0,
                  gate_midpoints=[gates["midpoints"][:3]], gate_normals=[gates["normals"][:3]],
                  gate_half_widths=[gates["half_widths"][:3]], gate_approach_m=[gates["approach_m"][:3]],
                  gate_min_speed_mps=[gates["min_normal_speed_mps"][:3]])
        hull = PLANS.vessel_record("blueboat_v2").footprint.vertices_m
        limits = env_limits()
        oa = hj.HarborMissionTensorOracle(1, hull, limits)
        ob = hj.HarborMissionTensorOracle(1, hull, limits)
        oa.reset_rows([0], **kw)
        ob.reset_rows([0], passed=None, **kw)
        for name in ("gate_times", "transit_time", "armed", "entered", "berth"):
            self.assertTrue(torch.equal(torch.nan_to_num(getattr(oa, name), 7.0), torch.nan_to_num(getattr(ob, name), 7.0)))
        oc = hj.HarborMissionTensorOracle(1, hull, limits)
        oc.reset_rows([0], passed=[3], **kw)
        self.assertEqual(oc.gate_times[0].tolist(), [0.0, 0.0])
        self.assertEqual(float(oc.transit_time[0]), 0.0)
        with self.assertRaises(ValueError):
            oc.reset_rows([0], passed=[4], **kw)


def env_limits():
    env = P.make(P.make_cfg(1))
    return env._jlimits


if __name__ == "__main__":
    unittest.main(verbosity=2)
