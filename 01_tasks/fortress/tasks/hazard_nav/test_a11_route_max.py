"""rw_route max (2026-12-10, 总管; reward_audit_20261112/PPO_DESIGN_20261210/14 GPT items 2 and 5): CPU tests.
Progress pays only a new running maximum, the gate pays once, crash and arrival on one tick is a crash, and the route
field seals every pillar gap narrower than the beam (fortress / ring walls: no route bypasses the gates, R never drops
faster than the distance moved on the approach to a gap).
Run: python -B tasks/hazard_nav/test_a11_route_max.py"""
from __future__ import annotations

import importlib
import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a11_route as TR  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

C17, S, A, A11T, J, DT, R = TR.C17, TR.S, TR.A, TR.A11T, TR.J, TR.DT, TR.R
route_at = TR.route_at
TASKS = TR.TASKS
TERMS = dict(rw_time_cost="vnext", rw_obstacle="vnext", rw_astern="vnext", rw_circle="on", rw_astern_event="vnext")
HG = importlib.import_module(S.ROOT + ".hazard_nav.hazard_geometry")
VESSEL = "blueboat_v2"


def attrs(task, mode="max"):
    return dict(TR.ON, rw_route=mode, **({} if task == "forced_crossing" else {"journal_reward_version": 4}), **TERMS)


def run(env, n, ticks, watch=None):
    fed = torch.zeros(n, dtype=torch.float64)
    done = None
    for k in range(ticks):
        _, rew, te, tr, _ = env.step(torch.zeros(n, 2))
        fed += rew.to(torch.float64)
        if bool((te | tr).any()):
            done = (k, te.clone(), tr.clone())
            break
        if watch is not None:
            watch(k)
    return fed, done


class Tables(unittest.TestCase):
    def test_preflight(self):
        base = list(C17.BASE)
        base[base.index("--a11-rw-progress-clawback") + 1] = "off"
        for task in TASKS:
            plan = C17.preflight(*base, "--a11-rw-route", "max", "--a11-route-starts", "on", task="journal:" + task)
            self.assertEqual(plan["a11"]["switches"]["rw_route"], "max")
        # PH-P1 (12-10): path hazard supports max from the formal start.
        plan = C17.preflight(*base, "--a11-rw-route", "max", task="journal:path_hazard")
        self.assertEqual(plan["a11"]["switches"]["rw_route"], "max")

    def test_crash_and_arrival_on_one_tick(self):
        """The tier rule checks danger before success (ppo_vnext_a11.terminal_tier): a crash on the arrival tick is a
        crash (-60); rw_route replaces only the success and safe-failure values (a11_hazard_nav.rewards)."""
        on_time = {"success_vnext": True, "on_time": True}
        late = {"success_vnext": True, "on_time": False, "late": True}
        for code in sorted(A.DANGER_CODES):
            for verdict in (on_time, late):
                tier = A.terminal_tier(code, verdict, 0.0, 3.0, circling=False)
                self.assertEqual(tier, "dangerous")
                self.assertEqual(A.tier_value(tier, 60.0), -60.0)


class Behaviour(unittest.TestCase):
    def test_doubling_back(self):
        """Forward to 1 m before the goal circle, back to 30 % of that, forward again: max pays the peak once and the
        gate once (the same totals as one straight run); the progress term never decreases on the way back."""
        for task in TASKS:
            env = C17.make_env(task, attrs(task), n=2)
            lines = {}

            def plan(t, start, sc):
                line = lines.setdefault(id(sc), env._a11.route_polyline(sc))
                top = route_at(line, 0)[2] - float(sc.goal_radius_m) - 1.0
                low = 0.3 * top
                s = 4.0 * t
                if s <= top:
                    pos = s
                elif s <= 2 * top - low:
                    pos = 2 * top - s
                else:
                    pos = min(top, low + (s - (2 * top - low)))
                (x, y), h, _ = route_at(line, pos)
                return x, y, h, 0.0, 0.0
            C17.StartAwareScript(env, [plan] * 2)
            env.reset()
            a11 = env._a11
            tops = [route_at(a11.route_polyline(env._journal_scenarios[i]), 0)[2]
                    - float(env._journal_scenarios[i].goal_radius_m) - 1.0 for i in range(2)]
            ticks = int((2.4 * max(tops)) / 4.0 / DT) + 15
            trace, gates = [], []
            fed, done = run(env, 2, ticks, lambda k: (trace.append(a11.ep_terms["progress"].clone()),
                                                      gates.append(a11.gate_sum.clone())))
            tr, gt = torch.stack(trace), torch.stack(gates)
            prog, gate = a11.ep_terms["progress"], a11.gate_sum
            print("\n  %s doubling back (max): end progress %s (price %s), gate %s, min step %.2e"
                  % (task, prog.tolist(), R.PROGRESS[task], gate.tolist(), float((tr[1:] - tr[:-1]).min())))
            self.assertIsNone(done, task)
            self.assertTrue((tr[1:] - tr[:-1] >= -1e-12).all(), task)       # going back costs nothing
            self.assertTrue(((prog - tr.max(0).values).abs() < 1e-9).all(), task)   # nothing paid twice
            self.assertTrue((prog > 0.7 * R.PROGRESS[task]).all(), task)
            self.assertTrue((prog <= R.PROGRESS[task] + 1e-6).all(), task)
            if R.GATE[task]:
                self.assertTrue((gate == R.GATE[task]).all(), task)
                self.assertTrue((gt[1:] - gt[:-1] >= 0).all(), task)            # never taken back
                self.assertTrue(((gt[1:] - gt[:-1]) > 0).sum(0).le(1).all(), task)  # paid once

    def test_doubling_back_on_vs_max(self):
        """The same out-and-back to the start: on (12-09) ends at progress 0 / gate 0; max keeps the peak and the gate
        (nothing is clawed back; the next forward run pays nothing until the peak is passed)."""
        task = "ring"
        got = {}
        for mode in ("on", "max"):
            env = C17.make_env(task, attrs(task, mode), n=2)
            lines = {}

            def plan(t, start, sc):
                line = lines.setdefault(id(sc), env._a11.route_polyline(sc))
                top = route_at(line, 0)[2] - float(sc.goal_radius_m) - 1.0
                s = 4.0 * t
                pos = s if s <= top else max(0.0, 2 * top - s)
                (x, y), h, _ = route_at(line, pos)
                return x, y, h, 0.0, 0.0
            C17.StartAwareScript(env, [plan] * 2)
            env.reset()
            a11 = env._a11
            tops = [route_at(a11.route_polyline(env._journal_scenarios[i]), 0)[2]
                    - float(env._journal_scenarios[i].goal_radius_m) - 1.0 for i in range(2)]
            fed, done = run(env, 2, int(2 * max(tops) / 4.0 / DT) + 10)
            self.assertIsNone(done)
            got[mode] = (a11.ep_terms["progress"].clone(), a11.gate_sum.clone())
        print("\n  ring there and back: on %s | max %s" % (got["on"], got["max"]))
        self.assertTrue((got["on"][0].abs() < 0.2).all())
        self.assertTrue((got["on"][1] == 0).all())
        self.assertTrue((got["max"][0] > 0.7 * R.PROGRESS[task]).all())
        self.assertTrue((got["max"][1] == R.GATE[task]).all())

    def test_ring_edge_in_and_out(self):
        """Back and forth across the ring gate (+-2 m along the route): max pays + 10 once and keeps it; on keeps paying
        + 10 / - 10 (a state)."""
        task = "ring"
        for mode in ("max", "on"):
            env = C17.make_env(task, attrs(task, mode), n=2)
            lines = {}

            def plan(t, start, sc):
                line = lines.setdefault(id(sc), env._a11.route_polyline(sc))
                sg = env._a11.gate_arc(sc, line)
                s = 3.0 * t
                if s < sg + 2.0:
                    pos = s
                else:
                    u = (s - (sg + 2.0)) % 8.0           # sg+2 -> sg-2 -> sg+2 ...
                    pos = sg + 2.0 - u if u <= 4.0 else sg - 2.0 + (u - 4.0)
                (x, y), h, _ = route_at(line, pos)
                return x, y, h, 0.0, 0.0
            C17.StartAwareScript(env, [plan] * 2)
            env.reset()
            a11 = env._a11
            pays = torch.zeros(2)
            last = [a11.gate_sum.clone()]

            def watch(k):
                pays.add_((a11.gate_sum != last[0]).float())
                last[0] = a11.gate_sum.clone()
            sg = max(a11.gate_arc(env._journal_scenarios[i], a11.route_polyline(env._journal_scenarios[i]))
                     for i in range(2))
            fed, done = run(env, 2, int((sg + 2.0 + 24.0) / 3.0 / DT), watch)
            print("\n  ring edge %s: gate sum %s, gate payments %s" % (mode, a11.gate_sum.tolist(), pays.tolist()))
            self.assertIsNone(done, mode)
            if mode == "max":
                self.assertTrue((a11.gate_sum == R.GATE[task]).all())
                self.assertTrue((pays == 1).all())
            else:
                self.assertTrue((pays > 2).all())

    def test_collect_then_crash_late(self):
        """Close to the goal with the whole progress and the gate, then out of bounds (code 4): dangerous -60, progress
        and gate kept (12-09: a crash keeps them); the fed return = progress + gate - 60 - small charges."""
        for task in TASKS:
            env = C17.make_env(task, attrs(task), n=2)
            lines = {}

            def plan(t, start, sc):
                line = lines.setdefault(id(sc), env._a11.route_polyline(sc))
                top = route_at(line, 0)[2] - float(sc.goal_radius_m) - 1.0
                s = 4.0 * t
                if s <= top + 4.0:
                    (x, y), h, _ = route_at(line, min(s, top))
                    return x, y, h, 0.0, 0.0
                b = sc.bounds
                return b[1] + 30.0, b[3] + 30.0, 0.0, 0.0, 0.0
            C17.StartAwareScript(env, [plan] * 2)
            env.reset()
            a11 = env._a11
            fed = torch.zeros(2, dtype=torch.float64)          # each row's reward up to and with its own last tick
            ended = torch.zeros(2, dtype=torch.bool)
            for _ in range(3000):
                _, rew, te, tr, _ = env.step(torch.zeros(2, 2))
                fed += torch.where(ended, torch.zeros_like(fed), rew.to(torch.float64))
                ended |= (te | tr).to("cpu")
                if bool(ended.all()):
                    break
            self.assertTrue(bool(ended.all()), task)
            for i in range(2):
                out = a11.last_outcome[i]
                self.assertEqual(out["tier"], "dangerous", (task, out))
                self.assertEqual(out["code"], 4, (task, out))
                self.assertEqual(out["value"], -60.0)
                p = out["stage3_terms_raw"]["progress"]
                self.assertGreater(p, 0.75 * R.PROGRESS[task], (task, p))
                self.assertEqual(out["gate_sum"], R.GATE[task])
            print("\n  %s collect then crash: fed %s" % (task, fed.tolist()))
            hi = R.PROGRESS[task] + R.GATE[task] - 60.0
            lo = 0.75 * R.PROGRESS[task] + R.GATE[task] - 60.0 - 8.0
            self.assertTrue(((fed < hi + 0.5) & (fed > lo)).all(), (task, fed))


# ---------------------------------------------------------------------------- item 5: the sealed route field
def _sample(field, origin, cell, xy):
    """rw_route's bilinear rule: corners without a value left out, weights renormalised (a11_hazard_nav.route_raw)."""
    c, r = (xy[0] - origin[0]) / cell, (xy[1] - origin[1]) / cell
    h, w = field.shape
    if c < 0 or r < 0 or c > w - 1 or r > h - 1:
        return math.nan
    c0, r0 = int(math.floor(c)), int(math.floor(r))
    c1, r1 = min(c0 + 1, w - 1), min(r0 + 1, h - 1)
    ct, rt = c - c0, r - r0
    num = den = 0.0
    for rr, cc, wg in ((r0, c0, (1 - rt) * (1 - ct)), (r0, c1, (1 - rt) * ct), (r1, c0, rt * (1 - ct)), (r1, c1, rt * ct)):
        v = field[rr, cc]
        if wg > 0 and math.isfinite(v):
            num += v * wg
            den += wg
    return num / den if den > 1e-6 else math.nan


def opening(c, r, jamb, n=81):
    """Points across a gate opening: the segment between the two jamb SURFACES (any route through the gate crosses it)."""
    a, b = c[jamb[0]], c[jamb[1]]
    u = (b - a) / np.linalg.norm(b - a)
    p, q = a + r[jamb[0]] * u, b - r[jamb[1]] * u
    return p[None, :] + np.linspace(0.0, 1.0, n)[:, None] * (q - p)[None, :]


def walls(task, sc):
    """[(ring slot indices, gate jamb pair)] outermost first (fortress: the outer ring is slots inner_count.. and its
    gate is layout.gates[0]; journal_layouts_v2 _cand_fortress; ring: every static slot, gates[0])."""
    lay = sc.layout
    slots = list(sc.static_slots)
    if task == "fortress":
        n_in, n_out = int(lay.extras["inner_count"]), int(lay.extras["outer_count"])
        return [(list(range(n_in, n_in + n_out)), tuple(int(j) for j in lay.gates[0].jamb_indices)),
                (list(range(n_in)), tuple(int(j) for j in lay.gates[1].jamb_indices))]
    return [(slots, tuple(int(j) for j in lay.gates[0].jamb_indices))]


def ring_gaps(c, idx, jamb):
    ang = np.arctan2(c[idx, 1], c[idx, 0])
    order = [idx[j] for j in np.argsort(ang, kind="stable")]
    for a, b in zip(order, order[1:] + order[:1]):
        if tuple(sorted((a, b))) != tuple(sorted(jamb)):
            yield a, b


class Sealed(unittest.TestCase):
    """On the approach to every non-gate pillar gap, from the side away from the goal: R >= the shortest length that
    goes through the gate openings in order (no route bypasses the gates; tolerance 0.15 m for grid + sampling), and R
    never drops by more than the distance moved + 0.10 m (progress cannot jump across a gap)."""

    def check(self, task, reach, seal):
        rec = J.plans.vessel_record(VESSEL)
        beam = float(rec.beam_m)
        bad_bound = bad_lip = gaps_seen = samples = 0
        worst = math.inf
        for env_id in range(6):
            sc = J.build_scenario(task, VESSEL, 2, S.SEED, env_id, 0)
            slots = list(sc.static_slots)
            c_all = np.asarray(sc.centers, dtype=np.float64)
            r_all = np.asarray(sc.radii, dtype=np.float64)
            c, r = c_all[slots], r_all[slots]
            p = sc.layout.params
            cell = float(p["grid_cell_m"])
            infl = float(rec.geometry.lateral_half_extent_m) + float(p["planning_margin_m"])
            b = sc.bounds
            box = (b[0] - 2 * cell, b[1] + 2 * cell, b[2] - 2 * cell, b[3] + 2 * cell)
            goal = np.asarray(sc.goal_xy, dtype=np.float64)
            raw = np.asarray(HG.geodesic_distance_field(c, r, goal, box, cell_m=cell, half_beam_m=infl), dtype=np.float64)
            origin = cell * np.floor(np.asarray((box[0], box[2])) / cell)
            f = R.filled_field(raw, origin, cell, c, r, reach, seal_gap_m=beam if seal else None)
            ws = walls(task, sc)
            # cost-to-go from each opening point through the remaining openings to the goal (outer -> inner -> goal)
            opens = [opening(c_all, r_all, jamb) for _, jamb in ws]
            togo = [None] * len(ws)
            nxt = np.linalg.norm(opens[-1] - goal, axis=1)
            togo[-1] = nxt
            for k in range(len(ws) - 2, -1, -1):
                d = np.linalg.norm(opens[k][:, None, :] - opens[k + 1][None, :, :], axis=2)
                togo[k] = (d + togo[k + 1][None, :]).min(1)
            out_r = float(np.mean(np.hypot(*c_all[ws[0][0]].T)) - r_all[ws[0][0]].max())   # outer ring's inner surface
            for wi, (idx, jamb) in enumerate(ws):
                sign = 1.0 if task == "fortress" else -1.0     # fortress: goal inside, ring: goal outside
                for a, bb in ring_gaps(c_all, idx, jamb):
                    mid = 0.5 * (c_all[a] + c_all[bb])
                    u = mid / np.linalg.norm(mid)
                    gaps_seen += 1
                    prev = None
                    for d in np.arange(0.0, 3.0, 0.02):
                        q = mid + sign * u * d
                        if task == "fortress" and wi == 1 and np.hypot(*q) > out_r - 0.1:
                            break                                # the inner wall: only inside the corridor
                        v = _sample(f, origin, cell, q)
                        if not math.isfinite(v):
                            prev = None
                            continue
                        samples += 1
                        bound = float((np.linalg.norm(opens[wi] - q, axis=1) + togo[wi]).min())
                        worst = min(worst, v - bound)
                        if v < bound - 0.15:
                            bad_bound += 1
                        if prev is not None and v - prev[1] > np.linalg.norm(prev[0] - q) + 0.10:
                            bad_lip += 1                         # moving towards the gap R grows by at most the move
                        if prev is not None and prev[1] - v > np.linalg.norm(prev[0] - q) + 0.10:
                            bad_lip += 1
                        prev = (q, v)
        return gaps_seen, samples, bad_bound, bad_lip, worst

    def test_sealed_fortress_and_ring(self):
        hull = J.footprint_vertices(VESSEL)
        hull = hull.detach().cpu().numpy() if hasattr(hull, "detach") else np.asarray(hull)
        real = 0.95 * R.inner_radius(np.asarray(hull, dtype=np.float64))
        for task in ("fortress", "ring"):
            for reach in (real, 0.25):                  # 0.25 m: less than half of every pillar gap (the fill would leak)
                n, m, bb, bl, worst = self.check(task, reach, True)
                print("\n  %s sealed, reach %.3f: %d gaps, %d samples, below the through-the-gates bound %d, jumps %d, "
                      "smallest R - bound %.3f m" % (task, reach, n, m, bb, bl, worst))
                self.assertGreater(n, 0)
                self.assertGreater(m, 50)
                self.assertEqual((bb, bl), (0, 0), (task, reach))
        n, m, bb, bl, worst = self.check("fortress", 0.25, False)   # the test bites: unsealed + small reach leaks
        print("  fortress UNSEALED, reach 0.25: %d gaps, %d samples, below bound %d, jumps %d, smallest R - bound %.3f"
              % (n, m, bb, bl, worst))
        self.assertGreater(bb + bl, 0)

    def test_seal_mask_keeps_the_gates_open(self):
        """The seal never covers a gate opening, and never a cell that has a geodesic value (it only closes what the
        planning inflation already closes; the fill is what it stops)."""
        rec = J.plans.vessel_record(VESSEL)
        beam = float(rec.beam_m)
        for task in ("fortress", "ring", "iceberg", "forced_crossing"):
            for env_id in range(6):
                sc = J.build_scenario(task, VESSEL, 2, S.SEED, env_id, 0)
                slots = list(sc.static_slots)
                c, r = np.asarray(sc.centers, dtype=np.float64), np.asarray(sc.radii, dtype=np.float64)
                p = sc.layout.params
                cell = float(p["grid_cell_m"])
                b = sc.bounds
                box = (b[0] - 2 * cell, b[1] + 2 * cell, b[2] - 2 * cell, b[3] + 2 * cell)
                infl = float(rec.geometry.lateral_half_extent_m) + float(p["planning_margin_m"])
                raw = np.asarray(HG.geodesic_distance_field(c[slots], r[slots], np.asarray(sc.goal_xy, dtype=np.float64),
                                                            box, cell_m=cell, half_beam_m=infl), dtype=np.float64)
                origin = cell * np.floor(np.asarray((box[0], box[2])) / cell)
                m = R.seal_mask(raw.shape, origin, cell, c[slots], r[slots], beam)
                self.assertFalse((m & np.isfinite(raw)).any(), (task, env_id, int((m & np.isfinite(raw)).sum())))
                if task not in ("fortress", "ring"):
                    continue
                self.assertTrue(m.any(), (task, env_id))
                for idx, jamb in walls(task, sc):
                    for x, y in opening(c, r, jamb, 21)[2:-2]:
                        col, row = int(round((x - origin[0]) / cell)), int(round((y - origin[1]) / cell))
                        self.assertFalse(m[row, col], (task, env_id, x, y))


if __name__ == "__main__":
    unittest.main(verbosity=2)
