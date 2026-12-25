"""Fortress relay (relay_seg / relay_starts / relay_line, a11_relay.py; 2026-12-22): CPU tests on the stage-1 harness.
Run: python -B tasks/hazard_nav/test_a11_relay.py"""
from __future__ import annotations

import importlib
import math
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a11_route_more as TM  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

C17, S, A, J, R, DT, attrs = TM.C17, TM.S, TM.A, TM.J, TM.R, TM.DT, TM.attrs
Y = importlib.import_module(S.ROOT + ".hazard_nav.a11_relay")
route_at = TM.route_at


def make(n, seg, starts="train", plan=None, line="axis", **extra):
    env = C17.make_env("fortress", attrs("fortress", route_starts="on", obs_clock="on", relay_seg=seg, relay_starts=starts,
                                         relay_line=line, **extra), n=n)
    C17.StartAwareScript(env, [plan or C17.stay] * n)
    out = env.reset()
    return env, (out[0] if isinstance(out, tuple) else out)["policy"]


def scene(env, i):
    sc = env._journal_scenarios[i]
    return sc, Y.Scene(sc, env._a11.route_polyline(sc), env._a11.hull_np, env._a11.hull_length, J.quarter_turn_xy)


def start_of(env, i):
    ov = env._a11.start_override.get(i)
    sc = env._journal_scenarios[i]
    return (*sc.start_xy, sc.start_yaw, 0.0) if ov is None else ov[:4]


def follow(line, speed):
    """Along ``line`` from the start's nearest place, bow along the line."""
    def f(t, start, sc):
        (x, y), h, _ = route_at(line(sc), speed * t)
        return x, y, h, speed * math.cos(h), speed * math.sin(h)
    return f


class Tables(unittest.TestCase):
    BASE = [v if v != "on" or C17.BASE[k - 1] != "--a11-rw-progress-clawback" else "off" for k, v in enumerate(C17.BASE)]
    NEED = ("--a11-rw-route", "max", "--a11-route-starts", "on", "--a11-obs-clock", "on")

    def test_preflight(self):
        for seg in Y.SEGMENTS:
            plan = C17.preflight(*self.BASE, *self.NEED, "--a11-relay-seg", seg, task="journal:fortress")
            self.assertEqual(plan["a11"]["switches"]["relay_seg"], seg)
        plan = C17.preflight(*self.BASE, *self.NEED, task="journal:fortress")
        self.assertEqual([plan["a11"]["switches"][k] for k in ("relay_seg", "relay_starts", "relay_line")],
                         ["off", "train", "axis"])
        for task, extra, why in (("ring", (*self.NEED, "--a11-relay-seg", "lane"), "fortress only"),
                                 ("fortress", ("--a11-rw-route", "max", "--a11-relay-seg", "lane"), "route_starts=on"),
                                 ("fortress", (*self.NEED, "--a11-relay-starts", "wide"), "only together with relay_seg"),
                                 ("fortress", (*self.NEED, "--a11-relay-seg", "gate", "--a11-relay-starts", "wide"),
                                  "no meaning")):
            with self.assertRaises(Exception) as e:
                C17.preflight(*self.BASE, *extra, task="journal:" + task)
            self.assertIn(why, str(e.exception))

    def test_evaluation_refuses(self):
        for k, v in (("relay_seg", "off"), ("relay_starts", "train"), ("relay_line", "axis")):
            self.assertEqual(C17.M.TRAINING_ONLY_SWITCHES[k], v)


class Starts(unittest.TestCase):
    def check(self, env, i):
        """The start's zone rules; returns (zone, bow off the gate axis in deg)."""
        a11, (sc, sn) = env._a11, scene(env, i)
        x, y, yaw, speed = start_of(env, i)
        hull = R.hull_at(a11.hull_np, x, y, yaw)
        far = float(np.hypot(*hull.T).max())
        slots = list(sc.static_slots)
        self.assertGreater(R.hull_clearance(hull, np.asarray(sc.centers)[slots], np.asarray(sc.radii)[slots]), 0.2)
        zone, seg = a11.relay.rows[i]["zone"], a11.relay.seg
        off = None
        if zone == "handover":
            line = sn.lines[seg - 1]
            self.assertTrue(line - Y.HANDOVER_DEPTH_M - 1e-6 <= far <= line + 1e-6, (far, line))
            n = sn.axes[seg - 1][1]
            off = abs(math.degrees(Y.wrap(yaw - math.atan2(n[1], n[0]))))
            self.assertLessEqual(speed, a11.top_speed)
            side = abs(float((np.array((x, y)) - sn.axes[seg - 1][0]) @ np.array((-n[1], n[0]))))
            self.assertLessEqual(side, Y.HANDOVER_LATERAL_M + 1e-9)
        else:
            self.assertLessEqual(speed, R.SPEED_MPS)
        held = [R.past_gate(g, hull) for g in R.gates_of("fortress", sc, J.quarter_turn_xy)]
        self.assertEqual(held, [k < seg for k in range(2)], zone)
        self.assertEqual(a11.gate_paid[i].tolist(), held)
        if a11.relay.short:
            self.assertGreater(far, sn.lines[seg])                     # not arrived at the start
        if zone == "lap":
            self.assertAlmostEqual(math.hypot(x, y), Y.LAP_RADIUS_M, delta=Y.LAP_JITTER_M + 1e-6)
        return zone, off

    def test_mix(self):
        for seg in Y.SEGMENTS:
            env, obs = make(48, seg)
            a11, zones = env._a11, {}
            for i in range(48):
                zone, off = self.check(env, i)
                zones[zone] = zones.get(zone, 0) + 1
                if off is not None:
                    self.assertLessEqual(off, 45.0 + 1e-6)
                if seg != "centre" and zone in ("handover", "formal", "lap"):       # both clocks at 1
                    self.assertEqual(float(a11.clock_offset[i]), 0.0)
                    self.assertEqual(obs[i, 42:].tolist(), [1.0, 1.0])
                    if zone != "lap" or a11.relay.rows[i]["stretch"] > 1.0:   # a lap shorter than the formal way: less
                        self.assertGreater(float(obs[i, 2]), 0.97)
                elif zone != "formal":
                    self.assertGreater(float(a11.clock_offset[i]), 0.0, zone)
                self.assertGreater(float(a11.deadline[i]) - float(a11.clock_offset[i]), 3.0)
            print("\n  %s: %s, book %s" % (seg, zones, a11.relay.book))
            self.assertEqual(set(zones), {name for name, _ in Y.MIX[seg]})
            self.assertEqual(a11.relay.book["zones"], zones)
            self.assertEqual(a11.relay.book["fallback_to_handover"], 0)

    def test_shares(self):
        """The mix over many draws (one scene; no simulator state)."""
        env, _ = make(1, "lane")
        a11, sc = env._a11, env._journal_scenarios[0]
        built = a11.scenario_field(sc)
        a11.scenario_field = lambda scenario: built
        for seg in Y.SEGMENTS:
            a11.switches["relay_seg"] = seg
            relay = a11.relay = Y.Relay(a11)
            relay.draw_starts([0] * 1200, range(100, 1300), [sc] * 1200, np.zeros((1200, 2)), np.zeros(1200))
            got = {k: v / 1200.0 for k, v in relay.book["zones"].items()}
            print("\n  %s shares %s, fallback %d" % (seg, got, relay.book["fallback_to_handover"]))
            for name, share in Y.MIX[seg]:
                self.assertAlmostEqual(got[name], share, delta=0.05)
            self.assertLess(relay.book["fallback_to_handover"], 12)

    def test_exam_starts(self):
        for seg, starts, lo, hi in (("lane", "handover", 0, 45), ("centre", "handover", 0, 45), ("centre", "wide", 45, 90),
                                    ("lane", "wide", 45, 90)):
            env, _ = make(24, seg, starts)
            offs = []
            for i in range(24):
                zone, off = self.check(env, i)
                self.assertEqual(zone, "handover")
                offs.append(off)
            self.assertTrue(lo - 1e-6 <= min(offs) and max(offs) <= hi + 1e-6, offs)
        env, _ = make(4, "gate", "handover")
        self.assertEqual([r["zone"] for r in env._a11.relay.rows], ["formal"] * 4)
        self.assertEqual(env._a11.start_override, {})


class Lines(unittest.TestCase):
    def test_limits(self):
        """Segment lines = the whole course's x share; the shares of the three segments add up; charges keep the whole T_ext."""
        full, _ = make(6, "centre", "handover")
        gate, _ = make(6, "gate", "handover")
        lane, _ = make(6, "lane", "handover")
        for i in range(6):
            f, g, w = (e._a11.lines[i] for e in (full, gate, lane))
            _, sn = scene(lane, i)
            for a, b, k in ((g, gate, 0), (w, lane, 1)):
                share = (sn.arcs[k + 1] - sn.arcs[k]) / sn.length
                for name in ("standard_time_s", "extreme_time_s", "route_length_m"):
                    self.assertAlmostEqual(a[name], f[name] * share, places=9)
                self.assertAlmostEqual(float(b._a11.relay.full_extreme[i]), f["extreme_time_s"], places=9)
                v = A.judge_success("fortress", b.cfg.vehicle, a, True, a["standard_time_s"] - 0.1)
                self.assertTrue(v["on_time"])
                v = A.judge_success("fortress", b.cfg.vehicle, a, True, a["extreme_time_s"] + 0.1)
                self.assertFalse(v["success_vnext"])
            print("\n  row %d extreme: gate %.1f s, lane %.1f s, whole %.1f s" % (
                i, g["extreme_time_s"], w["extreme_time_s"], f["extreme_time_s"]), end="")

    def test_lap_stretch(self):
        env, _ = make(48, "gate")
        for i in range(48):
            r = env._a11.relay.rows[i]
            if r["zone"] == "lap":
                self.assertGreaterEqual(r["stretch"], 1.0)
                self.assertAlmostEqual(float(env._a11.relay.way[i]), max(float(env._a11.relay.end[i]),
                                       float(env._a11.relay.way[i]) / r["stretch"]), places=9)
            else:
                self.assertEqual(r["stretch"], 1.0)


class Runs(unittest.TestCase):
    def drive(self, seg, line="axis", speed=2.5, bow=0.0):
        n, cache = 3, {}

        def lead(sc):
            if id(sc) not in cache:
                sn = Y.Scene(sc, holder["a11"].route_polyline(sc), holder["a11"].hull_np, holder["a11"].hull_length,
                             J.quarter_turn_xy)
                cache[id(sc)] = sn.lead_line(Y.SEGMENTS.index(seg), line)
            return cache[id(sc)]
        holder = {}
        env = C17.make_env("fortress", attrs("fortress", route_starts="on", obs_clock="on", relay_seg=seg,
                                             relay_starts="handover", relay_line=line), n=n)
        holder["a11"] = env._a11
        C17.StartAwareScript(env, [follow(lead, speed)] * n)
        obs = env.reset()[0]["policy"]
        a11 = env._a11
        first, rows, last, total = {}, {}, obs, torch.zeros(n, dtype=torch.float64)
        trace = []
        for k in range(int(40.0 / speed / DT) + 200):
            env.episode_ticks = k
            obs, rew, te, tr, _ = env.step(torch.zeros(n, 2))
            obs = obs["policy"]
            live = [i for i in range(n) if i not in first]
            for i in live:
                total[i] += float(rew[i])
                if bool(te[i] | tr[i]):
                    first[i] = k
                    rows[i] = dict(a11.last_outcome[i], tick=k, last_way=float(last[i, 2]), total=float(total[i]))
            trace.append((obs[:, :3].clone(), a11.relay.lead.clone()))
            last = obs
            if len(first) == n:
                break
        return env, rows, trace, cache

    def test_arrival(self):
        """A hull driven along the line: the episode ends as an arrival when the whole hull is one hull length past the
        pillar circle, the way-left number falls to 0, the arrival value is the original table at the segment's lines."""
        for seg in ("gate", "lane"):
            env, rows, trace, _ = self.drive(seg)
            self.assertEqual(len(rows), 3)
            for i, r in rows.items():
                self.assertEqual((r["success"], r["tier"]), (True, "on_time"), r)
                self.assertLess(r["last_way"], 0.06)
                self.assertGreater(r["value"], 60.0)
                self.assertAlmostEqual(r["relay_gate_speed_mps"], 2.5, delta=1e-3)
                self.assertLess(abs(r["relay_gate_bow_deg"]), 1.0)
                self.assertEqual(r["gate_sum"], 5.0)                       # the segment's own gate, once
            for i, r in rows.items():                                      # each row's first episode
                seen = torch.stack([t[0][i] for t in trace[:r["tick"]]])
                self.assertTrue(bool((seen[1:, 2] - seen[:-1, 2] <= 1e-5).all()), i)
                self.assertGreater(float(seen[:, 0].min()), -0.2, i)        # never behind (a gate corner: about 90 deg)
            book = env._a11.relay.summary()
            print("\n  %s: value %s, progress %s, book %s" % (
                seg, [round(r["value"], 2) for r in rows.values()],
                [round(r["stage3_terms_raw"]["progress"], 2) for r in rows.values()], book["book"]["outcomes"]))
            self.assertGreaterEqual(len(book["handovers"]), 3)

    def test_not_before_the_line(self):
        """mark(): the vertex farthest from the centre decides; just outside = no arrival, just inside = arrival."""
        env, _ = make(2, "lane", "handover")
        relay, twin = env._a11.relay, env._journal_twin
        r = float(relay.line_radius[0])
        reach = env._a11.hull_np[:, 0].max()
        for eps, want in ((0.01, 1e-9), (-0.01, 1e9)):
            half = max(abs(v[1]) for v in env._a11.hull_np if v[0] > 0.0)
            x = math.sqrt((r + eps) ** 2 - half ** 2) - reach
            pose = torch.tensor([[x, 0.0, 0.0]] * 2, dtype=torch.float64)
            relay.mark(pose, torch.zeros(2, 3))
            self.assertAlmostEqual(float(twin.goal_radius[0]) / want, 1.0, places=5)

    def test_crash_wins(self):
        """A crash on the arrival tick is a crash; it is booked as an early crash when within 3 s of the start."""
        env, _ = make(2, "lane", "handover")
        original = env._a11.relay.mark

        def mark(pose, velocity):
            original(pose, velocity)
            env._journal_twin.goal_radius[:] = 1.0e9
            env._journal_twin.contact_since_step[0] = True
        env._a11.relay.mark = mark
        env.step(torch.zeros(2, 2))
        self.assertEqual([env._a11.last_outcome[i]["tier"] for i in range(2)], ["dangerous", "on_time"])
        self.assertTrue(env._a11.last_outcome[0]["relay_early_crash"])
        self.assertEqual(env._a11.relay.book["crash_within_3s"], {"handover": 1})

    def test_centre_feed_is_the_whole_course(self):
        """centre: target, distance divisor, clocks and lines are the ones of a relay-off env at the same place."""
        env, obs = make(6, "centre", "handover")
        for i in range(6):
            sc = env._journal_scenarios[i]
            x, y, yaw, _ = start_of(env, i)
            d = math.hypot(x, y)
            self.assertAlmostEqual(float(obs[i, 2]), d / math.hypot(*sc.start_xy), delta=2e-3)
            self.assertAlmostEqual(float(obs[i, 0]), math.cos(math.atan2(-y, -x) - yaw), delta=2e-3)
            t = float(env._a11.clock_offset[i])
            std, ext = env._a11.lines[i]["standard_time_s"], env._a11.lines[i]["extreme_time_s"]
            self.assertAlmostEqual(float(obs[i, 42]), max(-1.0, (std - t) / std), delta=1e-5)
            self.assertAlmostEqual(float(obs[i, 43]), (ext - t) / ext, delta=1e-5)
            self.assertEqual(float(env._journal_twin.goal_radius[i]), 2.0)
        env.step(torch.zeros(6, 2))
        self.assertTrue(bool((env._journal_twin.goal_radius == 2.0).all()))

    def test_lead_does_not_jump(self):
        """Pushed 1.5 m sideways the place on the line moves by at most a cut corner; the lead point stays 4 m ahead of it."""
        env, _ = make(4, "lane", "handover")
        relay = env._a11.relay
        for i in range(4):
            _, sn = scene(env, i)
            line = sn.lead_line(1, "axis")
            for s in np.arange(0.0, float(relay.end[i]) - 4.5, 0.4):
                (x, y), h, _ = route_at(line, float(s))
                p = torch.zeros((4, 2), dtype=torch.float64)
                p[i] = torch.tensor([x - 1.5 * math.sin(h), y + 1.5 * math.cos(h)])
                keep = relay.place.clone()
                keep[i] = s
                relay.place = keep
                lead, _ = relay.look(p)
                self.assertLess(abs(float(relay.place[i]) - s), 3.2)          # 1.5 m inside a square corner: 2 x 1.5 m
                (lx, ly), _, _ = route_at(line, float(relay.place[i]) + 4.0)
                self.assertLess(math.hypot(float(lead[i, 0]) - lx, float(lead[i, 1]) - ly), 1e-6)


class Exam(unittest.TestCase):
    """scripts/a11_relay_exam.py on the CPU harness (scripted hulls; the policy is a stand-in)."""

    def test_refusals(self):
        import a11_relay_exam as E
        for seed in (42, 11001, 11002, 11004, 41041, 41046, 31001):
            self.assertIsNotNone(E.seed_problem(seed), seed)
        for seed in (21030, 21031):
            self.assertIsNone(E.seed_problem(seed), seed)
        for seg in E.SEGMENTS:
            for norm in ("fixed2", "vessel_top"):
                sw = E.switches(seg, norm)
                flags = [v for k, v in enumerate(sw) if v.startswith("--a11") or sw[k - 1].startswith("--a11")]
                plan = C17.preflight(*flags, "--budget-timesteps", "16000", task="journal:fortress")["a11"]["switches"]
                self.assertEqual((plan["relay_seg"], plan["obs_speed_norm"], plan["relay_starts"]), (seg, norm, "handover"))

    def test_arrivals(self):
        import a11_relay_exam as E
        row = lambda t, o=0.0: dict(clock_time_s=t, clock_offset_s=o, standard_s=36.0, limit_3p9_s=39.0)  # noqa: E731
        got = E.arrivals([row(20.0, 5.0), row(36.0), row(36.1), row(39.0), row(39.1), row(54.0)])
        self.assertEqual(list(got.values()), [2, 2, 2, 37.55])
        self.assertIsNone(E.arrivals([])["median_arrival_s"])

    def test_evaluate(self):
        import types

        import a11_relay_exam as E
        n, cache, wrote = 4, {}, []

        def plan(t, start, sc):
            """Some rows stay; the others run along the axis line."""
            if start[0] > start[1]:
                return C17.stay(t, start, sc)
            line = cache.setdefault(id(sc), Y.Scene(sc, a11.route_polyline(sc), a11.hull_np, a11.hull_length,
                                                    J.quarter_turn_xy).lead_line(1, "axis"))
            (x, y), h, _ = route_at(line, 3.0 * t)
            return x, y, h, 3.0 * math.cos(h), 3.0 * math.sin(h)
        env = C17.make_env("fortress", attrs("fortress", route_starts="on", obs_clock="on", relay_seg="lane",
                                             relay_starts="handover"), n=n)
        a11 = env._a11
        C17.StartAwareScript(env, [plan] * n)
        env.reset()
        self.assertEqual(int(env.cfg.seed) == 21031, False)
        wrapped = types.SimpleNamespace(step=lambda a: env.step(a))
        phases = dict(E.PHASES)
        try:
            E.PHASES.update(handover=("handover", n), wide32=("wide", 2))
            got = E.evaluate(lambda obs: torch.zeros(n, 2), wrapped, env, torch, ("handover", "wide32"), 21031, 900.0,
                             lambda r: wrote.append({k: v["passed"] for k, v in r.items()}),
                             6000)                                            # control ticks here, no 10 Hz hold
        finally:
            E.PHASES.update(phases)
        self.assertEqual([len(w) for w in wrote], [1, 2])
        for name, need in (("handover", n), ("wide32", 2)):
            r = got[name]
            self.assertEqual((r["episodes"], r["unfinished"], len(r["rows"])), (need, 0, n))
            self.assertEqual(r["passed"], sum(row["tier"] in E.PASSED for row in r["rows"][:need]))
            self.assertEqual(r["passed"], sum(v for k, v in r.items() if k.startswith("arrived_")))
            for row in r["rows"]:
                if row["tier"] in E.PASSED:                        # driven at 3 m/s; k 3.6 / 3.9 / 5.4 of one direct time
                    self.assertEqual(row["tier"] == "on_time", row["clock_time_s"] <= row["standard_s"] + 1e-6)
                    self.assertAlmostEqual(row["clock_time_s"] - row["clock_offset_s"], row["relay_elapsed_s"], delta=0.02)
                self.assertAlmostEqual(row["limit_3p9_s"] / row["standard_s"], 3.9 / 3.6, places=6)
                self.assertAlmostEqual(row["limit_s"] / row["standard_s"], 5.4 / 3.6, delta=2e-4)
                sc = J.build_scenario("fortress", env.cfg.vehicle, int(env.cfg.journal_geometry_tier), 21031, row["row"],
                                      row["ordinal"], wall_version=env._journal_wall_version)
                sn = Y.Scene(sc, a11.route_polyline(sc), a11.hull_np, a11.hull_length, J.quarter_turn_xy)
                hull = R.hull_at(a11.hull_np, *row["start"][:3])                # the start belongs to a scene of seed 21031
                self.assertAlmostEqual(float(np.hypot(*hull.T).max()), sn.lines[0], delta=Y.HANDOVER_DEPTH_M + 1e-3)
                off = abs(math.degrees(Y.wrap(row["start"][2] - math.atan2(*sn.axes[0][1][::-1]))))
                self.assertTrue(off <= 45.01 if name == "handover" else 44.99 <= off <= 90.01, off)
        self.assertGreater(got["handover"]["passed"], 0)
        print("\n  exam: %s" % [{k: v for k, v in r.items() if k != "rows"} for r in got.values()])


if __name__ == "__main__":
    unittest.main(verbosity=2)
