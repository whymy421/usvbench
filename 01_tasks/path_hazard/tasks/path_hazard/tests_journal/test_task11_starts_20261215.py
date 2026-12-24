"""Task 11 v3 (12-15 via 总管): part-way starts (route_starts on path_hazard) and rw_task11_lag std1. CPU tests:
  * the std1 schedule / charge by hand and against the narrow gate's numbers; totals kept in a success, cap 40;
  * switch wiring: combinations, trainer flags, the evaluation refuses both;
  * the draws over many layouts: the rules of the docstring, the share of the legs, how often no point is found;
  * the env: pre-latched gates (referee, stage, passage twin, target), progress from Phi(start), clock, deadline, a
    part-way start sailed home succeeds and is paid for the rest only; a still one fails at the shifted deadline;
  * a mixture with intruder components: those episodes always start formally, 40 % of ALL start part-way.
Run: python -B tasks/path_hazard/tests_journal/test_task11_starts_20261215.py   (CPU, 1 thread)"""
from __future__ import annotations

import importlib
import importlib.util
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
import test_task11_bing_20261215 as B  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

A, TM, PH, H, F, DT = B.A, B.TM, B.PH, B.H, B.F, B.DT
ROUTE = importlib.import_module("tasks.hazard_nav.a11_route")
J = importlib.import_module("tasks.path_hazard.path_hazard_journal")
NEW = {"rw_task11_lag": "std1", "route_starts": "on"}
ATTRS = dict(B.TRAIN_ATTRS, **NEW)
N = 12


def rest_of_witness(info, speed_share=0.55):
    """From the start pose along the rest of the witness route."""
    env, i = info["env"], info["row"]
    layout, ov = env._jph_layouts[i], env._a11.start_override.get(i)
    line, legs = PH.witness_legs(layout)
    if ov is None:
        return [tuple(p) for p in line]
    arcs = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))))
    q = np.array(ov[:2])
    best = None
    for k in range(len(line) - 1):                           # nearest point on the leg the boat started on
        e = line[k + 1] - line[k]
        ll = float(e @ e)
        if ll <= 0.0:
            continue
        t = min(1.0, max(0.0, float((q - line[k]) @ e) / ll))
        s = arcs[k] + t * math.sqrt(ll)
        if not legs[ov[4]][0] - 1e-6 <= s <= legs[ov[4]][1] + 1e-6:
            continue
        d = float(np.hypot(*(q - line[k] - t * e)))
        if best is None or d < best[0]:
            best = (d, k, line[k] + t * e)
    # rejoin further ahead, on a straight line clear of the pillars (the witness route passes them 0.2 m off the hull)
    c, r = np.asarray(layout.centers, float), np.asarray(layout.radii, float)
    s0 = arcs[best[1]] + float(np.hypot(*(best[2] - line[best[1]])))
    join = None
    for s in np.arange(s0, min(s0 + 10.0, legs[ov[4]][1]) + 0.25, 0.25):
        s = min(float(s), legs[ov[4]][1])
        k = min(int(np.searchsorted(arcs, s, side="right")) - 1, len(line) - 2)
        t = line[k] + (line[k + 1] - line[k]) * (s - arcs[k]) / (arcs[k + 1] - arcs[k])
        e = t - q
        u = np.clip(((c - q) @ e) / max(float(e @ e), 1e-9), 0.0, 1.0)
        gap = float((np.hypot(*(c - q - u[:, None] * e).T) - r).min())
        if join is None or gap > join[0] + 1e-9:
            join = (gap, k, t)
        if gap >= 1.0 and s > s0 + 1.0:
            break
    return [tuple(q), tuple(join[2])] + [tuple(p) for p in line[join[1] + 1:]]


def plan_home(speed=1.6):
    return H.plan_path(rest_of_witness, lambda info, length: speed)


class Charge(unittest.TestCase):
    def test_hand(self):
        s = lambda t: TM.task11_std_schedule_m(t, 60.0, 32.0)                      # noqa: E731
        self.assertEqual((s(0.0), s(2.0), s(17.0), s(32.0), s(50.0)), (0.0, 0.0, 30.0, 60.0, 60.0))

        def step(t, done, charged=0.0):
            f = lambda v: torch.tensor([v], dtype=torch.float64)                     # noqa: E731
            c, b = TM.task11_std_lag_step(f(t), f(done), f(60.0), f(32.0), DT, f(charged))
            return float(c[0]), bool(b[0])
        self.assertEqual(step(17.0, 27.01), (0.0, False))                            # 2.99 m behind
        c, b = step(17.0, 26.99)
        self.assertTrue(b)
        self.assertAlmostEqual(c, 1.5 * DT, places=15)
        self.assertEqual(step(17.0, 0.0, 40.0), (0.0, True))
        self.assertAlmostEqual(step(17.0, 0.0, 39.99)[0], 0.01, places=12)
        self.assertEqual((TM.TASK11_STD_START_S, TM.TASK11_STD_MARGIN_M, TM.TASK11_STD_RATE, TM.TASK11_STD_CAP),
                         (2.0, 3.0, 1.5, 40.0))

    def test_a_start_is_never_behind(self):
        """The clock offset p T_d f, f <= 1.4 < 1.5: at the start the schedule is never ahead of the metres done."""
        for p in (0.05, 0.25, 0.5, 0.9):
            due = TM.task11_std_schedule_m(p * 22.46 * 1.4, 59.0, 33.69)
            self.assertLess(due, p * 60.0)


class Wiring(unittest.TestCase):
    def test_combinations(self):
        good = dict(A.DEFAULTS, **dict(B.SW, **NEW))
        self.assertEqual(A.family_problems("path_hazard", "path_hazard", good), [])
        for bad in ({"rw_task11": "off"}, {"rw_task11": "off", "rw_task11_lag": "v2"}, {"curriculum": "on"},
                    {"kext_table": "v1"}):
            self.assertTrue(A.family_problems("path_hazard", "path_hazard", dict(good, **bad)), bad)
        old = dict(A.DEFAULTS, rw_terminal="tiers5", rw_progress_amp="vnext", rw_route="max", route_starts="on")
        self.assertTrue(A.family_problems("path_hazard", "path_hazard", old))          # the old route reward: still refused
        self.assertTrue(A.family_problems("hazard_nav", "reach", dict(A.DEFAULTS, rw_task11_lag="std1")))
        self.assertEqual(A.SWITCHES["rw_task11_lag"], ("v2", "std1"))
        self.assertEqual(H.A11T.STAGE3_VALUES["rw_task11_lag"], ("v2", "std1"))
        self.assertEqual((B.IO.TRAINING_ONLY_SWITCHES["rw_task11_lag"], B.IO.TRAINING_ONLY_SWITCHES["route_starts"]),
                         ("v2", "off"))

    def test_trainer(self):
        flags = B.TRAIN_FLAGS + ["--a11-rw-task11-lag", "std1", "--a11-route-starts", "on"]
        blk = H.preflight(B.TASK, "blueboat", flags)["a11"]
        base = H.preflight(B.TASK, "blueboat", B.TRAIN_FLAGS)["a11"]
        self.assertEqual((blk["switches"]["rw_task11_lag"], blk["switches"]["route_starts"]), ("std1", "on"))
        self.assertEqual((base["switches"]["rw_task11_lag"], base["switches"]["route_starts"]), ("v2", "off"))
        self.assertEqual(blk["gamma_vnext"], base["gamma_vnext"])


class Draws(unittest.TestCase):
    def test_many_layouts(self):
        hull = np.asarray(TM.vessel_constants("blueboat_v2")["vertices_com"], dtype=np.float64)
        got, none, tries, p_by_leg = [0] * 4, [0] * 4, [], [[] for _ in range(4)]
        near_gate, behind = [], 0
        for env in range(40):
            for ep in range(3):
                layout = J.journal_layout("blueboat_v2", 2, 42, env, ep)
                line, legs = PH.witness_legs(layout)
                self.assertEqual(len(legs), len(layout.waypoints))
                segs = sorted(int(s) for s in layout.extras["designated_blocker_segments"])
                c, r = np.asarray(layout.centers, float), np.asarray(layout.radii, float)
                blockers = {k: (c[j, 0], c[j, 1], r[j]) for j, k in enumerate(segs)}
                tab = PH.detour_tables(J.route_points(layout), blockers, 0.2 + 0.5)
                tab = {k: torch.as_tensor(v, dtype=torch.float64).unsqueeze(0) for k, v in tab.items()}
                gates = np.asarray(layout.waypoints, float)
                rad = float(layout.params["gate_radius_m"])
                for leg in range(4):
                    s = PH.draw_start(np.random.default_rng([7, env, ep, leg]), layout, hull, leg)
                    if s is None:
                        none[leg] += 1
                        continue
                    x, y, yaw, v, k = s
                    got[leg] += 1
                    tries.append(k)
                    q = np.array((x, y))
                    self.assertGreaterEqual(float((np.hypot(*(c - q).T) - r).min()), 1.5)
                    self.assertGreaterEqual(ROUTE.hull_clearance(ROUTE.hull_at(hull, x, y, yaw), c, r), 1.5)
                    near_gate.append(float(np.hypot(*(q - gates[leg]))) - rad)
                    self.assertGreaterEqual(near_gate[-1], 1.0 - 1e-9)
                    self.assertTrue(0.0 <= v <= 2.0)
                    p = float(PH.detour_progress(torch.tensor([[x, y]], dtype=torch.float64), tab,
                                                 torch.tensor([leg + 1]))[0][0])
                    cum = tab["cum"][0] / tab["cum"][0, -1]
                    p_by_leg[leg].append(p)
                    behind += int(not float(cum[leg]) - 0.06 <= p <= float(cum[leg + 1]) + 1e-9)
        print("\n  starts found by leg %s, no point %s, tries mean %.1f max %d, centre to next gate circle min %.2f m"
              % (got, none, float(np.mean(tries)), max(tries), min(near_gate)))
        print("  progress share by leg: %s; outside its leg's range: %d of %d"
              % ([(round(min(v), 3), round(float(np.mean(v)), 3), round(max(v), 3)) for v in p_by_leg], behind, sum(got)))
        self.assertLess(sum(none), 0.05 * (sum(got) + sum(none)))
        self.assertEqual(behind, 0)


class EnvStarts(unittest.TestCase):
    def build(self, plan, attrs=ATTRS, n=N, share=1.0):
        env = B.make_env(attrs, n)
        if share is not None:
            env._a11.start_share = share                                     # every row part-way (the draws are tested apart)
        H.Script(env, [plan() for _ in range(n)], B.info)
        env.first_obs = env.reset()[0]["policy"].clone()
        return env

    def test_reset_state(self):
        env = self.build(H.plan_stay)
        a, o = env._a11, env._jph_oracle
        print("\n  draws %s" % a.start_book)
        self.assertGreater(a.start_book["route"], N // 2)
        self.assertGreater(sum(1 for k in a.start_book["legs"] if k), 2)
        obs = env.first_obs
        for i in range(N):
            ov = a.start_override.get(i)
            if ov is None:
                self.assertEqual((float(a.clock_offset[i]), float(a.phi_prev[i]), int(o.next_gate[i])), (0.0, 0.0, 1))
                continue
            k = ov[4]
            self.assertEqual(int(o.next_gate[i]), k + 1)
            self.assertEqual(int(env.gates_passed[i]), k)
            self.assertEqual(int(env._jph_threading.current[i]), k)
            self.assertEqual(torch.isfinite(o.gate_times[i]).tolist(), [j < k for j in range(4)])
            self.assertEqual(a.gate_paid[i].tolist(), [j < k for j in range(4)])
            self.assertAlmostEqual(float(obs[i, 3]), k / 4.0, places=6)                   # the observed stage
            gate = env._jph_waypoints[i, k]
            d = math.hypot(float(gate[0]) - ov[0], float(gate[1]) - ov[1])
            self.assertAlmostEqual(float(env._prev_target_distance[i]), d, places=4)
            self.assertAlmostEqual(float(o.prev_xy[i, 0]), ov[0], places=9)
            self.assertAlmostEqual(float(o.deadline[i]) + float(a.clock_offset[i]), float(a.deadline[i]), places=6)
            self.assertAlmostEqual(float(a.phi_prev[i]), 20.0 * a.start_p[i], places=9)
            ticks = float(a.clock_offset[i]) / DT
            self.assertAlmostEqual(ticks, round(ticks), places=6)
            f = float(a.clock_offset[i]) / max(a.start_p[i] * float(a.direct[i]), 1e-9)
            if a.start_p[i] > 0.05:
                self.assertTrue(1.1 - 0.02 <= f <= 1.4 + 0.02, f)
            speed = math.hypot(float(env.robot.data.root_com_vel_w[i, 0]), float(env.robot.data.root_com_vel_w[i, 1]))
            self.assertAlmostEqual(speed, ov[3], places=5)
        for _ in range(30):
            env.step(torch.zeros(N, 2))
        self.assertTrue(bool((a.gate_sum == 0.0).all()))                                # nothing paid standing still
        self.assertLess(float(a.ep_terms["progress"].abs().max()), 1e-4)
        self.assertEqual(float(a.lag_charged.abs().max()), 0.0)

    def test_sailed_home(self):
        env = self.build(plan_home)
        a = env._a11
        kinds, p0, off = list(a.start_kind), list(a.start_p), a.clock_offset.clone()
        gone = {i: a.start_override[i][4] for i in a.start_override}
        first = B.first_episodes(env, N)
        seen = {}
        for i, o in enumerate(first):
            t11 = o["task11"]
            self.assertEqual(t11["route_start"], kinds[i])
            self.assertIn(o["tier"], ("on_time", "late"), (i, o))
            self.assertEqual(t11["gate_sum"], 3.0 * (4 - gone.get(i, 0)))
            self.assertAlmostEqual(o["value"], TM.task11_arrival(o["time_to_success_s"], t11["direct_time_s"],
                                                                 o["standard_time_s"], o["extreme_time_s"])
                                   - (15.0 if o["tier"] == "late" else 0.0), places=9)
            self.assertGreater(o["time_to_success_s"], float(off[i]))
            prog = o["stage3_terms_raw"]["progress"]
            self.assertLessEqual(prog, 20.0 * (1.0 - p0[i]) + 1e-6)
            self.assertGreater(prog, 20.0 * (1.0 - p0[i]) - 2.0)                          # the goal circle's radius is left
            seen[kinds[i]] = seen.get(kinds[i], 0) + 1
        print("\n  sailed home: %s; outcomes %s" % (seen, a.start_outcomes))
        counts = a.tier_counts()
        self.assertEqual(sum(counts.values()), sum(a.counts.values()))
        self.assertGreater(counts["part_way_on_time"] + counts["part_way_late"], 0)

    def test_still(self):
        env = self.build(H.plan_stay)
        a = env._a11
        left = env._jph_oracle.deadline.clone()
        ended = [None] * N
        tick = {"k": 0}

        def per_tick(done):
            tick["k"] += 1
            for i in done.reshape(-1).nonzero().flatten().tolist():
                ended[i] = ended[i] or tick["k"]
        first = B.first_episodes(env, N, per_tick=per_tick)
        for i, o in enumerate(first):
            self.assertEqual((o["tier"], o["value"]), ("safe_failure", -15.0))
            self.assertEqual(ended[i], int(round(float(left[i]) / DT)))
            self.assertGreater(o["task11"]["lag_charged"], 0.0)                      # 0.5 / s: the cap is not always reached
            self.assertLessEqual(o["task11"]["lag_charged"], 40.0 + 1e-9)
            self.assertEqual(o["task11"]["gate_sum"], 0.0)
        print("\n  still part-way starts: shortest time left %.1f s, T_ext %.1f s"
              % (float(left.min()), float(a.extreme.min())))

    def test_smoke_evidence(self):
        """The rental GPU smoke's checker accepts the evidence of part-way episodes (clock offset, twin deadline on 丙)."""
        env = self.build(H.plan_stay)
        a = env._a11
        evidence, C = B.load_script("mix_d2_evidence"), B.load_script("check_mix_d2_smoke")
        ref, why = C.reference("path_hazard", "blueboat_v2")
        self.assertIsNone(why)
        bing = C.a11_reference("path_hazard", ref, B.BING_SHA)[0]
        rec = types.SimpleNamespace(env=env)
        k1, u, part = float(ref["columns"]["calm"]["0"]), C.U_TOP_MPS["blueboat_v2"], 0
        for i in range(N):
            dl = evidence.Recorder._deadline(rec, i)
            frozen = dl["a11_lines"]["frozen_deadline_s"]
            ext = k1 * (frozen / 2.0) / u
            x = {"level": 0, "component": "calm", "deadline": dl,
                 "runtime_cap": {"components": [], "k_extreme": k1, "k_extreme_source": "calm", "extreme_time_s": ext,
                                 "frozen_deadline_s": frozen, "runtime_cap_s": max(frozen, C.tick_ceil(1.2 * ext, DT))}}
            got, why = C.expected_deadline(x, "a11_tiers5", DT, ref, True, "path_hazard", bing)
            self.assertIsNone(why, (i, a.start_kind[i]))
            self.assertAlmostEqual(got, float(a.deadline[i]) - float(a.clock_offset[i]), places=6)
            if float(a.clock_offset[i]) > 0.0:
                part += 1
                self.assertIsNotNone(C.expected_deadline(x, "a11_tiers5", DT, ref, False, "path_hazard", bing)[1])
        self.assertGreater(part, N // 2)
        print("\n  smoke checker: %d part-way episodes of %d accepted" % (part, N))


class Mixture(unittest.TestCase):
    def test_intruder_components_start_formally(self):
        spec = importlib.util.spec_from_file_location("ph_g19b", HERE / "test_g19b_training_pool.py")
        self.assertIsNotNone(spec)
        mix_mod = importlib.import_module("tasks._shared.conditions.training_mixture")
        config = importlib.import_module("tasks._shared.conditions.appearing.config")
        m = mix_mod.TrainingMixture(seed=42, task="path_hazard", vessel="blueboat_v2",
                                    appearing_wired="path_hazard" in config.WIRED_TASKS, purpose="training_smoke",
                                    mode="d1_d2", hazard_rule=importlib.import_module(
                                        "tasks._shared.conditions.sa_hazard.core").RULE_VERSION)
        n = 64
        env = B.make_env(dict(ATTRS), 2)
        a = env._a11
        a.start_share = None
        a.env = types.SimpleNamespace(cfg=types.SimpleNamespace(seed=42, num_waypoints=4),
                                      _conditions=types.SimpleNamespace(training_mixture=m))
        names, kinds, total, part = {}, {}, 0, 0
        layouts = [J.journal_layout("blueboat_v2", 2, 42, e, 0) for e in range(n)]
        for ep in range(60):
            ids = list(range(n))
            xy, yaw = torch.zeros((n, 2), dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
            passed, speeds = a.route_draw_starts(ids, [ep] * n, layouts, xy, yaw)
            for i in ids:
                name = m.component(i, ep).split(".")[0]
                names[name] = names.get(name, 0) + 1
                total += 1
                if i in a.start_override:
                    part += 1
                    kinds[name] = kinds.get(name, 0) + 1
                else:
                    self.assertEqual((passed[i], float(speeds[i]), float(xy[i].abs().sum())), (0, 0.0, 0.0))
        print("\n  mixture episodes %s\n  part-way %s = %.3f of all; book %s" % (names, kinds, part / total, a.start_book))
        self.assertFalse(set(kinds) & {"dynamic", "appearing"})
        self.assertTrue(set(names) & {"dynamic", "appearing"})
        self.assertAlmostEqual(part / total, 0.40, delta=0.025)


if __name__ == "__main__":
    unittest.main(verbosity=2)