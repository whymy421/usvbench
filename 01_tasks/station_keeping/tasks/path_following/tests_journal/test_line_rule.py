"""Path-following line rule / line reward / line observation (owner 2026-12-07), CPU tests.

Pure tracker tests (standing still, circling, going back, the corner jump, off the line) + the REAL PathFollowingEnv on
its CPU fixture with scripted motion (referee verdict, settlement, reward terms, observation, refusals, off = old).

Run: python -B tasks/path_following/tests_journal/test_line_rule.py   (CPU, 1 thread)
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
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
import torch  # noqa: E402

torch.set_num_threads(1)
import f3_fixtures as F  # noqa: E402

F.install_isaaclab_stubs()
import a11_family_test_support as H  # noqa: E402
import a11_eval_family_support as E  # noqa: E402

A = F.load("_shared.ppo_vnext_a11")
LR = F.load("path_following.line_rule")
PF = F.load("path_following.a11_path_following")
DT = H.CONTROL_DT
TASK = "journal:path_following"
VAR = "USVBENCH_PATH_LINE_RULE"
TRAIN = ["--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz", "10", "--a11-rw-terminal", "tiers5",
         "--a11-rw-astern-event", "vnext", "--a11-rw-line", "on", "--a11-obs-line", "on", "--budget-timesteps", "16000"]
FLAGS = ["--a11-obs-clock", "on", "--a11-decision-hz", "10", "--a11-obs-line", "on"]
ROUTE = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (40.0, 20.0)]        # two right-angle corners, gate radius 2


class Walk:
    """One tracker row moved by hand; gates counted by the referee's swept test."""

    def __init__(self, route=ROUTE):
        self.route = torch.tensor(route, dtype=torch.float64)
        self.t = LR.LineTracker(1, len(route) - 1)
        self.t.reset([0], self.route.unsqueeze(0), 2.0, self.route[:1])
        self.p, self.seg, self.pay, self.off = self.route[:1].clone(), 1, 0.0, 0.0

    def to(self, x, y, step=0.02, dt=DT):
        goal = torch.tensor([[x, y]], dtype=torch.float64)
        n = max(1, int(math.ceil(float((goal - self.p).norm()) / step)))
        start = self.p.clone()
        for k in range(1, n + 1):
            self.tick(start + (goal - start) * k / n, dt)
        return self

    def tick(self, q, dt=DT):
        if self.seg > self.t.gates:
            return
        c = self.route[self.seg:self.seg + 1]
        hit = F.jpf.OrderedPathTensorOracle.segment_hits_disk(self.p, q, c, torch.tensor([2.0], dtype=torch.float64))
        self.t.step(torch.tensor([True]), self.p, q, torch.tensor([self.seg]), hit, torch.tensor([dt], dtype=torch.float64))
        self.pay += float(self.t.tick_paid)
        self.off += float(self.t.tick_off)
        self.seg += int(hit)
        self.p = q.clone()


class Tracker(unittest.TestCase):
    def test_on_the_line(self):
        w = Walk().to(20, 0).to(20, 20).to(40, 20)
        # 18 + 18 (2 m of every leg lie before the corner's gate circle) + 18 paid at weight 1; the corner's 2 m unpaid
        self.assertAlmostEqual(w.pay, 18.0 + 18.0 + 18.0, places=6)
        self.assertEqual(w.off, 0.0)
        self.assertEqual(w.seg, 4)
        self.assertTrue(bool(w.t.ok()))
        self.assertAlmostEqual(float(w.t.distance), 58.0, places=6)

    def test_standing_still(self):
        w = Walk()
        for _ in range(600):
            w.tick(w.p.clone())
        self.assertEqual((w.pay, w.off, float(w.t.distance), float(w.t.off_share())), (0.0, 0.0, 0.0, 0.0))
        w.to(5, 3)                               # standing still OFF the line costs time
        off = w.off
        for _ in range(60):
            w.tick(w.p.clone())
        self.assertAlmostEqual(w.off - off, 1.0, places=9)

    def test_going_back_is_not_paid_twice(self):
        w = Walk().to(10, 0)
        first = w.pay
        w.to(3, 0).to(10, 0)
        self.assertAlmostEqual(w.pay, first, places=9)
        w.to(12, 0)
        self.assertAlmostEqual(w.pay, 12.0, places=6)

    def test_circling_is_not_paid(self):
        w = Walk().to(10, 0)
        for k in range(720):
            a = k * math.pi / 180.0
            w.tick(torch.tensor([[9.0 + math.cos(a), math.sin(a)]], dtype=torch.float64))
        self.assertAlmostEqual(w.pay, 10.0, places=2)
        self.assertGreater(float(w.t.distance), 20.0)

    def test_off_line_metres_are_gone(self):
        w = Walk().to(0, 3).to(10, 3)                 # 10 m ahead, 3 m off: nothing paid, the farthest arc still moves
        self.assertAlmostEqual(w.pay, 0.0, places=9)
        w.to(10, 0)
        w.to(0, 0).to(10, 0)                          # on the line over the same metres: still nothing
        self.assertAlmostEqual(w.pay, 0.0, places=6)
        w.to(11, 0)
        self.assertAlmostEqual(w.pay, 1.0, places=6)

    def test_half_weight_and_split_at_two_metres(self):
        w = Walk().to(0, 1)
        w.to(10, 1)
        self.assertAlmostEqual(w.pay, 5.0, places=6)
        v = Walk()
        v.tick(torch.tensor([[0.0, 4.0]], dtype=torch.float64), dt=1.0)     # one move across the 2 m line: half is off
        self.assertAlmostEqual(float(v.t.off_distance), 2.0, places=9)
        self.assertAlmostEqual(v.off, 0.5, places=9)

    def test_pay_is_cut_at_two_metres(self):
        w = Walk()
        w.tick(torch.tensor([[0.0, 1.0]], dtype=torch.float64))
        w.tick(torch.tensor([[4.0, 5.0]], dtype=torch.float64))     # e 1 -> 5 over 4 new metres: on line for the first
        self.assertAlmostEqual(w.pay, 0.25, places=9)

    def test_corner_segment_is_locked(self):
        """Cutting across from leg 1 to leg 2 without gate 1: leg 2 is nearer, the boat is still judged on leg 1."""
        w = Walk().to(10, 0).to(19.0, 9.0)
        self.assertEqual(w.seg, 1)
        self.assertGreater(float(w.t.off_distance), 8.0)
        before = w.pay
        w.to(19.0, 15.0)
        self.assertAlmostEqual(w.pay, before, places=9)

    def test_gate_tick_is_split(self):
        """One long tick through gate 1: leg 1 up to the circle (18 m), the rest on leg 2 from its own projection."""
        w = Walk().to(17.0, 0.0)
        w.tick(torch.tensor([[21.0, 0.0]], dtype=torch.float64))
        self.assertEqual(w.seg, 2)
        self.assertAlmostEqual(w.pay, 18.0, places=6)
        self.assertAlmostEqual(float(w.t.best), 0.0, places=9)
        self.assertAlmostEqual(float(w.t.distance), 21.0, places=6)

    def test_ninety_percent_boundary(self):
        t = LR.LineTracker(3, 1)
        t.distance[:] = 100.0
        t.off_distance[:] = torch.tensor([9.9, 10.0, 10.1], dtype=torch.float64)
        self.assertEqual(t.ok().tolist(), [True, True, False])

    def test_signed_offset_and_direction(self):
        a, b = torch.tensor([[0.0, 0.0]]), torch.tensor([[10.0, 0.0]])
        s, g = LR.signed_offset_and_direction(torch.tensor([[3.0, 1.5]]), torch.tensor([[0.0, -1.0]]), a, b)
        self.assertAlmostEqual(float(s), 1.5)
        self.assertAlmostEqual(float(g), math.pi / 2)

    def test_offline_judge_equals_tracker(self):
        xs = [(0.02 * k, 1.0) for k in range(0, 2000)]
        out = LR.judge_track([(0.0, 0.0)] + xs, [DT * k for k in range(len(xs) + 1)], [(0, 0), (20, 0)], 2.0)
        self.assertEqual(out["gates"], 1)
        self.assertTrue(out["record"]["line_ok"])


def make_cfg(n):
    return F.journal_cfg("blueboat_v2", num_envs=n, episodes=3)


def build(n):
    def f(blk):
        cfg = make_cfg(n)
        H.A11T.configure(cfg, blk)
        return F.make_env(cfg)
    return f


def info(env, i):
    layout = env._journal_layouts[i]
    route = [tuple(float(v) for v in q) for q in F.jpf.route_of(layout)]
    lines = env._a11.lines[i] if getattr(env, "_a11", None) is not None and env._a11.lines[i] is not None else \
        A.episode_lines("path_following", "blueboat_v2", float(layout.deadline_s), [], A.referee.load_table())
    return {"route": route, "lines": lines}


def zigzag(points, amplitude):
    """Through every gate, but every leg leaves the line by ``amplitude`` metres for most of its length."""
    out = [points[0]]
    for a, b in zip(points[:-1], points[1:]):
        ll = math.hypot(b[0] - a[0], b[1] - a[1])
        ux, uy = (b[0] - a[0]) / ll, (b[1] - a[1]) / ll
        for s in (0.2 * ll, 0.8 * ll):
            out.append((a[0] + ux * s - uy * amplitude, a[1] + uy * s + ux * amplitude))
        out.append(b)
    return out


def fast(inf, length):
    return length / (0.6 * inf["lines"]["standard_time_s"])


OUT = lambda inf: 500.0     # noqa: E731


class WithRule(unittest.TestCase):
    def setUp(self):
        self.old = os.environ.get(VAR)
        os.environ[VAR] = LR.RULE

    def tearDown(self):
        os.environ.pop(VAR, None)
        if self.old is not None:
            os.environ[VAR] = self.old


class Env(WithRule):
    def test_settlement(self):
        line = lambda inf: inf["route"]                        # noqa: E731
        plans = [H.plan_path(line, fast), H.plan_path(lambda inf: zigzag(inf["route"], 5.0), fast),
                 H.plan_path(line, lambda inf, length: length / (1.3 * inf["lines"]["standard_time_s"])), H.plan_stay(),
                 H.plan_out_at(30, OUT), H.plan_astern(5.0)]
        pipe = H.Pipeline(TASK, "blueboat", TRAIN, build(len(plans)), plans, info)
        try:
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=4000)
            scale = pipe.scale()
        finally:
            pipe.close()
        self.assertEqual([o["tier"] for o in outcome], ["on_time", "safe_failure", "late", "safe_failure", "dangerous",
                                                        "abnormal_timeout"])
        self.assertEqual([o["value"] for o in outcome], [60.0, 0.0, 35.0, -5.0, -60.0, -25.0])
        self.assertEqual([o["line_short"] for o in outcome], [False, True, False, False, False, False])
        self.assertEqual((outcome[1]["code"], outcome[1]["success"]), (3, False))
        self.assertLess(outcome[1]["line_rule"]["on_line_share"], 0.9)
        totals = [sum(r) / scale for r in rewards]
        terms = [o["stage3_terms_raw"] for o in outcome]
        print("\n  line reward totals: %s" % ["%.2f" % v for v in totals])
        # on the line: about 28 (4 legs, the 2 m before each corner's circle unpaid), nothing taken back
        self.assertAlmostEqual(totals[0], 60.0 + terms[0]["progress"], delta=0.2)
        self.assertGreater(terms[0]["progress"], 25.0)
        self.assertEqual(terms[0]["offline"], 0.0)
        # zigzag: the off-line charge is there and capped at 6
        self.assertGreater(terms[1]["offline"], 1.0)
        self.assertLessEqual(terms[1]["offline"], 6.0 + 1e-9)
        self.assertAlmostEqual(totals[1], terms[1]["progress"] - terms[1]["offline"], delta=0.2)
        self.assertEqual(terms[3]["progress"], 0.0)
        self.assertAlmostEqual(totals[3], -5.0, delta=0.05)
        self.assertGreater(totals[0], totals[2])
        self.assertGreater(totals[2], totals[1])
        self.assertGreater(totals[1], totals[3])

    def test_off_cap(self):
        def plan(t, inf):                                   # 4 m beside leg 1, out of it for ever
            (ax, ay), (bx, by) = inf["route"][0], inf["route"][1]
            ll = math.hypot(bx - ax, by - ay)
            ux, uy = (bx - ax) / ll, (by - ay) / ll
            e = min(4.0, t)
            return ax + ux * 5 - uy * e, ay + uy * 5 + ux * e, math.atan2(uy, ux), 0.0, 0.0
        cfg = make_cfg(1)
        for k, v in {"rw_terminal": "tiers5", "rw_line": "on", "line_params": {"off_rate": "1", "off_cap": "3"}}.items():
            setattr(cfg, k, v)
        env = F.make_env(cfg)
        H.Script(env, [plan], info)
        env.reset()
        for _ in range(int(8.0 / DT)):
            env.step(torch.zeros(1, 2))
        self.assertAlmostEqual(float(env._a11.ep_terms["offline"][0]), 3.0, places=6)

    def test_danger_beats_line_short(self):
        o = F.jpf.OrderedPathTensorOracle
        self.assertTrue(hasattr(o, "step"))
        plans = [H.plan_path(lambda inf: zigzag(inf["route"], 5.0), fast, then_out=(0.9, OUT))]
        pipe = H.Pipeline(TASK, "blueboat", TRAIN, build(1), plans, info)
        try:
            _, _, outcome = pipe.run_first_episodes(max_steps=4000)
        finally:
            pipe.close()
        self.assertEqual((outcome[0]["tier"], outcome[0]["value"]), ("dangerous", -60.0))

    def test_certificate_fields(self):
        env = F.make_env(make_cfg(1))
        self.assertIsNone(env._a11)                          # PID / MPPI style run: no A11 state, the rule still judges
        H.Script(env, [H.plan_path(lambda inf: zigzag(inf["route"], 5.0), fast)], info)
        env.reset()
        for _ in range(8000):
            _, _, te, tr, _ = env.step(torch.zeros(1, 2))
            if bool((te | tr)[0]):
                break
        self.assertTrue(bool(tr[0]) and not bool(te[0]))
        fields = env.journal_episode_results[0].evaluator_fields()
        self.assertFalse(fields["episode_success"])
        self.assertEqual(fields["ordered_gates_completed"], 4)
        self.assertEqual(fields["termination_reason_name"].lower(), "timeout")
        self.assertTrue(fields["path_line_rule"]["line_short"])

    def test_observation_train_equals_eval(self):
        fam = E.Family(TASK, make_cfg, F.make_env,
                       lambda n: ([H.plan_path(lambda inf: zigzag(inf["route"], 3.0), lambda inf, length: 1.5),
                                   H.plan_spin(1.0), H.plan_astern(5.0), H.plan_out_at(40, OUT)] * n)[:n], info)
        rep = E.observation_equality(self, fam, TRAIN, FLAGS, steps=200)
        self.assertEqual((rep["base"], rep["obs_dim"]), (43, 48))

    def test_observation_values(self):
        cfg = make_cfg(1)
        cfg.obs_clock, cfg.obs_line = "on", "on"
        env = F.make_env(cfg)

        def plan(t, inf):
            (ax, ay), (bx, by) = inf["route"][0], inf["route"][1]
            ll = math.hypot(bx - ax, by - ay)
            ux, uy = (bx - ax) / ll, (by - ay) / ll
            e = min(3.0, t)
            return ax + ux * 4 - uy * e, ay + uy * 4 + ux * e, math.atan2(uy, ux) - 0.5, 0.0, 0.0
        H.Script(env, [plan], info)
        env.reset()
        for _ in range(int(4.0 / DT)):
            obs = env.step(torch.zeros(1, 2))[0]["policy"]
        self.assertEqual(obs.shape[1], 48)
        off, angle, share = obs[0, -3:].tolist()
        self.assertAlmostEqual(off, 1.5, places=3)
        self.assertAlmostEqual(angle, 0.5 / math.pi, places=3)
        self.assertTrue(0.0 < share < 1.0)


class Refusals(unittest.TestCase):
    def test_needs_the_rule(self):
        self.assertIsNone(LR.selected())
        cfg = make_cfg(1)
        cfg.rw_terminal, cfg.rw_line = "tiers5", "on"
        with self.assertRaises(A.A11Error):
            F.make_env(cfg)
        cfg = make_cfg(1)
        cfg.obs_line = "on"
        with self.assertRaises(A.A11Error):
            F.make_env(cfg)

    def test_off_is_the_old_rule(self):
        env = F.make_env(make_cfg(1))
        self.assertIsNone(env._journal_oracle.line)
        H.Script(env, [H.plan_path(lambda inf: zigzag(inf["route"], 5.0), fast)], info)
        env.reset()
        for _ in range(8000):
            _, _, te, tr, _ = env.step(torch.zeros(1, 2))
            if bool((te | tr)[0]):
                break
        fields = env.journal_episode_results[0].evaluator_fields()
        self.assertTrue(fields["episode_success"])
        self.assertNotIn("path_line_rule", fields)

    def test_bad_values(self):
        os.environ[VAR] = "line80"
        try:
            with self.assertRaises(ValueError):
                LR.selected()
        finally:
            os.environ.pop(VAR)
        with self.assertRaises(ValueError):
            LR.check_vessel("wamv_v2")
        LR.check_vessel("blueboat_v2")
        with self.assertRaises(A.A11Error):
            PF.check_line_params({"nope": 1})

    def test_trainer_combinations(self):
        blk = H.preflight(TASK, "blueboat", TRAIN + ["--a11-line-params", "off_rate=0.3"])["a11"]
        self.assertEqual(blk["line_params"], {"off_rate": "0.3"})
        self.assertEqual(blk["obs_extra"], 5)
        base = [a for a in TRAIN]
        for extra in (["--a11-rw-progress-amp", "vnext"], ["--a11-rw-offline", "on"]):
            with self.assertRaises(H.T.TrainingRefusal, msg=str(extra)):
                H.preflight(TASK, "blueboat", base + extra)
        with self.assertRaises(H.T.TrainingRefusal):
            H.preflight(TASK, "blueboat", ["--a11-line-params", "off_rate=0.3"])
        with self.assertRaises(H.T.TrainingRefusal):
            H.preflight("journal:scatter", "blueboat", ["--a11-obs-line", "on"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
