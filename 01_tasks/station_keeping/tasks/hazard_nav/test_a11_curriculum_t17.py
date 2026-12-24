"""Task card T20261201-17 (A11 v12): the spec-10 curriculum on forced_crossing / ring / iceberg and its validation
promotion (tasks/_shared/a11_curriculum.py, tasks/hazard_nav/a11_hazard_nav.py, tasks/hazard_nav/hazard_nav_env.py,
scripts/ppo_vnext_a11.py ValidationGate, scripts/train_journal_ppo.py StepMonitor), CPU tests on the stage-1 harness
(the REAL HazardNavEnv on the CPU stub; scripted motion = plumbing, not physics).

Tested: the three tables (shared switch table, trainer CLI, evaluation refusal) and every refusal's reason; the
validation seed guard (a reserve of the selection namespace, used by nothing else); the start-kind shares and the
promotion book; the start geometry of the three tasks (on the route, clear of the static disks, in bounds; the
landmarks of card item 2); Phi = 0 at a curriculum start (spec 3) and the circling yaw; curriculum off bit-identical;
the ring milestone pre-latch; one validation pause end to end (arena = seed 11003 calm, current-stage starts, books
untouched, seed / ordinals restored, the cut step: truncated code 101, no tier, reward unchanged, skrl bootstrap on for
that record call only).

Run: python -B tasks/hazard_nav/test_a11_curriculum_t17.py   (CPU, 1 thread)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import test_a11_vnext_stage1 as ST1  # noqa: E402   (installs the stubs, loads the family)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import importlib  # noqa: E402

torch.set_num_threads(1)
S, FAM, T, A11T, A = ST1.S, ST1.FAM, ST1.T, ST1.A11T, ST1.A
CUR = importlib.import_module(S.ROOT + "._shared.a11_curriculum")
TM = importlib.import_module(S.ROOT + "._shared.ppo_vnext_a11_terms")
J = importlib.import_module(S.ROOT + ".hazard_nav.journal_hazard_nav")
import a11_eval_policy_io as M  # noqa: E402
import seed_registry as SR  # noqa: E402

DT = ST1.DT
TASKS = ("forced_crossing", "ring", "iceberg")
BASE = ["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz",
        "10", "--a11-rw-scale", "vnext", "--budget-timesteps", "16000", "--a11-rw-progress-amp", "vnext",
        "--a11-rw-progress-clawback", "on"]
CURR = BASE + ["--a11-curriculum", "on"]
GAMMA_TICK = 0.9995


def preflight(*extra, task="journal:forced_crossing", vessel="blueboat"):
    args = T.build_parser().parse_args(["--task", task, "--vessel", vessel, "--training-seed", "90001",
                                        "--dry-run", "--out", str(Path(tempfile.gettempdir()) / "a11t17-none")]
                                       + list(extra))
    return T.preflight(args, reference_block=ST1.NO_MATCH, code_tree_sha256="e" * 64)


def make_env(task, attrs, n=1):
    pool = S.admitted_pool(FAM, task, "blueboat_v2", num_envs=n, episodes=(0, 1, 2))
    cfg = S.journal_cfg(FAM, task, "blueboat_v2", num_envs=n, pool=pool)
    for key, value in attrs.items():
        setattr(cfg, key, value)
    return S.make_env(FAM, cfg)


CURR_ATTRS = {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", "rw_progress_clawback": "on",
              "curriculum": "on", A.PROGRESS_GAMMA_FIELD: GAMMA_TICK}


def plan_hold_still():
    """Stays at the row's ACTUAL start (the curriculum start when there is one)."""
    def f(t, sc, lines, env=None, row=None):
        return float(sc.start_xy[0]), float(sc.start_xy[1]), float(sc.start_yaw), 0.0, 0.0
    return f


class StartAwareScript(ST1.Script):
    """ST1.Script with the plan reading the row's actual start (curriculum override) at t = 0."""

    def integrate(self, dt):
        data = self.robot.data
        pose = data.root_link_pose_w.clone()
        vel = data.root_com_vel_w.clone()
        a11 = self.env._a11
        for i in range(self.env.num_envs):
            self.sub[i] += 1
            t = self.sub[i] * self.dt
            sc = self.env._journal_scenarios[i]
            ov = a11.start_override.get(i) if a11 is not None else None
            sx, sy, yaw = (float(sc.start_xy[0]), float(sc.start_xy[1]), float(sc.start_yaw)) if ov is None \
                else (ov[0], ov[1], ov[2])
            x, y, yaw, vx, vy = self.plans[i](t, (sx, sy, yaw), sc)
            origin = self.env.scene.env_origins[i]
            pose[i, 0] = origin[0] + x
            pose[i, 1] = origin[1] + y
            pose[i, 3] = math.cos(0.5 * yaw)
            pose[i, 4:6] = 0.0
            pose[i, 6] = math.sin(0.5 * yaw)
            vel[i] = torch.tensor([vx, vy, 0.0, 0.0, 0.0, 0.0])
        data.root_link_pose_w = pose
        data.root_com_vel_w = vel


def stay(t, start, sc):
    return start[0], start[1], start[2], 0.0, 0.0


def go_goal(speed):
    def f(t, start, sc):
        gx, gy = float(sc.goal_xy[0]), float(sc.goal_xy[1])
        d = math.hypot(gx - start[0], gy - start[1])
        u = ((gx - start[0]) / d, (gy - start[1]) / d)
        r = min(speed * t, d)
        return start[0] + u[0] * r, start[1] + u[1] * r, math.atan2(u[1], u[0]), u[0] * speed, u[1] * speed
    return f


# ------------------------------------------------------------------ 1. tables and refusals
class Tables(unittest.TestCase):
    def test_three_tables_and_reasons(self):
        for name, values in (("curriculum", ("off", "on")), ("curriculum_promote_on", ("success", "on_time"))):
            self.assertEqual(A.SWITCHES[name], values)
            self.assertEqual(tuple(A11T.STAGE3_VALUES[name]), values)                 # trainer CLI
            self.assertIn(name, A.CARRIES["hazard_nav"])                              # shared table
            self.assertEqual(M.TRAINING_ONLY_SWITCHES[name], values[0])               # evaluation refuses
        self.assertEqual(A.PENDING, {})
        self.assertEqual(A.CURRICULUM_TASKS, TASKS)
        self.assertEqual(A11T.CUT_CODE, CUR.VALIDATION_CUT_CODE)
        for task in TASKS:
            blk = preflight(*CURR, task="journal:" + task)["a11"]
            self.assertEqual(blk["switches"]["curriculum"], "on")
            c = blk["curriculum"]
            self.assertEqual(c["mix"], [0.6, 0.2, 0.2])
            self.assertEqual(c["validation_seed"], 11003)
            self.assertEqual(c["interval_timesteps"] % c["rollouts"], 0)
            self.assertEqual(c["interval_timesteps"], 800)                            # 5 % of 16000
            self.assertEqual(c["validations_at_most"], 20)
        refusals = [
            (CURR, "journal:reach", "wired for forced_crossing, ring, iceberg only"),
            (CURR, "journal:fortress", "wired for forced_crossing, ring, iceberg only"),
            ([x for x in CURR if x not in ("--a11-rw-terminal", "tiers5")], "journal:ring",
             "curriculum on only together with rw_terminal tiers5"),
            (BASE[:-4] + ["--a11-curriculum", "on"], "journal:ring",
             "curriculum on only together with rw_progress_amp vnext"),
            (BASE + ["--a11-curriculum-promote-on", "on_time"], "journal:ring",
             "curriculum_promote_on=on_time only together with curriculum on"),
            (BASE + ["--a11-curriculum-mix", "0.5,0.3,0.2"], "journal:ring", "need --a11-curriculum on"),
            (CURR + ["--a11-curriculum-mix", "0.5,0.3,0.3"], "journal:ring", "sum to 1"),
            (CURR + ["--a11-curriculum-validate-every", "0"], "journal:ring", "fraction of the budget in (0, 1]"),
        ]
        for args, task, reason in refusals:
            with self.assertRaises(T.TrainingRefusal, msg=(task, args)) as caught:
                preflight(*args, task=task)
            self.assertIn(reason, str(caught.exception), (task, args))
        # the docking / path families refuse it (no carrier)
        problems = A.family_problems("docking", "docking", dict(A.DEFAULTS, rw_terminal="tiers5",
                                                               rw_progress_amp="vnext", curriculum="on"))
        self.assertTrue(any("curriculum=on" in p for p in problems), problems)
        # the evaluation refuses both switches
        for name, value in (("curriculum", "on"), ("curriculum_promote_on", "on_time")):
            cfg = types.SimpleNamespace(**{name: value})
            with self.assertRaises(M.A11EvalError) as caught:
                M.configure_cfg(cfg, M.policy_io("on", 10))
            self.assertIn(name, str(caught.exception))
        blk = preflight(*CURR, "--a11-curriculum-mix", "0.5,0.25,0.25", "--a11-curriculum-validate-every", "0.1",
                        "--a11-curriculum-promote-on", "on_time", task="journal:iceberg")["a11"]
        self.assertEqual(blk["curriculum"]["mix"], [0.5, 0.25, 0.25])
        self.assertEqual(blk["curriculum"]["interval_timesteps"], 1600)
        self.assertEqual(blk["curriculum"]["promote_on"], "on_time")
        cfg = types.SimpleNamespace()
        A11T.configure(cfg, blk)
        self.assertEqual(cfg.curriculum_mix, (0.5, 0.25, 0.25))
        print("\n  tables: curriculum / curriculum_promote_on in CARRIES['hazard_nav'], the trainer CLI and the "
              "evaluation's training-only list; %d refusals with their reasons" % len(refusals))


class ValidationSeedGuard(unittest.TestCase):
    def test_reserve_of_selection_used_by_nothing_else(self):
        """大脑 2026-12-01: VALIDATION_SEED is a reserve of the registry's selection namespace and equals no seed
        anything trains, selects or examines on."""
        reg = SR.load_registry()
        seed = CUR.VALIDATION_SEED
        hits = []

        def walk(node, path):
            if isinstance(node, dict):
                if node.get("seed") == seed:
                    hits.append((path, dict(node)))
                for k, v in node.items():
                    walk(v, path + (k,))
            elif isinstance(node, list):
                for k, v in enumerate(node):
                    walk(v, path + (k,))
        walk(reg, ())
        self.assertEqual(len(hits), 1, hits)
        path, entry = hits[0]
        self.assertEqual(entry.get("role"), "reserve", entry)
        self.assertIn("selection", json.dumps([str(p) for p in path]) + json.dumps(entry), (path, entry))
        for used in (11001, 11002, 41041, 42, 43, 44, 90001, 90002):
            self.assertNotEqual(seed, used)
        print("\n  validation seed %d: the registry's only entry with it is %s (role reserve)" % (seed, entry))


# ------------------------------------------------------------------ 2. pure rules
class PureRules(unittest.TestCase):
    def test_shares(self):
        self.assertEqual(CUR.kind_shares(0), [0.8, 0.0, 0.2])
        self.assertEqual([round(v, 12) for v in CUR.kind_shares(1)], [0.2, 0.6, 0.2])
        self.assertEqual([round(v, 12) for v in CUR.kind_shares(2)], [0.1, 0.1, 0.8])
        for stage in range(3):
            draws = [CUR.draw_kind((k + 0.5) / 10000, stage) for k in range(10000)]
            freq = [draws.count(k) / 10000 for k in range(3)]
            for a, b in zip(freq, CUR.kind_shares(stage)):
                self.assertAlmostEqual(a, b, places=3)

    def test_polyline_point(self):
        poly = [(0, 0), (10, 0), (10, 10)]
        self.assertEqual(CUR.polyline_point(poly, 1.0), (0.0, 0.0, 0.0))
        x, y, h = CUR.polyline_point(poly, 0.25)
        self.assertAlmostEqual(x, 10.0)
        self.assertAlmostEqual(y, 5.0)
        self.assertAlmostEqual(h, math.pi / 2)
        x, y, h = CUR.polyline_point(poly, 0.5)
        self.assertAlmostEqual((x, y, h), (10.0, 0.0, 0.0))

    def test_book(self):
        ok = [{"tier": "late"}] * 48 + [{"tier": "dangerous"}] * 16
        bad = [{"tier": "on_time"}] * 47 + [{"tier": "safe_failure"}] * 17
        book = CUR.CurriculumBook()
        self.assertFalse(book.record_validation(ok, timestep=800, budget=16000)["promoted"])
        self.assertFalse(book.record_validation(bad)["promoted"])            # the streak restarts
        self.assertFalse(book.record_validation(ok)["promoted"])
        rec = book.record_validation(ok, timestep=3200, budget=16000)
        self.assertTrue(rec["promoted"])
        self.assertEqual(book.stage, 1)
        self.assertEqual(rec["stage"], 0)
        book.record_validation(ok)
        book.record_validation(ok)
        self.assertTrue(book.at_top)
        with self.assertRaises(CUR.CurriculumError):
            book.record_validation(ok)
        strict = CUR.CurriculumBook(promote_on="on_time")
        strict.record_validation(ok)
        self.assertEqual(strict.validations[-1]["successes"], 0)             # late does not count
        self.assertFalse(CUR.CurriculumBook().record_validation(ok[:63])["passed"])   # 64 episodes needed


# ------------------------------------------------------------------ 3. start geometry (card item 2)
def arc_of(route, xy):
    """Arc length along the route polyline of the nearest point to xy."""
    best, arc, walked = math.inf, 0.0, 0.0
    for a, b in zip(route[:-1], route[1:]):
        e = np.subtract(b, a)
        ll = float(np.dot(e, e))
        if ll <= 0:
            continue
        t = min(1.0, max(0.0, float(np.dot(np.subtract(xy, a), e)) / ll))
        p = np.add(a, t * e)
        d = float(np.hypot(*(np.subtract(xy, p))))
        if d < best:
            best, arc = d, walked + t * math.sqrt(ll)
        walked += math.sqrt(ll)
    return arc, walked


class StartGeometry(unittest.TestCase):
    """Decision D20261201-09: per task, the easy / middle starts where START_RULES puts them; every start in bounds,
    at least the planning margin from every static disk, bow along the route."""

    def test_three_tasks(self):
        rows = []
        for task in TASKS:
            env = make_env(task, CURR_ATTRS, n=6)
            a11 = env._a11
            env.reset()
            for i in range(env.num_envs):
                sc = env._journal_scenarios[i]
                route = a11.route_polyline(sc)
                total = CUR.polyline_length(route)
                self.assertLess(math.hypot(*(route[0] - np.asarray(sc.start_xy))), 1e-6, task)
                self.assertLess(math.hypot(*(route[-1] - np.asarray(sc.goal_xy))), float(sc.goal_radius_m) + 1e-6)
                gate_arc = a11.gate_arc(sc, route)
                gate_r = None
                if gate_arc is not None:
                    gx, gy, _ = CUR.polyline_point(route, 1.0 - gate_arc / total)
                    gate_r = math.hypot(gx, gy)
                arcs, radii = [], []
                for kind in (0, 1):
                    rem = CUR.start_remaining(task, kind, route, gate_arc, a11.hull_length)
                    while rem < 1.0 - 1e-9:                          # the env's back-off rule
                        x, y, h = CUR.polyline_point(route, rem)
                        if a11.start_ok(sc, x, y, h):
                            break
                        rem = min(1.0, rem + CUR.START_BACKOFF)
                    self.assertLess(rem, 1.0 - 1e-9, (task, i, kind, "no valid start"))
                    arc = (1.0 - rem) * total
                    arcs.append(arc)
                    radii.append(math.hypot(x, y))
                    rows.append((task, i, CUR.KIND_NAMES[kind], round(x, 3), round(y, 3), round(math.degrees(h), 1),
                                 round(rem, 3), None if gate_arc is None else round(gate_arc / total, 3),
                                 round(math.hypot(x, y), 3), None if gate_r is None else round(gate_r, 3)))
                self.assertGreater(arcs[0], arcs[1], (task, i))                 # easy is closer to the goal
                L = a11.hull_length
                if task == "forced_crossing":
                    self.assertGreater(arcs[0], gate_arc, (task, i))            # easy: behind the gate
                    self.assertLess(arcs[1], gate_arc, (task, i))               # middle: in front of the gate
                    self.assertLessEqual(gate_arc - arcs[1], CUR.GATE_BEFORE_L * L + CUR.START_BACKOFF * total)
                if task == "ring":                                              # both inside the ring, easy nearer
                    self.assertLess(radii[0], gate_r, (task, i))
                    self.assertLess(radii[1], gate_r, (task, i))
                    self.assertLess(arcs[0], gate_arc, (task, i))
                    self.assertLess(abs(radii[1] - 0.5 * gate_r), 0.25 * gate_r, (task, i, radii, gate_r))
        print("\n  start geometry (task, row, kind, x, y, heading deg, route fraction still to go, gate fraction walked, "
              "|xy|, gate |xy|):")
        for r in rows:
            print("   ", r)


# ------------------------------------------------------------------ 4. env wiring
class EnvWiring(unittest.TestCase):
    def test_phi_zero_at_curriculum_start_and_yaw(self):
        """Stage 0 (the easy kind for 80 % of draws): a row that starts at a curriculum point and stays still earns
        no progress (Phi = 0 there); its spawn pose, circling yaw and p0 match the override."""
        env = make_env("forced_crossing", CURR_ATTRS, n=6)
        StartAwareScript(env, [stay] * 6)
        env.reset()
        a11 = env._a11
        moved = [i for i in range(6) if i in a11.start_override]
        self.assertTrue(moved, "no curriculum start drawn in 6 rows (stage 0: 80 % rem25)")
        for i in moved:
            ov = a11.start_override[i]
            pose = env.robot.data.root_link_pose_w[i]
            origin = env.scene.env_origins[i]
            self.assertAlmostEqual(float(pose[0] - origin[0]), ov[0], places=4)
            self.assertAlmostEqual(float(pose[1] - origin[1]), ov[1], places=4)
            self.assertAlmostEqual(float(a11.circle_prev_yaw[i]), ov[2], places=9)
            self.assertGreater(float(a11.p_offset[i]), 0.3)
        progress = []
        for _ in range(30):
            env.step(torch.zeros(6, 2))
            progress.append(a11.ep_terms["progress"].clone())
        for i in moved:
            # standing still at the start: no head start (20 p0 would be paid without the shift); the residue is the
            # float32 pose rounding and the numpy / torch bilinear samples of the same point
            self.assertLess(abs(float(progress[-1][i])), 1e-3, i)
            self.assertLess(abs(float(progress[-1][i])), 1e-4 * 20.0 * float(a11.p_offset[i]) + 1e-5, i)
        print("\n  curriculum starts: rows %s, p0 %s, progress after 30 still ticks %s"
              % (moved, [round(float(a11.p_offset[i]), 3) for i in moved],
                 [float(progress[-1][i]) for i in moved]))
        print("  book: %s" % json.dumps({k: v for k, v in a11.book.summary().items()
                                        if k in ("stage", "starts_by_kind", "start_fallbacks_by_kind")}))

    def test_curriculum_off_bit_identical(self):
        attrs = dict(CURR_ATTRS)
        attrs.pop("curriculum")
        outs = []
        for extra in ({}, {"curriculum": "off"}):
            env = make_env("ring", dict(attrs, **extra), n=2)
            StartAwareScript(env, [go_goal(1.0), stay])
            env.reset()
            self.assertFalse(env._a11.curriculum_on)
            rows = []
            for _ in range(200):
                o, r, te, tr, _ = env.step(torch.zeros(2, 2))
                rows.append((o["policy"].clone(), r.clone()))
            outs.append(rows)
        for (o0, r0), (o1, r1) in zip(*outs):
            self.assertTrue(torch.equal(o0, o1))
            self.assertTrue(torch.equal(r0, r1))

    def test_ring_prelatch(self):
        """Reward version 3 (the ring's milestone; version 5 = 3 + hold pays it the same way). The ring's curriculum
        starts are all inside the ring (D20261201-09), so nothing is pre-latched and no milestone is paid early; a start
        past the gap (injected) is pre-latched by the same rule the reward uses."""
        env = make_env("ring", dict(CURR_ATTRS, journal_reward_version=3), n=8)
        StartAwareScript(env, [stay] * 8)
        env.reset()
        a11 = env._a11
        self.assertTrue(env._journal_reward_v3)
        self.assertTrue(a11.start_override)
        self.assertEqual(env._journal_curriculum_prelatched, 0)
        for _ in range(5):
            env.step(torch.zeros(8, 2))
        self.assertEqual(int(env._gate_milestone_now.sum()), 0)
        # injected: row 0 starts on the route 3 hull lengths past the gap
        sc = env._journal_scenarios[0]
        route = a11.route_polyline(sc)
        total = CUR.polyline_length(route)
        arc = a11.gate_arc(sc, route) + 3.0 * a11.hull_length
        x, y, h = CUR.polyline_point(route, 1.0 - arc / total)
        r = float(np.hypot(*(np.asarray(sc.goal_xy) - (x, y))))
        a11.start_override = {0: (x, y, h, 0, 0.0, r, 0.0)}
        env._gate_passed[0] = False
        before = env._journal_curriculum_prelatched
        env._journal_curriculum_prelatch(torch.tensor([0]), np.asarray([[x, y]]))
        self.assertTrue(bool(env._gate_passed[0].any()))
        self.assertEqual(env._journal_curriculum_prelatched, before + 1)


# ------------------------------------------------------------------ 5. one validation pause end to end
class FakeAgent:
    """Deterministic 'policy': zero mean action; records the running modes and the bootstrap flag per record call."""

    def __init__(self, n):
        self.n = n
        self.modes = []
        self._state_preprocessor = lambda x: x
        me = self

        class Policy:
            def act(self, inputs, role=None):
                return None, None, {"mean_actions": torch.zeros(me.n, 2)}
        self.policy = Policy()

    def set_running_mode(self, mode):
        self.modes.append(mode)


class ValidationPause(unittest.TestCase):
    def test_pause_cut_and_books(self):
        n = 4
        pipe = ST1.Pipeline("forced_crossing", [ST1.plan_stay()] * n, CURR)
        env, a11 = pipe.env, pipe.env._a11
        StartAwareScript(env, [stay] * n)                 # every row stays: validations end at the extreme time
        gate = A11T.install_validation(pipe.plan, env, pipe.hold, pipe.installed)
        self.assertIsNotNone(gate)
        gate.interval = gate.next_at = 2                  # test: validate after 2 PPO steps
        gate.screen_min = 0                               # (no training success yet: the default 16 would screen out)
        env.reset()
        actions = torch.zeros(n, 2)
        out = pipe.wrapped.step(actions)                  # PPO step 1 (StepMonitor.step -> StepHold.step)
        counts_before = dict(a11.counts)
        started_before = a11.episodes_started
        ordinal_before = list(env._journal_ordinal)
        seed_before = env.cfg.seed
        self.assertTrue(gate.due(2))
        before_cut = len(pipe.terminal_ticks)
        raw = pipe.hold.step(actions)                     # PPO step 2, the step the pause follows
        self.assertEqual(len(pipe.terminal_ticks), before_cut)   # no row ended on the cut step: no tier paid
        self.assertFalse(bool((raw[2] | raw[3]).any()))
        agent = FakeAgent(n)
        cut_out = gate.run(raw, agent, 2)
        # the cut step: reward unchanged, no tier, truncated with code 101, not terminated
        self.assertTrue(torch.equal(cut_out[1], raw[1]))
        self.assertTrue(torch.equal(cut_out[2], raw[2]))
        self.assertTrue(bool(cut_out[3].all()))
        self.assertEqual(env.a11_macro_termination_codes, [CUR.VALIDATION_CUT_CODE] * n)
        # the validation: one episode per row on seed 11003 at the current stage's kind, books untouched
        rec = a11.book.validations[-1]
        self.assertEqual(rec["episodes"], n)
        self.assertEqual(rec["seed"], 11003)
        self.assertEqual(rec["kind"], "easy")
        self.assertEqual(sum(rec["tiers"].values()), n)
        # every row stays still: each is judged 'over_time_limit' at 1.5 x T_std x (1 - p0) (supplement 3 (2)),
        # long before the formal extreme time
        self.assertEqual(rec["tiers"], {"over_time_limit": n})
        self.assertEqual(gate.records[-1]["over_time_limit"], n)
        self.assertLess(gate.records[-1]["simulated_s"], 0.8 * float(a11.extreme.max()))
        self.assertEqual(dict(a11.counts), counts_before)
        self.assertGreaterEqual(a11.validation_started, n)
        self.assertEqual(a11.book.cut_rows, n)
        # T-20 review round 2: the shared ledger on hazard_nav (no state.n): in flight = the env's rows; balanced up
        # to the fixture's own offset (its explicit env.reset() above drops episodes before any gate bookkeeping)
        offset = started_before - sum(counts_before.values()) - n
        led = gate.ledger()
        self.assertEqual(led["in_flight"], n)
        self.assertEqual(led["started"] - led["finished"] - led["cut"] - led["in_flight"], offset)
        self.assertEqual(led["balanced"], offset == 0)
        self.assertEqual(agent.modes, ["eval", "train"])
        # back on the training arena: seed restored, ordinals continue after the cut episodes
        self.assertEqual(env.cfg.seed, seed_before)
        # the ordinals kept counting: the cut episode + at least one validation episode per row (the validation
        # keys are (11003, row, ordinal): never a training or exam key)
        self.assertTrue(all(a >= b + 2 for a, b in zip(env._journal_ordinal, ordinal_before)))
        self.assertEqual(a11.episodes_started, started_before + n)
        self.assertIsNone(env._jval_saved)
        # the guard: the cut rows pass as truncated and the bootstrap is on for that record call only
        self.assertEqual(pipe.guard.check(cut_out[2], cut_out[3]), n)
        flags = []
        orig = type(pipe.agent).record_transition

        def recording(self_, **kwargs):
            flags.append(bool(self_._time_limit_bootstrap))
            return orig(self_, **kwargs)
        # re-install the guard over a recording base to see the flag inside the call
        agent2 = ST1.SkrlLikeAgent(pipe.scale(), pipe.plan["a11"]["obs_dim"])
        agent2.record_transition = types.MethodType(recording, agent2)
        guard2 = A11T.install_guard(agent2, env)
        agent2.record_transition(states=None, actions=actions, rewards=cut_out[1], next_states=None,
                                 terminated=cut_out[2], truncated=cut_out[3], infos=None, timestep=0, timesteps=1)
        self.assertEqual(flags, [True])
        self.assertFalse(agent2._time_limit_bootstrap)
        self.assertEqual(guard2.rows_cut, n)
        summary = pipe.installed.summary()
        self.assertTrue(summary["consistent"], summary["problems"])
        self.assertEqual(summary["validation"]["validations"], 1)
        self.assertEqual(summary["env"]["curriculum"]["validations"][0]["episodes"], n)
        print("\n  validation pause: record %s" % json.dumps({k: rec[k] for k in (
            "stage", "kind", "episodes", "successes", "tiers", "passed", "seed")}))
        pipe.close()

    def test_monitor_triggers_the_pause(self):
        n = 2
        pipe = ST1.Pipeline("ring", [ST1.plan_stay()] * n, CURR)
        env = pipe.env
        StartAwareScript(env, [stay] * n)
        gate = A11T.install_validation(pipe.plan, env, pipe.hold, pipe.installed)
        gate.interval = gate.next_at = 3
        gate.screen_min = 0
        pipe.monitor.validation = gate
        holder = FakeAgent(n)
        pipe.monitor.agent_getter = lambda: holder
        env.reset()
        trunc_seen = []
        for k in range(6):
            out = pipe.wrapped.step(torch.zeros(n, 2))
            trunc_seen.append(bool(out[3].any()))
        self.assertEqual(trunc_seen, [False, False, True, False, False, True])
        self.assertEqual(len(gate.records), 2)
        codes = pipe.monitor.tracker.per_component
        self.assertTrue(any(str(CUR.VALIDATION_CUT_CODE) in c["termination_codes"] for c in codes.values()), codes)
        # T-17 GPT review: the cut rows (code 101) are not finished episodes for the trainer's counts
        self.assertEqual(pipe.monitor.episodes_cut_validation, 2 * n)
        finished_a11 = sum(env._a11.counts.values())
        self.assertEqual(pipe.monitor.episodes_finished, finished_a11)
        # ... and the validation starts are not training-mixture starts
        layer = env._conditions
        if layer.training_mixture_counts() is not None:
            self.assertEqual(sum(layer.training_mixture_counts().values()), env._a11.episodes_started)
            self.assertGreater(layer.validation_starts(), 0)
        pipe.close()


class ValidationRecordTiers(unittest.TestCase):
    def test_referee_tier_vs_promotion_success(self):
        """T-17 GPT review: 'tiers' / on_time are the referee's; a success past the validation time limit keeps its
        tier but is no promotion success, and the record says so."""
        book = CUR.CurriculumBook()
        outs = ([{"tier": "on_time", "promotion_success": True}] * 47
                + [{"tier": "on_time", "promotion_success": False, "past_time_limit": True}]
                + [{"tier": "safe_failure", "promotion_success": False}] * 16)
        rec = book.record_validation(outs)
        self.assertEqual((rec["on_time"], rec["successes"], rec["passed"]), (48, 47, False))
        self.assertEqual(rec["promotion_successes_by_tier"], {"on_time": 47, "safe_failure": 0})
        self.assertEqual(rec["referee_success_past_time_limit"], 1)
        json.dumps(rec, allow_nan=False)


class HazardEpisodeLedger(unittest.TestCase):
    """GPT review of the six-task pack: hazard_nav (A11HazardNav) writes the same per-episode ledger as a11_family
    while rw_astern_event vnext + tiers5 are on (rows = settled training episodes; discounted return = the PPO-fed
    discounted return / reward scale for an episode starting at a hold boundary); none without the event switch."""

    def test_rows_match_the_episodes(self):
        plans = [ST1.plan_go(1.0), ST1.plan_stay()]
        for label, extra in (("on", ["--a11-rw-astern-event", "vnext"]), ("off", [])):
            pipe = ST1.Pipeline("reach", plans, BASE + extra)
            env = pipe.env
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=6000)
            state = env._a11
            led = state.summary().get("episode_ledger")
            json.dumps(state.summary(), allow_nan=False)
            if label == "off":
                self.assertIsNone(led)
                continue
            self.assertEqual(led["episodes"], len(led["rows"]))
            self.assertEqual(led["episodes"], sum(state.counts.values()))
            self.assertEqual(led["non_finite_rows"], 0)
            for i, r in enumerate(rewards):
                want = sum(float(v) * pipe.gamma ** k for k, v in enumerate(r)) / pipe.scale()
                tier = outcome[i]["tier"]
                hits = [row for row in led["rows"] if row[1] == tier and abs(row[4] - want) <= 1e-6 * max(1.0, abs(want))]
                self.assertTrue(hits, (i, tier, want, led["rows"][:6]))
            print("\n  hazard episode ledger: %d rows, first %s" % (led["episodes"], led["rows"][:2]))

    def test_non_finite_is_null(self):
        env = make_env("forced_crossing", dict(rw_terminal="tiers5", rw_astern_event="vnext",
                                               **{A.PROGRESS_GAMMA_FIELD: GAMMA_TICK}), n=2)
        state = env._a11
        self.assertTrue(state.ledger_on())
        state.ledger_step(torch.tensor([1.0, 2.0]))
        state.ledger_pending = [(0, None, "safe_failure", 0.0), (1, None, "on_time", 3.0)]
        state.ledger_step(torch.tensor([float("nan"), 0.5]))
        self.assertEqual(state.episode_ledger[0], [None, "safe_failure", 0.0, None, None, 2])
        self.assertAlmostEqual(state.episode_ledger[1][3], 2.5, places=6)
        self.assertEqual(state.summary()["episode_ledger"]["non_finite_rows"], 1)
        json.dumps(state.summary(), allow_nan=False)
        env.reset()
        self.assertEqual(float(state.ep_return.abs().sum()), 0.0)


class Resets(unittest.TestCase):
    """T-17 GPT review: curriculum resets on the three tasks never raise (a start must be finite in the geodesic
    field; the iceberg easy point next to a berg used to raise), in training and on the validation arena; a row with
    no valid curriculum point starts at the formal start and is booked as 'full'."""

    def test_resets_training_and_validation(self):
        for task in ("iceberg", "forced_crossing", "ring"):
            env = make_env(task, dict(CURR_ATTRS), n=4)
            if True:
                a11 = env._a11
                for _ in range(3):
                    env.reset()
                    self.assertTrue(all(math.isfinite(float(v)) for v in a11.p_offset), task)
                for stage in (0, 1):
                    a11.book.stage = stage
                    env.journal_validation_enter(CUR.VALIDATION_SEED)
                    env.reset()
                    self.assertTrue(all(math.isfinite(float(v)) for v in a11.p_offset), (task, stage))
                    env.journal_validation_exit()
                    env.reset()
                a11.book.stage = 0

    def test_iceberg_easy_past_the_last_berg(self):
        """D20261202-03: the iceberg easy start is past the last berg (no berg between it and the goal: the straight
        segment to the goal keeps half-beam + clearance; from 25 % to go it moves toward the goal until it is);
        checked on the validation arena (every row easy at stage 0) and in training."""
        env = make_env("iceberg", dict(CURR_ATTRS), n=4)
        a11 = env._a11
        a11.book.stage = 0
        checked = 0
        for arena in ("validation", "training", "training"):
            if arena == "validation":
                env.journal_validation_enter(CUR.VALIDATION_SEED)
            env.reset()
            scenarios = [env._journal_scenarios[i] for i in range(4)] if hasattr(env, "_journal_scenarios") else None
            for i, over in a11.start_override.items():
                if over[3] != 0:
                    continue
                sc = scenarios[i] if scenarios is not None else None
                if sc is None:
                    continue
                self.assertTrue(a11.past_last(sc, over[0], over[1]), (arena, i, over[:5]))
                self.assertTrue(a11.outside_goal(sc, over[0], over[1]), (arena, i, over[:5]))
                checked += 1
            if arena == "validation":
                env.journal_validation_exit()
        print("\n  iceberg easy starts checked past the last berg: %d" % checked)
        self.assertGreater(checked, 0)

    def test_fallback_to_formal_is_full(self):
        env = make_env("forced_crossing", dict(CURR_ATTRS), n=4)
        if True:
            a11 = env._a11
            a11.start_ok = lambda *args, **kwargs: False                      # no valid curriculum point anywhere
            env.reset()
            self.assertEqual(a11.row_kind, [CUR.KIND_FULL] * 4)
            self.assertEqual(a11.start_override, {})
            self.assertEqual(sum(a11.book.fallback_to_formal), sum(a11.book.starts) - a11.book.starts[CUR.KIND_FULL])


class Supplement3(unittest.TestCase):
    """D20261201-04 supplement 3: the pre-screen (default 16 of the current kind's last 64 training episodes) and the
    early stop (decided as soon as the pass / fail count is reached; the rest undecided)."""

    def test_screen_skips_without_training_successes(self):
        pipe = ST1.Pipeline("ring", [ST1.plan_stay()] * 2, CURR)
        gate = A11T.install_validation(pipe.plan, pipe.env, pipe.hold, pipe.installed)
        self.assertEqual(gate.screen_min, 16)
        self.assertEqual(gate.time_factor, 1.5)
        self.assertTrue(gate.early_stop)
        gate.interval = gate.next_at = 1
        self.assertFalse(gate.due(1))
        self.assertEqual(gate.skipped_screen, 1)
        scr = pipe.env._a11.book.screens[-1]
        self.assertEqual((scr["training_successes"], scr["validate"]), (0, False))
        self.assertEqual(gate.next_at, 2)
        book = CUR.CurriculumBook()
        for k in range(70):
            book.record_outcome(0, "late" if k % 4 == 0 else "dangerous")
        self.assertEqual(len(book.recent[0]), CUR.SCREEN_WINDOW)
        ok, rec = book.screen(16)
        self.assertEqual(rec["training_successes"], 16)
        self.assertTrue(ok)
        self.assertFalse(CUR.CurriculumBook(promote_on="on_time").screen(1)[0])
        pipe.close()

    def test_early_stop(self):
        """Pass threshold shrunk to 1 of 4 (module constants, test only): row 0 drives to the goal and succeeds within
        its limit; the pause stops right there, the other rows undecided."""
        n = 4
        pipe = ST1.Pipeline("forced_crossing", [ST1.plan_stay()] * n, CURR)
        env, a11 = pipe.env, pipe.env._a11
        StartAwareScript(env, [go_goal(2.5)] + [stay] * (n - 1))
        gate = A11T.install_validation(pipe.plan, env, pipe.hold, pipe.installed)
        gate.interval = gate.next_at = 1
        gate.screen_min = 0
        saved = (CUR.PROMOTE_MIN, CUR.VALIDATION_EPISODES)
        CUR.PROMOTE_MIN, CUR.VALIDATION_EPISODES = 1, n
        try:
            env.reset()
            raw = pipe.hold.step(torch.zeros(n, 2))
            self.assertTrue(gate.due(1))
            gate.run(raw, FakeAgent(n), 1)
        finally:
            CUR.PROMOTE_MIN, CUR.VALIDATION_EPISODES = saved
        rec = gate.records[-1]
        print("\n  early stop: %s" % json.dumps({k: rec[k] for k in ("successes", "stopped_early", "undecided",
                                                                   "tiers", "simulated_s")}))
        self.assertEqual(rec["stopped_early"], "passed")
        self.assertEqual(rec["successes"], 1)
        self.assertEqual(rec["undecided"], n - 1)
        self.assertEqual(rec["tiers"].get("undecided"), n - 1)
        pipe.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
