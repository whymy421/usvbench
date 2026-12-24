"""A11 v6, spec 17 (owner 2026-11-26 evening, option 丙): the long-astern EVENT penalty rw_astern_event. CPU tests.

Formula layer (tasks/_shared/ppo_vnext_a11_terms.AsternEvent vs its scalar reference) and the hazard_nav wiring on the
stage-1 harness (tasks/hazard_nav/test_a11_vnext_stage1.py: the REAL HazardNavEnv on the CPU stub, scripted motion =
plumbing, not physics; the REAL preflight and trainer pieces; a skrl-like recorder multiplying by the planned reward
scale). Every return of the tier tests is recomputed FROM THE REWARDS THAT RECORDER RECEIVES (= what PPO is fed).
The family-engine wiring (a11_family) is exercised by tasks/harbor_mission/test_a11_harbour_progress.py.

Run: python -B tasks/hazard_nav/test_a11_astern_event.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import random
import sys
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
DT = ST1.DT
NEW_TERMS = ["--a11-rw-progress-amp", "vnext", "--a11-rw-progress-clawback", "on", "--a11-rw-time-cost", "vnext",
             "--a11-rw-obstacle", "vnext", "--a11-rw-astern", "vnext", "--a11-rw-circle", "on"]
EVENT = ["--a11-rw-astern-event", "vnext"]
FULL = ["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz",
        "10", "--a11-rw-scale", "vnext", "--budget-timesteps", "16000"] + NEW_TERMS + EVENT


# ------------------------------------------------------------------ scripted plans (reach: start -> goal axis)
def _pose(sc, r, v):
    s, g, d, u = ST1._axes(sc)
    return s[0] + u[0] * r, s[1] + u[1] * r, math.atan2(u[1], u[0]), u[0] * v, u[1] * v


def plan_segments(segments, then_go=None):
    """Bow to the goal throughout; ``segments`` = [(seconds, signed speed along the axis)], then (optional) straight
    to the goal arriving at then_go x T_std (the success trajectories), else stopped."""
    def f(t, sc, lines):
        r, start = 0.0, 0.0
        for seconds, speed in segments:
            if t < start + seconds:
                return _pose(sc, r + speed * (t - start), speed)
            r += speed * seconds
            start += seconds
        if then_go is None:
            return _pose(sc, r, 0.0)
        s, g, d, u = ST1._axes(sc)
        arrive = then_go * lines["standard_time_s"]
        target = d - 0.5 * float(sc.goal_radius_m)
        v = (target - r) / max(arrive - start, 1.0e-6)
        x = min(r + v * (t - start), d)
        return _pose(sc, x, v if x < d else 0.0)
    return f


def astern_then_go(seconds, speed, fraction):
    return plan_segments([(seconds, -speed)], then_go=fraction)


def twitch(first, gap, second, speed=0.5, forward=0.3):
    """astern ``first`` s, ahead at ``forward`` m/s for ``gap`` s, astern ``second`` s, then stopped."""
    return plan_segments([(first, -speed), (gap, forward), (second, -speed)])


def env_rewards(task, attrs, plans, ticks, tokens=()):
    pool = S.admitted_pool(FAM, task, "blueboat_v2", num_envs=len(plans), episodes=(0, 1, 2))
    cfg = S.journal_cfg(FAM, task, "blueboat_v2", num_envs=len(plans), pool=pool, tokens=tokens)
    for key, value in attrs.items():
        setattr(cfg, key, value)
    env = S.make_env(FAM, cfg)
    ST1.Script(env, plans)
    env.reset()
    rewards, samples = [], []
    for k in range(ticks):
        _, r, te, tr, _ = env.step(torch.zeros(len(plans), 2))
        if bool((te | tr).any()):
            raise AssertionError("an episode ended inside the window (tick %d)" % k)
        rewards.append(r.double().clone())
        samples.append(env._a11.astern_now.clone())
    return env, torch.stack(rewards), torch.stack(samples)


# ------------------------------------------------------------------ formula layer
class Formula(unittest.TestCase):
    def test_tensor_equals_scalar_reference(self):
        rng = random.Random(17)
        n, ticks = 16, 1500
        masks = []
        for row in range(n):
            mask, on = [], False
            for _ in range(ticks):
                if rng.random() < (0.02 if on else 0.01):
                    on = not on
                mask.append(on if rng.random() > 0.01 else not on)          # 1 % single-tick twitches
            masks.append(mask)
        limits = [3.0 if row % 2 else 7.0 for row in range(n)]
        direct = [5.0 + row for row in range(n)]
        ev = TM.AsternEvent(n)
        got = torch.zeros(n, ticks, dtype=torch.float64)
        for k in range(ticks):
            a = torch.tensor([masks[row][k] for row in range(n)])
            got[:, k] = ev.step(a, DT, torch.tensor(limits, dtype=torch.float64), torch.tensor(direct, dtype=torch.float64))
        fired = 0
        for row in range(n):
            want = torch.tensor(TM.astern_event_ref(masks[row], DT, limits[row], direct[row]), dtype=torch.float64)
            self.assertTrue(torch.equal(got[row], want), row)
            self.assertLessEqual(float(got[row].sum()), TM.ASTERN_EVENT_CAP + 1e-12)
            fired += int(float(got[row].sum()) > 0.0)
        self.assertGreater(fired, 4)

    def test_numbers(self):
        # 15 once; then 0.3 per 1 % of T_direct: 2 s beyond the line with T_direct = 10 s -> 20 % -> 6.0
        mask = [True] * int(round(5.0 / DT))
        charges = TM.astern_event_ref(mask, DT, 3.0, 10.0)
        first = next(k for k, c in enumerate(charges) if c > 0)
        self.assertEqual(first, int(round(3.0 / DT)))                        # first tick with run > 3 s (strictly)
        self.assertEqual(charges[first], 15.0)
        self.assertAlmostEqual(sum(charges) - 15.0, 0.3 * (len(mask) - first - 1) * DT / 0.1, places=9)
        # cap 30: a long run with a short direct time
        self.assertAlmostEqual(sum(TM.astern_event_ref([True] * 6000, DT, 3.0, 2.0)), 30.0, places=12)
        # WAM-V limit 7 s: a 6.9 s run is free
        self.assertEqual(sum(TM.astern_event_ref([True] * int(6.9 / DT), DT, 7.0, 30.0)), 0.0)

    def test_hysteresis(self):
        def run(first, gap, second):
            mask = [True] * int(round(first / DT)) + [False] * int(round(gap / DT)) + [True] * int(round(second / DT))
            return TM.astern_event_ref(mask, DT, 3.0, 10.0)
        caught = run(2.9, 0.2, 2.9)              # 2.9 s + twitch + 2.9 s: one joined run (6.0 s incl. the gap)
        self.assertEqual(max(caught), 15.0)
        k = caught.index(15.0)
        self.assertEqual(k, int(round(2.9 / DT)) + int(round(0.2 / DT)))       # the first tick of the second run
        self.assertEqual(sum(run(2.9, 1.0, 2.9)), 0.0)     # 1.0 s ahead = NOT 'less than 1 s': two runs, both < 3 s
        self.assertEqual(max(run(2.9, 59 * DT, 2.9)), 15.0)  # 0.983 s: joined
        self.assertEqual(sum(run(2.5, 0.0, 0.0)), 0.0)


# ------------------------------------------------------------------ wiring (hazard_nav, env reward)
class EnvWiring(unittest.TestCase):
    """The env reward with rw_astern_event vnext minus the same env without it = - the event charge of the scalar
    reference applied to the env's own astern samples (the tier rule's mask), tick for tick."""

    def pair(self, plans, ticks, tokens=()):
        base = {"rw_terminal": "tiers5"}
        env0, r0, s0 = env_rewards("reach", base, plans, ticks, tokens)
        # A11 v7 (spec 17 item 8): the event needs the per-tick discount of its failure refund (the trainer stamps it;
        # 1.0 here: these windows end before any episode end, so no refund is paid)
        env1, r1, s1 = env_rewards("reach", dict(base, rw_astern_event="vnext", **{A.PROGRESS_GAMMA_FIELD: 1.0}),
                                   plans, ticks, tokens)
        self.assertTrue(torch.equal(s0, s1))
        return env1, r1 - r0, s1

    def test_hysteresis_and_gap_in_the_env(self):
        plans = [twitch(2.9, 0.2, 2.9), twitch(2.9, 1.2, 2.9), plan_segments([(2.9, -0.5)])]
        env, diff, samples = self.pair(plans, 600)
        a = env._a11
        for row in range(3):
            direct = float(a.direct[row])
            self.assertAlmostEqual(direct, a.lines[row]["route_length_m"] / A.top_speed_mps("blueboat"), places=12)
            want = torch.tensor(TM.astern_event_ref(samples[:, row].tolist(), DT, 3.0, direct), dtype=torch.float64)
            self.assertLess(float((diff[:, row] + want).abs().max()), 5e-6, row)
        self.assertTrue(bool(a.astern_event.fired[0]))                         # 2.9 + 0.2 + 2.9: caught
        self.assertLess(float(a.astern_longest[0]), 3.0)                       # ... though the tier rule's run < 3 s
        self.assertFalse(bool(a.astern_event.fired[1]))                        # 1.2 s ahead between: two runs
        self.assertFalse(bool(a.astern_event.fired[2]))                        # 2.9 s alone: free
        k = int((diff[:, 0] < -10.0).nonzero().flatten()[0])
        t = (k + 1) * DT
        self.assertAlmostEqual(t, 3.1, delta=1.5 * DT)                         # the first tick of the second run
        print("\n  hysteresis: 2.9 s + 0.2 s ahead + 2.9 s -> 15 at t = %.3f s, total %.3f (tier rule's longest run "
              "%.3f s); 2.9 s + 1.2 s + 2.9 s -> %.3f; 2.9 s alone -> %.3f"
              % (t, -float(diff[:, 0].sum()), float(a.astern_longest[0]), -float(diff[:, 1].sum()),
                 -float(diff[:, 2].sum())))

    def test_drift_with_the_current_is_not_charged(self):
        """Bow against the current, carried backwards over ground (0.6 x the current) but ahead through the water:
        no event; the same ground motion in calm water: the event fires at 3 s."""
        out = {}
        for name, tokens in (("current", ("current=D3",)), ("calm", ())):
            holder = {}

            def plan(t, sc, lines, holder=holder):
                s = [float(v) for v in sc.start_xy]
                drift, bow = holder["drift"], holder["bow"]
                return s[0] + drift[0] * t, s[1] + drift[1] * t, math.atan2(bow[1], bow[0]), drift[0], drift[1]
            pool = S.admitted_pool(FAM, "reach", "blueboat_v2", num_envs=1, episodes=(0, 1))
            res = []
            for attrs in ({"rw_terminal": "tiers5"}, {"rw_terminal": "tiers5", "rw_astern_event": "vnext",
                                                      A.PROGRESS_GAMMA_FIELD: 1.0}):     # (v7: see pair())
                cfg = S.journal_cfg(FAM, "reach", "blueboat_v2", tokens=tokens, num_envs=1)
                cfg.journal_d7_pool = pool
                for key, value in attrs.items():
                    setattr(cfg, key, value)
                env = S.make_env(FAM, cfg)
                env.reset()
                if name == "current":
                    c = env._conditions.current_velocity_world()[0, :2].double()
                    speed = float(c.norm())
                    self.assertGreater(0.6 * speed, A.ASTERN_SPEED_FRACTION * A.top_speed_mps("blueboat"))
                    out["drift"], out["bow"] = (0.6 * c).tolist(), (-c / speed).tolist()
                holder["drift"], holder["bow"] = out["drift"], out["bow"]
                ST1.Script(env, [plan])                 # no second reset: the next episode may draw another current
                total = 0.0
                for _ in range(int(5.0 / DT)):
                    _, r, *_ = env.step(torch.zeros(1, 2))
                    total += float(r[0])
                res.append((total, env))
            out[name] = (res[0][0] - res[1][0], res[1][1])
        charged_current, env_c = out["current"]
        charged_calm, env_k = out["calm"]
        self.assertAlmostEqual(charged_current, 0.0, places=9)
        self.assertFalse(bool(env_c._a11.astern_event.fired[0]))
        self.assertTrue(bool(env_k._a11.astern_event.fired[0]))
        self.assertGreater(charged_calm, 15.0 - 1e-4)
        print("\n  current drift (0.6 x the D3 current, bow upstream) 5 s: event charge %.6f; same ground motion in calm "
              "water: %.4f" % (charged_current, charged_calm))


# ------------------------------------------------------------------ tiers from the trainer's reward
class TierOrdering(unittest.TestCase):
    """Spec 17.4 with every stage-3 reward switch on + the event (gamma vnext, 10 Hz, 1/50): on time > on time with
    a long astern >= late > late with a long astern > safe failure > abnormal > dangerous, from what PPO is fed."""

    @classmethod
    def setUpClass(cls):
        plans = [ST1.plan_go(0.6), astern_then_go(3.5, 0.3, 0.9), ST1.plan_go(1.3), astern_then_go(3.5, 0.3, 1.3),
                 ST1.plan_stay(), twitch(2.9, 0.2, 2.9), ST1.plan_astern(5.0), ST1.plan_out_at(lambda lines: 30)]
        cls.labels = ["on_time", "on_time+astern 3.5 s", "late", "late+astern 3.5 s", "safe (stay)",
                      "safe (2.9+0.2+2.9)", "abnormal (astern 5 s)", "dangerous (out@30)"]
        cls.tiers = ["on_time", "on_time", "late", "late", "safe_failure", "safe_failure", "abnormal_timeout",
                     "dangerous"]
        cls.pipe = ST1.Pipeline("reach", plans, FULL)
        cls.rewards, cls.flags, cls.outcome = cls.pipe.run_first_episodes(max_steps=8000)

    @classmethod
    def tearDownClass(cls):
        cls.pipe.close()

    def test_order(self):
        pipe, table, values = self.pipe, [], []
        for row, (label, tier) in enumerate(zip(self.labels, self.tiers)):
            o = self.outcome[row]
            self.assertEqual(o["tier"], tier, (label, o))
            self.assertEqual(self.flags[row], (True, False), label)
            full = A.discounted_return(self.rewards[row], pipe.gamma) / pipe.scale()
            values.append(full)
            ev = o["astern_event"]
            lo, hi = ST1.SPEC_INTERVALS[tier]
            table.append((label, tier, o["code"], full, lo, hi, lo <= full <= hi, ev["charged"],
                          ev["longest_joined_run_s"], o["longest_astern_s"]))
            self.assertLessEqual(ev["charged"], TM.ASTERN_EVENT_CAP + 1e-9)
        on, on_a, late, late_a, safe, safe_tw, abnormal, danger = values
        self.assertGreater(on, on_a)
        self.assertGreaterEqual(on_a, late)                          # spec 17.4: on time + long astern >= late
        self.assertGreater(late, late_a)
        self.assertGreater(late_a, safe)                             # 'late + long astern at least 0 > -5'
        self.assertGreater(late_a, 0.0)
        self.assertGreater(safe, safe_tw)
        self.assertGreater(min(safe, safe_tw), abnormal)             # the bridged run is charged, still above abnormal
        self.assertGreater(abnormal, danger)
        for row in (1, 3, 5, 6):
            self.assertTrue(self.outcome[row]["astern_event"]["fired"], self.labels[row])
        for row in (0, 2, 4, 7):
            self.assertFalse(self.outcome[row]["astern_event"]["fired"], self.labels[row])
        print("\n  spec 17 tiers (reach BlueBoat, every new term + event, 10 Hz, gamma vnext, from the PPO feed):")
        print("  %-22s %-17s code  return(raw)  spec-4 interval  inside  event  joined run  tier-rule run"
              % ("trajectory", "tier"))
        for row in table:
            print("  %-22s %-17s %4d  %10.3f  [%6.1f, %6.1f]  %-6s %6.3f  %8.3f s  %8.3f s" % row)


class TenVersusSixty(unittest.TestCase):
    def test_same_trajectory_returns(self):
        plans = [astern_then_go(3.5, 0.3, 0.9), twitch(2.9, 0.2, 2.9), ST1.plan_astern(5.0)]
        out = {}
        for hz in ("10", "60"):
            args = ["--a11-rw-terminal", "tiers5", "--a11-gamma-rule", "vnext", "--a11-decision-hz", hz,
                    "--a11-rw-scale", "vnext", "--budget-timesteps", "16000" if hz == "10" else "96000"] + NEW_TERMS \
                + EVENT
            pipe = ST1.Pipeline("reach", list(plans), args)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=60000)
                out[hz] = ([A.discounted_return(r, pipe.gamma) / pipe.scale() for r in rewards],
                           [o["tier"] for o in outcome], [o["astern_event"]["charged"] for o in outcome])
            finally:
                pipe.close()
        r10, r60 = out["10"][0], out["60"][0]
        self.assertEqual(out["10"][1], out["60"][1])
        self.assertEqual(out["10"][2], out["60"][2])                 # the same charges (control-tick based)
        for a, b in zip(r10, r60):
            self.assertLessEqual(abs(a - b), 0.01 * max(abs(a), abs(b)), (a, b))
        print("\n  spec 17, 10 Hz vs 60 Hz returns (raw): %s vs %s; event charges %s"
              % (["%.4f" % v for v in r10], ["%.4f" % v for v in r60], ["%.4f" % v for v in out["10"][2]]))


class Preflight(unittest.TestCase):
    def preflight(self, *extra, task="journal:reach", vessel="blueboat"):
        return ST1.T.preflight(ST1.T.build_parser().parse_args(
            ["--task", task, "--vessel", vessel, "--training-seed", "90001", "--dry-run", "--out",
             str(Path(ST1.tempfile.gettempdir()) / "a11ev-none")] + list(extra)),
            reference_block=ST1.NO_MATCH, code_tree_sha256="e" * 64)

    def test_needs_tiers5_and_every_task_carries_it(self):
        with self.assertRaises(T.TrainingRefusal):
            self.preflight(*EVENT)
        old = self.preflight("--a11-rw-astern-event", "off")
        self.assertNotIn("a11", old)
        for task in ("journal:reach", "journal:path_following", "journal:path_hazard", "journal:station_keeping",
                     "journal:docking", "journal:harbour_mission"):
            plan = self.preflight("--a11-rw-terminal", "tiers5", *EVENT, task=task)
            self.assertEqual(plan["a11"]["switches"]["rw_astern_event"], "vnext", task)
        self.assertEqual(A.SWITCHES["rw_astern_event"], ("off", "vnext"))
        self.assertIn("rw_astern_event", A.EN_ROUTE)
        for carrier, carried in A.CARRIES.items():
            self.assertIn("rw_astern_event", carried, carrier)


if __name__ == "__main__":
    unittest.main(verbosity=2)
