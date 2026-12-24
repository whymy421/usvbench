"""rw_crash_clawback (史进 12-11 "撞了扣回一次性奖金"): CPU tests on the REAL HazardNavEnv (CPU stub) and the REAL
preflight; scripted motion = plumbing, not physics.

On the settlement tick of a DANGEROUS tier every one-off bonus the episode was paid (rw_route gates / lines; family
one-offs booked through A11Family.book_oneoff) is taken back once, carried at the PPO discount, so the discounted
return of a crash equals the same crash without the one-offs. Progress and shaping are never touched. Off (the
default) = the run before, bit for bit.

Run: python -B tasks/hazard_nav/test_a11_crash_clawback.py   (CPU, 1 thread)
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import types
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a11_route_max as RM  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
C17, S, A, R, TR = RM.C17, RM.S, RM.A, RM.R, RM.TR
route_at = RM.route_at
FAMILY = C17.importlib.import_module(S.ROOT + "._shared.a11_family")
GAMMA_TICK = 0.995                 # a visible discount (the trainer's own value is gamma ** (1 / hold ticks))
GATE_TASKS = [t for t in RM.TASKS if R.GATE[t]]


def attrs(task, claw=None):
    out = dict(RM.attrs(task), **{A.PROGRESS_GAMMA_FIELD: GAMMA_TICK})
    if claw is not None:
        out["rw_crash_clawback"] = claw
    return out


def collect_then_crash(env):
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
    return plan


def episode(task, claw, n=2):
    """(per-tick fed rewards [T, n] up to each row's own last tick, per-tick gate pays [T, n], outcomes, progress)."""
    env = C17.make_env(task, attrs(task, claw), n=n)
    C17.StartAwareScript(env, [collect_then_crash(env)] * n)
    env.reset()
    a11 = env._a11
    fed, pays = [], []
    ended = torch.zeros(n, dtype=torch.bool)
    last = a11.gate_sum.clone()
    for _ in range(3000):
        _, rew, te, tr, _ = env.step(torch.zeros(n, 2))
        live = ~ended
        fed.append(torch.where(live, rew.to(torch.float64).cpu(), torch.zeros(n, dtype=torch.float64)))
        now = a11.gate_sum.clone()
        # the gate pays only (a row ended this tick is reset after its rewards: gate_sum back to 0, not a pay)
        pays.append(torch.where(live, (now - last).clamp(min=0.0).cpu(), torch.zeros(n, dtype=torch.float64)))
        last = now
        ended |= (te | tr).to("cpu")
        if bool(ended.all()):
            break
    assert bool(ended.all()), task
    outs = [dict(a11.last_outcome[i]) for i in range(n)]
    return torch.stack(fed), torch.stack(pays), outs, float(a11.gamma_tick)


def disc(x, g):
    w = g ** torch.arange(x.shape[0], dtype=torch.float64)
    return (x * w.unsqueeze(-1)).sum(0)


class Tables(unittest.TestCase):
    def test_switch_table_and_refusals(self):
        terms = C17.importlib.import_module(S.ROOT + "._shared.ppo_vnext_a11_terms")
        self.assertEqual(terms.SWITCHES3["rw_crash_clawback"], ("off", "on"))
        self.assertIn("rw_crash_clawback", A.EN_ROUTE)
        for task in ("hazard_nav", "path_hazard", "harbor_mission"):
            self.assertIn("rw_crash_clawback", A.CARRIES[task], task)
        for task in ("station_keeping", "docking"):
            self.assertNotIn("rw_crash_clawback", A.CARRIES.get(task, ()), task)
        sw = {name: values[0] for name, values in A.SWITCHES.items()}
        sw.update(rw_terminal="tiers5", rw_crash_clawback="on", rw_route="off")
        self.assertTrue(any("rw_crash_clawback" in p for p in A.combination_problems(sw)))
        sw["rw_route"] = "max"
        self.assertFalse(any("rw_crash_clawback" in p for p in A.combination_problems(sw)))
        import a11_eval_policy_io as M
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["rw_crash_clawback"], "off")
        self.assertNotIn("rw_crash_clawback", M.RUN_IO_KEYS)

    def test_preflight(self):
        base = list(C17.BASE)
        base[base.index("--a11-rw-progress-clawback") + 1] = "off"
        plan = C17.preflight(*base, "--a11-rw-route", "max", "--a11-route-starts", "on",
                             "--a11-rw-crash-clawback", "on", task="journal:fortress")
        self.assertEqual(plan["a11"]["switches"]["rw_crash_clawback"], "on")
        with self.assertRaises(BaseException):       # needs rw_route
            C17.preflight(*base, "--a11-rw-crash-clawback", "on", task="journal:fortress")


class Ledger(unittest.TestCase):
    """A11Family.book_oneoff / oneoff_carry / crash_clawback on a bare engine object (the family pay path)."""

    def make(self, on=True, g=0.9):
        eng = FAMILY.A11Family.__new__(FAMILY.A11Family)
        eng.crash_claw_on, eng.gamma_tick, eng.n, eng.device = on, g, 2, "cpu"
        eng.oneoff_sum = torch.zeros(2, dtype=torch.float64)
        eng.oneoff_owed = torch.zeros(2, dtype=torch.float64)
        return eng

    def test_discounted_once(self):
        eng = self.make()
        pays = [(4.0, 0.0), (0.0, 0.0), (5.0, 3.0), (0.0, 0.0)]       # ticks 0..3; row 0 crashes on tick 3
        for k, p in enumerate(pays):
            eng.oneoff_carry()
            eng.book_oneoff(torch.tensor(p, dtype=torch.float64))
        claw = eng.crash_clawback([0])
        g = 0.9
        want = 4.0 / g ** 3 + 5.0 / g ** 1
        self.assertAlmostEqual(float(claw[0]), want, places=12)
        self.assertEqual(float(claw[1]), 0.0)                          # only the dangerous row
        self.assertAlmostEqual(float(eng.oneoff_sum[0]), 9.0, places=12)
        # the discounted return of the pays minus the claw on tick 3 = 0
        self.assertAlmostEqual(4.0 + 5.0 * g ** 2 - g ** 3 * want, 0.0, places=12)
        self.assertEqual(float(eng.crash_clawback([0])[0]), 0.0)       # once
        self.assertAlmostEqual(float(eng.crash_clawback([1])[1]), 3.0 / g, places=12)

    def test_off_books_nothing(self):
        eng = self.make(on=False)
        eng.oneoff_carry()
        eng.book_oneoff(torch.tensor((4.0, 5.0), dtype=torch.float64))
        self.assertEqual(eng.oneoff_owed.tolist(), [0.0, 0.0])
        self.assertEqual(eng.oneoff_sum.tolist(), [0.0, 0.0])


class Env(unittest.TestCase):
    def test_collect_then_crash(self):
        """The gates are paid on the way, then out of bounds: on takes back exactly the gates, discounted to the crash
        tick (the discounted return = off minus the discounted gate pays); progress / tier / value unchanged; off = no
        switch, bit for bit."""
        for task in GATE_TASKS:
            f_none, p_none, o_none, _ = episode(task, None)
            f_off, p_off, o_off, _ = episode(task, "off")
            f_on, p_on, o_on, g = episode(task, "on")
            self.assertTrue(torch.equal(f_none, f_off), task)
            self.assertEqual(repr(o_none), repr(o_off), task)
            self.assertTrue(torch.equal(p_on, p_off), task)
            self.assertEqual(f_on.shape, f_off.shape, task)
            for i in range(2):
                out = o_on[i]
                self.assertEqual(out["tier"], "dangerous", (task, out))
                self.assertEqual(out["gate_sum"], R.GATE[task], (task, i))
                self.assertEqual(out["stage3_terms_raw"]["progress"], o_off[i]["stage3_terms_raw"]["progress"])
                self.assertEqual(out["value"], o_off[i]["value"])
                cb = out["crash_clawback"]
                self.assertAlmostEqual(cb["oneoff_sum"], R.GATE[task], places=9)
                self.assertNotIn("crash_clawback", o_off[i])
            last = [int((f_off[:, i] != 0).nonzero().max()) for i in range(2)]
            for i in range(2):
                T = last[i]
                ks = torch.arange(T + 1, dtype=torch.float64)
                want = float((p_off[:T + 1, i] / g ** (T - ks)).sum())
                self.assertAlmostEqual(o_on[i]["crash_clawback"]["taken_back"], want, places=9)
                diff = f_off[:, i] - f_on[:, i]
                self.assertTrue(bool((diff[:T].abs() < 1e-5).all()), (task, i))        # only the crash tick moves
                self.assertAlmostEqual(float(diff[T]), want, delta=1e-3 * max(1.0, want))
                d_on, d_off = float(disc(f_on[:, i:i + 1], g)), float(disc(f_off[:, i:i + 1], g))
                d_gates = float(disc(p_off[:, i:i + 1], g))
                self.assertAlmostEqual(d_off - d_on, d_gates, delta=1e-3 * max(1.0, d_gates))
            print("\n  %s crash claw-back: gates %s, taken back %s" % (task, R.GATE[task],
                                                                     [o["crash_clawback"]["taken_back"] for o in o_on]))

    def test_no_crash_no_claw(self):
        """Doubling back to the end of the episode budget, no termination: on = off, bit for bit (gates kept)."""
        task = GATE_TASKS[0]
        got = {}
        for claw in ("off", "on"):
            env = C17.make_env(task, attrs(task, claw), n=2)
            lines = {}

            def plan(t, start, sc):
                line = lines.setdefault(id(sc), env._a11.route_polyline(sc))
                top = route_at(line, 0)[2] - float(sc.goal_radius_m) - 1.0
                s = 4.0 * t
                pos = s if s <= top else max(0.3 * top, 2 * top - s)
                (x, y), h, _ = route_at(line, pos)
                return x, y, h, 0.0, 0.0
            C17.StartAwareScript(env, [plan] * 2)
            env.reset()
            tops = [route_at(env._a11.route_polyline(env._journal_scenarios[i]), 0)[2] for i in range(2)]
            fed, done = RM.run(env, 2, int(2 * max(tops) / 4.0 / RM.DT) + 10)
            self.assertIsNone(done)
            got[claw] = (fed, env._a11.gate_sum.clone())
        self.assertTrue(torch.equal(got["off"][0], got["on"][0]))
        self.assertTrue((got["on"][1] == R.GATE[task]).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
