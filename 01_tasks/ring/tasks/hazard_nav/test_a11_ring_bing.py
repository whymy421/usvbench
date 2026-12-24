"""Ring retrain (史进 12-16 via 总管): kext_table bing, 65 / 60 / 50 and rw_fc_lag std1 on the ring, with nothing charged in
the first 2 s of any episode. CPU tests on the stage-1 harness (scripted motion = plumbing, not physics).
Run: python -B tasks/hazard_nav/test_a11_ring_bing.py"""
import unittest

import test_a11_fc_bing as F
from test_a11_fc_bing import A, ARGS, BING, BING_SHA, C17, DT, M, NEW, OLD, R, along, torch

TASK = "ring"
MIX = [x for x in ARGS if x != "--mixture-no-dynamic"]          # the old ring run keeps the intruder vessels


class Ring(unittest.TestCase):
    def test_plan(self):
        old, new = (C17.preflight(*x, task="journal:ring") for x in (MIX, MIX + BING))
        so, sn = old["a11"]["switches"], new["a11"]["switches"]
        self.assertEqual({k for k in sn if sn[k] != so.get(k)}, {"kext_table", "rw_fc_lag"})
        self.assertEqual(old["mixture"], new["mixture"])
        self.assertEqual(old["a11"]["rw_terminal_dangerous"], new["a11"]["rw_terminal_dangerous"])
        g = new["a11"]["gamma_vnext"]
        self.assertEqual(g["kext_table_sha256"], BING_SHA)
        ext = g["k_extreme_max"] * g["route_length_max_m"] / g["top_speed_mps"]
        self.assertAlmostEqual(g["gamma"], 0.8 ** (1.0 / (10.0 * ext)), delta=1e-15)
        self.assertEqual(M.stamp(M.policy_io_of_plan(new["a11"]))["kext_table"], "bing")
        self.assertEqual((R.PROGRESS[TASK], R.GATE[TASK], R.SAFE_FAILURE, R.FORMAL_SHARE), (22.0, 10.0, -15.0, 0.6))
        print("\n  gamma old %.10f new %.10f (k max %s -> %s)" % (old["a11"]["gamma_vnext"]["gamma"], g["gamma"],
              old["a11"]["gamma_vnext"]["k_extreme_max"], g["k_extreme_max"]))

    def test_lag_tick_by_tick(self):
        """The env's charge = a plain loop over clock and distance; none in an episode's first 2 s, whatever the clock says."""
        env = C17.make_env(TASK, NEW, n=8)
        C17.StartAwareScript(env, [along(env, v) for v in (3.0, 2.0, 1.5, 1.2, 1.0, 0.7)] + [C17.stay] * 2)
        env.reset()
        a = env._a11
        self.assertEqual((a.lag_grace, a.bing, a.lag_on), (2.0, True, True))
        n, plain, ended, kinds, lags, held = 8, [0.0] * 8, 0, set(), [], 0
        for _ in range(9000):
            r0, std, off = a.route_start.tolist(), a.standard.tolist(), a.clock_offset.tolist()
            goal = [float(env._journal_scenarios[i].goal_radius_m) for i in range(n)]
            tick = (env.episode_length_buf + 1).tolist()
            env.step(torch.zeros(n, 2))
            rem, got = a.route_last.tolist(), a.ep_terms["lag"].tolist()
            for i in range(n):
                if int(env.episode_length_buf[i]) != tick[i]:
                    ended += 1
                    kinds.add(a.last_outcome[i]["route_start"])
                    lags.append(plain[i])
                    plain[i] = 0.0
                    continue
                t = tick[i] * DT + off[i]
                want = (r0[i] - goal[i]) * min(1.0, max(0.0, (t - 2.0) / (std[i] - 2.0)))
                if want - (r0[i] - rem[i]) > 3.0:
                    if tick[i] * DT > 2.0 + 1e-9:
                        plain[i] += min(1.5 * DT, 15.0 - plain[i])
                    else:
                        held += 1
                self.assertAlmostEqual(got[i], plain[i], places=9)
        self.assertGreater(len(kinds), 1)
        book = a.term_book                                     # record only: every ended episode once, every term
        self.assertEqual(sum(v for k, v in book.items() if not k.startswith("term_")), ended)
        self.assertAlmostEqual(book["term_lag"], sum(lags), delta=0.026 * ended)       # the last tick of each episode
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for step in (32, 64):
                C17.T.append_term_book(d, step, book)
            rows = (F.Path(d) / "a11_term_totals.csv").read_text().splitlines()
        self.assertEqual((len(rows), len({len(x.split(",")) for x in rows})), (3, 1))
        print("\n  " + rows[0] + "\n  " + rows[1])
        self.assertAlmostEqual(max(lags), 15.0)
        print("\n  %d episodes ended, start kinds %s, charges %.2f .. %.2f, %d ticks behind but inside the first 2 s"
              % (ended, sorted(kinds), min(lags), max(lags), held))

    def test_late_drop(self):
        """On time = the 65 / 60 / 50 line; late = that line - 15 (45 just past T_std, 35 at T_ext); the gate: no drop."""
        for task, drop in ((TASK, 15.0), ("forced_crossing", 0.0)):
            env = C17.make_env(task, NEW, n=8)
            C17.StartAwareScript(env, [along(env, v) for v in (2.4, 2.0, 1.9, 1.8, 1.7, 1.6, 1.4, 1.2)])
            env.reset()
            a, seen = env._a11, {"on_time": [], "late": []}
            for _ in range(6000):
                tick = (env.episode_length_buf + 1).tolist()
                lines = [(float(a.direct[i]), float(a.standard[i]), float(a.extreme[i])) for i in range(8)]
                env.step(torch.zeros(8, 2))
                for i in range(8):
                    if int(env.episode_length_buf[i]) != tick[i] and a.last_outcome[i]["tier"] in seen:
                        o = a.last_outcome[i]
                        t, line = o["time_to_success_s"], R.arrival_bing(o["time_to_success_s"], *lines[i])
                        self.assertEqual(o["tier"] == "late", t > lines[i][1])
                        self.assertAlmostEqual(o["value"], line - (drop if o["tier"] == "late" else 0.0), places=9)
                        seen[o["tier"]].append(o["value"])
            print("\n  %s on time %d (%.1f .. %.1f) late %d (%.1f .. %.1f)" % (task, len(seen["on_time"]), min(seen["on_time"]),
                  max(seen["on_time"]), len(seen["late"]), min(seen["late"]), max(seen["late"])))

    def test_starts(self):
        env = C17.make_env(TASK, NEW, n=8)
        C17.StartAwareScript(env, [C17.stay] * 8)
        a, ahead, moved = env._a11, [], 0
        for rep in range(12):
            env.reset()
            for i in range(8):
                total = float(a.route_start[i]) - float(env._journal_scenarios[i].goal_radius_m)
                done = float(a.route_start[i] - a.route_last[i])
                ahead.append(R.fc_schedule(float(a.clock_offset[i]) + DT, float(a.standard[i]), total) - done)
                moved += float(a.clock_offset[i]) > 0
        print("\n  %d of 96 starts on the route; schedule ahead of the start by at most %.2f m; more than 3 m: %d"
              % (moved, max(ahead), sum(x > 3.0 for x in ahead)))
        self.assertGreater(moved, 15)

    def test_stand_still(self):
        env = C17.make_env(TASK, dict(NEW, route_starts="off"), n=2)
        C17.StartAwareScript(env, [C17.stay] * 2)
        env.reset()
        a, ext, direct = env._a11, float(env._a11.extreme[0]), float(env._a11.direct[0])
        for k in range(1, 9000):
            _, _, te, tr, _ = env.step(torch.zeros(2, 2))
            if bool((te | tr)[0]):
                break
        self.assertEqual((a.last_outcome[0]["tier"], a.last_outcome[0]["value"]), ("safe_failure", -15.0))
        self.assertLessEqual(abs(k * DT - ext), DT + 1e-9)
        self.assertAlmostEqual(ext, 2.0 * direct, places=6)

    def test_narrow_gate_unchanged(self):
        env = C17.make_env("forced_crossing", NEW, n=1)
        env.reset()
        self.assertEqual(env._a11.lag_grace, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
