"""Narrow gate retrain (史进 12-15 via 总管): kext_table bing, the 65 / 60 / 50 arrival and rw_fc_lag std1. CPU tests on the
stage-1 harness (the REAL HazardNavEnv on the CPU stub; scripted motion = plumbing, not physics).
Run: python -B tasks/hazard_nav/test_a11_fc_bing.py        (CPU, 1 thread)
     python -B tasks/hazard_nav/test_a11_fc_bing.py dump OUT.json   (old-switch trace digest: run the SAME file against two trees'
                                                                    tasks/hazard_nav folders with FC_BING_TREE=<tree>)"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import types
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
TREE = Path(os.environ.get("FC_BING_TREE") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(TREE / "tasks" / "hazard_nav"))
import test_a11_route as TR  # noqa: E402
import torch  # noqa: E402

C17, S, A, A11T, M, DT, R = TR.C17, TR.S, TR.A, TR.A11T, TR.M, TR.DT, TR.R
TASK = "forced_crossing"
BING_SHA = "2397dd92547b63967a5e48c91682e87351aee39e6ff08e742bb437e34ae99a5a"
V1_SHA = "d696b50e82aa3324b0ec62ccde16e33e27d5c232416cf58ce6b25943c180cf36"
OLD = dict(rw_terminal="tiers5", rw_progress_amp="vnext", rw_progress_clawback="off", rw_route="on", route_starts="on",
           obs_clock="on", obs_speed_norm="vessel_top", rw_circle="on", rw_time_cost="vnext", rw_obstacle="vnext",
           rw_astern="vnext", rw_astern_event="vnext")
OLD[A.PROGRESS_GAMMA_FIELD] = 0.9997
NEW = dict(OLD, kext_table="bing", rw_fc_lag="std1")
ARGS = ["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz", "10",
        "--a11-obs-speed-norm", "vessel_top", "--budget-timesteps", "32000", "--a11-rw-progress-amp", "vnext",
        "--a11-rw-progress-clawback", "off", "--a11-rw-route", "on", "--a11-route-starts", "on", "--a11-rw-circle", "on",
        "--a11-rw-time-cost", "vnext", "--a11-rw-obstacle", "vnext", "--a11-rw-astern", "vnext", "--a11-rw-astern-event",
        "vnext", "--mixture-mode", "d1_d2", "--mixture-no-dynamic"]
BING = ["--a11-kext-table", "bing", "--a11-rw-fc-lag", "std1"]


def along(env, speed):
    """Along the formal route at ``speed`` m/s from the row's actual start (a route start keeps its own arc)."""
    memo = {}

    def f(t, start, sc):
        key = (id(sc), start[0], start[1])
        if key not in memo:
            line = env._a11.route_polyline(sc)
            end = TR.route_at(line, 0)[2]
            arcs = [0.05 * k for k in range(int(end / 0.05) + 1)]
            memo[key] = (line, min(arcs, key=lambda s: math.hypot(*(TR.route_at(line, s)[0] - (start[0], start[1])))))
        line, s0 = memo[key]
        (x, y), h, end = TR.route_at(line, s0 + speed * t)
        return x, y, h, speed * math.cos(h), speed * math.sin(h)
    return f


def dump():
    """Digest of observation, reward, termination and outcome, tick by tick, old switches only (both trees know them)."""
    out = {}
    for task in (TASK, "moving_basin"):
        attrs = OLD if task == TASK else {k: v for k, v in OLD.items() if k not in ("rw_route", "route_starts")}
        torch.manual_seed(0)
        env = C17.make_env(task, dict(attrs), n=6)
        a = env._a11
        # forward at 5 speeds + standing still; layouts, starts and resets are the env's own
        if task == TASK:
            plans = [along(env, v) for v in (3.0, 2.0, 1.4, 1.0)] + [C17.stay, C17.go_goal(2.5)]
        else:
            plans = [C17.go_goal(v) for v in (3.0, 2.0, 1.4, 1.0, 2.5)] + [C17.stay]
        C17.StartAwareScript(env, plans)
        obs, _ = env.reset()
        h, ends, total = hashlib.sha256(), [], 0.0
        for k in range(2400):
            obs, rew, te, tr, _ = env.step(torch.zeros(6, 2))
            for x in (obs["policy"], rew, te, tr):
                h.update(x.detach().cpu().numpy().tobytes())
            total += float(rew.to(torch.float64).sum())
            for i in (te | tr).nonzero().flatten().tolist():
                o = a.last_outcome[i]
                ends.append([k, i, o["tier"], o["value"], o["time_to_success_s"] if o["success"] else None])
            if k % 200 == 199:
                h.update(b"|")
        out[task] = {"sha256": h.hexdigest(), "ticks": 2400, "reward_sum": total, "ends": ends}
    return out


class Tables(unittest.TestCase):
    def test_tables(self):
        for name, values in (("kext_table", ("v1", "bing", "wamv")), ("rw_fc_lag", ("off", "std1"))):
            self.assertEqual(A.SWITCHES[name], values)
            self.assertEqual(tuple(A11T.STAGE3_VALUES[name]), values)
            self.assertEqual(A.DEFAULTS[name], values[0])
            self.assertIn(name, A.CARRIES["hazard_nav"])
        self.assertEqual((A.KEXT_BING_TASKS, M.KEXT_TASKS_EVAL), ((TASK, "ring"), (TASK, "ring")))
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["rw_fc_lag"], "off")
        self.assertEqual({k: M.KEXT_TABLE_SHA256_EVAL[k] for k in ("v1", "bing")}, {"v1": V1_SHA, "bing": BING_SHA})   # + wamv (12-21)
        raw = Path(A.KEXT_BING_TABLE_FILE).read_bytes()
        self.assertEqual((hashlib.sha256(raw).hexdigest(), raw.count(b"\r")), (BING_SHA, 0))
        self.assertEqual((R.FC_LAG_START_S, R.FC_LAG_MARGIN_M, R.FC_LAG_RATE, R.FC_LAG_CAP), (2.0, 3.0, 1.5, 15.0))
        self.assertIn(BING_SHA, (TREE / "scripts" / "cert_v3.py").read_text(encoding="utf-8"))
        # 丙 is 2.0 in every condition this training draws (calm, D1 / D2 of the six suites)
        k = A.load_train_table("bing")["k_extreme"]
        self.assertEqual({k["calm"]["0"]} | {row[d] for s, row in k.items() if s not in ("calm", "dynamic") for d in "12"}, {2.0})

    def test_preflight(self):
        old, new = (C17.preflight(*x, task="journal:" + TASK) for x in (ARGS, ARGS + BING))
        so, sn = dict(old["a11"]["switches"]), dict(new["a11"]["switches"])
        self.assertEqual({k for k in sn if sn[k] != so.get(k)}, {"kext_table", "rw_fc_lag"})
        self.assertEqual(old["mixture"], new["mixture"])
        self.assertIs(new["mixture"]["dynamic_wired"], False)
        self.assertEqual(old["a11"]["rw_terminal_dangerous"], new["a11"]["rw_terminal_dangerous"])
        g = new["a11"]["gamma_vnext"]
        self.assertEqual(g["kext_table_sha256"], BING_SHA)
        ext = g["k_extreme_max"] * g["route_length_max_m"] / g["top_speed_mps"]
        self.assertAlmostEqual(g["gamma"], 0.8 ** (1.0 / (10.0 * ext)), delta=1e-15)
        self.assertNotIn("a11_train_kext_table", old["a11"])
        self.assertTrue(new["a11"]["a11_train_kext_table"]["eval_carries"])
        self.assertEqual(M.stamp(M.policy_io_of_plan(new["a11"]))["kext_table"], "bing")
        self.assertNotIn("kext_table", M.stamp(M.policy_io_of_plan(old["a11"])))
        print("\n  gamma old %.16f  new %.16f (k max %s -> %s)" % (old["a11"]["gamma_vnext"]["gamma"], g["gamma"],
              old["a11"]["gamma_vnext"]["k_extreme_max"], g["k_extreme_max"]))

    def test_refusals(self):
        def swap(flag, value):
            out = ARGS + BING
            i = out.index(flag)
            return out[:i] + ([flag, value] if value else []) + out[i + 2:]
        no_starts = swap("--a11-route-starts", None)
        i = no_starts.index("--a11-rw-route")
        no_route = no_starts[:i] + no_starts[i + 2:]
        plain = [x for x in ARGS if x not in ("--mixture-mode", "d1_d2", "--mixture-no-dynamic")]
        for args, task, why in ((swap("--a11-kext-table", None), TASK, "rw_fc_lag=std1 only together with kext_table=bing"),
                                (no_route, TASK, "rw_fc_lag=std1 only together with rw_route=on"),
                                (plain + BING[:2], "iceberg", "kext_table=bing is defined for forced_crossing, ring only"),
                                (plain + BING[2:], "iceberg", "rw_fc_lag=std1 is defined for forced_crossing, ring only")):
            with self.assertRaises(C17.T.TrainingRefusal) as e:
                C17.preflight(*args, task="journal:" + task)
            self.assertIn(why, str(e.exception))
        for kw, why in ((dict(obs_clock="off", kext_table="bing"), "needs obs_clock on"),
                        (dict(obs_clock="on", kext_table="bing", task="journal:iceberg"), "forced_crossing, ring only")):
            with self.assertRaises(M.A11EvalError) as e:
                M.policy_io(kw.pop("obs_clock"), 10, **kw)
            self.assertIn(why, str(e.exception))
        with self.assertRaises(M.A11EvalError) as e:
            M.configure_cfg(types.SimpleNamespace(rw_fc_lag="std1"), M.policy_io("on", 10))
        self.assertIn("rw_fc_lag", str(e.exception))

    def test_smoke_checker(self):
        import check_mix_d2_smoke as CK
        ref, why = CK.reference(TASK, "blueboat_v2", a11_kext="bing")
        self.assertIsNone(why)
        self.assertEqual((ref["table_sha256"], ref["a11_table_sha256"]), (V1_SHA, BING_SHA))
        self.assertIsNone(CK.reference("iceberg", "blueboat_v2", a11_kext="bing")[0])


    def test_tier_counts_file(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for step, hit in ((32, 1), (64, 3)):
                C17.T.append_tier_counts(d, step, {"on_time": 2, "dangerous": hit})
            self.assertEqual((Path(d) / "a11_tier_counts.csv").read_bytes(), b"timestep,dangerous,on_time\n32,1,2\n64,3,2\n")
            C17.T.append_tier_counts(Path(d) / "absent", 1, {"on_time": 0})       # no folder: a warning, no exception
        env = C17.make_env(TASK, OLD, n=1)
        env.reset()
        self.assertFalse(env._a11.lag_on)
        self.assertEqual(set(env._a11.counts), set(A.TIER_NAMES))


class Rules(unittest.TestCase):
    def test_values(self):
        for t, v in ((5, 65), (10, 65), (12.5, 62.5), (15, 60), (17.5, 55), (20, 50)):
            self.assertAlmostEqual(R.arrival_bing(t, 10.0, 15.0, 20.0), v)
        # 26 m over [2 s, 15 s]: 2 m/s
        for t, v in ((0, 0), (2, 0), (3, 2), (8.5, 13), (15, 26), (30, 26)):
            self.assertAlmostEqual(R.fc_schedule(t, 15.0, 26.0), v)
            self.assertAlmostEqual(float(R.fc_schedule(torch.tensor(float(t), dtype=torch.float64), 15.0, 26.0)), v)

    def test_lag_tick_by_tick(self):
        """The env's charge = a plain loop over clock and distance (route starts and their clock included); no start behind."""
        env = C17.make_env(TASK, NEW, n=8)
        C17.StartAwareScript(env, [along(env, v) for v in (3.0, 2.0, 1.5, 1.2, 1.0, 0.7)] + [C17.stay] * 2)
        env.reset()
        a = env._a11
        n, plain, ended, kinds, lags = 8, [0.0] * 8, 0, set(), []
        for _ in range(5000):
            r0, std, off = a.route_start.tolist(), a.standard.tolist(), a.clock_offset.tolist()
            goal = [float(env._journal_scenarios[i].goal_radius_m) for i in range(n)]
            tick = (env.episode_length_buf + 1).tolist()
            env.step(torch.zeros(n, 2))
            rem, got = a.route_last.tolist(), a.ep_terms["lag"].tolist() if "lag" in a.ep_terms else a.ep_terms["fc_lag"].tolist()
            for i in range(n):
                if int(env.episode_length_buf[i]) != tick[i]:          # ended and reset
                    ended += 1
                    kinds.add(a.last_outcome[i]["route_start"])
                    lags.append(plain[i])
                    plain[i] = 0.0
                    continue
                t = tick[i] * DT + off[i]
                want = (r0[i] - goal[i]) * min(1.0, max(0.0, (t - 2.0) / (std[i] - 2.0)))
                behind = want - (r0[i] - rem[i])
                if tick[i] == 1:
                    self.assertLess(behind, 3.0, (i, off[i]))
                if behind > 3.0:
                    plain[i] += min(1.5 * DT, 15.0 - plain[i])
                self.assertAlmostEqual(got[i], plain[i], places=9)
        self.assertGreater(len(kinds), 1)
        self.assertAlmostEqual(max(lags), 15.0)
        print("\n  %d episodes ended, start kinds %s, charges %.2f .. %.2f" % (ended, sorted(kinds), min(lags), max(lags)))

    def test_starts_not_behind(self):
        """Many route starts: the schedule is never more than the margin ahead at the first tick."""
        env = C17.make_env(TASK, NEW, n=8)
        C17.StartAwareScript(env, [C17.stay] * 8)
        worst, moved = -1e9, 0
        a = env._a11
        for rep in range(12):
            env.reset()
            for i in range(8):
                total = float(a.route_start[i]) - float(env._journal_scenarios[i].goal_radius_m)
                done = float(a.route_start[i] - a.route_last[i])
                worst = max(worst, R.fc_schedule(float(a.clock_offset[i]) + DT, float(a.standard[i]), total) - done)
                moved += float(a.clock_offset[i]) > 0
        print("\n  %d of 96 starts on the route; schedule ahead of the start by at most %.2f m" % (moved, worst))
        self.assertGreater(moved, 15)
        self.assertLess(worst, 3.0)

    def test_episode_end(self):
        """Standing still ends at T_ext of 丙 (2.0 x direct) as a safe failure, sum - 15 - 15 - 2."""
        env = C17.make_env(TASK, dict(NEW, route_starts="off"), n=2)
        C17.StartAwareScript(env, [C17.stay] * 2)
        env.reset()
        a, fed = env._a11, torch.zeros(2, dtype=torch.float64)
        ext = [2.0 * float(x) for x in a.direct]
        for k in range(1, 3000):
            _, rew, te, tr, _ = env.step(torch.zeros(2, 2))
            fed += rew.to(torch.float64)
            if bool((te | tr).any()):
                break
        self.assertEqual(a.last_outcome[0]["tier"], "safe_failure")
        self.assertLessEqual(abs(k * DT - ext[0]), DT + 1e-9)
        self.assertAlmostEqual(float(fed[0]), -32.0, delta=0.2)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "dump":
        Path(sys.argv[2]).write_text(json.dumps(dump(), indent=1), encoding="utf-8")
    else:
        unittest.main(verbosity=2)
