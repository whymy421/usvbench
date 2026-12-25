"""Three fortress policies in one whole-course episode (a11_relay_splice.py, scripts/a11_relay_splice.py; 2026-12-22): CPU tests
on the stage-1 harness (scripted hulls, stand-in policies; the last class uses skrl's own PPO agent).
Run: python -B tasks/hazard_nav/test_a11_relay_splice.py"""
from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest

sys.dont_write_bytecode = True
import gymnasium as REAL_GYM  # noqa: E402   (before the harness puts its stand-ins in place)
from skrl.utils.runner.torch import Runner  # noqa: E402
import torch._dynamo  # noqa: E402,F401
import skrl.agents.torch.ppo  # noqa: E402,F401
import skrl.memories.torch  # noqa: E402,F401
import skrl.trainers.torch  # noqa: E402,F401
import skrl.utils.model_instantiators.torch  # noqa: E402,F401
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a11_relay as TY  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

C17, S, J, R, Y, DT = TY.C17, TY.S, TY.J, TY.R, TY.Y, TY.DT
P = importlib.import_module(S.ROOT + ".hazard_nav.a11_relay_splice")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import a11_relay_splice as L  # noqa: E402


def whole(n, plans, **extra):
    """The evaluation env of the whole course: the clock numbers only, no training reward, no relay."""
    env = C17.make_env("fortress", dict(obs_clock="on", **extra), n=n)
    C17.StartAwareScript(env, plans)
    return env


def scene_of(env, sc):
    a11 = env._a11
    hull = env._journal_vertices.detach().to("cpu", torch.float64).numpy()
    return Y.Scene(sc, a11.route_polyline(sc), hull, a11.hull_length, J.quarter_turn_xy)


class Lazy:
    """One thing per scenario, made when first asked for (every episode has a new scenario)."""

    def __init__(self, make):
        self.make, self.env, self.got = make, None, {}

    def __call__(self, sc):
        if id(sc) not in self.got:
            self.got[id(sc)] = (sc, self.make(scene_of(self.env, sc)))
        return self.got[id(sc)][1]


def course(sn):
    """gate line, corridor line, then straight to the goal."""
    return np.concatenate((sn.lead_line(0, "axis"), sn.lead_line(1, "axis")[1:], np.zeros((1, 2))))


def along(line, speed):
    def f(t, start, sc):
        (x, y), h, _ = TY.route_at(line(sc), speed * t)
        return x, y, h, speed * math.cos(h), speed * math.sin(h)
    return f


class SameInput(unittest.TestCase):
    """What a leg's policy is fed in the splice = what the training env of its segment gives at the same places."""

    def training(self, seg, norm, plans):
        env = C17.make_env("fortress", TY.attrs("fortress", route_starts="on", obs_clock="on", relay_seg=seg,
                                                relay_starts="handover", obs_speed_norm=norm), n=len(plans))
        C17.StartAwareScript(env, plans)
        return env

    def same_scenes(self, a, b):
        self.assertEqual([tuple(s.start_xy) for s in a._journal_scenarios], [tuple(s.start_xy) for s in b._journal_scenarios])

    def test_gate_from_the_start(self):
        for norm in ("fixed2", "vessel_top"):
            line = Lazy(lambda sn: sn.lead_line(0, "axis"))
            train, env = self.training("gate", norm, [along(line, 2.0)] * 3), whole(3, [along(line, 2.0)] * 3)
            line.env = env
            got, want = env.reset()[0]["policy"], train.reset()[0]["policy"]
            self.same_scenes(train, env)
            sp = P.Splice(env, (norm, "fixed2", "fixed2"), 6)
            for k in range(240):
                sp.look()
                x = sp.features(got)[0]
                self.assertTrue(torch.equal(x, want), (norm, k, (x - want).abs().max(0)))
                got, want = env.step(torch.zeros(3, 2))[0]["policy"], train.step(torch.zeros(3, 2))[0]["policy"]
            self.assertEqual(sp.leg.tolist(), [0, 0, 0])

    def test_lane_after_the_handover(self):
        """The boat appears at a training handover start; from the takeover on the lane numbers are the training env's:
        bit for bit at the first decision (but for the three speeds, which the harness sets one tick later), then within 2e-6
        (the two scripts reach the same place by different float sums)."""
        for norm in ("fixed2", "vessel_top"):
            at, starts, axes, index = 900, [], [], {}

            def drift(i, t):
                (x, y, yaw, _), n = starts[i], axes[i]
                return x + 0.4 * t * n[0], y + 0.4 * t * n[1], yaw + 0.1 * t, 0.4 * n[0], 0.4 * n[1]

            def later(t, start, sc):
                u = t - at * DT
                if u > -1.0e-9:
                    return drift(index[tuple(sc.start_xy)], max(u, 0.0))
                line, end = before(sc)                                     # along the line, and wait 0.6 m before the handover
                (x, y), h, _ = TY.route_at(line, min(2.6 * t, end - 0.6))
                return x, y, h, 0.0, 0.0
            train = self.training("lane", norm, [lambda t, s, sc, i=i: drift(i, t) for i in range(4)])
            env = whole(4, [later] * 4)
            before = Lazy(lambda sn: (sn.lead_line(0, "axis"), float(Y._arc_points(sn.lead_line(0, "axis"))[-1])))
            before.env = env
            got, want = env.reset()[0]["policy"], train.reset()[0]["policy"]
            self.same_scenes(train, env)
            starts += [TY.start_of(train, i) for i in range(4)]
            axes += [train._a11.relay.rows[i]["axis"] for i in range(4)]
            index.update({tuple(sc.start_xy): i for i, sc in enumerate(env._journal_scenarios)})
            sp = P.Splice(env, ("fixed2", norm, "fixed2"), 6)
            for k in range(at):
                sp.look()
                self.assertEqual(sp.leg.tolist(), [0] * 4)
                got = env.step(torch.zeros(4, 2))[0]["policy"]
            for k in range(90):
                sp.look()
                self.assertEqual(sp.leg.tolist(), [1] * 4)
                x = sp.features(got)[1]
                if k == 0:
                    self.assertEqual(x[:, 42:].tolist(), [[1.0, 1.0]] * 4)
                keep = [c for c in range(44) if k > 0 or c not in (3, 4, 5)]
                gap = (x - want).abs()
                same = keep if k == 0 else [c for c in keep if c < 42]
                self.assertLessEqual(float(gap[:, same].max()), 0.0 if k == 0 else 2.0e-6, (norm, k, gap.max(0)))
                self.assertLessEqual(float(gap[:, 42:].max()), 1.0e-6)
                got, want = env.step(torch.zeros(4, 2))[0]["policy"], train.step(torch.zeros(4, 2))[0]["policy"]


class Course(unittest.TestCase):
    def drive(self, legs, speed=2.6, hold=6, n=3, plan=None):
        line = Lazy(course)
        env = whole(n, [plan or along(line, speed)] * n)
        line.env = env
        obs = env.reset()[0]["policy"]
        return env, obs, P.Splice(env, legs, hold)

    def test_whole_course(self):
        """Along the line through both gates to the goal: one lock per gate, in order, at the training's line; the takeover waits for
        the decision tick; the three input sets are the right ones; the goal counts at both limits."""
        env, obs, sp = self.drive(("vessel_top", "fixed2", "fixed2"))
        n, scenes, seen, done, rows, again = 3, [scene_of(env, sc) for sc in env._journal_scenarios], [[] for _ in range(3)], {}, [], []
        v = sp.hull_np
        for k in range(4000):
            before = [len(r["handovers"]) for r in sp.rows] if k else [0] * n
            sp.look()
            pose = env._journal_pose(env.robot.data, env.scene.env_origins)
            x = sp.features(obs)
            self.assertIs(x[2], obs)                                                       # the centre leg: the env's own numbers
            self.assertTrue(torch.equal(x[0][:, 6:42], obs[:, 6:42]) and torch.equal(x[1][:, 6:42], obs[:, 6:42]))
            for i in range(n):
                if i in done:
                    continue
                seen[i].append(int(sp.leg[i]))
                far = float(np.hypot(*R.hull_at(v, *pose[i].tolist()).T).max())
                zone = sp.rows[i]["zone"]
                self.assertEqual(zone, sum(far < line for line in scenes[i].lines))         # the training's arrival line
                if len(sp.rows[i]["handovers"]) > before[i]:
                    h = sp.rows[i]["handovers"][-1]
                    self.assertEqual(h["tick"], int(env.episode_length_buf[i]))
                    self.assertAlmostEqual(h["speed_mps"], 2.6, places=3)
                    self.assertLess(abs(h["bow_off_axis_deg"]), 1.0)
                self.assertLessEqual(int(sp.leg[i]), zone)
                if k % 6 == 0:
                    self.assertEqual(int(sp.leg[i]), zone)                                 # taken over at the decision tick
            again += [len(done)] if any(k == t + 1 and sp.rows[i]["leg"] == 0 and not sp.rows[i]["handovers"] and
                                        sp.rows[i]["ordinal"] == 1 for i, t in done.items()) else []
            ordinals = [int(o) for o in env._journal_episode_ordinal]
            obs, _, te, tr, _ = env.step(torch.zeros(n, 2))
            obs = obs["policy"]
            for i in range(n):
                if bool(te[i] | tr[i]) and i not in done:
                    done[i] = k
                    self.assertGreater(int(env._journal_episode_ordinal[i]), ordinals[i])
                    rows.append(sp.finish(i, {"env": i, "ep": 0, "success": bool(env.episode_success[i]),
                                              "tts_s": float(env.time_to_success[i]), "termination_reason": "success"}))
            if len(done) == n:
                break
        self.assertEqual(len(done), n)
        for i in range(n):
            self.assertEqual(sorted(set(seen[i])), [0, 1, 2])
            self.assertEqual(seen[i], sorted(seen[i]))                                     # never back
        for r in rows:
            self.assertTrue(r["arrived"] and r["success_5p4"] and r["success_3p9"], r)
            self.assertEqual([h["handover"] for h in r["handovers"]], ["gate->lane", "lane->centre"])
            for h in r["handovers"]:
                self.assertEqual(h["taken_tick"] % 6, 0)
                self.assertTrue(0 <= h["taken_tick"] - h["tick"] < 6, h)
            self.assertAlmostEqual(r["limit_5p4_s"] / r["standard_s"], 5.4 / 3.6, places=4)
            self.assertAlmostEqual(r["limit_3p9_s"] / r["standard_s"], 3.9 / 3.6, places=4)
        total = P.summary(rows)
        self.assertEqual((total["3p9"]["success"], total["5p4"]["success"], total["published"]), (3, 3, "3 / 3 (3.9)"))
        self.assertIn(1, again)                                                            # the next episode began at the gate leg

    def test_locked(self):
        """Pushed out through the gate after the lock: the lane policy stays in charge, the log counts it, no second handover."""
        inner = Lazy(lambda sn: (sn.lead_line(0, "axis"), float(Y._arc_points(sn.lead_line(0, "axis"))[-1]), sn.axes[0][1]))

        def plan(t, start, sc):
            line, end, n = inner(sc)
            s = 2.6 * t
            back = min(max(s - end - 0.1, 0.0), 8.0)
            (x, y), h, _ = TY.route_at(line, min(s, end))                  # to 0.1 m past the end, 4 m back out, in again, stop
            u = min(max(s - end, 0.0), 0.1) - (4.0 - abs(back - 4.0))
            return x + u * n[0], y + u * n[1], h, 0.0, 0.0
        inner.env = whole(1, [C17.stay])
        env, obs, sp = self.drive(("fixed2",) * 3, plan=plan)
        for _ in range(960):
            sp.look()
            obs = env.step(torch.zeros(3, 2))[0]["policy"]
        self.assertEqual(sp.leg.tolist(), [1] * 3)
        for r in sp.rows:
            self.assertEqual((len(r["handovers"]), r["ordinal"]), (1, 0))
            self.assertGreater(r["back_ticks"][0], 10)
            self.assertEqual(r["back_ticks"][1], 0)
        # lane numbers do not restart at the way back in: the clock runs on from the only takeover
        self.assertLess(float(sp.features(obs)[1][0, 42]), 1.0)

    def test_finish_books(self):
        """Which leg and how, at 3.9 and at 5.4."""
        env, obs, sp = self.drive(("fixed2",) * 3, plan=C17.stay)
        sp.look()
        row = sp.rows[0]
        now, ext = row["limit_now_s"], row["limit_train_s"]
        self.assertGreater(ext, now)

        def end(zone, t, reason, success=False, taken=None, zone_now=None):
            row.update(zone=zone, leg=zone, last=[0.0, 0.0, 0.0, 0.0, t - DT], zone_at={"3p9": zone_now, "5p4": None},
                       handovers=[] if taken is None else [{"speed_mps": 1.0, "bow_off_axis_deg": 0.0, "taken_tick": taken}] * zone)
            r = sp.finish(0, {"env": 0, "ep": 0, "success": success, "tts_s": t if success else None, "termination_reason": reason})
            return [r["how_3p9"], r["failed_in_3p9"], r["how_5p4"], r["failed_in_5p4"], r["crash_within_3s_of_takeover"]], r
        self.assertEqual(end(1, 10.0, "collision", taken=int(8.0 / DT))[0], ["crash", "lane", "crash", "lane", True])
        self.assertEqual(end(1, 10.0, "collision", taken=int(6.0 / DT))[0], ["crash", "lane", "crash", "lane", False])
        self.assertEqual(end(0, 10.0, "collision")[0], ["crash", "gate", "crash", "gate", False])
        late = end(2, 0.5 * (now + ext), "success", True, taken=5, zone_now="lane")
        self.assertEqual(late[0], ["timeout", "lane", "success", None, False])
        self.assertEqual((late[1]["success_3p9"], late[1]["success_5p4"]), (False, True))
        self.assertEqual(end(2, 0.5 * (now + ext), "collision", taken=5, zone_now="lane")[0], ["timeout", "lane", "crash", "centre", False])
        self.assertEqual(end(1, ext, "timeout", taken=5, zone_now="gate")[0], ["timeout", "gate", "timeout", "lane", False])
        self.assertEqual(end(2, now - 1.0, "success", True, taken=5)[0], ["success", None, "success", None, False])

    def run_both(self, tokens, ticks=4000, plan=None, setup=None):
        """The same scripted drive with the handover by the true place and by the estimate: per switch (rows at the first episode's
        end or at the last tick, every leg's inputs, the legs, the locks per gate, the estimate's error at every tick)."""
        out = {}
        for by in P.HANDOVER_BY:
            line = Lazy(course)
            pool = S.admitted_pool(C17.FAM, "fortress", "blueboat_v2", num_envs=3, episodes=(0, 1, 2))
            cfg = S.journal_cfg(C17.FAM, "fortress", "blueboat_v2", num_envs=3, pool=pool, tokens=tokens)
            cfg.obs_clock = "on"
            env = S.make_env(C17.FAM, cfg)
            C17.StartAwareScript(env, [plan or along(line, 2.6)] * 3)
            line.env = env
            obs = env.reset()[0]["policy"]
            if setup is not None:
                setup(env)
            sp, got = P.Splice(env, ("vessel_top", "fixed2", "fixed2"), 6, by), {"x": [], "leg": [], "gap": [], "rows": {}, "locks": []}
            for k in range(ticks):
                sp.look()
                got["x"].append([x.clone() for x in sp.features(obs)])
                got["leg"].append(sp.leg.tolist())
                got["locks"].append([len(r["handovers"]) for r in sp.rows])
                pose = env._journal_pose(env.robot.data, env.scene.env_origins)
                got["gap"].append(env.journal_estimate.position.to(torch.float64) - pose[:, :2])
                if by == "estimate":                                       # the estimate the observation itself was built from
                    to_goal = -env.journal_estimate.position.to(torch.float32)
                    way = torch.clamp(torch.norm(to_goal, dim=-1) / env.d0_per_env, 0.0, 1.0)
                    self.assertTrue(torch.equal(way.to(obs), obs[:, 2]))
                obs, _, te, tr, _ = env.step(torch.zeros(3, 2))
                obs = obs["policy"]
                for i in range(3):
                    if bool(te[i] | tr[i]) and i not in got["rows"]:
                        got["rows"][i] = sp.finish(i, {"env": i, "ep": 0, "success": bool(env.episode_success[i]),
                                                       "tts_s": float(env.time_to_success[i]), "termination_reason": "success"})
                if len(got["rows"]) == 3:
                    break
            got["sp"] = sp
            out[by] = got
        return out["true"], out["estimate"]

    def test_estimate_without_error(self):
        """No perception suite (calm, and wind + current): both switches bit for bit the same, but for the switch's own fields."""
        for tokens in ((), ("wind=D2", "current=D2")):
            a, b = self.run_both(tokens)
            self.assertEqual(len(a["rows"]), 3)
            self.assertEqual(float(torch.stack(b["gap"]).abs().max()), 0.0)
            self.assertEqual((a["leg"], a["locks"]), (b["leg"], b["locks"]))
            self.assertTrue(all(torch.equal(x, y) for p, q in zip(a["x"], b["x"]) for x, y in zip(p, q)))
            for i in range(3):
                r, e = a["rows"][i], b["rows"][i]
                self.assertEqual((r.pop("handover_by"), e.pop("handover_by")), ("true", "estimate"))
                for h in e["handovers"]:
                    self.assertEqual((h.pop("est_x"), h.pop("est_y"), h.pop("truly_inside")), (h["x"], h["y"], True))
                self.assertEqual(r, e)

    def test_estimate_with_error(self):
        """Bias, latency, noise: the handover follows the estimate, at another moment than by the true place; one lock per
        gate, in order, never back; the referee's side of the log stays true."""
        moved = {}
        for tokens in (("perception.bias=D4",), ("perception.latency=D4",), ("perception.noise=D4",)):
            a, b = self.run_both(tokens)
            self.assertGreater(float(torch.stack(b["gap"]).abs().max()), 0.05, tokens)
            moved[tokens[0]] = 0
            for got in (a, b):
                self.assertEqual(len(got["rows"]), 3, tokens)
                for i in range(3):
                    first = [x[i] for x in got["leg"]][:got["rows"][i]["handovers"][-1]["taken_tick"] + 1]
                    self.assertEqual(first, sorted(first), tokens)
                    self.assertEqual([h["handover"] for h in got["rows"][i]["handovers"]], ["gate->lane", "lane->centre"])
            for i in range(3):
                r, e = a["rows"][i], b["rows"][i]
                self.assertEqual((r["end_s"], r["success_3p9"], r["success_5p4"]), (e["end_s"], e["success_3p9"], e["success_5p4"]))
                for h, g in zip(r["handovers"], e["handovers"]):
                    moved[tokens[0]] += h["tick"] != g["tick"]
                    self.assertNotIn("est_x", h)
                    gap = b["gap"][g["tick"]][i]
                    self.assertAlmostEqual(g["est_x"] - g["x"], float(gap[0]), places=3)
                    self.assertAlmostEqual(g["est_y"] - g["y"], float(gap[1]), places=3)
        self.assertTrue(all(n > 0 for n in moved.values()), moved)

    def test_estimate_frozen(self):
        """Dropout: the boat passes the first gate while its estimate is held; by the estimate the lock comes when it is back."""
        spans, inner = {}, Lazy(lambda sn: (sn.lead_line(0, "axis"), float(Y._arc_points(sn.lead_line(0, "axis"))[-1])))

        def setup(env):
            inner.env = env
            q = env._conditions.perception
            for i, sc in enumerate(env._journal_scenarios):
                spans[tuple(sc.start_xy)] = (int(q.outage_start[i]), int(q.outage))

        def plan(t, start, sc):
            line, end = inner(sc)
            at, _ = spans[tuple(sc.start_xy)]
            s = min(2.6 * t, end - 1.0) + min(2.0 * max(t - (at + 30) * DT, 0.0), 1.5)      # waits 1 m short, goes in 0.5 s into the hold
            (x, y), h, _ = TY.route_at(line, min(s, end))
            n = max(s - end, 0.0)
            return x + n * math.cos(h), y + n * math.sin(h), h, 0.0, 0.0
        a, b = self.run_both(("perception.dropout=D4",), ticks=1500, plan=plan, setup=setup)
        for i in range(3):
            at, long = spans[tuple(a["sp"].env._journal_scenarios[i].start_xy)]
            true, est = (g["sp"].rows[i]["handovers"] for g in (a, b))
            self.assertEqual((len(true), len(est)), (1, 1))
            self.assertTrue(at + 30 < true[0]["tick"] < at + long, (at, long, true))
            self.assertTrue(at + long <= est[0]["tick"] <= at + long + 1, (at, long, est))

    def test_estimate_locks_once(self):
        """Standing at the line while a noisy estimate jumps over it and back: one lock per gate all the same."""
        inner = Lazy(lambda sn: (sn.lead_line(0, "axis"), float(Y._arc_points(sn.lead_line(0, "axis"))[-1])))

        def plan(t, start, sc):
            line, end = inner(sc)
            (x, y), h, _ = TY.route_at(line, min(2.6 * t, end - 0.05))         # 5 cm short of the handover point
            return x, y, h, 0.0, 0.0
        inner.env = whole(1, [C17.stay])
        a, b = self.run_both(("perception.noise=D4",), ticks=1500, plan=plan)
        jumps = 0
        for i in range(3):
            row, before = b["sp"].rows[i], [x[i] for x in b["locks"]]
            self.assertEqual((before, len(row["handovers"]), row["zone"]), (sorted(before), 1, 1))
            self.assertEqual([x[i] for x in b["leg"]], sorted(x[i] for x in b["leg"]))
            sc, v = b["sp"].env._journal_scenarios[i], b["sp"].hull_np
            pose = b["sp"].env._journal_pose(b["sp"].env.robot.data, b["sp"].env.scene.env_origins)[i].tolist()
            at = row["handovers"][0]["tick"]
            line = scene_of(b["sp"].env, sc).lines[0]
            seen = [bool(np.hypot(*R.hull_at(v, pose[0] + float(g[i][0]), pose[1] + float(g[i][1]), pose[2]).T).max() < line)
                    for g in b["gap"][at + 60:]]
            jumps += sum(p and not q for p, q in zip(seen, seen[1:]))          # the estimate went back out after the lock
        self.assertGreater(jumps, 3)

    def test_switch_refused(self):
        env = whole(1, [C17.stay])
        env.reset()
        for legs, by in ((("fixed2",) * 3, "guess"), (None, "estimate")):
            with self.assertRaises(ValueError):
                P.Splice(env, legs, 6, by)

    def test_refuses_other_envs(self):
        env, _ = TY.make(2, "lane", "handover")
        with self.assertRaises(ValueError):
            P.Splice(env, ("fixed2",) * 3, 6)


class Launcher(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="splice_test_"))
        self.files = {}
        for name in ("gate", "lane", "centre"):
            (self.tmp / name).write_bytes(name.encode())
            self.files[name] = (str(self.tmp / name), L.sha(self.tmp / name))

    def argv(self, mode="splice", seed="11002", signed=None, out="x_NOT_a_policy_certificate.json", **swap):
        f, own = self.files, ["--mode", mode, "--centre-sha256", self.files["centre"][1], "--log", str(self.tmp / "log.jsonl")]
        if mode == "splice":
            for leg in ("gate", "lane"):
                own += ["--" + leg, f[leg][0], "--%s-sha256" % leg, f[leg][1], "--%s-norm" % leg, "fixed2"]
        if signed:
            own += ["--signed", str(signed)]
        if "by" in swap:
            own += ["--handover-by", swap.pop("by")]
        rest = {"--task": "journal:fortress", "--vessel": "blueboat", "--num_envs": "64", "--episodes": "64", "--eval-seed": seed,
                "--a11-obs-clock": "on", "--a11-decision-hz": "10", "--checkpoint": f["centre"][0], "--out": str(self.tmp / out)}
        rest.update(swap.pop("rest", {}))
        return own + ["--"] + [x for k, v in rest.items() for x in (k, v)]

    def refuse(self, why, argv, width=44):
        import a11_eval_launch as launch
        with self.assertRaises(L.Refused) as e:
            L.prepare(argv, launch, lambda p: {"policy": width})
        self.assertIn(why, str(e.exception))

    def test_seeds_and_signature(self):
        import a11_eval_launch as launch
        ok = lambda argv: L.prepare(argv, launch, lambda p: {"policy": 44})  # noqa: E731
        self.assertEqual([x[0] for x in ok(self.argv())[2]], ["gate", "lane", "centre"])
        self.assertIsNone(ok(self.argv("single"))[2])
        for seed in ("21030", "21031", "42", "11003", "31001", "11004"):
            self.refuse("not for this program", self.argv(seed=seed))
        shas = [self.files[k][1] for k in ("gate", "lane", "centre")]
        for seed in (11001, 41041):
            sheet = self.tmp / ("sheet%d.md" % seed)
            self.refuse("is not signed", self.argv(seed=str(seed)))
            self.refuse("is not signed", self.argv(seed=str(seed), signed=sheet))
            for line in (L.sign_line(seed, "splice", shas), "RUN20261299-01 " + L.sign_line(seed, "splice", shas[::-1]),
                         "RUN20261299-01 " + L.sign_line(11001 + 41041 - seed, "splice", shas),
                         "see: RUN20261299-01 " + L.sign_line(seed, "splice", shas)):
                sheet.write_text("text\n%s\n" % line, encoding="utf-8")
                self.refuse("is not signed", self.argv(seed=str(seed), signed=sheet))
            sheet.write_text("text\nRUN20261299-01 %s\n" % L.sign_line(seed, "splice", shas), encoding="utf-8")
            ok(self.argv(seed=str(seed), signed=sheet))
            self.refuse("is not signed", self.argv(seed=str(seed), signed=sheet, by="estimate"))        # signed for the true place
            sheet.write_text("RUN20261299-01 %s\n" % L.sign_line(seed, "splice", shas, "estimate"), encoding="utf-8")
            ok(self.argv(seed=str(seed), signed=sheet, by="estimate"))
            self.refuse("is not signed", self.argv(seed=str(seed), signed=sheet))
        self.assertEqual((ok(self.argv())[0].handover_by, ok(self.argv(by="estimate"))[0].handover_by), ("true", "estimate"))
        self.refuse("needs --mode splice", self.argv("single", by="estimate"))

    def test_refusals(self):
        self.refuse("not the whole-course", self.argv(rest={"--a11-decision-hz": "60"}))
        self.refuse("not the whole-course", self.argv(rest={"--task": "journal:ring"}))
        self.refuse("one episode per env", self.argv(rest={"--episodes": "128"}))
        self.refuse("not 44", self.argv(), width=42)
        self.refuse("must contain", self.argv(out="cert.json"))
        (self.tmp / "lane").write_bytes(b"changed")
        self.refuse("lane checkpoint", self.argv())
        (self.tmp / "lane").write_bytes(b"lane")
        (self.tmp / "log.jsonl").write_text("")
        self.refuse("exists", self.argv())


class Agents(unittest.TestCase):
    """The real skrl PPO agent as the evaluator builds it (agents/skrl_ppo_cfg.yaml), the env = the CPU harness."""

    def agent(self, env, seed):
        import yaml
        gym = REAL_GYM
        torch.manual_seed(seed)
        n = env.num_envs
        wrapped = types.SimpleNamespace(num_envs=n, num_agents=1, device=torch.device("cpu"), state_space=None,
                                        observation_space=gym.spaces.Box(-math.inf, math.inf, (44,)),
                                        action_space=gym.spaces.Box(-math.inf, math.inf, (2,)))
        cfg = yaml.safe_load((Path(__file__).resolve().parent / "agents" / "skrl_ppo_cfg.yaml").read_text(encoding="utf-8"))
        cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0, wandb=False)
        cfg["trainer"]["close_environment_at_exit"] = False
        agent = Runner(wrapped, cfg).agent
        agent.set_running_mode("eval")
        return agent

    def save(self, agent, path, seed):
        """A checkpoint with its own weights and its own normaliser."""
        g = torch.Generator().manual_seed(seed)
        state = {k: v + 0.3 * torch.randn(v.shape, generator=g) if v.is_floating_point() else v
                 for k, v in agent.policy.state_dict().items()}
        norm = {k: v.clone() for k, v in agent._state_preprocessor.state_dict().items()}
        norm["running_mean"] = torch.randn(44, generator=g, dtype=torch.float64)
        norm["running_variance"] = 0.5 + torch.rand(44, generator=g, dtype=torch.float64)
        torch.save({"policy": state, "state_preprocessor": norm}, path)

    def rig(self, mode):
        tmp = Path(tempfile.mkdtemp(prefix="splice_agent_"))
        line = Lazy(course)
        env = whole(3, [along(line, 2.6)] * 3)
        line.env = env
        agent = self.agent(env, 1)
        legs = []
        for k, (name, norm) in enumerate((("gate", "vessel_top"), ("lane", "fixed2"), ("centre", "fixed2"))):
            self.save(agent, tmp / (name + ".pt"), 10 + k)
            legs.append((name, tmp / (name + ".pt"), norm))
        agent.load(str(tmp / "centre.pt"))
        agent.set_running_mode("eval")
        step, h = env.step, types.SimpleNamespace(hold=6, ticks=0)                   # the launcher's DecisionHold, without the hold
        env.step = types.MethodType(lambda me, a: (setattr(me, "ticks", me.ticks + 1), step(a))[1], h)
        driver = L.Driver(legs if mode == "splice" else None, tmp / "log.jsonl", P)
        driver.env = types.SimpleNamespace(unwrapped=env)
        obs = env.reset()[0]["policy"]
        return env, agent, driver, obs, legs, tmp

    def test_each_leg_by_its_own_checkpoint(self):
        """The action of every row and tick = its leg's checkpoint loaded alone into a fresh agent and fed its leg's input."""
        env, agent, driver, obs, legs, tmp = self.rig("splice")
        act = type(agent).act
        alone = []
        for name, path, _ in legs:
            one = self.agent(env, 7)
            one.load(str(path))
            one.set_running_mode("eval")
            alone.append(one)
        before = {k: v.clone() for k, v in agent.policy.state_dict().items()}
        used, done, summary = set(), set(), None
        for k in range(4000):
            with torch.inference_mode():
                out = driver.act(agent, act, obs, (), dict(timestep=0, timesteps=0))[-1]["mean_actions"]
                if k % 6 == 0:
                    x = driver.splice.features(obs)
                    for i in range(3):
                        leg = int(driver.splice.leg[i])
                        used.add(leg)
                        want = act(alone[leg], x[leg], timestep=0, timesteps=0)[-1]["mean_actions"][i]
                        self.assertTrue(torch.equal(out[i], want), (k, i, leg))
                        other = act(alone[(leg + 1) % 3], x[leg], timestep=0, timesteps=0)[-1]["mean_actions"][i]
                        self.assertFalse(torch.equal(out[i], other))
            obs, _, te, tr, _ = env.step(out)
            obs = obs["policy"]
            for i in range(3):
                if bool(te[i] | tr[i]) and i not in done:
                    done.add(i)
                    driver.finished(i, {"env": i, "ep": 0, "success": bool(env.episode_success[i]), "termination_reason": "success",
                                        "tts_s": float(env.time_to_success[i])})
            if len(done) == 3:
                break
        self.assertEqual(used, {0, 1, 2})
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in agent.policy.state_dict().items()))
        summary = json.loads((tmp / "log.jsonl.summary.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["3p9"]["success"], summary["mode"], len(summary["policies"])), (3, "splice", 3))
        self.assertEqual(summary["handover_by"], ["true"])
        self.assertEqual(len((tmp / "log.jsonl").read_text(encoding="utf-8").splitlines()), 3)

    def test_single_is_the_evaluator(self):
        """single: the act() the evaluator calls returns the untouched agent's own objects; the env sees the same actions."""
        env, agent, driver, obs, legs, _ = self.rig("single")
        act = type(agent).act
        calls = []

        def original(me, states, *a, **k):
            calls.append((me is agent, states is obs, k))
            calls.append(act(me, states, *a, **k))
            return calls[-1]
        for k in range(30):
            keep = obs.clone()
            with torch.inference_mode():
                torch.manual_seed(k)
                want = act(agent, obs, timestep=0, timesteps=0)
                torch.manual_seed(k)
                got = driver.act(agent, original, obs, (), dict(timestep=0, timesteps=0))
            self.assertIs(got, calls[-1])
            self.assertEqual(calls[-2], (True, True, dict(timestep=0, timesteps=0)))
            self.assertTrue(torch.equal(got[0], want[0]) and torch.equal(got[-1]["mean_actions"], want[-1]["mean_actions"]))
            self.assertTrue(torch.equal(obs, keep))
            obs = env.step(got[-1]["mean_actions"])[0]["policy"]
        self.assertIsNone(driver.policies)

    def test_hooks(self):
        """install(): the two hooks sit on the classes the evaluator uses; the verdict object passes through unchanged."""
        class Agent:
            def act(self, states, timestep, timesteps):
                return states, timestep, timesteps

        class Cert:
            def finish_episode(self, env, record):
                return dict(record, env=env)
        gym = types.SimpleNamespace(make=lambda *a, **k: ("env", a, k))
        seen = []
        driver = types.SimpleNamespace(env=None, act=lambda me, f, x, a, k: f(me, x, *a, **k),
                                       finished=lambda row, result: seen.append((row, result)))
        L.install(driver, gym, Agent, Cert)
        self.assertEqual(gym.make("T", cfg=1), ("env", ("T",), {"cfg": 1}))
        self.assertEqual(driver.env, ("env", ("T",), {"cfg": 1}))
        self.assertEqual(Agent().act(5, timestep=0, timesteps=1), (5, 0, 1))
        got = Cert().finish_episode(2, {"a": 1})
        self.assertEqual(got, {"a": 1, "env": 2})
        self.assertIs(seen[0][1], got)


if __name__ == "__main__":
    unittest.main(verbosity=2)