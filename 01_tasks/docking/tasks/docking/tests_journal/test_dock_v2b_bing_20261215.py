"""Dock reward v2b (史进 12-15 via 总管): CPU tests of
  * the docking success score copying the REACH rule (dock_r1_params s_curve=reach, s_direct 65 / s_std 60 / s_ext 50
    at T_direct + dwell / T_std / T_ext, linear; past T_ext = failure), hand-computed values;
  * kext_table bing: the 丙 table (2397dd92) for the training episode end, the verdict, the score AND the clock
    observation; the evaluation (scripts/a11_eval_policy_io v8, --a11-kext-table bing) builds the same clock, and
    cert_v3 judges a bing-stamped certificate on the same table. Training and exam see the identical observation.
Scripted episodes on the harness of test_dock_r1_20261203.py / test_dock_r4_20261205.py (stubbed Isaac Lab; scripted
motion = plumbing, not physics).
Run: python -B tasks/docking/tests_journal/test_dock_v2b_bing_20261215.py   (CPU, 1 thread)
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import test_dock_r4_20261205 as R4  # noqa: E402  (installs the stubs)
import torch  # noqa: E402

T = R4.T
R1, AD, A = T.R1, T.AD, T.A
REF = A.referee
BING_SHA = "2397dd92547b63967a5e48c91682e87351aee39e6ff08e742bb437e34ae99a5a"
# the v2b training params: 43V2's (train_env_D02-DK-BB-43V2_DRAFT.json line 63) with the reach success curve
P43 = {"crash": -5.0, "gate": "r2", "c_from": "mouth", "circle_excl_s": 1.0, "e_yaw": "rate", "e_rate_tol": 0.05,
       "e_rate_hi": 0.5, "h_weight": 20.0, "h_keep": "success", "s_std": 40.0, "s_ext": 15.0, "e_mode": "brake",
       "e_brake_w": 10.0, "e_stop_w": 8.0, "e_depth_pow": 1.5, "e_stop_full": "zero", "e_vallow": "r6",
       "e_stop_out": 1.0, "e_stop_band": 0.5, "e_stop_radial": "on"}
V2 = dict(P43, crash=-25.0, a_funnel="on", crash_take_b="on", gate_soft_m=1.47, e_stop_ctr=0.5)
V2B = dict(V2, s_curve="reach", s_direct=65.0, s_std=60.0, s_ext=50.0, timeout=-10.0)   # + 史进 12-15: timeout -10
OBS = {"obs_clock": "on", "obs_dock_motion": "on", "obs_speed_norm": "vessel_top", "referee_version": "vnext"}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name + "_v2b", str(ROOT / "scripts" / (name + ".py")))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def policy(obs):
    return obs["policy"] if isinstance(obs, dict) else obs


# hand-computed line set: t_d 6.4 s, dwell 5 -> T_direct + dwell 11.4, T_std 5 + 1.5 x 6.4 = 14.6,
# 丙 calm T_ext 5 + 2.0 x 6.4 = 17.8
LINES = {"standard_time_s": 14.6, "k_standard": 1.5, "extreme_time_s": 17.8}


class Curve(unittest.TestCase):
    def test_hand_values(self):
        f = lambda t: R1.arrival_reach(t, R1.direct_time_s(LINES), 14.6, 17.8, 65.0, 60.0, 50.0)  # noqa: E731
        self.assertAlmostEqual(R1.direct_time_s(LINES), 11.4, places=12)
        self.assertEqual(f(9.0), 65.0)                  # faster than straight-line driving: still 65
        self.assertEqual(f(11.4), 65.0)                 # t = t_d + dwell
        self.assertAlmostEqual(f(13.0), 62.5, places=12)  # midpoint 11.4 .. 14.6: 65 - 5 x 1.6 / 3.2
        self.assertAlmostEqual(f(14.6), 60.0, places=12)  # on-time line 1.5 t_d + dwell
        self.assertAlmostEqual(f(16.2), 55.0, places=12)  # midpoint 14.6 .. 17.8: 60 - 10 x 1.6 / 3.2
        self.assertAlmostEqual(f(17.8), 50.0, places=12)  # 丙 limit k_ext x t_d + dwell
        self.assertAlmostEqual(f(12.2), 65.0 - 5.0 * 0.8 / 3.2, places=12)   # 63.75
        self.assertAlmostEqual(f(17.0), 60.0 - 10.0 * 2.4 / 3.2, places=12)  # 52.5

    def test_terminal_value(self):
        r1 = types.SimpleNamespace(p=R1.check_params(V2B))
        tv = lambda tier, t: R1.DockR1.terminal_value(r1, tier, t, LINES)  # noqa: E731
        self.assertEqual(tv("on_time", 11.4), 65.0)
        self.assertAlmostEqual(tv("on_time", 14.6), 60.0, places=12)
        self.assertAlmostEqual(tv("late", 17.8), 50.0, places=12)
        self.assertAlmostEqual(tv("late", 16.2), 55.0, places=12)
        # just past the limit the referee says failure: the tier is not on_time / late, no success score
        v = REF.judge(task="docking", vessel="blueboat", route_length_m=6.4 * REF.U_TOP_MPS["blueboat"], k_std=1.5,
                      k_ext=2.0, frozen_deadline_s=None, success=True, time_to_success_s=17.8 + 1.0 / 60.0)
        self.assertFalse(v["success_vnext"])
        self.assertAlmostEqual(v["extreme_time_s"], 17.8, places=9)
        tier = A.terminal_tier(0, v, 0.0, 99.0, circling=False)
        self.assertEqual(tier, "safe_failure")
        self.assertEqual(tv(tier, 17.8 + 1.0 / 60.0), -10.0)             # past the limit = a timeout: -10
        self.assertEqual(tv("abnormal_timeout", None), -10.0)
        self.assertEqual(R1.DockR1.terminal_value(types.SimpleNamespace(p=R1.check_params(V2)), "safe_failure",
                                                  None, LINES), 0.0)            # default timeout 0: as before
        self.assertEqual(tv("dangerous", 12.0), -25.0)
        # s_curve line (default) = the old score bit for bit
        old = types.SimpleNamespace(p=R1.check_params(V2))
        for t in (10.0, 14.6, 15.0, 17.0):
            self.assertEqual(R1.DockR1.terminal_value(old, "late", t, LINES),
                             R1.success_score(t, 14.6, 17.8, 40.0, 15.0, -1.0, on_time=False))

    def test_params(self):
        p = R1.check_params(None)
        self.assertEqual((p["s_curve"], p["s_direct"]), ("line", 65.0))
        self.assertEqual(R1.check_params(V2B)["s_curve"], "reach")
        self.assertEqual(R1.DOCK_DWELL_S, REF.DWELL_S["docking"])
        for bad in (dict(V2B, s_direct=55.0), dict(V2B, s_late0=40.0), dict(V2, s_direct=70.0),
                    dict(V2B, s_curve="smooth"), dict(V2B, timeout=5.0), dict(V2B, timeout=-30.0)):
            with self.assertRaises(R1.R1Error):
                R1.check_params(bad)


class BingTable(unittest.TestCase):
    def test_table(self):
        t = A.load_train_table("bing")
        self.assertEqual(t["_sha256"], BING_SHA)
        self.assertEqual(A.KEXT_BING_TABLE_SHA256, BING_SHA)
        self.assertEqual(t["k_extreme"]["calm"]["0"], 2.0)
        self.assertEqual(t["k_extreme"]["current"]["4"], 3.0)
        self.assertEqual(t["k_standard"], 1.5)
        self.assertEqual(A.SWITCHES["kext_table"][:3], ("v1", "v2", "bing"))   # 12-21 added wamv
        self.assertEqual(A.DEFAULTS["kext_table"], "v1")
        sw = dict(A.DEFAULTS, kext_table="bing")
        self.assertFalse(any("kext_table" in p for p in A.combination_problems(sw)))    # the evaluation's case
        sw = dict(A.DEFAULTS, kext_table="v2")
        self.assertTrue(any("kext_table" in p for p in A.combination_problems(sw)))     # v2 unchanged
        io = load_script("a11_eval_policy_io")
        self.assertEqual(io.KEXT_TABLE_SHA256_EVAL["bing"], BING_SHA)
        self.assertEqual(io.KEXT_TABLE_SHA256_EVAL["v1"], REF.KEXT_TABLE_SHA256)

    def test_trainer_cli_values(self):
        tr = load_script("ppo_vnext_a11")
        self.assertEqual(tr.STAGE3_VALUES["kext_table"], A.SWITCHES["kext_table"])


def make(attrs, plans=None, n=8):
    env = T.env_with(attrs, n if plans is None else len(plans))
    if plans is not None:
        T.H.Script(env, plans, T.TD.info)
        R4.with_yaw_rate(env)
    obs, _ = env.reset()
    return env, policy(obs).clone()


class BingEnv(unittest.TestCase):
    """Training env (tiers5 + reward) vs evaluation env (configure_cfg of the eval module, no reward switch)."""

    def train_attrs(self, table):
        return dict(T.R1_ATTRS, dock_r1_params=V2B, rw_terminal_dangerous=25.0, kext_table=table, **OBS)

    def eval_attrs(self, table):
        io_mod = load_script("a11_eval_policy_io")
        io = io_mod.policy_io("on", 10, "vessel_top", "fixed", 1, "off", task="journal:docking",
                              obs_dock_motion="on", kext_table=table)
        cfg = types.SimpleNamespace()
        io_mod.configure_cfg(cfg, io)
        stamp = getattr(cfg, io_mod.STAMP_FIELD)
        attrs = {k: v for k, v in vars(cfg).items() if k != io_mod.STAMP_FIELD}
        attrs["referee_version"] = "vnext"
        return attrs, stamp, io

    def test_lines_deadline_clock(self):
        env, _ = make(self.train_attrs("bing"))
        a = env._a11
        self.assertEqual(a.table["_sha256"], BING_SHA)
        self.assertIsNone(a.obs_table)
        for s, e, d in zip(a.standard.tolist(), a.extreme.tolist(), a.deadline.tolist()):
            t_d = (s - 5.0) / 1.5
            self.assertAlmostEqual(e, 5.0 + 2.0 * t_d, places=6)          # calm 丙 2.0
            self.assertAlmostEqual(d, A.extreme_deadline(e, 1e9, a.control_dt, uncapped=True), places=9)
        # the clock the policy sees is on 丙
        t = env.episode_length_buf.to(torch.float64) * a.control_dt
        want = A.clock_features(torch, t, a.standard, a.extreme).to(torch.float32)
        self.assertTrue(torch.equal(a.clock_obs(), want))

    def test_train_and_exam_identical_observation(self):
        plans = [T.plan_arrive(lambda inf, f=f: f * (inf["lines"]["standard_time_s"] - 5.0)) for f in (0.7, 1.0, 1.3)]
        plans += [T.H.plan_stay()]
        etr, otr = make(self.train_attrs("bing"), plans)
        attrs, stamp, io = self.eval_attrs("bing")
        self.assertEqual(attrs["kext_table"], "bing")
        self.assertEqual(stamp["kext_table"], "bing")
        eev, oev = make(attrs, plans)
        ev1, o1 = make(self.eval_attrs("v1")[0], plans)
        self.assertEqual(eev._a11.table["_sha256"], BING_SHA)
        self.assertTrue(torch.equal(otr, oev))                     # the saved reset observation
        differs = 0
        for k in range(int(9.0 * 60)):                             # 9 s: before any training limit (>= 13 s here)
            a = torch.zeros(len(plans), 2)
            x1, x2, x3 = (policy(e.step(a)[0]) for e in (etr, eev, ev1))
            self.assertTrue(torch.equal(x1, x2), k)
            differs += int(not torch.equal(x2, x3))
        self.assertGreater(differs, 0)                             # v1's clock is another observation
        print("\n  train vs exam (bing): %d ticks identical; v1 exam differs on %d ticks" % (9 * 60, differs))

    def test_limit_tick(self):
        """A boat that never arrives: the training episode ends exactly at the first tick >= the 丙 T_ext; one tick
        before it is still running with the clock's second number > 0."""
        env, _ = make(self.train_attrs("bing"), [T.H.plan_stay()])
        a = env._a11
        dl = float(a.deadline[0])
        ext0 = float(a.extreme[0])
        self.assertAlmostEqual(dl, A.extreme_deadline(ext0, 1e9, a.control_dt, uncapped=True), places=9)
        n_end = int(round(dl / a.control_dt))
        ended = None
        for k in range(1, n_end + 5):
            before = a.clock_obs()[0].clone()
            _, _, te, tr, _ = env.step(torch.zeros(1, 2))
            if bool((te | tr).reshape(-1)[0]):
                ended = k
                break
            last_clock = before
        self.assertEqual(ended, n_end)
        self.assertGreater(float(last_clock[1]), 0.0)
        self.assertNotIn(a.last_outcome[0]["tier"], ("on_time", "late"))
        print("\n  丙 T_ext %.3f s, deadline %.3f s, episode ended at tick %d (%.3f s); tick before: clock %.4f"
              % (ext0, dl, ended, ended * a.control_dt, float(last_clock[1])))

    def test_success_scores_on_episodes(self):
        fr = (0.55, 0.8, 1.0, 1.15, 1.3, 1.4, 1.6, 1.9)             # arrival at fr x (T_std - dwell), + the 5 s dwell
        plans = [T.plan_arrive(lambda inf, f=f: f * (inf["lines"]["standard_time_s"] - 5.0)) for f in fr]
        env, _ = make(self.train_attrs("bing"), plans)
        a = env._a11
        first = [None] * len(plans)
        for _ in range(int(40 / a.control_dt)):
            _, _, te, tr, _ = env.step(torch.zeros(len(plans), 2))
            for i in (te | tr).reshape(-1).nonzero().flatten().tolist():
                if first[i] is None:
                    first[i] = dict(a.last_outcome[i] or {})
            if all(x is not None for x in first):
                break
        seen = {"success": 0, "past": 0}
        for i, o in enumerate(first):
            tts = o.get("time_to_success_s")
            if o["tier"] in ("on_time", "late"):
                direct = 5.0 + (o["standard_time_s"] - 5.0) / 1.5           # t_d + dwell
                want = R1.arrival_reach(float(tts), direct, o["standard_time_s"], o["extreme_time_s"])
                self.assertAlmostEqual(o["value"], want, places=9, msg=i)
                self.assertLessEqual(float(tts), o["extreme_time_s"] + 1e-9)
                seen["success"] += 1
            else:
                self.assertEqual(o["value"], -10.0 if o["tier"] != "dangerous" else -25.0, i)
                seen["past"] += 1
        self.assertGreater(seen["success"], 3)
        self.assertGreater(seen["past"], 0)
        print("\n  tiers %s values %s" % ([o["tier"] for o in first], [round(o["value"], 2) for o in first]))


class StartMix(unittest.TestCase):
    """史进 12-15 final: starts = formal 70 % + near door (outside the mouth, 0-2 m/s) 30 %, no inside-the-mouth."""

    def test_kind_shares(self):
        k = [AD.start_mix_kind(u, "f70n30") for u in (0.0, 0.1, 0.299, 0.3, 0.5, 0.999)]
        self.assertEqual(k, [AD.KIND_NEAR] * 3 + [AD.KIND_FULL] * 3)
        g = torch.Generator().manual_seed(7)
        u = torch.rand(200000, generator=g, dtype=torch.float64).tolist()
        near = sum(AD.start_mix_kind(x, "f70n30") == AD.KIND_NEAR for x in u) / len(u)
        self.assertAlmostEqual(near, 0.3, delta=0.005)
        self.assertEqual((AD.NEAR_SPEED_MPS, AD.NEAR_OUT_REF_M), ((0.0, 2.0), (1.0, 3.0)))   # the existing near kind
        self.assertEqual(AD.start_mix_kind(0.25, "near20"), AD.KIND_FULL)                  # near20 unchanged
        self.assertEqual(AD.start_mix_kind(0.15, "f60n10i30"), AD.KIND_GATE_IN)            # v2 unchanged


class AutoStopCounter(unittest.TestCase):
    """GPT dockv2 pre-rental check 1: the A11-START-OUTCOMES 'success' count the auto-stop reads = the referee's
    on_time / late under the 丙 table (a success event judged past the limit counts as 'other')."""

    def test_book_counts_referee_success(self):
        import test_dock_v2_20261213 as V2T
        attrs = dict(V2T.FORMAL, dock_r1_params=V2B, kext_table="bing", obs_clock="on")
        n = 24
        fr = (0.6, 1.0, 1.3, 1.45, 1.55, 1.7, 2.2, 3.0)            # arrival fr x t_d: some past the 丙 limit (2.0)
        env = V2T.start_mix_env("f70n30", attrs, n)
        T.H.Script(env, [T.plan_arrive(lambda inf, f=fr[i % len(fr)]: f * (inf["lines"]["standard_time_s"] - 5.0) / 1.5)
                         for i in range(n)], T.TD.info)
        R4.with_yaw_rate(env)
        env.reset()
        a = env._a11
        self.assertEqual(a.kext_table, "bing")
        self.assertEqual(set(a.start_code_book), {"formal", "near_door"})
        self.assertEqual(a.start_mix_mode, "f70n30")
        for i in range(n):
            self.assertIn(a.row_kind[i], (AD.KIND_NEAR, AD.KIND_FULL), i)
            self.assertFalse(bool(env._jd_oracle.entered[i]), i)        # no inside-the-mouth start
        self.assertEqual(a.inside_positions(list(range(n))), [])
        tiers = {"success": 0, "n": 0}
        for _ in range(int(45 / a.control_dt)):
            _, _, te, tr, _ = env.step(torch.zeros(n, 2))
            for i in (te | tr).reshape(-1).nonzero().flatten().tolist():
                o = a.last_outcome[i]
                self.assertFalse(a.validating)
                if o and o.get("start_kind") and o["start_kind"] not in ("near_door_mix", "inside_gate_mix"):
                    tiers["n"] += 1
                    tiers["success"] += o["tier"] in ("on_time", "late")
        book = a.start_code_book["formal"]
        ends = sum(book[k] for k in ("success", "collision", "timeout", "other"))
        self.assertEqual(ends, tiers["n"])
        self.assertEqual(book["success"], tiers["success"])
        self.assertGreater(tiers["n"], 5)
        print("\n  formal book %s; referee on_time/late %d of %d" % (book, tiers["success"], tiers["n"]))

    def test_code1_past_limit_counts_other(self):
        """GPT v2b review (suggestion, 总管 approved): an episode the env ends with code 1 (success event) whose referee
        tier is past the 丙 limit (one tick late: safe_failure) adds 1 to 'other' and nothing else; the same episode
        judged 'late' adds 1 to 'success' only."""
        import test_dock_v2_20261213 as V2T
        attrs = dict(V2T.FORMAL, dock_r1_params=V2B, kext_table="bing", obs_clock="on")
        env = V2T.start_mix_env("f70n30", attrs, 4)
        env.reset()
        a = env._a11
        row = [i for i in range(4) if a.row_kind[i] == AD.KIND_FULL][0]
        base = type(a).__mro__[1]
        ext = float(a.extreme[row])
        one_tick_late = ext + float(a.control_dt)
        cases = (("safe_failure", one_tick_late, "other"), ("late", ext, "success"))
        old_settle = base.settle
        try:
            for tier, tts, want in cases:
                outcome = {"code": 1, "tier": tier, "time_to_success_s": tts}
                base.settle = lambda self, rows, o=outcome: self.last_outcome.__setitem__(row, dict(o))
                before = dict(a.start_code_book["formal"])
                near_before = dict(a.start_code_book["near_door"])
                a.settle([row])
                after = a.start_code_book["formal"]
                delta = {k: after[k] - before.get(k, 0) for k in after}
                self.assertEqual(delta, {k: int(k == want) for k in after}, (tier, delta))
                self.assertEqual(a.start_code_book["near_door"], near_before)
        finally:
            base.settle = old_settle
        print("\n  code 1 one tick past the 丙 limit (%.4f s > %.4f s): only 'other' +1" % (one_tick_late, ext))


class EvalIO(unittest.TestCase):
    def setUp(self):
        self.M = load_script("a11_eval_policy_io")

    def test_policy_io(self):
        M = self.M
        io = M.policy_io("on", 10, "vessel_top", "fixed", 1, "off", task="journal:docking", obs_dock_motion="on",
                         kext_table="bing")
        self.assertEqual(io["kext_table"], "bing")
        self.assertEqual(M.stamp(io)["kext_table"], "bing")
        io1 = M.policy_io("on", 10, "vessel_top", "fixed", 1, "off", task="journal:docking", obs_dock_motion="on")
        self.assertNotIn("kext_table", M.stamp(io1))                 # old stamps unchanged
        for kw in (dict(kext_table="v2"), dict(kext_table="bing", obs_clock="off")):
            args = dict(obs_clock="on", decision_hz=10, task="journal:docking")
            args.update(kw)
            with self.assertRaises(M.A11EvalError):
                M.policy_io(**args)
        with self.assertRaises(M.A11EvalError):
            M.policy_io("on", 10, task="journal:reach", kext_table="bing")
        blk = {"switches": dict(A.DEFAULTS, obs_clock="on", decision_hz=10, kext_table="bing"), "task": "docking"}
        self.assertEqual(M.policy_io_of_plan(blk)["kext_table"], "bing")
        blk["switches"]["kext_table"] = "v2"
        self.assertEqual(M.policy_io_of_plan(blk)["kext_table"], "v1")
        run = {"io": dict(io), "checkpoint_sha256s": None, "run_dir": "x"}
        self.assertTrue(any("kext_table" in p for p in M.run_problems(io1, run)))
        self.assertFalse(M.run_problems(io, run))
        cfg = types.SimpleNamespace(kext_table="v2")
        with self.assertRaises(M.A11EvalError):
            M.configure_cfg(cfg, io)

    def test_cert_table(self):
        C = load_script("cert_v3")
        h1 = {"resolved_config": {"a11_eval_policy_io": {"obs_clock": "on"}}}
        hb = {"resolved_config": {"a11_eval_policy_io": {"obs_clock": "on", "kext_table": "bing"}}}
        self.assertEqual(C.referee_kext_name({}), "v1")
        self.assertEqual(C.referee_kext_name(h1), "v1")
        self.assertEqual(C.referee_kext_name(hb), "bing")
        self.assertEqual(C.referee_vnext_table(h1)["_sha256"], REF.KEXT_TABLE_SHA256)
        self.assertEqual(C.referee_vnext_table(hb)["_sha256"], BING_SHA)
        with self.assertRaises(ValueError):
            C.referee_kext_name({"resolved_config": {"a11_eval_policy_io": {"kext_table": "v2"}}})


if __name__ == "__main__":
    unittest.main(verbosity=2)
