"""Task card T20261201-20 (D20261202-02 = docking 42q6; D20261201-04 / -06 / -10): CPU tests.

  1. the three tables (shared switch table, trainer CLI, evaluation refusal) and the combination refusals of the four
     new docking switches (dock_curriculum inside5, dock_promote_count, dock_promote_by, rw_dock_bowl);
  2. the 42q4 / 42q5 success-count gap, reproduced on the REAL DockingEnv (stubbed Isaac Lab, scripted motion): a
     docking whose hold completes AFTER the extreme time T_ext but at the episode deadline (the first control tick at or
     after T_ext) is a sim success (journal_episode_results) and a referee failure (safe_failure); the old count
     (journal) promotes on it, dock_promote_count referee does not;
  3. the ~5 m start (inside5): pose, bow toward the reference route, clearance to the berth walls, the five-stage mix;
  4. the validation arena (dock_promote_by validation): enter / exit (seed 11003, D7 / appearing at D0, the stage's own
     kind on every row, books untouched, ordinals keep counting) and one ValidationGate pause end to end, then a
     promotion through two passing validations (thresholds shrunk in the test only);
  5. rw_dock_bowl: the ledger numbers (R/RESULT_dock_bowl_ledger_20261201.md a-d), Phi = 15 p_path + 5 f w(d) tick by
     tick against the hold-only potential, the f-reset jump <= 5 w(d), the settlement bonus, tiers ordered, the record;
  6. the diagnostic starts mid5 / half / full (USVBENCH_DOCK_DIAG_START);
  7. defaults: every new switch at its default leaves the env, the draws and the rewards bit for bit as before.

Run: python -B tasks/docking/tests_journal/test_dock_t20_20261202.py   (CPU, 1 thread)
"""
from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
DOCK = HERE.parent
ROOT = DOCK.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DOCK))
sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: E402

torch.set_num_threads(1)
import test_journal_docking_env as D  # noqa: E402,F401  (installs the Isaac Lab stubs)
import a11_family_test_support as H  # noqa: E402
import a11_eval_family_support as E  # noqa: E402
import test_a11_docking as TD  # noqa: E402

A = importlib.import_module("tasks._shared.ppo_vnext_a11")
TM = importlib.import_module("tasks._shared.ppo_vnext_a11_terms")
AD = importlib.import_module("tasks.docking.a11_docking")
DG = importlib.import_module("tasks.docking.dock_diag_start")
DP = importlib.import_module("tasks.docking.journal_d7_pool")
M = E.M
A11T = H.A11T
TASK = "journal:docking"
DT = H.CONTROL_DT
HOLD_S = 5.0
NEW = {"dock_promote_count": ("journal", "referee"), "dock_promote_by": ("training", "validation"),
       "rw_dock_bowl": ("off", "on"), "dock_circle_rule": ("old", "record_1p5L")}
VAL_ATTRS = {"rw_terminal": "tiers5", "dock_curriculum": "inside5", "dock_promote_on": "success",
             "dock_promote_count": "referee", "dock_promote_by": "validation"}
VAL_ARGS = ["--a11-dock-curriculum", "inside5", "--a11-dock-promote-on", "success", "--a11-dock-promote-count",
            "referee", "--a11-dock-promote-by", "validation"]
HOLD_ATTRS = {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", "rw_dock_hold": "on",
              "a11_progress_gamma_tick": 0.9999}


def env_with(attrs, n):
    return TD.make_env(dict(attrs), n)


def berth_local(env, i, xy, yaw=None):
    b = env._jd_scenarios[i].berth
    h = float(env._jd_heading[i])
    dx, dy = float(xy[0]) - b["center_xy"][0], float(xy[1]) - b["center_xy"][1]
    out = (math.cos(h) * dx + math.sin(h) * dy, -math.sin(h) * dx + math.cos(h) * dy)
    if yaw is None:
        return out
    return out + (math.remainder(float(yaw) - h, 2.0 * math.pi),)


def spawn(env):
    pose = env.robot.data.root_link_pose_w.to(torch.float64)
    xy = pose[:, :2] - env.scene.env_origins[:, :2].to(torch.float64)
    w, z = pose[:, 3], pose[:, 6]
    return xy, torch.atan2(2.0 * w * z, 1.0 - 2.0 * z * z)


def plan_arrive(arrival_fn):
    """Along the formal route (start -> run-up -> mouth -> centre), arriving at the centre at arrival_fn(info) seconds
    and stopping there on the berth heading (the 5 s dwell then settles the success)."""
    return H.plan_path(lambda inf: inf["route"], lambda inf, length: length / arrival_fn(inf))


def plan_wait_then_arrive(arrival_fn, wait_m=3.5, run_speed=1.5, last_s=2.0):
    """Along the formal route at ``run_speed`` to a point ``wait_m`` before the centre (outside the success circle), wait
    there, then cover the last ``wait_m`` in ``last_s`` seconds, arriving at arrival_fn(info) and stopping on the berth
    heading (a long slow approach would meet the fixture's D7 intruder)."""
    def f(t, info):
        if "path" not in info:
            info["path"] = info["route"]
            info["path_len"] = H.polyline_length(info["path"])
            info["t_arr"] = arrival_fn(info)
        stop = info["path_len"] - wait_m
        t1 = stop / run_speed
        t2 = info["t_arr"] - last_s
        if t <= t1:
            return H.polyline_motion(info["path"], run_speed, t)
        if t <= t2:
            x, y, yaw, _, _ = H.polyline_motion(info["path"], 1.0, stop)
            return x, y, yaw, 0.0, 0.0
        d = min(info["path_len"], stop + wait_m * (t - t2) / last_s)
        x, y, yaw, _, _ = H.polyline_motion(info["path"], 1.0, d)
        v = wait_m / last_s if d < info["path_len"] else 0.0
        return x, y, yaw, v * math.cos(yaw), v * math.sin(yaw)
    return f


def plan_to_centre(seconds):
    """From the ACTUAL spawn straight to the berth centre in ``seconds``, then stopped (any start kind)."""
    return H.plan_path(lambda inf: [inf["start"], tuple(inf["berth"]["center_xy"])],
                       lambda inf, length: max(length, 1e-6) / seconds)


def plan_dock_then_out(arrive_s, out_after_s, side_m):
    """Dock along the formal route by ``arrive_s``, stay ``out_after_s``, then back ``side_m`` along the berth axis
    toward the mouth (out of the success circle, clear of the walls: the hold resets) and stay there."""
    base = plan_arrive(lambda inf: arrive_s)

    def f(t, info):
        x, y, yaw, vx, vy = base(t, info)
        t0 = arrive_s + out_after_s
        if t >= t0:                                # reverse at 1 m/s (the speed breaks the hold at once)
            back = min(side_m, 1.0 * (t - t0))
            v = 1.0 if back < side_m else 0.0
            return x - math.cos(yaw) * back, y - math.sin(yaw) * back, yaw, -v * math.cos(yaw), -v * math.sin(yaw)
        return x, y, yaw, vx, vy
    return f


def first_episodes(env, max_ticks=6000, on_done=None):
    """Steps until every row ended its first episode; returns per row (journal result, settled outcome)."""
    n = int(env.num_envs)
    out = [None] * n
    for _ in range(max_ticks):
        _, _, te, tr, _ = env.step(torch.zeros(n, 2))
        done = (te | tr).reshape(-1)
        for i in range(n):
            if out[i] is None and bool(done[i]):
                res = dict(env.journal_episode_results[i])
                last = env._a11.last_outcome[i] if env._a11 is not None else None
                out[i] = (res, None if last is None else dict(last))
                if on_done is not None:
                    on_done(i)
        if all(o is not None for o in out):
            break
    return out


# ====================================================================== 1. tables
class Tables(unittest.TestCase):
    def test_three_tables(self):
        for name, values in NEW.items():
            self.assertEqual(A.SWITCHES[name], values)
            self.assertEqual(A.DEFAULTS[name], values[0])
            self.assertIn(name, A.CARRIES["docking"])
            self.assertEqual(A.FAMILY_ONLY[name], ("docking",))
            self.assertNotIn(name, A.OBS_SWITCHES)
            self.assertEqual(M.TRAINING_ONLY_SWITCHES[name], values[0])
            self.assertEqual(A11T.STAGE3_VALUES[name], values)
            self.assertEqual(A11T.CLI[name], "--a11-" + name.replace("_", "-"))
        self.assertEqual(A.SWITCHES["dock_curriculum"], ("off", "on", "inside", "inside5", "formal"))   # + formal: T20261203-02
        self.assertEqual(A11T.STAGE3_VALUES["dock_curriculum"], A.SWITCHES["dock_curriculum"])
        self.assertEqual(A.A11_VERSION, "a11-vnext-stage3-v16")   # v16: T20261203-02
        self.assertEqual(A11T.A11_TRAINER_VERSION, "a11-trainer-stage3-v11")

    def test_refusals_with_reasons(self):
        cases = [
            (["--a11-dock-promote-count", "referee"], "dock_promote_count=referee only together with dock_curriculum"),
            (["--a11-dock-promote-by", "validation", "--a11-dock-promote-count", "referee"],
             "dock_promote_by=validation only together with dock_curriculum"),
            (["--a11-dock-curriculum", "inside5", "--a11-dock-promote-by", "validation"],
             "dock_promote_by=validation only together with dock_promote_count=referee"),
            (["--a11-rw-dock-bowl", "on"], "rw_dock_bowl on only together with rw_dock_hold on"),
            # T-20 review: the validation arena counts on time or late (no silent on-time default)
            (["--a11-dock-curriculum", "inside5", "--a11-dock-promote-count", "referee", "--a11-dock-promote-by",
              "validation"], "dock_promote_by=validation only together with dock_promote_on=success"),
            # T-20 review: one validation episode per row, the rule is out of exactly 64
            (VAL_ARGS + ["--num-envs", "32"], "the validation arena needs --num-envs 64"),
        ]
        for extra, reason in cases:
            with self.assertRaises(H.T.TrainingRefusal, msg=str(extra)) as ctx:
                H.preflight(TASK, "blueboat", TD.FULL + extra)
            self.assertIn(reason, str(ctx.exception))
        # without tiers5 (the referee tiers)
        with self.assertRaises(H.T.TrainingRefusal) as ctx:
            H.preflight(TASK, "blueboat", H.NEW_TERMS + ["--a11-dock-curriculum", "inside", "--a11-dock-promote-count",
                                                          "referee"])
        self.assertIn("only together with rw_terminal tiers5 (it counts the referee tiers)", str(ctx.exception))
        # never on another task
        with self.assertRaises(H.T.TrainingRefusal):
            H.preflight("journal:station_keeping", "blueboat", ["--a11-dock-promote-count", "referee"])
        # the env refuses the same (cfg attributes set by hand)
        for attrs, words in (({"rw_terminal": "tiers5", "dock_promote_count": "referee"}, "dock_promote_count"),
                             (dict(VAL_ATTRS, dock_promote_count="journal"), "dock_promote_count"),
                             (dict(VAL_ATTRS, dock_promote_on="on_time"), "dock_promote_on"),
                             ({"rw_terminal": "tiers5", "rw_progress_amp": "vnext", "rw_dock_bowl": "on"},
                              "rw_dock_hold")):
            with self.assertRaises(A.A11Error, msg=str(attrs)) as ctx:
                env_with(attrs, 2)
            self.assertIn(words, str(ctx.exception))
        # the evaluation refuses every new training-only value, naming the field and the value
        for name, values in NEW.items():
            cfg = TD.make_cfg(2)
            setattr(cfg, name, values[1])
            with self.assertRaises(M.A11EvalError, msg=name) as ctx:
                M.configure_cfg(cfg, M.policy_io("on", 10, task=TASK))
            self.assertIn("an evaluation never runs A11 %s=%r" % (name, values[1]), str(ctx.exception))
        cfg = TD.make_cfg(2)
        cfg.dock_curriculum = "inside5"
        with self.assertRaises(M.A11EvalError) as ctx:
            M.configure_cfg(cfg, M.policy_io("on", 10, task=TASK))
        self.assertIn("dock_curriculum", str(ctx.exception))
        self.assertIn("inside5", str(ctx.exception))

    def test_plan_block_and_configure(self):
        blk = H.preflight(TASK, "blueboat", TD.FULL + VAL_ARGS)["a11"]
        curr = blk[A11T.CURRICULUM_FIELD]
        self.assertEqual((curr["family"], curr["mix"], curr["time_factor"], curr["promote_on"]),
                         ("docking", None, 1.5, "success"))                # supplement 2: 1.5 x full T_std
        self.assertEqual((curr["validation_seed"], curr["validation_episodes"], curr["promote_min"],
                          curr["promote_streak"], curr["screen_min"], curr["early_stop"]), (11003, 64, 48, 2, 16, True))
        self.assertEqual(curr["interval_timesteps"] % curr["rollouts"], 0)
        self.assertIn("docking validation promotion", curr["rule"])
        cfg = TD.make_cfg(2)
        A11T.configure(cfg, blk)
        self.assertFalse(hasattr(cfg, "curriculum_mix"))                 # docking draws its own stage mixes
        for name in ("dock_curriculum", "dock_promote_count", "dock_promote_by", "dock_promote_on"):
            self.assertEqual(getattr(cfg, name), blk["switches"][name])
        # the validation flags apply to the docking arena; the mix flag stays the hazard_nav curriculum's
        blk2 = H.preflight(TASK, "blueboat", TD.FULL + VAL_ARGS + ["--a11-curriculum-time-factor", "1.5",
                                                                   "--a11-curriculum-screen-min", "0"])["a11"]
        self.assertEqual((blk2[A11T.CURRICULUM_FIELD]["time_factor"], blk2[A11T.CURRICULUM_FIELD]["screen_min"]),
                         (1.5, 0))
        with self.assertRaises(H.T.TrainingRefusal):
            H.preflight(TASK, "blueboat", TD.FULL + VAL_ARGS + ["--a11-curriculum-mix", "0.6,0.2,0.2"])
        with self.assertRaises(H.T.TrainingRefusal):
            H.preflight(TASK, "blueboat", TD.FULL + ["--a11-curriculum-screen-min", "0"])
        # default: no curriculum block, no new key in the plan's switches other than the defaults
        blk0 = H.preflight(TASK, "blueboat", TD.FULL)["a11"]
        self.assertIsNone(blk0[A11T.CURRICULUM_FIELD])
        self.assertEqual({k: blk0["switches"][k] for k in NEW}, {k: v[0] for k, v in NEW.items()})


# ====================================================================== 2. the success-count gap
class SuccessCountGap(unittest.TestCase):
    # control ticks after 'hold completes at T_ext': the success tick is the first tick >= arrival + 5 s, so offsets in
    # [0, ceil(T_ext / dt) - T_ext / dt) land the success ON the deadline tick (after T_ext); -1 = late, +1.5 = timeout
    OFFSETS = [-1.0] + [0.0] * 8 + [1.5]

    def setUp(self):
        # every curriculum draw is a FULL start here (the scripted path starts at the formal start: a close spawn
        # would be swept through the berth walls by the script's first move)
        self._kind = AD.curriculum_kind_inside
        AD.curriculum_kind_inside = lambda u, stage: AD.KIND_FULL

    def tearDown(self):
        AD.curriculum_kind_inside = self._kind

    def run_mode(self, count):
        attrs = {"rw_terminal": "tiers5", "dock_curriculum": "inside", "dock_promote_on": "success",
                 "dock_promote_count": count}
        plans = [plan_wait_then_arrive(lambda inf, o=o: inf["lines"]["extreme_time_s"] - HOLD_S + o * DT)
                 for o in self.OFFSETS]
        env = env_with(attrs, len(plans))
        H.Script(env, plans, TD.info)
        env.reset()
        a = env._a11
        kinds = list(a.row_kind)
        a.gap_all = []                     # every settled episode (first or later): sim success after T_ext
        settle = a.settle

        def counting(rows_):
            settle(rows_)
            for i in rows_:
                res, out = env.journal_episode_results[i], a.last_outcome[i]
                if res.get("episode_success") and out["tier"] not in ("on_time", "late"):
                    a.gap_all.append((i, float(res["time_to_success"]), out["extreme_time_s"], out["tier"]))
        a.settle = counting
        rows = first_episodes(env)
        return env, a, kinds, rows

    def test_gap_path_pinned(self):
        env_j, a_j, kinds, rows = self.run_mode("journal")
        env_r, a_r, kinds_r, rows_r = self.run_mode("referee")
        self.assertEqual(kinds, kinds_r)                                    # same draws, same scripted episodes
        gap = []
        table = []
        for i, (res, out) in enumerate(rows):
            tts = res.get("time_to_success")
            ext, deadline = out["extreme_time_s"], out["episode_deadline_s"]
            table.append((self.OFFSETS[i], bool(res["episode_success"]),
                          None if tts is None or tts != tts else round(float(tts), 4), round(ext, 4),
                          round(deadline, 4), out["tier"]))
            if res["episode_success"]:
                if float(tts) > ext:
                    gap.append(i)
                    # sim success after T_ext (at the deadline tick), the referee's failure
                    self.assertLessEqual(float(tts), deadline + 1e-9)
                    self.assertEqual(out["tier"], "safe_failure")
                    self.assertGreater(deadline, ext)                       # the deadline is T_ext rounded UP to a tick
                    self.assertLess(deadline - ext, DT + 1e-9)
                else:
                    self.assertIn(out["tier"], ("on_time", "late"))
        print("\n  gap scan (offset ticks, sim success, tts, T_ext, deadline, referee tier):")
        for row in table:
            print("   ", row)
        self.assertGreaterEqual(len(gap), 1, "no scripted episode succeeded between T_ext and the deadline")
        # the two counts: journal counts the gap episodes as successes, referee does not; on-time counts agree
        sj = {k: sum(v) for k, v in a_j.curr_success.items()}
        sr = {k: sum(v) for k, v in a_r.curr_success.items()}
        self.assertGreaterEqual(len(a_j.gap_all), len(gap))
        self.assertEqual(sum(sj.values()) - sum(sr.values()), len(a_j.gap_all), a_j.gap_all[:12])
        for _, tts, ext, tier in a_j.gap_all:
            self.assertGreater(tts, ext)
            self.assertEqual(tier, "safe_failure")
        self.assertEqual({k: sum(v) for k, v in a_j.curr_history.items()},
                         {k: sum(v) for k, v in a_r.curr_history.items()})
        self.assertEqual(sum(len(v) for v in a_j.curr_success.values()), len(rows))
        self.assertEqual(sum(len(v) for v in a_r.curr_success.values()), len(rows))
        # the tier counts are the referee's in both (the gap is only in the curriculum's count)
        self.assertEqual(a_j.counts, a_r.counts)
        summ = a_r.summary()["docking"]["curriculum"]
        self.assertEqual((summ["count"], summ["promote_by"]), ("referee", "training"))
        self.assertNotIn("count", a_j.summary()["docking"]["curriculum"])
        print("  gap episodes (first) %d, (all settled) %d: journal successes %s, referee successes %s"
              % (len(gap), len(a_j.gap_all), sj, sr))

    def test_danger_code_path_impossible(self):
        """The other suspected path (a danger code with episode_success True) cannot happen: the contract oracle
        clears the success latch on every end that is not SUCCESS / TIMEOUT (journal_contract_torch step)."""
        src = (DOCK / "journal_contract_torch.py").read_text(encoding="utf-8")
        self.assertIn("keep = (codes == SUCCESS) | (codes == TIMEOUT)", src)
        self.assertIn("self.success = torch.where(ended & ~keep, torch.zeros_like(self.success), self.success)", src)
        env = env_with({"rw_terminal": "tiers5"}, 2)
        H.Script(env, [plan_arrive(lambda inf: 6.0), H.plan_out_at(30, TD.OUT)], TD.info)
        env.reset()
        rows = first_episodes(env)
        self.assertTrue(rows[0][0]["episode_success"])
        self.assertFalse(rows[1][0]["episode_success"])
        self.assertEqual(rows[1][1]["tier"], "dangerous")


# ====================================================================== 3. the 5 m start
class Mid5Starts(unittest.TestCase):
    def test_pose_mix_and_clearance(self):
        n = 16
        env = env_with({"dock_curriculum": "inside5"}, n)
        env.reset()
        a = env._a11
        self.assertEqual((a.curr_max_stage, a.own_kinds), (4, AD.CURR_OWN_INSIDE5))
        a.curr_stage = 2                                         # the 5 m stage: 60 % of the draws are 5 m starts
        rows, clearances = [], []
        for _ in range(6):
            env.reset()
            xy, yaw = spawn(env)
            for i in range(n):
                if a.row_kind[i] != AD.KIND_MID5:
                    continue
                b = env._jd_scenarios[i].berth
                s = a.scale
                x, y, dyaw = berth_local(env, i, xy[i].tolist(), float(yaw[i]))
                self.assertEqual((AD.CURR_MID5_OUT_REF_M, AD.CURR_MID5_Y_REF_M, AD.CURR_MID5_YAW_DEG), (4.0, 0.5, 10.0))
                self.assertAlmostEqual(x, float(b["opening_x_m"]) - 4.0 * s, places=4)   # halfway: 2 s .. 6 s
                self.assertLessEqual(abs(y), AD.CURR_MID5_Y_REF_M * s + 1e-9)
                ax = float(b["opening_x_m"]) - AD.ALIGN_OUTSIDE_REF_M * s
                bearing = math.atan2(-y, ax - x)
                self.assertLessEqual(abs(math.remainder(dyaw - bearing, 2 * math.pi)), math.radians(10.0) + 1e-9)
                self.assertFalse(bool(env._jd_oracle.entered[i]))         # outside the mouth: no entry latch
                self.assertEqual(int(a.segment[i]), 1)                    # route start -> alignment point -> centre
                clearances.append(float(env._jd_last_clear[i]))
                rows.append(i)
        self.assertGreater(len(rows), 20)
        # D-09: clear of the berth walls by at least the obstacle term's edge band (0.20 m x s)
        self.assertGreaterEqual(min(clearances), TM.EDGE_BAND_REF_M * a.scale)
        print("\n  5 m starts: %d rows, wall clearance min %.2f m / median %.2f m"
              % (len(rows), min(clearances), sorted(clearances)[len(clearances) // 2]))

    def test_stage_mixes(self):
        self.assertEqual(len(AD.CURR_MIX_INSIDE5), 5)
        for stage, row in enumerate(AD.CURR_MIX_INSIDE5):
            self.assertAlmostEqual(sum(s for _, s in row), 1.0, places=12)
            self.assertEqual(row[0][0], AD.CURR_OWN_INSIDE5[stage])      # the stage's own kind leads the mix
        counts = {}
        for k in range(10000):
            kind = AD.draw_kind_from(AD.CURR_MIX_INSIDE5, (k + 0.5) / 10000.0, 2)
            counts[kind] = counts.get(kind, 0) + 1
        self.assertEqual(counts, {AD.KIND_MID5: 6000, AD.KIND_EASY: 2000, AD.KIND_FULL: 2000})
        self.assertEqual(AD.danger_by_kind((30, 45, 60))[AD.KIND_MID5], 30.0)

    def test_inside_mode_draws_unchanged(self):
        """'inside' keeps its own draw function and tables (42q4 / 42q5 reproducible)."""
        for stage in range(4):
            for k in range(200):
                u = (k + 0.37) / 200.0
                self.assertEqual(AD.curriculum_kind_inside(u, stage), AD.draw_kind_from(AD.CURR_MIX_INSIDE, u, stage))
        env = env_with({"dock_curriculum": "inside"}, 4)
        self.assertEqual((env._a11.curr_max_stage, env._a11.own_kinds), (3, AD.CURR_OWN_INSIDE))


# ====================================================================== 4. validation arena
class FakeAgent:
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


class ValidationArena(unittest.TestCase):
    def test_enter_exit(self):
        n = 4
        env = env_with(VAL_ATTRS, n)
        H.Script(env, [plan_to_centre(3.0)] * n, TD.info)
        env.reset()
        a = env._a11
        seed0, counts0, started0 = env.cfg.seed, dict(a.counts), a.episodes_started
        hist0 = {k: list(v) for k, v in a.curr_success.items()}
        ep0 = [int(v) for v in env._jd_task_episode]
        pools0 = (env._d7_pool, env._jd_pool)
        rng0 = a.curr_rng.get_state().clone()
        env.journal_validation_enter(11003)
        env.reset()
        self.assertEqual(env.cfg.seed, 11003)
        self.assertTrue(a.validating)
        self.assertEqual(a.row_kind, [AD.KIND_INSIDE] * n)                 # stage 0's own kind on every row
        self.assertTrue(torch.equal(a.curr_rng.get_state(), rng0))          # the training draws are not consumed
        for i in range(n):
            sc = env._jd_scenarios[i]
            want = D.jd.build_scenario(env.cfg.vehicle, env._jd_plan.geometry_tier, 11003, i, int(sc.episode),
                                       env._jd_berth_walls)
            self.assertEqual(sc.geometry_id, want.geometry_id)
        rows = first_episodes(env)
        for i, (res, out) in enumerate(rows):
            self.assertEqual(res["d7_exposure"], "not_admitted")
            self.assertEqual(res["d7_not_admitted_reasons"], [list(r) for r in DP.BEYOND_GRID_REASONS])
            self.assertEqual(out["start_kind"], "inside_berth")
            self.assertIn(out["tier"], ("on_time", "late"))
        self.assertEqual(dict(a.counts), counts0)                           # training books untouched
        self.assertEqual({k: list(v) for k, v in a.curr_success.items()}, hist0)
        self.assertEqual(a.episodes_started, started0)
        self.assertGreaterEqual(a.validation_started, n)
        outcomes = env.journal_validation_exit()
        self.assertEqual([o["tier"] for o in outcomes], [r[1]["tier"] for r in rows])
        self.assertEqual(env.cfg.seed, seed0)
        self.assertIs(env._d7_pool, pools0[0])
        self.assertIs(env._jd_pool, pools0[1])
        self.assertFalse(a.validating)
        env.reset()
        self.assertTrue(all(int(v) >= e + 2 for v, e in zip(env._jd_task_episode, ep0)))   # ordinals keep counting
        with self.assertRaises(RuntimeError):
            env.journal_validation_exit()
        plain = env_with({"rw_terminal": "tiers5", "dock_curriculum": "inside5"}, 2)
        with self.assertRaises(RuntimeError):
            plain.journal_validation_enter(11003)

    def pipe(self, n):
        plans = [plan_to_centre(3.0)] * n
        return H.Pipeline(TASK, "blueboat", TD.FULL + VAL_ARGS, TD.build(n), plans, TD.info)

    def test_time_limit_full_route(self):
        """Supplement 2: limit = 1.5 x the FULL route's standard time at every stage (no remaining-route shrink); a
        success after the limit fails the validation episode (tier over_time_limit)."""
        n = 4
        pipe = self.pipe(n)
        env, a = pipe.env, pipe.env._a11
        gate = A11T.install_validation(pipe.plan, env, pipe.hold, pipe.installed)
        env.reset()
        limits = a.validation_limits(gate.time_factor)
        self.assertEqual(limits, [1.5 * float(v) for v in a.standard])
        a.curr_stage = 0
        a.price[:] = 0.2                                                   # a close start: the limit ignores it
        self.assertEqual(a.validation_limits(1.5), limits)
        print("\n  docking validation time limits (s): %s (standard %s)"
              % ([round(v, 2) for v in limits], [round(float(v), 2) for v in a.standard]))
        for v in limits:
            self.assertTrue(15.0 < v < 35.0, v)                              # ~22 s (decision text)
        gate.interval = gate.next_at = 2
        gate.screen_min = 0
        gate.time_factor = 0.01                                            # test only: every success is too late
        actions = torch.zeros(n, 2)
        pipe.wrapped.step(actions)
        raw = pipe.hold.step(actions)
        self.assertTrue(gate.due(2))
        gate.run(raw, FakeAgent(n), 2)
        rec = gate.records[-1]
        self.assertEqual((rec["successes"], rec["over_time_limit"]), (0, n))
        self.assertFalse(rec["passed"])

    def test_pause_and_promotion(self):
        n = 4
        pipe = self.pipe(n)
        env, a = pipe.env, pipe.env._a11
        CUR = sys.modules[type(a.book).__module__]
        gate = A11T.install_validation(pipe.plan, env, pipe.hold, pipe.installed)
        self.assertIsNotNone(gate)
        self.assertEqual(gate.time_factor, 1.5)
        gate.interval = gate.next_at = 2
        gate.screen_min = 0
        saved = (CUR.VALIDATION_EPISODES, CUR.PROMOTE_MIN)
        try:
            env.reset()
            actions = torch.zeros(n, 2)
            pipe.wrapped.step(actions)
            counts_before = dict(a.counts)
            raw = pipe.hold.step(actions)
            self.assertTrue(gate.due(2))
            agent = FakeAgent(n)
            cut = gate.run(raw, agent, 2)
            self.assertTrue(bool(cut[3].all()))
            self.assertEqual(env.a11_macro_termination_codes, [CUR.VALIDATION_CUT_CODE] * n)
            rec = a.book.validations[-1]
            self.assertEqual((rec["episodes"], rec["seed"], rec["kind"], rec["stage"]), (n, 11003, "inside_berth", 0))
            self.assertEqual(rec["successes"], n)                          # scripted to the centre: on time
            self.assertFalse(rec["passed"])                                # 4 < 64 episodes (real thresholds)
            self.assertEqual(dict(a.counts), counts_before)
            self.assertEqual(agent.modes, ["eval", "train"])
            self.assertIsNone(env._jval_saved)
            # thresholds shrunk (test only): two consecutive passes promote to stage 1 (easy)
            CUR.VALIDATION_EPISODES, CUR.PROMOTE_MIN = n, n - 1
            for step in (4, 6):
                gate.next_at = step
                raw = pipe.hold.step(actions)
                self.assertTrue(gate.due(step))
                gate.run(raw, FakeAgent(n), step)
            self.assertEqual([r["passed"] for r in a.book.validations], [False, True, True])
            self.assertEqual(a.book.stage, 1)
            self.assertTrue(a.book.validations[-1]["promoted"])
            env.reset()
            self.assertEqual(a.curr_stage, 1)                              # the env follows the book
            gate.next_at = 8
            raw = pipe.hold.step(actions)
            self.assertTrue(gate.due(8))
            gate.run(raw, FakeAgent(n), 8)
            self.assertEqual(a.book.validations[-1]["kind"], "easy_2s_outside_mouth")
            summary = pipe.installed.summary()
            self.assertTrue(summary["consistent"], summary["problems"])
            cur = summary["env"]["docking"]["curriculum"]
            self.assertEqual(cur["promote_by"], "validation")
            self.assertEqual(len(cur["validation"]["validations"]), 4)
            share = gate.summary()["wall_share"]                          # supplement 1: validation share of the wall
            self.assertTrue(share is not None and 0.0 < share <= 1.0, share)
            json.dumps(summary)                                            # the record writes
            print("\n  docking validation records: %s" % [
                {k: r[k] for k in ("stage", "kind", "episodes", "successes", "passed", "streak", "promoted")}
                for r in a.book.validations])
            print("  gate wall per validation (CPU stub, s): %s" % [r["wall_with_resets_s"] for r in gate.records])
        finally:
            CUR.VALIDATION_EPISODES, CUR.PROMOTE_MIN = saved
            pipe.close()

    def test_training_never_promotes_under_validation(self):
        env = env_with(VAL_ATTRS, 2)
        env.reset()
        a = env._a11
        sc = env._jd_scenarios[0]
        start0 = torch.tensor([list(sc.start_xy)], dtype=torch.float64)
        yaw0 = torch.tensor([float(sc.start_heading_rad)], dtype=torch.float64)
        for _ in range(300):
            a.row_kind[0] = AD.KIND_INSIDE
            a.ref_pending[0] = (True, True)
            a.curriculum_starts([0], start0, yaw0, [sc.berth], [float(env._jd_heading[0])])
        self.assertEqual(a.curr_stage, 0)
        self.assertEqual(a.curr_promotions, [])
        self.assertEqual(sum(a.curr_success[AD.KIND_INSIDE]), 300)

    def test_pause_on_a_natural_end_balances_the_ledger(self):
        """T-20 review: a row that ends on the pause step was auto-reset into a new training episode before the pause;
        the arena's reset discards it. It must be booked as cut: started = finished + cut + in flight."""
        n = 4
        pipe = self.pipe(n)
        env, a = pipe.env, pipe.env._a11
        gate = A11T.install_validation(pipe.plan, env, pipe.hold, pipe.installed)
        gate.screen_min = 0
        env.reset()
        # the fixture's explicit resets discard in-flight episodes outside any book: count from here
        base = gate.ledger()
        offset = base["started"] - base["finished"] - base["cut"] - base["in_flight"]
        actions = torch.zeros(n, 2)
        pipe.wrapped.step(actions)
        raw = None
        for step in range(1, 600):
            raw = pipe.hold.step(actions)
            done = raw[2].reshape(-1).bool() | raw[3].reshape(-1).bool()
            if bool(done.any()):
                break
        self.assertTrue(bool(done.any()), "no row ended within 600 steps")
        nat = int(done.sum())
        codes_before = list(env.a11_macro_termination_codes or [0] * n)
        gate.next_at = step
        self.assertTrue(gate.due(step))
        out = gate.run(raw, FakeAgent(n), step)
        rec = gate.records[-1]
        self.assertEqual((rec["cut_rows"], rec["cut_fresh_rows"]), (n - nat, nat))
        for i in range(n):                                   # the natural ends keep their own step and code
            if bool(done[i]):
                self.assertEqual(env.a11_macro_termination_codes[i], codes_before[i])
                self.assertEqual(bool(out[2].reshape(-1)[i]), bool(raw[2].reshape(-1)[i]))
        ledger = gate.ledger()
        print("\n  ledger after a pause on a natural end (%d of %d rows; fixture resets before: %d): %s"
              % (nat, n, offset, ledger))
        self.assertEqual(ledger["started"] - offset, ledger["finished"] + ledger["cut"] + ledger["in_flight"])
        # without the fresh-episode booking the books would miss exactly the naturally ended rows
        self.assertEqual(ledger["started"] - offset - (ledger["finished"] + ledger["cut"] - ledger["cut_fresh"]
                                                       + ledger["in_flight"]), nat)
        summary = gate.summary()
        self.assertIn("balanced", summary["ledger"])
        self.assertIsNotNone(summary["validation_over_training"])


class ValidationRules(unittest.TestCase):
    """T-20 review: exactly 64 rows; a success after the time limit is counted as over the limit."""

    def test_exactly_64_rows(self):
        CUR = sys.modules[type(env_with(VAL_ATTRS, 2)._a11.book).__module__]
        ok = {"tier": "on_time"}
        bad = {"tier": "safe_failure"}
        self.assertTrue(CUR.CurriculumBook().record_validation([ok] * 64)["passed"])
        self.assertFalse(CUR.CurriculumBook().record_validation([ok] * 32)["passed"])
        self.assertFalse(CUR.CurriculumBook().record_validation([ok] * 48 + [bad] * 80)["passed"])   # 48 / 128
        self.assertFalse(CUR.CurriculumBook().record_validation([ok] * 128)["passed"])

    def test_success_after_the_limit(self):
        CUR = sys.modules[type(env_with(VAL_ATTRS, 2)._a11.book).__module__]
        late = {"tier": "late", "success": True, "time_to_success_s": 23.0}
        d = A11T.judge_validation_first(late, 22.0, CUR.is_success, "success")
        self.assertEqual((d["promotion_success"], d["within_time_limit"], d["past_time_limit"]), (False, False, True))
        d = A11T.judge_validation_first(dict(late, time_to_success_s=21.0), 22.0, CUR.is_success, "success")
        self.assertEqual((d["promotion_success"], d["past_time_limit"]), (True, False))
        fail = {"tier": "safe_failure", "success": False, "time_to_success_s": None}
        d = A11T.judge_validation_first(fail, 22.0, CUR.is_success, "success")
        self.assertEqual((d["promotion_success"], d["past_time_limit"]), (False, False))

    def test_book_rule_is_dockings(self):
        a = env_with(VAL_ATTRS, 2)._a11
        self.assertEqual(a.book.promote_on, "success")
        self.assertIn("FULL route standard time", a.book.summary()["rule"])
        blk = H.preflight(TASK, "blueboat", TD.FULL + VAL_ARGS)["a11"]
        self.assertNotIn("remaining route (T_std", blk[A11T.CURRICULUM_FIELD]["validation_rule"])

    # ---- T-20 review round 2
    def test_rule_texts_follow_the_run(self):
        from types import SimpleNamespace
        blk = H.preflight(TASK, "blueboat", TD.FULL + VAL_ARGS + ["--a11-curriculum-time-factor", "1.2"])["a11"]
        curr = blk[A11T.CURRICULUM_FIELD]
        for text in (curr["rule"], curr["validation_rule"]):
            self.assertRegex(text, r"1\.2\)? x the FULL route's standard time")
            self.assertNotIn("1.5", text)
        self.assertNotIn("or on time", curr["rule"])
        self.assertIn("on time or late", curr["rule"])
        base = SimpleNamespace(num_envs=64, _a11=SimpleNamespace(book=object(), episodes_started=0, counts={}, n=64))
        gate = A11T.ValidationGate(blk, base, 6, 16000)
        for text in (gate.rule(), gate.summary()["rule"]):
            self.assertRegex(text, r"1\.2\)? x the FULL route's standard time")
            self.assertNotIn("remaining route (T_std", text)
        # T-17's block (no docking family) keeps T-17's rule
        t17 = dict(blk, **{A11T.CURRICULUM_FIELD: {k: v for k, v in curr.items() if k != "family"}})
        self.assertEqual(A11T.ValidationGate(t17, base, 6, 16000).rule(), A11T.VALIDATION_RULE)

    def test_ledger_in_flight_without_state_n(self):
        """hazard_nav (T-17) keeps no state.n: the rows in flight come from the env's num_envs."""
        from types import SimpleNamespace
        blk = H.preflight(TASK, "blueboat", TD.FULL + VAL_ARGS)["a11"]
        state = SimpleNamespace(book=object(), episodes_started=1105, counts={"a": 900, "b": 13})
        gate = A11T.ValidationGate(blk, SimpleNamespace(num_envs=64, _a11=state), 6, 16000)
        gate.cut_rows = 128
        self.assertEqual(gate.ledger(), {"started": 1105, "finished": 913, "cut": 128, "cut_fresh": 0,
                                         "in_flight": 64, "balanced": True})
        state.n = 64                                       # docking keeps its own count; it wins
        self.assertEqual(gate.ledger()["in_flight"], 64)

    def test_diag_start_refused_in_training(self):
        old = os.environ.get(DG.ENV_VAR)
        os.environ[DG.ENV_VAR] = "mid5"
        try:
            with self.assertRaises(H.T.TrainingRefusal) as ctx:
                H.preflight(TASK, "blueboat", TD.FULL + VAL_ARGS)
            self.assertIn("never allowed in training", str(ctx.exception))
        finally:
            if old is None:
                os.environ.pop(DG.ENV_VAR, None)
            else:
                os.environ[DG.ENV_VAR] = old


# ====================================================================== 5. bowl
class Bowl(unittest.TestCase):
    def test_ledger_numbers(self):
        R = 2.5
        w = lambda d: float(AD.bowl_weight(d, R))                  # noqa: E731
        self.assertAlmostEqual(w(2.4), 1.0 - 0.6 * 0.9216, places=12)      # 0.447 (ledger d: 0.45)
        self.assertAlmostEqual(w(0.5), 0.976, places=12)                   # 0.98
        self.assertAlmostEqual(w(2.5), 0.4, places=12)                     # circle edge: 5 x 0.4 = 2 (ledger b)
        self.assertAlmostEqual(w(0.0), 1.0, places=12)
        self.assertAlmostEqual(AD.bowl_bonus(2.4, R), 0.2352, places=12)  # 0.24
        self.assertAlmostEqual(AD.bowl_bonus(0.5, R), 2.88, places=12)
        self.assertAlmostEqual(AD.bowl_bonus(0.5, R) - AD.bowl_bonus(2.4, R), 2.6448, places=12)   # ledger d +2.65
        self.assertAlmostEqual(AD.bowl_bonus(3.0, R), 0.0, places=12)      # clipped: never negative
        self.assertAlmostEqual(w(3.0), 0.4, places=12)
        # ledger a: the success tiers' upper edge moves up by <= 3, the lower edges and the failure tiers do not move
        for d in [k * 0.05 for k in range(60)]:
            self.assertGreaterEqual(AD.bowl_bonus(d, R), 0.0)
            self.assertLessEqual(AD.bowl_bonus(d, R), 3.0)
            self.assertLessEqual(5.0 * w(d), 5.0)                          # ledger b: f reset jump <= 5 w(d) <= 5

    def run_trace(self, attrs, plans, ticks):
        env = env_with(attrs, len(plans))
        H.Script(env, plans, TD.info)
        env.reset()
        trace = []
        for _ in range(ticks):
            _, r, te, tr, _ = env.step(torch.zeros(len(plans), 2))
            a = env._a11
            p = a.progress_now()["p"]
            trace.append({"p": p.clone(), "f": env._journal_hold_fraction().to(torch.float64).clone(),
                          "d": a.estimate_distance().clone(), "R": a.success_radius().clone(),
                          "done": (te | tr).reshape(-1).clone(), "r": r.double().clone()})
            if bool((te | tr).all()):
                break
        return env, trace

    def test_potential_tick_by_tick_and_reset_jump(self):
        plans = [plan_dock_then_out(8.0, 3.0, 3.5), plan_arrive(lambda inf: 8.0)]
        _, ta = self.run_trace(HOLD_ATTRS, plans, 900)
        _, tb = self.run_trace(dict(HOLD_ATTRS, rw_dock_bowl="on"), plans, 900)
        k_max = min(len(ta), len(tb))
        jumps = []
        for k in range(k_max):
            alive = ~(ta[k]["done"] | tb[k]["done"])
            f, d, R = tb[k]["f"], tb[k]["d"], tb[k]["R"]
            want = 5.0 * f * (1.0 - AD.bowl_weight(d, R))                  # 20 (p_hold - p_bowl) = 5 f (1 - w(d))
            got = 20.0 * (ta[k]["p"] - tb[k]["p"])
            self.assertLessEqual(float(((got - want) * alive).abs().max()), 1e-9, k)
            if k and bool(alive[0]):
                hold_prev = 5.0 * tb[k - 1]["f"][0] * AD.bowl_weight(tb[k - 1]["d"][0], tb[k - 1]["R"][0])
                hold_now = 5.0 * f[0] * AD.bowl_weight(d[0], R[0])
                if float(tb[k - 1]["f"][0]) > 0.0 and float(f[0]) == 0.0:
                    jump = float(hold_prev - hold_now)
                    jumps.append(jump)
                    self.assertLessEqual(jump, 5.0 * float(AD.bowl_weight(tb[k - 1]["d"][0], R[0])) + 1e-12)
        self.assertEqual(len(jumps), 1)
        self.assertGreater(jumps[0], 0.0)
        print("\n  bowl: hold reset jump %.4f (<= 5 w(d)); Phi_hold - Phi_bowl = 5 f (1 - w(d)) on %d ticks"
              % (jumps[0], k_max))

    def test_settlement_bonus_tiers_and_record(self):
        plans = [TD.plan_dock(0.6), TD.plan_dock(1.3), H.plan_stay(), H.plan_out_at(30, TD.OUT)]
        args = TD.FULL + ["--a11-rw-dock-hold", "on"]
        res = {}
        for label, extra in (("off", []), ("on", ["--a11-rw-dock-bowl", "on"])):
            pipe = H.Pipeline(TASK, "blueboat", args + extra, TD.build(len(plans)), plans, TD.info)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=4000)
                returns = [H.discounted(r, pipe.gamma) / pipe.scale() for r in rewards]
                summary = pipe.installed.summary()
                self.assertTrue(summary["consistent"], summary["problems"])
                json.dumps(summary)
                res[label] = (returns, [o["tier"] for o in outcome], outcome, summary, pipe.gamma, len(rewards[0]))
            finally:
                pipe.close()
        (r0, t0, _, _, _, _), (r1, t1, o1, s1, gamma, _) = res["off"], res["on"]
        self.assertEqual(t0, t1)
        self.assertEqual(t1, ["on_time", "late", "safe_failure", "dangerous"])
        for i in (0, 1):
            bonus = o1[i]["bowl"]["bonus"]
            self.assertAlmostEqual(bonus, AD.bowl_bonus(o1[i]["bowl"]["d_m"], o1[i]["bowl"]["radius_m"]), places=12)
            self.assertGreater(bonus, 2.5)                                 # stopped at the centre: d ~ 0
            self.assertGreater(r1[i] - r0[i], 0.0)
            self.assertLessEqual(r1[i] - r0[i], 3.0 + 1e-9)               # ledger a: <= +3 (discounted less)
        for i in (2, 3):
            self.assertAlmostEqual(r1[i], r0[i], places=9)                 # failure tiers unchanged
            self.assertNotIn("bowl", o1[i])
        self.assertTrue(r1[0] > r1[1] > r1[2] > r1[3])
        bowl = s1["env"]["docking"]["bowl"]
        self.assertGreaterEqual(bowl["bonus_paid_episodes"], 2)          # (rows keep running after their first)
        print("\n  bowl returns off %s / on %s" % (["%.3f" % v for v in r0], ["%.3f" % v for v in r1]))


class CircleRule(unittest.TestCase):
    """D20261202-05 suppl. 2 (42q7): dock_circle_rule record_1p5L. A boat spinning 2.8 turns while it creeps 2 m
    forward (the 42q5 far-start replays) is NOT circling under the old 0.5 L record (the sum restarts about once per
    turn) and IS circling under record_1p5L; a boat that turns 0.2 turn while docking straight in is circling under
    neither (the near-start successes, DEMO_dock_far_starts_20261202/circling_margin_screen*)."""

    def spin(self, rule, turns, metres, ticks=1300):
        state = env_with(dict(HOLD_ATTRS, rw_circle="on", dock_circle_rule=rule), 1)._a11
        state.circle_fresh[:] = True
        yaw = torch.zeros(1, dtype=torch.float64)
        for k in range(ticks + 1):
            progressed = torch.tensor([metres * k / ticks], dtype=torch.float64)
            state.circling_step(yaw.clone(), progressed, torch.zeros(1, dtype=torch.bool))
            yaw = yaw + 2.0 * math.pi * turns / ticks
            yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
        return bool(state.circled[0]), float(state.circle_max_turns[0]), state.circle_record_L

    def test_spin_while_creeping(self):
        old = self.spin("old", 2.8, 2.0)
        new = self.spin("record_1p5L", 2.8, 2.0)
        self.assertEqual(old[2], 0.5)
        self.assertEqual(new[2], 1.5)
        self.assertFalse(old[0], old)
        self.assertTrue(new[0], new)
        for rule in ("old", "record_1p5L"):
            straight = self.spin(rule, 0.2, 18.0)
            self.assertFalse(straight[0], (rule, straight))
        print("  spin 2.8 turns over 2 m: old %s, record_1p5L %s" % (old[:2], new[:2]))


class ClawbackSafeHalf(unittest.TestCase):
    """D20261202-05 (42q7): rw_progress_clawback safe_half = on, but a SAFE FAILURE keeps half its progress (gamma x
    Phi(end) / 2 back on its settlement tick); on time / late / dangerous exactly as 'on'; docking only."""

    def test_only_the_safe_failure_changes(self):
        # row 2 drives to the run-up point and stops there: a safe failure WITH progress to keep
        part = H.plan_path(lambda inf: inf["route"][:2],
                           lambda inf, length: length / (0.5 * inf["lines"]["standard_time_s"]))
        plans = [TD.plan_dock(0.6), TD.plan_dock(1.3), part, H.plan_out_at(30, TD.OUT)]
        res = {}
        for label in ("on", "safe_half"):
            args = TD.FULL + ["--a11-rw-progress-clawback", label] if "--a11-rw-progress-clawback" not in TD.FULL \
                else [label if k > 0 and TD.FULL[k - 1] == "--a11-rw-progress-clawback" else a
                      for k, a in enumerate(TD.FULL)]
            pipe = H.Pipeline(TASK, "blueboat", args, TD.build(len(plans)), plans, TD.info)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=4000)
                summary = pipe.installed.summary()
                self.assertTrue(summary["consistent"], summary["problems"])
                json.dumps(summary, allow_nan=False)
                res[label] = ([H.discounted(r, pipe.gamma) / pipe.scale() for r in rewards],
                              [o["tier"] for o in outcome], outcome, pipe.env._a11)
            finally:
                pipe.close()
        (r_on, t_on, _, _), (r_half, t_half, o_half, st) = res["on"], res["safe_half"]
        self.assertEqual(t_on, t_half)
        self.assertEqual(t_half, ["on_time", "late", "safe_failure", "dangerous"])
        for i in (0, 1, 3):
            self.assertAlmostEqual(r_half[i], r_on[i], places=9)
        kept = o_half[2]["progress_half_kept"]
        self.assertGreater(kept, 0.0)
        self.assertGreater(r_half[2], r_on[2])
        self.assertLessEqual(r_half[2] - r_on[2], kept + 1e-9)               # discounted to the settlement tick
        blk = st.summary()["stage3"]["clawback_safe_half"]
        self.assertGreaterEqual(blk["episodes"], 1)
        print("\n  safe_half: returns on %s / safe_half %s; safe failure kept %.4f (raw, undiscounted)"
              % (["%.3f" % v for v in r_on], ["%.3f" % v for v in r_half], kept))

    def test_docking_only(self):
        with self.assertRaises(H.T.TrainingRefusal) as ctx:
            H.preflight("journal:reach", "blueboat", H.FULL_BASE + H.NEW_TERMS[:2] + ["--a11-rw-progress-clawback",
                                                                                     "safe_half"])
        self.assertIn("safe_half is docking only", str(ctx.exception))
        blk = H.preflight(TASK, "blueboat", [a for a in TD.FULL])["a11"]
        self.assertIn(blk["switches"]["rw_progress_clawback"], ("off", "on"))      # default untouched


class EpisodeLedger(unittest.TestCase):
    """T-20 GPT review round 3: one ledger row per settled training episode (start kind, tier, net astern-event
    charge, return, discounted return, ticks) while rw_astern_event vnext + tiers5 are on; none otherwise."""

    def test_rows_match_the_episodes(self):
        plans = [TD.plan_dock(0.6), TD.plan_dock(1.3), H.plan_stay(), H.plan_out_at(30, TD.OUT)]
        for label, extra in (("on", ["--a11-rw-astern-event", "vnext"]), ("off", [])):
            pipe = H.Pipeline(TASK, "blueboat", TD.FULL + extra, TD.build(len(plans)), plans, TD.info)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=4000)
                summary = pipe.installed.summary()
                self.assertTrue(summary["consistent"], summary["problems"])
                json.dumps(summary)
                state = pipe.env._a11
                led = state.summary().get("episode_ledger")
                if label == "off":
                    self.assertIsNone(led)
                    self.assertEqual(state.episode_ledger, [])
                    continue
                self.assertEqual(led["columns"], ["start_kind", "tier", "astern_event_net_charged", "return",
                                                  "return_discounted", "control_ticks"])
                self.assertEqual(led["episodes"], len(led["rows"]))
                self.assertEqual(led["episodes"], sum(state.counts.values()))      # every settled training episode
                firsts = {}
                for row in led["rows"]:
                    self.assertEqual(len(row), 6)
                    self.assertTrue(all(math.isfinite(v) for v in row[2:5]))
                    self.assertGreater(row[5], 0)
                tiers = [o["tier"] for o in outcome]
                self.assertEqual(tiers, ["on_time", "late", "safe_failure", "dangerous"])
                scale = pipe.scale()
                # each row's FIRST episode (it starts at a hold boundary): the ledger's discounted return (gamma_tick
                # per control tick) = the PPO-fed rewards (the hold sums its ticks at gamma_tick^t) discounted at the
                # decision gamma = gamma_tick^ticks, / the reward scale
                for i, r in enumerate(rewards):
                    want = H.discounted(r, pipe.gamma) / scale
                    hits = [row for row in led["rows"] if row[1] == tiers[i] and abs(row[4] - want) <= 1e-6 *
                            max(1.0, abs(want))]
                    self.assertTrue(hits, (i, tiers[i], want, [row for row in led["rows"] if row[1] != "dangerous"][:8]))
                    firsts[i] = hits[0]
                for i in (2, 3):                                   # failure tiers: the charge is paid back
                    self.assertEqual(firsts[i][2], 0.0)
                print("\n  episode ledger: %d rows; first episodes %s" % (led["episodes"], [firsts[i] for i in
                                                                                         sorted(firsts)]))
            finally:
                pipe.close()


    def test_non_finite_step_is_null_and_strict_json(self):
        """GPT review round 4: a tolerated non-finite step (code 9) makes a row's sums NaN; the row stays, the value
        is null, non_finite_rows counts it, the summary passes strict JSON, and the next episode starts clean."""
        env = env_with(dict(VAL_ATTRS, rw_astern_event="vnext", a11_progress_gamma_tick=0.9999), 2)
        state = env._a11
        self.assertTrue(state.ledger_on())
        state.ledger_step(torch.tensor([1.0, 2.0]))
        state.ledger_pending = [(0, "inside_berth", "safe_failure", 0.0), (1, "inside_berth", "on_time", 3.0)]
        state.ledger_step(torch.tensor([float("nan"), 0.5]))
        rows = state.episode_ledger
        self.assertEqual(rows[0], ["inside_berth", "safe_failure", 0.0, None, None, 2])
        self.assertEqual(rows[1][:3], ["inside_berth", "on_time", 3.0])
        self.assertAlmostEqual(rows[1][3], 2.5, places=6)
        led = state.summary()["episode_ledger"]
        self.assertEqual(led["non_finite_rows"], 1)
        json.dumps(state.summary(), allow_nan=False)                # strict JSON (the record writers)
        env.reset()                                                  # the rows' next episodes start clean
        self.assertEqual((float(state.ep_return[0]), float(state.ep_return_disc[0]), float(state.ep_ticks[0])),
                         (0.0, 0.0, 0.0))


# ====================================================================== 6. diagnostic starts
class DiagStarts(unittest.TestCase):
    def test_kinds_and_poses(self):
        self.assertEqual(DG.KINDS, ("easy", "inside", "mid5", "half", "full"))
        for k in DG.KINDS:
            self.assertEqual(DG.requested_kind({DG.ENV_VAR: k}), k)
        with self.assertRaises(ValueError):
            DG.requested_kind({DG.ENV_VAR: "quarter"})
        centre, heading, opening, s = (1.0, -2.0), 0.7, -7.0, 1.0
        u = DG.draws(42, 3, 5)
        self.assertEqual(DG.pose("mid5", centre, heading, opening, s, 42, 3, 5),
                         AD.mid5_pose(centre, heading, opening, s, *u))
        self.assertEqual(DG.pose("half", centre, heading, opening, s, 42, 3, 5),
                         AD.curriculum_pose(1, centre, heading, opening, s, *u))
        with self.assertRaises(ValueError):
            DG.pose("full", centre, heading, opening, s, 42, 3, 5)

    def test_env_full_and_mid5(self):
        old = os.environ.get(DG.ENV_VAR)
        try:
            for kind in ("full", "mid5", "half"):
                os.environ[DG.ENV_VAR] = kind
                env = env_with({"dock_curriculum": "inside"}, 4)            # a curriculum must not move the start
                env.reset()
                xy, yaw = spawn(env)
                for i in range(4):
                    sc = env._jd_scenarios[i]
                    if kind == "full":
                        self.assertAlmostEqual(float(xy[i, 0]), float(sc.start_xy[0]), places=4)
                        self.assertAlmostEqual(float(xy[i, 1]), float(sc.start_xy[1]), places=4)
                        self.assertAlmostEqual(math.remainder(float(yaw[i]) - float(sc.start_heading_rad),
                                                              2 * math.pi), 0.0, places=4)
                    else:
                        (x, y), a = DG.pose(kind, sc.berth["center_xy"], float(env._jd_heading[i]),
                                            float(sc.berth["opening_x_m"]), env._jd_scale, int(env.cfg.seed), i,
                                            int(env._jd_task_episode[i]))
                        self.assertAlmostEqual(float(xy[i, 0]), x, places=4)
                        self.assertAlmostEqual(float(xy[i, 1]), y, places=4)
                    self.assertFalse(bool(env._jd_oracle.entered[i]))
        finally:
            if old is None:
                os.environ.pop(DG.ENV_VAR, None)
            else:
                os.environ[DG.ENV_VAR] = old


# ====================================================================== 7. defaults
class Defaults(unittest.TestCase):
    def test_bit_identical(self):
        """Every new switch at its default (absent vs explicit) and the 'inside' curriculum: the same starts, kinds,
        rewards and outcomes step for step."""
        plans = [TD.plan_dock(0.6), TD.plan_dock(1.3), H.plan_stay(), H.plan_out_at(30, TD.OUT)]
        base = dict(HOLD_ATTRS, dock_curriculum="inside", rw_progress_clawback="on")
        explicit = dict(base, dock_promote_count="journal", dock_promote_by="training", rw_dock_bowl="off")
        runs = []
        for attrs in (base, explicit):
            env = env_with(attrs, len(plans))
            H.Script(env, plans, TD.info)
            env.reset()
            rs, kinds = [], []
            for _ in range(1500):
                _, r, te, tr, _ = env.step(torch.zeros(len(plans), 2))
                rs.append(r.double().clone())
                kinds.append(list(env._a11.row_kind))
            runs.append((torch.stack(rs), kinds, dict(env._a11.counts), env._a11.curr_success,
                         spawn(env)[0].clone()))
        self.assertTrue(torch.equal(runs[0][0], runs[1][0]))
        self.assertEqual(runs[0][1], runs[1][1])
        self.assertEqual(runs[0][2], runs[1][2])
        self.assertEqual(runs[0][3], runs[1][3])
        self.assertTrue(torch.equal(runs[0][4], runs[1][4]))
        env = env_with({}, 2)
        env.reset()
        self.assertIsNone(env._a11)


if __name__ == "__main__":
    unittest.main(verbosity=2)
