"""Taskbook B2 (2026-12-01): docking obs_dock_motion, dock_curriculum 'inside', dock_danger_by_stage. CPU tests.

Pure checks (switch tables of the shared module / trainer / evaluator / G77 D26 width check, start geometry, mixes,
the discounted-return intervals per start kind) and the REAL DockingEnv on the stubbed-Isaac CPU harness of
test_journal_docking_env.py (scripted motion = plumbing, not physics): inside starts (pose, inward velocity, the entry
latch on the referee and the estimate twin, spawn clearance, progress route), the four-stage mix and the promotion
bookkeeping, the observation numbers and their order, the dangerous tier by start kind on the reward the env pays,
the c25267d mouth gates under curriculum starts, and the evaluation side (trainer observation == evaluation
observation with the three motion numbers; refusals).

Run: python -B tasks/docking/tests_journal/test_dock_b2_20261201.py   (CPU, 1 thread)
"""
from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import sys
import types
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
import test_journal_docking_env as D  # noqa: E402,F401  (installs the Isaac Lab stubs; its tests are not collected)
import a11_family_test_support as H  # noqa: E402
import a11_eval_family_support as E  # noqa: E402
import test_a11_docking as TD  # noqa: E402  (pool / cfg helpers; its tests are not collected here)

A = importlib.import_module("tasks._shared.ppo_vnext_a11")
TM = importlib.import_module("tasks._shared.ppo_vnext_a11_terms")
AD = importlib.import_module("tasks.docking.a11_docking")
G26 = importlib.import_module("ppo_task_versions_g77s26")
M = E.M
TASK = "journal:docking"
NEW3 = ("obs_dock_motion", "dock_curriculum", "dock_danger_by_stage")
FULL = H.FULL_BASE + H.NEW_TERMS + ["--a11-rw-dock-entry", "on", "--a11-rw-astern-event", "vnext"]
B2_ON = ["--a11-obs-dock-motion", "on", "--a11-dock-curriculum", "inside", "--a11-dock-danger-by-stage", "on"]
OUT = lambda inf: 500.0     # noqa: E731
GAMMA_TICK = 0.9999


def berth_local(env, i, xy, yaw=None):
    """(x, y[, yaw - heading]) of an env-local point in row i's berth frame."""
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
    return xy, torch.atan2(2.0 * w * z, 1.0 - 2.0 * z * z), env.robot.data.root_com_vel_w.to(torch.float64)


def plan_straight(speed):
    """From the spawn along the BERTH heading (row info 'theta') at ``speed``, bow on the berth heading."""
    def f(t, info):
        th = info["theta"]
        x0, y0 = info["start"]
        return (x0 + math.cos(th) * speed * t, y0 + math.sin(th) * speed * t, th,
                math.cos(th) * speed, math.sin(th) * speed)
    return f


# ====================================================================== tables
class Tables(unittest.TestCase):
    def test_switch_tables(self):
        T = H.A11T
        self.assertEqual(A.SWITCHES["obs_dock_motion"], ("off", "on"))
        # T-20 (A11 v13) appended 'inside5'; 'off' / 'on' / 'inside' unchanged
        self.assertEqual(A.SWITCHES["dock_curriculum"], ("off", "on", "inside", "inside5", "formal"))   # + formal: T20261203-02
        self.assertEqual(A.SWITCHES["dock_danger_by_stage"], ("off", "on"))
        for name in NEW3:
            self.assertEqual(A.DEFAULTS[name], "off")                  # default = the behaviour before B2
            self.assertIn(name, A.CARRIES["docking"])
            self.assertEqual(A.FAMILY_ONLY[name], ("docking",))
            self.assertIn(name, A.ENV_SWITCHES)
            self.assertEqual(T.STAGE3_VALUES[name], A.SWITCHES[name])  # trainer CLI choices = the shared table
            self.assertEqual(T.CLI[name], "--a11-" + name.replace("_", "-"))
            for carrier in A.CARRIES:
                if carrier != "docking":
                    self.assertNotIn(name, A.CARRIES[carrier])
        self.assertIn("obs_dock_motion", A.OBS_SWITCHES)               # observation switch: the exam reproduces it
        for name in ("dock_curriculum", "dock_danger_by_stage", "rw_dock_hold"):
            self.assertNotIn(name, A.OBS_SWITCHES)                     # training only
        self.assertNotIn("dock_danger_by_stage", A.EN_ROUTE)            # a terminal-tier switch (own tiers5 rule)

    def test_evaluation_tables_match_the_trainer(self):
        for carrier in A.CARRIES:
            self.assertEqual(set(M.OBS_CARRIES[carrier]), {s for s in A.OBS_SWITCHES if s in A.CARRIES[carrier]})
        self.assertEqual(M.OBS_DEFAULTS, {k: A.DEFAULTS[k] for k in A.OBS_SWITCHES})
        self.assertEqual(M.OBS_DOCK_MOTION, A.SWITCHES["obs_dock_motion"])
        # every switch is an evaluation input or refused in an evaluation (nothing unaccounted)
        # dock reward v2b: kext_table is an evaluation IO key (a11_eval_policy_io v8: v1 forced unless the IO says bing)
        self.assertEqual(set(A.SWITCHES), set(A.OBS_SWITCHES) | set(M.TRAINING_ONLY_SWITCHES) | {"decision_hz",
                                                                                                   "kext_table"})
        for name, old in M.TRAINING_ONLY_SWITCHES.items():
            self.assertEqual(old, A.DEFAULTS[name], name)
        for name in ("rw_dock_hold", "dock_curriculum", "dock_danger_by_stage"):
            self.assertIn(name, M.TRAINING_ONLY_SWITCHES)
        self.assertIn("obs_dock_motion", M.IO_KEYS)
        self.assertIn("obs_dock_motion", M.RUN_IO_KEYS)
        self.assertEqual((A.DOCK_MOTION_DIM, M.DOCK_MOTION_DIM, G26.A11_DOCK_MOTION_DIM), (3, 3, 3))
        self.assertIn("--a11-obs-dock-motion", E.L.OPTIONAL_FLAGS)

    def test_preflight_widths_and_refusals(self):
        blk = H.preflight(TASK, "blueboat", FULL + B2_ON + ["--a11-rw-dock-hold", "on"])["a11"]
        self.assertEqual(blk["switches"]["obs_dock_motion"], "on")
        self.assertEqual(blk["switches"]["dock_curriculum"], "inside")
        self.assertEqual(blk["switches"]["dock_danger_by_stage"], "on")
        self.assertEqual(blk["obs_extra"], 5)                           # clock 2 + motion 3
        self.assertEqual(blk["stage3"]["obs_switches"]["obs_dock_motion"], "on")
        self.assertEqual((blk["rw_terminal_dangerous"], blk["code9_reward"]), (60.0, -60.0))
        self.assertEqual({k: blk["dock_danger_values"][k] for k in A.DOCK_DANGER_NAMES},
                         {"inside_and_easy": 20.0, "half": 40.0, "full": 60.0})           # the default, stated
        blk30 = H.preflight(TASK, "blueboat", FULL + B2_ON + ["--a11-dock-danger-values", "30,45,60"])["a11"]
        self.assertEqual({k: blk30["dock_danger_values"][k] for k in A.DOCK_DANGER_NAMES},
                         {"inside_and_easy": 30.0, "half": 45.0, "full": 60.0})
        self.assertEqual(blk30["dock_danger_values"]["requested"], "30,45,60")
        cfg = types.SimpleNamespace()
        H.A11T.configure(cfg, blk30)
        self.assertEqual(cfg.dock_danger_values, (30.0, 45.0, 60.0))
        self.assertIsNone(H.preflight(TASK, "blueboat", FULL + ["--a11-dock-curriculum", "inside"])["a11"]
                          ["dock_danger_values"])
        io = M.policy_io_of_plan(blk)
        self.assertEqual((io["obs_extra"], io["obs_dock_motion"], io["obs_dim"]), (5, "on", None))
        self.assertEqual(G26.a11_obs_extra({"a11": blk}), 5)
        self.assertEqual(G26.a11_obs_extra({"a11": {"switches": {"obs_clock": "on", "obs_dock_motion": "on"}}}), 5)
        self.assertEqual(H.preflight(TASK, "blueboat", ["--a11-dock-curriculum", "inside"])["a11"]["obs_extra"], 0)
        refused = {
            "motion on a hazard_nav task": ("journal:reach", ["--a11-obs-dock-motion", "on"]),
            "danger without a curriculum": (TASK, FULL + ["--a11-dock-danger-by-stage", "on"]),
            "danger without tiers5": (TASK, ["--a11-dock-curriculum", "inside", "--a11-dock-danger-by-stage", "on"]),
            "danger with dangerous 80": (TASK, FULL + B2_ON + ["--a11-rw-dangerous", "80"]),
            "curriculum on station keeping": ("journal:station_keeping", ["--a11-dock-curriculum", "inside"]),
            "danger values without the switch": (TASK, FULL + ["--a11-dock-curriculum", "inside",
                                                               "--a11-dock-danger-values", "30,45,60"]),
            "danger values full != dangerous": (TASK, FULL + B2_ON + ["--a11-dock-danger-values", "30,45,50"]),
            "danger values two numbers": (TASK, FULL + B2_ON + ["--a11-dock-danger-values", "30,45"]),
            "danger values not positive": (TASK, FULL + B2_ON + ["--a11-dock-danger-values", "0,45,60"]),
        }
        for label, (task, args) in refused.items():
            with self.assertRaises(H.T.TrainingRefusal, msg=label):
                H.preflight(task, "blueboat", args)

    def test_docking_width_check(self):
        """scripts/ppo_task_versions_g77s26: docking width = 44 (reward version 3) + the plan's A11 numbers."""
        blk = {"carrier": "docking", "values": {"docking_reward_version": 3}, "tied_fields": {}}

        def base(width):
            return types.SimpleNamespace(cfg=types.SimpleNamespace(docking_reward_version=3), _jd_reward_version=3,
                                         single_observation_space={"policy": H.FakeBox(shape=(width,))})
        G26.Installed(base(49), blk, a11_obs_extra=5)
        for wrong in (46, 47, 48):
            with self.assertRaises(G26.G77S26Error):
                G26.Installed(base(wrong), blk, a11_obs_extra=5)


# ====================================================================== pure geometry / mix
class Geometry(unittest.TestCase):
    def test_inside_pose_and_speed(self):
        grid = (0.0, 0.25, 0.5, 0.75, 1.0 - 1e-12)
        for heading, scale in ((0.0, 1.0), (1.1, 1.0), (-2.4, 4.478)):
            centre = (3.0, -2.0)
            for ux in grid:
                for uy in grid:
                    for uw in grid:
                        (x, y), a = AD.inside_pose(centre, heading, scale, ux, uy, uw)
                        c, s = math.cos(heading), math.sin(heading)
                        xl = c * (x - centre[0]) + s * (y - centre[1])
                        yl = -s * (x - centre[0]) + c * (y - centre[1])
                        self.assertGreaterEqual(xl, -3.0 * scale - 1e-9)
                        self.assertLessEqual(xl, -1.5 * scale + 1e-9)
                        self.assertLessEqual(abs(yl), 0.2 * scale + 1e-9)
                        self.assertLessEqual(abs(math.remainder(a - heading, 2 * math.pi)),
                                             math.radians(8.0) + 1e-12)
        (x, y), a = AD.inside_pose((0.0, 0.0), 0.0, 1.0, 0.0, 0.5, 0.5)
        self.assertEqual(((x, y), a), ((-3.0, 0.0), 0.0))
        (x, y), a = AD.inside_pose((0.0, 0.0), 0.0, 1.0, 1.0, 1.0, 1.0)
        self.assertAlmostEqual(x, -1.5)
        self.assertAlmostEqual(y, 0.2)
        self.assertAlmostEqual(a, math.radians(8.0))
        self.assertEqual((AD.inside_speed(0.0), AD.inside_speed(1.0)), (0.3, 0.6))

    def test_mixes(self):
        self.assertEqual(AD.CURR_MIX, ((0.8, 0.0, 0.2), (0.2, 0.6, 0.2), (0.0, 0.2, 0.8)))   # 'on' unchanged
        self.assertEqual([AD.curriculum_kind(u, 0) for u in (0.1, 0.79, 0.81)], [0, 0, 2])
        want = [{AD.KIND_INSIDE: 0.8, AD.KIND_FULL: 0.2},
                {AD.KIND_EASY: 0.6, AD.KIND_INSIDE: 0.2, AD.KIND_FULL: 0.2},
                {AD.KIND_HALF: 0.6, AD.KIND_EASY: 0.2, AD.KIND_FULL: 0.2},
                {AD.KIND_FULL: 0.8, AD.KIND_HALF: 0.2}]
        n = 20000
        for stage, shares in enumerate(want):
            self.assertAlmostEqual(sum(s for _, s in AD.CURR_MIX_INSIDE[stage]), 1.0, places=12)
            counts = {}
            for j in range(n):
                k = AD.curriculum_kind_inside((j + 0.5) / n, stage)
                counts[k] = counts.get(k, 0) + 1
            self.assertEqual(set(counts), set(shares))
            for k, s in shares.items():
                self.assertAlmostEqual(counts[k] / n, s, places=3)
            self.assertEqual(AD.curriculum_kind_inside(1.0 - 1e-15, stage), AD.CURR_MIX_INSIDE[stage][-1][0])
        self.assertEqual(AD.CURR_OWN_INSIDE, (AD.KIND_INSIDE, AD.KIND_EASY, AD.KIND_HALF, AD.KIND_FULL))
        self.assertEqual(AD.DANGER_BY_KIND, {AD.KIND_INSIDE: 20.0, AD.KIND_EASY: 20.0, AD.KIND_HALF: 40.0,
                                             AD.KIND_FULL: 60.0})


# ====================================================================== discounted-return intervals per start kind
def intervals(danger, cap_total, kept_event=0.0, floor=0.8):
    """Conservative discounted-return interval per tier (spec 4 convention, SPEC_INTERVALS: tier R discounted by
    gamma^N in [floor, 1] (gamma = 0.8 ** (1 / N_max)), minus at most ``cap_total`` en-route charges; progress with
    claw-back sums to 0; ``kept_event`` = the spec-17 long-astern event a success tier keeps (refunded otherwise))."""
    out = {}
    for tier, value in (("on_time", 60.0), ("late", 35.0), ("safe_failure", -5.0), ("abnormal_timeout", -25.0),
                        ("dangerous", -float(danger))):
        lo, hi = sorted((value, floor * value))
        kept = kept_event if tier in ("on_time", "late") else 0.0
        out[tier] = (lo - cap_total - kept, hi)
    return out


class Returns(unittest.TestCase):
    def test_spec_convention_matches_the_shared_intervals(self):
        got = intervals(60.0, TM.CAP_TOTAL)
        self.assertEqual(set(got), set(H.SPEC_INTERVALS))
        for tier, (lo, hi) in H.SPEC_INTERVALS.items():
            self.assertAlmostEqual(got[tier][0], lo, places=9)
            self.assertAlmostEqual(got[tier][1], hi, places=9)

    def test_tier_intervals_by_start_kind(self):
        """Both candidate size sets (20/40/60, 30/45/60): on time stays the highest tier at every start kind and the
        dangerous tier never rises above safe failure; it is strictly the lowest at the full start (60); the other
        overlaps are printed (owner decision, R/RESULT_B2_dock_code_20261201.md)."""
        docking_caps = TM.CAPS["time"] + TM.CAPS["obstacle"] + TM.CAPS["astern"] + TM.CAPS["circle"] \
            + TM.CAPS["dock_entry"]                                   # the 42pc docking switch set: 8
        rows = []
        for values in ((20.0, 40.0, 60.0), (30.0, 45.0, 60.0)):
            table = AD.danger_by_kind(values)
            rows.extend(self.kind_rows(table, docking_caps, values))
        print("\n  tier intervals by start kind (raw points): sizes, caps, kind, danger, then [lo, hi] of on time / late "
              "/ safe failure / abnormal timeout / dangerous; overlaps")
        for r in rows:
            print("  " + r)

    def kind_rows(self, table, docking_caps, values):
        rows = []
        for label, cap in (("spec cap 11", TM.CAP_TOTAL), ("docking cap 8", docking_caps)):
            for kind in (AD.KIND_INSIDE, AD.KIND_EASY, AD.KIND_HALF, AD.KIND_FULL):
                d = table[kind]
                iv = intervals(d, cap)
                order = ("on_time", "late", "safe_failure", "abnormal_timeout", "dangerous")
                overlaps = ["%s/%s" % (a, b) for j, a in enumerate(order) for b in order[j + 1:]
                            if iv[a][0] < iv[b][1] - 1e-9 and iv[b][0] < iv[a][1] - 1e-9]
                rows.append("%s %-13s %-22s %4.0f  %s  overlaps: %s" % (
                    "/".join("%g" % v for v in values), label, AD.KIND_NAMES[kind], d,
                    "  ".join("[%6.1f, %6.1f]" % iv[t] for t in order), ", ".join(overlaps) or "none"))
                self.assertGreater(iv["on_time"][0], max(iv[t][1] for t in order[1:]), (label, kind))
                self.assertLessEqual(iv["dangerous"][1], iv["safe_failure"][0] + 1e-9, (label, kind))
                if d == 60.0:
                    self.assertGreater(iv["abnormal_timeout"][0], iv["dangerous"][1])
        return rows

    def test_event_kept_and_gpt_examples(self):
        """With the spec-17 event kept on success (cap 30) on time stays above every failure tier; the GPT 12-01 example
        trajectories (44 s, 10 Hz) for every dangerous size of both candidate sets."""
        for cap in (TM.CAP_TOTAL, 8.0):
            iv = intervals(20.0, cap, kept_event=TM.ASTERN_EVENT_CAP)
            self.assertGreater(iv["on_time"][0], iv["safe_failure"][1])
        g = 0.8 ** (1.0 / 440.0)

        def tc(m):
            return (2.0 / 440.0) * (1.0 - g ** m) / (1.0 - g)
        for d in (20.0, 30.0, 40.0, 45.0, 60.0):
            crash = -(d + 1.0) * g ** 79 - tc(80)
            park = -5.0 * g ** 439 - tc(440)
            success = 60.0 * g ** 144 - tc(95)
            astern_abnormal = -25.0 * g ** 439 - tc(440)
            self.assertGreater(success, park)
            self.assertGreater(park, crash)
            print("\n  GPT example, danger %2.0f: success %.2f, park %.2f, long-astern timeout %.2f, crash at the "
                  "mouth %.2f" % (d, success, park, astern_abnormal, crash), end="")


# ====================================================================== the real env (CPU harness)
def env_with(attrs, n):
    return TD.make_env(dict(attrs), n)


class InsideStarts(unittest.TestCase):
    ATTRS = {"dock_curriculum": "inside"}

    def test_off_and_on_unchanged(self):
        env = env_with({}, 4)
        env.reset()
        self.assertIsNone(env._a11)
        env = env_with({"dock_curriculum": "on"}, 8)
        env.reset()
        a = env._a11
        self.assertFalse(a.inside_mode)
        self.assertEqual(a.curr_starts, [sum(1 for k in a.row_kind if k == j) for j in range(3)])
        self.assertFalse(bool(env._jd_oracle.entered.any()))
        xy, yaw, vel = spawn(env)
        self.assertEqual(float(vel.abs().max()), 0.0)
        # 'on' draws exactly as c25267d: 3 uniforms per row from the generator seeded seed + 120101 (the last batch of
        # however many full resets ran)
        batches = sum(a.curr_starts) // 8
        self.assertEqual(sum(a.curr_starts), 8 * batches)
        g = torch.Generator(device="cpu")
        g.manual_seed(int(env.cfg.seed) + 120101)
        for _ in range(batches):
            draws = torch.rand((8, 3), generator=g).tolist()
        for i in range(8):
            kind = AD.curriculum_kind(draws[i][0], 0)
            self.assertEqual(a.row_kind[i], kind)
            self.assertEqual(int(a.segment[i]), 2 if kind == AD.KIND_EASY else 1)   # the easy-start fix, 'on' too
            if kind == AD.KIND_FULL:
                s = env._jd_scenarios[i]
                self.assertAlmostEqual(float(xy[i, 0]), s.start_xy[0], places=4)
                continue
            b = env._jd_scenarios[i].berth
            (x, y), w = AD.curriculum_pose(kind, b["center_xy"], float(env._jd_heading[i]), float(b["opening_x_m"]),
                                           env._jd_scale, draws[i][1], draws[i][2])
            self.assertAlmostEqual(float(xy[i, 0]), x, places=4)
            self.assertAlmostEqual(float(xy[i, 1]), y, places=4)
        self.assertIsNone(a.summary()["docking"]["curriculum"].get("mix"))

    def test_inside_starts_stage0(self):
        n = 8
        env = env_with(self.ATTRS, n)
        env.reset()
        a = env._a11
        self.assertTrue(a.inside_mode)
        seen = {}
        for rep in range(6):
            if rep:
                env._reset_idx(torch.arange(n))
            xy, yaw, vel = spawn(env)
            for i in range(n):
                kind = a.row_kind[i]
                seen[kind] = seen.get(kind, 0) + 1
                self.assertIn(kind, (AD.KIND_INSIDE, AD.KIND_FULL))
                if kind != AD.KIND_INSIDE:
                    self.assertFalse(bool(env._jd_oracle.entered[i]))
                    self.assertEqual(float(vel[i].abs().max()), 0.0)
                    continue
                s = env._jd_scale
                xl, yl, dyaw = berth_local(env, i, xy[i], yaw[i])
                self.assertGreaterEqual(xl, -3.0 * s - 1e-4)
                self.assertLessEqual(xl, -1.5 * s + 1e-4)
                self.assertLessEqual(abs(yl), 0.2 * s + 1e-4)
                self.assertLessEqual(abs(dyaw), math.radians(8.0) + 1e-5)
                # inward surge along the bow, 0.3 .. 0.6 m/s, no sway, no yaw rate
                speed = math.hypot(float(vel[i, 0]), float(vel[i, 1]))
                self.assertGreaterEqual(speed, 0.3 - 1e-6)
                self.assertLessEqual(speed, 0.6 + 1e-6)
                self.assertAlmostEqual(float(vel[i, 0]), speed * math.cos(float(yaw[i])), places=5)
                self.assertAlmostEqual(float(vel[i, 1]), speed * math.sin(float(yaw[i])), places=5)
                h = float(env._jd_heading[i])
                self.assertGreater(float(vel[i, 0]) * math.cos(h) + float(vel[i, 1]) * math.sin(h), 0.29)
                self.assertEqual(float(vel[i, 2:].abs().max()), 0.0)
                # the legal-entry latch at t = 0 on the referee and the estimate twin
                self.assertTrue(bool(env._jd_oracle.entered[i]) and bool(env._jd_oracle.has_entry[i]))
                self.assertEqual(float(env._jd_oracle.entry_time[i]), 0.0)
                if env._jd_memory is not None:
                    self.assertTrue(bool(env._jd_memory.entered[i]) and bool(env._jd_memory.has_entry[i]))
                # spawned clear of the berth walls; progress route start -> centre on the inner segment
                self.assertGreater(float(env._jd_last_clear[i]), 0.05)
                self.assertEqual(int(a.segment[i]), 2)
                self.assertTrue(torch.equal(a.waypoints[i, 1], a.waypoints[i, 0]))
                self.assertLess(float(a.price[i]), 0.25)
                self.assertGreaterEqual(float(a.bow_prev[i]), float(a.berth_opening[i]))   # never an entry charge
        self.assertGreater(seen.get(AD.KIND_INSIDE, 0), 0)
        self.assertGreater(seen.get(AD.KIND_FULL, 0), 0)
        summ = a.summary()["docking"]["curriculum"]
        self.assertEqual(summ["mode"], "inside")
        self.assertEqual(sum(summ["starts_by_kind"]), 6 * n)
        print("\n  stage 0 starts over 6 x %d resets: %s" % (n, {AD.KIND_NAMES[k]: v for k, v in seen.items()}))

    def test_every_stage_mix_and_easy_latch(self):
        n = 8
        env = env_with(self.ATTRS, n)
        env.reset()
        a = env._a11
        for stage in range(4):
            a.curr_stage = stage
            allowed = {k for k, _ in AD.CURR_MIX_INSIDE[stage]}
            for _ in range(4):
                env._reset_idx(torch.arange(n))
                xy, yaw, vel = spawn(env)
                for i in range(n):
                    kind = a.row_kind[i]
                    self.assertIn(kind, allowed, (stage, kind))
                    latched = bool(env._jd_oracle.entered[i])
                    self.assertEqual(latched, kind == AD.KIND_INSIDE)
                    self.assertEqual(int(a.segment[i]), 2 if kind in (AD.KIND_INSIDE, AD.KIND_EASY) else 1)
                    if kind == AD.KIND_EASY:
                        xl, yl = berth_local(env, i, xy[i])
                        b = env._jd_scenarios[i].berth
                        self.assertAlmostEqual(xl, float(b["opening_x_m"]) - 2.0 * env._jd_scale, places=4)
                        self.assertLessEqual(abs(yl), 0.25 * env._jd_scale + 1e-4)
                        self.assertLess(float(a.bow_prev[i]), float(a.berth_opening[i]))   # the entry charge waits
                    if kind == AD.KIND_HALF:
                        xl, _ = berth_local(env, i, xy[i])
                        self.assertAlmostEqual(xl, -13.0 * env._jd_scale, places=4)
                        self.assertLess(float(a.bow_prev[i]), float(a.berth_opening[i]))

    def test_promotion_bookkeeping(self):
        env = env_with(self.ATTRS, 2)
        env.reset()
        a = env._a11
        sc = env._jd_scenarios[0]
        start0 = torch.tensor([list(sc.start_xy)], dtype=torch.float64)
        yaw0 = torch.tensor([float(sc.start_heading_rad)], dtype=torch.float64)
        finished = 0

        def finish(kind, ok):
            nonlocal finished
            a.row_kind[0] = kind
            env.journal_episode_results[0] = {"task_episode": int(env._jd_task_episode[0]) - 1,
                                              "episode_success": ok, "time_to_success": 0.5 if ok else None}
            a.curriculum_starts([0], start0, yaw0, [sc.berth], [float(env._jd_heading[0])])
            finished += 1
        for stage in range(3):
            own = AD.CURR_OWN_INSIDE[stage]
            other = AD.KIND_FULL if own != AD.KIND_FULL else AD.KIND_HALF
            for _ in range(200):
                finish(other, True)                     # another kind's successes never promote
            self.assertEqual(a.curr_stage, stage)
            for j in range(128):
                finish(own, j % 64 >= 16)               # 48 of each 64 on time: exactly the pass mark
            self.assertEqual(a.curr_stage, stage + 1)
            p = a.curr_promotions[-1]
            self.assertEqual((p["to_stage"], p["own_kind"], p["finished_episodes"]),
                             (stage + 1, AD.KIND_NAMES[own], finished))
        for j in range(256):
            finish(AD.KIND_FULL, True)
        self.assertEqual(a.curr_stage, 3)                # the last stage never promotes
        self.assertEqual(len(a.curr_promotions), 3)
        # 47 of 64 is not enough
        env2 = env_with(self.ATTRS, 2)
        env2.reset()
        a2 = env2._a11
        for j in range(128):
            a2.row_kind[0] = AD.KIND_INSIDE
            env2.journal_episode_results[0] = {"task_episode": int(env2._jd_task_episode[0]) - 1,
                                               "episode_success": j % 64 >= 17, "time_to_success": 0.5}
            a2.curriculum_starts([0], start0, yaw0, [sc.berth], [float(env2._jd_heading[0])])
        self.assertEqual(a2.curr_stage, 0)
        summ = a.summary()["docking"]["curriculum"]
        print("\n  promotions: %s" % json.dumps(summ["promotions"]))


class PromoteOn(unittest.TestCase):
    """Owner 2026-12-01 evening: dock_promote_on on_time (default) | success (on time OR late), threshold unchanged."""

    def test_tables_plan_and_refusals(self):
        self.assertEqual(A.SWITCHES["dock_promote_on"], ("on_time", "success"))
        self.assertEqual(A.DEFAULTS["dock_promote_on"], "on_time")
        self.assertIn("dock_promote_on", A.CARRIES["docking"])
        self.assertEqual(A.FAMILY_ONLY["dock_promote_on"], ("docking",))
        self.assertNotIn("dock_promote_on", A.OBS_SWITCHES)
        self.assertEqual(M.TRAINING_ONLY_SWITCHES["dock_promote_on"], "on_time")
        self.assertEqual(H.A11T.STAGE3_VALUES["dock_promote_on"], A.SWITCHES["dock_promote_on"])
        self.assertEqual(H.A11T.CLI["dock_promote_on"], "--a11-dock-promote-on")
        blk = H.preflight(TASK, "blueboat", FULL + B2_ON + ["--a11-dock-promote-on", "success"])["a11"]
        self.assertEqual(blk["switches"]["dock_promote_on"], "success")             # the plan states the rule
        cfg = types.SimpleNamespace()
        H.A11T.configure(cfg, blk)
        self.assertEqual(cfg.dock_promote_on, "success")
        self.assertEqual(H.preflight(TASK, "blueboat", FULL + B2_ON)["a11"]["switches"]["dock_promote_on"], "on_time")
        for task, args in ((TASK, FULL + ["--a11-dock-promote-on", "success"]),            # no curriculum
                           ("journal:station_keeping", ["--a11-dock-promote-on", "success"])):
            with self.assertRaises(H.T.TrainingRefusal, msg=str(args)):
                H.preflight(task, "blueboat", args)
        with self.assertRaises(A.A11Error):
            env_with({"dock_promote_on": "success"}, 2)
        cfg = TD.make_cfg(2)
        cfg.dock_promote_on = "success"
        with self.assertRaises(M.A11EvalError):                                      # never in an evaluation
            M.configure_cfg(cfg, M.policy_io("on", 10, task=TASK))

    def drive(self, attrs, outcomes):
        """Feed finished episodes (kind, 'on_time' | 'late' | 'fail') through curriculum_starts; returns the state."""
        env = env_with(attrs, 2)
        env.reset()
        a = env._a11
        sc = env._jd_scenarios[0]
        start0 = torch.tensor([list(sc.start_xy)], dtype=torch.float64)
        yaw0 = torch.tensor([float(sc.start_heading_rad)], dtype=torch.float64)
        std = float(a.standard[0])
        draws = []
        for kind, how in outcomes:
            a.row_kind[0] = kind
            env.journal_episode_results[0] = {
                "task_episode": int(env._jd_task_episode[0]) - 1, "episode_success": how != "fail",
                "time_to_success": None if how == "fail" else (0.5 * std if how == "on_time" else std + 1.5)}
            start, yaw, speed = a.curriculum_starts([0], start0, yaw0, [sc.berth], [float(env._jd_heading[0])])
            draws.append((a.row_kind[0], float(start[0, 0]), float(start[0, 1]), float(yaw[0]), float(speed[0])))
        return a, draws

    def test_promotion_by_rule(self):
        inside, easy = AD.KIND_INSIDE, AD.KIND_EASY
        late = [(inside, "late")] * 128
        # 64-blocks of 24 on time + 24 late + 16 failures: 48 successes, 24 on time
        mixed = [(inside, "on_time" if j % 64 < 24 else ("late" if j % 64 < 48 else "fail")) for j in range(128)]
        base = {"dock_curriculum": "inside"}
        for outcomes, want_on_time, want_success in ((late, 0, 1), (mixed, 0, 1),
                                                     ([(inside, "on_time")] * 128, 1, 1),
                                                     ([(inside, "late")] * 127, 0, 0)):
            a0, _ = self.drive(dict(base), outcomes)
            a1, _ = self.drive(dict(base, dock_promote_on="success"), outcomes)
            self.assertEqual((a0.curr_stage, a1.curr_stage), (want_on_time, want_success))
        # success mode: the next stage's own kind (easy) promotes on late successes as well
        a1, _ = self.drive(dict(base, dock_promote_on="success"), late + [(easy, "late")] * 128)
        self.assertEqual(a1.curr_stage, 2)
        self.assertEqual([p["promote_on"] for p in a1.curr_promotions], ["success", "success"])
        summ = a1.summary()["docking"]["curriculum"]
        self.assertEqual(summ["promote_on"], "success")
        self.assertIn("successes (on time or late)", summ["rule"])
        self.assertEqual(summ["success_by_kind"][inside], [128, 128])
        self.assertEqual(summ["on_time_by_kind"][inside], [0, 128])                 # kept, on time only
        self.assertEqual(summ["success_by_kind"][easy], [128, 128])
        a0, _ = self.drive(dict(base), mixed)
        summ0 = a0.summary()["docking"]["curriculum"]
        self.assertEqual((summ0["promote_on"], summ0["on_time_by_kind"][inside], summ0["success_by_kind"][inside]),
                         ("on_time", [48, 128], [96, 128]))
        self.assertIn("48 on time", summ0["rule"])

    def test_default_is_the_rule_before(self):
        """Default (absent) = explicit on_time: the same stages, promotions and start draws, step for step, in both
        curriculum modes (the on-time history and the promotion test are the ones before the switch)."""
        seq = []
        for j in range(400):
            kind = (AD.KIND_INSIDE, AD.KIND_EASY, AD.KIND_FULL, AD.KIND_HALF)[j % 4] if j % 3 else AD.KIND_INSIDE
            seq.append((kind, ("on_time", "late", "fail")[(j * 7) % 3]))
        seq += [(AD.KIND_INSIDE, "on_time")] * 128 + [(AD.KIND_EASY, "on_time")] * 128
        for mode in ("on", "inside"):
            s = [(k if mode == "inside" else min(k, AD.KIND_FULL), how) for k, how in seq]
            if mode == "on":
                s += [(AD.KIND_EASY, "on_time")] * 128
            a0, d0 = self.drive({"dock_curriculum": mode}, s)
            a1, d1 = self.drive({"dock_curriculum": mode, "dock_promote_on": "on_time"}, s)
            self.assertEqual(d0, d1)
            self.assertEqual(a0.curr_promotions, a1.curr_promotions)
            self.assertEqual((a0.curr_stage, a0.curr_history), (a1.curr_stage, a1.curr_history))
            self.assertGreaterEqual(a0.curr_stage, 1)


class DockMotionObservation(unittest.TestCase):
    def test_numbers_order_and_signs(self):
        n = 4
        plans = [plan_straight(1.2), H.plan_astern(5.0, speed=0.3), H.plan_spin(1.0), H.plan_stay()]
        obs = {}
        envs = {}
        for label, attrs in (("clock", {"obs_clock": "on"}), ("motion", {"obs_clock": "on", "obs_dock_motion": "on"})):
            env = env_with(attrs, n)
            E.ScriptYawRate(env, plans, TD.info)
            env.reset()
            rows = []
            for _ in range(30):
                rows.append(env.step(torch.zeros(n, 2))[0]["policy"].clone())
            obs[label], envs[label] = rows, env
        env = envs["motion"]
        a = env._a11
        self.assertEqual(int(obs["clock"][-1].shape[-1]), 46)
        self.assertEqual(int(obs["motion"][-1].shape[-1]), 49)
        for k in range(30):                             # order: native 44, clock 2 unchanged, motion appended last
            self.assertTrue(E.same(obs["clock"][k], obs["motion"][k][:, :46]), k)
        est = env.journal_estimate.velocity.to(torch.float64)
        u, r = a.top_speed, float(a.constants["r_max_rps"])
        self.assertEqual(u, A.top_speed_mps(env.cfg.vehicle))
        want = torch.stack((torch.clamp(est[:, 0] / u, -1, 1), torch.clamp(est[:, 1] / u, -1, 1),
                            torch.clamp(est[:, 2] / r, -1, 1)), -1)
        got = obs["motion"][-1][:, 46:49].to(torch.float64)
        self.assertTrue(torch.allclose(got, want, atol=1e-6), (got, want))
        # the truth in body axes (calm: the estimate is the truth) and the signs: ahead +, astern -
        pose = env.robot.data.root_link_pose_w.to(torch.float64)
        w, z = pose[:, 3], pose[:, 6]
        yaw = torch.atan2(2 * w * z, 1 - 2 * z * z)
        v = env.robot.data.root_com_vel_w.to(torch.float64)
        surge = torch.cos(yaw) * v[:, 0] + torch.sin(yaw) * v[:, 1]
        sway = -torch.sin(yaw) * v[:, 0] + torch.cos(yaw) * v[:, 1]
        self.assertTrue(torch.allclose(got[:, 0], torch.clamp(surge / u, -1, 1), atol=1e-4))
        self.assertTrue(torch.allclose(got[:, 1], torch.clamp(sway / u, -1, 1), atol=1e-4))
        self.assertAlmostEqual(float(got[0, 0]), 1.2 / u, places=4)
        self.assertAlmostEqual(float(got[1, 0]), -0.3 / u, places=4)
        self.assertAlmostEqual(float(got[2, 2]), min(1.0, 1.0 / r), places=3)
        self.assertEqual([float(v) for v in got[3]], [0.0, 0.0, 0.0])
        self.assertTrue(a.summary()["docking"]["obs_dock_motion"]["order"] == "after the clock")
        print("\n  obs_dock_motion: U_top %.3f m/s, r_max %.3f rad/s; ahead 1.2 m/s -> %.4f, astern 0.3 m/s -> %.4f, "
              "spin 1 rad/s -> %.4f" % (u, r, float(got[0, 0]), float(got[1, 0]), float(got[2, 2])))


class DangerByStage(unittest.TestCase):
    def test_terminal_value_by_start_kind(self):
        self.run_values(None, AD.DANGER_BY_KIND)                                   # the default 20 / 40 / 60
        self.run_values((30.0, 45.0, 60.0), {AD.KIND_INSIDE: 30.0, AD.KIND_EASY: 30.0, AD.KIND_HALF: 45.0,
                                             AD.KIND_FULL: 60.0})

    def run_values(self, values, table):
        n = 4
        kinds = [AD.KIND_INSIDE, AD.KIND_EASY, AD.KIND_HALF, AD.KIND_FULL]
        out = {}
        for label in ("off", "on"):
            attrs = {"rw_terminal": "tiers5", "dock_curriculum": "inside", "dock_danger_by_stage": label}
            if values is not None:
                attrs[A.DOCK_DANGER_FIELD] = values
            env = env_with(attrs, n)
            H.Script(env, [H.plan_out_at(30, OUT)] * n, TD.info)
            env.reset()
            a = env._a11
            for i, k in enumerate(kinds):
                a.row_kind[i] = k
            rewards = []
            done_at = [None] * n
            for t in range(200):
                _, r, te, tr, _ = env.step(torch.zeros(n, 2))
                rewards.append(r.double().clone())
                for i in range(n):
                    if done_at[i] is None and bool(te[i] | tr[i]):
                        done_at[i] = t
                if all(d is not None for d in done_at):
                    break
            outcome = [dict(o) for o in a.last_outcome]
            out[label] = (torch.stack(rewards), done_at, outcome, a)
        r0, d0, o0, a0 = out["off"]
        r1, d1, o1, a1 = out["on"]
        self.assertEqual(d0, d1)
        for i, k in enumerate(kinds):
            self.assertEqual((o0[i]["tier"], o1[i]["tier"]), ("dangerous", "dangerous"))
            self.assertEqual(o0[i]["value"], -60.0)
            self.assertEqual(o1[i]["value"], -table[k])
            self.assertEqual(o1[i]["start_kind"], AD.KIND_NAMES[k])
            diff = r1[:, i] - r0[:, i]
            self.assertAlmostEqual(float(diff[d0[i]]), 60.0 - table[k], places=4)
            self.assertAlmostEqual(float(diff.abs().sum() - abs(diff[d0[i]])), 0.0, places=6)   # nothing else moves
        self.assertEqual(a1.dangerous, 60.0)                       # the plan / Installed check value stays 60
        tiers = a1.summary()["docking"]["curriculum"]["tiers_by_kind"]
        self.assertEqual([tiers[k]["dangerous"] for k in kinds], [1, 1, 1, 1])
        summ = a1.summary()["docking"]["danger_by_stage"]
        self.assertIn("code9_replacement", summ)
        self.assertEqual(summ["values"], [table[AD.KIND_INSIDE], table[AD.KIND_HALF], table[AD.KIND_FULL]])
        print("\n  dangerous tier paid (raw): %s" % {AD.KIND_NAMES[k]: o1[i]["value"] for i, k in enumerate(kinds)})

    def test_env_refuses_bad_combinations(self):
        for attrs in ({"rw_terminal": "tiers5", "dock_danger_by_stage": "on"},
                      {"dock_curriculum": "inside", "dock_danger_by_stage": "on"},
                      {"rw_terminal": "tiers5", "dock_curriculum": "inside", "dock_danger_by_stage": "on",
                       A.DANGEROUS_FIELD: 80.0},
                      {"rw_terminal": "tiers5", "dock_curriculum": "inside", "dock_danger_by_stage": "on",
                       A.DOCK_DANGER_FIELD: (20.0, 40.0, 50.0)},
                      {"rw_terminal": "tiers5", "dock_curriculum": "inside", "dock_danger_by_stage": "on",
                       A.DOCK_DANGER_FIELD: (20.0, 40.0)}):
            with self.assertRaises(A.A11Error, msg=str(attrs)):
                env_with(attrs, 2)


# ====================================================================== c25267d mouth gates under curriculum starts
class MouthGates(unittest.TestCase):
    """Taskbook B2 check: the 'first entry charge' (through the aperture) and the 'inner segment only inside the
    mouth's lateral band' rules of c25267d, under the curriculum starts."""

    def run_straight(self, mode, kinds_wanted, ticks=360, speed=1.2):
        n = 8
        attrs = {"dock_curriculum": mode, "rw_progress_amp": "vnext", A.PROGRESS_GAMMA_FIELD: GAMMA_TICK,
                 "rw_terminal": "tiers5", "rw_dock_entry": "on"}
        env = env_with(attrs, n)
        H.Script(env, [plan_straight(speed)] * n, TD.info)
        a = env._a11
        if mode == "inside":
            a.curr_stage = 1                                  # easy 60 / inside 20 / full 20 (before the reset)
        env.reset()
        rows = [i for i in range(n) if a.row_kind[i] in kinds_wanted]
        first = {i: {"kind": a.row_kind[i], "y0": berth_local(env, i, spawn(env)[0][i])[1], "p": [], "seg": [],
                     "charged": None, "entry_speed": None, "done": False} for i in rows}
        for _ in range(ticks):
            _, _, te, tr, _ = env.step(torch.zeros(n, 2))
            for i in rows:
                rec = first[i]
                if rec["done"]:
                    continue
                if bool(te[i] | tr[i]):
                    rec["done"] = True
                    continue
                rec["p"].append(float(a.p_now[i]))
                rec["seg"].append(int(a.segment[i]))
                rec["charged"] = bool(a.entry_charged[i])
                rec["entry_speed"] = float(a.entry_speed[i])
        return env, first

    def test_on_mode_easy_start_straight_in(self):
        """'on' (fixed after 3557c6d; at c25267d / 3557c6d an easy start that drove straight in never latched the
        inner segment and its path progress stayed 0.0000, 7 of 7 rows): the easy start is latched to the inner
        segment at the reset and its path progress rises monotonically; the entry charge fires once, through the
        aperture."""
        env, first = self.run_straight("on", (AD.KIND_EASY,))
        self.assertTrue(first)
        lines = []
        for i, rec in first.items():
            pmax = max(rec["p"]) if rec["p"] else 0.0
            lines.append("row %d y0 %+.3f: segment %s, max p %.4f, entry charged %s at %.2f m/s"
                         % (i, rec["y0"], sorted(set(rec["seg"])), pmax, rec["charged"], rec["entry_speed"]))
            self.assertTrue(rec["charged"])
            self.assertAlmostEqual(rec["entry_speed"], 1.2, places=3)
            self.assertEqual(set(rec["seg"]), {2})
            self.assertGreater(pmax, 0.2)
            self.assertTrue(all(b >= a - 1e-5 for a, b in zip(rec["p"], rec["p"][1:])))
        print("\n  'on' easy starts straight in:\n    " + "\n    ".join(lines))

    def test_inside_mode_easy_and_inside_starts(self):
        env, first = self.run_straight("inside", (AD.KIND_EASY, AD.KIND_INSIDE), speed=1.0)
        self.assertTrue(any(r["kind"] == AD.KIND_EASY for r in first.values()))
        lines = []
        for i, rec in first.items():
            pmax = max(rec["p"]) if rec["p"] else 0.0
            lines.append("row %d %s y0 %+.3f: segment %s, max p %.4f, entry charged %s"
                         % (i, AD.KIND_NAMES[rec["kind"]], rec["y0"], sorted(set(rec["seg"])), pmax, rec["charged"]))
            self.assertEqual(set(rec["seg"]), {2})
            if rec["kind"] == AD.KIND_EASY:
                self.assertTrue(rec["charged"])
                self.assertGreater(pmax, 0.2)
            else:
                self.assertFalse(rec["charged"])                  # inside: already past the mouth, never charged
                self.assertGreater(pmax, 0.0)
            # monotone inward (up to ~1e-6 at the first ticks: the nearest point switches from the short lateral first
            # segment to the inner one; Phi = 20 p moves by < 1e-4 there)
            self.assertTrue(all(b >= a - 1e-5 for a, b in zip(rec["p"], rec["p"][1:])))
        print("\n  'inside' easy / inside starts straight in:\n    " + "\n    ".join(lines))


# ====================================================================== the evaluation side
OBS_M = ["--a11-obs-speed-norm", "vessel_top", "--a11-obs-dock-motion", "on"]
TRAIN_M = ["--a11-obs-clock", "on", "--a11-gamma-rule", "vnext", "--a11-decision-hz", "10",
           "--budget-timesteps", "16000"] + OBS_M
FLAGS_M = ["--a11-obs-clock", "on", "--a11-decision-hz", "10"] + OBS_M
TRAIN_FULL = (["--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext",
               "--a11-decision-hz", "10", "--budget-timesteps", "16000"] + H.NEW_TERMS
              + ["--a11-rw-dock-entry", "on", "--a11-rw-dock-hold", "on", "--a11-rw-astern-event", "vnext"] + OBS_M)
FAM = E.Family(TASK, TD.make_cfg, lambda cfg: D.docking_env.DockingEnv(cfg),
               lambda n: ([H.plan_path(lambda inf: inf["route"], lambda inf, length: 1.2), H.plan_spin(1.0),
                           H.plan_astern(5.0, speed=0.3), H.plan_out_at(40, OUT)] * n)[:n],
               lambda env, i: {"route": TD.info(env, i)["route"]})


class Evaluation(unittest.TestCase):
    def test_trainer_equals_evaluation(self):
        rep = E.observation_equality(self, FAM, TRAIN_M, FLAGS_M, steps=150)
        self.assertEqual((rep["base"], rep["obs_dim"]), (44, 49))
        rep2 = E.observation_equality(self, FAM, TRAIN_FULL, FLAGS_M, steps=150)
        self.assertEqual(rep2["obs_dim"], 49)
        print("\n  " + json.dumps(rep, sort_keys=True))

    def test_every_observation_switch_is_seen(self):
        wrong = E.one_off(FLAGS_M)
        self.assertEqual(len(wrong), 4)
        self.assertIn(["--a11-obs-clock", "on", "--a11-decision-hz", "10", "--a11-obs-speed-norm", "vessel_top"],
                      wrong)                                     # the motion numbers missing
        print("\n  " + json.dumps(E.sensitivity(self, FAM, TRAIN_M, wrong), sort_keys=True, indent=1))

    def test_launcher_against_the_training_run(self):
        wrong = ["--a11-obs-clock", "on", "--a11-decision-hz", "10", "--a11-obs-speed-norm", "vessel_top"]
        rep = E.launcher_and_refusals(self, FAM, TRAIN_M, FLAGS_M, wrong)
        self.assertEqual(rep["trained_obs_dim"], 49)
        self.assertEqual(rep["accepted"]["sidecar_io"]["obs_dock_motion"], "on")
        print("\n  " + json.dumps(rep["refused"], sort_keys=True, indent=1))

    def test_training_only_switches_refused_and_task_scope(self):
        for name, value in (("dock_curriculum", "inside"), ("dock_curriculum", "on"), ("dock_danger_by_stage", "on"),
                            ("rw_dock_hold", "on")):
            cfg = TD.make_cfg(2)
            setattr(cfg, name, value)
            with self.assertRaises(M.A11EvalError, msg=name):
                M.configure_cfg(cfg, M.policy_io("on", 10, obs_dock_motion="on", task=TASK))
        io = M.policy_io("on", 10, obs_dock_motion="on", task=TASK)
        self.assertEqual((io["obs_extra"], io["active"], io["env_state"]), (5, True, True))
        self.assertEqual(M.task_problems(io, TASK), [])
        self.assertEqual(len(M.task_problems(M.policy_io("on", 10, obs_dock_motion="on"), "journal:reach")), 1)
        with self.assertRaises(M.A11EvalError):
            M.policy_io(obs_dock_motion="yes")
        stamp = M.stamp(io)
        self.assertEqual(stamp["obs_dock_motion"], "on")
        old = M.policy_io("on", 10, task=TASK)
        self.assertEqual(M.stamp(old)["obs_dock_motion"], "off")


if __name__ == "__main__":
    unittest.main(verbosity=2)
