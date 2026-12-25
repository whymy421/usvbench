"""A11 obs_frames (spec 8; owner 2026-11-25 '做', the moving basin only; controller choices 2026-11-26 in
RESULT_failmode_q1_obsframes_20261126.md section '主控改动'): CPU tests.

1. Switch table / refusals: obs_frames (1 | 3, default 1) is in the shared table, the trainer CLI and the evaluation IO;
   obs_frames 3 is refused with a clear message on every task but moving_basin (family table, trainer preflight, env).
2. Formula layer + RayFrames in a scripted CPU scene (pillars as circles, the env's own ray_circle_ranges, 60 Hz):
   a moving pillar's displacement is recovered from the stacked frames (head-on with ego motion: exact on the bow ray;
   lateral with the boat still: circle fit); a static pillar seen while the boat moves shows ~no displacement after
   the alignment (and the ego displacement without it); pure ego rotation of a static scene leaves the re-projected
   frames equal to the current frame (exact for whole-ray rotations, nearly for others).
3. The REAL HazardNavEnv (moving basin) on the CPU stub: width 114 / 116, the first 42 (+ 2) numbers unchanged, the
   first observation after a reset = three copies of the first frame, no stale frame over episode ends, the trainer
   pipeline (preflight -> configure -> install_env -> agent check) with 114 inputs; the evaluation IO.
   (obs_frames 1 bit-identical for 1000 steps: R/scratch_q1_obsframes_20261126/bitident_frames_run.py, parent vs head.)
4. 2026-11-27 (A11 v8): per-vessel frame offsets (BlueBoat t - 12 / t - 36 ticks, WAM-V t - 30 / t - 84), the
   re-projection mode as the switch obs_frames_reproject (default interp_fill; trainer CLI; refused without
   obs_frames 3), both stamped in the trainer block and the env summary.

Run: python -B tasks/hazard_nav/test_a11_obs_frames.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import types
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
HN = importlib.import_module(S.ROOT + ".hazard_nav.a11_hazard_nav")
HG = importlib.import_module(S.ROOT + ".hazard_nav.hazard_geometry")
import a11_eval_policy_io as M  # noqa: E402
import test_a11_vnext_stage3_wiring as W  # noqa: E402

DT = ST1.DT
RAYS = 36
ANGLES = torch.arange(RAYS, dtype=torch.float64) * (2.0 * math.pi / RAYS)
MAX = 20.0


# ------------------------------------------------------------------ 1. switch table / refusals
class SwitchTable(unittest.TestCase):
    def test_table_cli_and_defaults(self):
        self.assertEqual(A.SWITCHES["obs_frames"], (1, 3))
        self.assertEqual(A.DEFAULTS["obs_frames"], 1)
        self.assertNotIn("obs_frames", A.PENDING)
        self.assertIn("obs_frames", A.ENV_SWITCHES)
        self.assertIn("obs_frames", A.OBS_SWITCHES)
        self.assertEqual(A11T.CLI["obs_frames"], "--a11-obs-frames")
        self.assertEqual(A.check_switch("obs_frames", "3"), 3)
        for bad in (2, "x", True, 3.5):
            with self.assertRaises(A.A11Error):
                A.check_switch("obs_frames", bad)
        sw = A.read_switches(types.SimpleNamespace())
        self.assertEqual(sw["obs_frames"], 1)
        self.assertFalse(A.env_active(sw))
        self.assertTrue(A.env_active(dict(sw, obs_frames=3)))
        self.assertEqual(A.frames_extra_dim(dict(sw, obs_frames=3)), 72)
        self.assertEqual(A.frames_extra_dim(sw), 0)

    def test_every_other_task_refuses_obs_frames_3(self):
        sw = dict(A.read_switches(types.SimpleNamespace()), obs_frames=3)
        for carrier, tasks in A.CARRIED.items():
            for task in tasks:
                problems = A.family_problems(carrier, task, sw)
                if task == "moving_basin":
                    self.assertEqual(problems, [], task)
                else:
                    self.assertEqual(len(problems), 1, (task, problems))
                    self.assertIn("moving_basin", problems[0])
                    self.assertIn(task, problems[0])
        print("\n  refusal text (reach): %s" % A.family_problems("hazard_nav", "reach", sw)[0])

    def test_preflight(self):
        blk = W.preflight("--a11-obs-frames", "3", task="journal:moving_basin")["a11"]
        self.assertEqual(blk["switches"]["obs_frames"], 3)
        self.assertEqual((blk["obs_dim"], blk["obs_extra"], blk["obs_base"]), (114, 72, 42))
        blk = W.preflight("--a11-obs-frames", "3", "--a11-obs-clock", "on", task="journal:moving_basin",
                          vessel="wamv")["a11"]
        self.assertEqual((blk["obs_dim"], blk["obs_extra"]), (116, 74))
        # 2026-11-27: the per-vessel offsets and the re-projection mode are stamped in the block (training record)
        self.assertEqual(blk["obs_frames_spacing"]["offsets_ticks"], [30, 84])
        self.assertEqual(blk["obs_frames_spacing"]["reproject"], "interp_fill")
        blk = W.preflight("--a11-obs-frames", "3", "--a11-obs-frames-reproject", "interp",
                          task="journal:moving_basin")["a11"]
        self.assertEqual((blk["obs_frames_spacing"]["offsets_ticks"], blk["switches"]["obs_frames_reproject"]),
                         ([12, 36], "interp"))
        cfg = types.SimpleNamespace()
        A11T.configure(cfg, blk)
        self.assertEqual(cfg.obs_frames_reproject, "interp")
        with self.assertRaises(T.TrainingRefusal) as ctx:                # the mode needs the frames
            W.preflight("--a11-obs-frames-reproject", "nearest", task="journal:moving_basin")
        self.assertIn("obs_frames 3", str(ctx.exception))
        self.assertNotIn("obs_frames_spacing", W.preflight("--a11-obs-clock", "on")["a11"])
        self.assertIsNone(W.preflight("--a11-obs-frames", "1", task="journal:moving_basin").get("a11"))
        for task in ("journal:reach", "journal:scatter", "journal:fortress", "journal:path_following"):
            with self.assertRaises(T.TrainingRefusal, msg=task) as ctx:
                W.preflight("--a11-obs-frames", "3", task=task)
            self.assertIn("moving_basin", str(ctx.exception))

    def test_env_refuses_on_another_task(self):
        with self.assertRaises(A.A11Error) as ctx:
            W.make_env("reach", {"obs_frames": 3})
        self.assertIn("moving_basin", str(ctx.exception))
        with self.assertRaises(A.A11Error) as ctx:                       # a mode without the frames
            W.make_env("moving_basin", {"obs_frames_reproject": "interp"})
        self.assertIn("obs_frames 3", str(ctx.exception))
        with self.assertRaises(A.A11Error) as ctx:                       # the v7 cfg attribute is gone
            W.make_env("moving_basin", {"obs_frames": 3, "a11_obs_frames_reproject": "interp"})
        self.assertIn("obs_frames_reproject", str(ctx.exception))


# ------------------------------------------------------------------ 2. formula layer + RayFrames, scripted scene
def scene_rays(xy, yaw, centers, radii):
    """The env's ray model (hazard_geometry.ray_circle_ranges from the boat point, the 36-ray fan from the bow)."""
    origins = torch.tensor([xy], dtype=torch.float64)
    a = yaw + ANGLES
    directions = torch.stack((torch.cos(a), torch.sin(a)), -1).unsqueeze(0)
    c = torch.tensor([centers], dtype=torch.float64)
    r = torch.tensor([radii], dtype=torch.float64)
    return HG.ray_circle_ranges(origins, directions, c, r, max_range_m=MAX)


def run_scene(pose_fn, pillars_fn, ticks, frames=3, k=12, mode="interp"):
    """pose_fn(t) -> (x, y, yaw); pillars_fn(t) -> ([(cx, cy)], [r]). Returns per tick (pose, current rays [36],
    stacked frames [2, 36] metres) from RayFrames.observe (the env's code path; mode 'interp' bridges range steps up to
    the scene's largest pillar diameter, as frames_obs does with the env's radii)."""
    buf = HN.RayFrames(1, frames, k, RAYS, MAX, "cpu", mode=mode)
    out = []
    for tick in range(ticks + 1):
        t = tick * DT
        x, y, yaw = pose_fn(t)
        centers, radii = pillars_fn(t)
        rays = scene_rays((x, y), yaw, centers, radii)
        stacked = buf.observe(torch.tensor([tick]), torch.tensor([[x, y]], dtype=torch.float64),
                              torch.tensor([yaw], dtype=torch.float64), rays, ANGLES,
                              jump_m=torch.tensor([2.0 * max(radii)], dtype=torch.float64))
        out.append(((x, y, yaw), rays[0].clone(), (stacked.double() * MAX).reshape(frames - 1, RAYS)))
    assert buf.stale_reads == 0
    return out


def static_stats(out, k, start=None):
    """A STATIC scene: the ideal re-projected older frame equals the current frame. Over the ticks from 2K on:
    (hit-status agreement, median |range diff|, 95 % |range diff|, worst |range diff| on rays where both hit, agreeing
    rays, total rays)."""
    agree, total, diffs = 0, 0, []
    for tick in range(2 * k if start is None else start, len(out)):
        _, now, stacked = out[tick]
        for j in range(stacked.shape[0]):
            both = (now < MAX) & (stacked[j] < MAX)
            agree += int(((now < MAX) == (stacked[j] < MAX)).sum())
            total += RAYS
            diffs += (now - stacked[j]).abs()[both].tolist()
    diffs.sort()
    return (agree / total, diffs[len(diffs) // 2], diffs[int(0.95 * len(diffs))], diffs[-1], agree, total)


def supported_hits(ranges, jump, max_range=MAX):
    """[..., 36] bool: hits that are an end of at least one 'interp' segment (a source-adjacent partner that hits with
    a range step <= jump)."""
    hit = ranges < max_range - 1e-9
    pair = hit & torch.roll(hit, -1, -1) & ((ranges - torch.roll(ranges, -1, -1)).abs() <= jump)
    return pair | torch.roll(pair, 1, -1)


def body_points(ranges):
    hit = ranges < MAX - 1e-9
    return torch.stack((ranges[hit] * torch.cos(ANGLES[hit]), ranges[hit] * torch.sin(ANGLES[hit])), -1)


def fit_center(points, radius):
    """Least-squares centre of a circle of known radius through the hit points (Gauss-Newton from the centroid pushed
    out by the radius)."""
    c = points.mean(0)
    c = c + radius * c / c.norm()
    for _ in range(50):
        d = points - c
        dist = d.norm(dim=-1)
        res = dist - radius
        jac = -d / dist.unsqueeze(-1)
        step = torch.linalg.lstsq(jac, -res.unsqueeze(-1)).solution.squeeze(-1)
        c = c + step
        if float(step.norm()) < 1e-12:
            break
    return c


def rot(v, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return torch.tensor([c * v[0] - s * v[1], s * v[0] + c * v[1]], dtype=torch.float64)


class FormulaAndBuffer(unittest.TestCase):
    def test_interval_ticks(self):
        bb = TM.vessel_constants("blueboat_v2")["stop_time_s"]
        wv = TM.vessel_constants("wamv_vrx_v2_opt1")["stop_time_s"]
        self.assertEqual(TM.frame_interval_ticks(bb, DT), 12)
        self.assertEqual(TM.frame_interval_ticks(wv, DT), 29)
        print("\n  interval: BlueBoat t_stop %.3f s -> 0.25 t_stop = %.4f s -> 12 ticks (%.4f s); WAM-V %.3f s -> "
              "%.4f s -> 29 ticks (%.4f s)" % (bb, 0.25 * bb, 12 * DT, wv, 0.25 * wv, 29 * DT))

    def test_offsets_per_vessel(self):
        """2026-11-27 (GPT item 2 adopted): the env frames are t, t - K1, t - K2 with per-vessel constants."""
        self.assertEqual(TM.FRAME_OFFSETS_S, {"blueboat": (0.2, 0.6), "wamv": (0.5, 1.4)})
        self.assertEqual(TM.frame_offset_ticks("blueboat_v2", DT), (12, 36))
        self.assertEqual(TM.frame_offset_ticks("wamv_vrx_v2_opt1", DT), (30, 84))
        with self.assertRaises(TM.TermsError):
            TM.frame_offset_ticks("kayak", DT)
        self.assertEqual(TM.REPROJECT_MODES[0], "interp_fill")
        self.assertEqual(A.SWITCHES["obs_frames_reproject"], TM.REPROJECT_MODES)
        self.assertEqual(A.DEFAULTS["obs_frames_reproject"], "interp_fill")
        self.assertEqual(A11T.REPROJECT_VALUES, TM.REPROJECT_MODES)
        buf = HN.RayFrames(1, 3, (12, 36), RAYS, MAX, "cpu")
        self.assertEqual((buf.offsets, buf.slots, buf.mode), ((12, 36), 37, "interp_fill"))
        self.assertEqual(HN.RayFrames(1, 3, 12, RAYS, MAX, "cpu").offsets, (12, 24))     # int = equal spacing
        for bad in ((36, 12), (12,), (0, 12)):
            with self.assertRaises(A.A11Error):
                HN.RayFrames(1, 3, bad, RAYS, MAX, "cpu")
        # the stacked frames are the frames of ticks t - 12 and t - 36: boat still, pillar dead ahead receding at
        # 1 m/s -> on the bow ray now - older = 1.0 x offset x dt (before t = 36 ticks the older one is the first frame)
        out = run_scene(lambda t: (0.0, 0.0, 0.0), lambda t: ([(6.0 + 1.0 * t, 0.0)], [1.0]), 100, k=(12, 36),
                        mode="nearest")
        for tick in (20, 40, 100):
            _, now, stacked = out[tick]
            for j, off in enumerate((12, 36)):
                moved = float(now[0] - stacked[j, 0])
                self.assertAlmostEqual(moved, 1.0 * min(off, tick) * DT, delta=1e-5)

    def test_rebin_rules(self):
        """mode 'nearest' (800ceea, kept for comparison). Same pose: identity. Two points into one ray: the nearer.
        No hit: max range."""
        def nearest(*args):
            return TM.reproject_ray_frame(*args, mode="nearest")
        rays = torch.full((1, RAYS), MAX, dtype=torch.float64)
        rays[0, 3], rays[0, 7] = 4.0, 9.0
        same = nearest(rays, torch.zeros(1, 2), torch.zeros(1), torch.zeros(1, 2), torch.zeros(1), ANGLES, MAX)
        self.assertTrue(torch.allclose(same, rays, atol=1e-12))
        # the boat moved 5 m along the bow: (6, 0) is 1 m ahead (ray 0); (7.878, 1.389) is seen at 25.8 deg (ray 3)
        rays2 = torch.full((1, RAYS), MAX, dtype=torch.float64)
        rays2[0, 0] = 6.0                                  # point (6, 0)
        rays2[0, 1] = 8.0                                  # point (8 cos10, 8 sin10) = (7.878, 1.389)
        moved = nearest(rays2, torch.zeros(1, 2), torch.zeros(1), torch.tensor([[5.0, 0.0]]), torch.zeros(1), ANGLES,
                        MAX)
        # from (5, 0): (6, 0) -> range 1 at 0 deg (ray 0); (7.878, 1.389) -> range 3.196 at 25.75 deg (ray 3)
        self.assertAlmostEqual(float(moved[0, 0]), 1.0, places=9)
        self.assertAlmostEqual(float(moved[0, 3]), math.hypot(8 * math.cos(math.radians(10)) - 5,
                                                              8 * math.sin(math.radians(10))), places=9)
        rays3 = torch.full((1, RAYS), MAX, dtype=torch.float64)
        rays3[0, 0], rays3[0, 18] = 3.0, 7.0                 # (3, 0) and (-7, 0); seen from (-10, 0) both at 0 deg
        both = nearest(rays3, torch.zeros(1, 2), torch.zeros(1), torch.tensor([[-10.0, 0.0]]), torch.zeros(1), ANGLES,
                       MAX)
        self.assertAlmostEqual(float(both[0, 0]), 3.0, places=9)        # (-7, 0) at 3 m beats (3, 0) at 13 m
        self.assertEqual(int((both < MAX).sum()), 1)
        far = nearest(rays3, torch.zeros(1, 2), torch.zeros(1), torch.tensor([[-20.0, 0.0]]), torch.zeros(1), ANGLES,
                      MAX)
        self.assertAlmostEqual(float(far[0, 0]), 13.0, places=9)
        gone = nearest(rays3, torch.zeros(1, 2), torch.zeros(1), torch.tensor([[-30.0, 0.0]]), torch.zeros(1), ANGLES,
                       MAX)
        self.assertTrue(bool((gone == MAX).all()))                      # both beyond max range now: no hit
        with self.assertRaises(TM.TermsError):
            TM.reproject_ray_frame(rays, torch.zeros(1, 2), torch.zeros(1), torch.zeros(1, 2), torch.zeros(1), ANGLES,
                                   MAX, mode="bilinear")
        with self.assertRaises(TM.TermsError):                          # interp needs the jump threshold
            TM.reproject_ray_frame(rays, torch.zeros(1, 2), torch.zeros(1), torch.zeros(1, 2), torch.zeros(1), ANGLES,
                                   MAX)

    def test_interp_rules(self):
        """mode 'interp' (default): segments between hit points of source-adjacent rays; no bridge across a no-hit ray
        or a range step > jump_m; nearest intersection; isolated hits support nothing; beyond max range -> max."""
        def interp(rays, now_xy, now_yaw=0.0, jump=3.0):
            return TM.reproject_ray_frame(rays, torch.zeros(1, 2), torch.zeros(1), torch.tensor([now_xy],
                                          dtype=torch.float64), torch.tensor([now_yaw], dtype=torch.float64),
                                          ANGLES, MAX, jump_m=torch.tensor([jump], dtype=torch.float64))
        # a wall x = 5 seen by rays -2..2 (ranges 5 / cos a): same pose -> identity on those rays
        wall = torch.full((1, RAYS), MAX, dtype=torch.float64)
        for j in (-2, -1, 0, 1, 2):
            wall[0, j % RAYS] = 5.0 / math.cos(math.radians(10 * j))
        same = interp(wall, (0.0, 0.0))
        self.assertTrue(torch.allclose(same, wall, atol=1e-9))
        # rotate the boat by 5 deg (half a ray): every target ray between -15 and +15 deg hits the wall plane
        # EXACTLY (the polyline through points of one straight wall is that wall)
        turned = interp(wall, (0.0, 0.0), math.radians(5.0))
        for i in (-2, -1, 0, 1):
            a = math.radians(10 * i + 5.0)
            self.assertAlmostEqual(float(turned[0, i % RAYS]), 5.0 / math.cos(a), places=9, msg=i)
        self.assertEqual(float(turned[0, 2]), MAX)                      # +25 deg: beyond the last point
        # moved 1 m ahead: the wall at 4 m, exact on every covered ray
        ahead = interp(wall, (1.0, 0.0))
        for i in (-2, -1, 0, 1, 2):
            a = math.radians(10 * i)
            if abs(4.0 * math.tan(a)) <= 5.0 * math.tan(math.radians(20)) + 1e-12:
                self.assertAlmostEqual(float(ahead[0, i % RAYS]), 4.0 / math.cos(a), places=9, msg=i)
        # no bridge across a no-hit ray: rays 0 and 2 hit, 1 does not
        gap = torch.full((1, RAYS), MAX, dtype=torch.float64)
        gap[0, 0], gap[0, 2] = 5.0, 5.0
        out = interp(gap, (0.0, 0.0), math.radians(10.0))
        self.assertTrue(bool((out == MAX).all()))                       # isolated hits: no segment at all
        # no bridge across a range jump > jump_m (a near pillar edge next to a far wall)
        step = torch.full((1, RAYS), MAX, dtype=torch.float64)
        step[0, 0], step[0, 1] = 3.0, 9.0
        self.assertTrue(bool((interp(step, (0.0, 0.0), math.radians(5.0), jump=3.0) == MAX).all()))
        bridged = interp(step, (0.0, 0.0), math.radians(5.0), jump=6.0)
        self.assertLess(float(bridged[0, 0]), MAX)                      # bridged when the threshold allows it
        # wrap-around pair (ray 35 -> ray 0)
        wrap = torch.full((1, RAYS), MAX, dtype=torch.float64)
        wrap[0, 35], wrap[0, 0] = 5.0 / math.cos(math.radians(10)), 5.0
        out = interp(wrap, (0.0, 0.0), math.radians(-5.0))
        self.assertAlmostEqual(float(out[0, 0]), 5.0 / math.cos(math.radians(5.0)), places=9)
        # nearest intersection: two walls along one target ray
        two = torch.full((1, RAYS), MAX, dtype=torch.float64)
        two[0, 0], two[0, 1] = 6.0, 6.0 / math.cos(math.radians(10))
        two[0, 17], two[0, 18] = 8.0 / math.cos(math.radians(10)), 8.0             # x = -8 wall behind
        out = interp(two, (-10.0, 0.0), 0.0, jump=3.0)
        self.assertAlmostEqual(float(out[0, 0]), 2.0, places=9)        # x = -8 wall at 2 m beats x = 6 at 16 m
        self.assertEqual(float(interp(two, (-30.0, 0.0))[0, 0]), MAX)  # both beyond max range now

    def test_head_on_pillar_with_ego_motion(self):
        """Boat 1.5 m/s along +x, pillar (r 1) dead ahead moving away at 1.0 m/s: on the bow ray the current range
        minus the re-projected range of the frame t - jK = the PILLAR's displacement 1.0 x jK dt (not the closing
        0.5 m/s x jK dt the raw frames would show)."""
        k = 12
        for mode in TM.REPROJECT_MODES:
            out = run_scene(lambda t: (1.5 * t, 0.0, 0.0), lambda t: ([(6.0 + 1.0 * t, 0.0)], [1.0]), 120, k=k,
                            mode=mode)
            for tick in (60, 90, 120):                   # 3 rays on the pillar: every mode exact on the bow ray
                _, now, stacked = out[tick]
                self.assertGreaterEqual(int((now < MAX).sum()), 3)
                for j in (1, 2):
                    moved = float(now[0] - stacked[j - 1, 0])
                    raw = float(now[0] - out[tick - j * k][1][0])
                    self.assertAlmostEqual(moved, 1.0 * j * k * DT, delta=1e-5, msg=mode)   # float32 obs numbers
                    self.assertAlmostEqual(raw, -0.5 * j * k * DT, places=9)
            _, now, stacked = out[5]                     # t < K: both older frames = the first frame
            if mode == "interp":
                # the pillar is seen by the bow ray ONLY (half width asin(1 / 6.07) = 9.5 deg < 10 deg): no
                # supporting partner -> max range in both older frames (controller rule 'no pair -> max range')
                self.assertEqual(int((now < MAX).sum()), 1)
                self.assertTrue(bool((stacked[:, 0] == MAX).all()))
            else:
                self.assertAlmostEqual(float(now[0] - stacked[0, 0]), 1.0 * 5 * DT, delta=1e-5)
                self.assertAlmostEqual(float(now[0] - stacked[1, 0]), 1.0 * 5 * DT, delta=1e-5)

    def test_lateral_pillar_boat_still(self):
        """Boat still (yaw 0.3), pillar (r 1.5) 5 m ahead moving sideways at 1.0 m/s: the circle fitted to the hit
        points of each stacked frame moves by the pillar's displacement (world frame)."""
        k, yaw, r = 12, 0.3, 1.5
        c0 = (5.0 * math.cos(yaw), 5.0 * math.sin(yaw))
        out = run_scene(lambda t: (0.0, 0.0, yaw), lambda t: ([(c0[0] - 1.0 * t * math.sin(yaw),
                                                                 c0[1] + 1.0 * t * math.cos(yaw))], [r]), 96, k=k)
        _, now, stacked = out[96]
        c_now = fit_center(body_points(now), r)
        for j in (1, 2):
            c_old = fit_center(body_points(stacked[j - 1]), r)
            shift = rot(c_now - c_old, yaw)
            expect = torch.tensor([-math.sin(yaw), math.cos(yaw)], dtype=torch.float64) * (1.0 * j * k * DT)
            print("\n  lateral pillar, frame t-%dK: recovered %s m, true %s m" % (j, shift.numpy().round(4),
                                                                              expect.numpy().round(4)))
            self.assertLess(float((shift - expect).norm()), 1e-6)

    def test_static_pillar_ego_motion_alignment(self):
        """Boat 1.5 m/s along +x, static pillar (r 1.5) 6 m ahead and 2 m left: after the alignment the fitted centre
        moves far less than without it (the ego displacement); what is left is the re-binning to the nearest of the 36
        ray angles (a point keeps its range but takes the ray's angle, up to 5 deg off; reported, not hidden)."""
        k, r = 12, 1.5
        stats = {}
        for mode in TM.REPROJECT_MODES:
            out = run_scene(lambda t: (1.5 * t, 0.0, 0.0), lambda t: ([(6.0 + 1.5 * 2.0, 2.0)], [r]), 360, k=k,
                            mode=mode)
            (x, y, yaw), now, stacked = out[72]
            c_now = fit_center(body_points(now), r)
            for j in (1, 2):
                pts = body_points(stacked[j - 1])
                aligned = float((c_now - fit_center(pts, r)).norm()) if len(pts) >= 2 else float("nan")
                raw = float((c_now - fit_center(body_points(out[72 - j * k][1]), r)).norm())
                print("\n  static pillar (9, 2) r 1.5, ego 1.5 m/s, t = 1.2 s, %-11s frame t-%dK: fitted-centre shift "
                      "%.3f m from %d points (raw %.3f m = ego)" % (mode, j, aligned, len(pts), raw))
                self.assertAlmostEqual(raw, 1.5 * j * k * DT, delta=1e-6)
                if mode == "nearest":
                    self.assertLess(aligned, 0.5 * raw)
            stats[mode] = static_stats(out, k)
            print("  ... %-11s over the run t = 0.4 .. 6 s: hit status agrees %.1f %% (%d / %d rays), |range diff| on "
                  "rays both hit: median %.4f m, 95 %% %.4f m, worst %.3f m" % ((mode, 100.0 * stats[mode][0])
                                                                           + stats[mode][4:] + stats[mode][1:4]))
        self.assertLess(stats["interp"][1], stats["nearest"][1])          # the range error falls
        self.assertLess(stats["interp_fill"][1], stats["nearest"][1])

    def test_pure_rotation_static_scene(self):
        """Boat at the origin turning in place among 5 static pillars. (a) 10 deg per K ticks (a whole ray per
        interval): the re-projected frames equal the current frame (float32). (b) 0.7 rad/s (8.0 deg per K, 16.0 per
        2K: between ray angles): the nearest-ray re-binning leaves ~7 % of the rays with a different hit / no-hit
        status (pillar edges: a point lands on a ray that now misses, or a ray gets no point) and a median range
        difference of ~0.1 m (measured 2026-11-26: 93.3 %, 0.120 m, worst 6.8 m at an edge; reported, not fixed)."""
        k = 12
        pillars = ([(4.0, 1.0), (-3.0, 5.0), (-6.0, -4.0), (2.0, -7.0), (9.0, 6.0)], [1.0, 1.5, 0.8, 2.0, 1.2])
        rate = math.radians(10.0) / (k * DT)
        stats = {}
        for mode in TM.REPROJECT_MODES:
            out = run_scene(lambda t: (0.0, 0.0, 0.2 + rate * t), lambda t: pillars, 72, k=k, mode=mode)
            _, now, stacked = out[72]
            whole = (stacked - now.unsqueeze(0)).abs()
            if mode == "interp":                          # a hit with no supporting partner supports no segment
                lost = ~supported_hits(now, 2.0 * max(pillars[1])) & (now < MAX)
                whole[:, lost] = 0.0
                self.assertTrue(bool((stacked[:, lost] == MAX).all()))
                print("\n  whole-ray rotation, interp: %d of %d hit rays have no supporting partner (-> max range)"
                      % (int(lost.sum()), int((now < MAX).sum())))
            self.assertLess(float(whole.max()), 1e-5)     # float32 observation numbers
            out = run_scene(lambda t: (0.0, 0.0, 0.2 + 0.7 * t), lambda t: pillars, 240, k=k, mode=mode)
            stats[mode] = static_stats(out, k)
            agree, median, p95, worst = stats[mode][:4]
            print("\n  pure rotation 0.7 rad/s, %-11s: hit status agrees on %d / %d rays (%.1f %%); range |diff| "
                  "median %.4f m, 95 %% %.4f m, worst %.3f m" % ((mode,) + stats[mode][4:] + (100.0 * agree, median,
                                                                                            p95, worst)))
            self.assertLess(median, 0.2)
        self.assertGreaterEqual(stats["nearest"][0], 0.90)
        self.assertLess(stats["interp"][1], stats["nearest"][1])          # the range error falls
        self.assertLess(stats["interp"][2], stats["nearest"][2])
        self.assertLess(stats["interp_fill"][2], stats["nearest"][2])


# ------------------------------------------------------------------ 3. the real env (moving basin, CPU stub)
class RealEnv(unittest.TestCase):
    def test_width_prefix_and_first_frame(self):
        base = W.make_env("moving_basin", {"obs_clock": "on"}, n=2)
        new = W.make_env("moving_basin", {"obs_clock": "on", "obs_frames": 3}, n=2)
        outs = []
        for env in (base, new):
            ST1.Script(env, [ST1.plan_go_speed(1.5), W.plan_spin(0.7)])
            o0 = env.reset()[0]["policy"].clone()
            seq = [o0]
            for _ in range(40):
                o, *_ = env.step(torch.zeros(2, 2))
                seq.append(o["policy"].clone())
            outs.append(seq)
        self.assertEqual(outs[0][0].shape[1], 44)
        self.assertEqual(outs[1][0].shape[1], 116)
        for a, b in zip(*outs):
            self.assertTrue(torch.equal(a, b[:, :44]))
        first = outs[1][0]
        rays = first[:, 6:42]
        # mode 'interp_fill' (default since 2026-11-27): the same pose re-projects every hit onto itself (a SUPPORTED
        # hit through its segments, an isolated one through the nearest-ray fill), so both older frames = the rays
        rng = rays.double() * float(new.cfg.ray_max_range_m)
        jump = 2.0 * new.obstacle_radii.double().amax(-1, keepdim=True)
        hit = rays < 1.0
        pair = hit & torch.roll(hit, -1, -1) & ((rng - torch.roll(rng, -1, -1)).abs() <= jump)
        supported = pair | torch.roll(pair, 1, -1)
        self.assertTrue(torch.allclose(first[:, 44:80], rays, atol=1e-6))
        self.assertTrue(torch.allclose(first[:, 80:116], rays, atol=1e-6))
        print("\n  first observation, same pose: %d hit rays, %d without a supporting neighbour (kept by the fill)"
              % (int(hit.sum()), int((hit & ~supported).sum())))
        summary = new._a11.summary()["obs_frames"]
        self.assertEqual((summary["frames"], summary["offsets_ticks"], summary["stale_reads"]), (3, [12, 36], 0))
        self.assertEqual(summary["reproject_mode"], "interp_fill")
        self.assertAlmostEqual(summary["offsets_s"][1], 0.6, places=12)

    def test_static_rotation_and_episode_ends_in_the_env(self):
        """Spin in place (the CPU-stub moving basin keeps its pillars where they are: checked) over several short
        episodes: no stale frame, one first-frame fill per episode start, re-projected frames ~ the current rays;
        every re-projection mode. Measured 2026-11-27 with the BlueBoat offsets 12 / 36 ticks (24 deg of turn at
        0.7 rad/s for the older frame): interp_fill agrees with nearest on the hit status (95.8 %) and on the 95 %
        range difference (6.13 m, pillar-edge flips both keep), median 0.244 vs 0.240 m; with the old 12 / 24 ticks it
        was 4.37 vs 4.40 m. So here interp_fill is NOT better than nearest (reported in
        R/RESULT_obstacle_hint_calibration_20261127.md section 5); interp has the smallest range error but drops ~25 %
        of the hits."""
        stats = {}
        for mode in TM.REPROJECT_MODES:
            stats[mode] = self.spin(mode)
        self.assertGreaterEqual(stats["nearest"][0], 0.95)
        self.assertLess(stats["interp"][1], stats["nearest"][1])          # median |diff|
        self.assertLess(stats["interp"][2], stats["nearest"][2])          # 95 % |diff|
        self.assertLessEqual(stats["interp_fill"][2], stats["nearest"][2] + 1e-9)

    def spin(self, mode):
        env = W.make_env("moving_basin", {"obs_frames": 3, HN.REPROJECT_FIELD: mode}, n=2)
        self.assertEqual(env._a11.frame_buffer.mode, mode)
        twin_reset = env._journal_twin.reset

        def short_reset(env_ids, com, goal, radius, deadline):
            twin_reset(env_ids, com, goal, radius, [min(float(d), 150 * DT) for d in deadline])
        env._journal_twin.reset = short_reset
        ST1.Script(env, [W.plan_spin(0.7), W.plan_spin(-0.4)])
        env.reset()
        ends, agree, total, diffs, moved = 0, 0, 0, [], 0
        for _ in range(400):
            before = env.obstacle_centers.clone()
            o, _, te, tr, _ = env.step(torch.zeros(2, 2))
            done = (te | tr).reshape(-1)
            ends += int(done.sum())
            for i in range(2):
                if not bool(done[i]) and not torch.equal(env.obstacle_centers[i], before[i]):
                    moved += 1
            obs = o["policy"]
            ticks = env.episode_length_buf
            for i in range(2):
                if int(ticks[i]) < 36:                   # both older frames are real (BlueBoat t - 12, t - 36)
                    continue
                now = obs[i, 6:42].double()
                for j in range(2):
                    old = obs[i, 42 + 36 * j:78 + 36 * j].double()
                    agree += int(((now < 1.0) == (old < 1.0)).sum())
                    total += 36
                    both = (now < 1.0) & (old < 1.0)
                    diffs += ((now - old).abs()[both] * float(env.cfg.ray_max_range_m)).tolist()
        self.assertEqual(moved, 0, "the stub pillars moved inside an episode: not a static scene")
        frames = env._a11.frame_buffer
        diffs.sort()
        median, p95 = diffs[len(diffs) // 2], diffs[int(0.95 * len(diffs))]
        print("\n  env spin, %-7s %d episode ends: fills %d, stale %d; hit status agrees %d / %d (%.1f %%); |diff| "
              "median %.4f m, 95%% %.4f m, worst %.3f m" % (mode, ends, frames.fills, frames.stale_reads, agree, total,
                                                         100.0 * agree / total, median, p95, diffs[-1]))
        self.assertGreaterEqual(ends, 4)
        self.assertEqual(frames.stale_reads, 0)
        self.assertEqual(frames.fills, 2 + ends)
        return agree / total, median, p95

    def test_trainer_pipeline_114_inputs(self):
        pipe = ST1.Pipeline("moving_basin", [ST1.plan_go_speed(1.0)], ["--a11-obs-frames", "3"])
        try:
            self.assertEqual(pipe.plan["a11"]["obs_dim"], 114)
            self.assertEqual(pipe.installed.spaces["single_policy"], "FakeBox")
            self.assertEqual(tuple(pipe.env.single_observation_space.spaces["policy"].shape), (114,))
            pipe.env.reset()
            out = pipe.wrapped.step(torch.zeros(1, 2))
            self.assertEqual(out[0].shape[1], 114)
            for _ in range(30):
                pipe.wrapped.step(torch.zeros(1, 2))
            summary = pipe.installed.summary()
            self.assertTrue(summary["consistent"], summary["problems"])
            self.assertEqual(summary["env"]["obs_frames"]["stale_reads"], 0)
            self.assertEqual(summary["env"]["obs_frames"]["offsets_ticks"], [12, 36])      # in ppo_fix.json
            self.assertEqual(summary["env"]["obs_frames"]["reproject_mode"], "interp_fill")
            self.assertEqual(summary["block"]["obs_frames_spacing"]["offsets_ticks"], [12, 36])
            pipe.env._a11.frame_buffer.stale_reads = 1                   # a skipped frame fails the completion check
            self.assertIn("stale", " ".join(pipe.installed.problems()))
        finally:
            pipe.close()

    def test_eval_io(self):
        io = M.policy_io("off", 60, obs_frames=3)
        self.assertTrue(io["active"])
        self.assertEqual(io["obs_dim"], 114)
        self.assertEqual(M.policy_io("on", 10, obs_frames=3)["obs_dim"], 116)
        self.assertEqual(M.policy_io()["obs_frames"], 1)
        with self.assertRaises(M.A11EvalError):
            M.policy_io(obs_frames=2)
        cfg = types.SimpleNamespace()
        M.configure_cfg(cfg, io)
        self.assertEqual(cfg.obs_frames, 3)
        self.assertEqual(cfg.a11_eval_policy_io["obs_frames"], 3)
        env = W.make_env("moving_basin", {"obs_frames": 3})
        env.single_observation_space = ST1.FakeDict({"policy": ST1.FakeBox(shape=(42,))})
        env.observation_space = ST1.FakeDict({"policy": ST1.FakeBox(shape=(1, 42))})
        installed = M.install(env, io, gym=ST1.FAKE_GYM)
        self.assertIsNotNone(installed.spaces)
        self.assertEqual(tuple(env.single_observation_space.spaces["policy"].shape), (114,))
        with self.assertRaises(M.A11EvalError):
            M.install(W.make_env("moving_basin", {"obs_clock": "on"}), M.policy_io("on", 60, obs_frames=3))
        blk = W.preflight("--a11-obs-frames", "3", task="journal:moving_basin")["a11"]
        self.assertEqual(M.policy_io_of_plan(blk)["obs_frames"], 3)
        self.assertEqual(M.IO_KEY_DEFAULTS["obs_frames"], 1)          # v2 stamps / sidecars have no key: 1 frame
        self.assertIn("obs_frames", M.IO_KEYS)
        # v5 (A11 v8, 2026-11-27): the re-projection mode is an evaluation input and in the stamp
        self.assertEqual(M.OBS_REPROJECT, A.SWITCHES["obs_frames_reproject"])
        self.assertIn("obs_frames_reproject", M.IO_KEYS)
        self.assertEqual(cfg.a11_eval_policy_io["obs_frames_reproject"], "interp_fill")
        self.assertFalse(hasattr(cfg, "obs_frames_reproject"))         # the default is not set on the cfg
        io2 = M.policy_io("off", 60, obs_frames=3, obs_frames_reproject="interp")
        cfg2 = types.SimpleNamespace()
        M.configure_cfg(cfg2, io2)
        self.assertEqual((cfg2.obs_frames_reproject, cfg2.a11_eval_policy_io["obs_frames_reproject"]),
                         ("interp", "interp"))
        with self.assertRaises(M.A11EvalError):
            M.policy_io(obs_frames_reproject="nearest")                  # needs obs_frames 3
        env2 = W.make_env("moving_basin", {"obs_frames": 3, "obs_frames_reproject": "interp"})
        env2.single_observation_space = ST1.FakeDict({"policy": ST1.FakeBox(shape=(42,))})
        env2.observation_space = ST1.FakeDict({"policy": ST1.FakeBox(shape=(1, 42))})
        with self.assertRaises(M.A11EvalError):                         # the env runs 'interp', the eval wants default
            M.install(env2, io, gym=ST1.FAKE_GYM)
        blk2 = W.preflight("--a11-obs-frames", "3", "--a11-obs-frames-reproject", "nearest",
                           task="journal:moving_basin")["a11"]
        self.assertEqual(M.policy_io_of_plan(blk2)["obs_frames_reproject"], "nearest")


if __name__ == "__main__":
    unittest.main(verbosity=2)
