"""D01 blocker 3: time-aware movers in the state-anchored appearing placement of the moving basin (CPU, no simulator).

Run: python -B tasks/hazard_nav/test_moving_basin_v2_appearing_time_aware.py   (CPU, 1 thread)

Under moving basin v2 the movers run at D0 (0.08 x top speed), but journal_hazard_nav.appearing_basin_context handed
them to the placement frozen at their time-zero positions, so the escape envelope, the line of sight and the head-on
free width were checked against where the movers were at t = 0. Now the v2 appearing view carries the key's D7 runtime
objects (``sa_movers``) and sa_hazard core checks those three against the movers at the check's own times
(core.TIME_AWARE_MOVERS_RULE); v1 keeps the plain TaskContext and every check's old code path.
"""
from __future__ import annotations

import dataclasses
import importlib
import math
import os
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest import mock

sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
HERE = Path(__file__).resolve().parent
TASKS = HERE.parent
NS = "_mb2ta"
if NS not in sys.modules:
    _pkg = ModuleType(NS)
    _pkg.__path__ = [str(TASKS)]
    sys.modules[NS] = _pkg
    for _folder in TASKS.iterdir():
        if _folder.is_dir() and _folder.name != "__pycache__":
            _sub = ModuleType(NS + "." + _folder.name)
            _sub.__path__ = [str(_folder)]
            sys.modules[NS + "." + _folder.name] = _sub
J = importlib.import_module(NS + ".hazard_nav.journal_hazard_nav")
C = importlib.import_module(NS + "._shared.conditions.sa_hazard.core")
SA = importlib.import_module(NS + "._shared.conditions.sa_hazard")
TW = importlib.import_module(NS + "._shared.conditions.sa_hazard.twin")
M = importlib.import_module(NS + "._shared.conditions.dynamic.model")
NAT = importlib.import_module(NS + "._shared.conditions.dynamic.native")
RNG = importlib.import_module(NS + "._shared.scenario_rng")
MB_ENV = "USVBENCH_MOVING_BASIN_VERSION"
VESSELS = ("blueboat_v2", "wamv_vrx_v2_opt1")


def v2():
    return mock.patch.dict(os.environ, {MB_ENV: "2"})


def v1():
    return mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if k != MB_ENV}, clear=True)


P = SA.vessel_for(J.vessel_envelope("blueboat_v2"))
BIG = (-200.0, 200.0, -200.0, 200.0)
T0 = 5.0                                    # episode time of the placement attempt in the synthetic cases


def mover_through(x, y, t_hit, direction=(0.0, 1.0), speed=1.0, radius=0.5, span=200.0):
    """NativeMotion translate (moving-basin law) whose centre is at (x, y) exactly at episode time t_hit."""
    phase = 0.5 * span - speed * t_hit      # raw(t_hit) = span / 2 -> offset 0
    if phase < 0:
        phase += 2 * span
    return NAT.NativeMotion("translate", float(x), float(y), radius, speed, dx=direction[0], dy=direction[1],
                            span_m=span, phase_m=phase)


def terrains(movers, goal=None):
    """(frozen, time-aware) terrains of the same movers: frozen = their time-zero copies as statics (pre-fix view)."""
    frozen_copies = tuple(M.Circle(*m.position(0.0), m.radius_m) for m in movers)
    base = C.Terrain(bounds=BIG, statics=frozen_copies, goal=goal)
    timed = dataclasses.replace(base, movers=tuple(movers), mover_statics=len(movers))
    return base, C.terrain_at(timed, T0)


class Synthetic(unittest.TestCase):
    """Each check: the frozen (time-zero) view passes, the time-aware view must reject (and the converse)."""

    def test_line_of_sight(self):
        m = mover_through(4.0, 0.0, T0)                       # on the sight line exactly at the attempt
        self.assertGreater(abs(m.position(0.0)[1]), 3.0)      # ... and far from it at t = 0
        frozen, timed = terrains([m])
        self.assertTrue(C._los_clear(frozen, 0.0, 0.0, 8.0, 0.0))
        self.assertFalse(C._los_clear(timed, 0.0, 0.0, 8.0, 0.0))
        m0 = mover_through(4.0, 0.0, 0.0)                     # converse: on the line at t = 0, gone at the attempt
        frozen, timed = terrains([m0])
        self.assertFalse(C._los_clear(frozen, 0.0, 0.0, 8.0, 0.0))
        self.assertTrue(C._los_clear(timed, 0.0, 0.0, 8.0, 0.0))

    def _escape_end(self, sigma, speed=2.0, target=(8.0, 0.0)):
        y_esc = P.hy + 0.5 + max(C.ESCAPE_CLEARANCE_BEAMS * P.beam_m, C.ESCAPE_MIN_CLEARANCE_M)
        s_of = []
        poses = C.escape_path(P, 0.0, 0.0, 0.0, speed, target, y_esc, sigma, s_out=s_of)
        self.assertEqual(len(poses), len(s_of))
        self.assertEqual(s_of[0], 0.0)
        return poses[-1], s_of[-1] / max(speed, C.U_FLOOR_MPS), y_esc

    def test_escape_envelope(self):
        (end_p, tau_p, y_esc), (end_s, tau_s, _) = self._escape_end(1), self._escape_end(-1)
        # one mover per side, each on that side's escape path exactly when the hull gets to its last pose
        a = mover_through(end_p.x, end_p.y, T0 + tau_p, direction=(1.0, 0.0))
        b = mover_through(end_s.x, end_s.y, T0 + tau_s, direction=(1.0, 0.0))
        frozen, timed = terrains([a, b])
        self.assertEqual(C.escape_side(P, frozen, 0.0, 0.0, 0.0, 2.0, (8.0, 0.0), y_esc), 1)
        self.assertIsNone(C.escape_side(P, timed, 0.0, 0.0, 0.0, 2.0, (8.0, 0.0), y_esc))
        # at the ATTEMPT time neither mover is on its path: only the path time makes them meet
        at_attempt = C.Terrain(bounds=BIG, statics=C.movers_at(timed, 0.0), goal=None)
        self.assertEqual(C.escape_side(P, at_attempt, 0.0, 0.0, 0.0, 2.0, (8.0, 0.0), y_esc), 1)
        # one side only blocked -> the other side
        frozen, timed = terrains([a])
        self.assertEqual(C.escape_side(P, timed, 0.0, 0.0, 0.0, 2.0, (8.0, 0.0), y_esc), -1)

    def test_brake_path(self):
        u = 2.0
        stop = u * P.reaction_s + u * u / (2.0 * P.max_decel_mps2)
        t_stop = C.brake_time_s(P, u, stop)
        self.assertAlmostEqual(t_stop, P.reaction_s + u / P.max_decel_mps2, places=9)
        self.assertAlmostEqual(C.brake_time_s(P, u, 0.5 * u * P.reaction_s), 0.5 * P.reaction_s, places=12)
        m = mover_through(stop, 0.0, T0 + t_stop)
        frozen, timed = terrains([m])
        self.assertTrue(C.brake_path_clear(P, frozen, 0.0, 0.0, 0.0, u))
        self.assertFalse(C.brake_path_clear(P, timed, 0.0, 0.0, 0.0, u))

    def test_head_on_free_width(self):
        T = 7.0
        m = mover_through(10.0, 0.0, T0 + T, direction=(0.0, 1.0))      # straddles the normal at contact time
        frozen, timed = terrains([m])
        need = C.HEAD_ON_FREE_WIDTH_BEAMS * P.beam_m + 3.0 * max(C.ESCAPE_CLEARANCE_BEAMS * P.beam_m,
                                                                C.ESCAPE_MIN_CLEARANCE_M)
        self.assertGreater(C.free_width(frozen, 10.0, 0.0, 0.0), need)
        self.assertGreater(C.free_width(frozen, 10.0, 0.0, 0.0, at_s=T), need)     # at_s ignored without movers
        self.assertEqual(C.free_width(timed, 10.0, 0.0, 0.0, at_s=T), 0.0)
        self.assertGreater(C.free_width(timed, 10.0, 0.0, 0.0, at_s=0.0), need)    # it is the contact time

    def test_validity_appearing_twin_rejects_line_of_sight(self):
        """Validity level, calm-twin placement (the evaluation path): frozen passes, time-aware rejects."""
        dt = 1.0 / 120.0
        rel_tick = int(round(T0 / dt))
        samples = [[k * 12, 0.3 * k, 0.0, 0.0, 3.0] for k in range(0, 600)]    # 3 m/s straight along +x (0.1 s)
        row = {"key": [42, 0, 0], "samples": samples, "end": {"reason": "timeout", "tick": samples[-1][0]}}
        x0 = 3.0 * T0
        motion = TW.TwinMotion(row, dt, rel_tick, x0, 0.0)
        placed = TW.place_appearing_twin(P, motion, 0.0, 2.0, 0.5, 0.0)
        self.assertTrue(placed["ok"])
        cx, cy = placed["center_xy"]
        m = mover_through(0.5 * (x0 + cx), 0.0, T0, direction=(0.0, 1.0), radius=0.2)
        frozen, timed = terrains([m], goal=M.Circle(150.0, 0.0, 1.0))
        r_frozen, _ = TW.validity_appearing_twin(P, frozen, motion, placed)
        r_timed, _ = TW.validity_appearing_twin(P, timed, motion, placed)
        self.assertEqual(r_frozen, [])
        self.assertIn("no_line_of_sight", r_timed)

    def test_fail_closed(self):
        m = mover_through(4.0, 0.0, T0)
        _, timed = terrains([m])
        unbound = dataclasses.replace(timed, t0=None)
        with self.assertRaises(ValueError):
            C._los_clear(unbound, 0.0, 0.0, 8.0, 0.0)
        with self.assertRaises(ValueError):
            C.terrain_at(unbound, -1.0)
        with self.assertRaises(ValueError):
            C.terrain_at(unbound, math.nan)
        ctx = mock.Mock(route=(), route_mandatory=(), bounds=BIG, static_obstacles=(M.Circle(0.0, 0.0, 0.5),),
                        goal=None, hold_circle=None, native_geometry=(), sa_movers=(m,))
        with self.assertRaises(ValueError):                   # the trailing statics are not the movers' t = 0 copies
            C.terrain_of(ctx)
        ctx.static_obstacles = (M.Circle(*m.position(0.0), m.radius_m),)
        self.assertEqual(C.terrain_of(ctx).mover_statics, 1)

    def test_no_movers_takes_the_old_path(self):
        """Without movers terrain_at is the identity and no time-aware helper is ever reached."""
        base = C.Terrain(bounds=BIG, statics=(M.Circle(4.0, 3.0, 0.5),), goal=None)
        self.assertIs(C.terrain_at(base, 12.0), base)
        self.assertIs(C.statics_at(base, 3.0), base.statics)
        y_esc = P.hy + 0.5 + C.ESCAPE_CLEARANCE_BEAMS * P.beam_m
        with mock.patch.object(C, "movers_at", side_effect=AssertionError("time-aware path taken")), \
                mock.patch.object(C, "_movers_clear", side_effect=AssertionError("time-aware path taken")):
            C.escape_side(P, base, 0.0, 0.0, 0.0, 2.0, (8.0, 0.0), y_esc)
            C.brake_path_clear(P, base, 0.0, 0.0, 0.0, 2.0)
            C.free_width(base, 10.0, 0.0, 0.0, at_s=4.0)
            C._los_clear(base, 0.0, 0.0, 8.0, 0.0)


class RealBasin(unittest.TestCase):
    """The journal's own appearing view of seed-42 keys."""

    def test_v1_context_is_unchanged(self):
        with v1():
            for vessel in VESSELS:
                ctx = J.appearing_admission_inputs("moving_basin", vessel, 2, 42, 0, 0)[0]
                self.assertIs(type(ctx), J._dynamic().TaskContext)
                self.assertFalse(hasattr(ctx, "sa_movers"))
                terrain = C.terrain_of(ctx)
                self.assertEqual((terrain.movers, terrain.mover_statics, terrain.t0), ((), 0, None))
                self.assertIs(C.terrain_at(terrain, 20.0), terrain)

    def test_v2_movers_are_the_runtime_objects_at_d0(self):
        with v2():
            for vessel in VESSELS:
                scenario = J.build_scenario("moving_basin", vessel, 2, 42, 3, 0)
                ctx = J.appearing_admission_inputs("moving_basin", vessel, 2, 42, 3, 0)[0]
                self.assertIsInstance(ctx, J._dynamic().TaskContext)
                self.assertEqual(type(ctx).__name__, "AppearingBasinContextV2")
                self.assertIs(J.AppearingBasinContextV2, type(ctx))          # module attribute (pickle by ref)
                envelope = J.vessel_envelope(vessel)
                movers = ctx.sa_movers
                self.assertEqual(len(movers), len(scenario.native_templates))
                # the runtime D7 objects (adapters build_candidate native branch: native_encounter at the cell dose)
                runtime = J._dynamic().native_encounter(J.d7_key(scenario), 0, envelope,
                                                        tuple(scenario.native_templates),
                                                        float(scenario.deadline_s)).intruders
                mu = J.moving_basin_v2_module().native_ratio(0, envelope.vessel_id)
                self.assertAlmostEqual(mu, 0.08, places=12)
                for a, b, tpl in zip(movers, runtime, scenario.native_templates):
                    self.assertEqual(a, b)
                    self.assertAlmostEqual(a.speed_mps, mu * envelope.top_speed_mps, places=12)
                    self.assertEqual(a.position(0.0), tpl.position(0.0))
                    for t in (0.0, 7.3, 31.0, 90.0):
                        self.assertEqual(a.position(t), b.position(t))
                moved = [math.hypot(a.position(20.0)[0] - a.position(0.0)[0], a.position(20.0)[1] - a.position(0.0)[1])
                         for a in movers if a.kind == "translate"]
                self.assertTrue(moved and min(moved) > 0.0)
                terrain = C.terrain_of(ctx)
                self.assertEqual(terrain.mover_statics, len(movers))
                self.assertEqual(terrain.statics[:len(terrain.statics) - len(movers)],
                                 tuple(J.d7_context(scenario).static_obstacles))
                bound = C.terrain_at(terrain, 20.0)
                self.assertEqual(C.statics_at(bound, 0.0)[-len(movers):],
                                 tuple(M.Circle(*a.position(20.0), a.radius_m) for a in movers))

    def test_v2_runtime_pool_objects_match(self):
        """Against the D7 runtime itself: the seed-42 per-level pool's D0 assignment (skipped without the pools)."""
        for vessel in VESSELS:
            path = J.pool_directory(None) / J.pool_file_name_mb2(vessel, 42)
            if not path.is_file():
                self.skipTest("moving basin v2 pools not deployed in %s (set USVBENCH_D7_POOL_DIR)" % path.parent)
            from types import SimpleNamespace
            cfg = SimpleNamespace(journal_task="moving_basin", vehicle=vessel, seed=42, journal_geometry_tier=2,
                                  journal_d7_pool=None, journal_d7_pool_dir=None, hazard_wall_version=1)
            with v2():
                pool, _ = J.resolve_d7_pool(cfg)
                for env in (0, 5, 11):
                    scenario = J.build_scenario("moving_basin", vessel, 2, 42, env, 0)
                    assignment = pool.assignment(J.d7_key(scenario), 0)
                    objects = assignment.candidate.request.encounter.intruders
                    ctx = J.appearing_admission_inputs("moving_basin", vessel, 2, 42, env, 0)[0]
                    self.assertEqual(len(objects), len(ctx.sa_movers))
                    for a, b in zip(ctx.sa_movers, objects):
                        for t in (0.0, 12.5, 40.0):
                            self.assertEqual(a.position(t), b.position(t))
                        self.assertEqual(a.radius_m, b.radius_m)

    def test_bridge_binds_the_attempt_time(self):
        """SA bridge, calm-twin placement on a v2 key: every validity call sees the terrain bound at tick x dt."""
        vessel = "blueboat_v2"
        with v2():
            ctx = J.appearing_admission_inputs("moving_basin", vessel, 2, 42, 1, 0)[0]
            scenario = J.build_scenario("moving_basin", vessel, 2, 42, 1, 0)
        terrain = C.terrain_of(ctx)
        envelope = J.vessel_envelope(vessel)
        dt, dec = 1.0 / 120.0, 2
        sx, sy = scenario.start_xy
        gx, gy = scenario.goal_xy
        L = math.hypot(gx - sx, gy - sy)
        ux, uy = (gx - sx) / L, (gy - sy) / L
        U = 2.0
        n = int(L / U / (12 * dt)) + 1
        yaw = math.atan2(uy, ux)
        samples = [[12 * k, sx + ux * U * 12 * k * dt, sy + uy * U * 12 * k * dt, yaw, U] for k in range(n)]
        samples[0][4] = 0.0
        row = {"key": [42, 1, 0], "samples": samples, "end": {"reason": "timeout", "tick": samples[-1][0]}}
        book = TW.TwinBook({}, {"1/0": row}, "test")
        bridge = SA.SAHazardBridge("moving_basin", SA.vessel_for(envelope), dt, dec, mode="live", speed_multiple=1.0,
                                   slots={"dynamic": 40, "appearing": 41}, own_speed_bound_mps=envelope.top_speed_mps,
                                   numpy_generator=RNG.numpy_generator,
                                   protocol_version=RNG.SCENARIO_PROTOCOL_VERSION, placement="twin")
        bridge.set_twin(book=book)
        motion = TW.TwinMotion(row, dt, 0, sx, sy)
        key = M.EpisodeKey(42, 1, 0, C.stream_group("moving_basin"))
        bridge.reset_rows({1: SA.RowSpec(key, terrain, float(scenario.nominal_route_length_m), motion.pose(0.0),
                                         [("appearing", 1)])})
        seen = []
        real = TW.validity_appearing_twin

        def spy(p, terr, mot, placed):
            seen.append((terr.t0, mot.t0_tick * dt, len(terr.movers)))
            return real(p, terr, mot, placed)

        tick = 0
        with mock.patch.object(TW, "validity_appearing_twin", spy):
            bridge.substep({1: 0}, {1: motion.pose(0.0)})
            while tick + dec <= row["end"]["tick"] and SA.SAHazardBridge._open(bridge.rows[1]["channels"][0]):
                tick += 1
                bridge.substep({1: tick}, {1: motion.pose(tick * dt)})
                tick += 1
                bridge.control({1: tick}, {1: motion.pose(tick * dt)})
        st = bridge.finish(1, "timeout")
        self.assertTrue(seen)
        for t0, t_release, k in seen:
            self.assertEqual(t0, t_release)
            self.assertEqual(k, len(ctx.sa_movers))
        rel = st["channels"][0]["release"]
        if rel is not None:
            self.assertEqual(rel["time_aware_movers"], {"rule": C.TIME_AWARE_MOVERS_RULE, "t0_s": rel["time_s"],
                                                        "movers": len(ctx.sa_movers)})


if __name__ == "__main__":
    unittest.main()
