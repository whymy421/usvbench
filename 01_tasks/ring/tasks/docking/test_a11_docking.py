"""A11 stage 3 wiring part 2: docking (tasks/docking/a11_docking.py), CPU tests.

The REAL DockingEnv on the CPU harness of test_journal_docking_env.py (stubbed Isaac Lab; scripted motion = plumbing,
not physics), the REAL preflight and trainer pieces in run_training's order (scripts/a11_family_test_support.py).
Every return of the tier tests is recomputed FROM THE REWARDS THE SKRL-LIKE RECORDER RECEIVES (= what PPO is fed).
The env runs the class-default docking reward version (3; ppo_task_versions_g77s26) unless a test sets another.

Run: python -B tasks/docking/test_a11_docking.py   (CPU, 1 thread)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import torch  # noqa: E402

torch.set_num_threads(1)
import test_journal_docking_env as D  # noqa: E402  (installs the stubs; its tests are not collected here)
import a11_family_test_support as H  # noqa: E402
import importlib  # noqa: E402

A = importlib.import_module("tasks._shared.ppo_vnext_a11")
TM = importlib.import_module("tasks._shared.ppo_vnext_a11_terms")
AD = importlib.import_module("tasks.docking.a11_docking")
DT = H.CONTROL_DT
TASK = "journal:docking"
CAPS = {"time": 2.0, "obstacle": 2.0, "astern": 2.0, "circle": 1.0, "dock_entry": 1.0}
FULL = H.FULL_BASE + H.NEW_TERMS + ["--a11-rw-dock-entry", "on"]
_POOLS = {}


def pool(n, vessel="blueboat_v2", walls=True, episodes=2):
    """The harness's REAL pool algorithm (test_journal_docking_env.small_pool) on an n-env grid."""
    if (n, vessel) not in _POOLS:
        dyn, jd, pool_io = D.dynamic, D.jd, D.pool_io
        envelope = jd.d7_envelope(dyn, vessel)
        suite = dyn.DynamicSuiteConfig(enabled=True, vessel_id=vessel)
        cells = [(e, k) for e in range(n) for k in range(episodes)]
        scenarios = {ek: jd.build_scenario(vessel, 2, D.SEED, ek[0], ek[1], walls) for ek in cells}
        offered = [dyn.EpisodeKey(D.SEED, e, k, "d7_docking") for e, k in cells]
        admitted = dyn.admit_ladders([(key, dyn.build_ladder(jd.d7_context(dyn, scenarios[ek], envelope), key,
                                                             suite)) for ek, key in zip(cells, offered)])
        doc = pool_io.pool_to_document(admitted, vessel=vessel, tier=2, seed=D.SEED, num_envs=n, episodes=episodes,
                                       offered=offered, suite=suite,
                                       geometry_ids={ek: sc.geometry_id for ek, sc in scenarios.items()},
                                       berth_walls=walls)
        _POOLS[(n, vessel)] = pool_io.pool_from_document(doc)
    return _POOLS[(n, vessel)]


def make_cfg(n):
    cfg = D.CFG_CLASS["blueboat_v2"]()
    cfg.berth_walls = True
    cfg.sim.gravity = (0.0, 0.0, -9.81)
    cfg.scene.num_envs = n
    cfg.visual.enable_water = False
    D.JC.apply_journal_conditions(cfg, D.JC.resolve_journal_conditions(presets=[], seed=D.SEED))
    cfg.journal_d7_pool = pool(n)
    return cfg


def make_env(attrs, n):
    cfg = make_cfg(n)
    for key, value in attrs.items():
        setattr(cfg, key, value)
    return D.docking_env.DockingEnv(cfg)


def build(n):
    def f(blk):
        cfg = make_cfg(n)
        H.A11T.configure(cfg, blk)
        return D.docking_env.DockingEnv(cfg)
    return f


def rot(xy, theta):
    c, s = math.cos(theta), math.sin(theta)
    return (c * xy[0] - s * xy[1], s * xy[0] + c * xy[1])


def info(env, i):
    sc = env._jd_scenarios[i]
    theta = float(sc.berth_heading_rad)
    path = [tuple(float(v) for v in sc.start_xy)] + [rot(tuple(float(v) for v in w), theta)
                                                      for w in sc.layout.waypoints]
    lines = env._a11.lines[i] if env._a11 is not None and env._a11.lines[i] is not None else A.episode_lines(
        "docking", "blueboat_v2", float(sc.deadline_s), [], A.referee.load_table())
    return {"route": path, "lines": lines, "theta": theta, "berth": dict(sc.berth)}


def plan_dock(fraction, then_out=None):
    """start -> run-up point -> mouth -> berth centre (the layout's admitted vias), arriving at the centre at
    fraction x (T_std - dwell) and stopping there on the berth heading (the 5 s dwell then settles the success)."""
    return H.plan_path(lambda inf: inf["route"],
                       lambda inf, length: length / (fraction * (inf["lines"]["standard_time_s"] - 5.0)), then_out)


OUT = lambda inf: 500.0     # noqa: E731


class Preflight(unittest.TestCase):
    def test_carried_and_refused(self):
        blk = H.preflight(TASK, "blueboat", FULL + ["--a11-obs-speed-norm", "vessel_top",
                                                    "--a11-mixture-exceptions", "calm"])["a11"]
        self.assertEqual(blk["switches"]["rw_dock_entry"], "on")
        for extra in (["--a11-obs-yawrate-norm", "vessel_rmax"], ["--a11-rw-dock-entry", "on"],
                      ["--a11-rw-terminal", "tiers5", "--a11-rw-offline", "on"], ["--a11-obs-sk-timer", "on"]):
            with self.assertRaises(H.T.TrainingRefusal, msg=str(extra)):
                H.preflight(TASK, "blueboat", extra)
        self.assertEqual(H.A11T.DOCKING_BERTH_WALLS, bool(D.CFG_CLASS["blueboat_v2"]().berth_walls))


class FiveTiers(unittest.TestCase):
    def test_tiers_inside_spec_intervals_and_ordered(self):
        plans = [plan_dock(0.6), plan_dock(1.3), H.plan_stay(), H.plan_astern(5.0, speed=0.3), H.plan_spin(1.0),
                 H.plan_out_at(30, OUT), plan_dock(0.6, then_out=(0.99, OUT))]
        expected = [("on_time", "on_time"), ("late", "late"), ("stay", "safe_failure"),
                    ("astern 5 s", "abnormal_timeout"), ("spin", "abnormal_timeout"), ("out @30", "dangerous"),
                    ("99% then out", "dangerous")]
        pipe = H.Pipeline(TASK, "blueboat", FULL, build(len(plans)), plans, info)
        try:
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=4000)
            table = H.tier_rows(self, pipe, rewards, flags, outcome, expected, CAPS)
            summary = pipe.installed.summary()
        finally:
            pipe.close()
        H.print_table("docking, BlueBoat (reward version %s), every reward switch on (10 Hz, 1/50, gamma vnext)"
                      % summary["env"]["docking"]["reward_version"], table)
        returns = {row[0]: row[4] for row in table}
        for row in table:
            self.assertTrue(row[5], row)
        self.assertTrue(returns["on_time"] > returns["late"] > returns["stay"] > max(returns["astern 5 s"],
                        returns["spin"]) > max(returns["out @30"], returns["99% then out"]))
        self.assertEqual(outcome[0]["code"], 1)
        self.assertGreater(outcome[0]["stage3_terms_raw"]["dock_entry"], -1e-12)
        self.assertTrue(summary["consistent"], summary["problems"])


class TenVersusSixty(unittest.TestCase):
    def test_same_trajectory_returns(self):
        plans = [plan_dock(0.7), H.plan_out_at(61, OUT), H.plan_spin(1.0)]
        out = {}
        for hz, budget in (("10", "16000"), ("60", "96000")):
            args = ["--a11-rw-terminal", "tiers5", "--a11-gamma-rule", "vnext", "--a11-decision-hz", hz,
                    "--a11-rw-scale", "vnext", "--budget-timesteps", budget, "--a11-rw-dock-entry", "on"] + H.NEW_TERMS
            pipe = H.Pipeline(TASK, "blueboat", args, build(len(plans)), plans, info)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=40000)
                out[hz] = ([H.discounted(r, pipe.gamma) / pipe.scale() for r in rewards],
                           [o["tier"] for o in outcome], [len(r) for r in rewards])
            finally:
                pipe.close()
        r10, r60 = out["10"][0], out["60"][0]
        self.assertEqual(out["10"][1], out["60"][1])
        for a, b in zip(r10, r60):
            self.assertLessEqual(abs(a - b), 0.01 * max(abs(a), abs(b)), (a, b))
        print("\n  docking, 10 Hz vs 60 Hz returns (raw): %s vs %s; tiers %s; PPO steps %s vs %s"
              % (["%.4f" % v for v in r10], ["%.4f" % v for v in r60], out["10"][1], out["10"][2], out["60"][2]))


class Terms(unittest.TestCase):
    def run_pair(self, extra, plans, ticks, base=None):
        base = {"rw_terminal": "tiers5"} if base is None else base
        outs = []
        for attrs in (base, dict(base, **extra)):
            env = make_env(attrs, len(plans))
            script = H.Script(env, plans, info)
            env.reset()
            rows, ledger = [], []
            for k in range(ticks):
                _, r, te, tr, _ = env.step(torch.zeros(len(plans), 2))
                if k == 0:
                    first = dict(script.info[0])          # the FIRST episode's scenario (the row resets at its end)
                rows.append(r.double().clone())
                ledger.append({k: float(v[0]) for k, v in env._a11.ep_terms.items()})
                if bool((te | tr).any()):
                    break
            env.first_info = first
            outs.append((env, torch.stack(rows), ledger))
        return outs

    def test_dock_entry_charge_once(self):
        """rw_dock_entry: one charge, on the tick the bow point crosses the mouth line, = min(1, max(0, v / (0.25 U)
        - 1)^2) with v the scripted speed (recomputed here from the berth frame and the hull's forward extent)."""
        plans = [plan_dock(0.5)]
        (env0, r0, _), (env1, r1, _) = self.run_pair({"rw_dock_entry": "on"}, plans, 3000)
        diff = (r1 - r0)[:, 0]
        charged = (diff.abs() > 1e-9).nonzero().flatten().tolist()
        self.assertEqual(len(charged), 1)
        inf = {k: v for k, v in env1.first_info.items() if k not in ("path", "path_len", "speed")}
        f = plan_dock(0.5)
        opening = float(inf["berth"]["opening_x_m"])
        bow = env1._a11.bow_offset
        theta = inf["theta"]
        prev = None
        cross_tick, speed = None, None
        for k in range(3000):
            x, y, yaw, vx, vy = f((k + 1) * DT, inf)
            bx, by = x + bow * math.cos(yaw), y + bow * math.sin(yaw)
            lx = math.cos(theta) * bx + math.sin(theta) * by
            if prev is not None and prev < opening <= lx:
                cross_tick, speed = k, math.hypot(vx, vy)
                break
            prev = lx
        self.assertEqual(cross_tick, charged[0])
        u = A.top_speed_mps("blueboat")
        want = min(1.0, max(0.0, speed / (0.25 * u) - 1.0) ** 2)
        self.assertAlmostEqual(-float(diff[charged[0]]), want, places=5)
        print("\n  dock entry: bow crossed the mouth at tick %d at %.3f m/s -> charge %.4f (want %.4f)"
              % (cross_tick, speed, -float(diff[charged[0]]), want))

    def test_progress_polyline_and_old_shaping_out(self):
        """rw_progress_amp: the old shaping (distance term, alignment, braking) out; Phi along start -> alignment
        point -> centre; |dPhi| per tick against one tick of motion (no jump at the segment latch)."""
        g = 0.9999
        plans = [plan_dock(0.8)]
        (env0, r0, l0), (env1, r1, l1) = self.run_pair({"rw_progress_amp": "vnext", A.PROGRESS_GAMMA_FIELD: g},
                                                        plans, 3000)
        wire = 0.0
        prev_led = {k: 0.0 for k in l1[0]}
        for k in range(len(l1) - 1):
            phi = l1[k]["progress"] - prev_led["progress"]
            old = l1[k]["old_removed"] - prev_led["old_removed"]
            wire = max(wire, abs(float(r1[k, 0] - r0[k, 0]) - (phi - old)))
            prev_led = l1[k]
        a11 = env1._a11
        self.assertLess(wire, 1e-4)
        last = l1[-2]
        self.assertGreater(last["progress"], 15.0)            # Phi climbed to ~20 before the success step
        print("\n  docking progress: %d ticks to the success, worst |diff - (new - old)| %.2e; progress sum before "
              "the end %.3f, old shaping removed %.3f (alignment point %.2f m outside the mouth)"
              % (len(l1), wire, last["progress"], last["old_removed"], 2.0 * a11.scale))

    def test_progress_continuity(self):
        attrs = {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", A.PROGRESS_GAMMA_FIELD: 0.9999}
        env = make_env(attrs, 2)
        H.Script(env, [plan_dock(0.9), plan_dock(1.1)], info)
        env.reset()
        a = env._a11
        prev = a.phi_prev.clone()
        worst = 0.0
        speeds = None
        for k in range(4000):
            if speeds is None and env._a11.lines[0] is not None:
                speeds = [H.polyline_length(info(env, i)["route"]) / (f * (info(env, i)["lines"]["standard_time_s"]
                                                                           - 5.0)) for i, f in ((0, 0.9), (1, 1.1))]
            _, _, te, tr, _ = env.step(torch.zeros(2, 2))
            done = te | tr
            now = a.phi_prev.clone()
            for i in range(2):
                if not bool(done[i]):
                    step = 20.0 * speeds[i] * DT / float(a.route_total[i])
                    worst = max(worst, abs(float(now[i] - prev[i])) / step)
            prev = torch.where(done, torch.zeros_like(now), now)
            if bool(done.all()):
                break
        print("\n  docking progress continuity: worst |dPhi| = %.3f ticks of motion (the scripted path follows the "
              "layout vias, not the alignment polyline)" % worst)
        self.assertLess(worst, 1.6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
