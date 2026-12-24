"""A11 stage 3 wiring part 2: path following (tasks/path_following/a11_path_following.py), CPU tests.

The REAL PathFollowingEnv on its CPU fixture (f3_fixtures; scripted motion = plumbing, not physics), the REAL preflight
and trainer pieces in run_training's order (scripts/a11_family_test_support.py). Every return of the tier tests is
recomputed FROM THE REWARDS THE SKRL-LIKE RECORDER RECEIVES (= what PPO is fed).

Run: python -B tasks/path_following/tests_journal/test_a11_path_following.py   (CPU, 1 thread)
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
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
import torch  # noqa: E402

torch.set_num_threads(1)
import f3_fixtures as F  # noqa: E402

F.install_isaaclab_stubs()
import a11_family_test_support as H  # noqa: E402

A = F.load("_shared.ppo_vnext_a11")
TM = F.load("_shared.ppo_vnext_a11_terms")
DT = H.CONTROL_DT
TASK = "journal:path_following"
CAPS = {"time": 2.0, "obstacle": 2.0, "astern": 2.0, "circle": 1.0, "offline": 1.0}
FULL = H.FULL_BASE + H.NEW_TERMS + ["--a11-rw-offline", "on"]
EPISODES = 3


def make_env(attrs, n):
    cfg = F.journal_cfg("blueboat_v2", num_envs=n, episodes=EPISODES)
    for key, value in attrs.items():
        setattr(cfg, key, value)
    return F.make_env(cfg)


def build(n):
    def f(blk):
        cfg = F.journal_cfg("blueboat_v2", num_envs=n, episodes=EPISODES)
        H.A11T.configure(cfg, blk)
        return F.make_env(cfg)
    return f


def info(env, i):
    layout = env._journal_layouts[i]
    route = [tuple(float(v) for v in q) for q in F.jpf.route_of(layout)]
    lines = env._a11.lines[i] if env._a11 is not None and env._a11.lines[i] is not None else A.episode_lines(
        "path_following", "blueboat_v2", float(layout.deadline_s), [], A.referee.load_table())
    return {"route": route, "lines": lines, "radius": float(layout.params["gate_radius_m"])}


def plan_route(fraction, then_out=None):
    """Along the route through every gate centre, the last gate reached at fraction x T_std."""
    return H.plan_path(lambda inf: inf["route"],
                       lambda inf, length: length / (fraction * inf["lines"]["standard_time_s"]), then_out)


OUT = lambda inf: 500.0     # noqa: E731


class Preflight(unittest.TestCase):
    def test_carried_and_refused(self):
        blk = H.preflight(TASK, "blueboat", FULL)["a11"]
        self.assertEqual(blk["switches"]["rw_offline"], "on")
        rule = H.preflight(TASK, "wamv", ["--a11-budget-rule", "vnext", "--a11-decision-hz", "10"])
        print("\n  path following budget rule, WAM-V 10 Hz: %d PPO steps = %.0f s per env (medians %.2f / %.2f s)"
              % (rule["budget_timesteps"], rule["a11"]["budget"]["simulated_s_per_env"],
                 rule["a11"]["budget"]["rule"]["standard_time_median_s"],
                 rule["a11"]["budget"]["rule"]["standard_time_median_blueboat_s"]))
        for extra in (["--a11-obs-speed-norm", "vessel_top"], ["--a11-obs-yawrate-norm", "vessel_rmax"],
                      ["--a11-rw-offline", "on"], ["--a11-obs-sk-timer", "on"],
                      ["--a11-rw-terminal", "tiers5", "--a11-rw-sk-window", "on"],
                      ["--a11-mixture-exceptions", "calm"]):
            with self.assertRaises(H.T.TrainingRefusal, msg=str(extra)):
                H.preflight(TASK, "blueboat", extra)


class FiveTiers(unittest.TestCase):
    def test_tiers_inside_spec_intervals_and_ordered(self):
        plans = [plan_route(0.6), plan_route(1.3), H.plan_stay(), H.plan_astern(5.0), H.plan_spin(1.0),
                 H.plan_out_at(30, OUT), plan_route(0.6, then_out=(0.9, OUT))]
        # (90 %, not 99 %: 99 % of the route is already inside the last gate circle, which ends the episode a success)
        expected = [("on_time", "on_time"), ("late", "late"), ("stay", "safe_failure"),
                    ("astern 5 s", "abnormal_timeout"), ("spin", "abnormal_timeout"), ("out @30", "dangerous"),
                    ("90% then out", "dangerous")]
        pipe = H.Pipeline(TASK, "blueboat", FULL, build(len(plans)), plans, info)
        try:
            rewards, flags, outcome = pipe.run_first_episodes(max_steps=4000)
            table = H.tier_rows(self, pipe, rewards, flags, outcome, expected, CAPS)
            summary = pipe.installed.summary()
        finally:
            pipe.close()
        H.print_table("path following, BlueBoat, every reward switch on (10 Hz, 1/50, gamma vnext)", table)
        returns = {row[0]: row[4] for row in table}
        for row in table:
            self.assertTrue(row[5], row)
        self.assertTrue(returns["on_time"] > returns["late"] > returns["stay"] > max(returns["astern 5 s"],
                        returns["spin"]) > max(returns["out @30"], returns["90% then out"]))
        self.assertEqual(outcome[0]["code"], 1)
        self.assertLess(returns["90% then out"], -48.0)
        self.assertTrue(summary["consistent"], summary["problems"])


class TenVersusSixty(unittest.TestCase):
    def test_same_trajectory_returns(self):
        plans = [plan_route(0.7), H.plan_out_at(61, OUT), H.plan_astern(5.0), H.plan_spin(1.0)]
        out = {}
        for hz, budget in (("10", "16000"), ("60", "96000")):
            args = ["--a11-rw-terminal", "tiers5", "--a11-gamma-rule", "vnext", "--a11-decision-hz", hz,
                    "--a11-rw-scale", "vnext", "--budget-timesteps", budget, "--a11-rw-offline", "on"] + H.NEW_TERMS
            pipe = H.Pipeline(TASK, "blueboat", args, build(len(plans)), plans, info)
            try:
                rewards, flags, outcome = pipe.run_first_episodes(max_steps=40000)
                out[hz] = ([H.discounted(r, pipe.gamma) / pipe.scale() for r in rewards],
                           [o["tier"] for o in outcome], [len(r) for r in rewards], pipe.hold.summary())
            finally:
                pipe.close()
        r10, r60 = out["10"][0], out["60"][0]
        self.assertEqual(out["10"][1], out["60"][1])
        for a, b in zip(r10, r60):
            self.assertLessEqual(abs(a - b), 0.01 * max(abs(a), abs(b)), (a, b))
        print("\n  path following, 10 Hz vs 60 Hz returns (raw): %s vs %s; tiers %s; PPO steps %s vs %s"
              % (["%.4f" % v for v in r10], ["%.4f" % v for v in r60], out["10"][1], out["10"][2], out["60"][2]))


class Decomposition(unittest.TestCase):
    def run_pair(self, extra, plans, ticks):
        base = {"rw_terminal": "tiers5"}
        outs = []
        for attrs in (base, dict(base, **extra)):
            env = make_env(attrs, len(plans))
            H.Script(env, plans, info)
            env.reset()
            rows, gates, ledger = [], [], []
            for _ in range(ticks):
                _, r, te, tr, _ = env.step(torch.zeros(len(plans), 2))
                if bool((te | tr).any()):
                    raise AssertionError("an episode ended inside the decomposition window")
                rows.append(r.double().clone())
                gates.append(int(env._journal_oracle.next_gate[0]))
                ledger.append({k: float(v[0]) for k, v in env._a11.ep_terms.items()})
            outs.append((env, torch.stack(rows), gates, ledger))
        return outs

    def test_progress_gate_bonus_out_line_phi_in(self):
        """rw_progress_amp: diff = (gamma Phi' - Phi) - (old distance progress + gate bonus). The new part is
        recomputed here with an independent nearest-point projection (current or previous segment) and compared tick
        by tick with the env's; the removed old part carries the gate bonus at every gate switch."""
        g = 0.9999
        plans = [plan_route(0.8)]
        (env0, r0, _, _), (env1, r1, gates, ledger) = self.run_pair(
            {"rw_progress_amp": "vnext", A.PROGRESS_GAMMA_FIELD: g}, plans, 1500)
        inf = info(env1, 0)
        route = inf["route"]
        f = plan_route(0.8)
        cum = [0.0]
        for a, b in zip(route[:-1], route[1:]):
            cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        total = cum[-1]
        inf2 = dict(inf, start=route[0], yaw=0.0)
        phi_prev, worst_new, worst_wire, n_switch, bonus_ticks = 0.0, 0.0, 0.0, 0, []
        prev_led = {k: 0.0 for k in ledger[0]}
        for k in range(1500):
            x, y, *_ = f((k + 1) * DT, inf2)
            cur = min(max(gates[k], 1), 4)
            best = None
            for seg in (cur, max(cur - 1, 1)):
                (ax, ay), (bx, by) = route[seg - 1], route[seg]
                ex, ey = bx - ax, by - ay
                ll = ex * ex + ey * ey
                t = min(1.0, max(0.0, ((x - ax) * ex + (y - ay) * ey) / ll))
                d = math.hypot(x - ax - t * ex, y - ay - t * ey)
                if best is None or d < best[0]:
                    best = (d, cum[seg - 1] + t * math.sqrt(ll))
            phi = 20.0 * min(1.0, best[1] / total)
            new = g * phi - phi_prev
            phi_prev = phi
            new_env = ledger[k]["progress"] - prev_led["progress"]
            old_env = ledger[k]["old_removed"] - prev_led["old_removed"]
            prev_led = ledger[k]
            worst_new = max(worst_new, abs(new - new_env))
            worst_wire = max(worst_wire, abs(float(r1[k, 0] - r0[k, 0]) - (new_env - old_env)))
            if k > 0 and gates[k] != gates[k - 1]:
                n_switch += 1
                bonus_ticks.append(old_env)
        bonus = float(env1.cfg.reference_reward_gate_bonus)
        self.assertLess(worst_new, 1e-5)
        self.assertLess(worst_wire, 1e-5)
        self.assertGreater(n_switch, 0)
        for value in bonus_ticks:
            self.assertGreater(value, 0.5 * bonus)
        print("\n  path following progress: %d gate switches in 1500 ticks; worst |new(test) - new(env)| %.2e, worst "
              "|diff - (new - old)| %.2e; old removed at the switches %s (gate bonus %.1f); Phi now %.3f"
              % (n_switch, worst_new, worst_wire, ["%.2f" % v for v in bonus_ticks], bonus,
                 float(env1._a11.phi_prev[0])))

    def test_offline_charge(self):
        """rw_offline on the first segment at a constant lateral offset e: h = (e / R)^2 every tick."""
        e = 0.8

        def plan(t, inf):
            (ax, ay), (bx, by) = inf["route"][0], inf["route"][1]
            ll = math.hypot(bx - ax, by - ay)
            ux, uy = (bx - ax) / ll, (by - ay) / ll
            r = 0.5 * t
            return ax + ux * r - uy * e, ay + uy * r + ux * e, math.atan2(uy, ux), ux * 0.5, uy * 0.5
        (env0, r0, _, _), (env1, r1, gates, _) = self.run_pair({"rw_offline": "on"}, [plan], 600)
        self.assertEqual(set(gates), {1})
        t_ext = float(env1._a11.extreme[0])
        radius = float(env1._journal_oracle.gate_radius[0])
        want = -1.0 * min(1.0, (e / radius) ** 2) * DT / t_ext
        diff = (r1 - r0)[:, 0]
        self.assertLess(float((diff[1:] - want).abs().max()), 2e-7)
        print("\n  offline charge at e = %.2f m, R = %.2f m: per tick %.3e (want %.3e)"
              % (e, radius, float(diff[5]), want))


class ProgressContinuity(unittest.TestCase):
    def test_line_progress_in_the_env(self):
        """On the route (through the gate centres) and cutting every corner 0.5 R inside: |dPhi| per tick vs one
        tick of motion; the gate switches happen where the referee says (oracle next_gate)."""
        def cut(offset):
            def f(t, inf):
                pts = inf["route"]
                path = [pts[0]]
                for k in range(1, len(pts) - 1):
                    a, b, c = pts[k - 1], pts[k], pts[k + 1]
                    u = ((b[0] - a[0]), (b[1] - a[1]))
                    w = ((c[0] - b[0]), (c[1] - b[1]))
                    lu, lw = math.hypot(*u), math.hypot(*w)
                    back = (b[0] - u[0] / lu * offset * 2.0, b[1] - u[1] / lu * offset * 2.0)
                    fwd = (b[0] + w[0] / lw * offset * 2.0, b[1] + w[1] / lw * offset * 2.0)
                    path += [back, fwd]
                path.append(pts[-1])
                return H.polyline_motion(path, 2.0, t)
            return f
        attrs = {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", A.PROGRESS_GAMMA_FIELD: 0.9999}
        env = make_env(attrs, 2)
        H.Script(env, [lambda t, inf: H.polyline_motion(inf["route"], 2.0, t), cut(1.0)], info)
        env.reset()
        a = env._a11
        prev = a.phi_prev.clone()
        total = a.route_total.clone()
        worst = [0.0, 0.0]
        at_switch = [0.0, 0.0]
        gates_prev = env._journal_oracle.next_gate.clone()
        for _ in range(3000):
            _, _, te, tr, _ = env.step(torch.zeros(2, 2))
            done = te | tr
            now = a.phi_prev.clone()
            gates = env._journal_oracle.next_gate.clone()
            for i in range(2):
                if bool(done[i]):
                    continue
                jump = abs(float(now[i] - prev[i])) / (20.0 * 2.0 * DT / float(total[i]))
                worst[i] = max(worst[i], jump)
                if int(gates[i]) != int(gates_prev[i]):
                    at_switch[i] = max(at_switch[i], jump)
            prev = torch.where(done, torch.zeros_like(now), now)
            gates_prev = gates
            if bool(done.all()):
                break
        print("\n  path following line progress in the env: on the route worst |dPhi| = %.3f ticks of motion (at the "
              "gate switch %.3f); cutting corners 1 m inside: worst %.3f (at the switch %.3f) - the corner-bisector "
              "jump of owner answer 2, see the part-1 report section 2" % (worst[0], at_switch[0], worst[1],
                                                                            at_switch[1]))
        self.assertLess(worst[0], 1.05)
        self.assertLess(at_switch[1], 1.05)
        self.assertGreater(worst[1], 1.5)                    # the known inside-corner jump is there


if __name__ == "__main__":
    unittest.main(verbosity=2)
