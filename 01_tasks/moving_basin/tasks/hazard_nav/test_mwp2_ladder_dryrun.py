"""MW-P2 (史进 12-11): 200-step CPU dry run of the moving basin v2 TRAINING env with the d1_d2 mixture that mixes the
ladder in (L1 = the dynamic D1 slot, L2 = the dynamic D2 slot; 总管 12-11: 6 calm / 7 D1 / 7 D2, one slot per category).

CPU, REAL HazardNavEnv on the journal_test_support stub (boat held still), training seed 90001 (training_smoke),
SA rule state_anchored_v4, mixture mode d1_d2, 6 envs, episodes cut to 10 control steps by the twin deadline, 200
control steps = one 20-episode block per env. Every D7 assignment the env asks for is logged and checked against the
mixture: a dynamic@D1 / dynamic@D2 episode gets the route-anchored pool's assignment at THAT dose (admitted: its movers
run at PINNED_LADDER[blueboat_v2][dose] x top speed; not admitted: the D0 movers), every other episode the D24 object
with the D0 movers; per env the block holds 6 / 7 / 7 and each category once per level.

Run: python -B tasks/hazard_nav/test_mwp2_ladder_dryrun.py      (CPU, 1 thread)
"""
from __future__ import annotations

import collections
import importlib
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ["USVBENCH_MOVING_BASIN_VERSION"] = "2"
os.environ["USVBENCH_SA_RULE"] = "state_anchored_v4"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

torch.set_num_threads(1)
import journal_test_support as S  # noqa: E402

RESTORE = S.install_isaaclab_stubs()
FAM = S.load_family()
J = FAM.journal

TASK, VESSEL, TRAIN_SEED, STEPS, EP_STEPS = "moving_basin", "blueboat_v2", 90001, 200, 10
N = int(os.environ.get("MWP2_DRY_N", "6"))     # envs (fewer = fewer online admissions on a slow CPU; >= 1)


def imp(name):
    return importlib.import_module(S.ROOT + "." + name)


class LadderDryRun(unittest.TestCase):
    def test_200_steps(self):
        TP, TH = imp("hazard_nav.training_pool"), imp("_shared.training_hazards")
        TM, AC = imp("_shared.conditions.training_mixture"), imp("_shared.conditions.appearing.config")
        MB = imp("_shared.moving_basin_v2")
        m = TM.TrainingMixture(seed=TRAIN_SEED, task=TASK, vessel=VESSEL, appearing_wired=TASK in AC.WIRED_TASKS,
                               purpose="training_smoke", mode="d1_d2", hazard_rule="state_anchored_v4")
        self.assertEqual((m.block_length, m.calm_slots, m.rotating_pair), (20, 6, False))
        self.assertIn("dynamic=D1", m.required_tokens())
        cfg = S.journal_cfg(FAM, TASK, VESSEL, tokens=m.required_tokens(), seed=TRAIN_SEED, num_envs=N)
        cfg.seed = TRAIN_SEED
        pools = TP.training_pools(cfg, m, cache=TH.TrainingHazardCache(), purpose="training_smoke")
        self.assertEqual(pools["d7"].gate.slot_doses, (1, 2))
        log = []
        real = pools["d7"].assignment

        def spy(key, dose):
            out = real(key, dose)
            log.append((int(key.env), int(key.episode), int(dose), out))
            return out
        pools["d7"].assignment = spy
        cfg.journal_d7_pool, cfg.journal_appearing_pool = pools["d7"], pools["appearing"]
        cfg.journal_training_mixture = m
        env = S.make_env(FAM, cfg)
        env.robot.integrate = lambda dt: None
        bridge = env._d7_bridge
        self.assertTrue(bridge.d0_movers)
        top = J.vessel_envelope(VESSEL).top_speed_mps
        env.reset()
        served = {}
        import time
        t0 = time.time()
        for step in range(STEPS):
            env._journal_twin.deadline[:] = EP_STEPS * FAM.plans.CONTROL_DT_S
            env.step(S.zero_action(env))
            if step % 10 == 9:                         # progress on a slow CPU (flushed, so a cut log shows it)
                adm = pools["d7"].gate.cache.admission_log()["suites"].get("dynamic", {})
                print("DRYRUN-PROGRESS step %d / %d, %.0f s, rows served %d, d7 admissions %s"
                      % (step + 1, STEPS, time.time() - t0, len(log), adm.get("by_dose")), flush=True)
            for e, ep, _, out in log:                  # check every row once, while it runs
                if (e, ep) in served:
                    continue
                comp, dose = m._slot_d1_d2(e, ep)
                if bridge.is_not_admitted(e):
                    row = bridge.moving_row(e)
                    self.assertIsNotNone(row, (e, ep))
                    bound = row["obstacle_speed_bound_mps"]
                    kind = "na"
                else:
                    episode = bridge.inner.adapter.episodes[e]
                    self.assertEqual(comp, "dynamic", (e, ep))
                    self.assertEqual(int(episode.assignment.candidate.request.encounter.dose), dose, (e, ep))
                    bound = max(float(o.speed_bound_mps) for o in episode.objects)
                    kind = "admitted"
                want = MB.native_ratio(dose if (comp == "dynamic" and kind == "admitted") else 0, VESSEL) * top
                self.assertAlmostEqual(bound, want, places=9, msg=(e, ep, comp, dose, kind))
                served[(e, ep)] = (comp, dose, kind, round(bound, 6))
        per_env = collections.defaultdict(list)
        for (e, ep), v in sorted(served.items()):
            per_env[e].append((ep, v))
        lines = []
        for e in range(N):
            rows = [v for ep, v in per_env[e] if ep < 20]
            self.assertEqual(len(rows), 20, "env %d finished only %d episodes of block 0" % (e, len(rows)))
            self.assertEqual([[d for _, d, _, _ in rows].count(i) for i in range(3)], [6, 7, 7])
            for level in (1, 2):
                self.assertEqual(sorted(c.split(".")[0] for c, d, _, _ in rows if d == level), sorted(m.suites))
            ladder = [(ep, v) for ep, v in per_env[e] if v[0] == "dynamic"]
            lines.append("env %d: %d episodes served, ladder rows %s" % (e, len(per_env[e]), ladder))
        counts = collections.Counter("%s@D%d/%s" % (c.split(".")[0], d, k) for c, d, k, _ in served.values())
        print("\nDRYRUN %d control steps, %d envs, %d episodes served" % (STEPS, N, len(served)))
        print("\n".join(lines))
        print("served by (suite@dose/kind): %s" % dict(sorted(counts.items())))
        print("pool admission log: %s" % {k: {x: v[x] for x in ("keys_served_d1", "admitted", "not_admitted")}
                                           for k, v in pools["d7"].gate.cache.admission_log()["suites"].items()})
        # review 12-11 item 3: per-dose evidence; every assigned ladder start is served at its own dose
        by_dose = pools["d7"].gate.cache.admission_log()["suites"]["dynamic"]["by_dose"]
        asked = collections.Counter(m._slot_d1_d2(e, ep)[1] for e, ep in {(e, ep) for e, ep, _, _ in log}
                                    if m._slot_d1_d2(e, ep)[0] == "dynamic")
        layer = getattr(env, "_conditions", None)
        levels = layer.training_mixture_level_counts() if layer is not None else None
        print("by_dose %s; dynamic rows asked %s; assigned starts by level %s"
              % (by_dose, dict(asked), None if levels is None else
                 {k: v for k, v in levels.items() if k.startswith("dynamic")}))
        for d in (1, 2):
            got = by_dose.get("D%d" % d, {"served": 0, "admitted": 0, "not_admitted": 0})
            self.assertEqual(got["served"], got["admitted"] + got["not_admitted"], d)
            self.assertEqual(got["served"], asked.get(d, 0), d)
            if levels is not None:
                self.assertEqual(got["served"], levels.get("dynamic@D%d" % d, 0), d)
        self.assertTrue(any(c == "dynamic" and d == 2 and k == "admitted" for c, d, k, _ in served.values()),
                        "no admitted L2 row in the dry run")
        self.assertTrue(any(c == "dynamic" and d == 1 and k == "admitted" for c, d, k, _ in served.values()),
                        "no admitted L1 row in the dry run")


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        RESTORE()
