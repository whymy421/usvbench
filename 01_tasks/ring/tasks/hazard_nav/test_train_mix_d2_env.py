"""train_mix_d2 (GPT r1 item 4) on the REAL HazardNavEnv (journal_test_support stub DirectRLEnv), CPU: iceberg and
forced_crossing, BlueBoat, mode-d1_d2 mixture (training_smoke seed 90001), state-anchored rule v4, referee v-next.

Rows end their episodes at different control steps (1 .. 4 steps, by row and episode), so calm, D1 and D2 rows reset
next to each other at different ticks. scripts/train_mix_d2_env_support.run_staggered checks every reset and every
finished episode: mixture component / dose in the layer, SA bridge channels at the mixture's hazard dose (D2 slots at
D2), the v-next runtime-deadline record's component label, the wave-following spawn on exactly the waves rows with the
episode's (D1 or D2) field, the latched condition stamp + scenario hashes (recomputed by the pairing, effective D2
values), the SA stamp's doses, and the delivery book (assigned = layer's assigned starts; identities; the record
validator accepts it and refuses an edited copy).
The staggered episodes end before any SA trigger. GPT r2 item 4: the smoke evidence recorder (scripts/
mix_d2_evidence.py) rides along and must agree; and the park / seek probes give a D2 timeout at its runtime cap and
live D2 releases on iceberg, which scripts/check_mix_d2_smoke.py passes, all but E3, which also needs the training
file (GPT r8; test_probes_give_every_smoke_item_on_iceberg).
Run: python -B tasks/hazard_nav/test_train_mix_d2_env.py   (CPU, 1 thread)
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["USVBENCH_SA_RULE"] = "state_anchored_v4"     # read at import (sa_hazard/core.py); campaign rule
os.environ["USVBENCH_REFEREE"] = "vnext"                 # journal_referee_vnext.REFEREE_ENV
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import torch  # noqa: E402

torch.set_num_threads(1)
import journal_test_support as S  # noqa: E402
import train_mix_d2_env_support as E  # noqa: E402
import ppo_training_record as R  # noqa: E402
import mix_d2_evidence as MD2E  # noqa: E402
import check_mix_d2_smoke as CHECK  # noqa: E402

S.install_isaaclab_stubs()
FAM = S.load_family()


def imp(name):
    return importlib.import_module(S.ROOT + "." + name)


TP = imp("hazard_nav.training_pool")
TH = imp("_shared.training_hazards")
TM = imp("_shared.conditions.training_mixture")
AC = imp("_shared.conditions.appearing.config")
SAC = imp("_shared.conditions.sa_hazard.core")
PAIRING = imp("_shared.conditions.pairing")
MIXIN = imp("_shared.journal_env_mixin")
REFEREE = imp("_shared.journal_referee_vnext")
VESSEL, SEED, N, STEPS = "blueboat_v2", 90001, 4, 60
RULE = SAC.RULE_VERSION


def build(task, n=N, **extra):
    m = TM.TrainingMixture(seed=SEED, task=task, vessel=VESSEL, appearing_wired=task in AC.WIRED_TASKS,
                           purpose="training_smoke", mode="d1_d2", hazard_rule=RULE, **extra)
    cfg = S.journal_cfg(FAM, task, VESSEL, tokens=m.required_tokens(), seed=SEED, num_envs=n)
    pools = TP.training_pools(cfg, m, cache=TH.TrainingHazardCache(), purpose="training_smoke")
    cfg.journal_d7_pool, cfg.journal_appearing_pool = pools["d7"], pools["appearing"]
    cfg.journal_training_mixture = m
    return m, S.make_env(FAM, cfg)


class TrainMixD2HazardNavEnv(unittest.TestCase):
    def run_task(self, task, rigid=False, **extra):
        self.assertEqual((RULE, REFEREE.selected_referee()), ("state_anchored_v4", "vnext"))
        m, env = build(task, **extra)
        with tempfile.TemporaryDirectory() as tmp:                # GPT r2 item 4: the smoke evidence recorder
            path = Path(tmp) / MD2E.FILE_NAME
            MD2E.attach(E.attach_stub_physx_view(env, rigid=rigid), path, code_tree_sha256=E.TEST_TREE)
            out = E.run_staggered(self, env, m, env._journal_twin.deadline, pairing=PAIRING, record_module=R,
                                  steps=STEPS, control_dt=FAM.plans.CONTROL_DT_S, mixin_module=MIXIN)
            print("checker on the staggered run:", E.check_evidence(self, env, m, path, out, CHECK))
        print("\n%s: %d finished episodes, %d with a D2 hazard, %d wave spawns (%d on the D2 sea); seen %s\n"
              "delivery (assigned, unavailable, released) %s"
              % (task, out["finished"], out["d2_hazard_episodes"], out["spawn_rows"], out["spawn_d2_rows"],
                 out["seen"], {k: (v["assigned"], v["unavailable"], v["released"])
                               for k, v in sorted(out["delivery"].items())}))
        self.assertGreaterEqual(out["finished"], 60)
        self.assertGreaterEqual(out["d2_hazard_episodes"], 1)
        self.assertGreaterEqual(out["spawn_d2_rows"], 1)
        self.assertTrue({1, 2} <= {k for name, k in out["seen"] if name != "calm"})
        self.assertTrue(any(k.endswith("@D2") for k in out["delivery"]))
        return m, env, out

    def test_iceberg(self):
        self.run_task("iceberg")

    def test_forced_crossing(self):
        """Narrow gate mix_d2 (总管 12-10, --mixture-no-dynamic, the campaign mixture): 6 suites, block 17; the env
        builds no dynamic SA channel, the training D7 pool runs every key as the D24 D0 object (never admits), no
        dynamic episode is assigned; the checker's E0 accepts the evidence (no dynamic channel declared)."""
        m, env, out = self.run_task("forced_crossing", rigid=True, dynamic_wired=False)   # RigidBodyView stub
        self.assertEqual((m.block_length, m.calm_slots), (17, 5))
        self.assertEqual([f for f, _ in env._sa_channels], ["appearing"])
        self.assertNotIn("dynamic", {name for name, _ in out["seen"]})
        self.assertFalse(any(k.startswith("dynamic") for k in out["delivery"]))
        pool = env._d7_pool
        self.assertEqual(pool.gate.level, 0)
        self.assertEqual(pool.admission_calls, 0)
        self.assertFalse(env.cfg.journal_conditions.dynamic_enabled)

    def test_probes_give_every_smoke_item_on_iceberg(self):
        """GPT r2 item 4, the evidence path end to end on CPU (iceberg, 8 envs, seed 90001): the park probe (zero
        action, 5600 control steps) ends D2 rows by timeout at their own runtime cap; the seek probe (route-seeking
        command, 6000 control steps) releases a live dynamic and appearing hazard at D2. The checker passes every
        item on the two files together except E3, which (GPT r8 notes) needs the training file; neither file alone
        passes. Coordinator decision (a): the per-class deadline ends come from these probe files (header meta.probe
        = their driver, as train_journal_ppo writes it); the D2 class is among them."""
        deadline_rule = "runtime_cap"     # RUN20261210-02: this stub env runs no A11 (no tiers5): the runtime cap
        results = {}
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for driver, steps in (("park", 5600), ("seek", 6000)):
                m, env = build("iceberg", n=8)
                path = Path(tmp) / ("%s.jsonl" % driver)
                MD2E.probe(env, env, MD2E.attach(E.attach_stub_physx_view(env, rigid=True), path,   # RUN20261210-01
                                                 code_tree_sha256=E.TEST_TREE,     # meta as train_journal_ppo
                                                 meta={"purpose": "training_smoke",
                                                       "probe": {"driver": driver, "steps": steps}}),
                           driver, steps, torch)
                files.append(path)
                results[driver] = {name: ok for name, ok, _ in
                                   CHECK.check(CHECK.load([path]), "iceberg", E.TEST_TREE, deadline_rule)}
            both = CHECK.check(CHECK.load(files), "iceberg", E.TEST_TREE, deadline_rule)
            print("\n".join("%s %s: %s" % ("PASS" if ok else "FAIL", name, detail) for name, ok, detail in both))
            # GPT r8 notes: park / seek ends alone never pass E3 (no training file); every other item passes, and
            # E3 fails ONLY for that: no timeout off its own (independently derived) deadline, a D2 one among them
            self.assertTrue(all(ok for name, ok, _ in both if name != "E3 timeout_d2"))
            e3 = [detail for name, ok, detail in both if name == "E3 timeout_d2" and not ok]
            self.assertEqual(len(e3), 1)
            self.assertIn("off their own deadline / mislabelled / non-finite 0", e3[0])
            per_class = re.search(r"by class calm / D1 / D2 \[(\d+), (\d+), (\d+)\]", e3[0])
            self.assertIsNotNone(per_class, e3[0])
            self.assertGreater(int(per_class.group(3)), 0, e3[0])               # D2 ends at their own deadline
            self.assertIn("no training-smoke file", e3[0])
            ref = CHECK.reference("iceberg", "blueboat_v2")[0]
            ends = [x for f in files for x in CHECK.load([f])[0][1] if x.get("termination") == "timeout"]
            self.assertTrue(ends and all(CHECK.expected_deadline(x, deadline_rule, 1 / 60, ref)[1] is None
                                         for x in ends))
            self.assertEqual(CHECK.main(["--task", "iceberg", "--deadline-rule", deadline_rule,
                                         "--expect-tree", E.TEST_TREE] + [str(f) for f in files]), 1)
        self.assertFalse(results["park"]["E3 timeout_d2"])
        self.assertFalse(results["park"]["E4 release_dynamic"])
        self.assertTrue(results["seek"]["E4 release_dynamic"] and results["seek"]["E4 release_appearing"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
