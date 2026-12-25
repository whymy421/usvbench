"""CPU test (no simulator): the G77 D26 task-version check of the docking observation width counts the A11
observation numbers (D02 smoke 2026-11-29 on the 5070: docking + --a11-obs-clock on was refused with 'env observation
width 46, not 44'). ppo_task_versions_g77s26.Installed is built on a stand-in env (cfg fields, version record, policy
space); the plan's A11 block is what the trainer writes (obs_extra = clock 2 + station-keeping timer 1 + frames 72).
  python -B scripts/test_g77s26_obs_width.py"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppo_task_versions_g77s26 as G  # noqa: E402

INFO = {"journal_task": "docking", "carrier": "docking", "vessel": "blueboat", "task_id": "x"}


def env(width, version=3):
    cfg = SimpleNamespace(docking_reward_version=version)
    return SimpleNamespace(cfg=cfg, _jd_reward_version=version,
                           single_observation_space={"policy": SimpleNamespace(shape=(width,))})


def plan(a11):
    blk = G.block(INFO)
    return {"task": "docking", "carrier": "docking", "g77s26": blk, "a11": a11}


class DockingWidth(unittest.TestCase):
    def test_clock_off_no_a11_block(self):
        inst = G.install(env(44), plan(None))
        self.assertEqual(inst.a11_obs_extra, 0)
        self.assertTrue(inst.summary()["consistent"])

    def test_clock_off_a11_block_without_obs_numbers(self):
        G.install(env(44), plan({"obs_extra": 0, "switches": {"obs_clock": "off"}}))

    def test_clock_on(self):
        inst = G.install(env(46), plan({"obs_extra": 2, "switches": {"obs_clock": "on"}}))
        self.assertEqual(inst.a11_obs_extra, 2)
        s = inst.summary()
        self.assertTrue(s["consistent"], s["problems"])
        self.assertEqual((s["env"]["observation_dim"], s["env"]["a11_obs_extra"]), (46, 2))

    def test_clock_on_block_without_obs_extra_falls_back_to_the_clock(self):
        G.install(env(46), plan({"switches": {"obs_clock": "on"}}))

    def test_other_obs_numbers_counted(self):
        G.install(env(47), plan({"obs_extra": 3, "switches": {"obs_clock": "on"}}))

    def test_refusals(self):
        for width, a11 in ((44, {"obs_extra": 2, "switches": {"obs_clock": "on"}}),     # space not patched
                           (46, None),                                                   # numbers without A11
                           (46, {"obs_extra": 0, "switches": {"obs_clock": "off"}}),
                           (45, {"obs_extra": 2, "switches": {"obs_clock": "on"}})):
            with self.assertRaises(G.G77S26Error, msg="%r %r" % (width, a11)) as ctx:
                G.install(env(width), plan(a11))
            self.assertIn("observation width", str(ctx.exception))

    def test_reward_version_1_width_42(self):
        blk = G.block(INFO, reward_value=1)
        p = {"task": "docking", "carrier": "docking", "g77s26": blk, "a11": {"obs_extra": 2}}
        G.install(env(44, version=1), p)
        with self.assertRaises(G.G77S26Error):
            G.install(env(42, version=1), p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
