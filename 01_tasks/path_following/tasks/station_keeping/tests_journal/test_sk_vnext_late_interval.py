"""D01 fix (2026-11-30): referee v-next, NO A11 install: a runtime cap past the frozen deadline moves the late interval.

Run: python -B tasks/station_keeping/tests_journal/test_sk_vnext_late_interval.py   (CPU, 1 thread)

D01 full run: station-keeping cells died at the first reset with "late interval must end at the deadline and contain
the required hold" (journal_contracts_v2.StationKeepingEpisode): the non-A11 reset path of StationKeepingEnv gave the
twin the v-next runtime cap as the deadline but kept the layout's frozen late interval. The fix does what the A11 path
already did: when the runtime cap differs from the frozen deadline, late = [max(0, cap - length), cap] (same length);
an unchanged deadline keeps the layout's interval (the same floats as before the fix).

* runtime cap > frozen deadline (the env's journal_runtime_deadline_s forced to frozen + 37 s, a control-tick
  multiple): reset no longer raises; twin deadline = cap, late = [cap - L, cap] with L the layout's length, _jsettle
  = late start, deadline steps = round(cap / dt), legacy fields unchanged otherwise;
* runtime cap = frozen deadline (referee v1, and v-next with the helper returning the frozen value itself): late,
  _jsettle, deadline and steps equal the layout's frozen values bit for bit (what the pre-fix code produced).
* the real v-next helper (no forcing): reset does not raise, every row ends its late interval at its deadline.
"""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch  # noqa: E402

torch.set_num_threads(1)
import station_journal_fixtures as F  # noqa: E402

F.install_isaaclab_stubs()
JS = F.ns("station_keeping.journal_station")
N = 3


def _bits(x):
    return struct.pack("<d", float(x))


def make_env(referee):
    cfg = F.journal_cfg("blueboat_v2", num_envs=N)
    cfg.referee_version = referee
    cfg.episode_length_s = F.ns("_shared.journal_runtime_cfg_v2").episode_cap_s(cfg, cfg.journal_plan)
    env = F.make_env(cfg)
    assert getattr(env, "_a11", None) is None
    return env


def rows(env):
    out = []
    for i in range(N):
        layout = env._jlayouts[i]
        p = env._jtwin._row_params[i]
        out.append(dict(frozen=float(layout.deadline_s), frozen_steps=int(layout.deadline_steps),
                        frozen_late=tuple(float(v) for v in layout.extras["late_interval_s"]),
                        deadline=p["deadline_s"], late=tuple(p["late_interval_s"]),
                        twin_deadline=float(env._jtwin.deadline[i]),
                        late_start=float(env._jtwin.late_start[i]), late_end=float(env._jtwin.late_end[i]),
                        settle=float(env._jsettle[i]), steps=int(env._jdeadline_steps[i])))
    return out


class SkVnextLateInterval(unittest.TestCase):
    def test_cap_past_frozen_moves_late_interval(self):
        env = make_env("vnext")
        extra = 37.0

        def forced(env_id, task_episode, frozen_deadline_s):
            return float(frozen_deadline_s) + extra
        env.journal_runtime_deadline_s = forced
        env.reset()                                            # raised ValueError before the fix
        for r in rows(env):
            cap = r["frozen"] + extra
            length = r["frozen_late"][1] - r["frozen_late"][0]
            want = (max(0.0, cap - length), cap)
            self.assertEqual(r["deadline"], cap)
            self.assertEqual(r["twin_deadline"], cap)
            self.assertEqual(r["late"], want)
            self.assertEqual((r["late_start"], r["late_end"]), want)
            self.assertEqual(r["settle"], want[0])
            self.assertAlmostEqual(r["late"][1] - r["late"][0], length, places=9)
            self.assertEqual(r["steps"], int(round(cap / JS.CONTROL_DT_S)))
            self.assertGreater(r["steps"], r["frozen_steps"])

    def _assert_frozen_bits(self, env):
        for r in rows(env):
            self.assertEqual(_bits(r["deadline"]), _bits(r["frozen"]))
            self.assertEqual(_bits(r["twin_deadline"]), _bits(r["frozen"]))
            self.assertEqual([_bits(v) for v in r["late"]], [_bits(v) for v in r["frozen_late"]])
            self.assertEqual((_bits(r["late_start"]), _bits(r["late_end"])),
                             tuple(_bits(v) for v in r["frozen_late"]))
            self.assertEqual(_bits(r["settle"]), _bits(r["frozen_late"][0]))
            self.assertEqual(r["steps"], r["frozen_steps"])

    def test_cap_equal_frozen_v1_bitwise(self):
        env = make_env("v1")
        env.reset()
        self._assert_frozen_bits(env)

    def test_cap_equal_frozen_vnext_bitwise(self):
        env = make_env("vnext")
        env.journal_runtime_deadline_s = lambda env_id, task_episode, frozen_deadline_s: frozen_deadline_s
        env.reset()
        self._assert_frozen_bits(env)

    def test_real_vnext_helper_does_not_raise(self):
        env = make_env("vnext")
        env.reset()
        for r in rows(env):
            self.assertEqual(r["late"][1], r["deadline"])
            self.assertGreaterEqual(r["deadline"], r["frozen"])
            self.assertAlmostEqual(r["late"][1] - r["late"][0], r["frozen_late"][1] - r["frozen_late"][0], places=9)
        print("\n  real v-next: frozen %s -> caps %s" % ([round(r["frozen"], 3) for r in rows(env)],
                                                      [round(r["deadline"], 3) for r in rows(env)]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
