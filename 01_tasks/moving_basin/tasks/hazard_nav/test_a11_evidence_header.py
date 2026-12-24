"""4080 iceberg smoke 12-10 (SMOKE-FAIL train, AttributeError): scripts/mix_d2_evidence.Recorder._a11_header reads
a11.has_lines, which the hazard_nav A11 object (A11HazardNav, not an A11Family) lacked. The CPU env tests attached the
recorder to stub envs without A11, so they never read it. This test reads the header from a REAL tiers5 A11 env of
each hazard_nav task the mix_d2 campaign trains (iceberg, reach), and checks the smoke checker accepts it.
Run: python -B tasks/hazard_nav/test_a11_evidence_header.py   (CPU, 1 thread)
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["USVBENCH_REFEREE"] = "vnext"                 # the campaign referee: tiers5 lines uncapped
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import test_a11_curriculum_t17 as C17  # noqa: E402
import mix_d2_evidence as MD2E  # noqa: E402
import check_mix_d2_smoke as CHECK  # noqa: E402

A = C17.A
ATTRS = {"rw_terminal": "tiers5", "rw_progress_amp": "vnext", "rw_progress_clawback": "off",
         A.PROGRESS_GAMMA_FIELD: 0.9995}


class EvidenceHeaderOnRealA11(unittest.TestCase):
    def test_hazard_nav_tasks(self):
        for task in ("iceberg", "reach"):
            env = C17.make_env(task, ATTRS, n=2)
            self.assertIs(env._a11.has_lines, True, task)
            head = MD2E.Recorder._a11_header(SimpleNamespace(env=env))
            self.assertEqual((head["tiers5"], head["has_lines"]), (True, True), task)
            self.assertTrue(CHECK._a11_header_ok(head, "a11_tiers5"), (task, head))


if __name__ == "__main__":
    unittest.main(verbosity=2)