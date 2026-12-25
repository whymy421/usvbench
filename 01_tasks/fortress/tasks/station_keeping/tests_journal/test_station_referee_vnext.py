"""A02: referee v-next (rule 1.1 time lines, rule 1.2 station keeping), CPU only.

Run: python -B tasks/station_keeping/tests_journal/test_station_referee_vnext.py

* judge(): slowest on-time, fastest late, just past the extreme, NO cap at the frozen deadline (owner decision
  2026-11-26; the old option-甲 cap only on explicit request), failures; the v-next runtime cap helpers;
* k table: pinned sha256 (a tampered copy is refused), max over stacked components, shorthands,
  unknown axis refused, fortress columns;
* station keeping rule 1.2 on hand-built traces (scalar oracle): straight hold -> success at a+80;
  leave and return inside the settle window -> success; outside at the settle end -> failure;
  leave during the hold -> failure at the exit time; never enters -> no a, failure;
* referee "v1" adds NO field (scalar extras and twin results keep the legacy key set);
* tensor twin == scalar oracle bit for bit under "vnext" on randomized traces (settle / hold
  windows shrunk so the short random episodes reach the decision).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import station_journal_fixtures as F
import test_station_twin_parity as P

js = F.ns("station_keeping.journal_station")
contracts = F.ns("_shared.journal_contracts_v2")
referee = F.ns("_shared.journal_referee_vnext")
DTC = js.CONTROL_DT_S
NOMINAL = P.NOMINAL
LIMITS = P.LIMITS
U_BB = referee.U_TOP_MPS["blueboat"]


def judge(**kw):
    base = dict(task="reach", vessel="blueboat", route_length_m=30.0, k_std=1.5, k_ext=2.6,
                frozen_deadline_s=60.0, success=True, time_to_success_s=None, episode_elapsed_s=None)
    base.update(kw)
    return referee.judge(**base)


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.td = 30.0 / U_BB                       # direct-run time of a 30 m route, BlueBoat

    def test_slowest_on_time(self):
        out = judge(time_to_success_s=1.5 * self.td)
        self.assertTrue(out["on_time"]); self.assertFalse(out["late"]); self.assertTrue(out["success_vnext"])
        self.assertEqual(out["time_score"], 1.0)
        self.assertAlmostEqual(out["standard_time_s"], 1.5 * self.td, places=12)

    def test_fastest_late(self):
        t = 1.5 * self.td + 1.0e-6
        out = judge(time_to_success_s=t)
        self.assertFalse(out["on_time"]); self.assertTrue(out["late"]); self.assertTrue(out["success_vnext"])
        self.assertAlmostEqual(out["time_score"], out["standard_time_s"] / t, places=12)

    def test_just_past_extreme_is_failure(self):
        out = judge(time_to_success_s=2.6 * self.td + 1.0e-6)
        self.assertFalse(out["success_vnext"]); self.assertEqual(out["time_score"], 0.0)
        self.assertFalse(out["extreme_capped"])

    def test_no_cap_at_frozen_deadline(self):
        # deadline uncap (owner decision 2026-11-26): table extreme 5.3 x td > frozen deadline -> NOT capped,
        # recorded as cap not applied; a success after the frozen deadline but inside the extreme is late
        deadline = 4.0 * self.td
        out = judge(k_ext=5.3, frozen_deadline_s=deadline, time_to_success_s=deadline + 0.5 * self.td)
        self.assertFalse(out["extreme_capped"]); self.assertFalse(out["extreme_cap_applied"])
        self.assertTrue(out["extreme_exceeds_frozen_deadline"]); self.assertEqual(out["frozen_deadline_s"], deadline)
        self.assertAlmostEqual(out["extreme_time_s"], 5.3 * self.td, places=12)
        self.assertEqual(out["extreme_time_s"], out["extreme_time_table_s"])
        self.assertTrue(out["late"]); self.assertTrue(out["success_vnext"])
        below = judge(k_ext=2.6, frozen_deadline_s=deadline, time_to_success_s=1.0)
        self.assertFalse(below["extreme_exceeds_frozen_deadline"]); self.assertFalse(below["extreme_cap_applied"])

    def test_legacy_cap_kept_only_on_request(self):
        # cap_at_frozen_deadline=True (A11 trainer under the v1 referee only): the old option-甲 output, key set too
        deadline = 4.0 * self.td
        out = judge(k_ext=5.3, frozen_deadline_s=deadline, time_to_success_s=deadline - 0.01,
                    cap_at_frozen_deadline=True)
        self.assertTrue(out["extreme_capped"]); self.assertEqual(out["extreme_time_s"], deadline)
        self.assertTrue(out["late"])
        self.assertAlmostEqual(out["extreme_time_table_s"], 5.3 * self.td, places=12)
        self.assertNotIn("extreme_cap_applied", out); self.assertNotIn("extreme_exceeds_frozen_deadline", out)

    def test_runtime_cap(self):
        table = referee.load_table()
        self.assertEqual(referee.CONTROL_DT_S, DTC)
        # WAM-V reach, current D4: cap = first tick >= 5.3 td + 0 > frozen deadline 2 L
        frozen = 200.0
        cap, rec = referee.runtime_deadline_s(task="reach", vessel="wamv_vrx_v2_opt1", frozen_deadline_s=frozen,
                                              components=[("current", 4)], table=table, control_dt_s=DTC)
        # todo D01 (2026-11-27): the cap is the first tick >= RUNTIME_MARGIN (1.2) x the extreme time; the record's
        # extreme_time_s stays the table extreme (the verdict line)
        margin = referee.RUNTIME_MARGIN
        self.assertEqual(margin, 1.2)
        extreme = 5.3 * 100.0 / referee.U_TOP_MPS["wamv"]
        self.assertAlmostEqual(rec["extreme_time_s"], extreme, places=9)
        self.assertAlmostEqual(rec["runtime_margin_time_s"], margin * extreme, places=9)
        self.assertTrue(rec["extended"]); self.assertGreaterEqual(cap + 1e-9, margin * extreme)
        self.assertLess(cap - DTC, margin * extreme)
        self.assertAlmostEqual(cap / DTC, round(cap / DTC), places=6)
        # calm: 1.2 x extreme 2.6 td = 3.12 td < frozen 4.518 td -> the frozen deadline itself (the same float)
        cap, rec = referee.runtime_deadline_s(task="reach", vessel="wamv_vrx_v2_opt1", frozen_deadline_s=frozen,
                                              components=[], table=table, control_dt_s=DTC)
        self.assertIs(cap, rec["frozen_deadline_s"]); self.assertEqual(cap, frozen); self.assertFalse(rec["extended"])
        # BlueBoat passed 2 L only with the margin: frozen = 2 L / 1.0 m/s = 6.0006 td; k 5.4 x 1.2 = 6.48 td > it
        # (without the margin 5.4 td < 6.0006 td: the frozen deadline, the pre-D01 behaviour)
        cap, rec = referee.runtime_deadline_s(task="fortress", vessel="blueboat_v2", frozen_deadline_s=frozen,
                                              components=[("current", 4)], table=table, control_dt_s=DTC)
        self.assertTrue(rec["extended"]); self.assertLess(rec["extreme_time_s"], frozen)
        self.assertAlmostEqual(cap, referee.tick_ceil_s(margin * rec["extreme_time_s"], DTC), places=9)
        # BlueBoat calm reach: 1.2 x 2.6 td < 6.0006 td -> frozen
        cap, rec = referee.runtime_deadline_s(task="reach", vessel="blueboat_v2", frozen_deadline_s=frozen,
                                              components=[], table=table, control_dt_s=DTC)
        self.assertEqual(cap, frozen); self.assertFalse(rec["extended"])
        # WAM-V fortress calm: 5.4 > 4.518 -> extended; station keeping keeps its 80 s dwell
        cap, rec = referee.runtime_deadline_s(task="fortress", vessel="wamv_vrx_v2_opt1", frozen_deadline_s=frozen,
                                              components=[], table=table, control_dt_s=DTC)
        self.assertTrue(rec["extended"]); self.assertEqual(rec["k_extreme_source"], "fortress_temporary")
        cap, rec = referee.runtime_deadline_s(task="station_keeping", vessel="wamv_vrx_v2_opt1",
                                              frozen_deadline_s=180.0, components=[("actuator.cap", 4)],
                                              table=table, control_dt_s=DTC)
        self.assertAlmostEqual(rec["extreme_time_s"], 4.7 * 50.0 / referee.U_TOP_MPS["wamv"] + 80.0, places=9)
        self.assertTrue(rec["extended"])
        # path_hazard: L = frozen / 2 (fix 2026-11-26) and its env runs the uncap (RESULT_path_hazard_uncap_a11_
        # 20261126) -> the same rule as reach (dwell 0)
        cap, rec = referee.runtime_deadline_s(task="path_hazard", vessel="wamv_vrx_v2_opt1", frozen_deadline_s=frozen,
                                              components=[("current", 4)], table=table, control_dt_s=DTC)
        self.assertEqual(rec["route_length_source"], "frozen_deadline")
        self.assertTrue(rec["extended"])
        self.assertAlmostEqual(cap, referee.tick_ceil_s(margin * 5.3 * (frozen / 2.0) / referee.U_TOP_MPS["wamv"],
                                                        DTC), places=9)
        # env cfg cap: max(plan max deadline, 1.2 x the largest table extreme on that budget)
        kmax = referee.k_extreme_max("reach", table)
        self.assertAlmostEqual(referee.episode_cap_s(task="reach", vessel="wamv_vrx_v2_opt1", max_deadline_s=frozen,
                                                     table=table, control_dt_s=DTC),
                               referee.tick_ceil_s(margin * kmax * 100.0 / referee.U_TOP_MPS["wamv"], DTC), places=9)
        bb = referee.episode_cap_s(task="reach", vessel="blueboat_v2", max_deadline_s=frozen, table=table,
                                   control_dt_s=DTC)
        self.assertEqual(bb, max(frozen, referee.tick_ceil_s(margin * kmax * 100.0 / referee.U_TOP_MPS["blueboat"],
                                                             DTC)))
        self.assertAlmostEqual(referee.episode_cap_s(task="path_hazard", vessel="wamv_vrx_v2_opt1",
                                                     max_deadline_s=frozen, table=table, control_dt_s=DTC),
                               referee.tick_ceil_s(margin * kmax * (frozen / 2.0) / referee.U_TOP_MPS["wamv"], DTC),
                               places=9)

    def test_dwell_and_failure(self):
        out = judge(task="docking", time_to_success_s=1.5 * self.td + 5.0)
        self.assertTrue(out["on_time"])
        out = judge(success=False, episode_elapsed_s=40.0)
        self.assertFalse(out["success_vnext"]); self.assertEqual(out["actual_time_s"], 40.0)

    def test_missing_length_gives_null_verdict(self):
        out = judge(route_length_m=None, time_to_success_s=5.0)
        self.assertIsNone(out["success_vnext"]); self.assertIsNone(out["standard_time_s"])

    def test_route_length_convention(self):
        self.assertEqual(referee.route_length(task="reach", frozen_deadline_s=80.0), (40.0, "frozen_deadline"))
        self.assertEqual(referee.route_length(task="station_keeping", frozen_deadline_s=180.0),
                         (50.0, "frozen_deadline"))
        self.assertEqual(referee.route_length(task="fortress", route_geodesic_m=33.0), (33.0, "route_geodesic"))
        self.assertEqual(referee.route_length(task="path_hazard", frozen_deadline_s=80.0), (40.0, "frozen_deadline"))
        self.assertEqual(referee.route_length(task="path_hazard", route_geodesic_m=64.0), (None, "missing"))


class TableTests(unittest.TestCase):
    def setUp(self):
        self.table = referee.load_table()

    def test_pinned_hash_and_tamper_refused(self):
        self.assertEqual(self.table["_sha256"], referee.KEXT_TABLE_SHA256)
        with open(referee.KEXT_TABLE_FILE, "rb") as handle:
            raw = handle.read()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.json")
            with open(path, "wb") as handle:
                handle.write(raw.replace(b'"4": 5.3', b'"4": 5.2'))
            with self.assertRaisesRegex(ValueError, "sha256"):
                referee.load_table(path)

    def test_lookup_max_over_components(self):
        k, src = referee.k_extreme([], task="reach", table=self.table)
        self.assertEqual((k, src), (2.6, "calm"))
        comps = referee.level_components({"waves": 2, "current": 4, "wind": 0})
        self.assertEqual(comps, [("current", 4), ("waves", 2)])
        self.assertEqual(referee.k_extreme(comps, task="reach", table=self.table), (5.3, "current_D4"))
        comps = referee.level_components({"actuator": 3})
        self.assertEqual(len(comps), 4)
        self.assertEqual(referee.k_extreme(comps, task="reach", table=self.table)[0], 3.6)   # gain D3
        self.assertEqual(referee.k_extreme(referee.level_components({"waves.B": 1}), task="reach",
                                           table=self.table)[0], 2.7)
        with self.assertRaisesRegex(ValueError, "no referee k_extreme column"):
            referee.k_extreme(referee.level_components({"perception.bundle": 1}), task="reach", table=self.table)
        self.assertEqual(referee.k_extreme([], task="reach", table=self.table,
                                           combinations=["journal.combo.allsuites"])[0], 3.6)

    def test_fortress_columns(self):
        self.assertEqual(referee.k_standard("fortress", self.table), 3.6)
        self.assertEqual(referee.k_standard("ring", self.table), 1.5)
        self.assertEqual(referee.k_extreme([], task="fortress", table=self.table), (5.4, "fortress_temporary"))
        self.assertEqual(referee.k_extreme([("current", 4)], task="fortress", table=self.table)[0], 5.4)

    def test_version_guard(self):
        self.assertEqual(referee.check_version("v1"), "v1")
        with self.assertRaises(ValueError):
            referee.check_version("v2")
        with self.assertRaises(ValueError):
            contracts.StationKeepingEpisode((0, 0), 1.0, 200.0, referee="v2")
        with self.assertRaises(ValueError):
            js.StationKeepingTwin(1, "cpu", **LIMITS, referee="v2")


def _state(x, y=0.0):
    return contracts.RigidState([x, y, NOMINAL], [1.0, 0.0, 0.0, 0.0], [0, 0, 0], [0, 0, 0],
                                water_level_m=0.0, nominal_com_height_m=NOMINAL)


def run_scalar(path_fn, *, deadline=200.0, referee_version="vnext", radius=1.0):
    """Station at the origin; path_fn(t) -> x (m). Control samples only (one substep per sample)."""
    ep = contracts.StationKeepingEpisode((0.0, 0.0), radius, deadline, hold_s=60.0, final_window_s=60.0,
                                         validity_limits=contracts.ValidityLimits(**LIMITS), referee=referee_version)
    ep.reset((path_fn(0.0), 0.0))
    k = 0
    while True:
        k += 1
        t = k * DTC
        s = _state(path_fn(t))
        ep.observe_physics(s)
        d = ep.step(t, s)
        if d.done:
            return ep.last_completed.evaluator_fields()


def approach(entry_s, outs=()):
    """Outside (x = 5) until entry_s, then at the station except inside the half-open windows ``outs``."""
    def f(t):
        if t < entry_s:
            return 5.0
        for lo, hi in outs:
            if lo <= t < hi:
                return 5.0
        return 0.0
    return f


class StationRule12Tests(unittest.TestCase):
    def test_straight_hold_succeeds_at_a_plus_80(self):
        r = run_scalar(approach(10.0))
        a = r["station_vnext_first_entry_s"]
        self.assertAlmostEqual(a, 10.0, delta=DTC)
        self.assertTrue(r["station_vnext_success"]); self.assertTrue(r["station_vnext_settle_end_inside"])
        self.assertIsNone(r["station_vnext_hold_exit_s"])
        self.assertAlmostEqual(r["station_vnext_time_to_success_s"], a + 80.0, delta=DTC)
        self.assertEqual(r["station_vnext_hold_rms_error_m"], 0.0)

    def test_leave_and_return_inside_settle_window_succeeds(self):
        r = run_scalar(approach(10.0, outs=[(15.0, 18.0)]))
        self.assertTrue(r["station_vnext_success"])
        self.assertAlmostEqual(r["station_vnext_first_entry_s"], 10.0, delta=DTC)   # a recorded once

    def test_outside_at_settle_end_fails(self):
        r = run_scalar(approach(10.0, outs=[(28.0, 35.0)]))
        self.assertFalse(r["station_vnext_success"]); self.assertFalse(r["station_vnext_settle_end_inside"])
        self.assertAlmostEqual(r["station_vnext_decided_s"], 30.0, delta=DTC)

    def test_leave_during_hold_fails_at_exit(self):
        r = run_scalar(approach(10.0, outs=[(50.0, 51.0)]))
        self.assertFalse(r["station_vnext_success"]); self.assertTrue(r["station_vnext_settle_end_inside"])
        self.assertAlmostEqual(r["station_vnext_hold_exit_s"], 50.0, delta=DTC)
        self.assertIsNone(r["station_vnext_time_to_success_s"])

    def test_never_enters(self):
        r = run_scalar(lambda t: 5.0)
        self.assertIsNone(r["station_vnext_first_entry_s"]); self.assertFalse(r["station_vnext_success"])
        self.assertIsNone(r["station_vnext_decided_s"])

    def test_late_entry_cannot_finish_before_old_deadline(self):
        r = run_scalar(approach(150.0), deadline=200.0)
        self.assertFalse(r["station_vnext_success"]); self.assertIsNone(r["station_vnext_decided_s"])

    def test_v1_adds_no_field_and_keeps_the_legacy_verdict(self):
        legacy = run_scalar(approach(10.0), referee_version="v1")
        new = run_scalar(approach(10.0), referee_version="vnext")
        self.assertFalse(any(k.startswith("station_vnext") for k in legacy))
        stripped = {k: v for k, v in new.items() if not k.startswith("station_vnext")}
        F.same(stripped, legacy, "legacy fields")


class TwinVnextParityTests(unittest.TestCase):
    def setUp(self):
        self._saved = (contracts.SK_VNEXT_SETTLE_S, contracts.SK_VNEXT_HOLD_S)
        contracts.SK_VNEXT_SETTLE_S, contracts.SK_VNEXT_HOLD_S = 0.25, 0.5

    def tearDown(self):
        contracts.SK_VNEXT_SETTLE_S, contracts.SK_VNEXT_HOLD_S = self._saved

    def run_traces(self, seed, rows, control_steps, version):
        rng = np.random.default_rng(seed)
        scen = [P.Scenario(np.random.default_rng(int(rng.integers(0, 2**31)))) for _ in range(rows)]
        twin = js.StationKeepingTwin(rows, "cpu", **LIMITS, referee=version)
        validity = contracts.ValidityLimits(**LIMITS)
        oracles, clocks = [None] * rows, [0] * rows
        stats = dict(completed=0, decided=0, success=0, exits=0)

        def reset_rows(ids):
            twin.reset(ids, [scen[i].start for i in ids], [scen[i].station for i in ids],
                       [scen[i].radius for i in ids], [scen[i].deadline for i in ids],
                       hold_s=[scen[i].hold for i in ids], late_interval_s=[scen[i].late for i in ids],
                       top_dose_start_s=0.0, final_window_s=[scen[i].window for i in ids])
            for i in ids:
                s = scen[i]
                o = contracts.StationKeepingEpisode(s.station, s.radius, s.deadline, hold_s=s.hold,
                                                    late_interval_s=s.late, top_dose_start_s=0.0,
                                                    final_window_s=s.window, validity_limits=validity,
                                                    referee=version)
                o.reset(s.start)
                oracles[i], clocks[i] = o, 0

        reset_rows(list(range(rows)))
        for _ in range(control_steps):
            for _sub in range(2):
                states = [s.state() for s in scen]
                twin.observe_physics(P.stack_state(states))
                for i, o in enumerate(oracles):
                    o.observe_physics(P.scalar_state(states[i]))
            states = [s.state() for s in scen]
            flags = [s.flags() for s in scen]
            for i in range(rows):
                clocks[i] += 1
            time_s = torch.tensor([c * DTC for c in clocks], dtype=torch.float64)
            codes = twin.step(time_s, P.stack_state(states), torch.tensor([f[0] for f in flags]),
                              torch.tensor([f[1] for f in flags]))
            finished = []
            for i, o in enumerate(oracles):
                d = o.step(clocks[i] * DTC, P.scalar_state(states[i]), collision=flags[i][0],
                           out_of_bounds=flags[i][1])
                self.assertEqual(int(codes[i]), int(d.reason) if d.done else 0)
                if d.done:
                    scalar = o.last_completed.evaluator_fields()
                    F.same(twin.completed_result(i), scalar, "row%d" % i)
                    stats["completed"] += 1
                    if version == "vnext":
                        stats["decided"] += scalar["station_vnext_decided_s"] is not None
                        stats["success"] += bool(scalar["station_vnext_success"])
                        stats["exits"] += scalar["station_vnext_hold_exit_s"] is not None
                    else:
                        self.assertFalse(any(k.startswith("station_vnext") for k in scalar))
                    finished.append(i)
            if finished:
                for i in finished:
                    scen[i].new_episode()
                reset_rows(finished)
        return stats

    def test_vnext_twin_bitwise(self):
        stats = self.run_traces(20261126, 160, 400, "vnext")
        self.assertGreater(stats["completed"], 160)
        self.assertGreater(stats["success"], 5)      # both branches really exercised
        self.assertGreater(stats["exits"], 5)

    def test_v1_twin_unchanged_key_set(self):
        stats = self.run_traces(7, 64, 200, "v1")
        self.assertGreater(stats["completed"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
