"""train_mix_d2 GPT r2 / r3 item 4: scripts/check_mix_d2_smoke.py on synthetic evidence (every item PASS on a good
file; each tamper, incl. every reproduction of GPT r3 and r8, turns its item to FAIL) and the recorder's window / keying
rules (scripts/mix_d2_evidence.Recorder on a minimal fake env). Pure Python + torch. Every check gets a park probe
file with calm / D1 / D2 ends at their own deadlines (good_park; coordinator decision (a)) unless a test says
park=False. The timeout lines are built with the REAL referee (tasks/_shared/journal_referee_vnext.py
runtime_deadline_s on the pinned k table), so the checker's own derivation of every extreme time (GPT r8 item 1) is
tested against the referee's.
Run: python -B scripts/test_check_mix_d2_smoke.py
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
import check_mix_d2_smoke as C  # noqa: E402
import mix_d2_evidence as MD  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "referee_vnext_for_test", str(Path(__file__).resolve().parents[1] / "tasks/_shared/journal_referee_vnext.py"))
REF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(REF)
TABLE = REF.load_table()                            # refuses a table that is not the pinned one

TASK = "iceberg"
TREE = "ab" * 32                                    # the --expect-tree digest of the synthetic runs
DT = 1 / 60
TIERS5 = "a11_tiers5"
FROZEN = 130.0
A11_HEAD = {"tiers5": True, "uncapped": True, "has_lines": True, "control_dt_s": DT,
            "switches": {"rw_terminal": "tiers5", "obs_clock": "on", "decision_hz": 10}}
TRAIN_META = {"purpose": "training_smoke", "probe": None}
PARK_META = {"purpose": "training_smoke", "probe": {"driver": "park", "steps": 8400}}


def timeout_end(env, component, level, frozen_s=FROZEN, elapsed_s=None, rule=TIERS5, line_short=None, episode=0,
                lookup_level=None, k_source=None, clock_offset_s=0.0, route_starts=False):
    """A timeout episode line as the recorder writes it: the runtime-cap record from the REAL referee
    (runtime_deadline_s) for the class's components, the A11 lines of the same lookup, the twin deadline = the rule's
    deadline (RUN20261210-02 finding A). ``lookup_level`` (GPT r8 item 1 reproduction): the dose the shared lookup
    used, while the label keeps ``level``; ``k_source`` relabels the looked-up source. Iceberg mix_d2 (schema /7):
    ``clock_offset_s`` = an A11 route start's clock offset (the twin and the end move earlier by it; the A11 lines
    stay), ``route_starts`` = the recorder's flag; without A11 (runtime_cap) both are null."""
    look = level if lookup_level is None else lookup_level
    comps = [] if look == 0 else REF.level_components({component: look})
    cap_s, rec = REF.runtime_deadline_s(task=TASK, vessel="blueboat", frozen_deadline_s=frozen_s, components=comps,
                                        table=TABLE, control_dt_s=DT)
    if k_source is not None:
        rec["k_extreme_source"] = k_source
    extreme = rec["extreme_time_s"]
    tiers5 = REF.tick_ceil_s(extreme, DT)
    limit = (tiers5 - clock_offset_s) if rule == TIERS5 else cap_s
    lines = None if rule != TIERS5 else {"extreme_time_s": extreme, "k_extreme": rec["k_extreme"],
                                         "k_source": rec["k_extreme_source"], "episode_deadline_s": tiers5,
                                         "a11_deadline_s": tiers5, "frozen_deadline_s": frozen_s,
                                         "extreme_uncapped": True, "route_length_m": frozen_s / 2.0}
    return {"kind": "episode", "env": env, "episode": episode, "component": component, "level": level,
            "termination": "timeout", "elapsed_s": limit if elapsed_s is None else elapsed_s, "sa_channels": [],
            "line_short": line_short,
            "runtime_cap": dict(rec, components=[] if level == 0 else ["%s_D%d" % (component, level)]),
            "deadline": {"rule": rule, "twin_deadline_s": limit, "a11_lines": lines,
                         "clock_offset_s": clock_offset_s if rule == TIERS5 else None,
                         "route_starts": bool(route_starts) if rule == TIERS5 else None}}


def good(run="run-a", rule=TIERS5, meta=TRAIN_META):
    head = {"kind": "header", "schema": C.SCHEMA, "task": TASK, "mode": "d1_d2", "vessel": "blueboat_v2",
            "code_tree_sha256": TREE,
            "hazard_rule": "state_anchored_v4", "sa_rule": "state_anchored_v4", "referee": "vnext",
            "control_dt_s": DT, "physics_dt_s": 1 / 120, "hs_m": {"1": 0.125, "2": 0.25},
            "sa_channels": [["dynamic", 1], ["appearing", 1]],
            "ttc_ratios": [None, 4.0, 3.0, 2.0, 1.25], "headway_ratios": [None, 4.0, 3.0, 2.0, 1.25],
            "a11": copy.deepcopy(A11_HEAD) if rule == TIERS5 else None,
            "referee_inputs": {"kext_table_sha256": TABLE["_sha256"],
                               "a11_kext_table_sha256": TABLE["_sha256"] if rule == TIERS5 else None,
                               "u_top_mps": REF.U_TOP_MPS["blueboat"], "dwell_s": 0.0,
                               "runtime_margin": REF.RUNTIME_MARGIN},
            "meta": copy.deepcopy(meta)}
    spawn = {"kind": "spawn", "env": 1, "episode": 0, "component": "waves", "level": 2, "waves_level": 2,
             "hs_preset_m": 0.25, "hs_realised_m": 0.24, "n_components": 24, "eta_filtered_m": 0.1,
             "eta_point_m": 0.11, "z_calm_m": 0.007, "z_written_m": 0.107, "vz_written_mps": 0.3,
             # GPT r5: PhysX after 2 physics ticks (1/60 s): written + 0.3 m/s x 1/60 s + 0.002 m
             "z_physx_m": 0.107 + 0.005 + 0.002, "physx_source": C.PHYSX_SOURCE, "physx_ticks": 2}
    health = {"kind": "health", "env": 1, "episode": 0, "component": "waves", "level": 2, "waves_level": 2,
              "steps": 20, "window_steps": 20, "finite": True, "termination_in_window": None,
              "max_heave_dev_m": 0.01, "max_tilt_deg": 5.0, "max_abs_vz_mps": 0.1}
    timeout = timeout_end(2, "dynamic", 2, rule=rule)
    rel = []
    for fam, env in (("dynamic", 3), ("appearing", 4)):
        rel.append({"kind": "release", "env": env, "episode": 0, "component": fam, "level": 2, "family": fam,
                    "dose": 2, "nominal_s": 6.0, "expected_nominal_s": 6.0, "ratio": 3.0, "sa_mode": "live",
                    "publisher": True, "published_at_release": True, "release_mode": "trigger", "release_tick": 900})
        rel.append({"kind": "episode", "env": env, "episode": 0, "component": fam, "level": 2,
                    "termination": "collision", "elapsed_s": 20.0,
                    "runtime_cap": {"runtime_cap_s": 90.0, "frozen_deadline_s": 90.0, "components": [fam + "_D2"]},
                    "sa_channels": [{"family": fam, "dose": 2, "na": None, "released": True,
                                     "published_ticks": 30 if fam == "dynamic" else 1,
                                     "published_after_release_ticks": 29 if fam == "dynamic" else 0,
                                     "travel_m": 4.0 if fam == "dynamic" else 0.0, "swept_intervals": 29,
                                     "min_gap_m": 4.5}]})
    lines = [head, spawn, health, timeout] + rel + [{"kind": "end"}]
    return [dict(x, run=run) for x in lines]


def good_park(run="run-park", rule=TIERS5, task=TASK, levels=(0, 1, 2), driver="park"):
    """A park probe file (header meta.probe = its driver): one timeout at its own deadline per class in ``levels``
    (calm, wind D1, current D2), nothing else (so it evidences E3's classes only)."""
    head = dict(good(run, rule=rule, meta=dict(PARK_META, probe=dict(PARK_META["probe"], driver=driver)))[0], task=task)
    ends = [timeout_end(30 + k, comp, k, 120.0 + 2 * k, rule=rule)
            for k, comp in ((0, "calm"), (1, "wind"), (2, "current")) if k in levels]
    return [head] + [dict(x, run=run) for x in ends + [{"kind": "end"}]]


def good_fix(lines, rule=TIERS5):
    """The ppo_fix.json of a training run as train_journal_ppo.py writes it (fix['a11_vnext'] = ppo_vnext_a11
    Installed.summary): under tiers5 every TIMEOUT end of the evidence moved to terminated by StepHold and seen by the
    terminal guard; without A11 no a11_vnext."""
    n = sum(x.get("kind") == "episode" and x.get("termination") == "timeout" for x in lines)
    if rule != TIERS5:
        return {"g77d_bootstrap": {"rule": "time-limit bootstrap"}}
    return {"a11_vnext": {"consistent": True, "problems": [],
                          "block": {"switches": {"rw_terminal": "tiers5", "decision_hz": 10}, "hold_ticks": 6,
                                    "control_hz": 60},
                          "step": {"hold_ticks": 6, "timeouts_moved_to_terminated": n,
                                   "episodes_started_and_ended_inside_one_hold": 0},
                          "terminal_guard": {"mismatches": 0, "bootstrap_installed": False,
                                             "flag_after_install": False, "extreme_time_end_rows": n}}}


def write(directory, name, lines):
    path = Path(directory) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="ascii")
    return path


def write_runs(tmp, files, rule, fixes=None, fix_edit=None):
    """Each file in its own run folder (as the trainer's --out); a training file gets its ppo_fix.json (good_fix,
    then ``fix_edit``) unless ``fixes`` names one for its index (None: no ppo_fix.json)."""
    paths = []
    for k, lines in enumerate(files):
        path = write(tmp, "run%d/%s" % (k, C.FILE_NAME), lines)
        fixes_k = (fixes or {}).get(k, "auto")
        fix = good_fix(lines, rule) if fixes_k == "auto" and C._is_train(lines[0]) else \
            (None if fixes_k == "auto" else fixes_k)
        if fix is not None:
            fix = copy.deepcopy(fix)
            if fix_edit is not None:
                fix_edit(fix)
            (path.parent / "ppo_fix.json").write_text(json.dumps(fix), encoding="utf-8")
        paths.append(path)
    return paths


class CheckMixD2Smoke(unittest.TestCase):
    def results(self, *files, rule=TIERS5, task=TASK, fixes=None, fix_edit=None, details=False, park=True):
        if park:                                       # decision (a): the per-class deadline ends come from the park
            files = files + (good_park(rule=rule, task=task),)
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_runs(tmp, files, rule, fixes, fix_edit)
            got = C.check(C.load(paths), task, TREE, rule)
            self.assertEqual(C.main(["--task", task, "--expect-tree", TREE, "--deadline-rule", rule]
                                    + [str(p) for p in paths]),
                             0 if all(ok for _, ok, _ in got) else 1)
            if details:
                return {name: (ok, detail) for name, ok, detail in got}
            return {name: ok for name, ok, _ in got}

    def test_good_file_passes_every_item(self):
        for rule in sorted(C.DEADLINE_RULES):
            got = self.results(good(rule=rule), rule=rule)
            self.assertEqual(sorted(got), ["E0 integrity", "E1 spawn_d2", "E2 health_d2", "E3 timeout_d2",
                                           "E4 release_appearing", "E4 release_dynamic"])
            self.assertTrue(all(got.values()), (rule, got))

    def tamper(self, edit, *items, rule=TIERS5, fix_edit=None):
        lines = copy.deepcopy(good(rule=rule))
        edit(lines)
        got = self.results(lines, rule=rule, fix_edit=fix_edit)
        for item in items:
            self.assertFalse(got[item], (item, got))
        self.assertTrue(all(ok for name, ok in got.items() if name not in items), (items, got))

    def test_each_tamper_fails_its_item(self):
        self.tamper(lambda L: L[0].update(hazard_rule="state_anchored_v3"), "E0 integrity")
        self.tamper(lambda L: L[0].update(mode="d1"), "E0 integrity")
        self.tamper(lambda L: L[0].update(schema="usvbench.mix_d2_evidence/1"), "E0 integrity")
        self.tamper(lambda L: L[5].update(run="other"), "E0 integrity")
        self.tamper(lambda L: L.insert(6, copy.deepcopy(L[5])), "E0 integrity")             # episode twice
        self.tamper(lambda L: L[1].update(z_physx_m=0.2), "E1 spawn_d2")
        self.tamper(lambda L: L[1].update(hs_preset_m=0.125), "E1 spawn_d2")
        self.tamper(lambda L: L[1].update(hs_realised_m=0.125), "E1 spawn_d2")             # a D1 sea realised
        self.tamper(lambda L: L[1].update(eta_filtered_m=0.05), "E1 spawn_d2")              # not the sampled eta_f
        self.tamper(lambda L: L[1].update(eta_point_m=0.3), "E1 spawn_d2")                  # hull off the surface
        self.tamper(lambda L: L[1].update(waves_level=1), "E1 spawn_d2")                    # no D2 spawn at all
        self.tamper(lambda L: L[2].update(max_heave_dev_m=0.9), "E2 health_d2")
        self.tamper(lambda L: L[2].update(finite=False), "E2 health_d2")
        self.tamper(lambda L: L[2].update(termination_in_window="capsize"), "E2 health_d2")
        self.tamper(lambda L: L[2].update(steps=3), "E2 health_d2")                         # no complete window
        self.tamper(lambda L: L[3].update(elapsed_s=56.0), "E3 timeout_d2")                 # off its deadline
        self.tamper(lambda L: L[3]["runtime_cap"].update(components=["dynamic_D1"]), "E3 timeout_d2")
        self.tamper(lambda L: L[3].update(level=1), "E3 timeout_d2")
        self.tamper(lambda L: L[0].update(referee="v1"), "E3 timeout_d2")
        for rule in sorted(C.DEADLINE_RULES):
            self.tamper(lambda L: L[3].update(elapsed_s=L[3]["elapsed_s"] + 2 * DT), "E3 timeout_d2", rule=rule)
            self.tamper(lambda L: L[3]["deadline"].update(twin_deadline_s=L[3]["elapsed_s"] + DT), "E3 timeout_d2",
                        rule=rule)                                                           # the twin ran another
        self.tamper(lambda L: L[4].update(nominal_s=8.0), "E4 release_dynamic")              # D1 ratio x basis
        self.tamper(lambda L: L[4].update(ratio=4.0), "E4 release_dynamic")
        self.tamper(lambda L: L[4].update(published_at_release=False), "E4 release_dynamic")
        self.tamper(lambda L: L[4].update(release_tick=None), "E4 release_dynamic")
        self.tamper(lambda L: L[5]["sa_channels"][0].update(published_after_release_ticks=0), "E4 release_dynamic")
        self.tamper(lambda L: L[5]["sa_channels"][0].update(travel_m=0.0), "E4 release_dynamic")   # no later update
        self.tamper(lambda L: L[5]["sa_channels"][0].update(dose=1), "E4 release_dynamic")
        self.tamper(lambda L: L[5].update(episode=1), "E4 release_dynamic")                  # another episode's end
        self.tamper(lambda L: L[7]["sa_channels"][0].update(min_gap_m=None), "E4 release_appearing")
        self.tamper(lambda L: L[7]["sa_channels"][0].update(published_ticks=0), "E4 release_appearing")
        self.tamper(lambda L: L[6].update(dose=1), "E4 release_appearing")
        self.tamper(lambda L: L[6].update(sa_mode="shadow"), "E4 release_appearing")

    def test_gpt_r3_non_finite_readings_fail(self):
        """GPT r3 item 4: E1 and E3 passed with non-finite readings in r2."""
        for field in ("z_physx_m", "vz_written_mps", "z_written_m", "z_calm_m", "eta_point_m", "eta_filtered_m",
                      "hs_realised_m"):
            for value in ("nan", "inf", None):
                self.tamper(lambda L: L[1].update({field: value}), "E1 spawn_d2")
        for value in ("nan", "inf", None):
            for rule in sorted(C.DEADLINE_RULES):
                self.tamper(lambda L: L[3].update(elapsed_s=value), "E3 timeout_d2", rule=rule)
                self.tamper(lambda L: L[3]["deadline"].update(twin_deadline_s=value), "E3 timeout_d2", rule=rule)
                self.tamper(lambda L: L[3]["runtime_cap"].update(runtime_cap_s=value), "E3 timeout_d2", rule=rule)
                self.tamper(lambda L: L[3]["runtime_cap"].update(frozen_deadline_s=value), "E3 timeout_d2", rule=rule)
                self.tamper(lambda L: L[3]["runtime_cap"].update(extreme_time_s=value), "E3 timeout_d2", rule=rule)
            for key in ("extreme_time_s", "episode_deadline_s", "a11_deadline_s", "k_extreme", "frozen_deadline_s",
                        "route_length_m"):                                                   # RUN20261210-02, r8
                self.tamper(lambda L: L[3]["deadline"]["a11_lines"].update({key: value}), "E3 timeout_d2")
        self.tamper(lambda L: L[2].update(max_heave_dev_m="nan"), "E2 health_d2")

    def test_gpt_r3_release_and_end_must_be_one_run_and_episode(self):
        """GPT r3 item 3: a release in one file paired with an episode end in another file passed E4 in r2."""
        a, b = good("run-a"), good("run-b")
        del a[5]                                       # file A: the dynamic release, its episode end removed
        b = [x for x in b if not (x["kind"] == "release" and x["family"] == "dynamic")]   # B: the end, no release
        got = self.results(a, b)
        self.assertFalse(got["E4 release_dynamic"], got)
        self.assertTrue(got["E4 release_appearing"] and got["E0 integrity"], got)
        same = good("run-a")                           # a copy of one run is not a second run
        self.assertFalse(self.results(good("run-a"), same)["E0 integrity"])

    def test_gpt_r3_empty_channel_declarations_keep_e4(self):
        """GPT r3 item 3: empty sa_channels dropped every E4 item in r2; the task's families are required."""
        lines = good()
        lines[0]["sa_channels"] = []
        lines = [x for x in lines if x["kind"] != "release"]
        got = self.results(lines)
        self.assertIn("E4 release_dynamic", got)
        self.assertIn("E4 release_appearing", got)
        self.assertFalse(got["E4 release_dynamic"] or got["E4 release_appearing"] or got["E0 integrity"], got)
        lines = good()
        lines[0]["sa_channels"] = [["dynamic", 1]]                # one family declared: E0 fails, E4 kept
        self.assertFalse(self.results(lines)["E0 integrity"])

    def test_gpt_r4_appearing_must_be_tracked_after_the_release(self):
        """GPT r4 item 1: an episode ending ON the release tick has min_gap_m (set at release, bridge.py:550) and one
        hand-over, but no interval tracked after the release: E4 must fail (r3 passed it)."""
        def ends_on_release_tick(fam, k):
            def edit(L):
                ch = L[k]["sa_channels"][0]
                ch.update(swept_intervals=0, published_ticks=1, published_after_release_ticks=0)
                if fam == "dynamic":
                    ch.update(travel_m=0.0)
            return edit
        self.tamper(ends_on_release_tick("appearing", 7), "E4 release_appearing")
        self.tamper(ends_on_release_tick("dynamic", 5), "E4 release_dynamic")
        for value in (0, None, "1", True):
            self.tamper(lambda L: L[7]["sa_channels"][0].update(swept_intervals=value), "E4 release_appearing")
            self.tamper(lambda L: L[5]["sa_channels"][0].update(swept_intervals=value), "E4 release_dynamic")

    def test_gpt_r4_inputs_must_be_the_campaign_configuration(self):
        """GPT r4 item 2: a genuine v3 diagnostic run (both rule fields v3), another vessel, or another / missing
        code tree fails E0; the --expect-tree digest is required and must be a digest."""
        self.tamper(lambda L: L[0].update(sa_rule="state_anchored_v3", hazard_rule="state_anchored_v3"),
                    "E0 integrity")
        self.tamper(lambda L: L[0].update(vessel="wamv"), "E0 integrity", "E3 timeout_d2")   # no pinned U_top
        self.tamper(lambda L: L[0].update(vessel=None), "E0 integrity", "E3 timeout_d2")
        self.tamper(lambda L: L[0].update(code_tree_sha256="cd" * 32), "E0 integrity")
        self.tamper(lambda L: L[0].pop("code_tree_sha256"), "E0 integrity")
        other = good("run-b")
        other[0]["code_tree_sha256"] = "cd" * 32        # a second input from another tree
        self.assertFalse(self.results(good("run-a"), other)["E0 integrity"])
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, "f.jsonl", good())
            for bad in ("", "AB" * 32, "ab" * 31, None):
                with self.assertRaises(SystemExit):
                    C.check(C.load([path]), TASK, bad, TIERS5)
            with self.assertRaises(SystemExit):              # argparse: --expect-tree is required
                C.main(["--task", TASK, str(path)])

    def test_gpt_r5_spawn_height_must_come_from_physx_after_a_step(self):
        """GPT r5: E1 compared the requested height with Isaac Lab's cached copy of the request. Now the PhysX
        height after the first control step's physics ticks must match the written height moved on at the written
        vertical speed (SPAWN_STEP_TOL_M); a PhysX that kept the calm height fails."""
        moved = 0.3 * 2 / 120
        self.tamper(lambda L: L[1].update(z_physx_m=0.007 + moved), "E1 spawn_d2")       # PhysX kept the calm height
        self.tamper(lambda L: L[1].update(z_physx_m=0.107 + moved + 0.011), "E1 spawn_d2")   # beyond the tolerance
        for source in (None, "root_link_pose_w", ""):
            self.tamper(lambda L: L[1].update(physx_source=source), "E1 spawn_d2")
        for ticks in (0, 3, None, True, 2.0):            # not inside the first control step (2 physics ticks)
            self.tamper(lambda L: L[1].update(physx_ticks=ticks), "E1 spawn_d2")
        # a spawn too close to calm water cannot tell a received height from a lost one: no discriminating spawn
        self.tamper(lambda L: L[1].update(eta_filtered_m=0.02, z_written_m=0.027, z_physx_m=0.027 + moved,
                                          eta_point_m=0.02), "E1 spawn_d2")

    def test_a_timeout_off_its_cap_anywhere_fails(self):
        for rule in sorted(C.DEADLINE_RULES):
            def add(L):
                L.insert(4, dict(timeout_end(5, "wind", 1, rule=rule, elapsed_s=30.0), run=L[0]["run"]))
            self.tamper(add, "E3 timeout_d2", rule=rule)

    def with_classes(self, rule, **over):
        L = good(rule=rule)
        ends = [timeout_end(6, "calm", 0, 124.0, rule=rule), timeout_end(7, "wind", 1, 126.0, rule=rule),
                timeout_end(8, "current", 2, 128.0, rule=rule), timeout_end(9, "actuator.lag", 2, 132.0, rule=rule)]
        for x in ends:
            x.update(over)
        L[4:4] = [dict(x, run=L[0]["run"]) for x in ends]
        return L

    def test_run20261210_02_finding_a_every_class_at_its_own_deadline(self):
        """RUN20261210-02 finding A: the real D02 path_following trainings (42L2-44L2 and 42M2-44M2) run A11
        rw_terminal tiers5, so every episode ends by time at the first control tick at or after ITS class's extreme
        time (a11_family.py reset_rows), never at the runtime cap. Calm, D1 and D2 each at their own deadline pass;
        the same files judged by the other rule, the old runtime-cap ends under tiers5, a header that does not run the
        rule, or any A11 / runtime-cap disagreement fail."""
        for rule in sorted(C.DEADLINE_RULES):
            self.assertTrue(all(self.results(self.with_classes(rule), rule=rule).values()), rule)
            other = [r for r in C.DEADLINE_RULES if r != rule][0]
            self.assertFalse(self.results(self.with_classes(rule), rule=other)["E3 timeout_d2"], (rule, other))
        # the r7 expectation (each class at its runtime cap) on a tiers5 run: every class fails
        for k in (4, 5, 6):
            def at_cap(L, k=k):
                L[k]["elapsed_s"] = L[k]["runtime_cap"]["runtime_cap_s"]
                L[k]["deadline"]["twin_deadline_s"] = L[k]["elapsed_s"]
            self.tamper(lambda L: (L.__setitem__(slice(0, None), self.with_classes(TIERS5)), at_cap(L)),
                        "E3 timeout_d2")

        def edit(fn):
            return lambda L: (L.__setitem__(slice(0, None), self.with_classes(TIERS5)), fn(L))
        lines = lambda L, k=5: L[k]["deadline"]["a11_lines"]                      # noqa: E731
        self.tamper(edit(lambda L: L[0].update(a11=None)), "E3 timeout_d2")                    # no A11 in the run
        self.tamper(edit(lambda L: L[0]["a11"].update(tiers5=False)), "E3 timeout_d2")
        self.tamper(edit(lambda L: L[0]["a11"].update(uncapped=False)), "E3 timeout_d2")
        self.tamper(edit(lambda L: L[0]["a11"]["switches"].update(rw_terminal="old")), "E3 timeout_d2")
        self.tamper(edit(lambda L: lines(L).update(extreme_time_s=lines(L)["extreme_time_s"] + 0.5)),
                    "E3 timeout_d2")                                                           # another class's time
        self.tamper(edit(lambda L: lines(L).update(k_source="wind_D2")), "E3 timeout_d2")
        self.tamper(edit(lambda L: lines(L).update(k_extreme=9.9)), "E3 timeout_d2")
        self.tamper(edit(lambda L: lines(L).update(route_length_m=lines(L)["route_length_m"] + 1.0)), "E3 timeout_d2")
        self.tamper(edit(lambda L: lines(L).update(frozen_deadline_s=131.0)), "E3 timeout_d2")
        self.tamper(edit(lambda L: lines(L).update(extreme_uncapped=False)), "E3 timeout_d2")
        self.tamper(edit(lambda L: lines(L).update(a11_deadline_s=lines(L)["a11_deadline_s"] + DT)), "E3 timeout_d2")
        self.tamper(edit(lambda L: L[5]["deadline"].update(rule="runtime_cap")), "E3 timeout_d2")
        self.tamper(edit(lambda L: L[4].update(component="wind")), "E3 timeout_d2")            # calm labelled wind
        self.tamper(edit(lambda L: L[6]["runtime_cap"].update(components=["current_D1"])), "E3 timeout_d2")
        self.tamper(edit(lambda L: L[6].update(level=3)), "E3 timeout_d2")
        # a header with tiers5 judged by the runtime cap rule, and one without A11 judged by tiers5
        self.assertFalse(self.results(self.with_classes(TIERS5), rule="runtime_cap")["E3 timeout_d2"])
        no_a11 = self.with_classes(TIERS5)
        no_a11[0]["a11"] = None
        self.assertFalse(self.results(no_a11)["E3 timeout_d2"])
        with self.assertRaises(SystemExit):
            C.check(C.load([]), TASK, TREE, "frozen")
        with tempfile.TemporaryDirectory() as tmp:                     # argparse: --deadline-rule is required
            path = write(tmp, "f.jsonl", good())
            with self.assertRaises(SystemExit):
                C.main(["--task", TASK, "--expect-tree", TREE, str(path)])

    def test_gpt_r8_item1_a_shared_wrong_dose_lookup_fails(self):
        """GPT r8 item 1 reproduction: a waves D2 episode whose shared k lookup took the D1 cell (2.7, not 2.9). The
        runtime-cap record, A11's lines, the twin and the end all agree on that wrong extreme time and the label keeps
        D2; r8 passed it. The checker now derives the extreme time from the pinned table itself: it fails, with the
        D1 source and with the source relabelled D2; the right lookup passes. Under runtime_cap the record's cap must
        also equal max(frozen, first tick >= 1.2 x extreme)."""
        columns = TABLE["k_extreme"]
        self.assertEqual((columns["waves"]["1"], columns["waves"]["2"]), (2.7, 2.9))
        for rule in sorted(C.DEADLINE_RULES):
            def add(**kw):
                def edit(L):
                    L.insert(4, dict(timeout_end(11, "waves", 2, 128.0, rule=rule, **kw), run=L[0]["run"]))
                return edit
            lines = copy.deepcopy(good(rule=rule))
            add()(lines)
            self.assertTrue(all(self.results(lines, rule=rule).values()), rule)          # the right lookup
            wrong = timeout_end(11, "waves", 2, 128.0, rule=rule, lookup_level=1)
            self.assertEqual((wrong["runtime_cap"]["k_extreme"], wrong["runtime_cap"]["k_extreme_source"]),
                             (2.7, "waves_D1"))
            self.tamper(add(lookup_level=1), "E3 timeout_d2", rule=rule)
            self.tamper(add(lookup_level=1, k_source="waves_D2"), "E3 timeout_d2", rule=rule)
            ref, why = C.reference(TASK, "blueboat_v2")
            limit, why = C.expected_deadline(dict(wrong, run="r"), rule, DT, ref)
            self.assertIsNone(limit)
            self.assertIn("pinned table", why)

        def cap_moved(L):                         # a cap one second later, the twin and the end moved with it
            x = L[3]
            x["runtime_cap"]["runtime_cap_s"] += 1.0
            x["deadline"]["twin_deadline_s"] = x["elapsed_s"] = x["runtime_cap"]["runtime_cap_s"]
        self.tamper(cap_moved, "E3 timeout_d2", rule="runtime_cap")
        self.tamper(lambda L: L[3]["runtime_cap"].update(runtime_cap_s=L[3]["runtime_cap"]["runtime_cap_s"] + 1.0),
                    "E3 timeout_d2")                                        # tiers5 checks the record's cap too
        # the header's referee inputs must be the pinned ones (what the env and A11 loaded)
        for key, value in (("kext_table_sha256", "0" * 64), ("a11_kext_table_sha256", "0" * 64),
                           ("u_top_mps", 3.0), ("dwell_s", 5.0), ("runtime_margin", 1.0)):
            self.tamper(lambda L: L[0]["referee_inputs"].update({key: value}), "E3 timeout_d2")
        self.tamper(lambda L: L[0].pop("referee_inputs"), "E3 timeout_d2")
        # the checker's own table must be the pinned file
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "k.json"
            other.write_bytes(C.KEXT_TABLE_PATH.read_bytes().replace(b"2.9", b"2.8", 1))
            ref, why = C.reference(TASK, "blueboat_v2", path=other)
            self.assertIsNone(ref)
            self.assertIn("pinned", why)
        self.assertEqual(C.reference("docking", "blueboat_v2")[0], None)        # no pinned dwell for it
        self.assertEqual((C.KEXT_TABLE_SHA256, C.U_TOP_MPS["blueboat_v2"], C.RUNTIME_MARGIN),
                         (REF.KEXT_TABLE_SHA256, REF.U_TOP_MPS["blueboat"], REF.RUNTIME_MARGIN))
        self.assertEqual({t: REF.DWELL_S.get(t, 0.0) for t in C.DWELL_S}, C.DWELL_S)

    def test_run20261210_02_path_line_rule_timeout_is_no_cap_timeout(self):
        """RUN20261210-02 (4080 GPU smoke of 509098b): with USVBENCH_PATH_LINE_RULE=line90_2m, path_following ends an
        episode that passed every gate with < 90 % on the line as a TIMEOUT-coded failure at that tick (29 training
        episodes, 25-46 s against caps of 127-135 s); E3 counted them as cap timeouts off their cap. The recorder now
        marks them line_short: not a cap timeout, in (0, deadline], path_following only (GPT r8 item 2: no one-period
        tolerance)."""
        def e3(task, edit, rule=TIERS5):
            lines = copy.deepcopy(good(rule=rule))
            lines[0]["task"] = task
            edit(lines)
            with tempfile.TemporaryDirectory() as tmp:
                paths = write_runs(tmp, [lines, good_park(rule=rule, task=task)], rule)
                got = {n: ok for n, ok, _ in C.check(C.load(paths), task, TREE, rule)}
            self.assertTrue(all(ok for n, ok in got.items() if n != "E3 timeout_d2"), got)
            return got["E3 timeout_d2"]

        def short_end(elapsed, flag=True, level=0, component="calm", rule=TIERS5):
            def edit(L):                      # the 4080 smoke's env 30
                L.insert(4, dict(timeout_end(30, component, level, 134.05, elapsed_s=elapsed, rule=rule,
                                             line_short=flag), run=L[0]["run"]))
            return edit

        pf = C.LINE_RULE_TASK
        self.assertEqual(pf, "path_following")
        for rule in sorted(C.DEADLINE_RULES):
            limit = timeout_end(30, "calm", 0, 134.05, rule=rule)["deadline"]["twin_deadline_s"]
            self.assertTrue(e3(pf, lambda L: None, rule), rule)
            self.assertTrue(e3(pf, short_end(35.833333333333336, rule=rule), rule), rule)
            self.assertTrue(e3(pf, short_end(35.57, level=2, component="perception.noise", rule=rule), rule))
            self.assertTrue(e3(pf, short_end(limit, rule=rule), rule))               # line short on the deadline tick
            self.assertTrue(e3(pf, short_end(DT, rule=rule), rule))                  # the first tick
            self.assertFalse(e3(pf, short_end(35.833333333333336, flag=None, rule=rule), rule))   # unmarked: off
            self.assertFalse(e3(pf, short_end(35.833333333333336, flag=False, rule=rule), rule))
            self.assertFalse(e3(pf, short_end(limit + 2 * DT, rule=rule), rule))      # after the deadline: never
            self.assertFalse(e3(pf, short_end(limit + DT, rule=rule), rule))          # GPT r8 item 2: one tick late
            self.assertFalse(e3(pf, short_end(limit + 2e-6, rule=rule), rule))
            self.assertFalse(e3(pf, short_end(0.0, rule=rule), rule))                 # GPT r8 item 2: elapsed > 0
            self.assertFalse(e3(pf, short_end(-DT, rule=rule), rule))
            self.assertFalse(e3(pf, short_end("nan", rule=rule), rule))
            self.assertFalse(e3(TASK, short_end(35.833333333333336, rule=rule), rule))   # no line rule on iceberg
            self.assertTrue(e3(pf, lambda L: L[3].update(line_short=True, elapsed_s=30.0), rule))   # (a): fine
        # the runtime cap is no limit for a line-short end under tiers5: after the A11 deadline it fails
        self.assertFalse(e3(pf, short_end(100.0)))
        # an ORDINARY deadline timeout keeps the one-period tolerance (the twin samples on the tick grid)
        self.assertTrue(e3(pf, lambda L: L[3].update(elapsed_s=L[3]["elapsed_s"] + DT)))

    def test_decision_a_training_file_evidences_the_conversion_probes_the_classes(self):
        """GPT r8 notes, coordinator decision (a) 2026-12-10: training episodes end by success / collision / line_short
        long before their 55-67 s tiers5 deadlines, so a deadline-driven training timeout cannot be guaranteed at any
        budget. E3 therefore needs (i) a training file (meta.probe null) with >= 1 TIMEOUT-coded end (line_short
        counts) that StepHold converted: ppo_fix.json timeouts_moved_to_terminated = the guard's extreme-time rows =
        the evidence's TIMEOUT ends, 0 mismatches, bootstrap off, no episode inside one hold, hold 6, consistent,
        tiers5; every training TIMEOUT end passing its own rule; and (ii) calm, D1 and D2 ends at their own deadline
        in the PROBE files. Park / seek alone never pass."""
        for rule in sorted(C.DEADLINE_RULES):
            park = good_park(rule=rule)
            got = self.results(park, rule=rule, park=False, details=True)            # park alone: no
            self.assertFalse(got["E3 timeout_d2"][0], got["E3 timeout_d2"])
            self.assertIn("no training-smoke file", got["E3 timeout_d2"][1])
            self.assertTrue(self.results(good("run-t", rule=rule), park, rule=rule, park=False)["E3 timeout_d2"])
            for meta in ({}, {"purpose": "training_smoke"}, None):               # no explicit probe null: no train
                self.assertFalse(self.results(good("run-t", rule=rule, meta=meta), rule=rule)["E3 timeout_d2"])
            # (i) a training file whose ONLY timeout is line_short + a park covering calm / D1 / D2: yes
            train = good("run-t", rule=rule)
            train[0]["task"] = "path_following"
            train[3].update(line_short=True, elapsed_s=30.0)
            park_pf = good_park(rule=rule, task="path_following")
            got = self.results(train, park_pf, rule=rule, task="path_following", park=False, details=True)
            self.assertTrue(got["E3 timeout_d2"][0], got["E3 timeout_d2"])
            self.assertIn("'line_short': 1", got["E3 timeout_d2"][1])
            self.assertIn("'deadline_driven': 0", got["E3 timeout_d2"][1])
            self.assertTrue(all(ok for ok, _ in got.values()), got)
            # ... its line_short end one tick after the deadline: no (each training TIMEOUT end passes its rule)
            late = [dict(x) for x in train]
            late[3] = dict(late[3], elapsed_s=late[3]["deadline"]["twin_deadline_s"] + DT)
            self.assertFalse(self.results(late, park_pf, rule=rule, task="path_following",
                                          park=False)["E3 timeout_d2"])
            # ... a training TIMEOUT end off its own deadline: no
            off = [dict(x) for x in good("run-t", rule=rule)]
            off[3] = dict(off[3], elapsed_s=off[3]["elapsed_s"] - 1.0)
            self.assertFalse(self.results(off, park, rule=rule, park=False)["E3 timeout_d2"])
            # a training file with no TIMEOUT-coded end at all: no
            none = [x for x in good("run-t", rule=rule) if x.get("termination") != "timeout"]
            got = self.results(none, park, rule=rule, park=False, details=True)
            self.assertFalse(got["E3 timeout_d2"][0], got["E3 timeout_d2"])
            self.assertIn("no TIMEOUT-coded end in the training file", got["E3 timeout_d2"][1])
            # (ii) the park lacks a class: no; the classes only in the training file: no
            for level in (0, 1, 2):
                got = self.results(good("run-t", rule=rule), good_park(rule=rule, levels=[k for k in (0, 1, 2)
                                                                                         if k != level]),
                                   rule=rule, park=False, details=True)
                self.assertFalse(got["E3 timeout_d2"][0], (level, got["E3 timeout_d2"]))
                self.assertIn("missing ['%s']" % ("calm", "D1", "D2")[level], got["E3 timeout_d2"][1])
            rich = good("run-t", rule=rule)
            rich[4:4] = [dict(timeout_end(20 + k, comp, k, rule=rule), run="run-t")
                         for k, comp in ((0, "calm"), (1, "wind"))]
            self.assertFalse(self.results(rich, good_park(rule=rule, levels=[]), rule=rule,
                                          park=False)["E3 timeout_d2"])
            seek = good_park("run-s", rule=rule, driver="seek")                     # a seek probe may give them too
            self.assertTrue(self.results(good("run-t", rule=rule), seek, rule=rule, park=False)["E3 timeout_d2"])
            # no ppo_fix.json next to the training evidence
            self.assertFalse(self.results(good("run-t", rule=rule), park, rule=rule, park=False,
                                          fixes={0: None})["E3 timeout_d2"])
        # tiers5: the PPO-side conversion
        for edit in (lambda F: F["a11_vnext"]["terminal_guard"].update(mismatches=1),
                     lambda F: F["a11_vnext"]["terminal_guard"].update(mismatches=None),
                     lambda F: F["a11_vnext"]["terminal_guard"].update(bootstrap_installed=True),
                     lambda F: F["a11_vnext"]["terminal_guard"].update(flag_after_install=True),
                     lambda F: F["a11_vnext"]["terminal_guard"].update(extreme_time_end_rows=0),
                     lambda F: F["a11_vnext"]["terminal_guard"].update(extreme_time_end_rows=2),
                     lambda F: F["a11_vnext"]["step"].update(timeouts_moved_to_terminated=0),
                     lambda F: F["a11_vnext"]["step"].update(timeouts_moved_to_terminated=True),
                     lambda F: F["a11_vnext"]["step"].update(episodes_started_and_ended_inside_one_hold=1),
                     lambda F: F["a11_vnext"]["step"].update(hold_ticks=1),
                     lambda F: F["a11_vnext"].update(consistent=False),
                     lambda F: F["a11_vnext"].update(problems=["the step wrapper never ran"]),
                     lambda F: F["a11_vnext"]["block"]["switches"].update(rw_terminal="old"),
                     lambda F: F.pop("a11_vnext")):
            self.tamper(lambda L: None, "E3 timeout_d2", fix_edit=edit)
        # GPT r9 item 1: header and sidecar AGREE on a rate that is not the campaign's (60 Hz decisions, hold 1)
        def fast(F):
            F["a11_vnext"]["block"]["switches"]["decision_hz"] = 60
            F["a11_vnext"]["block"]["hold_ticks"] = 1
            F["a11_vnext"]["step"]["hold_ticks"] = 1
        self.tamper(lambda L: L[0]["a11"]["switches"].update(decision_hz=60), "E3 timeout_d2", fix_edit=fast)
        lines = good()
        lines[0]["a11"]["switches"]["decision_hz"] = 60
        got = self.results(lines, fix_edit=fast, details=True)
        self.assertFalse(got["E3 timeout_d2"][0])
        self.assertIn("not the campaign's rates", got["E3 timeout_d2"][1])
        # ... and each pinned value alone: header decision rate, control period, sidecar block, StepHold
        for edit, fix_edit in ((lambda L: L[0]["a11"]["switches"].update(decision_hz=20), None),
                               (lambda L: L[0]["a11"]["switches"].update(decision_hz=True), None),
                               (lambda L: L[0]["a11"]["switches"].pop("decision_hz"), None),
                               (lambda L: L[0]["a11"].update(control_dt_s=1 / 30), None),
                               (lambda L: None, lambda F: F["a11_vnext"]["block"]["switches"].update(decision_hz=20)),
                               (lambda L: None, lambda F: F["a11_vnext"]["block"].update(hold_ticks=3)),
                               (lambda L: None, lambda F: F["a11_vnext"]["block"].pop("hold_ticks")),
                               (lambda L: None, lambda F: F["a11_vnext"]["block"].update(control_hz=120)),
                               (lambda L: None, lambda F: F["a11_vnext"]["step"].update(hold_ticks=6.5))):
            self.tamper(edit, "E3 timeout_d2", fix_edit=fix_edit)
        self.assertEqual((C.CAMPAIGN_DECISION_HZ, C.CAMPAIGN_CONTROL_HZ, C.CAMPAIGN_HOLD_TICKS), (10, 60, 6))
        # both counts equal, but not the evidence's TIMEOUT ends
        def both(F):
            F["a11_vnext"]["step"]["timeouts_moved_to_terminated"] = 2
            F["a11_vnext"]["terminal_guard"]["extreme_time_end_rows"] = 2
        self.tamper(lambda L: None, "E3 timeout_d2", fix_edit=both)
        # runtime_cap: a training run that ran tiers5 is not a runtime-cap run
        lines = good(rule="runtime_cap")
        self.assertFalse(self.results(lines, rule="runtime_cap", fixes={0: good_fix(lines, TIERS5)})["E3 timeout_d2"])

    def test_iceberg_route_start_clock_offset(self):
        """Iceberg mix_d2 (schema /7): the control runs carry A11 route_starts on; a route start sets the clock forward
        by its offset (a11_hazard_nav.route_reset) and the twin runs extreme deadline - offset, counted from the start.
        E3 checks every end against that, with the offset bounded (>= 0, tick grid, <= 1.4 x T_direct), and an offset
        is refused without route starts."""
        def routed(lines, offset=None, flag=True, twin_shift=0.0):
            """route_starts on in the header; the training file's timeout (line 3) moved to a route start of
            ``offset`` s (twin and end = deadline - offset, + twin_shift on the twin)."""
            lines = copy.deepcopy(lines)
            lines[0]["a11"]["switches"]["route_starts"] = "on"
            for x in lines[1:]:
                if x.get("kind") == "episode" and x.get("termination") == "timeout":
                    x["deadline"]["route_starts"] = flag
            if offset is not None:
                x = lines[3]
                new = timeout_end(x["env"], x["component"], x["level"], clock_offset_s=offset, route_starts=flag)
                new["deadline"]["twin_deadline_s"] += twin_shift
                lines[3] = dict(new, run=x["run"])
            return lines

        def e3(train, park=None, rule=TIERS5):
            park = routed(good_park()) if park is None else park
            got = self.results(train, park, rule=rule, park=False, details=True)
            self.assertTrue(all(ok for n, (ok, _) in got.items() if n != "E3 timeout_d2"), got)
            return got["E3 timeout_d2"]

        steps = 600                                        # 10 s on the 1/60 s grid
        offset = steps * DT
        ok = e3(routed(good("run-t"), offset))
        self.assertTrue(ok[0], ok)
        self.assertTrue(e3(routed(good("run-t")))[0])                                      # formal start: 0
        # the old checker's expectation (twin = the unshifted deadline) is now wrong: the twin ran deadline - offset
        self.assertFalse(e3(routed(good("run-t"), offset, twin_shift=offset))[0])
        end = routed(good("run-t"), offset)
        end[3]["elapsed_s"] += offset                      # ended at the unshifted deadline: off its own
        self.assertFalse(e3(end)[0])
        length = FROZEN / 2.0
        bound = 1.4 * length / REF.U_TOP_MPS["blueboat"]
        top = math.floor(bound / DT) * DT                 # the largest offset on the grid inside the bound
        self.assertTrue(e3(routed(good("run-t"), top))[0])
        # 总管 12-10 (GPT icemix r1 item 3): the env rounds the offset to the NEAREST tick, so the largest real offset
        # is round(bound / DT) ticks, up to half a tick past the raw bound. Here bound / DT = 1819.80: tick 1820 lies
        # past the raw bound and passes only with the half-tick margin; tick 1821 fails.
        nearest = round(bound / DT) * DT
        self.assertGreater(nearest, bound)                # this fixture exercises the margin
        self.assertEqual(round(bound / DT), 1820)
        self.assertTrue(e3(routed(good("run-t"), nearest))[0])
        for bad in (offset + 0.005, -offset, nearest + DT, float("nan")):
            lines = routed(good("run-t"), offset)
            lines[3]["deadline"]["clock_offset_s"] = "nan" if bad != bad else bad
            lines[3]["deadline"]["twin_deadline_s"] = lines[3]["elapsed_s"] = (
                lines[3]["deadline"]["a11_lines"]["episode_deadline_s"] - (0.0 if bad != bad else bad))
            self.assertFalse(e3(lines)[0], bad)
        # the recorder's flag must be the header's switch; an offset needs route starts
        self.assertFalse(e3(routed(good("run-t"), offset, flag=False))[0])
        plain = good("run-t")
        new = timeout_end(2, "dynamic", 2, clock_offset_s=offset, route_starts=False)
        plain[3] = dict(new, run="run-t")
        self.assertFalse(e3(plain, good_park())[0])
        self.assertTrue(e3(good("run-t"), good_park())[0])                              # no route starts: unchanged
        # a probe with route starts on (formal starts, offset 0) and with one mid-route end
        park = routed(good_park())
        park[1] = dict(timeout_end(30, "calm", 0, 120.0, clock_offset_s=offset, route_starts=True), run=park[1]["run"])
        self.assertTrue(e3(routed(good("run-t")), park)[0])
        park[1]["deadline"]["twin_deadline_s"] += offset
        self.assertFalse(e3(routed(good("run-t")), park)[0])
        # runtime_cap (no A11): the recorder writes null offsets; a number there is refused
        self.assertTrue(e3(good("run-t", rule="runtime_cap"), good_park(rule="runtime_cap"), rule="runtime_cap")[0])
        rc = good("run-t", rule="runtime_cap")
        rc[3]["deadline"].update(clock_offset_s=offset, route_starts=None)
        self.assertFalse(e3(rc, good_park(rule="runtime_cap"), rule="runtime_cap")[0])

    def e4(self, task, drop=()):
        """The E4 items of a training file + park of ``task`` (header task set), the release lines of the families
        in ``drop`` (and their episodes) removed."""
        lines = [dict(x, task=task) if x.get("kind") == "header" else x for x in good("run-t")]
        lines = [x for x in lines if not (x.get("kind") in ("release", "episode") and x.get("component") in drop)]
        with tempfile.TemporaryDirectory() as tmp:
            got = C.check(C.load(write_runs(tmp, [lines, good_park(task=task)], TIERS5)), task, TREE, TIERS5)
        return {name: ok for name, ok, _ in got if name.startswith("E4")}

    def test_new_tasks_mix_only_their_families(self):
        """Tree 39 new tasks (MAIN_TABLE_HAZARD_EXCLUSIONS, 00_shared rule 4): scatter / path_hazard need both
        families; moving water needs appearing and must release no dynamic obstacle; fortress / station keeping mix
        none: any release fails, none passes (E4 release_none). The old tasks keep their items."""
        for task in ("scatter", "path_hazard"):
            self.assertEqual(self.e4(task), {"E4 release_appearing": True, "E4 release_dynamic": True}, task)
            self.assertFalse(self.e4(task, drop=("dynamic",)).get("E4 release_dynamic", False), task)
        self.assertEqual(self.e4("moving_basin", drop=("dynamic",)),
                         {"E4 excluded_dynamic": True, "E4 release_appearing": True})
        self.assertEqual(self.e4("moving_basin"), {"E4 excluded_dynamic": False, "E4 release_appearing": True})
        self.assertFalse(self.e4("moving_basin", drop=("dynamic", "appearing"))["E4 release_appearing"])
        for task in ("fortress", "station_keeping"):
            self.assertEqual(self.e4(task, drop=("dynamic", "appearing")),
                             {"E4 excluded_appearing": True, "E4 excluded_dynamic": True, "E4 release_none": True},
                             task)
            self.assertEqual(self.e4(task), {"E4 excluded_appearing": False, "E4 excluded_dynamic": False,
                                             "E4 release_none": False}, task)
        self.assertEqual(self.e4("iceberg"), {"E4 release_appearing": True, "E4 release_dynamic": True})
        self.assertEqual(C.DWELL_S["station_keeping"], REF.DWELL_S["station_keeping"])

    def test_station_keeping_in_circle_clock_offset(self):
        """a11_station_keeping.reset_rows (史进 12-10 item 27): an in-circle start already holding S s (S = 0, or 20 +
        U[20, 50], not on the tick grid) moves A11's deadline back by S and the twin's to the first tick at or after
        (deadline - S); the A11 lines stay. Other tasks keep the iceberg rule (an off-grid offset fails)."""
        frozen = 130.0
        ref, why = C.reference("station_keeping", "blueboat_v2")
        self.assertIsNone(why)

        def end(offset, flag=True, a11_shift=None, twin=None, task="station_keeping"):
            cap_s, rec = REF.runtime_deadline_s(task=task, vessel="blueboat", frozen_deadline_s=frozen,
                                                components=[], table=TABLE, control_dt_s=DT)
            tiers5 = REF.tick_ceil_s(rec["extreme_time_s"], DT)
            want = math.ceil((tiers5 - offset - 1e-9) / DT) * DT
            lines = {"extreme_time_s": rec["extreme_time_s"], "k_extreme": rec["k_extreme"],
                     "k_source": rec["k_extreme_source"], "episode_deadline_s": tiers5,
                     "a11_deadline_s": tiers5 - (offset if a11_shift is None else a11_shift),
                     "frozen_deadline_s": frozen, "extreme_uncapped": True,
                     "route_length_m": (frozen - REF.DWELL_S.get(task, 0.0)) / 2.0}
            x = {"level": 0, "component": "calm", "runtime_cap": dict(rec, components=[]),
                 "deadline": {"rule": TIERS5, "twin_deadline_s": want if twin is None else twin, "a11_lines": lines,
                              "clock_offset_s": offset, "route_starts": flag}}
            r = ref if task == "station_keeping" else C.reference(task, "blueboat_v2")[0]
            return C.expected_deadline(x, TIERS5, DT, r, route_starts=True, task=task), want, tiers5

        (limit, why), want, tiers5 = end(0.0)
        self.assertEqual((limit, why), (want, None))
        self.assertAlmostEqual(limit, tiers5, places=9)
        for s in (40.0, 55.3217, 70.0):
            (limit, why), want, _ = end(s)
            self.assertIsNone(why, s)
            self.assertAlmostEqual(limit, want, places=9)
            self.assertLess(abs(limit / DT - round(limit / DT)), 1e-6)       # on the tick grid
        for s in (10.0, 39.0, 71.0, -1.0):
            self.assertIsNotNone(end(s)[0][1], s)
        self.assertIsNotNone(end(55.3217, a11_shift=0.0)[0][1])               # A11's deadline not moved back
        self.assertIsNotNone(end(55.3217, twin=tiers5 - 55.3217)[0][1])       # the twin's not on the tick grid
        self.assertIsNotNone(end(55.3217, flag=False)[0][1])                  # the recorder's flag != the switch
        self.assertIsNotNone(end(55.3217, task="iceberg")[0][1])              # iceberg: the old rule refuses it


    def test_run20261211_12_fortress_extreme_uses_its_own_column(self):
        """总管 12-11 (RUN20261211-12 fortress smoke): the referee's fortress k = max(class k, the table's fortress calm
        column 5.4, source 'fortress_temporary'); an end at that deadline passes, the same data at the class's own k
        (calm 2.6) fails, and the checker before the fix (no fortress column) refused the referee's 5.4."""
        frozen = 94.6
        ref, why = C.reference("fortress", "blueboat_v2")
        self.assertIsNone(why)
        self.assertEqual(ref["fortress_calm"], 5.4)
        self.assertIsNone(C.reference("scatter", "blueboat_v2")[0]["fortress_calm"])

        def end(task_for_record, component="calm", level=0):
            comps = [] if level == 0 else REF.level_components({component: level})
            cap_s, rec = REF.runtime_deadline_s(task=task_for_record, vessel="blueboat", frozen_deadline_s=frozen,
                                                components=comps, table=TABLE, control_dt_s=DT)
            tiers5 = REF.tick_ceil_s(rec["extreme_time_s"], DT)
            lines = {"extreme_time_s": rec["extreme_time_s"], "k_extreme": rec["k_extreme"],
                     "k_source": rec["k_extreme_source"], "episode_deadline_s": tiers5, "a11_deadline_s": tiers5,
                     "frozen_deadline_s": frozen, "extreme_uncapped": True, "route_length_m": frozen / 2.0}
            x = {"level": level, "component": component,
                 "runtime_cap": dict(rec, components=[] if level == 0 else ["%s_D%d" % (component, level)]),
                 "deadline": {"rule": TIERS5, "twin_deadline_s": tiers5, "a11_lines": lines, "clock_offset_s": 0.0,
                              "route_starts": False}}
            return x, rec, tiers5

        for component, level in (("calm", 0), ("waves", 2), ("actuator", 1), ("current", 2)):
            x, rec, tiers5 = end("fortress", component, level)
            self.assertEqual((rec["k_extreme"], rec["k_extreme_source"]), (5.4, "fortress_temporary"))
            limit, why = C.expected_deadline(x, TIERS5, DT, ref, task="fortress")
            self.assertIsNone(why, (component, level))
            self.assertAlmostEqual(limit, tiers5, places=9)
            old = dict(ref, fortress_calm=None)                                 # the checker before the fix
            self.assertIsNotNone(C.expected_deadline(x, TIERS5, DT, old, task="fortress")[1])
            x26, rec26, _ = end("scatter", component, level)                    # the same data judged at the class k
            self.assertLess(rec26["k_extreme"], 5.4)
            self.assertIsNotNone(C.expected_deadline(x26, TIERS5, DT, ref, task="fortress")[1], (component, level))
        x, _, _ = end("scatter")                                                 # other tasks keep their own k
        self.assertIsNone(C.expected_deadline(x, TIERS5, DT, C.reference("scatter", "blueboat_v2")[0],
                                              task="scatter")[1])

    def e0(self, task, edit):
        """E0 of a training file + park of ``task`` (header task set, then ``edit`` on both headers)."""
        def head(lines):
            lines = copy.deepcopy(lines)
            lines[0]["task"] = task
            edit(lines[0])
            return lines
        with tempfile.TemporaryDirectory() as tmp:
            got = C.check(C.load(write_runs(tmp, [head(good("run-t")), head(good_park())], TIERS5)), task, TREE,
                          TIERS5)
        return dict((name, ok) for name, ok, _ in got)["E0 integrity"]

    def test_run20261211_12_sa_rule_none_only_without_sa_families(self):
        """总管 12-11 (RUN20261211-12): a task that mixes no SA family (fortress, station keeping) runs without the SA
        bridge, so sa_rule is None and no channel is declared: E0 passes; a task WITH families and sa_rule None fails;
        a declared channel with sa_rule None fails; hazard_rule must stay state_anchored_v4."""
        none = {"sa_rule": None, "sa_channels": []}
        for task in ("fortress", "station_keeping"):
            self.assertTrue(self.e0(task, lambda h: h.update(none)), task)
            self.assertTrue(self.e0(task, lambda h: None), task)                     # a bridge with v4 still passes
            self.assertFalse(self.e0(task, lambda h: h.update(sa_rule=None)), task)  # channels declared
            self.assertFalse(self.e0(task, lambda h: h.update(dict(none, hazard_rule="state_anchored_v3"))), task)
            self.assertFalse(self.e0(task, lambda h: h.update(dict(none, hazard_rule=None))), task)
            self.assertFalse(self.e0(task, lambda h: h.update(dict(none, sa_rule="state_anchored_v3"))), task)
        for task in ("scatter", "path_hazard", "moving_basin", "iceberg"):
            self.assertTrue(self.e0(task, lambda h: None), task)
            self.assertFalse(self.e0(task, lambda h: h.update(sa_rule=None)), task)
            self.assertFalse(self.e0(task, lambda h: h.update(none)), task)


# ------------------------------------------------------------------ the recorder on a minimal fake env
class FakeLayer:
    def __init__(self, n, components):
        self.training_mixture = SimpleNamespace(mode="d1_d2", hazard_rule="state_anchored_v4", appearing_wired=True,
                                                digest=lambda: "0" * 64)
        self.cfg = SimpleNamespace(waves=SimpleNamespace(hs_m=0.125))
        self._cfg2 = SimpleNamespace(waves=SimpleNamespace(hs_m=0.25))
        self.components = components                       # {env: (name, level)}
        self._gates = {"waves": [name == "waves" for name, _ in components]}
        self._gates2 = {"waves": [name == "waves" and level == 2 for name, level in components]}

    def training_component(self, i):
        return self.components[i][0]

    def training_component_level(self, i):
        return self.components[i][1]

    def training_mixture_level_counts(self):
        return {}


class Sample(SimpleNamespace):
    pass


def _physx_rows(z0):
    """[x, y, z, qx, qy, qz, qw] rows as PhysX returns them, env 0 at the given height."""
    out = torch.zeros((2, 7))
    out[:, 6] = 1.0
    out[0, 2] = z0
    return out


class PhysxView:
    """Stands in for an Articulation's root_physx_view (physx ArticulationView): ``get_root_transforms`` only."""
    def __init__(self, z0):
        self.z0 = z0

    def get_root_transforms(self):
        return _physx_rows(self.z0)


class RigidBodyView:
    """RUN20261210-01: stands in for a RigidObject's root_physx_view (physx RigidBodyView, the boat on the GPU box):
    ``get_transforms`` only, no ``get_root_transforms``."""
    def __init__(self, z0):
        self.z0 = z0

    def get_transforms(self):
        return _physx_rows(self.z0)


class NeitherView:
    """A root_physx_view with neither transform call: the recorder must raise, not write a silent null."""
    def __init__(self, z0):
        self.z0 = z0


def fake_env(n=2):
    env = SimpleNamespace()
    env._conditions = FakeLayer(n, [("waves", 2), ("dynamic", 2)])
    env.cfg = SimpleNamespace(sim=SimpleNamespace(dt=1 / 120), decimation=2, journal_task=TASK, vehicle="blueboat")
    env._sa_mode, env._sa_channels, env._journal_referee = "live", [("dynamic", 1), ("appearing", 1)], "vnext"
    env._sa_bridge = None
    env.robot = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=torch.zeros((n, 7)),
                                                      root_com_vel_w=torch.zeros((n, 6))))
    env.robot.data.root_link_pose_w[:, 3] = 1.0
    env._journal_elevation = torch.zeros(n)
    env._d7_tick = torch.zeros(n, dtype=torch.long)
    env.journal_runtime_caps = [{"runtime_cap_s": 90.0, "components": ["waves_D2"]},
                                {"runtime_cap_s": 90.0, "components": ["dynamic_D2"]}]
    return env


class RecorderRules(unittest.TestCase):
    def record(self, drive):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / MD.FILE_NAME
            env = fake_env()
            rec = MD.Recorder(env, path)
            rec.spawns[0] = {"z_calm_m": 0.0, "z_written_m": 0.0, "vz_written_mps": 0.0, "eta_point_m": 0.0,
                             "eta_filtered_m": 0.0, "hs_realised_m": 0.25, "n_components": 1}
            rec.reset([0, 1], [0, 0])
            drive(env, rec)
            rec.close()
            return [json.loads(x) for x in path.read_text(encoding="ascii").splitlines()]

    def test_gpt_r5_spawn_line_reads_physx_not_the_written_buffer(self):
        """GPT r5 reproduction on the stub: the articulation data buffer echoes the requested height (as Isaac Lab
        fills it at the write) while the PhysX view reports another one. The spawn line must carry the PhysX
        height, read at the first control step after the physics ticks, and the checker must then fail E1; with
        PhysX at the written height moved on by the written speed, E1 passes."""
        written, calm, vz = 0.107, 0.007, 0.3

        def spawn_line(physx_z, view=PhysxView):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / MD.FILE_NAME
                env = fake_env()
                if view is not None:
                    env.robot.root_physx_view = view(physx_z)
                rec = MD.Recorder(env, path, code_tree_sha256=TREE)
                rec.spawns[0] = {"z_calm_m": calm, "z_written_m": written, "vz_written_mps": vz, "eta_point_m": 0.11,
                                 "eta_filtered_m": 0.1, "hs_realised_m": 0.24, "n_components": 24}
                rec.reset([0, 1], [0, 0])
                env.robot.data.root_link_pose_w[0, 2] = written          # the buffer echoes the request
                self.assertEqual([x for x in self.lines(path) if x["kind"] == "spawn"], [])   # not before a step
                env._d7_tick[:] = 2                                       # the control step's physics ticks
                rec.control(env.robot.data, 0.0)
                rec.close()
                spawn, = [x for x in self.lines(path) if x["kind"] == "spawn"]
                return spawn

        def checked(spawn):
            lines = good()
            lines[1] = dict(spawn, run=lines[0]["run"], env=1)
            with tempfile.TemporaryDirectory() as tmp:
                return {name: ok for name, ok, _ in C.check(C.load([write(tmp, "f.jsonl", lines)]), TASK, TREE,
                                                            TIERS5)}

        lost = spawn_line(calm)                              # PhysX never got the spawn height
        self.assertAlmostEqual(lost["z_physx_m"], calm, places=6)
        self.assertEqual((lost["physx_ticks"], lost["physx_source"]), (2, MD.PHYSX_SOURCE))
        self.assertFalse(checked(lost)["E1 spawn_d2"])
        received = spawn_line(written + vz * 2 / 120 + 0.001)
        self.assertTrue(checked(received)["E1 spawn_d2"])
        no_view = spawn_line(None, view=None)                # no PhysX view: nothing to verify -> fail
        self.assertEqual((no_view["z_physx_m"], no_view["physx_source"]), (None, None))
        self.assertFalse(checked(no_view)["E1 spawn_d2"])
        # RUN20261210-01: the boat is a RigidObject, its view a physx RigidBodyView (get_transforms only)
        lost = spawn_line(calm, view=RigidBodyView)
        self.assertAlmostEqual(lost["z_physx_m"], calm, places=6)
        self.assertEqual((lost["physx_ticks"], lost["physx_source"]), (2, MD.PHYSX_SOURCE_RIGID))
        self.assertFalse(checked(lost)["E1 spawn_d2"])
        received = spawn_line(written + vz * 2 / 120 + 0.001, view=RigidBodyView)
        self.assertEqual(received["physx_source"], "root_physx_view.get_transforms")
        self.assertTrue(checked(received)["E1 spawn_d2"])
        with tempfile.TemporaryDirectory() as tmp:          # a view with neither call: an error, not a null
            env = fake_env()
            env.robot.root_physx_view = NeitherView(written)
            rec = MD.Recorder(env, Path(tmp) / MD.FILE_NAME, code_tree_sha256=TREE)
            rec.spawns[0] = {"z_calm_m": calm, "z_written_m": written, "vz_written_mps": vz, "eta_point_m": 0.11,
                             "eta_filtered_m": 0.1, "hs_realised_m": 0.24, "n_components": 24}
            rec.reset([0, 1], [0, 0])
            env._d7_tick[:] = 2
            try:
                with self.assertRaisesRegex(AttributeError, "NeitherView has neither get_root_transforms nor "
                                                            "get_transforms"):
                    rec.control(env.robot.data, 0.0)
            finally:
                rec.close()
        self.assertFalse(checked(dict(received, physx_source="root_physx_view.get_link_transforms"))["E1 spawn_d2"])
        self.assertEqual((C.PHYSX_SOURCES, MD.PHYSX_SOURCES),
                         (("root_physx_view.get_root_transforms", "root_physx_view.get_transforms"),) * 2)

    def lines(self, path):
        return [json.loads(x) for x in Path(path).read_text(encoding="ascii").splitlines()]

    def test_window_includes_the_last_steps_termination(self):
        """GPT r3 item 4: the 20-step window closed before the 20th step's dones were known (r2)."""
        def capsize_on_last_step(env, rec):
            for _ in range(20):
                rec.control(env.robot.data, 0.0)
            rec.done(0, "capsize")
        health = [x for x in self.record(capsize_on_last_step) if x["kind"] == "health"]
        self.assertEqual([(h["steps"], h["termination_in_window"]) for h in health], [(20, "capsize")])

        def survives(env, rec):
            for _ in range(25):
                rec.control(env.robot.data, 0.0)
        health = [x for x in self.record(survives) if x["kind"] == "health"]
        self.assertEqual([(h["steps"], h["termination_in_window"]) for h in health], [(20, None)])

        def nan_pose(env, rec):
            rec.control(env.robot.data, 0.0)
            env.robot.data.root_link_pose_w[0, 2] = float("nan")
            for _ in range(19):
                rec.control(env.robot.data, 0.0)
            rec.done(0, "non_finite_state")
        health = [x for x in self.record(nan_pose) if x["kind"] == "health"]
        self.assertEqual([(h["finite"], h["termination_in_window"]) for h in health], [(False, "non_finite_state")])

    def test_publication_counts_are_keyed_by_episode(self):
        """GPT r3 item 3: r2 keyed publication counts by id(row) (a reusable object id); one SA row OBJECT reused
        across two episodes of env 1 must not carry episode 0's counts into episode 1."""
        def drive(env, rec):
            ch = {"family": "dynamic", "dose": 2, "na": None, "released": True, "horizon_s": 3.0, "min_gap_m": 2.0,
                  "swept_intervals": 2,
                  "release": {"tick": 2, "placement": {"ttc_nominal_s": 3.0, "residual_s": 0.0},
                              "release_mode": "trigger", "time_s": 0.1}}
            row = {"env": 1, "class": "head_on", "channels": [ch]}
            core = SimpleNamespace(ttc_tier_s=lambda p, d, c: 3.0, TTC_RATIOS=[None, 4.0, 3.0])
            rec.core = core
            env._sa_bridge = SimpleNamespace(rows={1: row}, p=None)
            for tick, x in ((2, 0.0), (4, 1.0), (6, 2.0)):
                env._d7_tick[1] = tick
                rec.sa_samples({"dynamic": {1: (Sample(x=x, y=0.0, physical=True, visible=True),)}, "appearing": {}})
            rec.done(1, "collision")
            rec.reset([1], [1])                               # SAME row object, next episode, not released
            ch["released"], ch["swept_intervals"] = False, 0
            rec.done(1, "timeout")
        lines = self.record(drive)
        ends = [x for x in lines if x["kind"] == "episode" and x["env"] == 1]
        self.assertEqual([(e["episode"], e["sa_channels"][0]["published_ticks"],
                           e["sa_channels"][0]["published_after_release_ticks"], e["sa_channels"][0]["travel_m"],
                           e["sa_channels"][0]["swept_intervals"])
                          for e in ends], [(0, 3, 2, 2.0, 2), (1, 0, 0, None, 0)])
        releases = [x for x in lines if x["kind"] == "release"]
        self.assertEqual([(r["episode"], r["release_tick"], r["published_at_release"]) for r in releases],
                         [(0, 2, True)])
        self.assertEqual({x["run"] for x in lines}, {lines[0]["run"]})

    def test_run20261210_02_episode_carries_the_line_rule_flag(self):
        """RUN20261210-02: the episode line carries the path oracle's line_short of that row (read before the reset);
        None when the referee has no line rule (no oracle, or oracle.line None: the rule off)."""
        def drive(oracle):
            def run(env, rec):
                if oracle is not None:
                    env._journal_oracle = oracle
                rec.done(0, "timeout")
                rec.done(1, "success")
            return [(x["env"], x["line_short"]) for x in self.record(run) if x["kind"] == "episode"]

        on = SimpleNamespace(line=object(), line_short=torch.tensor([True, False]))
        self.assertEqual(drive(on), [(0, True), (1, False)])
        self.assertEqual(drive(SimpleNamespace(line=None, line_short=torch.tensor([True, True]))),
                         [(0, None), (1, None)])
        self.assertEqual(drive(None), [(0, None), (1, None)])

    def test_run20261210_02_finding_a_header_and_deadline_come_from_the_env(self):
        """RUN20261210-02 finding A: the header carries the env's A11 state and each episode the deadline that ended
        it: the twin's own deadline row and the A11 lines of that row (read before the reset); without A11 the rule
        is runtime_cap and the lines are null."""
        def run(a11, twin):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / MD.FILE_NAME
                env = fake_env()
                if a11 is not None:
                    env._a11 = a11
                if twin is not None:
                    env._journal_oracle = SimpleNamespace(line=None, deadline=twin)
                rec = MD.Recorder(env, path, code_tree_sha256=TREE)
                rec.reset([0, 1], [0, 0])
                rec.done(1, "timeout")
                rec.close()
                lines = self.lines(path)
                inputs.append(lines[0]["referee_inputs"])
                return lines[0]["a11"], [x["deadline"] for x in lines if x["kind"] == "episode"]

        inputs = []
        head, ends = run(None, None)
        self.assertEqual((head, ends), (None, [{"twin_deadline_s": None, "rule": "runtime_cap", "a11_lines": None,
                                                 "clock_offset_s": None, "route_starts": None}]))
        # GPT r8 item 1: the fake env has no referee module and no loaded table: every referee input null
        self.assertEqual(inputs[-1], {"kext_table_sha256": None, "a11_kext_table_sha256": None, "u_top_mps": None,
                                      "dwell_s": None, "runtime_margin": None})
        a11 = SimpleNamespace(tiers5=True, uncapped=True, has_lines=True, control_dt=DT,
                              switches={"rw_terminal": "tiers5", "obs_clock": "on", "rw_terminal_dangerous": 60.0},
                              deadline=torch.tensor([1.0, 58.1], dtype=torch.float64),
                              lines=[None, {"extreme_time_s": 58.08, "k_extreme": 2.6, "k_source": "dynamic_D2",
                                            "episode_deadline_s": 58.1, "frozen_deadline_s": 134.05,
                                            "extreme_uncapped": True, "route_length_m": 67.0, "k_standard": 1.5}],
                              table={"_sha256": "a" * 64})
        head, ends = run(a11, torch.tensor([90.0, 58.1], dtype=torch.float64))
        self.assertEqual(head, {"tiers5": True, "uncapped": True, "has_lines": True, "control_dt_s": DT,
                                "switches": {"obs_clock": "on", "rw_terminal": "tiers5",
                                             "rw_terminal_dangerous": 60.0}})
        self.assertEqual(ends, [{"twin_deadline_s": 58.1, "rule": "a11_tiers5",
                                 "a11_lines": {"extreme_time_s": 58.08, "k_extreme": 2.6, "k_source": "dynamic_D2",
                                               "episode_deadline_s": 58.1, "frozen_deadline_s": 134.05,
                                               "extreme_uncapped": True, "route_length_m": 67.0,
                                               "a11_deadline_s": 58.1},
                                 "clock_offset_s": 0.0, "route_starts": False}])
        # iceberg mix_d2 (schema /7): A11 route_starts on, the row started 10 s along the route
        routed = SimpleNamespace(**vars(a11))
        routed.route_starts_on = True
        routed.clock_offset = torch.tensor([0.0, 10.0], dtype=torch.float64)
        head, ends = run(routed, torch.tensor([90.0, 48.1], dtype=torch.float64))
        self.assertEqual((ends[0]["twin_deadline_s"], ends[0]["clock_offset_s"], ends[0]["route_starts"]),
                         (48.1, 10.0, True))
        self.assertEqual(ends[0]["a11_lines"]["a11_deadline_s"], 58.1)            # A11's own deadline stays unshifted
        self.assertEqual(inputs[-1]["a11_kext_table_sha256"], "a" * 64)           # A11's loaded table
        self.assertTrue(C._a11_header_ok(head, TIERS5) and not C._a11_header_ok(head, "runtime_cap"))
        self.assertTrue(C._a11_header_ok(None, "runtime_cap") and not C._a11_header_ok(None, TIERS5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
