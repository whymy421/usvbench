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
from unittest import mock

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
                                         "extreme_uncapped": True,      # L = (frozen - dwell) / 2 (docking: 5 s)
                                         "route_length_m": (frozen_s - REF.DWELL_S.get(REF.task_key(TASK), 0.0)) / 2.0}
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
    base = 30 if driver == "park" else 40                   # a seek file's episodes are other rows than park's
    ends = [timeout_end(base + k, comp, k, 120.0 + 2 * k, rule=rule)
            for k, comp in ((0, "calm"), (1, "wind"), (2, "current")) if k in levels]
    return [head] + [dict(x, run=run) for x in ends + [{"kind": "end", "probe": probe_summary(driver, task)}]]


def seek_stub(run="run-seek", rule=TIERS5, task=TASK, like=None):
    """A seek probe file with no episode (header + end line with the seek per-boat summary); its header = the park
    file ``like``'s (driver seek, own run id) when given, else good_park's."""
    if like is None:
        lines = good_park(run, rule=rule, task=task, levels=(), driver="seek")
        return [lines[0], lines[-1]]
    head = copy.deepcopy(like[0])
    head.update(run=run, meta=dict(head["meta"], probe=dict(head["meta"]["probe"], driver="seek")))
    return [head, {"kind": "end", "run": run, "probe": probe_summary("seek", head.get("task", task))}]


def probe_summary(driver, task=TASK, n=4, edit=None):
    """The end line's probe summary as mix_d2_evidence.probe writes it (RUN20261211-04, schema /8): park boats barely
    move (calm 0.2 m, wind / current drift 2 m), seek boats drive 25 m and close on their first seek point (and, on
    docking, end nearer the berth centre)."""
    boats = []
    for i in range(n):
        level = (0, 1, 2, 0)[i % 4]
        if driver == "park":
            seg = {"steps": 300, "displacement_max_m": 0.2 if level == 0 else 2.0, "d_target_start_m": 30.0,
                   "d_target_min_m": 29.5, "d_target_end_m": 30.0}
        else:
            seg = {"steps": 300, "displacement_max_m": 25.0, "d_target_start_m": 30.0, "d_target_min_m": 3.0,
                   "d_target_end_m": 6.0}
        docking = task == "docking"
        seg.update(component="calm" if level == 0 else "current", level=level,
                   d_berth_start_m=(35.0 if docking else None),
                   d_berth_end_m=((4.0 if driver == "seek" else 35.5) if docking else None))
        boats.append({"segments": 2, "segments_ended_at_first_step": 0, "longest": seg})
    out = {"driver": driver, "steps": 600, "num_envs": n,
           "seek_target": None if driver == "park" else ("docking_berth" if task == "docking" else "sa_route"),
           "seek_skipped_boat_steps": 0, "boats": boats}
    if edit is not None:
        edit(out)
    return out


def good_fix(lines, rule=TIERS5):
    """The ppo_fix.json of a training run as train_journal_ppo.py writes it (fix['a11_vnext'] = ppo_vnext_a11
    Installed.summary): under tiers5 every TIMEOUT end of the evidence moved to terminated by StepHold and seen by the
    terminal guard; without A11 no a11_vnext."""
    # RUN20261211-01: a curriculum validation pause steps the env outside StepHold / the guard: its episodes
    # ('validation': true) are in no PPO-side count
    n = sum(x.get("kind") == "episode" and x.get("termination") == "timeout" and x.get("validation") is not True
            for x in lines)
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
            # RUN20261211-04: E7 needs a park AND a seek probe file (each with its per-boat end-line summary)
            files = files + (good_park(rule=rule, task=task),)
        if not any(C._probe_driver(f[0]) == "seek" for f in files):
            # RUN20261211-04: E7 needs a seek probe file too; this one has no episode line (header + end line with
            # its per-boat summary), so it adds nothing to E3's probe classes
            parks = [f for f in files if C._probe_driver(f[0]) == "park"]
            files = files + (seek_stub(rule=rule, task=task, like=parks[0] if parks else None),)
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
                                           "E4 release_appearing", "E4 release_dynamic", "E7 probes_differ"])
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
        self.assertEqual(C.reference("harbor_mission", "blueboat_v2")[0], None)    # no pinned dwell for it
        # (station_keeping was the example on the docking line; the new-task line pinned its 80 s)
        # (docking was the example until RUN20261211-01 pinned its 5 s hold: test_docking_option_a_...)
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
                paths = write_runs(tmp, [lines, good_park(rule=rule, task=task), seek_stub(rule=rule, task=task)], rule)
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
        """a11_station_keeping.reset_rows (作者 12-10 item 27): an in-circle start already holding S s (S = 0, or 20 +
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

    def test_station_keeping_hold_window_exit(self):
        """失败以后改了检查 (RUN20261211-13 <RENTED> smoke 1, 大脑 12-12 (a)): a11_station_keeping.settle_codes ends a row
        that leaves the circle from first entry + 20 s on with code 3 ('timeout') before its deadline. E3 allows such an
        end only with code 3, a tick outside, and end >= first entry + 20 s (in-circle start: first entry = -offset;
        outside start: fallback elapsed >= 20 s); a code-3 end < 20 s after the first entry still fails."""
        self.assertEqual(C.SK_GRACE_S, 20.0)

        def row(e, start_inside, offset=0.0, inside=None, termination="timeout"):
            inside = max(0.0, e - 1.0) if inside is None else inside
            return {"termination": termination, "elapsed_s": e, "deadline": {"clock_offset_s": offset},
                    "sk_dwell": {"start_inside": start_inside, "observed_s": e, "inside_s": inside}}

        limit = 90.0
        self.assertEqual(C.sk_window_exit(row(1.0, True, 65.388), limit, DT), ("first_entry", None))  # since 66.4
        self.assertEqual(C.sk_window_exit(row(20.0, True), limit, DT), ("first_entry", None))
        self.assertEqual(C.sk_window_exit(row(35.0, False, inside=3.0), limit, DT), ("fallback_elapsed", None))
        # the counter-example: code 3 ending < 20 s after the first entry (in-circle start, offset 0, 12 s)
        self.assertIsNotNone(C.sk_window_exit(row(12.0, True), limit, DT)[1])
        self.assertIsNotNone(C.sk_window_exit(row(1.0, True, 15.0), limit, DT)[1])          # since 16 s
        self.assertIsNotNone(C.sk_window_exit(row(19.0, False), limit, DT)[1])              # outside start, no window
        self.assertIsNotNone(C.sk_window_exit(row(30.0, True, inside=30.0), limit, DT)[1])  # never left the circle
        self.assertIsNotNone(C.sk_window_exit(row(30.0, False, 45.0), limit, DT)[1])        # offset on an outside start
        self.assertIsNotNone(C.sk_window_exit(row(30.0, True, termination="success"), limit, DT)[1])
        self.assertIsNotNone(C.sk_window_exit(row(95.0, True), limit, DT)[1])               # after its deadline
        self.assertIsNotNone(C.sk_window_exit(row(30.0, None), limit, DT)[1])               # no start flag
        bad = row(30.0, True)
        bad["sk_dwell"]["observed_s"] = 25.0
        self.assertIsNotNone(C.sk_window_exit(bad, limit, DT)[1])                           # recorder clock != elapsed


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

    def test_docking_option_a_no_hazard_and_five_suites_at_d1_d2(self):
        """RUN20261211-01 (docking mix_d2, option A): docking has the 5 s hold as its dwell (= the referee's), trains
        without dynamic / appearing (E4 no_hazard) and must show each of the five resident suites at D1 and D2 in the
        training file (E5 suites_d1_d2). Without the docking rows a ``--task docking`` smoke failed E3 (no pinned
        referee inputs) and E4 ('no SA hazard family'), and nothing asked for the suites."""
        self.assertEqual(C.DWELL_S["docking"], 5.0)
        self.assertEqual(C.DWELL_S["docking"], REF.DWELL_S.get(REF.task_key("docking"), 0.0))
        self.assertIsNotNone(C.reference("docking", "blueboat_v2")[0])
        comps = {"waves": "waves", "wind": "wind", "current": "current", "actuator": "actuator.cap",
                 "perception": "perception.noise"}

        def dock(run="run-d", meta=TRAIN_META, rule=TIERS5, drop=None, extra=None):
            head = dict(good(run, rule=rule, meta=meta)[0], task="docking", sa_channels=[])
            head["referee_inputs"] = dict(head["referee_inputs"], dwell_s=5.0)
            lines = [head] + good(run, rule=rule)[1:3]                 # the D2 spawn and the D2 health window
            starts = {"calm@D0": 40}
            env = 10
            for suite, comp in comps.items():
                for level in (1, 2):
                    if (suite, level) == drop:
                        continue
                    starts["%s@D%d" % (comp, level)] = 7
                    lines.append({"kind": "episode", "env": env, "episode": 0, "component": comp, "level": level,
                                  "termination": "collision", "elapsed_s": 12.0, "sa_channels": [],
                                  "runtime_cap": {"runtime_cap_s": 90.0, "frozen_deadline_s": 90.0,
                                                  "components": [comp + "_D%d" % level]}})
                    env += 1
            lines.append(timeout_end(2, "wind", 2, rule=rule))
            starts.update(extra or {})
            lines.append({"kind": "end", "delivery": None, "assigned_episode_starts_by_level": starts})
            return [dict(x, run=run) for x in lines]

        def park(rule=TIERS5):
            p = good_park(rule=rule, task="docking")
            p[0] = dict(p[0], sa_channels=[], referee_inputs=dict(p[0]["referee_inputs"], dwell_s=5.0))
            return p

        with mock.patch.object(sys.modules[__name__], "TASK", "docking"):
            for rule in sorted(C.DEADLINE_RULES):
                got = self.results(dock(rule=rule), park(rule), rule=rule, task="docking", park=False, details=True)
                self.assertEqual(sorted(got), ["E0 integrity", "E1 spawn_d2", "E2 health_d2", "E3 timeout_d2",
                                               "E4 no_hazard", "E5 suites_d1_d2", "E6 dwell", "E7 probes_differ"])
                self.assertTrue(all(ok for ok, _ in got.values()), (rule, got))
            # every suite at each level is needed (assigned)
            for suite in comps:
                for level in (1, 2):
                    got = self.results(dock(drop=(suite, level)), park(), task="docking", park=False)
                    self.assertFalse(got["E5 suites_d1_d2"], (suite, level))
                    self.assertTrue(all(ok for n, ok in got.items() if n != "E5 suites_d1_d2"), got)
            # GPT review r2 item 4: assigned but not finished passes (run_2: no training episode finished in 576
            # steps); even with NO finished D1 / D2 episode at all (only the calm validation ends) E5 passes
            lines = dock()
            lines = [x for x in lines if not (x.get("kind") == "episode" and x.get("component") == "wind"
                                              and x.get("level") == 1)]
            self.assertTrue(self.results(lines, park(), task="docking", park=False)["E5 suites_d1_d2"])
            lines = [x for x in dock() if not (x.get("kind") == "episode" and x.get("level") in (1, 2)
                                               and x.get("termination") != "timeout")]
            self.assertTrue(self.results(lines, park(), task="docking", park=False)["E5 suites_d1_d2"])
            # GPT review r2 item 3: a hazard component on any line kind fails E4, e.g. a probe file cut off after a
            # dynamic episode started (its spawn line only: no episode, no end line), in the training or a probe file
            for where in ("train", "park"):
                lines, pk = dock(), park()
                spawn = dict([x for x in lines if x.get("kind") == "spawn"][0], component="dynamic", episode=77)
                if where == "train":
                    lines.insert(1, spawn)
                else:
                    pk.append(dict(spawn, run=pk[0]["run"]))
                got = self.results(lines, pk, task="docking", park=False)
                self.assertFalse(got["E4 no_hazard"], where)
            lines = dock()
            lines.insert(1, dict([x for x in lines if x.get("kind") == "spawn"][0], component="appearing.x",
                                 episode=78))
            self.assertFalse(self.results(lines, park(), task="docking", park=False)["E4 no_hazard"])
            # GPT review r2 item 1: a success shorter than the 5 s hold fails E6 (in any file); one at >= 5 s passes;
            # a success without a finite time fails
            for elapsed, want in ((1.0, False), (4.9, False), (5.0, True), (37.5, True), (None, False)):
                lines = dock()
                lines.insert(-1, {"kind": "episode", "env": 60, "episode": 3, "component": "calm", "level": 0,
                                  "termination": "success", "elapsed_s": elapsed, "sa_channels": [], "run": "run-d",
                                  "runtime_cap": {"runtime_cap_s": 90.0, "frozen_deadline_s": 90.0, "components": []}})
                got = self.results(lines, park(), task="docking", park=False)
                self.assertEqual(got["E6 dwell"], want, elapsed)
            pk = park()
            pk.append({"kind": "episode", "env": 61, "episode": 9, "component": "wind", "level": 1,
                       "termination": "success", "elapsed_s": 2.0, "sa_channels": [], "run": pk[0]["run"],
                       "runtime_cap": {"runtime_cap_s": 90.0, "frozen_deadline_s": 90.0, "components": ["wind_D1"]}})
            self.assertFalse(self.results(dock(), pk, task="docking", park=False)["E6 dwell"])
            # no E6 on a task without a hold
            self.assertEqual(C.DWELL_S["iceberg"], 0.0)
            # RUN20261211-01 (run_2): calm validation episodes in the training file. Flagged, they stay out of E3's
            # PPO-side tally (StepHold moved = guard rows = training TIMEOUT ends) and E3 passes; the same file without
            # the flag (the 7fed3cf recorder) fails E3 on a good smoke, the mismatch run_2 would have hit
            val = [{"kind": "episode", "env": 40 + k, "episode": 5, "component": "calm", "level": 0,
                    "termination": "timeout" if k % 3 else "collision", "elapsed_s": 21.6, "sa_channels": [],
                    "run": "run-d", "validation": True,
                    "runtime_cap": {"runtime_cap_s": 90.0, "frozen_deadline_s": 90.0, "components": []}}
                   for k in range(9)]
            flagged = dock()
            flagged[-1:-1] = val
            got = self.results(flagged, park(), task="docking", park=False, details=True)
            self.assertTrue(got["E3 timeout_d2"][0], got["E3 timeout_d2"])
            self.assertIn("'validation_episodes_not_counted': 9", got["E3 timeout_d2"][1])
            self.assertTrue(all(ok for ok, _ in got.values()), got)
            fix = good_fix(flagged)                                      # what StepHold / the guard really counted
            unflagged = [dict(x, validation=False) if x.get("validation") else x for x in flagged]
            got = self.results(unflagged, park(), task="docking", park=False, fixes={0: fix})
            self.assertFalse(got["E3 timeout_d2"])
            # a validation episode in a probe file fails E3
            pk = park()
            pk.append(dict(val[0], run=pk[0]["run"], env=63))
            self.assertFalse(self.results(dock(), pk, task="docking", park=False)["E3 timeout_d2"])
            lines = dock()
            lines[-1]["assigned_episode_starts_by_level"]["calm@D0"] = 0
            self.assertFalse(self.results(lines, park(), task="docking", park=False)["E5 suites_d1_d2"])
            # a hazard family anywhere fails: an assigned start, a declared channel, a release, a hazard episode
            got = self.results(dock(extra={"dynamic@D1": 3}), park(), task="docking", park=False)
            self.assertFalse(got["E4 no_hazard"])
            self.assertFalse(got["E5 suites_d1_d2"])                     # dynamic is outside the five suites too
            lines = dock()
            lines[0]["sa_channels"] = [["dynamic", 1]]
            got = self.results(lines, park(), task="docking", park=False)
            self.assertFalse(got["E0 integrity"])
            self.assertFalse(got["E4 no_hazard"])
            self.assertNotIn("E4 release_dynamic", got)
            lines = dock()
            lines[-1:-1] = [x for x in good("run-d") if x.get("kind") == "release"][:1]
            self.assertFalse(self.results(lines, park(), task="docking", park=False)["E4 no_hazard"])
            lines = dock()
            lines.insert(-1, dict(timeout_end(40, "appearing", 2), run="run-d"))
            self.assertFalse(self.results(lines, park(), task="docking", park=False)["E4 no_hazard"])
            # no training file: E5 fails (park / seek alone never count)
            got = self.results(dock(meta=PARK_META), park(), task="docking", park=False)
            self.assertFalse(got["E5 suites_d1_d2"])
            # other tasks are unchanged: no E5, E4 per family
            self.assertNotIn("iceberg", C.SUITES_D1_D2)
            self.assertNotIn("iceberg", C.NO_HAZARD_TASKS)


# ------------------------------------------------------------------ RUN20261211-04: the REAL 4090 docking smoke run_1
RUN1 = json.loads((Path(__file__).resolve().parent / "testdata" / "mix_d2_docking_4090_run1.json")
                  .read_text(encoding="ascii"))
RUN1_TREE = "57f7522fa7e0f221ca186c14f49ea5e4542c707303c082835bd73de471296dbb"


def run1_files(edit=None):
    """The three real run_1 files (header + real timeout / validation / end lines, verbatim), as C.load returns them;
    ``edit(name, lines)`` changes a deep copy."""
    out = []
    for name in ("docking_train", "docking_park", "docking_seek"):
        lines = copy.deepcopy(RUN1["files"][name]["lines"])
        if edit is not None:
            edit(name, lines)
        out.append(("run1/%s/%s" % (name, C.FILE_NAME), lines))
    return out


class Run1DockingSample(unittest.TestCase):
    """RUN20261211-04: the 4090 docking smoke run_1 failed E0 (header sa_rule None: docking has no SA bridge) and E3
    (twin_deadline_s null: the docking twin's deadline row is deadline_s, the recorder read deadline). The samples
    are the real header and episode lines of that run."""

    def e0(self, files, task="docking"):
        got = {name: (ok, detail) for name, ok, detail in C.check(files, task, RUN1_TREE, TIERS5)}
        return got["E0 integrity"]

    def problems(self, lines, task="docking", no_hazard_ok=True):
        return C._integrity("f.jsonl", lines, task, C.REQUIRED_FAMILIES.get(task, ()), {}, RUN1_TREE, no_hazard_ok)

    def test_real_headers_are_as_reported(self):
        for name, f in RUN1["files"].items():
            head = f["lines"][0]
            self.assertEqual((head["task"], head["sa_rule"], head["hazard_rule"], head["sa_channels"],
                              head["appearing_wired"], head["code_tree_sha256"]),
                             ("docking", None, "state_anchored_v4", [], False, RUN1_TREE), name)

    def test_e0_docking_rule_passes_the_real_run1_files(self):
        ok, detail = self.e0(run1_files())
        self.assertTrue(ok, detail)

    def test_e0_each_of_the_four_conditions_broken_fails(self):
        sa = lambda p: [x for x in p if x.startswith("SA rule")]                        # noqa: E731
        head = RUN1["files"]["docking_train"]["lines"]
        self.assertEqual(sa(self.problems(copy.deepcopy(head))), [])
        # 1) task: the same header on another task (relabelled so mode / task match) -> the old rule, fails
        for task in ("iceberg", "path_following", "forced_crossing"):
            lines = copy.deepcopy(head)
            lines[0]["task"] = task
            self.assertTrue(sa(self.problems(lines, task=task)), task)
        # the error names the failing condition(s) (reviewer extra 2)
        def only(problems, named):
            got = sa(problems)
            self.assertEqual(len(got), 1, problems)
            reasons = got[0].partition("docking exemption fails (")[2]
            self.assertTrue(reasons, got[0])
            for cond in ("sa_channels", "appearing_wired", "E4 no_hazard"):
                (self.assertIn if cond == named else self.assertNotIn)(cond, reasons, got[0])
        # 2) sa_channels not [] (declared, or absent / None)
        for value in ([["dynamic", 1]], [["appearing", 1]], None, "missing"):
            lines = copy.deepcopy(head)
            lines[0]["sa_channels"] = value
            if value is None:
                del lines[0]["sa_channels"]
            only(self.problems(lines), "sa_channels")
        # 3) appearing_wired not False (True, absent, None, a truthy non-bool)
        for value in (True, None, 0, "false"):
            lines = copy.deepcopy(head)
            lines[0]["appearing_wired"] = value
            only(self.problems(lines), "appearing_wired")
        lines = copy.deepcopy(head)
        del lines[0]["appearing_wired"]
        only(self.problems(lines), "appearing_wired")
        # 4) E4 no_hazard not passed: given False / None, and end to end with a hazard line in a real file
        for value in (False, None):
            only(self.problems(copy.deepcopy(head), no_hazard_ok=value), "E4 no_hazard")
        # two at once: both named
        lines = copy.deepcopy(head)
        lines[0]["appearing_wired"] = True
        got = sa(self.problems(lines, no_hazard_ok=False))
        self.assertTrue(len(got) == 1 and "appearing_wired True" in got[0] and "E4 no_hazard" in got[0], got)

        def hazard(name, lines):
            if name == "docking_park":
                lines.insert(1, dict(lines[1], component="dynamic", level=2))
        ok, detail = self.e0(run1_files(hazard))
        self.assertFalse(ok)
        self.assertIn("SA rule None", detail)
        self.assertIn("E4 no_hazard did not pass", detail)
        # the exemption never covers the hazard rule
        lines = copy.deepcopy(head)
        lines[0]["hazard_rule"] = "state_anchored_v3"
        self.assertTrue(sa(self.problems(lines)))
        # a docking header WITH the SA rule still passes (the old rule)
        lines = copy.deepcopy(head)
        lines[0]["sa_rule"] = "state_anchored_v4"
        self.assertEqual(sa(self.problems(lines)), [])

    def test_schema_8_written_and_7_still_accepted(self):
        self.assertEqual((MD.SCHEMA, C.SCHEMA), ("usvbench.mix_d2_evidence/8",) * 2)
        self.assertEqual(C.SCHEMAS_ACCEPTED, ("usvbench.mix_d2_evidence/8", "usvbench.mix_d2_evidence/7"))
        self.assertEqual(RUN1["files"]["docking_train"]["lines"][0]["schema"], "usvbench.mix_d2_evidence/7")
        for schema, bad in (("usvbench.mix_d2_evidence/8", False), ("usvbench.mix_d2_evidence/7", False),
                            ("usvbench.mix_d2_evidence/6", True), ("usvbench.mix_d2_evidence/9", True), (None, True)):
            lines = copy.deepcopy(RUN1["files"]["docking_train"]["lines"])
            lines[0]["schema"] = schema
            self.assertEqual(any(p.startswith("schema") for p in self.problems(lines)), bad, schema)

    def test_e0_other_tasks_unchanged(self):
        for value in (None, "state_anchored_v3"):
            lines = copy.deepcopy(good())
            lines[0]["sa_rule"] = value
            with tempfile.TemporaryDirectory() as tmp:
                got = {n: ok for n, ok, _ in C.check(C.load([write(tmp, "f.jsonl", lines)]), TASK, TREE, TIERS5)}
            self.assertFalse(got["E0 integrity"], value)

    def e3(self, x, head):
        ref, why = C.reference("docking", head["vessel"])
        self.assertIsNone(why)
        return C.expected_deadline(x, TIERS5, head["control_dt_s"], ref, route_starts=C._route_starts(head))

    def test_e3_real_lines_fail_null_and_missing_pass_with_the_deadline_value(self):
        n = 0
        for name, f in RUN1["files"].items():
            head = f["lines"][0]
            for x in [y for y in f["lines"] if y.get("kind") == "episode" and y.get("termination") == "timeout"
                      and y.get("validation") is False]:
                n += 1
                self.assertIsNone(x["deadline"]["twin_deadline_s"])            # what the old recorder wrote
                limit, why = self.e3(x, head)
                self.assertIsNone(limit)
                self.assertIn("the referee twin ran deadline None", why)
                missing = copy.deepcopy(x)
                missing["deadline"]["twin_deadline_s"] = "missing"
                limit, why = self.e3(missing, head)
                self.assertIsNone(limit)
                self.assertIn("'missing'", why)
                # the value the docking twin held (deadline_s = A11's applied deadline): passes, = the episode's end
                filled = copy.deepcopy(x)
                filled["deadline"]["twin_deadline_s"] = x["deadline"]["a11_lines"]["a11_deadline_s"]
                limit, why = self.e3(filled, head)
                self.assertIsNone(why, (name, why))
                self.assertAlmostEqual(limit, x["elapsed_s"], places=9)
                off = copy.deepcopy(filled)
                off["deadline"]["twin_deadline_s"] += DT
                self.assertIsNone(self.e3(off, head)[0])
        self.assertEqual(n, 9)

    def test_recorder_reads_deadline_then_deadline_s_else_missing(self):
        def ends(oracle):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / MD.FILE_NAME
                env = fake_env()
                if oracle is not None:
                    env._jd_oracle = oracle
                rec = MD.Recorder(env, path, code_tree_sha256=TREE)
                rec.reset([0, 1], [0, 0])
                rec.done(1, "timeout")
                rec.close()
                return [json.loads(x)["deadline"]["twin_deadline_s"] for x in path.read_text(encoding="ascii")
                        .splitlines() if json.loads(x)["kind"] == "episode"]

        f64 = dict(dtype=torch.float64)
        # the docking twin: journal_contract_torch.DockingEpisodeBatch keeps deadline_s only
        self.assertEqual(ends(SimpleNamespace(deadline_s=torch.tensor([30.0, 21.5833], **f64))), [21.5833])
        # deadline present: read first (the other families), deadline_s ignored
        self.assertEqual(ends(SimpleNamespace(deadline=torch.tensor([1.0, 58.1], **f64),
                                              deadline_s=torch.tensor([1.0, 99.0], **f64))), [58.1])
        # reviewer extra 3: a REAL DockingEpisodeBatch (tasks/docking/journal_contract_torch.py, loaded from its file,
        # not modified), reset(deadline_s=...) on CPU, as docking_env.py does with the A11 deadline
        spec = importlib.util.spec_from_file_location(
            "jct_docking_for_test", Path(__file__).resolve().parents[1] / "tasks" / "docking" / "journal_contract_torch.py")
        jct = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(jct)
        batch = jct.DockingEpisodeBatch(2, "cpu", [(-0.5, -0.3), (0.5, -0.3), (0.5, 0.3), (-0.5, 0.3)])
        self.assertFalse(hasattr(batch, "deadline"))
        batch.reset([0, 1], [(0.0, 0.0), (1.0, 1.0)],
                    berth={"center_x": 10.0, "center_y": 0.0, "heading_rad": 0.0, "opening_x_m": -2.0,
                           "back_x_m": 2.0, "half_width_m": 1.0},
                    deadline_s=[30.0, 21.583333333333332], hold_s=5.0, position_tolerance_m=1.0,
                    heading_tolerance_rad=0.3, speed_tolerance_mps=0.5, capsize_angle_rad=1.0, min_heave_m=-1.0,
                    max_heave_m=1.0)
        self.assertEqual(ends(batch), [21.583333333333332])
        # neither, or no twin: the explicit marker, never null
        self.assertEqual(ends(SimpleNamespace(pos_tol=1.0)), ["missing"])
        self.assertEqual(ends(None), ["missing"])
        self.assertEqual(MD.TWIN_DEADLINE_MISSING, "missing")


def docking_batch(n=2, berth=None, reset=True):
    """A REAL tasks/docking/journal_contract_torch.DockingEpisodeBatch (loaded from its file, not modified) on CPU,
    reset as docking_env.py does (env-local start, berth, deadline_s)."""
    spec = importlib.util.spec_from_file_location(
        "jct_docking_for_test", Path(__file__).resolve().parents[1] / "tasks" / "docking" / "journal_contract_torch.py")
    jct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jct)
    batch = jct.DockingEpisodeBatch(n, "cpu", [(-0.5, -0.3), (0.5, -0.3), (0.5, 0.3), (-0.5, 0.3)])
    if reset:
        b = berth or {"center_x": 10.0, "center_y": 0.0, "heading_rad": 0.0, "opening_x_m": -2.0, "back_x_m": 2.0,
                      "half_width_m": 1.0}
        batch.reset(list(range(n)), [(0.0, 0.0)] * n, berth=b, deadline_s=[30.0] * n, hold_s=5.0,
                    position_tolerance_m=1.0, heading_tolerance_rad=0.3, speed_tolerance_mps=0.5,
                    capsize_angle_rad=1.0, min_heave_m=-1.0, max_heave_m=1.0)
    return batch


def seek_env(n=2, oracle="batch", bridge=None, origins=None):
    env = fake_env(n)
    env._sa_bridge = bridge
    env.num_envs = n
    env.scene = SimpleNamespace(env_origins=torch.zeros((n, 3)) if origins is None else torch.tensor(origins))
    if oracle == "batch":
        env._jd_oracle = docking_batch(n)
    elif oracle is not None:
        env._jd_oracle = oracle
    env.episode_length_buf = torch.zeros(n, dtype=torch.long)
    return env


def stepping(env, log=None):
    """A fake gym env for probe(): each step advances episode_length_buf (no episode ends)."""
    def step(actions):
        env.episode_length_buf += 1
        if log is not None:
            log.append(actions)
    return SimpleNamespace(reset=lambda: None, step=step)


def set_pose(env, i, x, y, yaw):
    o = env.scene.env_origins[i]
    env.robot.data.root_link_pose_w[i, :3] = torch.tensor([float(o[0]) + x, float(o[1]) + y, 0.0])
    env.robot.data.root_link_pose_w[i, 3:7] = torch.tensor([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


class SeekProbe(unittest.TestCase):
    """RUN20261211-04: on docking (no SA bridge) the seek probe sent zero thrust (seek = park in the 4090 smoke run_1).
    Now it steers at the docking target read from the env's oracle, raises when it cannot read one, counts the
    skipped boat-steps (end line + summary), and the checker's E7 fails a seek file identical to park's."""

    def test_seek_steers_boats_into_the_berth(self):
        # boats in env-local frame (origins differ per row); berth centre (10, 0), mouth at x = 8, facing +x
        env = seek_env(origins=[[0.0, 0.0, 0.0], [100.0, 50.0, 0.0]])
        start = [(0.0, 0.0, 0.0), (0.0, 8.0, math.pi)]
        for i, (x, y, a) in enumerate(start):
            set_pose(env, i, x, y, a)
        first = MD.seek_actions(env, torch)
        self.assertTrue(bool((first[:, 0] > 0).all()), first)
        self.assertAlmostEqual(float(first[0, 1]), 0.0, places=6)        # boat 0 already points at (5, 0)
        self.assertNotEqual(float(first[1, 1]), 0.0)                      # boat 1 faces away: turns
        state = [list(s) for s in start]
        dt, speed, rate = 0.1, 2.0, 1.0                                   # a crude kinematic boat
        for _ in range(900):
            for i, (x, y, a) in enumerate(state):
                set_pose(env, i, x, y, a)
            act = MD.seek_actions(env, torch)
            for i in range(2):
                u, r = float(act[i, 0]), float(act[i, 1])
                state[i][2] += rate * r * dt
                state[i][0] += speed * u * math.cos(state[i][2]) * dt
                state[i][1] += speed * u * math.sin(state[i][2]) * dt
        for i in range(2):
            d0 = math.hypot(start[i][0] - 10.0, start[i][1])
            d1 = math.hypot(state[i][0] - 10.0, state[i][1])
            self.assertLess(d1, 1.5, (i, state[i]))
            self.assertLess(d1, d0 / 5)
        self.assertEqual(env.__dict__.get("_mix_d2_seek_skipped", 0), 0)

    def test_seek_points_follow_the_berth_heading(self):
        b = {"center_x": 0.0, "center_y": 0.0, "heading_rad": math.pi / 2, "opening_x_m": -2.0, "back_x_m": 2.0,
             "half_width_m": 1.0}
        env = seek_env(oracle=docking_batch(berth=b))
        rows = MD.berth_targets(env, torch)
        self.assertEqual(len(rows), 2)
        (ax, ay), (cx, cy) = MD._berth_points(*rows[0])
        self.assertAlmostEqual(ax, 0.0, places=9)
        self.assertAlmostEqual(ay, -2.0 - MD.BERTH_APPROACH_M, places=9)   # outside the mouth, on the axis
        self.assertAlmostEqual((cx, cy), (0.0, 0.0))

    def test_seek_raises_when_the_target_is_missing(self):
        for oracle, why in ((None, "no SA bridge and no readable docking target"),
                            (SimpleNamespace(cx=torch.zeros(2)), "no readable docking target"),
                            (docking_batch(reset=False), "unreadable")):
            env = seek_env(oracle=oracle)
            set_pose(env, 0, 0.0, 0.0, 0.0)
            with self.assertRaises(RuntimeError) as cm:
                MD.seek_actions(env, torch)
            self.assertIn(why, str(cm.exception))
        batch = docking_batch()
        batch.cx[1] = float("nan")
        with self.assertRaises(RuntimeError):
            MD.seek_actions(seek_env(oracle=batch), torch)

    def probe_end(self, env, driver):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / MD.FILE_NAME
            rec = MD.Recorder(env, path, code_tree_sha256=TREE, meta={"probe": {"driver": driver, "steps": 3}})
            gym = stepping(env)
            summary = MD.probe(gym, env, rec, driver, 3, torch)
            lines = [json.loads(x) for x in path.read_text(encoding="ascii").splitlines()]
        self.assertEqual(lines[-1]["kind"], "end")
        self.assertEqual(lines[-1]["probe"], summary)
        self.assertEqual(lines[0]["schema"], "usvbench.mix_d2_evidence/8")
        return summary

    def test_skipped_boat_steps_and_target_in_the_end_line(self):
        s = self.probe_end(seek_env(), "seek")
        self.assertEqual((s["seek_target"], s["seek_skipped_boat_steps"]), ("docking_berth", 0))
        s = self.probe_end(seek_env(), "park")
        self.assertEqual((s["seek_target"], s["seek_skipped_boat_steps"]), (None, 0))
        # with an SA bridge, rows without an SA row: zero thrust, counted (2 rows x 3 steps); a stub recorder (the
        # real one needs the bridge's core module), the summary handed to it for its end line
        env = seek_env(oracle=None, bridge=SimpleNamespace(rows={}))
        rec = SimpleNamespace(closed=0)
        rec.close = lambda: setattr(rec, "closed", rec.closed + 1)
        s = MD.probe(stepping(env), env, rec, "seek", 3, torch)
        self.assertEqual((s["seek_target"], s["seek_skipped_boat_steps"], rec.closed), ("sa_route", 6, 1))
        self.assertEqual(rec.probe_summary, s)
        # no bridge, no target: the probe stops (raises) before any step
        env, steps = seek_env(oracle=None), []
        with self.assertRaises(RuntimeError):
            MD.probe(stepping(env, steps), env, rec, "seek", 3, torch)
        self.assertEqual(steps, [])

    def e7(self, files, task="docking", tree=RUN1_TREE):
        return {n: (ok, d) for n, ok, d in C.check(files, task, tree, TIERS5)}["E7 probes_differ"]

    def test_e7_real_run1_pair_fails(self):
        ok, detail = self.e7(run1_files())                                 # the real run_1: seek = park, schema /7
        self.assertFalse(ok)
        self.assertIn("identical but for the run id (seek drove as park)", detail)
        self.assertIn("no per-boat probe summary in the end line", detail)

        def moved(name, lines):
            if name == "docking_seek":
                lines[1]["elapsed_s"] = lines[1]["elapsed_s"] - 1.0
        ok, detail = self.e7(run1_files(moved))
        self.assertFalse(ok)                                                # no summary still fails
        self.assertNotIn("identical but for the run id", detail)

    def e7_synth(self, park_edit=None, seek_edit=None, task=TASK, drop=None, identical=False):
        park = good_park("run-p", rule=TIERS5, task=task, driver="park")
        seek = good_park("run-s", rule=TIERS5, task=task, driver="seek")
        if identical:
            seek = copy.deepcopy(park)
            for x in seek:
                x["run"] = "run-s"
            seek[0]["meta"] = dict(seek[0]["meta"], probe=dict(seek[0]["meta"]["probe"], driver="seek"))
            seek[-1]["probe"] = probe_summary("seek", task)
        if park_edit:
            park_edit(park[-1]["probe"])
        if seek_edit:
            seek_edit(seek[-1]["probe"])
        files = [x for x, name in ((park, "park"), (seek, "seek")) if name != drop]
        with tempfile.TemporaryDirectory() as tmp:
            return self.e7(C.load([write(tmp, "f%d.jsonl" % k, f) for k, f in enumerate(files)]), task, TREE)

    def test_e7_judges_movement_on_every_task(self):
        for task in (TASK, "docking"):
            self.assertTrue(self.e7_synth(task=task)[0], task)
            # review item 1: a missing seek (or park) file fails
            ok, detail = self.e7_synth(task=task, drop="seek")
            self.assertFalse(ok)
            self.assertIn("no seek probe file", detail)
            self.assertIn("no park probe file", self.e7_synth(task=task, drop="park")[1])
            # identical but for the run id (even with a good-looking summary)
            ok, detail = self.e7_synth(task=task, identical=True)
            self.assertFalse(ok)
            self.assertIn("identical but for the run id", detail)

        def each(key, value):
            def edit(s):
                for b in s["boats"]:
                    b["longest"][key] = value
            return edit
        # review item 2: seek too short a displacement / not closing / park moving / ratio
        ok, detail = self.e7_synth(seek_edit=each("displacement_max_m", 2.9))
        self.assertFalse(ok)
        self.assertIn("seek median displacement 2.9 m < 3.0 m", detail)
        ok, detail = self.e7_synth(seek_edit=each("d_target_min_m", 28.5))
        self.assertFalse(ok)
        self.assertIn("0 of 4 judged seek boats closed", detail)
        self.assertTrue(self.e7_synth(seek_edit=each("d_target_min_m", 28.0))[0])        # exactly 2 m closer
        ok, detail = self.e7_synth(task="docking", seek_edit=each("d_berth_end_m", 36.0))
        self.assertFalse(ok)
        self.assertIn("ended nearer the berth centre", detail)
        self.assertTrue(self.e7_synth(seek_edit=each("d_berth_end_m", 36.0))[0])         # not docking: not judged

        def calm_moves(s, values=(1.5, 1.5)):
            for b, v in zip([b for b in s["boats"] if b["longest"]["level"] == 0], values):
                b["longest"]["displacement_max_m"] = v
        ok, detail = self.e7_synth(park_edit=calm_moves)
        self.assertFalse(ok)
        self.assertIn("calm park boats moved, median 1.5 m > 1.0 m (2 calm boats)", detail)
        # the MEDIAN of the calm boats is judged (a docking inside start may coast): above the limit fails, at it passes
        self.assertFalse(self.e7_synth(park_edit=lambda s: calm_moves(s, (4.0, 0.2)))[0])           # median 2.1
        self.assertTrue(self.e7_synth(park_edit=lambda s: calm_moves(s, (1.8, 0.2)))[0])           # median 1.0
        ok, detail = self.e7_synth(park_edit=each("displacement_max_m", 13.0))
        self.assertFalse(ok)
        self.assertIn("level 0: seek median displacement 25.0 m < 2 x park's 13.0 m", detail)
        # boats starting near their first seek point are not judged on closing
        self.assertTrue(self.e7_synth(seek_edit=lambda s: [b["longest"].update(d_target_start_m=3.0, d_target_min_m=3.0)
                                                           for b in s["boats"][:1]])[0])

    def test_e7_skipped_threshold(self):
        def skipped(k):
            return lambda s: s.update(seek_skipped_boat_steps=k)
        self.assertTrue(self.e7_synth(seek_edit=skipped(240))[0])           # 10 % of 4 x 600
        ok, detail = self.e7_synth(seek_edit=skipped(241))
        self.assertFalse(ok)
        self.assertIn("seek skipped 241 of 2400 boat-steps", detail)
        self.assertFalse(self.e7_synth(seek_edit=lambda s: s.pop("seek_skipped_boat_steps"))[0])

    def test_e7_everything_died_at_the_first_step_is_said_so(self):
        def first(s):
            for b in s["boats"]:
                b.update(segments=600, segments_ended_at_first_step=600)
                b["longest"]["steps"] = 1
        ok, detail = self.e7_synth(seek_edit=first)
        self.assertFalse(ok)
        self.assertIn("no boat has an episode of >= 20 steps (boats 4, every episode ended at the first step: 4)",
                      detail)

    def test_e7_calm_water_both_time_out_is_not_misjudged(self):
        # every episode in both files is a timeout (good_park), the boats differ only in movement: passes
        def calm(s):
            for b in s["boats"]:
                b["longest"].update(level=0, component="calm")
                if s["driver"] == "park":
                    b["longest"]["displacement_max_m"] = 0.2
        ok, detail = self.e7_synth(park_edit=calm, seek_edit=calm)
        self.assertTrue(ok, detail)

    def segments_env(self):
        """A docking-like env whose episode_length_buf the fake gym step drives: row 0 resets every 50 steps."""
        env = seek_env(origins=[[0.0, 0.0, 0.0], [100.0, 50.0, 0.0]])
        env.episode_length_buf = torch.zeros(2, dtype=torch.long)
        state = {"t": 0, "xy": [[0.0, 0.0, 0.0], [0.0, 8.0, math.pi]]}
        for i, (x, y, a) in enumerate(state["xy"]):
            set_pose(env, i, x, y, a)

        def step(actions):
            state["t"] += 1
            for i in range(2):
                u, r = float(actions[i, 0]), float(actions[i, 1])
                s = state["xy"][i]
                s[2] += 0.1 * r
                s[0] += 0.2 * u * math.cos(s[2])
                s[1] += 0.2 * u * math.sin(s[2])
            env.episode_length_buf += 1
            if state["t"] % 50 == 0:                                  # row 0's episode ends: back to its start
                state["xy"][0] = [0.0, 0.0, 0.0]
                env.episode_length_buf[0] = 0
            for i, (x, y, a) in enumerate(state["xy"]):
                set_pose(env, i, x, y, a)
        return env, SimpleNamespace(reset=lambda: None, step=step)

    def test_probe_writes_per_boat_movement_and_it_passes_e7(self):
        out = {}
        for driver in ("park", "seek"):
            env, gym = self.segments_env()
            rec = SimpleNamespace(layer=env._conditions, close=lambda: None)
            out[driver] = MD.probe(gym, env, rec, driver, 120, torch)
            self.assertEqual(rec.probe_summary, out[driver])
        p, s = out["park"]["boats"], out["seek"]["boats"]
        self.assertEqual([b["segments"] for b in s], [3, 1])                # row 0: 50 + 50 + 20 steps
        self.assertEqual(s[0]["longest"]["steps"], 49)                     # the step that reset it is not counted
        self.assertEqual(s[1]["longest"]["steps"], 120)
        self.assertEqual(p[0]["longest"]["displacement_max_m"], 0.0)
        self.assertGreater(s[0]["longest"]["displacement_max_m"], 3.0)
        for b in s:
            x = b["longest"]
            self.assertLess(x["d_target_min_m"], x["d_target_start_m"] - 2.0, x)
            self.assertLess(x["d_berth_end_m"], x["d_berth_start_m"], x)
        self.assertEqual((s[0]["longest"]["component"], s[0]["longest"]["level"]), ("waves", 2))

    def test_seek_progress_restarts_each_episode(self):
        # review item 5: the berth is the same every episode; a new episode (episode_length_buf down) restarts at the
        # approach point instead of keeping the last episode's 'centre' stage
        env = seek_env()
        env.episode_length_buf = torch.tensor([10, 10])
        set_pose(env, 0, 9.5, 0.0, 0.0)                                    # inside: straight to the centre
        set_pose(env, 1, 0.0, 0.0, 0.0)
        MD.seek_actions(env, torch)
        self.assertEqual(len(env._mix_d2_seek[0]["points"]), 1)
        env.episode_length_buf = torch.tensor([0, 11])                     # row 0 reset, back out at the start
        set_pose(env, 0, 0.0, 0.0, 0.0)
        MD.seek_actions(env, torch)
        self.assertEqual((len(env._mix_d2_seek[0]["points"]), env._mix_d2_seek[0]["k"]), (2, 0))

    def test_seek_beyond_the_outer_point_counts_as_reached(self):
        # review items 6 / 8 (564acb0) and C (01acaa8): a boat past the approach point's berth-local x AND within
        # half-width (1 m) + BERTH_LATERAL_MARGIN_M (1 m) of the axis goes to the centre / counts the point reached;
        # one beside the berth (further off the axis) does not
        self.assertEqual(MD.BERTH_LATERAL_MARGIN_M, 1.0)
        env = seek_env()
        set_pose(env, 0, 6.0, 1.9, 0.0)                                    # past x = 5, 1.9 m off the axis
        set_pose(env, 1, 6.0, 2.1, 0.0)                                    # past x = 5, 2.1 m off: not lined up
        MD.seek_actions(env, torch)
        self.assertEqual(len(env._mix_d2_seek[0]["points"]), 1)
        self.assertEqual((len(env._mix_d2_seek[1]["points"]), env._mix_d2_seek[1]["k"]), (2, 0))
        env = seek_env()
        set_pose(env, 1, 0.0, 6.0, 0.0)
        MD.seek_actions(env, torch)
        self.assertEqual((len(env._mix_d2_seek[1]["points"]), env._mix_d2_seek[1]["k"]), (2, 0))
        set_pose(env, 1, 5.5, 4.0, 0.0)                                    # beyond x = 5 but 4 m off the axis
        env.episode_length_buf += 1
        MD.seek_actions(env, torch)
        self.assertEqual(env._mix_d2_seek[1]["k"], 0)
        set_pose(env, 1, 7.0, -1.5, 0.0)                                   # beyond x = 5, 1.5 m off, 2.5 m away: reached
        env.episode_length_buf += 1
        MD.seek_actions(env, torch)
        self.assertEqual(env._mix_d2_seek[1]["k"], 1)

    def test_probe_raises_without_episode_length_buf(self):
        # review of 01acaa8 item D
        env = seek_env()
        del env.episode_length_buf
        steps = []
        with self.assertRaises(RuntimeError) as cm:
            MD.probe(stepping(seek_env(), steps), env, SimpleNamespace(close=lambda: None), "park", 3, torch)
        self.assertIn("episode_length_buf", str(cm.exception))
        self.assertEqual(steps, [])

    def test_e7_boats_spawned_near_the_target_are_left_out(self):
        # review of 01acaa8 item B: two seek boats start 3 m from their first seek point and do not move; without the
        # exclusion the median displacement (0, 0, 25, 25 -> 12.5) and the closing count would change; with it, they
        # are counted as "spawned near the target" and the rest is judged
        def near(s):
            for b in s["boats"][:2]:
                b["longest"].update(d_target_start_m=3.0, d_target_min_m=3.0, d_target_end_m=3.0,
                                    displacement_max_m=0.0)
        ok, detail = self.e7_synth(seek_edit=near)
        self.assertTrue(ok, detail)
        self.assertIn("judged 4 (spawned near the target 2)", detail)
        # docking: near the berth centre counts too; all boats near -> nothing to judge for seek -> fails, saying so
        def all_near_berth(s):
            for b in s["boats"]:
                b["longest"].update(d_berth_start_m=3.5, d_berth_end_m=3.9)
        ok, detail = self.e7_synth(task="docking", seek_edit=all_near_berth)
        self.assertFalse(ok)
        self.assertIn("(spawned near the target 4)", detail)

    def test_e7_ratio_per_level(self):
        # review of 01acaa8 item A (per level, chosen from the 01acaa8 smoke: 1 calm park boat of 64, no calm seek boat):
        # seek's median displacement >= 2 x park's at the SAME level; D2 drift is never compared with calm seek
        def park_levels(calm=None, d1=None, d2=None):
            def edit(s):
                for b in s["boats"]:
                    v = (calm, d1, d2)[b["longest"]["level"]]
                    if v is not None:
                        b["longest"]["displacement_max_m"] = v
            return edit
        ok, detail = self.e7_synth(park_edit=park_levels(d1=12.0, d2=12.0))
        self.assertTrue(ok, detail)                                        # 25 >= 2 x 12 at D1 and D2
        self.assertIn("by level {0: 25.0, 1: 25.0, 2: 25.0}", detail)
        ok, detail = self.e7_synth(park_edit=park_levels(d2=13.0))
        self.assertFalse(ok)
        self.assertIn("level 2: seek median displacement 25.0 m < 2 x park's 13.0 m", detail)
        self.assertNotIn("level 0:", detail)
        ok, detail = self.e7_synth(park_edit=park_levels(calm=0.9),
                                   seek_edit=lambda s: [b["longest"].update(displacement_max_m=3.5) for b in s["boats"]
                                                        if b["longest"]["level"] == 0])
        self.assertTrue(ok, detail)                                        # 3.5 >= 2 x 0.9
        ok, detail = self.e7_synth(park_edit=park_levels(calm=1.0),
                                   seek_edit=lambda s: [b["longest"].update(displacement_max_m=1.9) for b in s["boats"]
                                                        if b["longest"]["level"] == 0])
        self.assertFalse(ok)
        self.assertIn("level 0: seek median displacement 1.9 m < 2 x park's 1.0 m", detail)
        # no level in common: not judged, and said so
        ok, detail = self.e7_synth(park_edit=lambda s: [b["longest"].update(level=0, displacement_max_m=0.2)
                                                        for b in s["boats"]],
                                   seek_edit=lambda s: [b["longest"].update(level=2) for b in s["boats"]])
        self.assertTrue(ok, detail)
        self.assertIn("seek / park ratio not judged", detail)

    def test_empty_route_counts_as_skipped(self):
        terrain = SimpleNamespace(gates=[], goal=None, hold=None, statics=[])
        bridge = SimpleNamespace(rows={0: {"spec": SimpleNamespace(terrain=terrain)}})
        env = seek_env(oracle=None, bridge=bridge)
        out = MD.seek_actions(env, torch)
        self.assertEqual((env._mix_d2_seek_skipped, float(out.abs().sum())), (2, 0.0))   # row 0 empty, row 1 none

    def test_no_target_error_text(self):
        with self.assertRaises(RuntimeError) as cm:
            MD.seek_actions(seek_env(oracle=None), torch)
        self.assertIn("\u672c\u9898\u6ca1\u6709 seek \u76ee\u6807", str(cm.exception))


def station_twin(n=2, stations=None, radius=2.0, reset=True):
    """A REAL tasks/station_keeping/journal_station.StationKeepingTwin (imported, not modified) on CPU, reset as
    station_keeping_env.py does (env-local start and station_xy)."""
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from tasks.station_keeping import journal_station as js
    twin = js.StationKeepingTwin(n, "cpu", capsize_angle_rad=1.0, min_heave_m=-1.0, max_heave_m=1.0)
    if reset:
        f = dict(dtype=torch.float64)
        twin.reset(torch.arange(n), torch.zeros((n, 2), **f), torch.tensor(stations or [(10.0, 0.0)] * n, **f),
                   torch.full((n,), radius, **f), torch.full((n,), 60.0, **f), hold_s=5.0,
                   late_interval_s=torch.tensor([[40.0, 60.0]] * n, **f), top_dose_start_s=30.0,
                   final_window_s=torch.full((n,), 10.0, **f))
    return twin


def reach_twin(n=2, goals=None, radius=2.0, reset=True):
    """A REAL tasks/hazard_nav/journal_hazard_nav.ReachEpisodeTensor (imported, not modified) on CPU, reset as
    hazard_nav_env.py does (env-local start and goal_xy)."""
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from tasks.hazard_nav import journal_hazard_nav as jh
    twin = jh.ReachEpisodeTensor(n, "cpu", {}, 0.0)      # ValidityLimits defaults (the BlueBoat values)
    if reset:
        twin.reset(list(range(n)), [(0.0, 0.0)] * n, goals or [(10.0, 0.0)] * n, [radius] * n, [60.0] * n)
    return twin


def target_env(kind, n=2, origins=None, targets=None):
    """A no-SA-bridge env with a station twin (_jtwin) or a reach twin (_journal_twin, env reset record set)."""
    env = seek_env(n, oracle=None, origins=origins)
    if kind == "station":
        env._jtwin = station_twin(n, stations=targets)
    else:
        env._journal_twin = reach_twin(n, goals=targets)
        env._journal_scenarios = [object()] * n
    return env


class StationAndGoalSeek(unittest.TestCase):
    """RUN20261211-13 (station_keeping) and the fortress follow-up of RUN20261211-12: HazardNav / station_keeping with
    no SA bridge had seek = park (zero thrust). Seek now steers at the station point (StationKeepingTwin _jtwin) or the
    goal (ReachEpisodeTensor _journal_twin), raises '本题没有 seek 目标' when it cannot read it, fills the per-boat summary
    (first seek point = the station / goal; no berth fields) and E7 judges it; docking and sa_route are unchanged."""

    def drive(self, env, goals, steps=900):
        start = [(0.0, 0.0, 0.0), (0.0, 0.0, math.pi / 2)]
        state = [list(s) for s in start]
        for _ in range(steps):
            for i, (x, y, a) in enumerate(state):
                set_pose(env, i, x, y, a)
            act = MD.seek_actions(env, torch)
            for i in range(2):
                u, r = float(act[i, 0]), float(act[i, 1])
                state[i][2] += 1.0 * r * 0.1
                state[i][0] += 2.0 * u * math.cos(state[i][2]) * 0.1
                state[i][1] += 2.0 * u * math.sin(state[i][2]) * 0.1
        return [math.hypot(s[0] - g[0], s[1] - g[1]) for s, g in zip(state, goals)]

    def test_seek_drives_to_the_station_and_to_the_goal(self):
        goals = [(10.0, 0.0), (-6.0, 8.0)]
        for kind, want in (("station", "station_point"), ("reach", "reach_goal")):
            env = target_env(kind, origins=[[0.0, 0.0, 0.0], [100.0, 50.0, 0.0]], targets=goals)
            self.assertEqual(MD.seek_target_kind(env), want)
            set_pose(env, 0, 0.0, 0.0, 0.0)
            set_pose(env, 1, 0.0, 0.0, math.pi / 2)
            first = MD.seek_actions(env, torch)
            self.assertTrue(bool((first[:, 0] > 0).all()), (kind, first))   # never zero thrust (the old bug)
            self.assertAlmostEqual(float(first[0, 1]), 0.0, places=6)
            for d in self.drive(env, goals):
                self.assertLess(d, 2.0, kind)                               # inside the 2 m station / goal radius
            self.assertEqual(env.__dict__.get("_mix_d2_seek_skipped", 0), 0)

    def test_targets_read_the_twins(self):
        env = target_env("station", targets=[(1.5, -2.5), (3.0, 4.0)])
        self.assertEqual(MD.station_targets(env, torch), [(1.5, -2.5, 2.0), (3.0, 4.0, 2.0)])
        env = target_env("reach", targets=[(1.5, -2.5), (3.0, 4.0)])
        self.assertEqual(MD.reach_targets(env, torch), [(1.5, -2.5, 2.0), (3.0, 4.0, 2.0)])

    def test_unreadable_targets_raise_the_no_target_text(self):
        cases = []
        bad = station_twin(); bad.station[1, 0] = float("nan"); cases.append(("station", bad, "unreadable"))
        zero = station_twin(); zero.radius[0] = 0.0; cases.append(("station", zero, "unreadable"))
        cases.append(("station", station_twin(reset=False), "never reset"))
        half = station_twin(); half._row_params[1] = None; cases.append(("station", half, "row 1 unreadable"))
        shape = station_twin(); shape.station = torch.zeros((2, 3), dtype=torch.float64); cases.append(("station", shape, "shapes"))
        for kind, twin, why in cases:
            env = seek_env(oracle=None)
            env._jtwin = twin
            with self.assertRaises(RuntimeError) as cm:
                MD.seek_actions(env, torch)
            self.assertIn(why, str(cm.exception))
            self.assertIn(MD.NO_SEEK_TARGET, str(cm.exception))
        env = target_env("reach")
        env._journal_scenarios = [object(), None]                          # row 1 never reset by the env
        with self.assertRaises(RuntimeError) as cm:
            MD.seek_actions(env, torch)
        self.assertIn("goal of row 1 unreadable (the env never reset this row)", str(cm.exception))
        env = target_env("reach")
        env._journal_twin.goal[0, 1] = float("inf")
        with self.assertRaises(RuntimeError):
            MD.seek_actions(env, torch)
        env = target_env("reach")
        del env._journal_scenarios
        with self.assertRaises(RuntimeError) as cm:
            MD.seek_actions(env, torch)
        self.assertIn("reset record is unreadable", str(cm.exception))
        # another twin class and no docking oracle: the docking reader raises (never zero thrust)
        env = seek_env(oracle=None)
        env._journal_twin = SimpleNamespace(goal=torch.zeros((2, 2)), goal_radius=torch.ones(2))
        self.assertEqual(MD.seek_target_kind(env), "docking_berth")
        with self.assertRaises(RuntimeError) as cm:
            MD.seek_actions(env, torch)
        self.assertIn(MD.NO_SEEK_TARGET, str(cm.exception))

    def test_docking_and_sa_route_keep_their_kind(self):
        env = seek_env()                                                    # docking oracle wins over any twin
        env._jtwin = station_twin()
        env._journal_twin = reach_twin()
        self.assertEqual(MD.seek_target_kind(env), "docking_berth")
        env = target_env("station")
        env._sa_bridge = SimpleNamespace(rows={})                           # a bridge wins over the twins
        self.assertEqual(MD.seek_target_kind(env), "sa_route")

    def test_probe_summary_has_the_target_and_no_berth(self):
        for kind, want in (("station", "station_point"), ("reach", "reach_goal")):
            env = target_env(kind, origins=[[0.0, 0.0, 0.0], [100.0, 50.0, 0.0]], targets=[(10.0, 0.0), (0.0, 8.0)])
            env.episode_length_buf = torch.zeros(2, dtype=torch.long)
            state = [[0.0, 0.0, 0.0], [0.0, 0.0, math.pi]]

            def step(actions, env=env, state=state):
                for i in range(2):
                    u, r = float(actions[i, 0]), float(actions[i, 1])
                    s = state[i]
                    s[2] += 0.1 * r
                    s[0] += 0.2 * u * math.cos(s[2])
                    s[1] += 0.2 * u * math.sin(s[2])
                env.episode_length_buf += 1
                for i, (x, y, a) in enumerate(state):
                    set_pose(env, i, x, y, a)
            for i, (x, y, a) in enumerate(state):
                set_pose(env, i, x, y, a)
            rec = SimpleNamespace(layer=env._conditions, close=lambda: None)
            s = MD.probe(SimpleNamespace(reset=lambda: None, step=step), env, rec, "seek", 120, torch)
            self.assertEqual((s["seek_target"], s["seek_skipped_boat_steps"]), (want, 0))
            for b in s["boats"]:
                x = b["longest"]
                self.assertEqual((x["d_berth_start_m"], x["d_berth_end_m"]), (None, None), kind)
                self.assertGreaterEqual(x["d_target_start_m"], 7.9)
                self.assertLess(x["d_target_min_m"], x["d_target_start_m"] - 2.0, (kind, x))
                self.assertGreater(x["displacement_max_m"], 3.0)

    def test_e7_station_and_goal_summaries_without_berth(self):
        judge = SeekProbe("test_e7_skipped_threshold")
        for want in ("station_point", "reach_goal"):
            def edit(s, want=want):
                s["seek_target"] = want
                for b in s["boats"]:
                    b["longest"].update(d_berth_start_m=None, d_berth_end_m=None)
            ok, detail = judge.e7_synth(seek_edit=edit)
            self.assertTrue(ok, (want, detail))
            # closing is still judged: boats that do not close fail as on every other task
            ok, detail = judge.e7_synth(seek_edit=lambda s: (edit(s), [b["longest"].update(d_target_min_m=28.5)
                                                                       for b in s["boats"]]))
            self.assertFalse(ok)
            self.assertIn("0 of 4 judged seek boats closed", detail)


class HazardNavSeeksItsGoal(unittest.TestCase):
    """总管 12-11 (review of 95a95ed): every HazardNav task without an SA bridge now seeks its goal (reach_goal), not
    only fortress. One test per task on the REAL HazardNavEnv (tasks/hazard_nav/hazard_nav_env.py, REAL E5 template
    cfg and E4 pool) on journal_test_support's stubbed Isaac Lab (CPU): after env.reset() the seek target kind is
    reach_goal, the targets are the reset scenarios' goals (env-local) and goal radii, the first seek action has
    forward thrust, and a crude kinematic boat started at the env's spawn pose and driven by seek_actions ends inside the
    goal radius (obstacles ignored: this tests the controller's target, not collision avoidance). moving_basin builds
    its E4 pool online (about 3 min on one CPU core)."""

    @classmethod
    def setUpClass(cls):
        cls.path = str(Path(__file__).resolve().parents[1] / "tasks" / "hazard_nav")
        sys.path.insert(0, cls.path)
        import journal_test_support as S
        cls.S = S
        cls.restore = S.install_isaaclab_stubs()       # removes every module added from here on (incl. the env)
        cls.fam = S.load_family()

    @classmethod
    def tearDownClass(cls):
        cls.restore()
        sys.modules.pop("journal_test_support", None)
        sys.path.remove(cls.path)

    def seeks_its_goal(self, task):
        S = self.S
        pool = S.admitted_pool(self.fam, task, "blueboat_v2", num_envs=2, episodes=(0,))
        env = S.make_env(self.fam, S.journal_cfg(self.fam, task, "blueboat_v2", num_envs=2, pool=pool))
        env.reset()
        self.assertIsNone(env._sa_bridge, task)
        self.assertEqual(MD.seek_target_kind(env), "reach_goal", task)
        want = [(float(s.goal_xy[0]), float(s.goal_xy[1]), float(s.goal_radius_m)) for s in env._journal_scenarios]
        got = MD.reach_targets(env, torch)
        for g, w in zip(got, want):
            for a, b in zip(g, w):
                self.assertAlmostEqual(a, b, places=9, msg=task)
        first = MD.seek_actions(env, torch)
        self.assertTrue(bool((first[:, 0] > 0).all()), (task, first))       # never zero thrust (seek = park)
        origins = env.scene.env_origins
        pose = env.robot.data.root_link_pose_w
        state = [[float(pose[i, 0] - origins[i, 0]), float(pose[i, 1] - origins[i, 1]),
                  2.0 * math.atan2(float(pose[i, 6]), float(pose[i, 3]))] for i in range(2)]
        d0 = [math.hypot(s[0] - w[0], s[1] - w[1]) for s, w in zip(state, want)]
        for _ in range(1500):
            for i, (x, y, a) in enumerate(state):
                set_pose(env, i, x, y, a)
            act = MD.seek_actions(env, torch)
            for i in range(2):
                u, r = float(act[i, 0]), float(act[i, 1])
                state[i][2] += 1.0 * r * 0.1
                state[i][0] += 2.0 * u * math.cos(state[i][2]) * 0.1
                state[i][1] += 2.0 * u * math.sin(state[i][2]) * 0.1
        for i, (s, w) in enumerate(zip(state, want)):
            d1 = math.hypot(s[0] - w[0], s[1] - w[1])
            self.assertGreater(d0[i], 4.0, (task, i, d0[i]))                # E7's closing needs a start this far
            self.assertLess(d1, w[2], (task, i, d0[i], d1))
        self.assertEqual(env.__dict__.get("_mix_d2_seek_skipped", 0), 0)

    def test_reach(self):
        self.seeks_its_goal("reach")

    def test_scatter(self):
        self.seeks_its_goal("scatter")

    def test_ring(self):
        self.seeks_its_goal("ring")

    def test_forced_crossing(self):
        self.seeks_its_goal("forced_crossing")

    def test_iceberg(self):
        self.seeks_its_goal("iceberg")

    def test_moving_basin(self):
        self.seeks_its_goal("moving_basin")


class HarbourSeeksItsRoute(unittest.TestCase):
    """总管 12-11 (smoke-tool port, item 3): harbour_mission has no SA bridge and no _jd_oracle, so seek raised. Seek
    now reads the REAL harbour contract oracle (HarborMissionTensorOracle _oracle, on the REAL HarborMissionEnv from
    the REAL E5 template cfg and E4 pool, harbour_journal_fixtures' stubbed Isaac Lab, CPU): the gates still open, in
    order, then docking's berth leg; it raises '本题没有 seek 目标' when the route cannot be read."""

    @classmethod
    def setUpClass(cls):
        cls.saved = dict(sys.modules)
        cls.path = str(Path(__file__).resolve().parents[1] / "tasks" / "harbor_mission")
        sys.path.insert(0, cls.path)
        import harbour_journal_fixtures as F
        cls.F = F

    @classmethod
    def tearDownClass(cls):
        for name in [name for name in sys.modules if name not in cls.saved]:
            del sys.modules[name]
        sys.modules.update(cls.saved)
        sys.path.remove(cls.path)

    def env(self, **kwargs):
        env = self.F.make_env(**kwargs)
        env.reset()
        self.assertIsNone(env._sa_bridge)
        return env

    def test_route_is_the_open_gates_then_the_berth_and_seek_follows_it(self):
        env = self.env()
        self.assertEqual(MD.seek_target_kind(env), "harbour_route")
        rows = MD.harbour_targets(env, torch)
        o = env._oracle
        for i, r in enumerate(rows):
            self.assertEqual(len(r), 7)                                    # review of 02377f2: half_width at 5
            self.assertEqual(r[:6], tuple(float(o.berth[i, c]) for c in (0, 1, 2, 5, 6, 7)))
            self.assertEqual(r[6], tuple((float(o.gate_mid[i, g, 0]), float(o.gate_mid[i, g, 1])) for g in range(3)))
        first = MD.seek_actions(env, torch)
        self.assertTrue(bool((first[:, 0] > 0).all()), first)           # never zero thrust (seek = park)
        origins, pose = env.scene.env_origins, env.robot.data.root_link_pose_w
        state = [[float(pose[i, 0] - origins[i, 0]), float(pose[i, 1] - origins[i, 1]),
                  2.0 * math.atan2(float(pose[i, 6]), float(pose[i, 3]))] for i in range(2)]
        near = [[math.inf] * 3 for _ in range(2)]
        first_hit = [[None] * 3 for _ in range(2)]                      # step at which each gate is first within 2 m
        for step in range(6000):
            for i, (x, y, a) in enumerate(state):
                set_pose(env, i, x, y, a)
            act = MD.seek_actions(env, torch)
            for i in range(2):
                u, r = float(act[i, 0]), float(act[i, 1])
                state[i][2] += 1.0 * r * 0.1
                state[i][0] += 2.0 * u * math.cos(state[i][2]) * 0.1
                state[i][1] += 2.0 * u * math.sin(state[i][2]) * 0.1
                for g, (gx, gy) in enumerate(rows[i][6]):
                    near[i][g] = min(near[i][g], math.hypot(state[i][0] - gx, state[i][1] - gy))
                    if first_hit[i][g] is None and near[i][g] < 2.0:
                        first_hit[i][g] = step
        for i in range(2):
            self.assertTrue(all(d < 2.0 for d in near[i]), (i, near[i]))   # every gate visited
            self.assertTrue(all(s is not None for s in first_hit[i]), (i, first_hit[i]))
            self.assertEqual(first_hit[i], sorted(first_hit[i]), (i, first_hit[i]))   # ... in order (review 1874)
            self.assertEqual(len(set(first_hit[i])), 3, (i, first_hit[i]))          # one gate after another
            d = math.hypot(state[i][0] - rows[i][0], state[i][1] - rows[i][1])
            self.assertLess(d, 1.5, (i, state[i], rows[i][:2]))           # ends at the berth centre
        self.assertEqual(env.__dict__.get("_mix_d2_seek_skipped", 0), 0)

    def test_passed_gates_drop_out_and_dock_phase_has_none(self):
        env = self.env()
        env._oracle.gate_times[0, 0] = 1.0                                 # departure gate 1 latched for row 0
        rows = MD.harbour_targets(env, torch)
        self.assertEqual(len(rows[0][6]), 2)
        self.assertEqual(rows[0][6][0], (float(env._oracle.gate_mid[0, 1, 0]), float(env._oracle.gate_mid[0, 1, 1])))
        self.assertEqual(len(rows[1][6]), 3)
        dock = self.env(spawn_phase=2)                                     # dock-phase spawns: berth only
        self.assertEqual([r[6] for r in MD.harbour_targets(dock, torch)], [(), ()])
        self.assertGreater(float(MD.seek_actions(dock, torch)[0, 0]), 0.0)

    def berth_xy(self, o, i, local_x, lateral):
        """Env-local point at berth-local x (from the mouth inward, as _berth_local_x) and sideways offset."""
        cx, cy, h = float(o.berth[i, 0]), float(o.berth[i, 1]), float(o.berth[i, 2])
        c, s = math.cos(h), math.sin(h)
        return cx + c * local_x - s * lateral, cy + s * local_x + c * lateral

    def test_berth_stage_inside_the_approach_point_does_not_raise(self):
        """Review of 02377f2 (FIX-NEEDED): with every gate passed (and on a dock-phase spawn), a boat already past
        the approach point's berth-local x but off the axis made _past_approach take the gates tuple as half_width
        (TypeError). Now: no raise, thrust > 0; 5 m off-axis is not lined up (two points, the approach point first);
        on the axis it goes straight to the berth centre."""
        for spawn_phase in (0, 2):
            env = self.env(spawn_phase=spawn_phase)
            o = env._oracle
            if spawn_phase == 0:
                o.gate_times[:, 0], o.gate_times[:, 1] = 1.0, 2.0          # both departure gates latched
                o.transit_time[:] = 3.0                                    # transit exit latched (gate_passed col 2)
                self.assertTrue(bool(o.gate_passed()[:, :3].all()), o.gate_passed())
            rows = MD.harbour_targets(env, torch)
            self.assertEqual([r[6] for r in rows], [(), ()])
            opening = float(o.berth[0, 5])
            inside_x = opening - MD.BERTH_APPROACH_M + 1.0                 # past the approach point's x
            for lateral, want_points in ((5.0, 2), (0.0, 1)):
                env.__dict__.pop("_mix_d2_seek", None)
                for i in range(2):
                    x, y = self.berth_xy(o, i, inside_x, lateral)
                    set_pose(env, i, x, y, 0.0)                            # env-local (set_pose adds the origin)
                act = MD.seek_actions(env, torch)                          # raised TypeError before the fix
                self.assertTrue(bool((act[:, 0] > 0).all()), (spawn_phase, lateral, act))
                plan = env._mix_d2_seek[0]
                self.assertTrue(plan["berth"])
                self.assertEqual(len(plan["points"]), want_points, (spawn_phase, lateral, plan["points"]))
                self.assertEqual(plan["points"][-1], (float(o.berth[0, 0]), float(o.berth[0, 1])))
            self.assertEqual(env.__dict__.get("_mix_d2_seek_skipped", 0), 0)

    def test_unreadable_route_raises_the_no_target_text(self):
        env = self.env()
        env._jlayouts[1] = None
        with self.assertRaises(RuntimeError) as cm:
            MD.seek_actions(env, torch)
        self.assertIn("harbour route of row 1 unreadable (the env never reset this row)", str(cm.exception))
        self.assertIn(MD.NO_SEEK_TARGET, str(cm.exception))
        env = self.env()
        env._oracle.berth[0, 0] = float("nan")
        with self.assertRaises(RuntimeError) as cm:
            MD.seek_actions(env, torch)
        self.assertIn(MD.NO_SEEK_TARGET, str(cm.exception))
        env = self.env()
        env._oracle.gate_mid = torch.zeros((2, 2, 2), dtype=torch.float64)
        with self.assertRaises(RuntimeError) as cm:
            MD.seek_actions(env, torch)
        self.assertIn("shapes", str(cm.exception))
        env = self.env()
        env._oracle = SimpleNamespace()                                    # another class: the docking reader raises
        with self.assertRaises(RuntimeError) as cm:
            MD.seek_actions(env, torch)
        self.assertIn(MD.NO_SEEK_TARGET, str(cm.exception))

    def test_probe_summary_first_point_is_the_first_open_gate(self):
        env = self.env()
        pose, origins = env.robot.data.root_link_pose_w, env.scene.env_origins
        xy = [(float(pose[i, 0] - origins[i, 0]), float(pose[i, 1] - origins[i, 1])) for i in range(2)]
        got = MD._probe_targets(env, torch, xy)
        for i, (first, berth) in enumerate(got):
            self.assertEqual(first, (float(env._oracle.gate_mid[i, 0, 0]), float(env._oracle.gate_mid[i, 0, 1])))
            self.assertIsNone(berth)                                       # E7's berth rule is docking's only
            self.assertGreater(math.hypot(first[0] - xy[i][0], first[1] - xy[i][1]), 4.0)


def sk_episode(env, episode, sk, offset=0.0, validation=False):
    line = {"kind": "episode", "env": env, "episode": episode, "component": "calm", "level": 0,
            "termination": "timeout", "elapsed_s": 100.0, "sa_channels": [], "line_short": None,
            "deadline": {"rule": TIERS5, "clock_offset_s": offset}, "validation": validation}
    if sk is not None:
        line["sk_dwell"] = sk
    return line


def sk_dwell(start_inside=False, inside=30.0, longest=20.0):
    return {"start_inside": start_inside, "observed_s": 100.0, "inside_s": inside, "longest_run_s": longest,
            "twin_longest_hold_s": longest, "radius_m": 2.0}


class StationKeepingDwellReport(unittest.TestCase):
    """总管 12-11: station_keeping's E6sk_report, REPORT ONLY (no pass / fail, no threshold): dwell numbers measured
    the twin's way on the episodes that start outside the circle with no clock offset; the others counted as excluded
    with their reason. The recorder side runs on the REAL StationKeepingTwin."""

    def files(self):
        train = [dict(good("run-sk")[0], task="station_keeping")] + [dict(x, run="run-sk") for x in (
            sk_episode(0, 0, sk_dwell(inside=85.0, longest=82.0)),               # reached 80 s
            sk_episode(1, 0, sk_dwell(inside=30.0, longest=20.0)),
            sk_episode(2, 0, sk_dwell(start_inside=True, longest=90.0)),          # excluded: starts inside
            sk_episode(3, 0, sk_dwell(longest=90.0), offset=47.3),               # excluded: clock offset
            sk_episode(4, 0, sk_dwell(longest=90.0), validation=True),           # excluded: validation
            sk_episode(5, 0, None))] + [{"kind": "end", "run": "run-sk"}]        # excluded: older recorder
        park = good_park(task="station_keeping")
        return [(Path("train.jsonl"), train), (Path("park.jsonl"), park)]

    def test_report_numbers_and_exclusions(self):
        name, detail = C.sk_dwell_report(self.files())
        self.assertEqual(name, "E6sk_report")
        self.assertTrue(detail["report_only"])
        self.assertEqual(detail["dwell_s"], 80.0)
        t = detail["by_role"]["training"]
        self.assertEqual((t["episodes"], t["measured"], t["reached_dwell"]), (6, 2, 1))
        self.assertEqual(t["excluded"], {"starts inside the circle": 1, "clock offset": 1, "validation episode": 1,
                                         "no sk_dwell field": 1})
        self.assertEqual((t["longest_run_s_max"], t["inside_s_max"]), (82.0, 85.0))
        self.assertEqual([r["env"] for r in t["rows"]], [0, 1])
        p = detail["by_role"]["park"]                    # park's timeout lines carry no sk_dwell: all excluded
        self.assertEqual((p["measured"], p["excluded"]), (0, {"no sk_dwell field": 3}))

    def test_report_is_never_an_item_and_never_in_overall(self):
        files = self.files()
        names = [r[0] for r in C.check(files, "station_keeping", TREE, TIERS5)]
        self.assertFalse(any("E6sk" in n for n in names), names)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for f, lines in files:
                p = Path(tmp) / f.name
                p.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="ascii")
                paths.append(str(p))
            out = []
            with mock.patch("builtins.print", lambda *a: out.append(" ".join(map(str, a)))):
                C.main(["--task", "station_keeping", "--expect-tree", TREE, "--deadline-rule", TIERS5] + paths)
        report = [x for x in out if "E6sk_report" in x]
        self.assertEqual(len(report), 1)
        self.assertTrue(report[0].startswith("REPORT E6sk_report (report only"), report[0])
        self.assertTrue(out[-1].startswith("OVERALL"))
        # other tasks print no report
        out.clear()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.jsonl"
            p.write_text("".join(json.dumps(x) + "\n" for x in good()), encoding="ascii")
            with mock.patch("builtins.print", lambda *a: out.append(" ".join(map(str, a)))):
                C.main(["--task", TASK, "--expect-tree", TREE, "--deadline-rule", TIERS5, str(p)])
        self.assertFalse(any("E6sk" in x for x in out))

    def test_recorder_measures_the_twin_way(self):
        twin = station_twin(n=2, stations=[(10.0, 0.0), (0.0, 0.0)])     # row 1 starts on its station
        rec = MD.Recorder.__new__(MD.Recorder)
        rec.env = SimpleNamespace(_jtwin=twin)
        sk = [rec._sk_start(0), rec._sk_start(1)]
        self.assertEqual([s["start_inside"] for s in sk], [False, True])
        f = dict(dtype=torch.float64)
        for k in range(1, 81):                                           # 0.5 s samples to t = 40 s
            t = 0.5 * k
            x0 = 10.0 if 2.5 <= t <= 30.0 else 0.0                        # row 0 inside from 2.5 s to 30 s
            com = torch.tensor([[x0, 0.0, 0.0], [0.0, 0.0, 0.0]], **f)
            state = SimpleNamespace(com_xyz=com, quat_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2, **f),
                                    lin_vel=torch.zeros((2, 3), **f), ang_vel=torch.zeros((2, 3), **f),
                                    water_level=0.0, nominal_height=0.0)
            twin.step(t, state)
            rec._sk_update(0, sk[0])                                     # control(): once per twin step
            rec._sk_update(0, sk[0])                                     # a second look adds nothing
        line = rec._sk_line(0, sk[0])
        self.assertFalse(line["start_inside"])
        self.assertAlmostEqual(line["inside_s"], 27.5)
        self.assertAlmostEqual(line["longest_run_s"], 27.5)
        self.assertAlmostEqual(line["twin_longest_hold_s"], 27.5)        # = the twin's own longest_hold
        self.assertAlmostEqual(line["observed_s"], 40.0)
        self.assertAlmostEqual(rec._sk_line(1, sk[1])["inside_s"], 40.0)
        other = MD.Recorder.__new__(MD.Recorder)
        other.env = SimpleNamespace(_jtwin=None, _journal_twin=reach_twin())
        self.assertIsNone(other._sk_start(0))                            # not station_keeping: no sk_dwell
        batch = rec._sk_batch()                                          # review ①: a batch gives the same numbers
        self.assertEqual((len(batch[0]), len(batch[1])), (2, 2))
        a, b = dict(sk[1]), dict(sk[1])
        rec._sk_update(1, a)
        rec._sk_update(1, b, batch)
        self.assertEqual(a, b)

    def test_recorder_copies_the_twin_once_per_control_step(self):
        """Review of 02377f2 (recommended ①): control() copies the twin's clock / inside flags from the device once
        per step for all rows, not twice per row."""
        with tempfile.TemporaryDirectory() as tmp:
            env = fake_env()
            env._jtwin = station_twin(n=2, stations=[(10.0, 0.0), (0.0, 0.0)])
            rec = MD.Recorder(env, Path(tmp) / MD.FILE_NAME)
            rec.reset([0, 1], [0, 0])
            self.assertTrue(all(row.get("sk") is not None for row in rec.rows.values()))
            calls = []
            real = rec._sk_batch
            rec._sk_batch = lambda: (calls.append(1), real())[1]
            for _ in range(3):
                rec.control(env.robot.data, 0.0)
            self.assertEqual(len(calls), 3)                              # one copy per step for both rows
            rec.close()

    def test_station_keeping_has_no_e6_dwell_item(self):
        """Review of 02377f2 (recommended ②): E6 dwell is docking's only (DWELL_E6_TASKS); station_keeping's 80 s goes
        to the report, never to an E6 item, even with dwell numbers in its episode lines."""
        self.assertEqual(C.DWELL_E6_TASKS, ("docking",))
        names = [r[0] for r in C.check(self.files(), "station_keeping", TREE, TIERS5)]
        self.assertFalse(any(n.startswith("E6") for n in names), names)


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

    def test_run20261211_01_episode_flags_a_validation_pause(self):
        """RUN20261211-01: an episode that ends while the A11 state is validating (a curriculum validation pause,
        stepped outside StepHold) is flagged 'validation': true; training episodes and an env without A11: false."""
        def drive(a11):
            def run(env, rec):
                if a11 is not None:
                    env._a11 = a11
                rec.done(0, "timeout")
                if a11 is not None:
                    a11.validating = False
                rec.done(1, "timeout")
            return [(x["env"], x["validation"]) for x in self.record(run) if x["kind"] == "episode"]

        self.assertEqual(drive(SimpleNamespace(validating=True, tiers5=True)), [(0, True), (1, False)])
        self.assertEqual(drive(None), [(0, False), (1, False)])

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
        # RUN20261211-04: no twin -> the explicit marker, never null
        self.assertEqual((head, ends), (None, [{"twin_deadline_s": "missing", "rule": "runtime_cap", "a11_lines": None,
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
