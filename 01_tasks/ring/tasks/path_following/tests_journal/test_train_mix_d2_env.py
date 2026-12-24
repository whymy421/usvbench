"""train_mix_d2 (GPT r1 item 4) on the REAL PathFollowingEnv (f3_fixtures stub DirectRLEnv), CPU: BlueBoat, mode-d1_d2
mixture (training_smoke seed 90001), state-anchored rule v4, referee v-next, staggered episode ends (1 .. 4 control
steps by row and episode). The checks are scripts/train_mix_d2_env_support.run_staggered (see the hazard_nav twin
test, tasks/hazard_nav/test_train_mix_d2_env.py). NOT covered on CPU: an SA release (GPU smoke).
Run: python -B tasks/path_following/tests_journal/test_train_mix_d2_env.py   (CPU, 1 thread)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["USVBENCH_SA_RULE"] = "state_anchored_v4"     # read at import (sa_hazard/core.py); campaign rule
os.environ["USVBENCH_REFEREE"] = "vnext"                 # journal_referee_vnext.REFEREE_ENV
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
import torch  # noqa: E402

torch.set_num_threads(1)
import f3_fixtures as F  # noqa: E402
import train_mix_d2_env_support as E  # noqa: E402
import ppo_training_record as R  # noqa: E402
import mix_d2_evidence as MD2E  # noqa: E402
import check_mix_d2_smoke as CHECK  # noqa: E402

TP = F.load("path_following.training_pool")
TH = F.load("_shared.training_hazards")
TM = F.load("_shared.conditions.training_mixture")
AC = F.load("_shared.conditions.appearing.config")
SAC = F.load("_shared.conditions.sa_hazard.core")
PAIRING = F.load("_shared.conditions.pairing")
MIXIN = F.load("_shared.journal_env_mixin")
REFEREE = F.load("_shared.journal_referee_vnext")
TASK, VESSEL, SEED, N, STEPS = "path_following", "blueboat_v2", 90001, 4, 60


import ppo_vnext_a11 as A11S  # noqa: E402   (the trainer's A11 env-cfg step, train_journal_ppo.py A11.configure)

# RUN20261210-02 finding A: the A11 block of the real D02 path_following trainings (42L2 .. 44L2 and 42M2 .. 44M2,
# d02s_config_pfmix.json args; = the 42L2 preflight's a11.switches / rw_terminal_dangerous / line_params /
# progress_gamma_tick), as A11.configure puts it on the env cfg
REAL_A11 = {"switches": {"budget_rule": "old", "curriculum": "off", "curriculum_promote_on": "success",
                         "decision_hz": 10, "dock_circle_rule": "old", "dock_curriculum": "off",
                         "dock_danger_by_stage": "off", "dock_promote_by": "training", "dock_promote_count": "journal",
                         "dock_promote_on": "on_time", "dock_top_mix": "mixed", "gamma_rule": "vnext",
                         "mixture_exceptions": "old", "obs_clock": "on", "obs_dock_motion": "off", "obs_frames": 1,
                         "obs_frames_reproject": "interp_fill", "obs_line": "on", "obs_sk_timer": "off",
                         "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed", "rw_astern": "vnext",
                         "rw_astern_event": "vnext", "rw_circle": "on", "rw_dock_bowl": "off", "rw_dock_entry": "off",
                         "rw_dock_hold": "off", "rw_dock_r1": "off", "rw_line": "on", "rw_obstacle": "vnext",
                         "rw_offline": "off", "rw_progress_amp": "old", "rw_progress_clawback": "off",
                         "rw_scale": "old", "rw_sk_window": "off", "rw_terminal": "tiers5", "rw_time_cost": "vnext"},
            "rw_terminal_dangerous": 60.0,
            "line_params": {"back_in": "0.5", "back_max": "20", "back_out": "0.75", "off_cap": "6", "off_rate": "0.2",
                            "per_m": "0.5", "start_off": "0.2"},
            "progress_gamma_tick": 0.99997161675667}


def build(rule=SAC.RULE_VERSION, n=N, a11=None):
    m = TM.TrainingMixture(seed=SEED, task=TASK, vessel=VESSEL, appearing_wired=TASK in AC.WIRED_TASKS,
                           purpose="training_smoke", mode="d1_d2", hazard_rule=rule)
    _, _, templates = F.env_modules()
    cfg = templates.PathFollowingBlueBoatJournalEnvCfg()
    cfg.scene.num_envs = n
    cfg.visual.enable_water = False
    cfg.visual.enable_waypoint_markers = False
    cfg.visual.enable_path_line = False
    resolved = F.journal_config.resolve_journal_conditions(presets=m.required_tokens(), seed=m.seed)
    F.journal_config.apply_journal_conditions(cfg, resolved)
    templates.journal_validate(cfg)
    pools = TP.training_pools(cfg, m, cache=TH.TrainingHazardCache(), purpose=m.purpose)
    cfg.journal_d7_pool, cfg.journal_appearing_pool = pools["d7"], pools["appearing"]
    cfg.journal_training_mixture = m
    A11S.configure(cfg, a11)                                 # no-op without the block (as the trainer)
    return m, F.make_env(cfg)


class TrainMixD2PathFollowingEnv(unittest.TestCase):
    def test_path_following(self):
        self.assertEqual((SAC.RULE_VERSION, REFEREE.selected_referee()), ("state_anchored_v4", "vnext"))
        m, env = build()
        with tempfile.TemporaryDirectory() as tmp:                # GPT r2 item 4: the smoke evidence recorder
            path = Path(tmp) / MD2E.FILE_NAME
            MD2E.attach(E.attach_stub_physx_view(env, rigid=True), path,     # RUN20261210-01: the boat's view
                        code_tree_sha256=E.TEST_TREE)
            out = E.run_staggered(self, env, m, env._journal_oracle.deadline, pairing=PAIRING, record_module=R,
                                  steps=STEPS, control_dt=F.plans.CONTROL_DT_S, mixin_module=MIXIN)
            print("checker on the staggered run:", E.check_evidence(self, env, m, path, out, CHECK))
        print("\n%s: %d finished episodes, %d with a D2 hazard, %d wave spawns (%d on the D2 sea); seen %s\n"
              "delivery (assigned, unavailable, released) %s"
              % (TASK, out["finished"], out["d2_hazard_episodes"], out["spawn_rows"], out["spawn_d2_rows"],
                 out["seen"], {k: (v["assigned"], v["unavailable"], v["released"])
                               for k, v in sorted(out["delivery"].items())}))
        self.assertGreaterEqual(out["finished"], 60)
        self.assertGreaterEqual(out["d2_hazard_episodes"], 1)
        self.assertGreaterEqual(out["spawn_d2_rows"], 1)
        self.assertTrue({1, 2} <= {k for name, k in out["seen"] if name != "calm"})
        self.assertTrue(any(k.endswith("@D2") for k in out["delivery"]))

    def test_run20261210_02_real_a11_park_ends_every_class_at_its_tiers5_deadline(self):
        """RUN20261210-02 finding A on the real env: with the real trainings' A11 block, a parked boat's episode ends by
        time at the first control tick at or after ITS class's extreme time (a11_family.reset_rows -> the twin's
        deadline), well before the v-next runtime cap; the recorder carries that deadline, and the checker passes E3
        under --deadline-rule a11_tiers5 and fails it under runtime_cap (the r7 expectation). GPT r8: the extreme
        times are re-derived by the checker from the pinned table; the run is a training-marked file stepped through
        the trainer's real StepHold and TerminalGuard, whose TIMEOUT -> terminated counts equal the evidence's.
        Coordinator decision (a): the per-class deadline ends come from a PARK probe file, so E3 is judged on this
        training file plus the same real ends written as a park probe (header meta.probe = park, another run id); the
        training file alone (no probe) and the park file alone (no training file) fail."""
        import math
        n = 12
        before = os.environ.get("USVBENCH_PATH_LINE_RULE")
        os.environ["USVBENCH_PATH_LINE_RULE"] = "line90_2m"     # the trainings' env_train (read at env construction)
        try:
            m, env = build(n=n, a11=REAL_A11)
        finally:
            if before is None:
                os.environ.pop("USVBENCH_PATH_LINE_RULE")
            else:
                os.environ["USVBENCH_PATH_LINE_RULE"] = before
        self.assertIsNotNone(env._journal_oracle.line)
        self.assertIsNotNone(env._a11)
        self.assertTrue(env._a11.tiers5 and env._a11.uncapped)
        dt = F.plans.CONTROL_DT_S
        hold_ticks = int(round(1.0 / (REAL_A11["switches"]["decision_hz"] * dt)))      # 6 (10 Hz decisions)
        ref, why = CHECK.reference(TASK, VESSEL)                  # GPT r8 item 1: the checker's own table
        self.assertIsNone(why)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / MD2E.FILE_NAME
            # GPT r8 notes: a TRAINING-marked file (meta.probe null, as train_journal_ppo writes it), stepped through
            # the trainer's real A11 StepHold (10 Hz hold, TIMEOUT -> terminated) and tiers5 TerminalGuard
            rec = MD2E.attach(E.attach_stub_physx_view(env, rigid=True), path, code_tree_sha256=E.TEST_TREE,
                              meta={"purpose": "training_smoke", "probe": None})
            env.reset()
            first = env._journal_oracle.deadline.clone()
            for i in range(n):                                     # the twin runs A11's deadline, not the cap
                self.assertAlmostEqual(float(first[i]), float(env._a11.deadline[i]), places=9)
                self.assertLess(float(first[i]) + 1.0, env.journal_runtime_caps[i]["runtime_cap_s"])
            wrapped = SimpleNamespace(step=env.step)
            hold = A11S.StepHold(wrapped, env, {"hold_ticks": hold_ticks, "switches": REAL_A11["switches"]}, 0.99)
            agent = SimpleNamespace(_time_limit_bootstrap=False, record_transition=lambda **kw: None)
            guard = A11S.TerminalGuard(env).attach(agent)
            macro = int(math.ceil(float(first.max()) / (dt * hold_ticks))) + 2
            space = getattr(env, "single_action_space", None)
            dim = int(space.shape[0]) if getattr(space, "shape", None) else 2
            for _ in range(macro):                                 # park: zero command (mix_d2_evidence.probe)
                out = wrapped.step(torch.zeros((n, dim)))
                agent.record_transition(terminated=out[2], truncated=out[3])
            rec.close()
            lines = [json.loads(x) for x in path.read_text(encoding="ascii").splitlines()]
            self.assertEqual(lines[0]["a11"]["switches"]["rw_terminal"], "tiers5")
            self.assertEqual(lines[0]["referee_inputs"], {
                "kext_table_sha256": CHECK.KEXT_TABLE_SHA256, "a11_kext_table_sha256": CHECK.KEXT_TABLE_SHA256,
                "u_top_mps": CHECK.U_TOP_MPS[VESSEL], "dwell_s": 0.0, "runtime_margin": CHECK.RUNTIME_MARGIN})
            ends = [x for x in lines if x["kind"] == "episode" and x["episode"] == 0]
            timeouts = [x for x in ends if x["termination"] == "timeout"]
            all_timeouts = [x for x in lines if x["kind"] == "episode" and x["termination"] == "timeout"]
            print("\nreal-A11 park: %d first episodes ended (%s), classes %s" % (
                len(ends), sorted({x["termination"] for x in ends}),
                sorted({(x["component"], x["level"]) for x in timeouts})))
            self.assertGreaterEqual(len(timeouts), n // 2)
            for x in all_timeouts:
                limit, why = CHECK.expected_deadline(x, "a11_tiers5", dt, ref)
                self.assertIsNone(why, x)
                self.assertLessEqual(abs(x["elapsed_s"] - limit), dt + 1e-6, x)
                self.assertLess(limit + 1.0, x["runtime_cap"]["runtime_cap_s"], x)
                self.assertIs(x["line_short"], None if env._journal_oracle.line is None else False)
            self.assertEqual({x["level"] for x in timeouts} & {0, 1, 2}, {x["level"] for x in timeouts})
            # the PPO-side conversion the trainer records in ppo_fix.json (fix['a11_vnext'] = Installed.summary; its
            # step / terminal_guard parts are the real StepHold / TerminalGuard summaries of this run; consistent is
            # the fixture's: Installed.problems() needs the trainer's agent)
            step, gsum = hold.summary(), guard.summary()
            print("StepHold %s; guard %s" % ({k: step[k] for k in ("macro_steps", "mid_hold_ends",
                                                                    "timeouts_moved_to_terminated")},
                                             {k: gsum[k] for k in ("done_rows", "extreme_time_end_rows",
                                                                   "mismatches")}))
            self.assertEqual(step["timeouts_moved_to_terminated"], gsum["extreme_time_end_rows"])
            self.assertEqual(gsum["extreme_time_end_rows"], len(all_timeouts))
            self.assertEqual((gsum["mismatches"], step["episodes_started_and_ended_inside_one_hold"]), (0, 0))
            fix = {"a11_vnext": {"consistent": True, "problems": [],
                                 "block": {"switches": REAL_A11["switches"], "hold_ticks": hold_ticks,
                                           "control_hz": int(round(1.0 / dt))},
                                 "step": step, "terminal_guard": gsum}}
            (Path(tmp) / "ppo_fix.json").write_text(json.dumps(fix), encoding="utf-8")
            # decision (a): the same real ends as a park probe file (another run id, no ppo_fix.json)
            park = Path(tmp) / "park" / MD2E.FILE_NAME
            park.parent.mkdir()
            head = dict(lines[0], meta={"purpose": "training_smoke", "probe": {"driver": "park", "steps": macro}})
            park.write_text("".join(json.dumps(dict(x, run=str(x.get("run")) + "-park")) + "\n"
                                    for x in [head] + lines[1:]), encoding="ascii")

            def e3(paths, rule="a11_tiers5"):
                got = {name: (ok, detail) for name, ok, detail in CHECK.check(CHECK.load(paths), TASK, E.TEST_TREE,
                                                                               rule)}
                return got["E0 integrity"][0], got["E3 timeout_d2"]
            ok = {rule: e3([path, park], rule) for rule in ("a11_tiers5", "runtime_cap")}
            print("checker E3 (training + park): tiers5 %s, runtime_cap %s" % (ok["a11_tiers5"][1][0],
                                                                              ok["runtime_cap"][1][0]))
            self.assertTrue(ok["a11_tiers5"][0])
            self.assertFalse(ok["runtime_cap"][1][0])
            classes = {x["level"] for x in all_timeouts}
            self.assertIs(ok["a11_tiers5"][1][0], classes >= {0, 1, 2}, (classes, ok["a11_tiers5"][1][1]))
            if classes >= {0, 1, 2}:
                alone = e3([path])                                          # the training file alone: no probe
                self.assertFalse(alone[1][0])
                self.assertIn("missing ['calm', 'D1', 'D2']", alone[1][1])
                alone = e3([park])                                          # the park file alone: no training file
                self.assertFalse(alone[1][0])
                self.assertIn("no training-smoke file", alone[1][1])
                fix["a11_vnext"]["terminal_guard"]["mismatches"] = 1          # the guard's word is required
                (Path(tmp) / "ppo_fix.json").write_text(json.dumps(fix), encoding="utf-8")
                self.assertFalse(e3([path, park])[1][0])

    def test_delivery_ledger_counts_every_release_once(self):
        """GPT r2 item 2: a channel that released is `released` however its episode ends: still running at the
        snapshot (budget cut-off), done, or aborted by a manual reset; each release counted exactly once. The other
        states stay for channels that did not release."""
        from types import SimpleNamespace

        def row(family, released=False, na=None):
            return {"channels": [{"family": family, "dose": 2, "na": na, "released": released}]}

        book = {}
        rows = {0: row("dynamic", released=True),               # released, still running
                1: row("dynamic", released=True),               # released, then aborted
                2: row("appearing"),                            # not released, aborted
                3: row("appearing"),                            # not released, done
                4: row("dynamic", na="beyond_sensing_range"),   # unavailable
                5: row("dynamic"),                              # running, not released
                6: row("appearing", released=True)}             # released, done
        for r in rows.values():
            MIXIN._sa_delivery_assign(book, r)
        env = SimpleNamespace(_sa_delivery=book, _sa_bridge=SimpleNamespace(rows=rows))
        snapshot = MIXIN.JournalEnvMixin.journal_sa_delivery
        MIXIN._sa_delivery_finish(book, rows[1], "aborted")
        MIXIN._sa_delivery_finish(book, rows[2], "aborted")
        MIXIN._sa_delivery_finish(book, rows[3], "finished")
        MIXIN._sa_delivery_finish(book, rows[6], "finished")
        MIXIN._sa_delivery_finish(book, rows[6], "finished")    # a second end of the same row counts nothing
        got = snapshot(env)
        want = {"dynamic@D2": dict(assigned=4, unavailable=1, available=3, released=2, not_released=0, aborted=0,
                                   open=1),
                "appearing@D2": dict(assigned=3, unavailable=0, available=3, released=1, not_released=1,
                                     aborted=1, open=0)}
        for key, values in want.items():
            self.assertEqual({k: got[key][k] for k in values}, values, key)
        self.assertEqual(got["dynamic@D2"]["unavailable_reasons"], {"beyond_sensing_range": 1})
        self.assertEqual(snapshot(env), got)                     # a snapshot changes nothing
        MIXIN._sa_delivery_finish(book, rows[0], "finished")     # the running release ends: still counted once
        MIXIN._sa_delivery_finish(book, rows[5], "aborted")
        after = snapshot(env)["dynamic@D2"]
        self.assertEqual((after["released"], after["aborted"], after["open"]), (2, 1, 0))

    def test_mixture_naming_another_sa_rule_is_refused_at_reset(self):
        """GPT r1 item 2: the mixture's hazard_rule (stamped, in the digest) must be the rule this process runs."""
        other = [r for r in SAC.RULE_VERSIONS if r != SAC.RULE_VERSION][0]
        _, env = build(other)
        with self.assertRaises(ValueError):
            env.reset()


if __name__ == "__main__":
    unittest.main(verbosity=2)
