"""train_mix_d2 (GPT r1 item 4): CPU checks of a mode-d1_d2 training mixture on a REAL journal env (the families'
stub DirectRLEnv: hazard_nav journal_test_support, path_following f3_fixtures). Shared by
tasks/hazard_nav/test_train_mix_d2_env.py and tasks/path_following/tests_journal/test_train_mix_d2_env.py.

``run_staggered`` steps the env with per-row episode lengths that differ by row and episode (1 .. 4 control steps,
so D1, D2 and calm rows reset next to each other at different ticks) and checks at every reset / finished episode:

* the condition layer runs the mixture's (component, dose) of the episode (TrainingMixture.component / _level);
* the SA bridge row carries exactly the mixture's hazard channels at the mixture's dose (D2 slots at D2);
* the referee v-next runtime deadline was computed from the episode's (component, dose) label (``<comp>_D<k>``);
* the wave-following spawn ran on exactly the rows whose waves gate is on, with the episode's wave field (a level-2
  row: the D2 realisation of the level-2 sea, Hs = the D2 preset);
* the finished episode's latched condition stamp names that component and dose, its scenario hashes recompute from
  the stamp, and a level-2 row's effective parameters carry the D2 value of its axis;
* the finished episode's SA stamp carries the assigned dose; the delivery book obeys its identities and its assigned
  counts equal the layer's assigned starts per hazard "<suite>@D<dose>"; ppo_training_record.check_mixture_d1_d2
  accepts the stamp built from them.
Pure test support (imports torch only through the env)."""
from __future__ import annotations

import json


class SpawnSpy:
    """Wraps wave_spawn.wave_following_root_state of the env's mixin module: the rows and wave rows it was given."""

    def __init__(self, mixin_module):
        self.module = mixin_module.wave_spawn
        self.real = self.module.wave_following_root_state
        self.calls = []

    def __enter__(self):
        def spy(waves, profile, pose, vel, origins, device_ids):
            ids = [int(i) for i in device_ids.detach().to("cpu").tolist()]
            self.calls.append((ids, {i: waves.amplitude[i].detach().clone() for i in ids}))
            return self.real(waves, profile, pose, vel, origins, device_ids)
        self.module.wave_following_root_state = spy
        return self

    def __exit__(self, *exc):
        self.module.wave_following_root_state = self.real


def expected_channels(m, env_id, episode):
    out = []
    for fam in ("dynamic", "appearing"):
        if fam == "appearing" and not m.appearing_wired:
            continue
        dose = int(m.hazard_dose(fam, env_id, episode))
        if dose > 0:
            out.append((fam, dose))
    return out


def run_staggered(test, env, m, deadline, *, pairing, record_module, steps, control_dt, mixin_module,
                  referee_vnext=True):
    """Drive ``env`` (already built with mixture ``m``; ``deadline`` = the env's twin / oracle deadline tensor) for
    ``steps`` control steps with staggered episode ends; returns a summary dict (for the test's print)."""
    import torch
    layer, bridge = env._conditions, env._sa_bridge
    test.assertIsNotNone(bridge, "the training stack must run the state-anchored hazards")
    n = int(env.num_envs)
    seen, finished, d2_hazard_checked, spawn_rows = set(), 0, 0, 0
    spawn_d2 = [0]
    episode = [0] * n
    nxt = [1 + i % 4 for i in range(n)]

    def check_new(i, k, spy_calls):
        name, level = layer.training_component(i), layer.training_component_level(i)
        test.assertEqual((name, level), (m.component(i, k), m.component_level(i, k)), (i, k))
        seen.add((name, level))
        row = bridge.rows[i]
        test.assertEqual([(c["family"], c["dose"]) for c in row["channels"]], expected_channels(m, i, k), (i, k))
        if referee_vnext:
            cap = env.journal_runtime_caps[i]
            test.assertEqual(cap["components"], [] if name == "calm" else ["%s_D%d" % (name, level)], (i, k))
        spawned = {r: amp for ids, rows in spy_calls for r, amp in rows.items()}
        waves_on = bool(layer._gates["waves"][i])
        test.assertEqual(i in spawned, waves_on, (i, k, name))
        if waves_on:
            test.assertTrue(torch.equal(spawned[i], layer.sea.amplitude[i]), (i, k))
            if level == 2:
                test.assertTrue(torch.equal(spawned[i], layer._sea2.amplitude[i]), (i, k))
                spawn_d2[0] += 1
        return waves_on

    with SpawnSpy(mixin_module) as spy:
        env.reset()
        for i in range(n):
            spawn_rows += int(check_new(i, 0, spy.calls))
        for step in range(1, steps + 1):
            due = [i for i in range(n) if nxt[i] == step]
            for i in due:
                deadline[i] = (env.episode_length_buf[i].to(torch.float64) + 1) * control_dt
            spy.calls.clear()
            env.step(torch.zeros((n, 2), dtype=torch.float32))
            for i in range(n):
                k = int(layer.episode_index[i])
                if k == episode[i]:
                    continue
                test.assertEqual(k, episode[i] + 1, (i, step))
                test.assertIn(i, due, (i, step))
                stamp = env.episode_conditions[i]                    # the finished episode's latch
                tmb = stamp["runtime"]["training_mixture"]
                prev = episode[i]
                test.assertEqual((tmb["component"], tmb["level"]),
                                 (m.component(i, prev), m.component_level(i, prev)), (i, prev))
                test.assertEqual(tmb["mode"], m.mode)
                hashes = env.episode_scenario_hashes[i]
                for key, value in pairing.condition_primitive_hashes(json.loads(json.dumps(stamp))).items():
                    test.assertEqual(hashes[key], value, (i, prev, key))
                if tmb["component"] == "waves":                   # the episode ran (and stamps) the slot's sea
                    want = layer._cfg2.waves.hs_m if tmb["level"] == 2 else layer.cfg.waves.hs_m
                    test.assertEqual(stamp["runtime"]["waves"]["hs_m"], want, (i, prev, tmb["level"]))
                if tmb["level"] == 2 and tmb["gates_level2"]:
                    gate = tmb["gates_level2"][0]
                    block, field = {"waves": ("waves", "hs_m"), "wind": ("wind", "u10_mps"),
                                    "current": ("current", "speed_mps")}.get(gate, (None, None))
                    if block is not None:
                        test.assertEqual(tmb["effective_parameters"][block][field],
                                         getattr(getattr(layer._cfg2, block), field), (i, prev, gate))
                sa = env.episode_sa_hazards[i]
                test.assertEqual([(c["family"], c["dose"]) for c in sa["channels"]],
                                 expected_channels(m, i, prev), (i, prev))
                if any(d == 2 for _, d in expected_channels(m, i, prev)):
                    d2_hazard_checked += 1
                finished += 1
                episode[i] = k
                nxt[i] = step + 1 + (i + k) % 4
                spawn_rows += int(check_new(i, k, spy.calls))
    delivery = env.journal_sa_delivery()
    levels = layer.training_mixture_level_counts()
    counts = layer.training_mixture_counts()
    test.assertIsNotNone(delivery)
    for key, entry in delivery.items():
        test.assertEqual(entry["assigned"], levels.get(key, 0), key)
        test.assertEqual(entry["assigned"], entry["unavailable"] + entry["available"], key)
        test.assertEqual(entry["available"], entry["released"] + entry["not_released"] + entry["aborted"]
                         + entry["open"], key)
    hazard_levels = {k: v for k, v in levels.items() if k.split("@")[0] in ("dynamic", "appearing")}
    test.assertEqual(set(delivery), set(hazard_levels))
    stamp = json.loads(json.dumps(m.stamp(counts, levels, delivery)))
    test.assertTrue(record_module.check_mixture_d1_d2(stamp, {"rule": m.hazard_rule}))
    broken = json.loads(json.dumps(stamp))
    key = sorted(broken["realised_hazard_delivery"])[0]
    broken["realised_hazard_delivery"][key]["assigned"] += 1
    with test.assertRaises(record_module.RecordError):
        record_module.check_mixture_d1_d2(broken, {"rule": m.hazard_rule})
    return {"finished": finished, "seen": sorted(seen), "d2_hazard_episodes": d2_hazard_checked,
            "spawn_rows": spawn_rows, "spawn_d2_rows": spawn_d2[0], "delivery": delivery}


TEST_TREE = "0123456789abcdef" * 4          # the code-tree digest the CPU env tests record / expect (GPT r4)


class StubPhysxView:
    """GPT r5: stands in for Isaac Lab's ``robot.root_physx_view`` on the CPU stub engine. The stub integrates the
    root state itself (journal_test_support.FakeRobot.integrate replaces robot.data's pose every physics step), so
    after a step that pose IS the stub's physics state; returned as PhysX does: [x, y, z, qx, qy, qz, qw]."""

    def __init__(self, robot):
        self.robot = robot

    def get_root_transforms(self):          # an Articulation's physx ArticulationView
        return _stub_physx_rows(self.robot)


class StubRigidBodyView:
    """RUN20261210-01: the boat is an Isaac Lab RigidObject on the GPU box; its ``root_physx_view`` is a physx
    RigidBodyView, which has ``get_transforms`` and NO ``get_root_transforms``. Same rows as StubPhysxView."""

    def __init__(self, robot):
        self.robot = robot

    def get_transforms(self):
        return _stub_physx_rows(self.robot)


def _stub_physx_rows(robot):
    import torch
    pose = robot.data.root_link_pose_w                  # (w, x, y, z) -> PhysX's (x, y, z, w)
    return torch.cat((pose[:, :3], pose[:, 4:7], pose[:, 3:4]), -1)


def attach_stub_physx_view(env, rigid=False):
    env.robot.root_physx_view = (StubRigidBodyView if rigid else StubPhysxView)(env.robot)
    return env


def expected_physx_source(env, checker):
    """The ``physx_source`` the recorder must name for the stub view attached to ``env``."""
    rigid = isinstance(env.robot.root_physx_view, StubRigidBodyView)
    return checker.PHYSX_SOURCE_RIGID if rigid else checker.PHYSX_SOURCE


def check_evidence(test, env, m, path, summary, checker):
    """GPT r2 item 4: the evidence file a recorder (scripts/mix_d2_evidence.py) wrote during ``run_staggered`` agrees
    with what run_staggered checked; the checker reads it (E0, E1 pass; the forced deadlines end episodes off the
    runtime cap, so E3 must FAIL; no release on the stub, so E4 must FAIL)."""
    env._mix_d2_evidence.close()
    lines = [json.loads(x) for x in path.read_text(encoding="ascii").splitlines()]
    kinds = [x["kind"] for x in lines]
    test.assertEqual((kinds[0], kinds[-1]), ("header", "end"))
    head = lines[0]
    test.assertEqual((head["mode"], head["hazard_rule"], head["sa_rule"], head["referee"]),
                     ("d1_d2", m.hazard_rule, m.hazard_rule, "vnext"))
    episodes = [x for x in lines if x["kind"] == "episode"]
    spawns = [x for x in lines if x["kind"] == "spawn"]
    unstepped = [x for x in lines if x["kind"] == "spawn_unstepped"]       # reset at the very end of the run
    test.assertEqual(len(episodes), summary["finished"])
    test.assertEqual(len(spawns) + len(unstepped), summary["spawn_rows"])
    test.assertEqual(sum(x["waves_level"] == 2 for x in spawns + unstepped), summary["spawn_d2_rows"])
    for x in episodes:
        test.assertEqual((x["component"], x["level"]), (m.component(x["env"], x["episode"]),
                                                       m.component_level(x["env"], x["episode"])), x)
        test.assertEqual(x["runtime_cap"]["components"],
                         [] if x["component"] == "calm" else ["%s_D%d" % (x["component"], x["level"])])
        test.assertEqual([(c["family"], c["dose"]) for c in x["sa_channels"]],
                         expected_channels(m, x["env"], x["episode"]))
    test.assertEqual({x["run"] for x in lines}, {head["run"]})
    test.assertEqual((head["code_tree_sha256"], head["vessel"]), (TEST_TREE, "blueboat_v2"))
    for x in spawns:
        preset = (env._conditions._cfg2 if x["waves_level"] == 2 else env._conditions.cfg).waves.hs_m
        test.assertEqual(x["hs_preset_m"], preset)
        test.assertLess(abs(x["hs_realised_m"] - preset), 0.25 * preset)      # the row's own sea, sampled
        # GPT r5: the stub's physics height after the first control step's physics ticks (decimation of them)
        test.assertEqual((x["physx_source"], x["physx_ticks"]),
                         (expected_physx_source(env, checker), int(env.cfg.decimation)))
        moved = x["vz_written_mps"] * x["physx_ticks"] * float(env.cfg.sim.dt)
        test.assertLess(abs(x["z_physx_m"] - (x["z_written_m"] + moved)), checker.SPAWN_STEP_TOL_M)
        # the spawn added exactly the footprint-filtered elevation the recorder sampled itself (GPT r3 item 4)
        test.assertLess(abs((x["z_written_m"] - x["z_calm_m"]) - x["eta_filtered_m"]), 1e-6)
    test.assertEqual(lines[-1]["delivery"], summary["delivery"])
    # RUN20261210-02: the stub env runs no A11 (its header says so), so its deadline rule is the runtime cap
    test.assertIsNone(head["a11"])
    results = dict((name, ok) for name, ok, _ in
                   checker.check(checker.load([path]), env.cfg.journal_task, TEST_TREE, "runtime_cap"))
    test.assertTrue(results["E0 integrity"] and results["E1 spawn_d2"], results)
    test.assertFalse(results["E3 timeout_d2"], results)
    test.assertFalse(any(ok for name, ok in results.items() if name.startswith("E4")), results)
    return results
