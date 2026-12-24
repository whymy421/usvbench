# RESULT train_mix_d2: opt-in training mixture "calm 30 % / single-suite D1 35 % / single-suite D2 35 %"

Branch `train_mix_d2`, based on 463a64f. The default (`mode="d1"`, CLI `--mixture-mode d1`, the default) is
unchanged. Proof is in the golden snapshot and in a side-by-side run against 463a64f; see section 5.

## 1. The switch

New CLI flag on `scripts/train_journal_ppo.py`: `--mixture-mode d1|d1_d2` (default `d1`).
- In mode `d1_d2`, `--calm-slots` defaults to 6 of 20 when appearing is wired and 5 of 17 when it is not.
- An explicit `--calm-slots K` overrides that default.
- Campaign runs need `USVBENCH_SA_RULE=state_anchored_v4` set, as before (scripts/sa_rule_policy.py).

(a) path_following, BlueBoat:

    USVBENCH_SA_RULE=state_anchored_v4 python -B scripts/train_journal_ppo.py --task journal:path_following \
        --vessel blueboat --training-seed <SEED> --mixture-mode d1_d2 --out <NEW_DIR> [usual flags, --headless]

(b) hazard_nav iceberg / forced_crossing, BlueBoat:

    USVBENCH_SA_RULE=state_anchored_v4 python -B scripts/train_journal_ppo.py --task journal:iceberg \
        --vessel blueboat --training-seed <SEED> --mixture-mode d1_d2 --out <NEW_DIR> [usual flags]
    USVBENCH_SA_RULE=state_anchored_v4 python -B scripts/train_journal_ppo.py --task journal:forced_crossing \
        --vessel blueboat --training-seed <SEED> --mixture-mode d1_d2 --out <NEW_DIR> [usual flags]

Python level: `TrainingMixture(..., mode="d1_d2", hazard_rule=<the process's USVBENCH_SA_RULE>)` (hazard_rule
added in GPT r1, section 7; the entry point fills it from the adopted SA rule). The env cfg field stays
`cfg.journal_training_mixture`, and the condition layer reads the mode from the mixture.

### Dry-run checks (CPU)

`--dry-run --purpose training_smoke --training-seed 90001` passed preflight with `--mixture-mode d1_d2` on:
- path_following, BlueBoat (Isaac-USV-PathFollow-BlueBoat-Journal-Direct-v1)
- iceberg, BlueBoat (Isaac-USV-Iceberg-BlueBoat-Journal-Direct-v1)
- forced_crossing, BlueBoat (Isaac-USV-HazardCross-BlueBoat-Journal-Direct-v1)

In each of these plans:
- `calm_slots` = 6, `block_length` = 20.
- `mixture.mode` = `d1_d2`.
- `admission_d2.stack_tokens` lists all 13 axes at D2.

moving_basin, BlueBoat, with `d1_d2` is REFUSED (exit 2); see section 3.

The default dry run (path_following, BlueBoat) gives:
- no `mixture_mode` key and no `admission_d2` key;
- `calm_slots` = 3;
- a mixture stamp and digest byte-equal to those 463a64f computes for the same arguments.

## 2. Design choices (decided here, as asked)

### Block layout
- Each block is `calm_slots` calm slots plus one D1 slot and one D2 slot of every mixture suite. The order is a
  keyed Fisher-Yates permutation.
- The keys use new stream groups `train.mix.d1d2/1` and `train.mix.d1d2.axis/1.<suite>.D<k>`. No d1-mode key is
  reused. Sampler protocol: `usvbench.training_mixture.block_balanced_d1_d2/1`.
- Block sizes and shares:
  - 7 suites (appearing wired): 6 + 7 + 7 = 20, exactly 30 / 35 / 35 %.
  - 6 suites: 5 + 6 + 6 = 17, which is 29.4 / 35.3 / 35.3 % (project-lead approved).
- Default calm slots are set by `D1_D2_CALM_SLOTS` and `default_calm_slots()` (training_mixture.py:126, 161).
- The component of (seed, env, episode) is a pure function of the key, so it does not depend on reset order,
  policy, timing or global RNGs.

### Sub-axes
- Actuator and perception sub-axes are cycled exactly as in mode d1 (one keyed order of the 4 axes per cycle of 4
  blocks), separately for the D1 and the D2 slot.
- So per 4 blocks, each sub-axis gets exactly one D1 episode and one D2 episode.
- Code: `_slot_d1_d2`, training_mixture.py:369.

### Dose of a slot
`slot_dose(suite, k) = max(k, training_level(task, vessel, suite))` (training_mixture.py:274).
- The D1 slot is the J10 training dose. The D2 slot is the suite's evaluation D2 preset.
- Layer-suite D2 values come from `journal.<suite>[.<axis>].D2`:
  - waves: Hs 0.25 m
  - wind: U10 6 m/s
  - current: 0.5 m/s
  - actuator: cap 0.75, gain 0.85, lag 0.10 s, resistance 1.25
  - perception: noise 0.10 m, bias 0.20 m, latency 0.10 s (6 frames), dropout 0.30 s (18 frames)
- Hazard-suite D2 is dose 2 of the state-anchored (SA) rule.

### TRAINING_LEVEL_EXCEPTIONS
The exceptions are BlueBoat station_keeping dynamic and appearing, and BlueBoat docking appearing.
- These suites have no D1 by design, so their D1 slot takes the J10 dose, which is D2. Their D2 slot is also D2.
- The suite therefore trains at D2 in both of its slots. No slot is dropped and nothing trains above D2, so
  evaluation D3-D4 stay beyond the training range for every suite.
- With `exceptions_calm` (A11 answer 6), the exception's D1 slot is calm and its D2 slot stays D2.
- These rules are recorded in the stamp under `mixture_mode.slot_rule` and `exceptions_calm_rule`.
- Note from section 3: on BlueBoat docking and station_keeping the SA hazards are NA at D1-D4 anyway.

### Condition layer
The layer is still built with the D1 stack (`required_tokens`, unchanged; `check_layer_config` unchanged).
- At attach, mode d1_d2 derives the D2 config `layer_config_at(mixture, cfg, 2)` (training_mixture.py:654). It
  replaces every preset-owned field with the D2 preset value and validates the result with `resolve_v3`.
- `_gates` keeps its meaning (axis on, at any dose). The new `_gates2` marks the level-2 rows, a subset of the on
  rows. Level 2 is applied in every hook:
  - **Waves.** A second SeaState is built with the same band and grid; Hs is the only difference, and anything
    else fails closed. It has its own ScenarioRNG, reset in lockstep (same seed, env, episode), so a level-2 row
    gets exactly the draws of a D2-built layer. Its per-row tensors are copied into `self.sea` before
    `SpectralWaves.from_sea_state`. As a result `wave_source`, the wave-following spawn (`training_wave_rows`
    unchanged: the on rows), green water and the episode stamp all see the D2 field.
    Code: hydro_v2_layer.py:551-594, 674-681.
  - **Wind.** A second Wind (D2 U10, same keyed gust tapes) is reset and stepped in lockstep. Force and torque
    are selected per row, and the tick check covers both winds (hydro_v2_layer.py:692, 843-847, 1026-1028).
  - **Current.** Level-2 rows get the D2 speed (hydro_v2_layer.py:804).
  - **Actuator.** In `configure_runtime`, level-2 rows get the D2 cap, gain, lag and resistance. Gains use the
    same ordinal-paired one-sided rule, and the failing side is unchanged (hydro_v2_layer.py:752-764).
  - **Perception.** The degrader gets a second parameter set: noise sigma (same AR(1) recursion and tape), bias
    magnitude (same direction), and per-row latency and outage frames. The latency ring is widened to the larger
    latency + 1; the read slot is the same for any capacity above the latency. Code: perception_v3.py:179-227,
    272, 409-458, 511-522.
- Calm and hazard rows are the calm layer exactly, as before.

### Stamps
- **Mixture spec, stamp and digest.** In mode d1_d2 these add:
  - `mode`, `sampler`, `stream_groups`
  - `mixture_mode`: `slot_levels`, `slot_doses` per suite, `slot_tokens` D1/D2, `slot_preset_names` D1/D2,
    `slot_presets.D2` (full provenance and values), `level_weights`, the decision and rule text, and the default
    calm slots.
  - `presets`, which keeps the D1 records.
- All of these keys are absent in mode d1, so the old digest is unchanged.
- `stamp(counts, level_counts)` adds `realised_episode_starts_by_level` only when it is given. The training
  record passes the layer's `training_mixture_level_counts()`.
- **Episode stamp `training_mixture` block.** Adds `mode`, `level` and `gates_level2` (mode d1_d2 only). The
  per-row runtime values (waves hs and realisation, wind applied speed and gust, current speed, actuator,
  perception) are the D2 values on level-2 rows. The context gains `resolved_level2`.
- `certificate_stamp` still refuses whenever a mixture is attached.

### Referee label
- `journal_referee_vnext.episode_components` (:279) and `ppo_vnext_a11.components_for` (:566) labelled the
  episode's component with `mixture.level(suite)`. They now read `mixture.component_level(env, episode)`.
- In mode d1 this is the same value; the test checks it against the 463a64f golden.
- In mode d1_d2, D2 episodes are labelled D2, so k_extreme and the runtime deadline follow the dose actually run.
- No referee rule changed; only the mixture label it is given. Flagged for review.

### A11 validation stand-in
- `CalmMixture` also overrides `component_level` (0) and `gate_levels` (zeros) (a11_curriculum.py:405-411).
- The layer additionally ANDs the level-2 gates with the on gates.

### Hazards
- In training the SA bridge serves both hazard suites at each row's dose (`mixture.hazard_dose`, which returns 2
  on a D2 slot; journal_env_mixin.py:653-663). The training D7 pool is `sa_replaced`.
- The only route-anchored training hazard left is moving_basin dynamic. Its pool admits the training dose only.
  So:
  - `TrainingHazardGate.component_on` now raises on any dose other than 0 or the pool's level, rather than
    running a D2 slot as D0 (training_hazards.py:304-314). This never triggers in mode d1.
  - The entry point refuses `d1_d2` on a task whose dynamic suite is not SA, i.e. moving_basin
    (`d2_hazard_problem`, train_journal_ppo.py:1089).
- The entry point also resolves and admits the D2 slot stack (`mixture.slot_tokens(2)`; plan block
  `admission_d2`).

### Not split by level
Per-component training returns (`ReturnTracker`) are still keyed by component name only. Episode starts per level
are recorded.

## 3. Hazard pools at D2 per task

Rule state_anchored_v4. Training seed 90001, envs 0..63 x episodes 0..1 = 128 keys, speed multiple 1.0. Each key
was run through the bridge's reset-time NA logic:
- `na_reason` (sa_hazard/bridge.py:670)
- `dose_window` (sa_hazard/core.py:511)
- the real layout via the family admission inputs, as in `_journal_sa_inputs`

Scripts are outside the repo; the numbers are from the analysis run.

Keys served, D1 / D2:

| task | BlueBoat dynamic | BlueBoat appearing | WAM-V dynamic | WAM-V appearing |
|---|---|---|---|---|
| forced_crossing | 91 / 91 | 128 / 128 | 128 / 128 | 128 / 128 |
| iceberg | 79 / 79 | 128 / 128 | 128 / 128 | 128 / 128 |
| ring | 89 / 89 | 128 / 128 | 128 / 128 | 128 / 128 |
| path_following | 80 / 80 | 128 / 128 | 128 / 128 | 128 / 128 |
| path_hazard | 87 / 87 | 128 / 128 | 128 / 128 | 128 / 128 |
| harbour_mission | 93 / 93 | 128 / 128 | 128 / 128 | 128 / 128 |
| docking | 0 / 0 | 0 / 0 | 0 / 76 | 71 / 128 |
| station_keeping | 0 / 0 | 0 / 0 | 0 / 86 | 128 / 128 |
| moving_basin | route-anchored, D1 only: d1_d2 REFUSED | 128 / 128 | same | UNVERIFIED (analysis timed out) |

- D2 is never less available than D1. D2 needs a shorter remaining route and a shorter release range.
- **BlueBoat dynamic, route tasks.** The missing keys are head_on: the release range at D1 (49.4 m) and at D2
  (37.2 m) is beyond the 30 m ray range, so `beyond_sensing_range`. This holds equally in mode d1 today.
- **D2 unavailable, BlueBoat docking and BlueBoat station_keeping.** Both hazards are NA at D1, D2, D3 and D4
  (route too short, plus head_on out of range). These are the J10 exception tasks. Their hazard slots run with
  the SA channel marked NA by design, i.e. no hazard, exactly as their D1/J10 slots do in mode d1 today.
- **WAM-V docking and station_keeping.** D2 serves more keys than D1.

UNVERIFIED in this analysis:
- one seed only;
- the v3 rule was not run;
- the route tasks used the polyline `l_ref` fallback, not each family's own route length (cut-off-sensitive
  cases can move);
- release failures at run time (motion and validity gates) need the simulator.

## 4. Changes per file

- `tasks/_shared/conditions/training_mixture.py`:
  - mode field, constants, `default_calm_slots`
  - `slot_levels`, `slot_dose`, `level_weights`, `slot_tokens`, `_slot_d1_d2`, `component_level`, `gate_levels`
  - mode branches in `component`, `gates`, `hazard_dose`, `block_slots`, `block_length`, `weights`
  - `preset_records` / `preset_names` take a slot
  - spec `mode` blocks, `stamp(level_counts)`, `layer_config_at`
  - the default path is untouched or provably identical (golden)
- `tasks/_shared/conditions/hydro_v2_layer.py`: level-2 config, gates, sea, scenario mirror and wind; level-2
  selection in waves, wind, current, actuator and perception; stamps, context, level counts.
- `tasks/_shared/conditions/perception_v3.py`: level-2 parameters and rows in the gated degrader, episode
  parameters.
- `tasks/_shared/a11_curriculum.py`: CalmMixture `component_level` / `gate_levels`.
- `tasks/_shared/journal_referee_vnext.py`, `tasks/_shared/ppo_vnext_a11.py`: component label read through
  `component_level` (1 line each).
- `tasks/_shared/training_hazards.py`: fail closed on a dose the route-anchored pool cannot serve.
- `scripts/train_journal_ppo.py`: `--mixture-mode`; `--calm-slots` default resolved per mode; D2 stack admission;
  `d2_hazard_problem`; mode in the run rebuild; level counts in the record.
- `scripts/ppo_training_record.py`: `recompute_mixture_digest` passes `mode`.
- Tests:
  - `tasks/_shared/conditions/tests/mixture_golden.py` and `fixtures/training_mixture_golden_463a64f.json` (golden
    written from the UNMODIFIED tree; first commit)
  - `tasks/_shared/conditions/tests/test_training_mixture_d1_d2.py` (new, 24 tests)

## 5. Tests

All runs were CPU only:
- BelowNormal priority, affinity cores 16-31.
- One process at a time per run, each with a timeout of at most 1800 s.
- Run from the repo root, e.g. `python -B tasks/_shared/conditions/tests/test_training_mixture_d1_d2.py`.

None of these tests needs a GPU or Isaac Sim. The real-environment training path does need Isaac Sim, and it was
not run (section 6).

### New file `test_training_mixture_d1_d2.py`: 24 tests, OK (worktree, about 16 s)

- **UnchangedGolden (3).**
  - The default mixture equals the golden written from unmodified 463a64f: 9 task/vessel/option configs x 3
    seeds x 10 envs x 84 episodes. The hashes cover components, hazard doses, levels, gates, spec, digest, stamp,
    weights, tokens and presets.
  - The new referee label `component_level` equals the 463a64f `level(suite)` label.
  - Default constructor fields are unchanged.
- **UnchangedSideBySide (3).** `git archive 463a64f tasks/_shared` is loaded as a second package. Old and new
  `HydroV2ConditionLayer` are driven identically: 32 envs, 60 control steps, full and partial resets in shuffled
  order. Every wave, wind, current, actuator and perception output, the observation ages, the configure calls,
  the episode stamps and the context are compared exactly. Three cases are covered:
  - (a) the default mixture, 3 configs. All components occur; this is asserted.
  - (b) no mixture with the D1 stack.
  - (c) no mixture with a mixed D2/D3 stack.
  - The test is skipped only when git or the commit is unavailable.
- **Sampler (11).**
  - Blocks are 20 = 6/7/7 and 17 = 5/6/6.
  - Exact weights and realised shares; calm slots configurable.
  - Per-level sub-axis cycles; purity and reset-order independence.
  - New stream groups, and a digest that differs from mode d1.
  - Hazard doses, including the J10 exceptions and `exceptions_calm`.
  - Stamp contents; the digest recomputes through `ppo_training_record`; refusals.
- **LayerLevels (5).**
  - Each (component, level) row of a d1_d2 layer equals, exactly, a layer built directly with that single preset
    stack. This covers waves, wind, current, actuator and perception, with the outage inside the window.
  - Hazard rows are calm in the layer.
  - The A11 stand-in runs every row calm.
  - Stamps, context and the certificate refusal.
  - Attach order (mixture before or after `bind_runtime`) and guards; `layer_config_at`.
- **Hazards (2).**
  - A route-anchored training gate refuses a D2 slot and keeps D1.
  - The entry point's `d2_hazard_problem`; parser defaults.

### Mutation check (scratchpad script, not committed)

Each perturbation was applied in turn and the relevant test was run:
- level-2 latency frames wrong;
- level-2 current at the D1 speed;
- level-2 sea reseeded off by one episode;
- default-path wind force scaled by 1e-6;
- a default-path gate change.

All 5 were DETECTED.

### Existing suites: before (463a64f) and after (a494926)

Two trees were compared:
- **LF tree.** `git -c core.autocrlf=false archive`. This is the meaningful comparison, because the worktree's
  CRLF checkout breaks hash-pinned assets.
- **The worktree itself.**

| suite | LF 463a64f | LF a494926 | worktree 463a64f | worktree a494926 |
|---|---|---|---|---|
| conditions/tests/test_training_mixture.py | 21 OK | 21 OK | 21 OK | 21 OK |
| conditions/tests/test_g31_training_levels.py | 8, 1 fail | 8, 1 fail | 8, 1 fail | 8, 1 fail |
| conditions/tests/test_training_mixture_d1_d2.py (new) | - | 21 OK, side-by-side skipped (no git in export) | - | 24 OK |
| conditions/tests/test_actuator_perception.py | 18 OK | 18 OK | 18 OK | 18 OK |
| conditions/tests/test_hydro_v2_composition.py | 21 OK | 21 OK | 21 OK | 21 OK |
| conditions/tests/test_g28_outage_rule.py | 11 OK | 11 OK | 11 OK | 11 OK |
| scripts/tests_journal_glue/test_training_mixture_journal.py | 2 OK | 2 OK | 2, 2 err | 2, 2 err |
| scripts/tests_journal_glue/test_g19b_mixture_on_v25.py | 6, 3 err | 6, 3 err | 6, 3 err | 6, 3 err |
| scripts/test_g19b_train_journal_ppo.py (pytest) | 25 failed / 26 passed | 25 / 26 | 25 / 26 | 25 / 26 |
| hazard_nav/test_g19b_training_pool.py | 10, 1 err | 10, 1 err | 10, 4 err | 10, 4 err |
| path_following/.../test_g19b_training_pool.py | 8, 1 err | 8, 1 err | 8, 2 err | 8, 2 err |
| docking/test_g19b_training_pool.py | 3, 1 fail | 3, 1 fail | 3, 2 err | 3, 2 err |
| harbor_mission/test_g19b_training_pool.py | 3, 1 fail | 3, 1 fail | 3, 2 err | 3, 2 err |
| path_hazard/.../test_g19b_training_pool.py | 3, 1 fail | 3, 1 fail | 3, 2 err | 3, 2 err |
| station_keeping/.../test_g19b_training_pool.py | 5, 1 fail | 5, 1 fail | 5, 2 err | 5, 2 err |
| hazard_nav/test_a11_curriculum_t17.py | 19 OK | 19 OK | 19, 14 err | 19, 14 err |
| hazard_nav/test_a11_vnext_stage3_wiring.py | 24 OK | 24 OK | 23, 13 err | 23, 13 err |
| _shared/test_a11_vnext_stage3_terms.py | 22 OK | 22 OK | 22 OK | 22 OK |
| path_following/tests_journal/test_line_back.py | 14 OK | 14 OK | 14, 6 err | 14, 6 err |

- In both comparisons the failing test names before and after are identical: no new failure, none fixed.
- All failures already exist at 463a64f. They are not caused by this change and were not investigated further.
  Observed causes in the LF tree:
  - g31: appearing gap 7.5 != 5.0
  - glue_v25: `No module named '_f0_shared.hazard_nav'`
  - pool_hn: `KeyError 'training'`
  - the other pool suites and trainppo: cause not examined (UNVERIFIED)
- **Dry runs.** CPU dry runs of `train_journal_ppo.py` are listed in section 1. In particular, the default-mode
  preflight mixture block is byte-equal to what 463a64f computes.

## 6. Not verified / open risks

- **No Isaac Sim / GPU run.** No real training episode was run in mode d1_d2. Specifically:
  - the SA bridge releasing D2 hazards in a moving episode;
  - the wave-following spawn on the D2 field;
  - the referee deadline at the D2 label.
  These are UNVERIFIED end to end. The layer, the sampler and the preflight are verified on CPU.
- **Referee input changed.** The referee and A11 component label now come from `component_level`. It is
  identical in mode d1 (golden). In mode d1_d2 it changes k_extreme and the deadline of D2 episodes, by design,
  for review.
- **Hazard availability (section 3).** BlueBoat docking and station_keeping get no hazard at any dose, and about
  27-38 % of BlueBoat dynamic keys (head_on) are NA at D1 and D2.
- **Per-level training returns are not tracked.** Only per-level episode starts are.
- **`conditions` block of the episode stamp.** `stamp_conditions_v3(self.cfg)` still describes the D1 stack. The
  per-row runtime block and `context.resolved_level2` carry the D2 values. (GPT r1: the scenario hashes no longer
  read the D1 stack for d1_d2 rows; section 7, item 1.)

## 7. GPT r1 fixes

GPT review r1 (`reward_audit_20261112/GPT_REVIEWS_20261210/mixd2/r1_output.txt`) = FAIL on three items, plus a request
for staggered-reset and real-path tests. Fixes: commit a7cc87c (code + tests). This section: the RESULT commit after it.
Default mode (`d1`) and runs without a mixture: stamps, scenario hashes, mixture digest, preflight mixture block all
unchanged (proof at the end of this section). Line numbers below are at a7cc87c.

### Item 1: D2 episode hashes described the D1 settings

Before: the episode stamp's `parameters` is the D1 stack the env was built with (`hydro_v2_layer.py:1136`
`stamp_conditions_v3(self.cfg, ...)`), and `pairing._effective` hashed current speed, actuator cap / gain / lag /
resistance and perception noise / bias / latency / outage from it, for every row (also: gates that were off still
hashed their D1 values).

Now, in mode d1_d2 only:
- The stamp's `parameters` stay the D1 stack (stamp.py invariant: an episode stamp has the header's digest).
- `hydro_v2_layer.py:298-302`: `context.parameters_level2` = the five D2 blocks (waves, wind, current, actuator,
  perception) of `layer_config_at(mixture, cfg, 2)`.
- `hydro_v2_layer.py:1132-1135`: `runtime.training_mixture.effective_parameters` = the row's effective blocks
  (`pairing.mixture_effective_parameters`, `pairing.py:135-155`): a gate that is off is neutral (waves / wind /
  current `enabled=False`; cap 1, gain 1, lag 0, resistance 1, noise 0, bias 0, latency 0, outage 0), an on gate has
  its D1 value, a level-2 gate its D2 value.
- `pairing.py:158-173, 184-186`: when the runtime `training_mixture` block has `mode` (only d1_d2 stamps have it),
  the pairing recomputes the effective blocks from `parameters`, `context.parameters_level2` and the gates, refuses
  a stamp whose stored blocks differ (PairingError), cross-checks the perception runtime frames, and hashes the
  effective values. Stamps without that key (no mixture, mode d1) take the old path untouched.
- `perception_v3.py:511-523`: in d1_d2 the runtime perception block stamps the effective latency / outage frames
  and bias vector (0 where the axis is off in that episode) and `training_axes_on`.

Result (test `LayerLevels.test_staggered_resets_match_direct_layers` and `compare_episode`): every d1_d2 row's
scenario hashes equal those of a layer built directly at that row's single preset (D1 or D2); calm and hazard rows
equal the calm layer. Edited `effective_parameters`, `parameters_level2`, `gates_level2`, or a missing
`parameters_level2` is refused.

### Item 2: hazard provenance and counts

- **SA rule named.** `TrainingMixture.hazard_rule` (`training_mixture.py:252`, checks at `:257-261`): required in
  d1_d2 (one of `SA_HAZARD_RULES` = `sa_hazard/core.RULE_VERSIONS`), refused in d1; part of `spec()` and the
  digest. The entry point fills it from the adopted rule (`train_journal_ppo.py:529-530`, rebuilt at `:1146-1148`).
  The env refuses a mixture naming another rule than the process runs, at every reset
  (`journal_env_mixin.py:724-736`).
- **Slot records describe the SA rule.** In d1_d2 the hazard preset records (`training_mixture.py:478`,
  `_sa_hazard_record` at `:634-646`) state rule, level, the core TTC / headway ratio of that level, release rule,
  placement (`predict2s_v1`, online 2 s predictor in training) and that availability is decided per key at the
  reset. The legacy D7 ladder / appearing gap is no longer stamped for d1_d2. Mode d1 presets are unchanged
  (they still state the legacy appearing gap; pre-existing, kept for bit-identity; see "Not changed").
- **Assigned vs delivered.** The layer counts are now stamped as `assigned_episode_starts_by_level`
  (`training_mixture.py:552`): what the mixture assigned. A separate SA delivery book
  (`journal_env_mixin.py:191-227`, filled at `:687-720` and `:990-991`, read by `journal_sa_delivery` at `:738-751`)
  counts per `"<suite>@D<dose>"`: assigned, unavailable (+ reasons from the bridge's `na`), available, released,
  not_released, aborted, open. Identities: assigned = unavailable + available; available = released + not_released +
  aborted + open. `train_journal_ppo.py:1356-1358, 1383` stamps it as `realised_hazard_delivery`. Kept only in d1_d2
  (no book in d1 or evaluation).

### Item 3: record validation

`ppo_training_record.py`:
- `check_mixture_d1_d2` (`:217-267`, called at `:469-470`) for a mixture stamp with `mode`:
  - mode known and not d1; `hazard_rule` = the record's `sa_rule.rule`;
  - every level key is a known component at one of its slot doses (calm D0);
  - per component the levels sum to `realised_episode_starts`;
  - `realised_hazard_delivery` present when hazards were assigned, one entry per assigned hazard key, exact fields,
    assigned = the mixture's assigned count, the identities above, reasons sum to unavailable, nonnegative integers.
- `check_preflight_mixture` (`:270-278`, called at `:499-500` with `--run-dir`): the record's mixture digest, mode
  and hazard rule equal the hashed `preflight.json`'s.
- `recompute_mixture_digest` (`:204-205`) rebuilds with mode and hazard_rule.

### Item 4: staggered resets and the real env paths

CPU, no Isaac Sim:
- **Layer, staggered** (`test_training_mixture_d1_d2.py:603-687`): 8 rows, 150 control steps, episodes of 5 to 22
  steps varying by row and episode, reset batches in alternating order. Calm, D1 and D2 rows side by side on most
  steps. Every step: physics inputs (current, wind, waves), perception outputs and ages equal the direct layer of the
  row's (component, level). Every finished episode: latched actuator values, stamped runtime values, scenario hashes.
- **Real env, staggered** (`scripts/train_mix_d2_env_support.py`, used by `tasks/hazard_nav/test_train_mix_d2_env.py`
  for iceberg and forced_crossing and `tasks/path_following/tests_journal/test_train_mix_d2_env.py`): the REAL
  HazardNavEnv / PathFollowingEnv on the families' stub DirectRLEnv, BlueBoat, 4 envs, d1_d2 mixture
  (training_smoke seed 90001), `USVBENCH_SA_RULE=state_anchored_v4`, `USVBENCH_REFEREE=vnext`. Episodes end after 1
  to 4 control steps, differently per row and episode (forced deadline). Each of the three runs: 96 finished
  episodes, all 23 (component, dose) pairs seen, 9 episodes with a D2 hazard, 12 wave-following spawns (5 on the D2
  sea). Checked at every reset and finished episode:
  - layer component and dose = `TrainingMixture.component / component_level`;
  - **SA bridge**: the row's channels are exactly the mixture's hazards at the mixture's dose (D2 slots at D2);
    the finished SA stamp carries the same doses;
  - **v-next deadline**: `journal_runtime_caps[i].components` = `["<component>_D<k>"]` (empty for calm);
  - **wave spawn**: `wave_following_root_state` (wrapped) ran on exactly the rows with the waves gate on, with the
    row's sea; a level-2 row's amplitudes are the D2 realisation (`_sea2`); a finished waves episode stamps the
    slot's Hs;
  - latched condition stamp: component, level, mode; its scenario hashes recompute from the stamp; a level-2 row's
    effective block carries the D2 value;
  - delivery book: assigned = the layer's assigned starts per hazard key; identities hold;
    `check_mixture_d1_d2` accepts the stamp built from them and refuses an edited copy.
  - Delivery seen (assigned, unavailable, released): iceberg dynamic D1 (5, 2, 0), D2 (6, 1, 0), appearing D1 (4,
    0, 0), D2 (4, 0, 0); forced_crossing dynamic D1 (5, 1, 0), others as iceberg; path_following as iceberg.
  - path_following also: a mixture naming SA rule v3 in a v4 process is refused at `env.reset()`.

**Not reachable on CPU: an SA release.** The stub robot does not drive a route. Zero thrust does not move it; a
scripted kinematic follower (scratchpad only) collided or timed out before the trigger in every hazard episode
(`sub_reason ended_before_trigger`, 0 releases in about 45 hazard episodes on iceberg). So released counts above are
0, and the release at D2 (TTC / headway ratio of level 2 in `_attempt` / `_release`, `sa_hazard/bridge.py:365-539`)
is UNVERIFIED end to end in d1_d2. The bridge receives the D2 dose (checked); the release code itself is unchanged.

### GPU smoke for the run sheet's preflight (Isaac Sim, rental box)

For each of path_following, iceberg, forced_crossing (BlueBoat), from this branch:

    USVBENCH_SA_RULE=state_anchored_v4 USVBENCH_REFEREE=vnext python -B scripts/train_journal_ppo.py \
        --task journal:<task> --vessel blueboat --training-seed 90001 --purpose training_smoke \
        --mixture-mode d1_d2 --num-envs 64 --budget-timesteps 4000 --out <NEW_DIR> --headless
    python -B scripts/ppo_training_record.py <NEW_DIR>/training_record.json --run-dir <NEW_DIR>

(Drop `USVBENCH_REFEREE=vnext` if the run sheet uses referee v1; then the deadline check below does not apply.)
Pass when:
1. Training exits 0 and the validator passes (this runs `check_mixture_d1_d2` and `check_preflight_mixture`).
2. `mixture.hazard_rule` = `state_anchored_v4` = `sa_rule.rule`; `mixture.presets` hazard records say
   `state_anchored_v4`, no ladder.
3. `mixture.realised_hazard_delivery` has `dynamic@D1`, `dynamic@D2`, `appearing@D1`, `appearing@D2`, each with
   `released` > 0. **This is the SA release check at D2.** Expect unavailable > 0 for dynamic (beyond sensing range;
   section 3) and record the shares.
4. `assigned_episode_starts_by_level` has every component at D1 and D2 (actuator / perception sub-axes too); its
   shares are near 30 / 35 / 35 (calm / D1 / D2).
5. Wave spawn on the D2 sea: no spawn error in the log, and the episode stamps of `waves@D2` episodes (if the run
   keeps per-episode stamps) show the D2 `hs_m`. Watch for hulls starting airborne or under water on D2 seas
   (G18 spawn): any physics blow-up or code-9 alarm in the first steps of `waves@D2` episodes fails the smoke.
6. v-next deadline (referee vnext): no "runtime cap exceeds the env cfg's episode cap" error; D2 episodes with
   timeouts end at their own runtime cap (`journal_runtime_caps` record with `<component>_D2`), not at the D1 cap.

### Tests (a7cc87c)

All runs: low priority (BelowNormal), cores 16-31, a timeout per suite, at most 3 processes at once. "LF" = a
`git -c core.autocrlf=false archive` export (the worktree's CRLF checkout breaks hash-pinned assets).

**New / changed tests**
- `test_training_mixture_d1_d2.py`: 26 tests OK (worktree, 19 s; LF export 23 run + side-by-side skipped (no git), OK).
  New since a494926: hash equality in every LayerLevels row comparison, staggered resets (`:603-687`), record
  checks (`:432-493`), SA-rule stamp contents and refusals; the side-by-side test against 463a64f now also compares
  scenario hashes after every reset and at the end (`:185`, `:203`) for the default mixture and no mixture.
- `tasks/hazard_nav/test_train_mix_d2_env.py`: 2 tests OK (iceberg, forced_crossing; LF export, 35 s).
- `tasks/path_following/tests_journal/test_train_mix_d2_env.py`: 2 tests OK (LF export, 2.5 s).
- Mutation check (scratchpad `mutate.py`, not committed): 8 of 8 DETECTED. The 5 earlier ones, plus 3 for item 1:
  hashes from the D1 header (no effective block); effective blocks built from D1 values for level-2 rows; off axes
  hashed with their D1 values.

**Existing suites, a494926 vs a7cc87c**: identical failing test names in all of them, LF and worktree (no new
failure, none fixed). Same counts as the a494926 column of the table in section 5 for the 18 suites listed there
(LF and worktree), e.g. trainppo 25 failed / 26 passed both. Extra suites that touch the SA bridge, the pairing or
the env stamps (LF export, both commits):

| suite | a494926 | a7cc87c |
|---|---|---|
| scripts/test_sa_rule_policy.py (pytest) | 16 passed | 16 passed |
| scripts/test_baseline_calm_twin.py (pytest) | 6 passed | 6 passed |
| scripts/tests_journal_glue/test_mixin_glue.py | 18, 5 err | 18, 5 err (same: `No module named '_f0_shared.hazard_nav'`) |
| hazard_nav/test_journal_d24.py | 17 OK (1 skip) | 17 OK (1 skip) |
| hazard_nav/test_moving_basin_v2_appearing_time_aware.py | 11 OK (1 skip) | 11 OK (1 skip) |
| hazard_nav/test_deadline_uncap_env.py | 3 OK | 3 OK |
| path_following/tests_journal/test_f3_env_journal.py | 15, 2 fail | 15, 2 fail (same names) |
| station_keeping/tests_journal/test_station_journal_env.py | 15, 2 fail | 15, 2 fail (same names) |

**Dry runs** (LF export, `USVBENCH_SA_RULE=state_anchored_v4`, `--dry-run --purpose training_smoke
--training-seed 90001`):
- `--mixture-mode d1_d2`: path_following, iceberg, forced_crossing BlueBoat pass preflight; `mixture.hazard_rule` =
  `sa_rule.rule` = `state_anchored_v4`; hazard preset records name the SA rule. moving_basin is REFUSED (exit 2), as
  before.
- Default mode, path_following: the preflight `mixture` block is equal to the one 463a64f writes; the only differing
  top-level keys are `code_tree_sha256`, `out`, `utc` and `agent` (only its experiment directory, which is under
  `--out`, and that config's sha256).

### Not changed

- Mode d1 hazard preset records still state the legacy appearing gap (they did at 463a64f; the golden pins them).
  In mode d1 the SA rule also serves the hazards at runtime; renaming those records would change the default
  digest, so it is left for a separate decision.
- No change to scoring, rewards, referee, evaluation or observations. The v-next deadline and the referee label read
  the mixture's (component, dose) exactly as in a494926.

## 8. GPT r2 fixes

GPT review r2 (of a9b6dda) failed 4 items. Fixed in the commit after a9b6dda (see the commit list in the report).
Line numbers are at that commit. "Stub env" = the families' CPU stub DirectRLEnv (no Isaac Sim), as in section 7.

### Item 1: perception runtime must be exactly the effective settings

`tasks/_shared/conditions/pairing.py`:
- `_mixture_effective` (`:159-169`) now also calls `_check_mixture_perception` (`:185-220`) for every mode-d1_d2
  stamp with perception on. r1 only checked that the frame counts were above 0.
- Required, exactly:
  - `latency_frames` and `outage_frames` are ints equal to the effective `latency_s` / `outage_s` divided by
    `runtime.perception.control_dt_s`. `_exact_frames` (`:176-182`) also refuses an effective time that is not a
    whole number of control periods. `control_dt_s` must be present and above 0.
  - The outage window (`outage_end_frame - outage_start_frame`) is `outage_frames` long.
  - `|bias_vector_world_m|` equals the effective `pos_bias_m`, to 1e-5 relative. The direction is random per
    episode, so only the size is checked.
  - `pos_noise_sigma_m` equals the effective value.
  - `training_axes_on` / `training_level2_axes` equal the mixture's perception gates on / at level 2.
- A disabled perception block hashes as "off", so it is not checked.
- Test `LayerLevels.test_perception_runtime_must_be_the_exact_effective_settings`
  (`test_training_mixture_d1_d2.py:712-756`). It uses real stamps of the latency, dropout and bias components at D1
  and at D2, and checks that each is accepted. These edits must each be refused:
  - latency 6 -> 1 (GPT's case), +1, 0;
  - `control_dt_s` removed, or doubled;
  - outage -1 / +1 frame;
  - outage window +1;
  - level-2 axes emptied;
  - bias halved, or bias zeroed at D1;
  - axes on changed.

### Item 2: delivery ledger counts every actual release once

`tasks/_shared/journal_env_mixin.py`:
- `_sa_delivery_finish` (`:212-228`): a released channel is counted as `released` however its episode ends. That
  includes an abort by a manual reset. r1 counted it as `aborted`.
- The other states are unchanged for channels that never released:
  - `not_released`: the episode was done;
  - `aborted`: reset before a done.
- A row is counted once (`delivery_counted`).
- `_sa_delivery_live` (`:231-241`) and `journal_sa_delivery` (`:752-769`): a release in a row that is still running
  at the snapshot (for example the budget cut-off) is counted as `released`, not `open`. When that row later ends,
  its release is not counted again, because live counting skips rows that are already counted.
  `open` = available - released - not_released - aborted.
- Test `test_delivery_ledger_counts_every_release_once`
  (`tasks/path_following/tests_journal/test_train_mix_d2_env.py`). It covers:
  - released and still running;
  - released then aborted;
  - released and done, ended twice;
  - not released and aborted;
  - not released and done;
  - unavailable;
  - running and not released.

  The snapshot changes nothing. A running release that then ends stays counted once.

### Item 3: record validation reads the mode from record and preflight; sa_rule required; canonical keys

`scripts/ppo_training_record.py`:
- `check_mixture_d1_d2` (`:217-272`):
  - requires `sa_rule` to be a dict with a str `rule`, equal to the stamp's `hazard_rule` (r1 skipped the check
    without it);
  - `realised_episode_starts` keys must be mixture components;
  - every level key must be canonical, `key == "%s@D%d" % (component, int(dose))`. So `waves@D01`, `waves@D+1` and
    `calm@D00` are refused.
- `preflight_mixture_mode` (`:275-284`): the mode the preflight names, from `mixture_mode` and from
  `mixture.mode`. It refuses names that contradict each other, and `admission_d2` without a d1_d2 mode.
- `check_preflight_mixture` (`:287-296`): dict-safe; compares digest, mode, hazard rule and `mixture_mode`.
- `validate` with `--run-dir` (`:517-522`): the preflight comparison now runs when EITHER the record's mixture has a
  mode OR the preflight names a non-default mode. So a legacy D1 stamp swapped into a d1_d2 run is refused. r1 chose
  only from the record.

Tests:
- `Sampler.test_record_checks_level_counts_delivery_and_preflight` (`test_training_mixture_d1_d2.py:432-516`):
  - refuses: missing / empty `sa_rule`, `waves@D01`, `waves@D+1`, `calm@D00`, an unknown `realised_episode_starts`
    key;
  - `preflight_mixture_mode`: d1_d2 / d1 / d1 for no mixture;
  - a legacy stamp against three d1_d2 preflight shapes is refused;
  - two contradictory preflights are refused.
- `test_validator_refuses_a_legacy_d1_mixture_swapped_into_a_d1_d2_run` (`scripts/test_mix_d2_evidence_trainer.py`),
  at the validator level on the g19b fake backend:
  - the real d1_d2 record validates with `--run-dir`;
  - with a legacy mode-d1 record's mixture pasted in, it validates alone (the stamp is valid);
  - it is refused against the run's preflight.

### Item 4: persisted GPU smoke evidence and a checker

New, off by default:
- **Switch** (`scripts/train_journal_ppo.py`):
  - `--mix-d2-evidence` (`:252-256`). Refused unless `--purpose training_smoke --mixture-mode d1_d2` (`:439-454`).
  - Optional `--mix-d2-probe park|seek --mix-d2-probe-steps K` (`:257-261`); refused without `--mix-d2-evidence` or
    without a positive K.
  - Plan block `mix_d2_evidence` (`:704-705`). It is absent without the switch, so the default preflight is
    unchanged (dry run below).
  - In `run_training` (`:1216-1227`), after the env is built and `check_attached` passed, the recorder is attached
    to the unwrapped env. With a probe, the env is stepped K control steps with the probe actions instead of
    training. That writes `mix_d2_probe.json` (with the evidence file's sha256) and exits 0, with no runner and no
    training record.
  - Without a probe, training runs as usual. At the end the evidence is closed and hashed into the record's
    `log_digests` (`:1403-1409`), and it is also closed on an infrastructure failure.
- **Recorder** `scripts/mix_d2_evidence.py`. It only reads env state: no change to actions, physics, conditions,
  hazards, rewards or observations. It writes one JSON line per event to `<out>/mix_d2_evidence.jsonl`, opened with
  mode `x` so it never overwrites. Lines:
  - `header`: task, mode, `hazard_rule`, SA rule, referee, control / physics periods, D1 / D2 Hs, SA channels, core
    TTC / headway ratios.
  - `spawn`: a waves-gate reset. Calm-spawn height, written height, read-back, `eta_f`, Hs, waves level.
  - `health`: the first 20 control steps of such a row. All finite, max |heave deviation| from the wave-following
    equilibrium, max tilt, max |vz|, and any termination inside the window.
    Heave deviation = (z - (water_surface_z + filtered elevation)) - (z_calm - water_surface_z).
  - `release`: family, dose, class, the placement's nominal TTC / headway, the same value recomputed from core
    (`ttc_tier_s` / `headway_tier_s`), the ratio, residual, `release_mode`, and whether the sample was handed to the
    family publisher at the release step (live mode).
  - `episode`: component, dose, termination name, elapsed time (`_d7_tick` x physics dt), the v-next runtime-cap
    record, and per SA channel: NA reason, released, publisher hand-overs, minimum gap.
  - `end`: the delivery ledger and the assigned level counts.
- **Mixin hooks** (`journal_env_mixin.py`). Each is `if getattr(self, "_mix_d2_evidence", None) is not None`, so
  nothing is read or computed without the switch:
  - wave spawn `:1168-1172`;
  - reset `:1147-1148`;
  - SA step after publish `:787-788`;
  - pre-dones control step `:977-978`;
  - dones before the SA finish `:1001-1002`.
- **Probe drivers** (`mix_d2_evidence.py:231-306`):
  - `park`: zero action. Rows in calm water hold and time out at their runtime cap, which is deterministic. That is
    the "observed D2 timeout at its recorded cap" a 4000-step smoke cannot give: 4000 timesteps / 64 envs = 62
    control steps, about 1 s of sim time.
  - `seek`: a route-following (surge, yaw) command toward the SA row's gates, then goal / hold, passing beside any
    static circle that blocks the straight leg. The hull travels the route, so state-anchored hazards arm and
    release.
- **Checker** `scripts/check_mix_d2_smoke.py --task <task> <dirs or files>`. It prints PASS / FAIL per item and
  `OVERALL`, and exits 0 only if all pass. Items, over the union of the files:
  - **E0 header**: mode d1_d2, `hazard_rule` = SA rule, right task.
  - **E1 spawn_d2**: at least one spawn on the D2 sea. Hs = the D2 preset, read-back = written within 0.01 m, and
    |eta_f| <= Hs.
  - **E2 health_d2**: at least one complete early window on the D2 sea, and every D2 window is finite, has no
    `non_finite_state` / `capsize` in the window, heave deviation <= 0.5 m and tilt <= 35 deg. These are smoke
    limits, not benchmark values (decided here).
  - **E3 timeout_d2** (referee vnext): at least one D2 episode ends by timeout within one control period of its own
    `runtime_cap_s`, with the cap record labelled `<component>_D2`. No timeout anywhere may be off its own cap.
  - **E4 release_dynamic / release_appearing**: at least one live dose-2 release whose placement nominal equals the
    core recomputation (ratio_2 x basis), with ratio = core's level-2 ratio, handed to the publisher at release.
    In its finished episode it must stay live: a dynamic mover is re-published on at least one later tick; an
    appearing cylinder is handed over once by design (`sa_hazard/bridge.py:199-221`) and the bridge then tracks
    its minimum gap.

**CPU evidence** (stub envs, BlueBoat, seed 90001, SA v4, referee vnext):
- iceberg, 8 envs, test `test_probes_give_every_smoke_item_on_iceberg` (`tasks/hazard_nav/test_train_mix_d2_env.py`):
  - park, 5600 steps: 8 timeouts, all at their own cap, 2 of them D2 (e.g. dynamic D2 at 82.08 s = cap 82.08 s).
  - seek, 6000 steps: live releases with the TTC / headway exactly as core recomputes it:
    - dynamic D2, `crossing_from_port`: TTC 3.9246 s = 3.0 x basis, re-published 787 ticks;
    - appearing D2: headway 2.4964 s = 3.0 x basis;
    - appearing D1: headway 3.3285 s = 4.0 x basis.

    Releases are `trigger` releases, with the episodes ending in success. The delivery ledger shows released 1 for
    `dynamic@D2` and `appearing@D2`.
  - Checker on both files: OVERALL PASS, 6 of 6. Each file alone fails E3 or E4.
  - This closes the section 7 UNVERIFIED "SA release at D2 end to end" on the stub.
- path_following and forced_crossing, 8 envs, 8400 control steps per probe (scratchpad script, not committed):
  - **path_following**: park gives 8 timeouts at cap, 2 of them D2 (e.g. wind D2 at 127.65 s = cap). Seek gives
    dynamic D2 x2 (TTC 3.9246 s) and appearing D2 x1 (headway 2.4964 s), all nominal = core. Checker over the two
    files: OVERALL PASS.
  - **forced_crossing**:
    - park: 16 timeouts at cap, 5 of them D2 (e.g. dynamic D2 at 57.52 s = cap);
    - seek: appearing D2 x4 released, nominal = core; **dynamic D2: 0 releases.** Of 7 assigned, 3 were
      unavailable (`beyond_sensing_range`) and 4 were not released: every one of those episodes ended by collision at
      6-7 s, before the trigger, or succeeded with the hazard unavailable. A slower seek (surge 0.5, scratch try)
      also gave 0.
    - So on the stub, `E4 release_dynamic` FAILS for forced_crossing with the probes. The naive seek driver does
      not get past the task's own forced crossing. The GPU fallback for that one item is below.
- The staggered env tests now also attach the recorder. Its spawn / episode lines must equal what `run_staggered`
  checked: counts, (component, dose), cap labels, SA channels, Hs, read-back, and the delivery. On those files the
  checker gives E0 and E1 PASS, while E3 (forced deadlines end episodes off the cap) and E4 (no release) correctly
  FAIL.
- `scripts/test_check_mix_d2_smoke.py`: a synthetic good file passes all 6 items. 22 tampers each fail exactly their
  own item.
- `scripts/test_mix_d2_evidence_trainer.py` (g19b fake backend; G77 installers stubbed exactly as in
  `test_warm_start_20261206.py`) checks three things:
  - the probe branch: attach to the unwrapped env, probe called, `mix_d2_probe.json`, no runner, no record;
  - the training branch: evidence closed once and in `log_digests`, and the record validates with `--run-dir`;
  - no switch: nothing attached or written, and not in `log_digests`.

**Runtime caps of the first 64 episodes** (stub plans, seed 90001; the caps come from the plans, not from physics):
- iceberg: 76.3 to 95.5 s;
- forced_crossing: 54.6 to 62.5 s;
- path_following: 127.3 to 134.8 s.

Control period 1/60 s, so 8400 control steps (140 s) is enough for every task. 24 of the 64 first episodes are D2.

### GPU smoke for the rental preflight (replaces the run sheet in section 7)

Per task `T` in path_following, iceberg, forced_crossing (BlueBoat), from this branch, in a new directory `R`:

    export USVBENCH_SA_RULE=state_anchored_v4 USVBENCH_REFEREE=vnext
    COMMON="--task journal:T --vessel blueboat --training-seed 90001 --purpose training_smoke --mixture-mode d1_d2 --num-envs 64 --budget-timesteps 4000 --headless --mix-d2-evidence"
    python -B scripts/train_journal_ppo.py $COMMON --out R/T_train
    python -B scripts/ppo_training_record.py R/T_train/training_record.json --run-dir R/T_train
    python -B scripts/train_journal_ppo.py $COMMON --mix-d2-probe park --mix-d2-probe-steps 8400 --out R/T_park
    python -B scripts/train_journal_ppo.py $COMMON --mix-d2-probe seek --mix-d2-probe-steps 8400 --out R/T_seek
    python -B scripts/check_mix_d2_smoke.py --task T R/T_train R/T_park R/T_seek

Pass:
- all three trainer calls exit 0;
- the validator passes;
- the checker prints `OVERALL PASS (T)` and exits 0.

The checker lines are the per-item evidence: E0, E1, E2 (mostly from T_train), E3 (T_park), E4 per family (T_seek).
Section 7's run-sheet checks 2 and 4 still apply to `R/T_train/training_record.json`.

Expected from the stub: all items PASS for path_following and iceberg; for forced_crossing, `E4 release_dynamic`
may FAIL (stub: 0 dynamic D2 releases, see above).

For a missing E4 family (any task):
1. Run one more smoke with a policy that survives the route: warm-start from a completed D1 run of that task, with
   the same flags plus `--init-checkpoint <final checkpoint> --init-source-record <its training_record.json>` (and
   the other warm-start flags the run sheet uses, scripts/ppo_warm_start.py), `--mix-d2-evidence`, no probe, and
   `--budget-timesteps 537600` (64 envs x 8400 control steps).
2. Add its directory to the checker call.

Its evidence file has the same release lines, so the checker treats it like the probes.
If E4 still fails, the release at D2 for that family is not evidenced; report it, do not pass the item.

If E3 fails with "timeouts 0", raise `--mix-d2-probe-steps` above the largest `runtime_cap_s` / control period.

### Tests and checks (this commit)

All runs: low priority (BelowNormal), cores 16-31, a timeout per run, at most 3 processes at once.
New / changed tests:
- `test_training_mixture_d1_d2.py`: 27 OK on the worktree (19 s). On the LF export, 24 run plus the side-by-side
  test skipped (no git there), OK.
- `tasks/hazard_nav/test_train_mix_d2_env.py`: 3 OK on the LF export (198 s; the probe test is about 160 s of
  that).
- `tasks/path_following/tests_journal/test_train_mix_d2_env.py`: 3 OK (LF export, 2.4 s).
- `scripts/test_check_mix_d2_smoke.py`: 3 OK.
- `scripts/test_mix_d2_evidence_trainer.py` (pytest): 4 passed.

Mutation checks (scratchpad `mutate.py` and scratch-copy edits, not committed): 15 of 15 DETECTED.
- The 8 earlier ones.
- `r2_perception_counts_only` (r1's > 0 check).
- `r2_noncanonical_keys` (keys canonicalised before the check).
- `r2_sa_rule_optional`.
- `r2_preflight_mode_record_only`.
- Two ledger mutations: aborted counted before released (r1), and running releases not counted.
- The validator choosing the preflight comparison from the record only (r1); the swap test fails.

Existing suites, a7cc87c vs this commit, LF export:
- The 19 suites of section 5 have identical counts and identical failing test names (e.g. trainppo 25 failed /
  26 passed both; the pre-existing cause is the fake backend's cfg, `G77S26Error ... journal_reward_version`).
- The 8 extra suites of section 7 are identical: sa_policy 16 passed, calm_twin 6 passed, mixin_glue 18 with 5
  errors (same), hn_d24 17 OK, hn_basin_v2 11 OK, hn_uncap 3 OK, pf_env 15 with 2 failures (same names), sk_env
  15 with 2 failures (same names).
- On the worktree (CRLF checkout), the 19 suites match a7cc87c's worktree run name for name. The extra env suites
  fail there on hash-pinned assets (`journal asset ... sha256`, `referee k table`), as in section 7, which is why
  they are compared on LF.

Dry runs (LF export, `USVBENCH_SA_RULE=state_anchored_v4`, `--dry-run --purpose training_smoke --training-seed
90001`):
- **Default mode, path_following**: the `mixture` block equals 463a64f's, and so do the top-level keys. The
  differing values are only `agent` (experiment directory under `--out`), `code_tree_sha256`, `out` and `utc`. No
  `mix_d2_evidence` key.
- **iceberg d1_d2**: no `mix_d2_evidence` key. With `--mix-d2-evidence`, the block is
  `{"file": "mix_d2_evidence.jsonl", "health_steps": 20, "probe": null}`. The mixture block is equal to the run
  without the switch; only `mix_d2_evidence`, `agent`, `out` and `utc` differ. With `--mix-d2-probe park
  --mix-d2-probe-steps 6000`, `probe` = `{"driver": "park", "steps": 6000}`.
- **Refused (exit 2)**: `--mix-d2-evidence` without `--mixture-mode d1_d2`; `--mix-d2-probe` without
  `--mix-d2-evidence`; `--mix-d2-probe seek` without steps.

### UNVERIFIED (r2)

- Everything on GPU / Isaac Sim: the recorder and probes under real physics, in particular whether `seek` completes
  routes there (E4), and the E2 limits on the D2 sea in PhysX. The recorder's only env reads are `robot.data`
  root pose / velocity, `_journal_elevation`, `_d7_tick`, `journal_runtime_caps`, and the SA bridge rows. They are
  the same fields the stub env serves, but not run on GPU here.
- The trainer probe / evidence branches only ran on the g19b fake backend, not with Isaac Lab's gym wrapper. The
  probe calls `env.reset()` once and then `env.step(actions)`.
- The smoke limits in E1 / E2 (0.01 m read-back, 0.5 m heave deviation, 35 deg tilt) are my choice for catching
  spawn bugs and blow-ups, not owner-set values.

## 9. GPT r3 fixes

GPT r3 (HEAD e411840) = FAIL, 4 items. Each item below is fixed, and each of GPT's reproductions is a test that
now fails the tampered input. Default path: unchanged (dry run and side-by-side test below).

### Item 1: perception frames from the episode's own control period (pairing.py)

Before: `_check_mixture_perception` turned the effective seconds into frames with `runtime.perception.control_dt_s`,
a field of the stamp itself. GPT changed the D2 latency stamp from 6 to 1 frame and multiplied that runtime clock by
6, and the stamp was accepted.

Now (`tasks/_shared/conditions/pairing.py`):
- `_episode_control_dt(context)` (`:185-196`): the control period comes from `context.control_dt_s`. It must be a
  positive finite number and a whole multiple of `context.physics_dt_s`. `validate_pair` already requires
  `control_dt_s` to be equal across a pair (`:499`), so a stamp with a changed context no longer pairs.
- `_check_mixture_perception(per, q, tm, context)` (`:199-238`):
  - the runtime clock `runtime.perception.control_dt_s` must equal that period exactly (a bool or a missing value
    is refused);
  - latency / outage frames = effective seconds / that period;
  - with dropout active (`outage_frames > 0`): `outage_start_frame` and `outage_end_frame` must both be integers,
    start >= 0, end - start = `outage_frames`, and `outage_start_s` = start x period;
  - with dropout off, endpoints, if present, must be an empty window (start = end).

Tests: `test_perception_runtime_must_be_the_exact_effective_settings`
(`tasks/_shared/conditions/tests/test_training_mixture_d1_d2.py:727`, the r3 part from `:765`). It runs on real
layer stamps (all four perception axes at level 2). Refused:
- GPT's reproduction: latency 1 with the runtime clock x 6;
- the runtime clock x 2, or `True`;
- popping `outage_start_frame` / `outage_end_frame` (one or both), setting them to None, a start of -1, a shifted or
  missing `outage_start_s`;
- popping `training_axes_on` / `training_level2_axes`;
- context edits: control period x 1.5, popped, physics period 0.

When the context AND the runtime are moved together, the stamp's own hashes can be made to agree, but
`validate_pair` against an unmoved stamp then raises on `control_dt_s` (tested).

### Item 2: preflight D2 declarations must agree (ppo_training_record.py)

Before: `preflight_mixture_mode` accepted `mixture_mode: "d1"` next to `admission_d2` (with a legacy record), read the
run as D1, and skipped the comparison.

Now (`scripts/ppo_training_record.py`):
- `preflight_mixture_mode` (`:275-298`). `train_journal_ppo` writes three D2 declarations together, and only in a
  non-default mode: top-level `mixture_mode`, `mixture.mode`, and `admission_d2`. Either:
  - none of the three is present → mode d1; or
  - all three are present, `mixture_mode` = `mixture.mode`, the mode is in `MIXTURE_MODES` and is not the default,
    and `admission_d2` is a non-empty object.

  Anything else is refused (any single declaration or pair; mode d1 with an admission; an empty or null admission;
  an unknown mode; a non-object mixture).
- In the validator with `--run-dir` (`:531-537`), the preflight's mode is validated first, always
  (`planned_mode = preflight_mixture_mode(preflight)`). Only then does it choose whether to compare the record's
  mixture with the preflight's.

Tests:
- Unit test `test_record_checks_level_counts_delivery_and_preflight` (`test_training_mixture_d1_d2.py:432`, r3
  part from `:516`): 14 declaration sets refused, including GPT's
  `{"mixture": legacy, "mixture_mode": "d1", "admission_d2": {...}}`. A real d1_d2 plan with `admission_d2` gives
  "d1_d2"; `{}`, `{"mixture": legacy}` and `{"mixture": None}` give "d1".
- Validator-level reproduction in `scripts/test_mix_d2_evidence_trainer.py:147-166`. It starts from a real d1_d2
  run (fake backend). preflight.json is edited to the legacy mixture with `mixture_mode: "d1"`, keeping the run's
  `admission_d2`, and the record is re-pinned (`preflight_sha256`). `load_record(..., run_dir=...)` must raise; it
  must also raise with `admission_d2` alone.
- The real dry-run preflights pass the stricter rule: the d1_d2 plan has all three declarations, and the default
  plan has none (dry runs below).

### Item 3: release / episode pairing, required families, episode keys (recorder + checker)

Recorder (`scripts/mix_d2_evidence.py`, schema `usvbench.mix_d2_evidence/2`):
- A random run id (`uuid4`) is written in the header and on every line (`:75`, `write` `:101-103`).
- Publication counts are keyed by (env, episode, family) instead of `id(row)` (`sa_samples` `:204-229`).
- Each count also records the release tick (`sa_hazard/bridge.py:493` `rec["tick"]`), the hand-overs after that
  tick, and the first / last published sample position. Only physical and visible samples count.
- The `release` line carries its episode and `release_tick`. The `episode` line's channels carry
  `published_ticks`, `published_after_release_ticks` and `travel_m` (distance between the first and last published
  mover position) (`done` `:254-277`).

Checker (`scripts/check_mix_d2_smoke.py`):
- **E0 integrity** per file (`_integrity` `:78-103`):
  - exactly one header, first;
  - schema 2;
  - one run id on every line, and different from every other file's (a copy of a file is refused);
  - mode, rule and task as before;
  - no episode or release recorded twice, or without its episode;
  - the task's hazard families declared. `REQUIRED_FAMILIES` (`:46-49`) holds both families for path_following,
    iceberg and forced_crossing, the same as `sa_hazard/core.py:160-161`.
- **E4** per family, over `REQUIRED_FAMILIES[task]` ∪ the declared families, so empty declarations cannot drop the
  item (`:195-229`). A dose-2 release counts only with the episode end in the same file with the same
  (env, episode), and a channel of the same family at dose 2 that released.
  - Dynamic also needs the "later update" GPT asks for (`_live_after` `:125-129`): at least one hand-over after the
    release tick, and the mover moved (`travel_m` > 0, finite).
  - Appearing: handed over once by design, then tracked (finite minimum gap), as before.

  This applies to every task, so forced_crossing's later GPU pass must show a live D2 dynamic release at the
  expected nominal TTC, a hand-over at release, and a later update in that episode.

Tests (`scripts/test_check_mix_d2_smoke.py`):
- `test_gpt_r3_release_and_end_must_be_one_run_and_episode` (`:128`): GPT's cross-file pairing (file A has the
  release without its end, file B the end without the release) now fails E4. Two copies of one run fail E0.
- `test_gpt_r3_empty_channel_declarations_keep_e4` (`:139`): empty `sa_channels` → both E4 items present and FAIL,
  and E0 fails. One family declared fails E0.
- Tampers for: another episode's end, dose 1 channel, no hand-over after release, zero travel, missing release
  tick, another run id on a line, a duplicated episode.
- `RecorderRules.test_publication_counts_are_keyed_by_episode` (`:239`): the same SA row OBJECT reused in the next
  episode of an env starts from 0. In r2 it would have carried 3 hand-overs. Released at tick 2 and published at
  ticks 2, 4, 6 gives 3 hand-overs, 2 after the release, and travel 2.0 m.

### Item 4: independent surface sample, realised sea, finite readings, E2 window end

Recorder:
- `spawn` (`:113-141`) now gets the wave field and vessel profile from the mixin
  (`journal_env_mixin.py:1169-1172`: `evidence.spawn(device_ids, pose_calm, state, waves, self._hydro_v2.profile)`;
  the hook still only runs with the switch). From the row's own wave components at the hull position and t = 0,
  the recorder computes:
  - the point surface elevation `eta_point_m` = Σ a cos(k·x + phase);
  - the footprint-filtered elevation `eta_filtered_m` (`footprint_transfer` with the hull length / beam / yaw);
  - the realised sea state `hs_realised_m` = 4 sqrt(Σ a² / 2);
  - plus `hs_preset_m` from the config and the calm / written / read-back heights.

  It does not derive any of these from the written height.
- The health window (`control` `:163-194`, `done` `:254-257`, `close` `:279-289`):
  - after its last step (step N) the window is marked pending, not closed;
  - it is closed by `done()` with that step's termination (the dones of step N come after the control hook, mixin
    `:978` / `:1002`), or by the next `control()` / `close()` with none;
  - a reset of a still-open row closes it as `reset_before_done`;
  - any non-finite pose, velocity, water level or elevation, or a non-finite deviation, sets `finite: false`
    (`max()` would silently drop a NaN).

Checker:
- `fin()` (`:73-75`): a real finite number, not a bool, string or None.
- **E1** (`_spawn_ok` `:106-116`):
  - every reading must be finite;
  - preset Hs = the header's D2 Hs;
  - realised Hs within ±25 % of it;
  - read-back = written height (0.01 m);
  - written − calm = the recorder's own `eta_filtered_m` (1e-4 m);
  - hull clearance: |(read-back − calm) − `eta_point_m`| <= max(0.05 m, 0.5 x realised Hs).
- **E2** (`_window_ok` `:119-122`): finite fields required. The termination of the window's last step is now inside
  the window.
- **E3**: elapsed and cap must both be finite and the cap positive. A timeout with a non-finite time or cap counts
  as off its cap, so E3 fails.

Tests:
- `test_gpt_r3_non_finite_readings_fail` (`test_check_mix_d2_smoke.py:118`): "nan" / "inf" / None in each of the six
  spawn readings fails E1; the same in elapsed or cap fails E3; a "nan" heave fails E2.
- New E1 tampers: a D1-sized realised sea, `eta_filtered_m` not matching written − calm, and the hull off the
  sampled surface (`eta_point_m` 0.3 m).
- `RecorderRules.test_window_includes_the_last_steps_termination` (`:215`):
  - capsize at step 20 → one health line `(20, "capsize")`;
  - surviving 25 steps → `(20, None)`;
  - NaN pose → `finite: false` with `non_finite_state`.
- The env tests (`train_mix_d2_env_support.py:176-183`) check, on the stub envs, that written − calm = the
  recorder's own filtered sample (1e-6 m), realised Hs within 25 % of the preset, and one run id per file.

### Stub evidence with the r3 recorder / checker (BlueBoat, seed 90001, 8 envs, SA v4, referee vnext)

- **iceberg** (park 5600 + seek 6000, also inside `test_probes_give_every_smoke_item_on_iceberg`): OVERALL PASS.
  - Spawns: written − calm = the recorder's own filtered elevation within 3e-9 m. The realised Hs is 0.25 m on the D2
    rows and 0.125 m on the D1 rows (1024 components), equal to the presets. The clearance check |(read-back - calm) -
    `eta_point_m`| is at most 0.002 m on every spawn.
  - The dynamic D2 mover was handed over 787 ticks, 786 of them after the release, and travelled 19.5 m.
- **path_following** (park + seek 8400): OVERALL PASS. Dynamic D2 x2 and appearing D2 x1, all with later updates or
  tracking.
- **forced_crossing** (park + seek 8400): E0-E3 and E4 appearing PASS. **E4 release_dynamic FAILS**: 0 dynamic D2
  releases, as in r2 (section 8). OVERALL FAIL, as expected on the stub.

### GPU smoke commands (r3)

The commands of section 8 are unchanged. The checker now needs the evidence files written by this commit (schema 2).
Files from e411840 or earlier are refused by E0.

For forced_crossing, a separate GPU pass is needed to evidence the dynamic family. Use the warm-start fallback of
section 8 (a policy that survives the crossing, `--mix-d2-evidence`, no probe, `--budget-timesteps 537600`), then
run:

    python -B scripts/check_mix_d2_smoke.py --task forced_crossing R/forced_crossing_train R/forced_crossing_park R/forced_crossing_seek R/forced_crossing_warm

`E4 release_dynamic` passes only if one file has a live D2 dynamic release whose nominal TTC equals the core value,
handed over at release, and in that same episode re-published on a later tick and moved.

### Tests and checks (r3)

All runs: BelowNormal priority, cores 16-31, a timeout per run, at most 3 processes at once.
- `test_training_mixture_d1_d2.py`: 27 OK on the worktree. On LF, 24 run plus 1 skipped (no git there), OK.
- `scripts/test_check_mix_d2_smoke.py`: 8 OK (6 checker tests, 2 recorder tests).
- `scripts/test_mix_d2_evidence_trainer.py` (pytest, LF): 4 passed.
- `tasks/hazard_nav/test_train_mix_d2_env.py`: 3 OK (LF, 172 s). `tasks/path_following/tests_journal/test_train_mix_d2_env.py`:
  3 OK (LF).
- Mutations: 22 of 22 DETECTED. These are scratchpad scripts `mutate.py` and `mutate3.py`, not committed; each one
  restores an older behaviour and checks that the named test then fails.
  - The 12 earlier `mutate.py` ones.
  - `r3_frames_from_runtime_clock`: frames from the stamped runtime clock.
  - `r3_outage_endpoints_optional`: missing endpoints filled in.
  - `r3_preflight_mode_r2`: the r2 rule, in the unit test.
  - `val_preflight_mode_r2`: the r2 rule, in the validator-level test.
  - `chk_pool_files`: releases and ends pooled across files.
  - `chk_families_from_header`: E4 families from the header only.
  - `chk_no_later_update`: one hand-over is enough for a mover.
  - `chk_e1_from_written`: E1 elevations taken from the written height and Hs from the preset.
  - `rec_window_closes_early`: the window closed at step N.
  - `rec_key_ignores_episode`: counts not keyed by episode.
- Existing suites, r2 (e411840) vs r3:
  - LF export: the 19 suites of section 5 have identical counts and failing names.
  - LF export: the 8 extra suites of section 7 are identical to r1 / r2.
  - Worktree: the 19 suites are identical name for name.
- Dry runs (LF, `USVBENCH_SA_RULE=state_anchored_v4`):
  - default path_following vs 463a64f: the `mixture` block and the key set are equal. The differing values are only
    `agent`, `code_tree_sha256`, `out` and `utc`, and there is no `mix_d2_evidence` key.
  - iceberg d1_d2 r3 vs r2: only `agent`, `utc`, `code_tree_sha256` and `out` differ. `mixture_mode` = `mixture.mode`
    = d1_d2, and `admission_d2` is present.

### UNVERIFIED (r3)

- GPU / Isaac Sim, as in section 8. The new spawn hook reads the layer's `SpectralWaves` row (amplitude, k,
  direction, phase), `profile.hydro.length_m` / `beam_m`, and `scene.env_origins`. These are the same objects
  `wave_spawn.wave_following_root_state` uses (`wave_spawn.py:92-132`), but they have not been run on GPU here.
- The E1 clearance bound max(0.05 m, 0.5 x realised Hs) and the ±25 % realised-Hs band are my choices (smoke
  limits). The stub realises exactly the preset Hs.
- forced_crossing `E4 release_dynamic` is not evidenced on the stub. It needs the GPU pass above.

## 10. GPT r4 fixes

GPT r4 (HEAD 61ec9d8) = FAIL with 2 items and 1 minor point. All three are fixed below, each with a test of GPT's
reproduction. GPT confirmed the r3 reproductions are addressed and found no default-path change.
Bridge, referee, reward and training behaviour are unchanged: the recorder only reads one more bridge field.

### Item 1: E4 needs an interval tracked after the release

The bridge sets `min_gap_m` at the release itself (`sa_hazard/bridge.py:550`). So an episode that ended on the
release tick passed E4 appearing.

It counts `swept_intervals` only for intervals that start at or after the release tick (`bridge.py:226-233`):
- `_consume` runs before the release in the same tick (`bridge.py:196`);
- an episode that ends on the release tick therefore has 0.

Recorder: each episode channel now carries `swept_intervals`, read from the bridge channel and not changed
(`scripts/mix_d2_evidence.py:272-273`). Schema `usvbench.mix_d2_evidence/3`.

Checker (`scripts/check_mix_d2_smoke.py:144-157`): both families need all of these:
- `swept_intervals` >= 1 (an integer, not a bool);
- `published_ticks` >= 1;
- a finite `min_gap_m`.

Dynamic additionally needs the later update as in r3: at least one hand-over after the release tick, and travel > 0.

Test `test_gpt_r4_appearing_must_be_tracked_after_the_release` (`scripts/test_check_mix_d2_smoke.py:155`):
- GPT's case: an episode end on the release tick (0 intervals, 1 hand-over, gap set) fails E4 appearing, and the
  same for dynamic;
- `swept_intervals` 0 / None / "1" / True fail.

Stub evidence (path_following seek): the released channels tracked 828 to 1396 intervals after the release.

### Item 2: the configuration and code tree the smoke must come from

Recorder: the header carries `code_tree_sha256` (`mix_d2_evidence.py:87`). The trainer passes its plan's digest
(`scripts/train_journal_ppo.py:1218-1220`) — the same value written to preflight.json and to the training record.
This changes only the evidence branch; without `--mix-d2-evidence` nothing changes.

Checker:
- `--expect-tree <sha256>` is required (`:264-265`) and must be 64 lowercase hex characters (`:84-86`, `:159-161`).
- E0 (`:89-123`) requires, in every input:
  - `code_tree_sha256` = `--expect-tree`, so all smoke inputs share one tree;
  - `vessel` = `blueboat_v2` (what `--vessel blueboat` runs as);
  - `sa_rule` = `hazard_rule` = `state_anchored_v4` (`EXPECT_SA_RULE`, `:50-51`). r3 only required the two to agree,
    so a v3 diagnostic run qualified.

Test `test_gpt_r4_inputs_must_be_the_campaign_configuration` (`test_check_mix_d2_smoke.py:171`). E0 fails for:
- both rule fields v3 (GPT's case);
- vessel `wamv` or missing;
- another tree, or no tree;
- two inputs from different trees.

A missing or malformed `--expect-tree` is refused (SystemExit / argparse).

`test_probe_drives_records_and_trains_nothing` (`scripts/test_mix_d2_evidence_trainer.py:99`) asserts the trainer
hands the plan's `code_tree_sha256` to the recorder.

On the real stub files, two refusals were checked:
- a wrong `--expect-tree` gives "E0 FAIL code tree ..., expected ...";
- the r3 files (schema 2, no tree) fail E0.

### Minor: non-finite outage_start_s

`pairing.py:224-225`: `outage_start_s` must be finite, and the comparison is written as `not (|diff| <= tol)`, so a
NaN fails. The bias-magnitude check (`:233`) is written the same way, because a NaN component bypassed it in the
same manner.

Tests (`test_training_mixture_d1_d2.py:786-790`), all refused on real level-1 and level-2 stamps:
- `outage_start_s` = NaN or inf, at dropout levels 1 and 2;
- a NaN bias component at bias level 2.

### Final GPU smoke and checker commands (rental box, Isaac Sim)

For `T` = path_following (BlueBoat), from the commit to be signed, in a new directory `R`. Run from a clean checkout
of the repo root.

RUN20261210-02 (section 11): the smoke runs with the SAME switches as the real trainings it stands for. That means the
`--a11-*` arguments of D02-PF-BB-42L2 .. 44L2 and 42M2 .. 44M2 (d02s_config_pfmix.json; 42M2 = 42L2 +
`--mixture-mode d1_d2`) and their training environment (`USVBENCH_PATH_LINE_RULE=line90_2m`; rw_line / obs_line
refuse to run without it). The checker is told what ends an episode by time in those trainings: `--deadline-rule
a11_tiers5`. `--budget-timesteps 2400` counts PPO steps: under A11 one step is 6 control ticks, so 2400 steps =
14400 ticks = 240 s per env. The r7 smoke had 4000 ticks (66.7 s), no A11, so it never reached a tiers5 deadline.
iceberg / forced_crossing are not part of this pack. Their smoke would need their own trainings' A11 arguments
(UNVERIFIED which).

    export USVBENCH_SA_RULE=state_anchored_v4 USVBENCH_REFEREE=vnext USVBENCH_PATH_LINE_RULE=line90_2m
    TREE=$(python -B -c "import sys; sys.path.insert(0, 'scripts'); import code_tree; print(code_tree.manifest_from_tree('.')[2])")
    COMMON="--task journal:T --vessel blueboat --training-seed 90001 --purpose training_smoke --mixture-mode d1_d2 --num-envs 64 --budget-timesteps 2400 --headless --mix-d2-evidence --a11-obs-clock on --a11-gamma-rule vnext --a11-decision-hz 10 --a11-rw-scale old --a11-rw-terminal tiers5 --a11-rw-astern-event vnext --a11-rw-time-cost vnext --a11-rw-obstacle vnext --a11-rw-astern vnext --a11-rw-circle on --a11-rw-line on --a11-obs-line on --a11-line-params per_m=0.5,off_rate=0.2,off_cap=6,back_in=0.5,back_out=0.75,back_max=20,start_off=0.2"
    python -B scripts/train_journal_ppo.py $COMMON --out R/T_train
    python -B scripts/ppo_training_record.py R/T_train/training_record.json --run-dir R/T_train
    python -B scripts/train_journal_ppo.py $COMMON --mix-d2-probe park --mix-d2-probe-steps 8400 --out R/T_park
    python -B scripts/train_journal_ppo.py $COMMON --mix-d2-probe seek --mix-d2-probe-steps 8400 --out R/T_seek
    python -B scripts/check_mix_d2_smoke.py --task T --deadline-rule a11_tiers5 --expect-tree $TREE R/T_train R/T_park R/T_seek

The `TREE` command is the trainer's own computation (`code_tree.manifest_from_tree(REPO)[2]`,
`train_journal_ppo.py:522`). On the LF export it printed the same digest as that export's dry-run preflight `code_tree_sha256`
(`fabfed50...acad722`).
If the signing sheet names a digest, pass that one instead. The checker then also proves the runs came from it.

Pass:
- all three trainer calls exit 0;
- the validator passes;
- the checker prints `OVERALL PASS (T, tree <TREE>)` and exits 0.

Expected from the stub (r5, before RUN20261210-02, no A11): path_following and iceberg pass every item. For
forced_crossing, `E4 release_dynamic` fails
on the stub (0 dynamic D2 releases). It needs its own GPU pass: the warm-start fallback of section 8, with
`--mix-d2-evidence` and no probe, added to the checker call with the same `--expect-tree`. That pass must show, in one
episode:
- a live D2 dynamic release at the core nominal TTC;
- a hand-over at release;
- tracking after the release, and a later update.

### Tests and checks (r4)

All runs: BelowNormal priority, cores 16-31, a timeout per run, at most 3 processes at once.
- `test_training_mixture_d1_d2.py`: 27 OK (worktree).
- `scripts/test_check_mix_d2_smoke.py`: 10 OK.
- `scripts/test_mix_d2_evidence_trainer.py`: 4 passed (worktree).
- Stub probes (r4 code, LF export, 8 envs, test tree digest):
  - path_following (park + seek 8400): OVERALL PASS;
  - iceberg (park 5600 + seek 6000): OVERALL PASS;
  - forced_crossing (park + seek 8400): E0-E3 and E4 appearing PASS. E4 release_dynamic FAILS (0 dynamic D2
    releases on the stub), so OVERALL FAIL, as expected.
- Mutations: 25 of 25 DETECTED (scratchpad `mutate.py` / `mutate3.py`, not committed). The 22 of r3, plus:
  - `chk_min_gap_is_tracking`: the r3 rule (a finite gap counts as tracking);
  - `chk_rules_only_agree`: the r3 rule (rule fields only agree, no vessel or tree check);
  - `r4_nan_start_s`: a NaN start time or bias passed.
- Existing suites:
  - worktree: the 19 suites of section 5 are identical to r3, name for name;
  - LF export: the 19 suites of section 5, the 8 extra suites of section 7 and the 4 new suites are identical to
    r3 (same counts, same failing names). The hazard_nav and path_following env tests pass with the tree-digest
    checks (3 OK each).
- Dry run, default path_following (LF export) vs 463a64f: the `mixture` block and key set are equal. The differing
  values are only `agent`, `code_tree_sha256`, `out` and `utc`, and there is no `mix_d2_evidence` key.

### UNVERIFIED (r4)

- Still nothing on GPU / Isaac Sim (section 8 / 9).
- `swept_intervals` under real physics has not been observed. It is the bridge's own counter, which runs the same
  in live mode on GPU, but this was not run here.

## 11. GPT r5 fix: the D2 spawn height read from PhysX

GPT r5 (HEAD 7d80066) = FAIL with one item; everything else was confirmed fixed and the default path is clean.

**The problem.** E1 compared the requested spawn height with `robot.data.root_link_pose_w`, read right after the
write. That buffer is not a simulator read:
- Isaac Lab's `write_root_link_pose_to_sim` first copies the requested pose into `root_link_pose_w`, then hands it to
  PhysX with `root_physx_view.set_root_transforms` (local Isaac Lab checkout,
  `source/isaaclab/isaaclab/assets/articulation/articulation.py:426-446`);
- the buffer is refreshed from `get_root_transforms()` only once the sim timestamp has advanced
  (`articulation_data.py:475-483`).

So E1 was comparing the request with its own cached copy.

### Recorder (record only; default path untouched)

`scripts/mix_d2_evidence.py`, schema `usvbench.mix_d2_evidence/4`:
- `spawn` (`:123-150`) no longer reads the data buffer. It keeps the written height and also the written vertical
  speed `vz_written_mps` (root state index 9, the wave-following heave rate, `wave_spawn.py:127`).
- The `spawn` line is no longer written at the reset. It is held and written at the row's first `control()` call after
  the spawn (`:202-206`). That call is the mixin's pre-dones hook, which runs after the control step's physics steps:
  `journal_pre_dones` requires `_journal_substeps == decimation` (`journal_env_mixin.py:967-969`).
- At that point `_physx_z` (`:176-181`) reads the height from PhysX itself:
  `robot.root_physx_view.get_root_transforms()[:, 2]`. The line gets `z_physx_m`,
  `physx_source = "root_physx_view.get_root_transforms"`, and `physx_ticks`. `physx_ticks` is the env's physics ticks
  since the reset (`_d7_tick`, set to 0 at the reset `:1128` and incremented once per physics step `:959`), so it
  should equal the decimation (2).
- Without a PhysX view, the PhysX fields are null and the checker fails the spawn.
- A row that is reset again before any physics step, or still pending when the run closes, is written as
  `spawn_unstepped`. It has no PhysX evidence either way and is not counted by the checker.
- The mixin call is unchanged. The hook is still guarded by the evidence switch, so without `--mix-d2-evidence`
  nothing is read.

### Checker E1

`scripts/check_mix_d2_smoke.py:135-150`, `:213-226`. For every D2 spawn:
- all readings are finite;
- `physx_source` is the PhysX view;
- `1 <= physx_ticks <=` physics steps per control step (`control_dt / physics_dt` from the header). That is, the read
  is at the first control step after the spawn.
- **|z_physx − (z_written + vz_written × ticks × physics_dt)| <= SPAWN_STEP_TOL_M = 0.01 m.**

  Why this tolerance: over one control period (t = 1/60 s) the constant-velocity prediction misses only the
  acceleration term a·t²/2. 0.01 m allows a mean vertical acceleration of 72 m/s² (about 7 g) over that period. That
  is far above what a hull spawned on its wave-following equilibrium sees, so the check tolerates real motion over the
  step.
- Hull clearance uses that PhysX height moved back by the same speed term:
  |(z_physx − vz·t − z_calm) − eta_point| <= max(0.05 m, 0.5 × realised Hs).
- The r3 checks stay: realised Hs within ±25 % of the preset, and written − calm = the recorder's own filtered sample.

E1 additionally needs at least one **discriminating** D2 spawn: |filtered elevation| >= `SPAWN_DISCRIMINATE_M` =
0.03 m, which is 3 × the step tolerance. For such a spawn, a PhysX that kept the calm height (the write lost) misses
the prediction by more than 0.03 − 0.01 m and fails. A spawn on nearly calm water cannot tell the two apart, so it
cannot count alone.

### Tests

- `RecorderRules.test_gpt_r5_spawn_line_reads_physx_not_the_written_buffer` (`scripts/test_check_mix_d2_smoke.py:243`)
  is GPT's reproduction on the stub. The data buffer echoes the requested height (0.107 m) while a PhysX view
  (`PhysxView`, `:284`) reports the calm height (0.007 m).
  - No spawn line is written before a step.
  - After the control step, the line carries the PhysX height (0.007), 2 ticks and the PhysX source, and E1 FAILS.
  - With PhysX at the written height moved on by the written speed (+1 mm), E1 passes.
  - Without a PhysX view, the PhysX fields are null and E1 fails.
- `CheckMixD2Smoke.test_gpt_r5_spawn_height_must_come_from_physx_after_a_step` (`:194`). E1 fails for:
  - PhysX at the calm height;
  - 11 mm off the prediction;
  - source None / `root_link_pose_w` / empty;
  - ticks 0 / 3 / None / True / 2.0;
  - a spawn with |eta_f| 0.02 m as the only one (not discriminating).
- `test_gpt_r3_non_finite_readings_fail`: `z_physx_m` and `vz_written_mps` were added to the NaN / inf / None list.
- Stub engine: `train_mix_d2_env_support.StubPhysxView` (`:156-176`) stands in for Isaac Lab's view on the CPU stub.
  The stub integrates the root state itself (`journal_test_support.FakeRobot.integrate`), so its post-step pose is the
  stub's physics state. The env tests attach it and assert, for every stub spawn, the PhysX source,
  ticks = decimation, and |PhysX − predicted| < 0.01 m.
- Mutations: 28 of 28 DETECTED (scratchpad, not committed). The 25 of r4, plus:
  - `rec_reads_data_buffer`: the r4 read of the data buffer;
  - `chk_e1_no_physx`: the r4 E1 without the PhysX height;
  - `chk_no_discriminating_spawn`.

### Stub evidence (r5 code, LF export, 8 envs)

- path_following (park + seek 8400): OVERALL PASS.
- iceberg (park 5600 + seek 6000): OVERALL PASS.
- forced_crossing: E0-E3 and E4 appearing PASS. E4 release_dynamic FAILS (0 dynamic D2 releases on the stub), so
  OVERALL FAIL, as expected.

Over all 36 stub spawns (D1 and D2) of the six probe files:
- the PhysX read came after 2 physics ticks;
- |PhysX − predicted| was at most 4.0e-5 m;
- the D2 spawns discriminated (|eta_f| >= 0.03 m): path_following 1 of 1, iceberg 2 of 2, forced_crossing 6 of 7.

Env tests:
- `tasks/hazard_nav/test_train_mix_d2_env.py`: 3 OK (171 s);
- `tasks/path_following/tests_journal/test_train_mix_d2_env.py`: 3 OK.

Other tests:
- `scripts/test_check_mix_d2_smoke.py`: 12 OK;
- `scripts/test_mix_d2_evidence_trainer.py`: 4 passed;
- `test_training_mixture_d1_d2.py`: 27 OK.

Existing suites:
- worktree: the 19 suites of section 5 are identical to r4, name for name;
- LF export: the 19 suites of section 5, the 8 extra suites of section 7 and the 4 new suites are identical to
  r4 (same counts, same failing names).

### UNVERIFIED (r5)

- Not run on Isaac Sim. Unverified there:
  - that `robot.root_physx_view.get_root_transforms()` rows are in env-id order (Isaac Lab's own
    `root_link_pose_w` is filled from it with env indexing, `articulation_data.py:477`);
  - that column 2 is the root z (PhysX layout [x, y, z, qx, qy, qz, qw]).
- The Isaac Lab references are to the local checkout (`<LOCAL>/IsaacLab`). The rental image's Isaac Lab
  version may differ.
- That the real hull stays within 0.01 m of the constant-velocity prediction over the first 1/60 s. On the stub the
  largest miss was 4.0e-5 m.

## 11. RUN20261210-02: 4080 GPU smoke of 509098b, E3, the line rule and finding A

The local GPU smoke of 509098b on the 4080 Laptop passed every item except E3:
`timeouts 88, D2 at cap 21, off cap or non-finite 29`. Evidence pulled to
`PACK_PFMIX_D2_20261210/local_smoke_4080/run_1_pulled/`.

### The 88 timeouts

| class | train (off cap) | park (at own cap) | seek |
|---|---|---|---|
| calm | 9 | 15 (r7 E3: not counted, correct) | 0 |
| D1 | 12 | 23 (r7 E3: not counted, correct) | 0 |
| D2 | 8 | 21 (counted, "D2 at cap") | 0 |

- All 59 park timeouts ended exactly on their runtime cap (max |elapsed - cap| = 0.0 s).
- The 29 train timeouts ended at 25.5-46.5 s against caps of 128-135 s. Every gap is a whole number of control
  periods (4956-6274), so this is not a float compare.
- They are not end-of-run cut-offs either. The smoke trainer ran 4000 control ticks = 66.7 s per env, and each
  env's cumulative time at those ends was 35.6-64.7 s.

### Cause: the path line rule

`USVBENCH_PATH_LINE_RULE=line90_2m` is part of the trainings' env_train. An episode that passes every gate but has
less than 90 % of its way on the line is ended at that tick, coded TIMEOUT
(`tasks/path_following/journal_path_following.py:540-549`; `line_short` is cleared only at reset, `:451`). The smoke
had no A11, so the twin's deadline was the runtime cap (`:1973`), at least 127 s. A TIMEOUT at 25-46 s can only be
`short`. `ppo_fix.json` records 29 TIMEOUT rows, the same 29. r7 E3 assumed every TIMEOUT is a deadline end: a
checker/evidence bug, not an env bug.

### Finding A: what ends an episode by time in the real trainings

The real D02 path_following trainings run A11 with `--a11-rw-terminal tiers5`:
- 42M2-44M2: d02s_config_pfmix.json `trainings[*].args`;
- 43L2 / 44L2: the 4080 config d02s_config_4080z.json;
- 42L2: its preflight `a11.requested` / `a11.switches`, the same values.

All of them ran on code tree dab7f5d7 = commit 47cbe60. Under tiers5:
- `journal_path_following.py:1973` puts the runtime cap (`journal_env_mixin.py:1031-1061`) into the reset's
  deadlines;
- then `:2011-2015` hands them to `A11Family.reset_rows`, which REPLACES each one by
  `extreme_deadline(extreme_time_s, frozen, control_dt, uncapped)` (`tasks/_shared/a11_family.py:309-333`, `:323-326`);
- that is the first control tick at or after the extreme time, no frozen-deadline cap under referee v-next
  (`tasks/_shared/ppo_vnext_a11.py:595-602`; `uncapped` `a11_family.py:182`);
- the oracle runs that deadline (`journal_path_following.py:2014-2015`, `:547`).

The extreme time is the referee's `k_extreme(components) x L / U_top` (`ppo_vnext_a11.py:571-592`,
`journal_referee_vnext.py:133-157`), and the components are each class's own:
- calm: none;
- D1 / D2: `[(component, dose)]`, with the dose `mixture.component_level` (`ppo_vnext_a11.py:559-568`).

So every class ends by time at its own extreme time. The runtime cap is `max(frozen, 1.2 x extreme)`
(`journal_referee_vnext.py:283-309`); it is never reached and is only recorded. This is the same rule for 42L2 and
42M2:
- at 47cbe60, `components_for` read `mixture.level(name.split(".")[0])`;
- now it reads `mixture.component_level(env, episode)`, which in mode d1 returns exactly that
  (`tasks/_shared/conditions/training_mixture.py:410-419`);
- `a11_family.py` and `journal_path_following.py` are unchanged since 47cbe60.

In training, StepHold moves a tiers5 TIMEOUT from truncated to terminated (`scripts/ppo_vnext_a11.py:1058-1061`).
The r7 smoke (no A11) instead bootstrapped the TIMEOUT rows as truncated (g77d). So r7 E3 tested the runtime cap, a
deadline the real trainings never use.

### Changes (r8)

- **Recorder** (`scripts/mix_d2_evidence.py`), schema `usvbench.mix_d2_evidence/5`:
  - the header carries the env's A11 state (`_a11_header` `:126`: tiers5, uncapped, has_lines, switches);
  - every episode line carries `line_short` (`:378-382`, from the path oracle before the reset, None without a
    line rule);
  - every episode line also carries `deadline` (`_deadline` `:139`): the referee twin's own deadline row (`TWIN_ATTRS`
    `:68`), the rule (`a11_tiers5` / `runtime_cap`) and the A11 lines of the row (extreme time, k, source, applied
    deadline).
- **Checker** (`scripts/check_mix_d2_smoke.py`): `--deadline-rule {a11_tiers5,runtime_cap}` is required (`:384`).
  - `expected_deadline` (`:208`) checks every class (calm, D1, D2) against its own label and deadline:
    - a11_tiers5: the first tick after A11's extreme time; A11's extreme / k / source must equal the runtime-cap
      record's (two code paths, one class); A11 applied it; uncapped;
    - runtime_cap: the record's cap;
    - both: the twin ran it.
  - The header must run the rule (`_a11_header_ok` `:193`).
  - A `line_short` timeout (`:297`) is not a deadline end: path_following only, never after the deadline, not counted
    as a D2 timeout.
- **Smoke commands** (section "Final GPU smoke and checker commands"):
  - the trainings' 13 `--a11-*` arguments in COMMON;
  - `USVBENCH_PATH_LINE_RULE=line90_2m` exported;
  - `--budget-timesteps 2400` (PPO steps x hold 6 = 14400 ticks, 240 s per env; a multiple of the checkpoint interval
    48 and the 32 rollouts);
  - the checker runs with `--deadline-rule a11_tiers5`.
- **Probes**: `train_journal_ppo.py:1189` configures A11 on the env cfg before `make_env`, so the env builds `_a11`
  (`journal_path_following.py:1740`) also in a probe. The probe exits (`:1221-1228`) before `install_env` /
  `install_step` (`:1231`, `:1248`). So a probe has the tiers5 deadlines but steps at 60 Hz without the 10 Hz hold.
  The hold only changes how a command is held; park sends zero.

### Tests (r8)

- `scripts/test_check_mix_d2_smoke.py`: 16 OK.
  - Both rules pass a good file.
  - `test_run20261210_02_finding_a_every_class_at_its_own_deadline` covers:
    - calm, D1 and D2 each at their own deadline pass;
    - each class at its runtime cap on a tiers5 run fails;
    - fails: the other rule, a header without A11 / tiers5 / uncapped, another class's extreme, k or k source,
      capped extreme, an applied deadline one tick off, a mislabelled class, level 3, an unknown rule, no
      `--deadline-rule`.
  - Line-short cases under both rules.
  - The recorder writes the A11 header and the deadline block from the env.
  - Non-finite readings of every new field fail.
- `tasks/path_following/tests_journal/test_train_mix_d2_env.py`: 4 OK. The new
  `test_run20261210_02_real_a11_park_ends_every_class_at_its_tiers5_deadline` builds the real PathFollowingEnv (CPU
  stub, 12 envs) with the trainings' A11 block and line rule and parks it:
  - the twin's deadline = A11's, more than 1 s before every runtime cap;
  - every first-episode timeout (calm, wind D2, actuator.lag D2, dynamic D1 / D2, waves D1) ends at its tiers5
    deadline;
  - checker E3 PASS under a11_tiers5, FAIL under runtime_cap.
- `tasks/hazard_nav/test_train_mix_d2_env.py`: 3 OK. The iceberg stub runs no A11; E3 PASS under runtime_cap with the
  twin deadline recorded.
- `scripts/test_mix_d2_evidence_trainer.py`: 4 passed. `test_training_mixture_d1_d2.py` (LF export): 24 OK (1
  skipped).
- `train_journal_ppo.py --dry-run` of the new train and park commands (LF export, CPU): DRY RUN OK, budget 2400,
  hold 6, iterations 75. Their `a11` block equals 42L2's preflight `a11` in all 182 keys except budget and the v19
  additions (`rw_route` / `route_starts` off, hazard_nav only).

### UNVERIFIED (r8)

- Not run on Isaac Sim with A11. The train wall time with hold 6 (~15-25 min on the 4080) is an estimate.
- On the GPU, that the probes' observation with A11 (obs_clock / obs_line, no `install_env`) does not trip anything
  (the CPU stub runs it).
- That the 29 r7 train timeouts were `line_short`. The r7 evidence has no such field; it is shown by elimination, and
  the next smoke records it.

## 12. GPT r8 (FAIL) fixes: independent extreme time, strict line-short bound, training-file evidence

GPT review r8 of a60ef2b (GPT_REVIEWS_20261210/mixd2/r8_output.txt) confirmed finding A. It failed E3 on two
reproductions and asked for training-side evidence.

1. **A shared wrong-dose lookup passed E3.** Example: a waves D2 episode whose k lookup took the D1 cell (2.7
   instead of 2.9). The runtime-cap record, A11's lines and the twin all share that lookup, so they agreed. Now
   `expected_deadline` (scripts/check_mix_d2_smoke.py) derives the extreme time itself:
   - k comes from the pinned k table, read from the tree. The checker refuses a table whose sha256 is not
     `KEXT_TABLE_SHA256` d696b50e...; the referee and A11 load the same table.
   - k is taken at the episode's own class (`class_k`: calm is the calm column; otherwise the max of calm and the
     component's column(s) at its dose, with the referee's tie rule).
   - L = (frozen - dwell) / 2; extreme = k L / U_top + dwell.
   - U_top, dwell and margin are pinned in the checker (`U_TOP_MPS`, `DWELL_S`, `RUNTIME_MARGIN`). The pack build
     pins them to the referee's values.
   - The runtime-cap record must carry exactly that k, source, extreme and cap = max(frozen, tick_ceil(1.2 x
     extreme)), under both rules.
   - Under tiers5, A11's lines must also match: frozen deadline, L (`route_length_m`, now recorded), k, source and
     extreme.
   - The evidence header now records what the env and A11 loaded (`referee_inputs`: both table sha256s, U_top,
     dwell, margin). E3 requires the pinned values.
   - Evidence schema is now usvbench.mix_d2_evidence/6.
2. **A line_short end one tick after its deadline passed.** It now needs 0 < elapsed <= deadline + 1e-6. Ordinary
   deadline ends keep the one-period tolerance.
3. **Training-file evidence (GPT r8 notes).** Park/seek ends alone never pass E3.
   - The training file is the one whose header has meta.probe = null; train_journal_ppo.py writes `{"purpose",
     "probe": null}` for training.
   - It must carry at least one deadline-driven timeout: not line_short, and at its own deadline.
   - Under a11_tiers5, its ppo_fix.json (same folder) must show:
     - `a11_vnext.step.timeouts_moved_to_terminated` (StepHold) = `a11_vnext.terminal_guard.extreme_time_end_rows`
       (TerminalGuard) = the number of TIMEOUT ends in the training evidence, and at least 1. line_short ends count
       here too: same code 3, same conversion.
     - guard mismatches 0; bootstrap not installed and the flag off.
     - `episodes_started_and_ended_inside_one_hold` = 0.
     - hold ticks = 1 / (decision_hz x control dt) = 6.
     - `consistent` true; block rw_terminal tiers5.
   - Under runtime_cap, the training run must not be tiers5.
   - E3's detail prints per training file: deadline-driven ends (D2), line_short ends, and the StepHold/guard counts.

**Will the 2400-step smoke produce a deadline-driven training timeout? Probably not (UNVERIFIED).**
- Under tiers5 the deadline is the class's extreme time: 55.1-67.3 s in the run_1 evidence.
- run_1's training smoke (no A11, 66.7 s per env, 64 envs) finished 117 episodes: 83 success, 29 line_short, 5
  collision. The longest lasted 46.5 s; none passed 50 s.
- 2400 PPO steps = 14400 ticks = 240 s per env. That is 3.6 x the longest deadline, so time is not the limit.
- The limit is whether any training episode survives past 55 s without success, collision or a line-short end.
  run_1 had 0 of 117.
- A larger budget adds episodes of the same kind, and learning makes them shorter. So no budget can be shown from
  this evidence to produce one.
- With A11 (10 Hz hold, other observations and rewards) the early policy may behave differently. This is unverified.

### Tests (r9)
- `scripts/test_check_mix_d2_smoke.py`: 18 OK. Timeout fixtures are now built with the REAL referee
  (`runtime_deadline_s` on the pinned table).
  - New: GPT r8 item 1 reproduction (waves D2 with the D1 cell; source D1 and relabelled D2: both fail; the right
    lookup passes); cap-formula tampers; referee-input tampers; a modified table is refused; checker pins = referee
    values.
  - New: item 2 (line_short one tick late, 2e-6 late, at 0 or below: fail; on the deadline tick and on the first
    tick: pass).
  - New: training-file tests (probe-only fails; no explicit probe null fails; a training file whose only timeout is
    line_short fails, plus one calm deadline end passes; missing ppo_fix fails; 14 ppo_fix tampers fail; equal
    counts that differ from the evidence fail; a tiers5 ppo_fix under runtime_cap fails).
- `tasks/path_following/tests_journal/test_train_mix_d2_env.py`: the real-A11 park test now steps the real env
  through the trainer's real StepHold (hold 6) and TerminalGuard, with a training-marked file and a ppo_fix.json
  built from their summaries.
  - StepHold moved = guard extreme-time rows = evidence TIMEOUT ends; mismatches 0.
  - The header carries the pinned referee inputs.
  - Every timeout passes the independent derivation.
  - E3 PASSES under a11_tiers5 when a D2 end exists, FAILS under runtime_cap, and fails with a guard mismatch.
- `tasks/hazard_nav/test_train_mix_d2_env.py`: the iceberg park+seek probes pass everything except E3. E3 fails
  only for the missing training file: 0 off-deadline ends, D2 ends present.

## 13. Coordinator decision (a): the training file evidences the conversion, the probes the classes

Coordinator decision of 2026-12-10, option (a). Reason: training episodes end by success, collision or line_short
long before their 55-67 s tiers5 deadlines (run_1: 117 training episodes, the longest 46.5 s; section 12). So no
budget can guarantee a deadline-driven training timeout. Section 12's requirement of one is dropped. This is a
follow-up commit on top of c100052; history is not rewritten.

E3 now passes only if all of these hold (scripts/check_mix_d2_smoke.py, `check`, the E3 block):
1. **Training file** (header meta.probe = null):
   - at least 1 TIMEOUT-coded end. line_short ends count. A deadline-driven one is NOT required. With none at all
     E3 fails: "no TIMEOUT-coded end in the training file".
   - Every training TIMEOUT end passes its own rule: line_short within 0 < elapsed <= deadline + 1e-6; any other
     timeout at its independently derived deadline, within one control period.
   - Under a11_tiers5, ppo_fix.json is unchanged from section 12: StepHold timeouts_moved_to_terminated = guard
     extreme_time_end_rows = the TIMEOUT ends in the training evidence, at least 1; 0 guard mismatches; bootstrap
     off and its flag off; 0 episodes started and ended inside one hold; hold 6; consistent; block rw_terminal
     tiers5.
2. **Per-class deadline ends come from the probe files** (header meta.probe.driver in PROBE_DRIVERS = park, seek;
   train_journal_ppo.py writes `{"driver", "steps"}` there). Calm, D1 and D2 each need at least 1 timeout at its
   independently derived deadline. Missing classes are named ("missing ['D1']"). A training file's deadline ends do
   not count toward the classes.
3. No timeout in any file is off its own deadline, mislabelled or non-finite (unchanged).
4. Park/seek files alone still fail: "no training-smoke file".

The E3 detail now prints:
- the probe deadline ends per class, calm / D1 / D2;
- per training file: TIMEOUT ends, deadline-driven ends (and D2), line_short ends, and the StepHold/guard counts.

The pack build pins the new E3 line, the no-TIMEOUT refusal, the per-class `missing` line and `PROBE_DRIVERS` in
the checker and the recorder (make_pack_pfmix.py SMOKE_RELIES).

### Tests (r10, on the LF copy rigidfix_tests_20261210/lf_509098b_e3fix; logs e3fix_logs/r10_*)
- `scripts/test_check_mix_d2_smoke.py`: 18 OK.
  - By default, every check gets a park probe file (`good_park`) with calm / wind D1 / current D2 ends at their own
    deadlines.
  - `test_decision_a_training_file_evidences_the_conversion_probes_the_classes` replaces section 12's
    training-file test.
  - It PASSES: a training file whose only timeout is line_short, plus a park file covering calm/D1/D2. The detail
    shows line_short 1 and deadline_driven 0. A seek probe can supply the classes too.
  - It FAILS:
    - park alone;
    - a training file without an explicit probe null;
    - a training line_short end one tick late;
    - a training timeout off its deadline;
    - a training file with 0 TIMEOUT ends;
    - a park file lacking calm, D1 or D2 (each case; the missing class is named);
    - classes present only in the training file;
    - no ppo_fix.json;
    - the 14 ppo_fix tampers (mismatch, bootstrap, counts, hold, consistency, tiers5, ...);
    - equal counts that differ from the evidence;
    - a tiers5 ppo_fix under runtime_cap.
- `tasks/path_following/tests_journal/test_train_mix_d2_env.py`: 4 OK.
  - The real-A11 training-marked file (real StepHold / TerminalGuard: moved 11 = guard rows 11 = evidence, 0
    mismatches) is judged together with the same real ends written as a park probe (another run id).
  - Results: E3 PASSES under a11_tiers5 (classes calm, D1, D2 present) and FAILS under runtime_cap.
  - The training file alone fails ("missing ['calm', 'D1', 'D2']"); the park file alone fails ("no
    training-smoke file"); a guard mismatch fails.
- `tasks/hazard_nav/test_train_mix_d2_env.py`: the iceberg probes now carry meta.probe as train_journal_ppo writes
  it. Every item except E3 passes. E3 fails only for the missing training file: 0 off-deadline ends, and D2 probe
  ends at their deadline (the per-class count is parsed from the detail; r10: calm / D1 / D2 = 4 / 2 / 2, none
  missing). 3 OK, 175 s.
- `scripts/test_mix_d2_evidence_trainer.py` (pytest): 4 passed. `tasks/_shared/conditions/tests/test_training_mixture_d1_d2.py`: 24 OK
  (1 skipped). Neither changed.

## 14. Coordinator 12-10: train to convergence (extension loop) and last-segment selection

Nothing in this tree changes. The code is the pack runner `PACK_PFMIX_D2_20261210/src/run_pf_mix.py`, which is not
part of this repository. This section records the change at the commit the pack is built from.

Pack files after the change (sha256):

- `src/run_pf_mix.py`: 838783a1888ceb7f7bc75e3a169f308730b7e4fd7320751e1b0a7ed5ac7d1728
- `check_pfmix.py`: 07560b3c62e9a87f462e491c4c000e6052ef8b9b7a40a7eade7ee74c60694fa6
- `make_pack_pfmix.py`: 11eedab2275d608c12f371b5094a93bb60e3d82f74bcd524e4b9eae00fbafb07

### The loop (`extend_until_flat`)

- The 32000-step run trains first. Then the flat check runs on the latest segment.
- While that segment is not flat, extension k (k = 1, 2, ..., no cap) runs:
  - 16000 steps, named NAME + `x<k>`;
  - warm start from the previous segment's `final.pt` (the 32000 run for x1), with its sha256 pinned;
  - built from the seed's own training arguments, so it carries exactly one warm start.
- The loop ends on the verdicts `flat`, `too few bins` and `no training-return bins`. Only `flat` counts as flat.
- Before each new extension:
  1. The dead-man (`fits`). If it fails, the log says `NO-TIME-TO-EXTEND`.
  2. The per-box money guard. If it fails, the log says `NO-BUDGET-TO-EXTEND`.
  3. The extension's own dry run. Its plan may differ from its source segment's (and the 32000 run's) only in
     budget and warm start.
  4. Both gates again, then the training.
- Each extension is evaluated at the same ten grid points (10 % .. 100 % of its 16000 steps). The trainer keeps a
  checkpoint every budget / 50 = 320 steps (`train_journal_ppo.py`).
- Flat reading: 42L2's rule (`DEMO_judge_42r6/training_curve.py` last20) applied to the extension's own training
  record and own budget, i.e. the last 20 % of its own 16000 steps. `--offset` is a plot option only. Caveat: the
  slope is scaled over a 3200-step span instead of 6400, which makes 'flat' somewhat easier to reach than at 32000.
- Resume:
  - A segment already trained is not gated, dry-run or trained again; its grid certificates are reused.
  - A half-written one is restarted from scratch once by `train()`.
  - One with a recorded failure ends the loop.

### Money guard

- `BOX_CAP_CNY = 28.0` (84 / 3) and `RATE_CNY_PER_H = 2.08`.
- An extension starts only when (rented so far + its estimate + the packing / pulling margin `MARGIN_S`) x 2.08
  stays within 28.
- The estimate is: training at the measured speed + 10 grid evaluations + 2 current-0.5 evaluations at 180 s each +
  `TAIL_S`.
- Rented so far starts at the earliest PID-1 start this box was seen with, recorded in `RENT_START.json` across
  reboots. An unknown start refuses to extend.

### Selection (`select_final`)

- `select_d02` runs on the LAST segment only, at its ten grid points, with the unchanged rule: most v-next
  successes, then more on time, then the later checkpoint.
- That segment is the one finally judged flat. If the loop stopped first (no time, no budget, a refused or failed
  extension, or a verdict without a fit), it is the last completed segment, marked `not flat`:
  - in the log: `FINAL-SEGMENT ... NOT FLAT (...)`;
  - in RESULT.json: `final_segment.<run>.status`, plus `stopped`.
- Current 0.5 runs on that segment's last checkpoint, and on the chosen checkpoint when it is not the last.
- Earlier segments (the 32000 run, x1 .. x(N-1)) keep their grid evaluations. They are reported under
  `earlier_segments` with `candidate: false`.
- With 0 extensions, this is exactly the previous selection of the 32000 run (tag `main`).

### Tests (check_pfmix.py `ext_loop_tests`, simulated box, the loop and selection code real)

- 0 extensions.
- 2 extensions, then flat. x2 is warm-started from x1/final.pt.
- The money guard stops before x2. Selection comes from x1, marked `not flat`.
- The dead-man stops before x1.
- A resume inside x2.
- A recorded failure of x2 is not rerun.
- A refused dry run.
- The money arithmetic and an unknown start.
- `RENT_START.json` keeps the earliest boot.
- `ext_run` refuses k of 0, -1, True and 1.0.
- `work()` calls `train` once and leaves extensions and selection to the two functions.

UNVERIFIED: that PID 1 of an AutoDL container starts when the instance is powered on (checked on WSL only). If it
starts earlier, the guard overcounts the spend and stops extending early. It never overspends.

## 15. Coordinator decision on GPT r10 (pack runner; nothing in this tree changes)

This section replaces the flat reading and the money rule of section 14. Pack files after the change (sha256):

- `src/run_pf_mix.py`: 69c304275f452aec1202882faaa02c708c425f871c57592f1fd0dbc74f534772
- `check_pfmix.py`: 13966f76f89f82886fc2497aa48809c6dcd8e2a819f5738d497a60bd8fd5f3be
- `make_pack_pfmix.py`: 2e259654e9b8c46e5d70b27589e620b946ad09e06f99b5cc682452ff43d17e45

### GPT r10 items fixed

- **Item 1: one completion rule (`trained`).** A run counts as trained when it has a completed record and
  `final.pt`, and its end is not recorded as failed in job_status.json. A recorded failure wins over the files.
  `train()` uses the same rule on resume.
- **Item 2: the final segment needs all ten valid grid cells (`grid_complete`).** Without them, `select_d02` is not
  run and no winner is published. The segment is marked `selection incomplete` in the log (`SELECTION-INCOMPLETE`),
  in `final_segment.<run>.selection` and in `failed`. Current 0.5 still runs on its last checkpoint.
- **Item 4: no silent end.** If the flat check ends the loop without 'flat' (`too few bins`,
  `no training-return bins`, or the new `invalid training-return bins` for non-finite values or a segment with the
  wrong budget), `stopped` is set to `flat check inconclusive (<verdict>)` and the log says `FLAT-INCONCLUSIVE`.
- Item 3 and the three optional notes are unchanged, as decided.

### Money guard

- A segment starts only if spent so far + `SEGMENT_COST_CNY` (6.0) <= `BOX_CAP_CNY` (28). A running segment is never
  interrupted.
- One check is kept from before: the segment's typical cost at this box's measured speed (training + 12 x 180 s +
  0.5 h packing) must also be <= 6.0, so the 6.0 assumption holds on this box.
- Dropped: the old estimate (worst-case timeouts + 2.75 h pull margin, about 13.5 CNY per segment). It would have
  blocked every extension and is hard to quote. The dead-man time check (`fits`) is unchanged.

### Flat check (`flat_chain`)

- The flat check now uses the controls' yardstick. The 32000 run and x1 .. xk sit on one cumulative step axis.
- The 32000 run keeps its own 320-step bins. Each extension's 1 % bins (160 steps) are merged in twos, weighted by
  episodes, into the same 320-step bins.
- 42L2's last-20 % rule (same pairing, thresholds and t values) is applied to the last 6400 steps of the whole curve,
  which may span segments. The per-segment 3200-step window is no longer used.
- With 32000 steps and no extension, it is `last20(bins, 32000)` exactly. On 42L2 it gives curve_42L2.json's `last20`
  dict exactly (`flat`), and the 43L2 / 44L2 RESULT verdicts still match.

### Tests (check_pfmix.py)

- New: a live `train()` failure; inconclusive stops; an incomplete grid (9 of 10 for x1, and for the 32000 run); the
  completion rule, including `train()` on resume; the new money arithmetic.
- `flat_chain`:
  - 42L2 exactly;
  - 32000 + x1, with the merge and the window checked independently;
  - a window spanning two segments;
  - a wrong budget and a missing record.
