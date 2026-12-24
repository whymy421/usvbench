# USVBench 共享训练改动（00_shared）

工作树基准为 `58a23b8`。本轮按验收冲突停止，尚未标记完成。

## 需要审核人裁定

S-P2 明确接受五种扰动的 14 局块（4 局平静、5 局 D1、5 局 D2）。本轮选用这个方案，每种扰动在每块各占一个 D1 和一个 D2。审核人提供的 `_accept_common.py:108` 按每个环境 240 局汇总，240 = 17 × 14 + 2，最后两局是随机排列的下一块前缀。堡垒 `test_accept_fortress.py:161` 却要求这个截断样本的 D1 和 D2 总数完全相等。实际 D1 为 5489，D2 为 5483，平静占比 4388/15360；两个被排除的家族都是零。港口的同类断言也失败。两者的 200 步训练环境检查通过。移动水域每块 20 局，240 恰好是整块，6/7/7 和两档各 35% 的验证通过。

请裁定五种扰动按完整块验收，或明确统一要求 20 局。已保留 14 局方案、原始失败和验收文件。R1–R6 均未裁定该采样窗口问题。

## 改动与决定

行号为当前工作树行号。对应需求为 00_shared 的共享表行号，R 为复审裁定。

| 文件及行号 | 改动、原因和依据 |
|---|---|
| `tasks/hazard_nav/a11_route.py:46,60,134` | 第 1 行、规则 6。v2 之后在剩余时间的一半内从 50 线性下降到 10；宽度非正时返回 10。沿用现有插值和分发入口。按 R2 同步路线模块的堡垒起点名单。按 S-P1 保留 reach 的新训练曲线。 |
| `tasks/_shared/a11_family.py:696`、`tasks/harbor_mission/a11_harbour.py:400`（核对现有调用） | 第 2 行。共享结算已调用子类 settled，港口 route max 已从 arrival_for 进入 arrival_new。复用这一条调用链。驻泊和路径避险的专属 route 开关和新增结算留给 03、04。 |
| `tasks/_shared/ppo_vnext_a11.py:213,232,403,719` | 第 3 行、R1、R2。增加 dangerous_for 和任务默认值表；无显式配置的训练环境同样取任务默认值。港口两种拼法均可查询。保留旧调用的 60 回退。允许堡垒训练使用中途起点。 |
| `scripts/ppo_vnext_a11.py:21,304,499,506` | 第 4 行、R1。训练计划按任务取默认值，仅六个新任务拒绝不匹配的危险惩罚；显式值仍需 tiers5。旧任务的显式覆盖沿用原校验。 |
| `tasks/_shared/conditions/training_mixture.py:106,132,263,273,288,326,328,341,358,420,428,543,546` | 第 5 行、S-P2、R3。新任务 d1_d2 从考试表读取排除项，块、门控、预设、权重、摘要都按有效扰动计算。五种取 4/5/5，七种取 6/7/7。移动水域按 05 的 MW-P1，六种扰动每块各占一对，额外一对按套件顺序逐块轮换；子轴按实际出现次数轮换，记录长期精确权重。 |
| `scripts/train_journal_ppo.py:29,553,562,1126` | 第 6 行、R3。实际混合对象决定默认平静局数和是否启用突然出现障碍，预检记录实际值以供训练重建。现有检查只在动态套件入选时才拒绝，排除后移动水域自然获准。沿用重建摘要比对。 |
| `tasks/_shared/training_hazards.py:286,305,317` | 第 5–6 行。排除项在训练池使用 D0，避免触发在线准入或预取。 |
| `tasks/hazard_nav/training_pool.py:39,41`、`tasks/harbor_mission/training_pool.py:51,53`、`tasks/station_keeping/training_pool.py:33,35` | 第 5–6 行。三个训练池原本只让 calm arm 使用关闭的动态套件。新任务有混合训练但没有动态障碍时也要通过同一 D0 检查，才能实际创建训练环境。 |
| `tasks/hazard_nav/test_a11_route_more.py:52,60,310,314,349` | 第 1 行及 R2。覆盖刚过 v2、中段、触底和退化宽度；真实回合检查新分数区间。堡垒入允许名单，reach 仍拒绝中途起点。 |
| `tasks/harbor_mission/test_a11_harbour_route.py:303` | 第 1–2 行。按该回合实际宽度独立计算越线一秒的得分，保留前三个锚点断言。 |
| `tasks/_shared/conditions/tests/test_training_mixture_d1_d2.py:359,960,963,986` | 第 5–6 行、R3、R6。把驻泊“两类障碍均按 J10 上调”的旧 d1_d2 断言更新为两类均排除；旧 docking 的 J10 断言保留。移动水域检查每块档位数、六块轮转、动态门关闭、预检放行及旧 d1 行为。 |
| `scripts/a11_family_test_support.py:315,333`、`tasks/harbor_mission/test_a11_harbour_progress.py:415`、`tasks/harbor_mission/test_a11_harbour_astern_refund.py:49,62` | R4。沿用原轨迹、折扣和 23 分区间宽度；第 N 个 PPO 步终止仅改变末步奖励，区间两端各平移 −25 × gamma^(N−1)。从 [−71, −48] 变为两条冲撞轨迹打印的 [−95.6, −72.6]（各自按实际步数计算，显示一位小数）。港口倒车退款用例对应实测回报 −84.1401、−84.1218。港口进度回归中，撞障轨迹的 110 个 PPO 步给出 [−95.7, −72.7]，实测 −84.379。其他任务和其他层级沿用原区间。 |

按 S-P3 沿用现有接口和验收字段。R5 指定的三个文件均与 `git show HEAD:<路径>` 逐字节相等，且 CR 字节数均为 0；无需写入。保留了起始工作树状态。没有提交。任务 03、04 专属的路径避险准入、七任务名单及相应测试移交后续轮次。

## CPU 测试原始输出

以下与同目录的 `CHANGES_00_shared_test_output.txt` 配套。命令和退出码标识各次运行；两者之间为合并的原始标准输出和标准错误。未使用 GPU 或 Isaac Sim。

## 测试退出状态

- test_accept_fortress.py Crash.test_C1_default_and_refusal Mix Rollout（退出 1） AssertionError: 5489 != 5483
- test_accept_harbour.py Mix Rollout（退出 1） AssertionError: 5489 != 5483
- test_g28_text_contracts.py（退出 1） FileNotFoundError: [Errno 2] No such file or directory: '<LOCAL>/D_Consolidated_20260929\\claude code\\codex_tasks\\20261106_g77_ppo_step1\\work\\g77dev_39_newtasks_wt\\scripts/CLASSICAL_BASELINE.md'
- test_g19b_mixture_on_v25.py（退出 1） ModuleNotFoundError: No module named '_f0_shared.hazard_nav'
- test_g31_training_levels.py（退出 1） AssertionError: 7.5 != 5.0 within 12 places (2.5 difference) : ('scatter', 'blueboat_v2')
- test_dock_pilot_20261201.py（退出 1） ModuleNotFoundError: No module named 'gymnasium'
- test_a11_route_more.py（退出 1） AssertionError: Items in the second set but not the first:
- test_dock_t20_20261202.py（退出 1） PermissionError: [WinError 32] 另一个程序正在使用此文件，进程无法访问。: '<LOCAL>/AppData\\Local\\Temp\\a11p2-test-6amjoywa\\progress.log' / PermissionError: [WinError 32] 另一个程序正在使用此文件，进程无法访问。: '<LOCAL>/AppData\\Local\\Temp\\a11p2-test-px9oi5x9\\progress.log' / AssertionError: 'a11-vnext-stage3-v19' != 'a11-vnext-stage3-v16'

本轮在验收冲突处停止。旧考试指纹在最终 R2 改动后复验通过。test_a11_route_more.py 初跑暴露了堡垒两份起点名单不同步，修正后整文件 11 项复跑通过。所有编辑过的测试文件均已有成功的整文件运行。其他回归中出现的缺文件、缺 gymnasium、旧版本号和旧障碍距离断言均保留原始输出，未更改对应测试。

共记录 31 次执行，23 次退出码为 0。原始日志包含初跑和复跑。

~~~~text

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_old_exam_fingerprints.py 
test_six_old_tasks (__main__.OldExamFingerprints.test_six_old_tasks) ... ok

----------------------------------------------------------------------
Ran 1 test in 65.909s

OK

  docking ('c7a9b212d79e64d2f423b49c05a9b1b966cea10955d355928a197dc8bdb406e7', 600, 15, 46)

  path_following ('c25baefb2b259b8bd0eedd91a9d7845bf0c59ae5e49767423bffb73f43dbc14d', 600, 15, 45)

  iceberg ('fba18590c5a1b1b020e5d622f08e98e8a4f2439d429d5672d5d3f7942f2aeefd', 600, 5, 44)

  ring ('710409a8539165aa69d9507d2ac9d59ec6d0cb309ac7f8c807d889ccba72828e', 600, 2, 44)

  forced_crossing ('188383eb391b3a5378f77424c5c294bfe257fa56ed8ed01cb56e4788d33fe7c3', 600, 2, 44)

  reach ('20faa0572b64a175c4e91ede4b1c828d695bef4047533d4b3258df722acd594c', 600, 1, 44)

[exit 0]

$ python -B tasks\_shared\conditions\tests\test_training_mixture_d1_d2.py
test_entry_point_refuses_d1_d2_where_the_dynamic_suite_is_not_state_anchored (__main__.Hazards.test_entry_point_refuses_d1_d2_where_the_dynamic_suite_is_not_state_anchored) ... ok
test_moving_basin_appearing_only_and_legacy_d1 (__main__.Hazards.test_moving_basin_appearing_only_and_legacy_d1) ... ok
test_attach_order_and_guards (__main__.LayerLevels.test_attach_order_and_guards) ... ok
test_every_level_row_equals_a_layer_built_at_that_level (__main__.LayerLevels.test_every_level_row_equals_a_layer_built_at_that_level) ... ok
test_layer_config_at_level_2 (__main__.LayerLevels.test_layer_config_at_level_2) ... ok
test_perception_runtime_must_be_the_exact_effective_settings (__main__.LayerLevels.test_perception_runtime_must_be_the_exact_effective_settings)
GPT r2 item 1: a mode-d1_d2 stamp whose perception runtime disagrees with the effective settings in ANY ... ok
test_staggered_resets_match_direct_layers (__main__.LayerLevels.test_staggered_resets_match_direct_layers)
GPT r1 item 4: rows end their episodes at DIFFERENT control steps (lengths 5 .. 22 steps, varying per ... ok
test_stamps_context_and_certificate_refusal (__main__.LayerLevels.test_stamps_context_and_certificate_refusal) ... ok
test_stand_in_runs_every_row_calm (__main__.LayerLevels.test_stand_in_runs_every_row_calm) ... ok
test_axis_cycles_per_level (__main__.Sampler.test_axis_cycles_per_level) ... ok
test_blocks_6_suites_calm5_d1_6_d2_6 (__main__.Sampler.test_blocks_6_suites_calm5_d1_6_d2_6) ... ok
test_blocks_7_suites_calm6_d1_7_d2_7 (__main__.Sampler.test_blocks_7_suites_calm6_d1_7_d2_7) ... ok
test_calm_slots_are_configurable (__main__.Sampler.test_calm_slots_are_configurable) ... ok
test_digest_recomputes_from_the_stamp (__main__.Sampler.test_digest_recomputes_from_the_stamp) ... ok
test_exact_weights_and_realised_shares (__main__.Sampler.test_exact_weights_and_realised_shares) ... ok
test_hazard_doses_and_exceptions (__main__.Sampler.test_hazard_doses_and_exceptions) ... ok
test_new_stream_groups_and_digest (__main__.Sampler.test_new_stream_groups_and_digest) ... ok
test_pure_function_of_the_key_and_reset_order (__main__.Sampler.test_pure_function_of_the_key_and_reset_order) ... ok
test_record_checks_level_counts_delivery_and_preflight (__main__.Sampler.test_record_checks_level_counts_delivery_and_preflight)
GPT r1 item 3: ppo_training_record.check_mixture_d1_d2 / check_preflight_mixture accept a consistent ... ok
test_refusals (__main__.Sampler.test_refusals) ... ok
test_stamp_contents (__main__.Sampler.test_stamp_contents) ... ok
test_default_component_level_is_the_463a64f_referee_label (__main__.UnchangedGolden.test_default_component_level_is_the_463a64f_referee_label)
journal_referee_vnext.episode_components / ppo_vnext_a11.components_for now read component_level; in ... ok
test_default_constructor_fields (__main__.UnchangedGolden.test_default_constructor_fields) ... ok
test_default_mixture_equals_the_463a64f_golden (__main__.UnchangedGolden.test_default_mixture_equals_the_463a64f_golden) ... ok
test_default_mixture_layer_is_identical_to_463a64f (__main__.UnchangedSideBySide.test_default_mixture_layer_is_identical_to_463a64f) ... ok
test_no_mixture_layer_is_identical_to_463a64f (__main__.UnchangedSideBySide.test_no_mixture_layer_is_identical_to_463a64f) ... ok
test_old_and_new_mixture_stamps_and_digests_agree (__main__.UnchangedSideBySide.test_old_and_new_mixture_stamps_and_digests_agree) ... ok

----------------------------------------------------------------------
Ran 27 tests in 23.071s

OK

[exit 0]

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_old_exam_fingerprints.py
test_six_old_tasks (__main__.OldExamFingerprints.test_six_old_tasks) ... ok

----------------------------------------------------------------------
Ran 1 test in 71.530s

OK

  docking ('c7a9b212d79e64d2f423b49c05a9b1b966cea10955d355928a197dc8bdb406e7', 600, 15, 46)

  path_following ('c25baefb2b259b8bd0eedd91a9d7845bf0c59ae5e49767423bffb73f43dbc14d', 600, 15, 45)

  iceberg ('fba18590c5a1b1b020e5d622f08e98e8a4f2439d429d5672d5d3f7942f2aeefd', 600, 5, 44)

  ring ('710409a8539165aa69d9507d2ac9d59ec6d0cb309ac7f8c807d889ccba72828e', 600, 2, 44)

  forced_crossing ('188383eb391b3a5378f77424c5c294bfe257fa56ed8ed01cb56e4788d33fe7c3', 600, 2, 44)

  reach ('20faa0572b64a175c4e91ede4b1c828d695bef4047533d4b3258df722acd594c', 600, 1, 44)

[exit 0]

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_fortress.py Crash.test_C1_default_and_refusal Mix Rollout
test_C1_default_and_refusal (__main__.Crash.test_C1_default_and_refusal) ... ok
test_no_dynamic_no_appearing (__main__.Mix.test_no_dynamic_no_appearing) ... FAIL
test_200_ticks (__main__.Rollout.test_200_ticks) ... ok

======================================================================
FAIL: test_no_dynamic_no_appearing (__main__.Mix.test_no_dynamic_no_appearing)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_fortress.py", line 161, in test_no_dynamic_no_appearing
    self.assertEqual(lvl[1], lvl[2])
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^
AssertionError: 5489 != 5483

----------------------------------------------------------------------
Ran 3 tests in 11.315s

FAILED (failures=1)

  fortress d1_d2 schedule: families {'calm': 4388, 'current': 2193, 'wind': 2196, 'perception': 2192, 'waves': 2194, 'actuator': 2197}, levels {0: 4388, 1: 5489, 2: 5483}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  fortress rollout: {'ticks': 200, 'episode_ends': 0, 'obs_dim': 44}

[exit 1]

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_moving_water.py Reward.test_A1_new_family_smoothed Crash Mix
test_A1_new_family_smoothed (__main__.Reward.test_A1_new_family_smoothed) ... ok
test_C1_default_and_refusal (__main__.Crash.test_C1_default_and_refusal) ... ok
test_M1_appearing_only_30_35_35 (__main__.Mix.test_M1_appearing_only_30_35_35) ... ok

----------------------------------------------------------------------
Ran 3 tests in 1.844s

OK

  moving water d1_d2 schedule: block 20, families {'calm': 4608, 'perception': 1792, 'waves': 1792, 'current': 1792, 'appearing': 1792, 'wind': 1792, 'actuator': 1792}, levels {0: 4608, 1: 5376, 2: 5376}

[exit 0]

$ python -B tasks\harbor_mission\test_a11_harbour_astern_refund.py
test_on_vs_off (__main__.FamilyRefund.test_on_vs_off) ... ok

----------------------------------------------------------------------
Ran 1 test in 181.835s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  spec 17 item 8, harbour BlueBoat (family engine, 10 Hz, from the PPO feed):
  trajectory                     tier               event on  event off      diff  spec-4 interval  inside  charged  refunded  paid
  on_time                        on_time             57.6955    57.6955   0.00000  [  37.0,   60.0]  True     0.000  False     0.000
  on_time+astern 3.5 s           on_time             41.1957    56.7483 -15.55262  [  37.0,   60.0]  True    15.601  False     0.000
  safe (stay)                    safe_failure        -6.5859    -6.5859   0.00000  [ -16.0,   -4.0]  True     0.000  True      0.000
  abnormal (astern 5 s)          abnormal_timeout   -25.2276   -25.2276  -0.00000  [ -36.0,  -20.0]  True    17.426  True     18.643
  dangerous (rush)               dangerous          -84.1401   -84.1401   0.00000  [ -95.6,  -72.6]  True     0.000  True      0.000
  dangerous (astern 4 s, rush)   dangerous          -84.1218   -84.1218   0.00000  [ -95.6,  -72.6]  True    16.198  True     16.407

[exit 0]

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_harbour.py Mix Rollout
test_no_dynamic_no_appearing (__main__.Mix.test_no_dynamic_no_appearing) ... FAIL
test_200_ticks (__main__.Rollout.test_200_ticks) ... ok

======================================================================
FAIL: test_no_dynamic_no_appearing (__main__.Mix.test_no_dynamic_no_appearing)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_harbour.py", line 140, in test_no_dynamic_no_appearing
    self.assertEqual(lvl[1], lvl[2])
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^
AssertionError: 5489 != 5483

----------------------------------------------------------------------
Ran 2 tests in 18.402s

FAILED (failures=1)

  harbour d1_d2 schedule: families {'calm': 4388, 'current': 2193, 'wind': 2196, 'perception': 2192, 'waves': 2194, 'actuator': 2197}, levels {0: 4388, 1: 5489, 2: 5483}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  harbour rollout: {'ticks': 200, 'episode_ends': 0, 'obs_dim': 51}

[exit 1]

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_scatter.py Reward.test_A1_smoothed_arrival Crash Mix
test_A1_smoothed_arrival (__main__.Reward.test_A1_smoothed_arrival) ... ok
test_C1_default_and_refusal (__main__.Crash.test_C1_default_and_refusal) ... ok
test_C1_episode (__main__.Crash.test_C1_episode) ... ok
test_both_families_30_35_35 (__main__.Mix.test_both_families_30_35_35) ... ok

----------------------------------------------------------------------
Ran 4 tests in 9.407s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  scatter d1_d2 schedule: families {'calm': 4608, 'perception': 1536, 'waves': 1536, 'current': 1536, 'appearing': 1536, 'dynamic': 1536, 'wind': 1536, 'actuator': 1536}, levels {0: 4608, 1: 5376, 2: 5376}

[exit 0]

$ python -B tasks\harbor_mission\test_a11_harbour_route.py
test_direct_arrival_scores_65 (__main__.DirectArrival.test_direct_arrival_scores_65)
2026-12-10 (总管): the arrival anchor is T_direct + the required 5 s hold (the env's required hold = the ... ok
test_reverse_pays_nothing_back (__main__.Episodes.test_reverse_pays_nothing_back)
Backing 1.5 m and coming back: the progress term never goes down, so the backing costs nothing and the ... ok
test_witness_mission (__main__.Episodes.test_witness_mission)
Along the witness to a success: the progress never decreases, ends at ~30 (R ~ 0 in the berth), the three ... ok
test_legs (__main__.Fields.test_legs)
Every target has a value; C_k adds up; R = 0 at the berth point; R0 > the straight start -> berth distance; ... ok
test_passed_none_is_the_contract_reset (__main__.OracleDefault.test_passed_none_is_the_contract_reset) ... <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\harbor_mission\harbor_journal.py:505: UserWarning: Creating a tensor from a list of numpy.ndarrays is extremely slow. Please consider converting the list to a single numpy.ndarray with numpy.array() before converting to a tensor. (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\pytorch\torch\csrc\utils\tensor_new.cpp:256.)
  self.gate_mid[ids] = torch.as_tensor(gate_midpoints, dtype=F64).reshape(k, 3, 2)
ok
test_mid_route_start_finishes (__main__.Starts.test_mid_route_start_finishes)
A mid-route start sailed along the rest of the witness succeeds (the pre-latched transit keeps the entry ... ok
test_route_starts (__main__.Starts.test_route_starts)
40 % formal (none of the 16 rows here is an intruder episode), the others on the four segments: the hull ... ok
test_preflight (__main__.Tables.test_preflight) ... ok
test_prices (__main__.Tables.test_prices) ... ok

----------------------------------------------------------------------
Ran 9 tests in 241.937s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  harbour direct arrival: T_direct 24.36 + 5 s hold -> 65 (old anchor gave 63.54)
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  harbour rw_route max along the witness: progress [30.0, 30.0], gates [17.0, 17.0], tiers ['on_time', 'late'], values [65.0, 21.997]
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  harbour mid-route starts sailed to the berth: {'route_before_field': 1, 'route_mid_field': 4, 'route_before_mouth': 1, 'route_after_exit': 5}; outcomes {'route_before_mouth': {'on_time': 3}, 'route_after_exit': {'late': 6, 'on_time': 2}, 'route_mid_field': {'late': 4, 'dangerous': 1}, 'route_before_field': {'late': 2}, 'formal': {'late': 5}}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  harbour route starts: {'formal': 5, 'route': 11, 'intruder_formal': 0, 'no_point': 0, 'tries': 41, 'segments': [1, 4, 5, 1], 'share_without_intruders': 0.6}

[exit 0]

$ python -B scripts\test_g28_text_contracts.py
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\test_g28_text_contracts.py", line 79, in <module>
    function()
    ~~~~~~~~^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\test_g28_text_contracts.py", line 70, in test_citations_and_corrections
    baseline = read("scripts/CLASSICAL_BASELINE.md")
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\test_g28_text_contracts.py", line 30, in read
    with open(os.path.join(REPO, relative), encoding="utf-8") as handle:
         ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '<LOCAL>/D_Consolidated_20260929\\claude code\\codex_tasks\\20261106_g77_ppo_step1\\work\\g77dev_39_newtasks_wt\\scripts/CLASSICAL_BASELINE.md'

[exit 1]

$ python -B scripts\test_warm_start_20261206.py

[exit 0]

$ python -B scripts\tests_journal_glue\test_g19b_mixture_on_v25.py
test_mixture_env_never_produces_a_certificate_header (__main__.DiagnosticOverridesNeverTrain.test_mixture_env_never_produces_a_certificate_header) ... ERROR
test_smoke_purpose_mixture_attaches (__main__.DiagnosticOverridesNeverTrain.test_smoke_purpose_mixture_attaches) ... ok
test_wind_coefficient_and_rollpitch_overrides_are_refused (__main__.DiagnosticOverridesNeverTrain.test_wind_coefficient_and_rollpitch_overrides_are_refused) ... ok
test_monitor_reports_nothing_on_gated_off_rows (__main__.GreenWaterSilentOffWaves.test_monitor_reports_nothing_on_gated_off_rows) ... ERROR
test_gated_off_rows_spawn_exactly_as_in_a_calm_env (__main__.SpawnOnWaves.test_gated_off_rows_spawn_exactly_as_in_a_calm_env) ... ERROR
test_no_mixture_path_keeps_every_reset_row (__main__.SpawnOnWaves.test_no_mixture_path_keeps_every_reset_row) ... ok

======================================================================
ERROR: test_mixture_env_never_produces_a_certificate_header (__main__.DiagnosticOverridesNeverTrain.test_mixture_env_never_produces_a_certificate_header)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\tests_journal_glue\test_g19b_mixture_on_v25.py", line 151, in test_mixture_env_never_produces_a_certificate_header
    env.reset()
    ~~~~~~~~~^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\tests_journal_glue\glue_fixtures.py", line 259, in reset
    self._reset_idx(torch.arange(self.num_envs))
    ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\tests_journal_glue\glue_fixtures.py", line 285, in _reset_idx
    self.journal_reset(ids, torch.full((ids.numel(),), self.axis_rad, dtype=torch.float64),
    ~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                       self.episode_counter[ids].clone(),
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                       reference_route_length_m=torch.full((ids.numel(),), float(math.hypot(*self.goal_xy)),
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                                                           dtype=torch.float64))   # G28 outage rule
                                                           ^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\journal_env_mixin.py", line 1144, in journal_reset
    self._journal_sa_reset(ids.tolist(), episodes, poses, lengths)
    ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\journal_env_mixin.py", line 722, in _journal_sa_reset
    context, regions = self._journal_sa_inputs(i, episode)
                       ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\journal_env_mixin.py", line 685, in _journal_sa_inputs
    module = families.family_module(cfg.journal_task)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\conditions\appearing\families.py", line 31, in family_module
    return import_module(_root() + "." + _MODULE[FAMILY_OF_TASK[task]])
  File "<LOCAL>/Python313\Lib\importlib\__init__.py", line 88, in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
           ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<frozen importlib._bootstrap>", line 1387, in _gcd_import
  File "<frozen importlib._bootstrap>", line 1360, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1310, in _find_and_load_unlocked
  File "<frozen importlib._bootstrap>", line 488, in _call_with_frames_removed
  File "<frozen importlib._bootstrap>", line 1387, in _gcd_import
  File "<frozen importlib._bootstrap>", line 1360, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1324, in _find_and_load_unlocked
ModuleNotFoundError: No module named '_f0_shared.hazard_nav'

======================================================================
ERROR: test_monitor_reports_nothing_on_gated_off_rows (__main__.GreenWaterSilentOffWaves.test_monitor_reports_nothing_on_gated_off_rows)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\tests_journal_glue\test_g19b_mixture_on_v25.py", line 108, in test_monitor_reports_nothing_on_gated_off_rows
    env.reset()
    ~~~~~~~~~^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\tests_journal_glue\glue_fixtures.py", line 259, in reset
    self._reset_idx(torch.arange(self.num_envs))
    ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\tests_journal_glue\glue_fixtures.py", line 285, in _reset_idx
    self.journal_reset(ids, torch.full((ids.numel(),), self.axis_rad, dtype=torch.float64),
    ~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                       self.episode_counter[ids].clone(),
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                       reference_route_length_m=torch.full((ids.numel(),), float(math.hypot(*self.goal_xy)),
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                                                           dtype=torch.float64))   # G28 outage rule
                                                           ^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\journal_env_mixin.py", line 1144, in journal_reset
    self._journal_sa_reset(ids.tolist(), episodes, poses, lengths)
    ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\journal_env_mixin.py", line 722, in _journal_sa_reset
    context, regions = self._journal_sa_inputs(i, episode)
                       ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\journal_env_mixin.py", line 685, in _journal_sa_inputs
    module = families.family_module(cfg.journal_task)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\conditions\appearing\families.py", line 31, in family_module
    return import_module(_root() + "." + _MODULE[FAMILY_OF_TASK[task]])
  File "<LOCAL>/Python313\Lib\importlib\__init__.py", line 88, in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
           ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<frozen importlib._bootstrap>", line 1387, in _gcd_import
  File "<frozen importlib._bootstrap>", line 1360, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1310, in _find_and_load_unlocked
  File "<frozen importlib._bootstrap>", line 488, in _call_with_frames_removed
  File "<frozen importlib._bootstrap>", line 1387, in _gcd_import
  File "<frozen importlib._bootstrap>", line 1360, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1324, in _find_and_load_unlocked
ModuleNotFoundError: No module named '_f0_shared.hazard_nav'

======================================================================
ERROR: test_gated_off_rows_spawn_exactly_as_in_a_calm_env (__main__.SpawnOnWaves.test_gated_off_rows_spawn_exactly_as_in_a_calm_env)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\tests_journal_glue\test_g19b_mixture_on_v25.py", line 71, in test_gated_off_rows_spawn_exactly_as_in_a_calm_env
    mix._reset_idx(ids)
    ~~~~~~~~~~~~~~^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\tests_journal_glue\glue_fixtures.py", line 285, in _reset_idx
    self.journal_reset(ids, torch.full((ids.numel(),), self.axis_rad, dtype=torch.float64),
    ~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                       self.episode_counter[ids].clone(),
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                       reference_route_length_m=torch.full((ids.numel(),), float(math.hypot(*self.goal_xy)),
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                                                           dtype=torch.float64))   # G28 outage rule
                                                           ^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\journal_env_mixin.py", line 1144, in journal_reset
    self._journal_sa_reset(ids.tolist(), episodes, poses, lengths)
    ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\journal_env_mixin.py", line 722, in _journal_sa_reset
    context, regions = self._journal_sa_inputs(i, episode)
                       ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\journal_env_mixin.py", line 685, in _journal_sa_inputs
    module = families.family_module(cfg.journal_task)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\conditions\appearing\families.py", line 31, in family_module
    return import_module(_root() + "." + _MODULE[FAMILY_OF_TASK[task]])
  File "<LOCAL>/Python313\Lib\importlib\__init__.py", line 88, in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
           ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<frozen importlib._bootstrap>", line 1387, in _gcd_import
  File "<frozen importlib._bootstrap>", line 1360, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1310, in _find_and_load_unlocked
  File "<frozen importlib._bootstrap>", line 488, in _call_with_frames_removed
  File "<frozen importlib._bootstrap>", line 1387, in _gcd_import
  File "<frozen importlib._bootstrap>", line 1360, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1324, in _find_and_load_unlocked
ModuleNotFoundError: No module named '_f0_shared.hazard_nav'

----------------------------------------------------------------------
Ran 6 tests in 6.083s

FAILED (errors=3)

[exit 1]

$ python -B scripts\tests_journal_glue\test_training_mixture_journal.py
test_a_foreign_stack_is_refused_by_the_factory (__main__.TrainingStackOnJournalCfgs.test_a_foreign_stack_is_refused_by_the_factory) ... ok
test_required_stack_admits_and_attaches_on_all_24 (__main__.TrainingStackOnJournalCfgs.test_required_stack_admits_and_attaches_on_all_24) ... G19 TRAINING STACK: 24 journal cfgs admitted and attached (24 with appearing)
ok

----------------------------------------------------------------------
Ran 2 tests in 0.912s

OK

[exit 0]

$ python -B tasks\_shared\conditions\tests\test_g31_training_levels.py
test_appearing_training_gap_is_5m_both_boats (__main__.DosesAndStamp.test_appearing_training_gap_is_5m_both_boats) ... FAIL
test_hazard_doses_follow_the_level (__main__.DosesAndStamp.test_hazard_doses_follow_the_level) ... ok
test_stamp_carries_the_levels_and_values (__main__.DosesAndStamp.test_stamp_carries_the_levels_and_values) ... ok
test_a_d1_stack_is_refused_for_blueboat_station_keeping (__main__.Stack.test_a_d1_stack_is_refused_for_blueboat_station_keeping) ... ok
test_blueboat_station_keeping_trains_hazards_at_d2 (__main__.Stack.test_blueboat_station_keeping_trains_hazards_at_d2) ... ok
test_every_other_task_vessel_trains_at_d1 (__main__.Stack.test_every_other_task_vessel_trains_at_d1) ... ok
test_d1_everywhere_except_blueboat_station_keeping (__main__.Table.test_d1_everywhere_except_blueboat_station_keeping) ... ok
test_station_keeping_is_wired_for_both_hazard_suites (__main__.Table.test_station_keeping_is_wired_for_both_hazard_suites) ... ok

======================================================================
FAIL: test_appearing_training_gap_is_5m_both_boats (__main__.DosesAndStamp.test_appearing_training_gap_is_5m_both_boats)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\conditions\tests\test_g31_training_levels.py", line 131, in test_appearing_training_gap_is_5m_both_boats
    self.assertAlmostEqual(gap, want, places=12, msg=(task, vessel))
    ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 7.5 != 5.0 within 12 places (2.5 difference) : ('scatter', 'blueboat_v2')

----------------------------------------------------------------------
Ran 8 tests in 0.020s

FAILED (failures=1)

[exit 1]

$ python -B tasks\_shared\conditions\tests\test_training_mixture.py
test_actuator_sub_axes_follow_their_gates (__main__.LayerGates.test_actuator_sub_axes_follow_their_gates) ... ok
test_attach_guards (__main__.LayerGates.test_attach_guards) ... ok
test_factory_attaches_from_the_cfg_field (__main__.LayerGates.test_factory_attaches_from_the_cfg_field) ... ok
test_failing_side_is_stamped_only_where_the_gain_gate_is_on (__main__.LayerGates.test_failing_side_is_stamped_only_where_the_gain_gate_is_on)
verify2 m2: a row with actuator.gain off (side -1, gains [1, 1]) stamps no failing side; a gated-on row ... ok
test_gated_off_rows_equal_the_calm_layer_in_every_episode (__main__.LayerGates.test_gated_off_rows_equal_the_calm_layer_in_every_episode)
Follow-up (review): not only the first episode - after every reset, every row whose CURRENT episode has ... ok
test_gated_off_rows_equal_the_calm_layer_through_the_real_runtime (__main__.LayerGates.test_gated_off_rows_equal_the_calm_layer_through_the_real_runtime) ... ok
test_no_mixture_path_is_untouched (__main__.LayerGates.test_no_mixture_path_is_untouched) ... ok
test_perception_sub_axes_follow_their_gates (__main__.LayerGates.test_perception_sub_axes_follow_their_gates) ... ok
test_physics_inputs_are_masked_per_row (__main__.LayerGates.test_physics_inputs_are_masked_per_row) ... ok
test_stamps_and_certificate_refusal (__main__.LayerGates.test_stamps_and_certificate_refusal) ... ok
test_trigger_gap_signature_is_detected_by_parameter_names (__main__.LayerGates.test_trigger_gap_signature_is_detected_by_parameter_names)
verify2 item 7: no exception fallback; v2.5 (dose, t_avoid_s), G20b (dose, t_avoid_s, vessel_id=None), ... ok
test_axis_cycles_cover_the_four_sub_axes (__main__.Sampler.test_axis_cycles_cover_the_four_sub_axes) ... ok
test_blocks_hold_every_suite_once_and_calm_three_times (__main__.Sampler.test_blocks_hold_every_suite_once_and_calm_three_times) ... ok
test_component_is_a_pure_function_of_the_key (__main__.Sampler.test_component_is_a_pure_function_of_the_key) ... ok
test_gates_and_hazard_doses (__main__.Sampler.test_gates_and_hazard_doses) ... ok
test_namespace_and_argument_refusals (__main__.Sampler.test_namespace_and_argument_refusals) ... ok
test_permutation_is_unbiased_enough (__main__.Sampler.test_permutation_is_unbiased_enough) ... ok
test_stamp_is_self_describing_and_digest_stable (__main__.Sampler.test_stamp_is_self_describing_and_digest_stable) ... ok
test_weights_are_exact_and_match_realised_shares (__main__.Sampler.test_weights_are_exact_and_match_realised_shares) ... ok
test_required_tokens_resolve_and_pass_the_checks (__main__.Stack.test_required_tokens_resolve_and_pass_the_checks) ... ok
test_wrong_stacks_are_refused (__main__.Stack.test_wrong_stacks_are_refused) ... ok

----------------------------------------------------------------------
Ran 21 tests in 0.781s

OK

[exit 0]

$ python -B tasks\docking\test_a11_docking.py
test_tiers_inside_spec_intervals_and_ordered (__main__.FiveTiers.test_tiers_inside_spec_intervals_and_ordered) ... ok
test_carried_and_refused (__main__.Preflight.test_carried_and_refused) ... ok
test_same_trajectory_returns (__main__.TenVersusSixty.test_same_trajectory_returns) ... ok
test_dock_entry_charge_once (__main__.Terms.test_dock_entry_charge_once)
rw_dock_entry: one charge, on the tick the bow point crosses the mouth line, = min(1, max(0, v / (0.25 U) ... ok
test_progress_continuity (__main__.Terms.test_progress_continuity) ... ok
test_progress_polyline_and_old_shaping_out (__main__.Terms.test_progress_polyline_and_old_shaping_out)
rw_progress_amp: the old shaping (distance term, alignment, braking) out; Phi along start -> alignment ... ok

----------------------------------------------------------------------
Ran 6 tests in 139.411s

OK

  docking, BlueBoat (reward version 3), every reward switch on (10 Hz, 1/50, gamma vnext)
  trajectory             tier              code  PPO steps  return(raw) inside  terms(raw)
  on_time                on_time              1        109      56.020  True   prog -0.603 time 0.534 obst 0.043 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 1.000
  late                   late                 1        180      30.594  True   prog -0.874 time 1.163 obst 0.035 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.954
  stay                   safe_failure         3        221      -6.516  True   prog 0.000 time 2.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  astern 5 s             abnormal_timeout     3        218     -24.950  True   prog 0.000 time 2.000 obst 0.000 aste 0.014 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  spin                   abnormal_timeout     3        221     -25.589  True   prog 0.000 time 2.001 obst 0.000 aste 0.000 circ 0.716 offl 0.000 sk_w 0.000 dock 0.000
  out @30                dangerous            4          5     -59.935  True   prog 0.000 time 0.045 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  99% then out           dangerous            4         61     -60.197  True   prog -0.227 time 0.535 obst 0.037 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 1.000

  docking, 10 Hz vs 60 Hz returns (raw): ['55.7266', '-59.8627', '-25.5847'] vs ['55.7266', '-59.8627', '-25.5847']; tiers ['on_time', 'dangerous', 'abnormal_timeout']; PPO steps [119, 11, 221] vs [709, 61, 1325]

  dock entry: bow crossed the mouth at tick 184 at 3.828 m/s -> charge 1.0000 (want 1.0000)

  docking progress continuity: worst |dPhi| = 1.022 ticks of motion (the scripted path follows the layout vias, not the alignment polyline)

  docking progress: 787 ticks to the success, worst |diff - (new - old)| 5.79e-08; progress sum before the end 18.914, old shaping removed 685.415 (alignment point 2.00 m outside the mouth)

[exit 0]

$ python -B tasks\docking\test_a11_eval_docking.py
test_10hz_clock_speed_divisor (__main__.EvalObservation.test_10hz_clock_speed_divisor) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-su08jicd\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-su08jicd\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 45 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 45 observation numbers, the evaluation builds 46; checkpoint value takes 45 observation numbers, the evaluation builds 46
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-su08jicd\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 46 observation numbers, the training run trained with 47 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 47 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 46; checkpoint value takes 47 observation numbers, the evaluation builds 46
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-su08jicd\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-su08jicd\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 48 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 46; checkpoint value takes 48 observation numbers, the evaluation builds 46
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-su08jicd\run: obs_speed_norm: the evaluation builds 'fixed2', the training run 'vessel_top'
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 5 tests in 61.328s

OK

  {"base": 44, "clock_row0": {"first": [0.998868, 0.999237], "last": [-0.358332, 0.084871]}, "control_ticks": 1200, "decisions": 200, "episode_ends": 30, "hold": 6, "mid_hold_ends": 20, "obs_dim": 46, "sk_timer": null, "task": "journal:docking"}

  {"base": 44, "clock_row0": {"first": [0.998868, 0.999237], "last": [0.773611, 0.847478]}, "control_ticks": 200, "decisions": 200, "episode_ends": 5, "hold": 1, "mid_hold_ends": null, "obs_dim": 46, "sk_timer": null, "task": "journal:docking"}

  {
 "--a11-obs-clock off --a11-decision-hz 10 --a11-obs-speed-norm vessel_top": "44 != 46",
 "--a11-obs-clock on --a11-decision-hz 10": "False is not true : decision 0",
 "--a11-obs-clock on --a11-decision-hz 60 --a11-obs-speed-norm vessel_top": "False is not true : tick 1"
}

  {
 "accepted": {
  "checkpoint_input_widths": {
   "policy": 46,
   "state_preprocessor": 46,
   "value": 46
  },
  "obs_dim_source": "ppo_fix.json a11_vnext.block.obs_dim",
  "sidecar_io": {
   "active": true,
   "carrier": "docking",
   "decision_hz": 10,
   "hold_ticks": 6,
   "obs_base": 44,
   "obs_clock": "on",
   "obs_dim": 46,
   "obs_dock_motion": "off",
   "obs_extra": 2,
   "obs_frames": 1,
   "obs_frames_reproject": "interp_fill",
   "obs_line": "off",
   "obs_sk_timer": "off",
   "obs_speed_norm": "vessel_top",
   "obs_yawrate_norm": "fixed"
  }
 },
 "refused": {
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-su08jicd\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-su08jicd\\stranger.pt (sha256 2c3dd8c17d6c143bf77fa8b3765b29c0c835d88c0de24d19da830c66320d2a98) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 45 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 45 observation numbers, the evaluation builds 46; checkpoint value takes 45 observation numbers, the evaluation builds 46",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-su08jicd\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-su08jicd\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-su08jicd\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-su08jicd\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 48 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 46; checkpoint value takes 48 observation numbers, the evaluation builds 46",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-su08jicd\\run: obs_speed_norm: the evaluation builds 'fixed2', the training run 'vessel_top'",
  "task differs from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-su08jicd\\run: obs_dim: the evaluation builds 44, the training run 46; task: the evaluation runs 'journal:reach', the training run trained 'docking'",
  "trained width the env does not give": "install: the evaluation built 46 observation numbers, the training run trained with 47 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 47 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 46; checkpoint value takes"
 },
 "task": "journal:docking",
 "trained_obs_dim": 46
}

  {"steps": 200, "task": "journal:docking", "tensors_compared": 1001}

[exit 0]

$ python -B tasks\harbor_mission\test_a11_harbour_progress.py
test_both_versions (__main__.Decomposition.test_both_versions) ... ok
test_progress_now_carried (__main__.Preflight.test_progress_now_carried) ... ok
test_shape_along_the_witness (__main__.ProgressShape.test_shape_along_the_witness) ... ok
test_reverse_costs_less_than_one_point (__main__.ReverseCost.test_reverse_costs_less_than_one_point) ... ok
test_same_trajectory_returns (__main__.TenVersusSixty.test_same_trajectory_returns) ... ok
test_order (__main__.TierOrdering.test_order) ... ok
test_wait_vs_rush (__main__.WaitVersusRush.test_wait_vs_rush) ... ok

----------------------------------------------------------------------
Ran 7 tests in 551.256s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  spec 18.5 decomposition: version 2 worst |diff - (g Phi' - Phi)| 7.33e-06 over 3881 ticks (old terms removed 3211.6 raw over 2 episodes); version 1 4.11e-06 over 3881 ticks (removed 376.7)
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  spec 18 shape: legs [91, 272, 911, 1609] / [197, 589, 1987, 3150]; worst per-tick p step 1.003 / 1.002 x (v dt / route); max jump at a pass 0.00054 p (= 0.0109 points); berth hold p = 1 - 0.2 w3 = 0.9389, success p = 1
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  spec 18.6 reverse 1.5 m (BlueBoat): progress charge while backing: transit leg 0.419, berth leg 0.368 (raw); whole-episode return 'wait' - 'back 1.5 m and return': 0.007 / 0.007 (tiers ['on_time', 'on_time']); worst analytic price per 1.5 m over 10 layouts: BlueBoat 0.417, WAM-V 0.093
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  harbour spec 18 + 17, 10 Hz vs 60 Hz returns (raw): ['57.6955', '41.1957'] vs ['57.6955', '41.1957']; tiers ['on_time', 'on_time']; PPO steps [271, 376] vs [1621, 2254]
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  harbour tiers (BlueBoat, every new term + spec-18 p + claw-back + spec-17 event, 10 Hz, from the PPO feed):
  trajectory                 tier              code  PPO steps  return(raw)  spec-4 interval  inside  progress  old removed  event
  on_time                    on_time              1        271      57.696  [  37.0,   60.0]  True     -0.322      1603.1   0.000
  on_time+astern 3.5 s       on_time              1        376      41.196  [  37.0,   60.0]  True     -0.389      1602.0  15.601
  late                       late                 1        529      31.761  [  17.0,   35.0]  True     -0.585      1596.4   0.000
  safe (stay)                safe_failure         3        683      -6.590  [ -16.0,   -4.0]  True      0.000         0.0   0.000
  abnormal (astern 5 s)      abnormal_timeout     3        685     -25.223  [ -36.0,  -20.0]  True      0.000       -25.1  17.418
  dangerous (rush, blocker)  dangerous            2        110     -84.379  [ -95.7,  -72.7]  True     -0.043       571.5   0.000
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  spec 18.6 wait vs rush (same scenario, row 0): wait 10 s then cross 56.810 (on_time) vs rush through the field -84.126 (dangerous)
  row 1: wait 10 s then cross 56.824 (on_time, time term 0.937) vs rush along the witness 57.713 (on_time, time term 0.642); discounted progress parts (claw-back on) wait ['5.0e-14', '-1.7e-13'] rush ['5.3e-15', '-1.7e-13']
  claw-back OFF: row 0 wait 76.057 vs rush -73.713; row 1 wait 76.077 vs rush 77.167; discounted progress parts wait ['19.247', '19.253'] rush ['10.413', '19.453']

[exit 0]

$ python -B tasks\docking\tests_journal\test_dock_b2_20261201.py
test_env_refuses_bad_combinations (__main__.DangerByStage.test_env_refuses_bad_combinations) ... ok
test_terminal_value_by_start_kind (__main__.DangerByStage.test_terminal_value_by_start_kind) ... [DOCK-CURR] mode inside stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3}
[DOCK-CURR] mode inside stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3}

  dangerous tier paid (raw): {'inside_berth': -20.0, 'easy_2s_outside_mouth': -20.0, 'half': -40.0, 'full': -60.0}
[DOCK-CURR] mode inside stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3}
[DOCK-CURR] mode inside stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3}
ok
test_numbers_order_and_signs (__main__.DockMotionObservation.test_numbers_order_and_signs) ... ok
test_every_observation_switch_is_seen (__main__.Evaluation.test_every_observation_switch_is_seen) ... ok
test_launcher_against_the_training_run (__main__.Evaluation.test_launcher_against_the_training_run) ... [a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-n8wtjgbq\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-n8wtjgbq\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 48 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 49; checkpoint value takes 48 observation numbers, the evaluation builds 49
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-n8wtjgbq\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 49 observation numbers, the training run trained with 50 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 50 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 49; checkpoint value takes 50 observation numbers, the evaluation builds 49
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-n8wtjgbq\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-n8wtjgbq\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 51 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 51 observation numbers, the evaluation builds 49; checkpoint value takes 51 observation numbers, the evaluation builds 49
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-n8wtjgbq\run: obs_dock_motion: the evaluation builds 'off', the training run 'on'
ok
test_trainer_equals_evaluation (__main__.Evaluation.test_trainer_equals_evaluation) ... ok
test_training_only_switches_refused_and_task_scope (__main__.Evaluation.test_training_only_switches_refused_and_task_scope) ... ok
test_inside_pose_and_speed (__main__.Geometry.test_inside_pose_and_speed) ... ok
test_mixes (__main__.Geometry.test_mixes) ... ok
test_every_stage_mix_and_easy_latch (__main__.InsideStarts.test_every_stage_mix_and_easy_latch) ... 
  dangerous tier paid (raw): {'inside_berth': -30.0, 'easy_2s_outside_mouth': -30.0, 'half': -45.0, 'full': -60.0}

  obs_dock_motion: U_top 3.000 m/s, r_max 1.583 rad/s; ahead 1.2 m/s -> 0.4000, astern 0.3 m/s -> -0.1000, spin 1 rad/s -> 0.6319

  {
 "--a11-obs-clock off --a11-decision-hz 10 --a11-obs-speed-norm vessel_top --a11-obs-dock-motion on": "47 != 49",
 "--a11-obs-clock on --a11-decision-hz 10 --a11-obs-dock-motion on": "False is not true : decision 0",
 "--a11-obs-clock on --a11-decision-hz 10 --a11-obs-speed-norm vessel_top": "46 != 49",
 "--a11-obs-clock on --a11-decision-hz 60 --a11-obs-speed-norm vessel_top --a11-obs-dock-motion on": "False is not true : tick 1"
}

  {
 "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-n8wtjgbq\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-n8wtjgbq\\stranger.pt (sha256 683e61c6e388b69c22bb9a84fc7375ee4d0a1a5a0b1ef7043b0a214cd038ab93) is not a checkpoint of the training record",
 "checkpoint of another width": "install: checkpoint policy takes 48 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 49; checkpoint value takes 48 observation numbers, the evaluation builds 49",
 "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-n8wtjgbq\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-n8wtjgbq\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-n8wtjgbq\\run_running (no t",
 "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-n8wtjgbq\\run_broken is missing or differs from the training record's log digest",
 "running run, checkpoint of another width": "install: checkpoint policy takes 51 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 51 observation numbers, the evaluation builds 49; checkpoint value takes 51 observation numbers, the evaluation builds 49",
 "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-n8wtjgbq\\run: obs_dock_motion: the evaluation builds 'off', the training run 'on'",
 "task differs from the run": "prepare: obs_dock_motion=on is not carried by the hazard_nav family (task reach)",
 "trained width the env does not give": "install: the evaluation built 49 observation numbers, the training run trained with 50 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 50 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 49; checkpoint value takes"
}

  {"base": 44, "clock_row0": {"first": [0.998868, 0.999237], "last": [-0.018749, 0.313653]}, "control_ticks": 900, "decisions": 150, "episode_ends": 22, "hold": 6, "mid_hold_ends": 15, "obs_dim": 49, "sk_timer": null, "task": "journal:docking"}
[DOCK-CURR] mode inside stage 0 first draw 8 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 7}
ok
test_inside_starts_stage0 (__main__.InsideStarts.test_inside_starts_stage0) ... [DOCK-CURR] mode inside stage 0 first draw 8 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 7}
ok
test_off_and_on_unchanged (__main__.InsideStarts.test_off_and_on_unchanged) ... 
  stage 0 starts over 6 x 8 resets: {'inside_berth': 41, 'full': 7}
[DOCK-CURR] mode on stage 0 first draw 8 rows, starts by kind {'easy_2s_outside_mouth': 7, 'half': 0, 'full': 1}
ok
test_promotion_bookkeeping (__main__.InsideStarts.test_promotion_bookkeeping) ... [DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
[DOCK-CURR] promotion {'to_stage': 1, 'starts': [0, 0, 53, 276], 'finished_episodes': 328, 'own_kind': 'inside_berth', 'own_kind_episodes': 128, 'promote_on': 'on_time'}
[DOCK-CURR] promotion {'to_stage': 2, 'starts': [205, 0, 117, 335], 'finished_episodes': 656, 'own_kind': 'easy_2s_outside_mouth', 'own_kind_episodes': 128, 'promote_on': 'on_time'}
[DOCK-CURR] promotion {'to_stage': 3, 'starts': [292, 181, 177, 335], 'finished_episodes': 984, 'own_kind': 'half', 'own_kind_episodes': 128, 'promote_on': 'on_time'}
[DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
ok
test_inside_mode_easy_and_inside_starts (__main__.MouthGates.test_inside_mode_easy_and_inside_starts) ... 
  promotions: [{"to_stage": 1, "starts": [0, 0, 53, 276], "finished_episodes": 328, "own_kind": "inside_berth", "own_kind_episodes": 128, "promote_on": "on_time"}, {"to_stage": 2, "starts": [205, 0, 117, 335], "finished_episodes": 656, "own_kind": "easy_2s_outside_mouth", "own_kind_episodes": 128, "promote_on": "on_time"}, {"to_stage": 3, "starts": [292, 181, 177, 335], "finished_episodes": 984, "own_kind": "half", "own_kind_episodes": 128, "promote_on": "on_time"}]
[DOCK-CURR] mode inside stage 1 first draw 8 rows, starts by kind {'easy_2s_outside_mouth': 6, 'half': 0, 'full': 1, 'inside_berth': 1}
ok
test_on_mode_easy_start_straight_in (__main__.MouthGates.test_on_mode_easy_start_straight_in)
'on' (fixed after 3557c6d; at c25267d / 3557c6d an easy start that drove straight in never latched the ... 
  'inside' easy / inside starts straight in:
    row 0 easy_2s_outside_mouth y0 +0.172: segment [2], max p 0.3182, entry charged True
    row 2 inside_berth y0 -0.161: segment [2], max p 0.1108, entry charged False
    row 3 easy_2s_outside_mouth y0 -0.000: segment [2], max p 0.3148, entry charged True
    row 4 easy_2s_outside_mouth y0 -0.053: segment [2], max p 0.3131, entry charged True
    row 5 easy_2s_outside_mouth y0 -0.205: segment [2], max p 0.3246, entry charged True
    row 6 easy_2s_outside_mouth y0 +0.130: segment [2], max p 0.3226, entry charged True
    row 7 easy_2s_outside_mouth y0 -0.210: segment [2], max p 0.3268, entry charged True
[DOCK-CURR] mode on stage 0 first draw 8 rows, starts by kind {'easy_2s_outside_mouth': 7, 'half': 0, 'full': 1}
ok
test_default_is_the_rule_before (__main__.PromoteOn.test_default_is_the_rule_before)
Default (absent) = explicit on_time: the same stages, promotions and start draws, step for step, in both ... 
  'on' easy starts straight in:
    row 0 y0 -0.185: segment [2], max p 0.3807, entry charged True at 1.20 m/s
    row 1 y0 -0.076: segment [2], max p 0.3754, entry charged True at 1.20 m/s
    row 2 y0 +0.085: segment [2], max p 0.3782, entry charged True at 1.20 m/s
    row 4 y0 -0.016: segment [2], max p 0.3732, entry charged True at 1.20 m/s
    row 5 y0 +0.119: segment [2], max p 0.3829, entry charged True at 1.20 m/s
    row 6 y0 -0.187: segment [2], max p 0.3887, entry charged True at 1.20 m/s
    row 7 y0 -0.053: segment [2], max p 0.3817, entry charged True at 1.20 m/s
[DOCK-CURR] mode on stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 2, 'half': 0, 'full': 0}
[DOCK-CURR] promotion {'to_stage': 1, 'starts': [536, 0, 105], 'finished_episodes': 640, 'own_kind': 'easy_2s_outside_mouth', 'own_kind_episodes': 179, 'promote_on': 'on_time'}
[DOCK-CURR] mode on stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 2, 'half': 0, 'full': 0}
[DOCK-CURR] promotion {'to_stage': 1, 'starts': [536, 0, 105], 'finished_episodes': 640, 'own_kind': 'easy_2s_outside_mouth', 'own_kind_episodes': 179, 'promote_on': 'on_time'}
[DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
[DOCK-CURR] promotion {'to_stage': 1, 'starts': [0, 0, 76, 402], 'finished_episodes': 477, 'own_kind': 'inside_berth', 'own_kind_episodes': 277, 'promote_on': 'on_time'}
[DOCK-CURR] promotion {'to_stage': 2, 'starts': [97, 0, 112, 432], 'finished_episodes': 640, 'own_kind': 'easy_2s_outside_mouth', 'own_kind_episodes': 179, 'promote_on': 'on_time'}
[DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
[DOCK-CURR] promotion {'to_stage': 1, 'starts': [0, 0, 76, 402], 'finished_episodes': 477, 'own_kind': 'inside_berth', 'own_kind_episodes': 277, 'promote_on': 'on_time'}
[DOCK-CURR] promotion {'to_stage': 2, 'starts': [97, 0, 112, 432], 'finished_episodes': 640, 'own_kind': 'easy_2s_outside_mouth', 'own_kind_episodes': 179, 'promote_on': 'on_time'}
ok
test_promotion_by_rule (__main__.PromoteOn.test_promotion_by_rule) ... [DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
[DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
[DOCK-CURR] promotion {'to_stage': 1, 'starts': [0, 0, 23, 106], 'finished_episodes': 128, 'own_kind': 'inside_berth', 'own_kind_episodes': 128, 'promote_on': 'success'}
[DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
[DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
[DOCK-CURR] promotion {'to_stage': 1, 'starts': [0, 0, 23, 106], 'finished_episodes': 128, 'own_kind': 'inside_berth', 'own_kind_episodes': 128, 'promote_on': 'success'}
[DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
[DOCK-CURR] promotion {'to_stage': 1, 'starts': [0, 0, 23, 106], 'finished_episodes': 128, 'own_kind': 'inside_berth', 'own_kind_episodes': 128, 'promote_on': 'on_time'}
[DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
[DOCK-CURR] promotion {'to_stage': 1, 'starts': [0, 0, 23, 106], 'finished_episodes': 128, 'own_kind': 'inside_berth', 'own_kind_episodes': 128, 'promote_on': 'success'}
[DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
[DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
[DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
[DOCK-CURR] promotion {'to_stage': 1, 'starts': [0, 0, 23, 106], 'finished_episodes': 128, 'own_kind': 'inside_berth', 'own_kind_episodes': 128, 'promote_on': 'success'}
[DOCK-CURR] promotion {'to_stage': 2, 'starts': [81, 0, 46, 130], 'finished_episodes': 256, 'own_kind': 'easy_2s_outside_mouth', 'own_kind_episodes': 128, 'promote_on': 'success'}
[DOCK-CURR] mode inside stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1}
ok
test_tables_plan_and_refusals (__main__.PromoteOn.test_tables_plan_and_refusals) ... ok
test_event_kept_and_gpt_examples (__main__.Returns.test_event_kept_and_gpt_examples)
With the spec-17 event kept on success (cap 30) on time stays above every failure tier; the GPT 12-01 example ... ok
test_spec_convention_matches_the_shared_intervals (__main__.Returns.test_spec_convention_matches_the_shared_intervals) ... ok
test_tier_intervals_by_start_kind (__main__.Returns.test_tier_intervals_by_start_kind)
Both candidate size sets (20/40/60, 30/45/60): on time stays the highest tier at every start kind and the ... ok
test_docking_width_check (__main__.Tables.test_docking_width_check)
scripts/ppo_task_versions_g77s26: docking width = 44 (reward version 3) + the plan's A11 numbers. ... ok
test_evaluation_tables_match_the_trainer (__main__.Tables.test_evaluation_tables_match_the_trainer) ... ok
test_preflight_widths_and_refusals (__main__.Tables.test_preflight_widths_and_refusals) ... ok
test_switch_tables (__main__.Tables.test_switch_tables) ... ok

----------------------------------------------------------------------
Ran 25 tests in 89.834s

OK

  GPT example, danger 20: success 55.35, park -5.80, long-astern timeout -21.80, crash at the mouth -20.53
  GPT example, danger 30: success 55.35, park -5.80, long-astern timeout -21.80, crash at the mouth -30.14
  GPT example, danger 40: success 55.35, park -5.80, long-astern timeout -21.80, crash at the mouth -39.75
  GPT example, danger 45: success 55.35, park -5.80, long-astern timeout -21.80, crash at the mouth -44.55
  GPT example, danger 60: success 55.35, park -5.80, long-astern timeout -21.80, crash at the mouth -58.96
  tier intervals by start kind (raw points): sizes, caps, kind, danger, then [lo, hi] of on time / late / safe failure / abnormal timeout / dangerous; overlaps
  20/40/60 spec cap 11   inside_berth             20  [  37.0,   60.0]  [  17.0,   35.0]  [ -16.0,   -4.0]  [ -36.0,  -20.0]  [ -31.0,  -16.0]  overlaps: abnormal_timeout/dangerous
  20/40/60 spec cap 11   easy_2s_outside_mouth    20  [  37.0,   60.0]  [  17.0,   35.0]  [ -16.0,   -4.0]  [ -36.0,  -20.0]  [ -31.0,  -16.0]  overlaps: abnormal_timeout/dangerous
  20/40/60 spec cap 11   half                     40  [  37.0,   60.0]  [  17.0,   35.0]  [ -16.0,   -4.0]  [ -36.0,  -20.0]  [ -51.0,  -32.0]  overlaps: abnormal_timeout/dangerous
  20/40/60 spec cap 11   full                     60  [  37.0,   60.0]  [  17.0,   35.0]  [ -16.0,   -4.0]  [ -36.0,  -20.0]  [ -71.0,  -48.0]  overlaps: none
  20/40/60 docking cap 8 inside_berth             20  [  40.0,   60.0]  [  20.0,   35.0]  [ -13.0,   -4.0]  [ -33.0,  -20.0]  [ -28.0,  -16.0]  overlaps: abnormal_timeout/dangerous
  20/40/60 docking cap 8 easy_2s_outside_mouth    20  [  40.0,   60.0]  [  20.0,   35.0]  [ -13.0,   -4.0]  [ -33.0,  -20.0]  [ -28.0,  -16.0]  overlaps: abnormal_timeout/dangerous
  20/40/60 docking cap 8 half                     40  [  40.0,   60.0]  [  20.0,   35.0]  [ -13.0,   -4.0]  [ -33.0,  -20.0]  [ -48.0,  -32.0]  overlaps: abnormal_timeout/dangerous
  20/40/60 docking cap 8 full                     60  [  40.0,   60.0]  [  20.0,   35.0]  [ -13.0,   -4.0]  [ -33.0,  -20.0]  [ -68.0,  -48.0]  overlaps: none
  30/45/60 spec cap 11   inside_berth             30  [  37.0,   60.0]  [  17.0,   35.0]  [ -16.0,   -4.0]  [ -36.0,  -20.0]  [ -41.0,  -24.0]  overlaps: abnormal_timeout/dangerous
  30/45/60 spec cap 11   easy_2s_outside_mouth    30  [  37.0,   60.0]  [  17.0,   35.0]  [ -16.0,   -4.0]  [ -36.0,  -20.0]  [ -41.0,  -24.0]  overlaps: abnormal_timeout/dangerous
  30/45/60 spec cap 11   half                     45  [  37.0,   60.0]  [  17.0,   35.0]  [ -16.0,   -4.0]  [ -36.0,  -20.0]  [ -56.0,  -36.0]  overlaps: none
  30/45/60 spec cap 11   full                     60  [  37.0,   60.0]  [  17.0,   35.0]  [ -16.0,   -4.0]  [ -36.0,  -20.0]  [ -71.0,  -48.0]  overlaps: none
  30/45/60 docking cap 8 inside_berth             30  [  40.0,   60.0]  [  20.0,   35.0]  [ -13.0,   -4.0]  [ -33.0,  -20.0]  [ -38.0,  -24.0]  overlaps: abnormal_timeout/dangerous
  30/45/60 docking cap 8 easy_2s_outside_mouth    30  [  40.0,   60.0]  [  20.0,   35.0]  [ -13.0,   -4.0]  [ -33.0,  -20.0]  [ -38.0,  -24.0]  overlaps: abnormal_timeout/dangerous
  30/45/60 docking cap 8 half                     45  [  40.0,   60.0]  [  20.0,   35.0]  [ -13.0,   -4.0]  [ -33.0,  -20.0]  [ -53.0,  -36.0]  overlaps: none
  30/45/60 docking cap 8 full                     60  [  40.0,   60.0]  [  20.0,   35.0]  [ -13.0,   -4.0]  [ -33.0,  -20.0]  [ -68.0,  -48.0]  overlaps: none

[exit 0]

$ python -B tasks\docking\tests_journal\test_dock_pilot_20261201.py
test_easy_and_half_pose (__main__.DockPilot.test_easy_and_half_pose) ... ERROR
test_mix_and_promotion (__main__.DockPilot.test_mix_and_promotion) ... ERROR
test_offline_return_ordering (__main__.DockPilot.test_offline_return_ordering)
The pilot reward (tiers5, Phi = 15 p_path + 5 f, clawback on, time cost 2 over T_lim): discounted returns of ... ERROR
test_switch_tables (__main__.DockPilot.test_switch_tables) ... ERROR

======================================================================
ERROR: test_easy_and_half_pose (__main__.DockPilot.test_easy_and_half_pose)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\docking\tests_journal\test_dock_pilot_20261201.py", line 22, in setUp
    import tasks.docking.a11_docking as D
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\docking\__init__.py", line 6, in <module>
    import gymnasium as gym
ModuleNotFoundError: No module named 'gymnasium'

======================================================================
ERROR: test_mix_and_promotion (__main__.DockPilot.test_mix_and_promotion)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\docking\tests_journal\test_dock_pilot_20261201.py", line 22, in setUp
    import tasks.docking.a11_docking as D
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\docking\__init__.py", line 6, in <module>
    import gymnasium as gym
ModuleNotFoundError: No module named 'gymnasium'

======================================================================
ERROR: test_offline_return_ordering (__main__.DockPilot.test_offline_return_ordering)
The pilot reward (tiers5, Phi = 15 p_path + 5 f, clawback on, time cost 2 over T_lim): discounted returns of
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\docking\tests_journal\test_dock_pilot_20261201.py", line 22, in setUp
    import tasks.docking.a11_docking as D
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\docking\__init__.py", line 6, in <module>
    import gymnasium as gym
ModuleNotFoundError: No module named 'gymnasium'

======================================================================
ERROR: test_switch_tables (__main__.DockPilot.test_switch_tables)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\docking\tests_journal\test_dock_pilot_20261201.py", line 22, in setUp
    import tasks.docking.a11_docking as D
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\docking\__init__.py", line 6, in <module>
    import gymnasium as gym
ModuleNotFoundError: No module named 'gymnasium'

----------------------------------------------------------------------
Ran 4 tests in 0.012s

FAILED (errors=4)

[exit 1]

$ python -B tasks\docking\tests_journal\test_dock_r1_20261203.py
test_book_defaults_and_set (__main__.Curriculum.test_book_defaults_and_set) ... ok
test_cli_block (__main__.Curriculum.test_cli_block) ... ok
test_force_to_record (__main__.Curriculum.test_force_to_record) ... ok
test_formal_mode_draws (__main__.Curriculum.test_formal_mode_draws) ... [DOCK-CURR] mode formal stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 4}
ok
test_gate_budget_rules (__main__.Curriculum.test_gate_budget_rules) ... [A11-VALIDATION] forced {"to_stage": 1, "from_stage": 0, "by": "budget_stage_share", "timestep": 3200, "progress": 0.2, "starts": [0, 0, 0, 0, 0], "stage_entered_at": 0, "from_kind_training_tiers": {}, "from_kind_recent_successes": 0, "from_kind_recent_episodes": 0, "streak_dropped": 0}
[A11-VALIDATION] forced {"to_stage": 2, "from_stage": 1, "by": "budget_stage_share", "timestep": 6400, "progress": 0.4, "starts": [0, 0, 0, 0, 0], "stage_entered_at": 3200, "from_kind_training_tiers": {}, "from_kind_recent_successes": 0, "from_kind_recent_episodes": 0, "streak_dropped": 0}
[A11-VALIDATION] forced {"to_stage": 3, "from_stage": 2, "by": "budget_stage_share", "timestep": 9600, "progress": 0.6, "starts": [0, 0, 0, 0, 0], "stage_entered_at": 6400, "from_kind_training_tiers": {}, "from_kind_recent_successes": 0, "from_kind_recent_episodes": 0, "streak_dropped": 0}
[A11-VALIDATION] forced {"to_stage": 4, "from_stage": 3, "by": "budget_final_formal", "timestep": 12800, "progress": 0.8, "starts": [0, 0, 0, 0, 0], "stage_entered_at": 9600, "from_kind_training_tiers": {}, "from_kind_recent_successes": 0, "from_kind_recent_episodes": 0, "streak_dropped": 0}
[A11-VALIDATION] forced {"to_stage": 2, "from_stage": 1, "by": "budget_stage_share", "timestep": 4200, "progress": 0.2625, "starts": [0, 0, 0, 0, 0], "stage_entered_at": 1000, "from_kind_training_tiers": {}, "from_kind_recent_successes": 0, "from_kind_recent_episodes": 0, "streak_dropped": 0}
ok
test_gate_leaves_constants_when_not_asked (__main__.Curriculum.test_gate_leaves_constants_when_not_asked) ... ok
test_record_only (__main__.Curriculum.test_record_only) ... ok
test_hooks_identity_when_off (__main__.Defaults.test_hooks_identity_when_off) ... ok
test_lateral_weight (__main__.Formulas.test_lateral_weight) ... ok
test_params (__main__.Formulas.test_params) ... ok
test_success_score_and_heading (__main__.Formulas.test_success_score_and_heading) ... ok
test_inside_start_keeps_b (__main__.InsideStart.test_inside_start_keeps_b) ... [DOCK-CURR] mode inside5 stage 0 first draw 8 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 7, 'mid_5s_outside_mouth': 0}
ok
test_tick_by_tick (__main__.Ledger.test_tick_by_tick) ... <LOCAL>/Python313\Lib\unittest\case.py:707: DeprecationWarning: It is deprecated to return a value that is not None from a test case (<bound method Ledger.test_tick_by_tick of <__main__.Ledger testMethod=test_tick_by_tick>>)
  return self.run(*args, **kwds)
ok
test_b_no_jump_at_wall_line (__main__.Review1.test_b_no_jump_at_wall_line) ... ok
test_rev_cap_exact (__main__.Review1.test_rev_cap_exact) ... ok
test_v_once_across_validation_reset (__main__.Review1.test_v_once_across_validation_reset) ... ok
test_validate_always (__main__.Review1.test_validate_always) ... ok
test_four_tiers (__main__.Smoke.test_four_tiers) ... ok
test_switch_tables_and_refusals (__main__.Tables.test_switch_tables_and_refusals) ... ok
test_cli (__main__.TopMix.test_cli) ... ok
test_env_draws (__main__.TopMix.test_env_draws) ... 
  inside starts checked 7, worst |reward - parts| 2.25e-05

  ledger tiers ['on_time', 'on_time', 'abnormal_timeout', 'safe_failure', 'dangerous', 'late', 'safe_failure', 'dangerous'] worst |reward - parts| 7.85e-04
    0 on_time return 123.129 {'F_end': {'A': 20.0, 'B': 5.0, 'C': 10.0, 'D': 4.999999876565953, 'E': 5.0, 'H': 5.0}, 'V_paid': [5.0, 4.077871378319159, 4.1474596270959365], 'heading_hold_paid_kept': 2.99999999999997, 'lat_weight': 1.0, 'hold_breaks': 0, 'mouth_in': 1, 'mouth_out': 0, 'circle_in': 1, 'circle_out': 0, 'topup': 1.2342170535504238e-07, 'crash_void': 0.0}
    1 on_time return 121.340 {'F_end': {'A': 20.0, 'B': 4.500000807422419, 'C': 10.0, 'D': 4.511254858702893, 'E': 5.0, 'H': 5.0}, 'V_paid': [5.0, 3.5813483971702182, 3.772551541729037], 'heading_hold_paid_kept': 2.742018441807141, 'lat_weight': 0.9000001614844838, 'hold_breaks': 0, 'mouth_in': 1, 'mouth_out': 0, 'circle_in': 1, 'circle_out': 0, 'topup': 0.48869626678297917, 'crash_void': 0.0}
    2 abnormal_timeout return 33.385 {'F_end': {'A': 20.0, 'B': 4.999999999999998, 'C': 0.0, 'D': 0.0, 'E': 0.0, 'H': 0.0}, 'V_paid': [5.0, 4.034442385046094, 4.103289524722649], 'heading_hold_paid_kept': 0.0, 'lat_weight': 0.9999999999999997, 'hold_breaks': 1, 'mouth_in': 1, 'mouth_out': 0, 'circle_in': 1, 'circle_out': 1, 'topup': 0.0, 'crash_void': 0.0}
    3 safe_failure return -2.000 {'F_end': {'A': 6.320088767886034e-06, 'B': 0.0, 'C': 0.0, 'D': 0.0, 'E': 0.0, 'H': 0.0}, 'V_paid': [0.0, 0.0, 0.0], 'heading_hold_paid_kept': 0.0, 'lat_weight': None, 'hold_breaks': 0, 'mouth_in': 0, 'mouth_out': 0, 'circle_in': 0, 'circle_out': 0, 'topup': 0.0, 'crash_void': 0.0}
    4 dangerous return 24.710 {'F_end': {'A': 16.757084370812322, 'B': 0.0, 'C': 0.0, 'D': 0.0, 'E': 0.0, 'H': 0.0}, 'V_paid': [5.0, 5.0, 0.0], 'heading_hold_paid_kept': 0.0, 'lat_weight': None, 'hold_breaks': 0, 'mouth_in': 0, 'mouth_out': 0, 'circle_in': 0, 'circle_out': 0, 'topup': 0.0, 'crash_void': 0.0}
    5 late return 95.473 {'F_end': {'A': 20.0, 'B': 4.999999999924897, 'C': 10.0, 'D': 4.999999875176821, 'E': 5.0, 'H': 5.0}, 'V_paid': [2.8835625879780675, 2.0324761872209836, 2.067160081200864], 'heading_hold_paid_kept': 2.9999999999999796, 'lat_weight': 0.9999999999849796, 'hold_breaks': 0, 'mouth_in': 1, 'mouth_out': 0, 'circle_in': 1, 'circle_out': 0, 'topup': 1.24810698806499e-07, 'crash_void': 0.0}
    6 safe_failure return 49.166 {'F_end': {'A': 20.0, 'B': 4.999999999762828, 'C': 10.0, 'D': 4.9999993814438115, 'E': 5.0, 'H': 3.0}, 'V_paid': [2.423564324940412, 1.6997481339347185, 1.7287540747868466], 'heading_hold_paid_kept': 0.0, 'lat_weight': 0.9999999999525655, 'hold_breaks': 0, 'mouth_in': 1, 'mouth_out': 0, 'circle_in': 1, 'circle_out': 0, 'topup': 0.0, 'crash_void': 0.0}
    7 dangerous return 33.789 {'F_end': {'A': 20.0, 'B': 4.999999999997462, 'C': 10.0, 'D': 4.99999996769294, 'E': 5.0, 'H': 0.0}, 'V_paid': [5.0, 3.9877635414118235, 4.055814113790865], 'heading_hold_paid_kept': 0.0, 'lat_weight': 0.9999999999994924, 'hold_breaks': 0, 'mouth_in': 1, 'mouth_out': 0, 'circle_in': 1, 'circle_out': 0, 'topup': 0.0, 'crash_void': -19.99799996769617}

  rev cap: charged 17.589 refunds {15.0: 2.8037, 16.0: 1.7194, 30.0: 0.0}
0 on_time 109 sum 126.010 disc 122.662 value 60.0
    {'version': 'dock-r1-v1', 'F_end': {'A': 20.0, 'B': 5.0, 'C': 10.0, 'D': 4.999999738672194, 'E': 5.0, 'H': 5.0}, 'V_paid': [5.0, 5.0, 5.0], 'V_counted_parts': [True, True, True], 'V_pay_count': [1, 1, 1], 'V_retreats_after_paid': 0, 'heading_hold_paid_kept': 2.9999999999999294, 'hold_breaks': 0, 'hold_break_kinds': [], 'first_hold_start_s': 5.85, 'mouth_in': 1, 'mouth_out': 0, 'circle_in': 1, 'circle_out': 0, 'lat_weight': 1.0, 'heading_end_deg': 2.351950252905935e-06, 'hold_true_s': 5.0, 'hold_estimate_s': 5.0, 'topup': 2.6131123694877615e-07, 'crash_void': 0.0, 'rev_cap_refund': 0.0, 'referee_entered': True, 'v3_paid': True, 'obs_entered': True, 'legal_inside_end': None, 'sim_stop_s': 10.85, 'E_brake_end': None, 'E_stop_end': None, 'crash_keep': None, 'end_code': 1}
1 late 180 sum 108.228 disc 103.138 value 49.73231456407642
    {'version': 'dock-r1-v1', 'F_end': {'A': 20.0, 'B': 4.999999999999621, 'C': 10.0, 'D': 4.999999709382536, 'E': 5.0, 'H': 5.0}, 'V_paid': [3.544307486040264, 2.4857726999409904, 2.512961956825908], 'V_counted_parts': [True, True, True], 'V_pay_count': [1, 1, 1], 'V_retreats_after_paid': 0, 'heading_hold_paid_kept': 2.999999999999923, 'hold_breaks': 0, 'hold_break_kinds': [], 'first_hold_start_s': 12.983333333333333, 'mouth_in': 1, 'mouth_out': 0, 'circle_in': 1, 'circle_out': 0, 'lat_weight': 0.9999999999999242, 'heading_end_deg': 2.615557182071595e-06, 'hold_true_s': 5.000000000000002, 'hold_estimate_s': 5.0, 'topup': 2.905990457333677e-07, 'crash_void': 0.0, 'rev_cap_refund': 0.0, 'referee_entered': True, 'v3_paid': True, 'obs_entered': True, 'legal_inside_end': None, 'sim_stop_s': 17.983333333333334, 'E_brake_end': None, 'E_stop_end': None, 'crash_keep': None, 'end_code': 1}
2 safe_failure 221 sum -2.000 disc -1.919 value 0.0
    {'version': 'dock-r1-v1', 'F_end': {'A': 0.0, 'B': 0.0, 'C': 0.0, 'D': 0.0, 'E': 0.0, 'H': 0.0}, 'V_paid': [0.0, 0.0, 0.0], 'V_counted_parts': [True, True, True], 'V_pay_count': [0, 0, 0], 'V_retreats_after_paid': 0, 'heading_hold_paid_kept': 0.0, 'hold_breaks': 0, 'hold_break_kinds': [], 'first_hold_start_s': None, 'mouth_in': 0, 'mouth_out': 0, 'circle_in': 0, 'circle_out': 0, 'lat_weight': None, 'heading_end_deg': 31.520418177077723, 'hold_true_s': 0.0, 'hold_estimate_s': 0.0, 'topup': 0.0, 'crash_void': 0.0, 'rev_cap_refund': 0.0, 'referee_entered': False, 'v3_paid': False, 'obs_entered': False, 'legal_inside_end': None, 'sim_stop_s': 22.083333333333332, 'E_brake_end': None, 'E_stop_end': None, 'crash_keep': None, 'end_code': 3}
3 dangerous 5 sum -2.046 disc -2.043 value -2.0
    {'version': 'dock-r1-v1', 'F_end': {'A': 0.0, 'B': 0.0, 'C': 0.0, 'D': 0.0, 'E': 0.0, 'H': 0.0}, 'V_paid': [0.0, 0.0, 0.0], 'V_counted_parts': [True, True, True], 'V_pay_count': [0, 0, 0], 'V_retreats_after_paid': 0, 'heading_hold_paid_kept': 0.0, 'hold_breaks': 0, 'hold_break_kinds': [], 'first_hold_start_s': None, 'mouth_in': 0, 'mouth_out': 0, 'circle_in': 0, 'circle_out': 0, 'lat_weight': None, 'heading_end_deg': 13.261388396144543, 'hold_true_s': 0.0, 'hold_estimate_s': 0.0, 'topup': 0.0, 'crash_void': 0.0, 'rev_cap_refund': 0.0, 'referee_entered': False, 'v3_paid': False, 'obs_entered': False, 'legal_inside_end': None, 'sim_stop_s': 0.5, 'E_brake_end': None, 'E_stop_end': None, 'crash_keep': None, 'end_code': 4}
[DOCK-CURR] mode inside5 stage 0 first draw 64 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 10, 'inside_berth': 54, 'mid_5s_outside_mouth': 0}
[DOCK-CURR] mode inside5 stage 0 first draw 64 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 10, 'inside_berth': 54, 'mid_5s_outside_mouth': 0}
ok
test_env_refuses_without_curriculum (__main__.TopMix.test_env_refuses_without_curriculum) ... ok
test_starts_split_record (__main__.TopMix.test_starts_split_record)
addendum 10 item 4: training starts by kind before / after 12800 of 16000, both groups. ... [DOCK-CURR] mode inside5 stage 0 first draw 8 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 7, 'mid_5s_outside_mouth': 0}
[A11-VALIDATION] forced {"to_stage": 1, "from_stage": 0, "by": "budget_stage_share", "timestep": 12799, "progress": 0.799937, "starts": [7, 0, 0, 0, 1], "stage_entered_at": 0, "from_kind_training_tiers": {}, "from_kind_recent_successes": 0, "from_kind_recent_episodes": 0, "streak_dropped": 0}
[A11-VALIDATION] forced {"to_stage": 4, "from_stage": 1, "by": "budget_final_formal", "timestep": 12800, "progress": 0.8, "starts": [7, 0, 0, 0, 1], "stage_entered_at": 12799, "from_kind_training_tiers": {}, "from_kind_recent_successes": 0, "from_kind_recent_episodes": 0, "streak_dropped": 0}
[DOCK-CURR] mode formal stage 0 first draw 8 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 8}
ok
test_tables (__main__.TopMix.test_tables) ... ok

----------------------------------------------------------------------
Ran 24 tests in 151.769s

OK

[exit 0]

$ python -B tasks\hazard_nav\test_a11_route_more.py
test_episode_values (__main__.Arrival.test_episode_values)
Full episodes (scripted arrival time): a new task between T_std and the v2 line scores 50..60 and after the ... ok
test_families_pinned (__main__.Arrival.test_families_pinned) ... ok
test_doubling_back (__main__.Behaviour.test_doubling_back)
Forward to 1 m before the goal circle, back to 30 %, forward again: progress never decreases and ends at its ... ok
test_moving_basin_lines (__main__.Behaviour.test_moving_basin_lines)
gate_now on the env (the hull placed at the middle of each start segment and before the first row): the ... ok
test_moving_basin_route_starts (__main__.Behaviour.test_moving_basin_route_starts) ... ok
test_fortress_gates (__main__.Geometry.test_fortress_gates) ... ok
test_moving_basin_gates_and_segments (__main__.Geometry.test_moving_basin_gates_and_segments) ... ok
test_moving_basin_starts (__main__.Geometry.test_moving_basin_starts)
Each segment: the hull wholly between its planes, CLEARANCE_M from the walls AND from every mover at t = 0; ... ok
test_version_1_refused (__main__.Geometry.test_version_1_refused) ... ok
test_preflight (__main__.Tables.test_preflight) ... ok
test_tables (__main__.Tables.test_tables) ... FAIL

======================================================================
FAIL: test_tables (__main__.Tables.test_tables)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\hazard_nav\test_a11_route_more.py", line 37, in test_tables
    self.assertEqual(set(R.STARTS_TASKS) | {"harbour_mission"}, set(A.ROUTE_STARTS_TASKS))
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: Items in the second set but not the first:
'fortress'

----------------------------------------------------------------------
Ran 11 tests in 923.934s

FAILED (failures=1)
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  arrival reach mid: t 10.37 (T_std 10.03, v2 10.70105758075353, T_ext 17.39) -> 55.000
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  arrival reach after: t 12.72 (T_std 10.03, v2 10.70105758075353, T_ext 17.39) -> 25.890
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  arrival fortress mid: t 59.13 (T_std 56.75, v2 61.48330851084728, T_ext 85.13) -> 54.969
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  arrival fortress after: t 63.48 (T_std 56.75, v2 61.48330851084728, T_ext 85.13) -> 43.234
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  arrival ring mid: t 17.40 (T_std 16.82, v2 None, T_ext 29.16) -> 58.831
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  arrival ring after: t 19.95 (T_std 16.82, v2 None, T_ext 29.16) -> 53.664
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  reach doubling back (max): ended [False, False, False], progress [17.0, 17.0, 17.0] (price 20.0), gates [0.0, 0.0, 0.0] (full 0.0), min step 0.00e+00
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  scatter doubling back (max): ended [False, False, False], progress [26.994273756526148, 27.079946129475058, 27.211738302647394] (price 30.0), gates [0.0, 0.0, 0.0] (full 0.0), min step 0.00e+00
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  fortress doubling back (max): ended [False, False, False], progress [20.58475162341849, 20.736290137852244, 20.714394021138364] (price 22.0), gates [10.0, 10.0, 10.0] (full 10.0), min step 0.00e+00
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  moving basin route starts: {'formal': 4, 'route': 4, 'intruder_formal': 0, 'no_point': 0, 'tries': 6, 'tries_max': 3, 'share_without_intruders': 0.5, 'segments': [1, 2, 1], 'moving_basin': {'versions': [2], 'layout_mover_speed_mps': [0.24002612], 'mover_speed_over_top': [0.08]}}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

[exit 1]

$ python -B tasks\docking\tests_journal\test_dock_t20_20261202.py
test_ledger_numbers (__main__.Bowl.test_ledger_numbers) ... ok
test_potential_tick_by_tick_and_reset_jump (__main__.Bowl.test_potential_tick_by_tick_and_reset_jump) ... ok
test_settlement_bonus_tiers_and_record (__main__.Bowl.test_settlement_bonus_tiers_and_record) ... ok
test_spin_while_creeping (__main__.CircleRule.test_spin_while_creeping) ... ok
test_docking_only (__main__.ClawbackSafeHalf.test_docking_only) ... ok
test_only_the_safe_failure_changes (__main__.ClawbackSafeHalf.test_only_the_safe_failure_changes) ... ok
test_bit_identical (__main__.Defaults.test_bit_identical)
Every new switch at its default (absent vs explicit) and the 'inside' curriculum: the same starts, kinds, ... 
  bowl: hold reset jump 2.9667 (<= 5 w(d)); Phi_hold - Phi_bowl = 5 f (1 - w(d)) on 900 ticks

  bowl returns off ['56.020', '30.594', '-6.516', '-59.936'] / on ['58.899', '33.395', '-6.516', '-59.936']
  spin 2.8 turns over 2 m: old (False, 0.842153846153853), record_1p5L (True, 2.520000000000031)

  safe_half: returns on ['56.020', '30.594', '-6.516', '-59.936'] / safe_half ['56.020', '30.594', '-1.779', '-59.936']; safe failure kept 5.1518 (raw, undiscounted)
[DOCK-CURR] mode inside stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3}
[DOCK-CURR] mode inside stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3}
ok
test_env_full_and_mid5 (__main__.DiagStarts.test_env_full_and_mid5) ... [DOCK-DIAG] {'env': 'USVBENCH_DOCK_DIAG_START', 'kind': 'full', 'diagnostic': True, 'note': 'DIAGNOSTIC (taskbook B1): start pose overridden by USVBENCH_DOCK_DIAG_START; not a benchmark result, never in any table', 'inside_x_ref_m': -1.5, 'inside_yaw_deg': 8.0, 'inside_entry_latch': 'set at reset as a legal entry at t = 0 (referee and estimate memory)'}
[DOCK-CURR] mode inside stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3}
[DOCK-DIAG] {'env': 'USVBENCH_DOCK_DIAG_START', 'kind': 'mid5', 'diagnostic': True, 'note': 'DIAGNOSTIC (taskbook B1): start pose overridden by USVBENCH_DOCK_DIAG_START; not a benchmark result, never in any table', 'inside_x_ref_m': -1.5, 'inside_yaw_deg': 8.0, 'inside_entry_latch': 'set at reset as a legal entry at t = 0 (referee and estimate memory)'}
[DOCK-CURR] mode inside stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3}
[DOCK-DIAG] {'env': 'USVBENCH_DOCK_DIAG_START', 'kind': 'half', 'diagnostic': True, 'note': 'DIAGNOSTIC (taskbook B1): start pose overridden by USVBENCH_DOCK_DIAG_START; not a benchmark result, never in any table', 'inside_x_ref_m': -1.5, 'inside_yaw_deg': 8.0, 'inside_entry_latch': 'set at reset as a legal entry at t = 0 (referee and estimate memory)'}
[DOCK-CURR] mode inside stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3}
ok
test_kinds_and_poses (__main__.DiagStarts.test_kinds_and_poses) ... ok
test_non_finite_step_is_null_and_strict_json (__main__.EpisodeLedger.test_non_finite_step_is_null_and_strict_json)
GPT review round 4: a tolerated non-finite step (code 9) makes a row's sums NaN; the row stays, the value ... [DOCK-CURR] mode inside5 stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1, 'mid_5s_outside_mouth': 0}
ok
test_rows_match_the_episodes (__main__.EpisodeLedger.test_rows_match_the_episodes) ... ok
test_inside_mode_draws_unchanged (__main__.Mid5Starts.test_inside_mode_draws_unchanged)
'inside' keeps its own draw function and tables (42q4 / 42q5 reproducible). ... ok
test_pose_mix_and_clearance (__main__.Mid5Starts.test_pose_mix_and_clearance) ... 
  episode ledger: 48 rows; first episodes [[None, 'on_time', 0.0, 57.820077, 56.020473, 651], [None, 'late', 0.0, 31.974016, 30.593666, 1079], [None, 'safe_failure', 0.0, -7.00042, -6.516159, 1325], [None, 'dangerous', 0.0, -60.046405, -59.93614, 30]]
[DOCK-CURR] mode inside5 stage 0 first draw 16 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 2, 'inside_berth': 14, 'mid_5s_outside_mouth': 0}
ok
test_stage_mixes (__main__.Mid5Starts.test_stage_mixes) ... ok
test_danger_code_path_impossible (__main__.SuccessCountGap.test_danger_code_path_impossible)
The other suspected path (a danger code with episode_success True) cannot happen: the contract oracle ... ok
test_gap_path_pinned (__main__.SuccessCountGap.test_gap_path_pinned) ... 
  5 m starts: 61 rows, wall clearance min 3.08 m / median 3.19 m
[DOCK-CURR] mode inside stage 0 first draw 10 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 10, 'inside_berth': 0}
[DOCK-CURR] mode inside stage 0 first draw 10 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 10, 'inside_berth': 0}
ok
test_plan_block_and_configure (__main__.Tables.test_plan_block_and_configure) ... ok
test_refusals_with_reasons (__main__.Tables.test_refusals_with_reasons) ... ok
test_three_tables (__main__.Tables.test_three_tables) ... FAIL
test_enter_exit (__main__.ValidationArena.test_enter_exit) ... 
  gap scan (offset ticks, sim success, tts, T_ext, deadline, referee tier):
    (-1.0, True, 22.5667, 22.577, 22.5833, 'late')
    (0.0, True, 22.1833, 22.1798, 22.1833, 'safe_failure')
    (0.0, True, 22.3167, 22.3098, 22.3167, 'safe_failure')
    (0.0, True, 21.5667, 21.566, 21.5667, 'safe_failure')
    (0.0, True, 22.1667, 22.1509, 22.1667, 'safe_failure')
    (0.0, True, 22.3, 22.2953, 22.3, 'safe_failure')
    (0.0, True, 21.75, 21.7465, 21.75, 'safe_failure')
    (0.0, True, 21.9833, 21.9776, 21.9833, 'safe_failure')
    (0.0, True, 22.1833, 22.1726, 22.1833, 'safe_failure')
    (1.5, False, None, 21.8115, 21.8167, 'safe_failure')
  gap episodes (first) 8, (all settled) 8: journal successes {0: 0, 1: 0, 2: 9, 3: 0}, referee successes {0: 0, 1: 0, 2: 1, 3: 0}
[DOCK-CURR] mode inside5 stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3, 'mid_5s_outside_mouth': 0}
ok
test_pause_and_promotion (__main__.ValidationArena.test_pause_and_promotion) ... [DOCK-CURR] mode inside5 stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3, 'mid_5s_outside_mouth': 0}
[A11-VALIDATION] {"index": 0, "timestep": 2, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 7.319, "wall_with_resets_s": 7.42, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 7.42, "wall_share": 0.9695, "validation_over_training": 31.8359, "errors": 0}
[A11-VALIDATION] {"index": 1, "timestep": 4, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": true, "streak": 1, "promoted": false, "wall_s": 7.452, "wall_with_resets_s": 7.547, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 14.967, "wall_share": 0.9786, "validation_over_training": 45.738, "errors": 0}
[A11-VALIDATION] {"index": 2, "timestep": 6, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": true, "streak": 2, "promoted": true, "wall_s": 7.372, "wall_with_resets_s": 7.47, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 22.437, "wall_share": 0.9811, "validation_over_training": 52.0434, "errors": 0}
[A11-VALIDATION] {"index": 3, "timestep": 8, "stage": 1, "kind": "easy_2s_outside_mouth", "successes": 4, "episodes": 4, "passed": true, "streak": 1, "promoted": false, "wall_s": 7.419, "wall_with_resets_s": 7.527, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 29.965, "wall_share": 0.9795, "validation_over_training": 47.7533, "errors": 0}
ok
test_pause_on_a_natural_end_balances_the_ledger (__main__.ValidationArena.test_pause_on_a_natural_end_balances_the_ledger)
T-20 review: a row that ends on the pause step was auto-reset into a new training episode before the pause; ... 
  docking validation records: [{'stage': 0, 'kind': 'inside_berth', 'episodes': 4, 'successes': 4, 'passed': False, 'streak': 0, 'promoted': False}, {'stage': 0, 'kind': 'inside_berth', 'episodes': 4, 'successes': 4, 'passed': True, 'streak': 1, 'promoted': False}, {'stage': 0, 'kind': 'inside_berth', 'episodes': 4, 'successes': 4, 'passed': True, 'streak': 2, 'promoted': True}, {'stage': 1, 'kind': 'easy_2s_outside_mouth', 'episodes': 4, 'successes': 4, 'passed': True, 'streak': 1, 'promoted': False}]
  gate wall per validation (CPU stub, s): [7.42, 7.547, 7.47, 7.527]
[DOCK-CURR] mode inside5 stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3, 'mid_5s_outside_mouth': 0}
[A11-VALIDATION] {"index": 0, "timestep": 80, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 7.294, "wall_with_resets_s": 7.386, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 7.386, "wall_share": 0.492, "validation_over_training": 0.9685, "errors": 0}
Exception ignored in: <finalize object at 0x1e72f995ba0; dead>
Traceback (most recent call last):
  File "<LOCAL>/Python313\Lib\weakref.py", line 590, in __call__
    return info.func(*info.args, **(info.kwargs or {}))
  File "<LOCAL>/Python313\Lib\tempfile.py", line 940, in _cleanup
    cls._rmtree(name, ignore_errors=ignore_errors)
  File "<LOCAL>/Python313\Lib\tempfile.py", line 935, in _rmtree
    _shutil.rmtree(name, onexc=onexc)
  File "<LOCAL>/Python313\Lib\shutil.py", line 790, in rmtree
    return _rmtree_unsafe(path, onexc)
  File "<LOCAL>/Python313\Lib\shutil.py", line 629, in _rmtree_unsafe
    onexc(os.unlink, fullname, err)
  File "<LOCAL>/Python313\Lib\tempfile.py", line 910, in onexc
    _os.unlink(path)
PermissionError: [WinError 32] 另一个程序正在使用此文件，进程无法访问。: '<LOCAL>/AppData\\Local\\Temp\\a11p2-test-6amjoywa\\progress.log'
ok
test_time_limit_full_route (__main__.ValidationArena.test_time_limit_full_route)
Supplement 2: limit = 1.5 x the FULL route's standard time at every stage (no remaining-route shrink); a ... 
  ledger after a pause on a natural end (4 of 4 rows; fixture resets before: 4): {'started': 16, 'finished': 4, 'cut': 4, 'cut_fresh': 4, 'in_flight': 4, 'balanced': False}
[DOCK-CURR] mode inside5 stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3, 'mid_5s_outside_mouth': 0}

  docking validation time limits (s): [22.09, 22.47, 22.28, 21.99] (standard [14.72, 14.98, 14.85, 14.66])
[A11-VALIDATION] {"index": 0, "timestep": 2, "stage": 0, "kind": "inside_berth", "successes": 0, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 0.233, "wall_with_resets_s": 0.335, "simulated_s": 0.2, "stopped_early": null, "undecided": 0, "over_time_limit": 4, "wall_total_s": 0.335, "wall_share": 0.6007, "validation_over_training": 1.5046, "errors": 0}
Exception ignored in: <finalize object at 0x1e72e1e3be0; dead>
Traceback (most recent call last):
  File "<LOCAL>/Python313\Lib\weakref.py", line 590, in __call__
    return info.func(*info.args, **(info.kwargs or {}))
  File "<LOCAL>/Python313\Lib\tempfile.py", line 940, in _cleanup
    cls._rmtree(name, ignore_errors=ignore_errors)
  File "<LOCAL>/Python313\Lib\tempfile.py", line 935, in _rmtree
    _shutil.rmtree(name, onexc=onexc)
  File "<LOCAL>/Python313\Lib\shutil.py", line 790, in rmtree
    return _rmtree_unsafe(path, onexc)
  File "<LOCAL>/Python313\Lib\shutil.py", line 629, in _rmtree_unsafe
    onexc(os.unlink, fullname, err)
  File "<LOCAL>/Python313\Lib\tempfile.py", line 910, in onexc
    _os.unlink(path)
PermissionError: [WinError 32] 另一个程序正在使用此文件，进程无法访问。: '<LOCAL>/AppData\\Local\\Temp\\a11p2-test-px9oi5x9\\progress.log'
ok
test_training_never_promotes_under_validation (__main__.ValidationArena.test_training_never_promotes_under_validation) ... [DOCK-CURR] mode inside5 stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1, 'mid_5s_outside_mouth': 0}
ok
test_book_rule_is_dockings (__main__.ValidationRules.test_book_rule_is_dockings) ... ok
test_diag_start_refused_in_training (__main__.ValidationRules.test_diag_start_refused_in_training) ... ok
test_exactly_64_rows (__main__.ValidationRules.test_exactly_64_rows) ... ok
test_ledger_in_flight_without_state_n (__main__.ValidationRules.test_ledger_in_flight_without_state_n)
hazard_nav (T-17) keeps no state.n: the rows in flight come from the env's num_envs. ... ok
test_rule_texts_follow_the_run (__main__.ValidationRules.test_rule_texts_follow_the_run) ... <LOCAL>/Python313\Lib\ast.py:50: ResourceWarning: unclosed file <_io.TextIOWrapper name='<LOCAL>/AppData\\Local\\Temp\\a11p2-test-6amjoywa\\progress.log' mode='a' encoding='ascii'>
  return compile(source, filename, mode, flags,
ResourceWarning: Enable tracemalloc to get the object allocation traceback
<LOCAL>/Python313\Lib\ast.py:50: ResourceWarning: unclosed file <_io.TextIOWrapper name='<LOCAL>/AppData\\Local\\Temp\\a11p2-test-px9oi5x9\\progress.log' mode='a' encoding='ascii'>
  return compile(source, filename, mode, flags,
ResourceWarning: Enable tracemalloc to get the object allocation traceback
ok
test_success_after_the_limit (__main__.ValidationRules.test_success_after_the_limit) ... ok

======================================================================
FAIL: test_three_tables (__main__.Tables.test_three_tables)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\docking\tests_journal\test_dock_t20_20261202.py", line 172, in test_three_tables
    self.assertEqual(A.A11_VERSION, "a11-vnext-stage3-v16")   # v16: T20261203-02
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 'a11-vnext-stage3-v19' != 'a11-vnext-stage3-v16'
- a11-vnext-stage3-v19
?                    ^
+ a11-vnext-stage3-v16
?                    ^


----------------------------------------------------------------------
Ran 30 tests in 301.884s

FAILED (failures=1)

[exit 1]

$ python -B tasks\harbor_mission\test_a11_eval_harbour.py
test_10hz_clock_divisors (__main__.EvalObservation.test_10hz_clock_divisors) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-ejlotb92\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-ejlotb92\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 50 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 51; checkpoint value takes 50 observation numbers, the evaluation builds 51
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-ejlotb92\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 51 observation numbers, the training run trained with 52 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 52 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 52 observation numbers, the evaluation builds 51; checkpoint value takes 52 observation numbers, the evaluation builds 51
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-ejlotb92\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-ejlotb92\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 53 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 53 observation numbers, the evaluation builds 51; checkpoint value takes 53 observation numbers, the evaluation builds 51
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-ejlotb92\run: obs_yawrate_norm: the evaluation builds 'fixed', the training run 'vessel_rmax'
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 5 tests in 138.779s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  {"base": 49, "clock_row0": {"first": [0.9996, 0.999757], "last": [0.52029, 0.708451]}, "control_ticks": 1200, "decisions": 200, "episode_ends": 30, "hold": 6, "mid_hold_ends": 20, "obs_dim": 51, "sk_timer": null, "task": "journal:harbour_mission"}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  {"base": 49, "clock_row0": {"first": [0.9996, 0.999757], "last": [0.920048, 0.951409]}, "control_ticks": 200, "decisions": 200, "episode_ends": 5, "hold": 1, "mid_hold_ends": null, "obs_dim": 51, "sk_timer": null, "task": "journal:harbour_mission"}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  {
 "--a11-obs-clock off --a11-decision-hz 10 --a11-obs-speed-norm vessel_top --a11-obs-yawrate-norm vessel_rmax": "49 != 51",
 "--a11-obs-clock on --a11-decision-hz 10 --a11-obs-speed-norm vessel_top": "False is not true : decision 0",
 "--a11-obs-clock on --a11-decision-hz 10 --a11-obs-yawrate-norm vessel_rmax": "False is not true : decision 0",
 "--a11-obs-clock on --a11-decision-hz 60 --a11-obs-speed-norm vessel_top --a11-obs-yawrate-norm vessel_rmax": "False is not true : tick 1"
}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  {
 "accepted": {
  "checkpoint_input_widths": {
   "policy": 51,
   "state_preprocessor": 51,
   "value": 51
  },
  "obs_dim_source": "ppo_fix.json a11_vnext.block.obs_dim",
  "sidecar_io": {
   "active": true,
   "carrier": "harbor_mission",
   "decision_hz": 10,
   "hold_ticks": 6,
   "obs_base": 49,
   "obs_clock": "on",
   "obs_dim": 51,
   "obs_dock_motion": "off",
   "obs_extra": 2,
   "obs_frames": 1,
   "obs_frames_reproject": "interp_fill",
   "obs_line": "off",
   "obs_sk_timer": "off",
   "obs_speed_norm": "vessel_top",
   "obs_yawrate_norm": "vessel_rmax"
  }
 },
 "refused": {
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-ejlotb92\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-ejlotb92\\stranger.pt (sha256 a1ccd0e3f1350633e59f10ef70eacc29ee26d484da2b2e0c73d7a06fd4d1ecd2) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 50 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 51; checkpoint value takes 50 observation numbers, the evaluation builds 51",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-ejlotb92\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-ejlotb92\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-ejlotb92\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-ejlotb92\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 53 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 53 observation numbers, the evaluation builds 51; checkpoint value takes 53 observation numbers, the evaluation builds 51",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-ejlotb92\\run: obs_yawrate_norm: the evaluation builds 'fixed', the training run 'vessel_rmax'",
  "task differs from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-ejlotb92\\run: obs_dim: the evaluation builds 44, the training run 51; task: the evaluation runs 'journal:reach', the training run trained 'harbour_mission'",
  "trained width the env does not give": "install: the evaluation built 51 observation numbers, the training run trained with 52 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 52 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 52 observation numbers, the evaluation builds 51; checkpoint value takes"
 },
 "task": "journal:harbour_mission",
 "trained_obs_dim": 51
}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  {"steps": 200, "task": "journal:harbour_mission", "tensors_compared": 1001}

[exit 0]

$ python -B tasks\harbor_mission\test_a11_harbour.py
test_failure_tiers_from_the_trainer_reward (__main__.FailureTiers.test_failure_tiers_from_the_trainer_reward) ... ok
test_clock_and_divisors (__main__.Observation.test_clock_and_divisors) ... ok
test_old_clearance_terms_out_new_term_in (__main__.Obstacle.test_old_clearance_terms_out_new_term_in)
rw_obstacle: diff = -(new charge) + (barrier + log proximity term), the old part recomputed here from the ... ok
test_carried_and_refused (__main__.Preflight.test_carried_and_refused) ... ok
test_same_trajectory_returns (__main__.TenVersusSixty.test_same_trajectory_returns) ... ok

----------------------------------------------------------------------
Ran 5 tests in 338.251s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  harbour (skeleton), BlueBoat, failure tiers (10 Hz, 1/50, gamma vnext)
  trajectory             tier              code  PPO steps  return(raw) inside  terms(raw)
  stay                   safe_failure         3        686      -6.587  True   prog 0.000 time 2.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  astern 5 s             abnormal_timeout     3        678     -55.161  False  prog 0.000 time 2.000 obst 0.000 aste 0.004 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  spin                   abnormal_timeout     3        689     -26.082  True   prog 0.000 time 2.000 obst 0.000 aste 0.000 circ 0.909 offl 0.000 sk_w 0.000 dock 0.000
  out @30                dangerous            4          5  -16015.193  False  prog 0.000 time 0.015 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  NOTE: astern / out rows are outside their spec-4 intervals: the old harbour progress (20.0 per metre) is still in the reward
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  harbour obstacle term: 836 ticks, h max 0.987, old terms removed max 0.0161 per tick, worst |diff - want| 1.48e-08
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Harbor visualization could not be created: No module named 'omni'

  harbour, 10 Hz vs 60 Hz returns (raw): ['-15911.2188', '-55.1607'] vs ['-15911.2188', '-55.1607']; tiers ['dangerous', 'abnormal_timeout']; PPO steps [11, 678] vs [61, 4063]

[exit 0]

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_old_exam_fingerprints.py
test_six_old_tasks (__main__.OldExamFingerprints.test_six_old_tasks) ... ok

----------------------------------------------------------------------
Ran 1 test in 95.820s

OK

  docking ('c7a9b212d79e64d2f423b49c05a9b1b966cea10955d355928a197dc8bdb406e7', 600, 15, 46)

  path_following ('c25baefb2b259b8bd0eedd91a9d7845bf0c59ae5e49767423bffb73f43dbc14d', 600, 15, 45)

  iceberg ('fba18590c5a1b1b020e5d622f08e98e8a4f2439d429d5672d5d3f7942f2aeefd', 600, 5, 44)

  ring ('710409a8539165aa69d9507d2ac9d59ec6d0cb309ac7f8c807d889ccba72828e', 600, 2, 44)

  forced_crossing ('188383eb391b3a5378f77424c5c294bfe257fa56ed8ed01cb56e4788d33fe7c3', 600, 2, 44)

  reach ('20faa0572b64a175c4e91ede4b1c828d695bef4047533d4b3258df722acd594c', 600, 1, 44)

[exit 0]

$ python -B tasks\hazard_nav\test_a11_route.py
test_filled_field (__main__.Geometry.test_filled_field)
Along random reachable hull positions R is finite and a 2 cm step never moves it by more than a few cm. ... ok
test_starts (__main__.Geometry.test_starts) ... ok
test_arrival (__main__.Tables.test_arrival) ... ok
test_tables (__main__.Tables.test_tables) ... ok
test_last_tick_counts (__main__.Wiring.test_last_tick_counts)
Arriving on the deadline tick (T_ext rounded up) is a late success worth 35; one tick later a safe failure. ... ok
test_off_bit_identical (__main__.Wiring.test_off_bit_identical) ... ok
test_route_start_clock (__main__.Wiring.test_route_start_clock) ... ok
test_there_and_back (__main__.Wiring.test_there_and_back)
Along the formal route past the gate and back to the start: progress and gate net 0; peak = the share walked. ... ok

----------------------------------------------------------------------
Ran 8 tests in 220.247s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  iceberg filled field: 1318 pairs (114 beside a disk), worst change over 2 cm 0.047 m
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  ring filled field: 1336 pairs (106 beside a disk), worst change over 2 cm 0.046 m
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  forced_crossing filled field: 819 pairs (44 beside a disk), worst change over 2 cm 0.044 m
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  iceberg starts drawn by the env: {'formal': 5, 'route': 3, 'intruder_formal': 0, 'no_point': 0, 'tries': 13, 'tries_max': 7, 'share_without_intruders': 0.4}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  ring starts drawn by the env: {'formal': 5, 'route': 3, 'intruder_formal': 0, 'no_point': 0, 'tries': 3, 'tries_max': 1, 'share_without_intruders': 0.4}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  forced_crossing starts drawn by the env: {'formal': 5, 'route': 3, 'intruder_formal': 0, 'no_point': 0, 'tries': 3, 'tries_max': 1, 'share_without_intruders': 0.4}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  iceberg there and back: peak progress [27.87020898328662, 27.786976841901502] gate [0.0, 0.0], end progress [0.0, 0.0] gate [0.0, 0.0], episode end None
  fed reward over the whole trip (only the small charges are left): [-1.16433612635592, -1.1658953910809942]
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  ring there and back: peak progress [20.045402713803735, 20.017740407143144] gate [10.0, 10.0], end progress [0.0, 0.0] gate [0.0, 0.0], episode end None
  fed reward over the whole trip (only the small charges are left): [-1.2162709918338805, -1.1109026572667062]
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  forced_crossing there and back: peak progress [19.508984263599285, 19.496800905420837] gate [10.0, 10.0], end progress [0.0, 0.0] gate [0.0, 0.0], episode end None
  fed reward over the whole trip (only the small charges are left): [-1.223436089931056, -1.1004996297415346]

[exit 0]

$ python -B tasks\hazard_nav\test_a11_vnext_stage1.py
test_boundaries (__main__.Boundaries.test_boundaries) ... ok
test_clock_values_and_extreme_deadline (__main__.ClockAndDeadline.test_clock_values_and_extreme_deadline) ... ok
test_wamv_extreme_capped_at_frozen_deadline (__main__.ClockAndDeadline.test_wamv_extreme_capped_at_frozen_deadline) ... ok
test_drift_backwards_with_the_current_is_not_astern (__main__.ClockOnlyAndAstern.test_drift_backwards_with_the_current_is_not_astern)
总待办 1.7: bow against the current, carried backwards over ground but moving ahead through the water -> ... ok
test_obs_clock_alone_leaves_reward_and_42_numbers_bit_identical (__main__.ClockOnlyAndAstern.test_obs_clock_alone_leaves_reward_and_42_numbers_bit_identical) ... ok
test_five_outcomes_and_order (__main__.FiveOutcomes.test_five_outcomes_and_order) ... ok
test_safe_and_abnormal_and_dangerous_returns_inside_spec_intervals (__main__.FiveOutcomes.test_safe_and_abnormal_and_dangerous_returns_inside_spec_intervals)
With no progress made, stage-1 returns of these three tiers fall in the spec-4 intervals. ... ok
test_flat_penalty_once_and_bootstrap_codes (__main__.OldTerminalWithHold.test_flat_penalty_once_and_bootstrap_codes) ... ok
test_new_values_and_refusals (__main__.Preflight.test_new_values_and_refusals) ... ok
test_old_values_add_nothing (__main__.Preflight.test_old_values_add_nothing) ... ok
test_training_record_accepts_the_a11_code9_replacement_only_as_stated (__main__.Preflight.test_training_record_accepts_the_a11_code9_replacement_only_as_stated)
ppo_training_record.validate: under tiers5 the code-9 replacement is -rw_terminal_dangerous (source ... ok
test_training_record_tiers5_override_wins_for_a_family_without_penalty (__main__.Preflight.test_training_record_tiers5_override_wins_for_a_family_without_penalty)
D02 PF: path_following / station_keeping have no termination-penalty field; under tiers5 their code-9 ... ok
test_gamma_table_every_hazard_nav_task_and_vessel (__main__.Rules.test_gamma_table_every_hazard_nav_task_and_vessel) ... ok
test_switch_validation (__main__.Rules.test_switch_validation) ... ok
test_tier_order_rules (__main__.Rules.test_tier_order_rules) ... ok
test_same_trajectory_returns (__main__.TenVersusSixty.test_same_trajectory_returns) ... ok

----------------------------------------------------------------------
Ran 16 tests in 121.658s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  boundary returns (raw): slowest on-time 73.734, fastest late 49.699, crash on last step -59.207
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  outcome            code  ticks  return(raw)  terminal part(raw)  spec interval   inside
  on_time               1     58      76.142             58.347   [  37.0,   60.0]  False
  late                  1    129      49.367             32.858   [  17.0,   35.0]  False
  safe_failure          3    190      -9.081             -4.557   [ -16.0,   -4.0]  True
  abnormal_timeout      3    202     -27.207            -22.645   [ -36.0,  -20.0]  True
  dangerous             4      5     -59.983            -59.858   [ -71.0,  -48.0]  True
  dangerous             2     80     -48.499            -58.855   [ -71.0,  -48.0]  True
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  old terminal + 10 Hz hold: failure-step rewards -25.990 (collision), -25.004 (out of bounds); g77c {'per_code': {'2': 10, '4': 62}, 'per_code_env_already_charged': {'2': 10}}

  gamma_rule vnext (10 Hz / 60 Hz):
    reach            blueboat  T_ext_max   45.53 s  gamma10 0.9995100  gamma60 0.99991832
    reach            wamv      T_ext_max  270.77 s  gamma10 0.9999176  gamma60 0.99998627
    scatter          blueboat  T_ext_max   91.46 s  gamma10 0.9997560  gamma60 0.99995934
    scatter          wamv      T_ext_max  543.93 s  gamma10 0.9999590  gamma60 0.99999316
    forced_crossing  blueboat  T_ext_max   82.98 s  gamma10 0.9997311  gamma60 0.99995518
    forced_crossing  wamv      T_ext_max  493.51 s  gamma10 0.9999548  gamma60 0.99999246
    moving_basin     blueboat  T_ext_max  115.48 s  gamma10 0.9998068  gamma60 0.99996780
    moving_basin     wamv      T_ext_max  686.82 s  gamma10 0.9999675  gamma60 0.99999459
    ring             blueboat  T_ext_max   91.46 s  gamma10 0.9997560  gamma60 0.99995934
    ring             wamv      T_ext_max  543.93 s  gamma10 0.9999590  gamma60 0.99999316
    iceberg          blueboat  T_ext_max  114.78 s  gamma10 0.9998056  gamma60 0.99996760
    iceberg          wamv      T_ext_max  682.61 s  gamma10 0.9999673  gamma60 0.99999455
    fortress         blueboat  T_ext_max  131.27 s  gamma10 0.9998300  gamma60 0.99997167
    fortress         wamv      T_ext_max  780.71 s  gamma10 0.9999714  gamma60 0.99999524
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  10 Hz vs 60 Hz returns (raw): ['75.8224', '-59.9602', '-27.0624'] vs ['75.8224', '-59.9602', '-27.0624']; PPO steps [67, 11, 190] vs [400, 61, 1137]

[exit 0]

$ python -B tasks\hazard_nav\test_a11_vnext_stage3_wiring.py
test_preflight_reach_real_pool (__main__.BudgetRule.test_preflight_reach_real_pool) ... ok
test_rule_arithmetic (__main__.BudgetRule.test_rule_arithmetic) ... ok
test_referee_rule_and_reward_term_share_one_accumulator (__main__.CirclingOnRoute.test_referee_rule_and_reward_term_share_one_accumulator)
scatter: the circling record uses the remaining ROUTE length; the per-tick rw_circle intensity equals the ... ok
test_circle_on_reach (__main__.Decomposition.test_circle_on_reach) ... ok
test_obstacle_on_scatter (__main__.Decomposition.test_obstacle_on_scatter)
Heading at the blocking pillar of scatter: the old ray-log term is taken out exactly (recomputed here from ... ok
test_progress_on_reach (__main__.Decomposition.test_progress_on_reach) ... ok
test_time_and_astern_on_reach (__main__.Decomposition.test_time_and_astern_on_reach) ... ok
test_tiers_inside_spec_intervals_and_ordered (__main__.FiveTiersFullReward.test_tiers_inside_spec_intervals_and_ordered) ... ok
test_bridge_walk (__main__.IntruderVelocity.test_bridge_walk) ... ok
test_moving_basin_natives_through_the_real_bridge (__main__.IntruderVelocity.test_moving_basin_natives_through_the_real_bridge)
moving basin (native movers in D7-owned slots, ray-visible): the velocities read through the real E4 ... ok
test_object_velocity (__main__.IntruderVelocity.test_object_velocity) ... ok
test_calm_slot_kept (__main__.MixtureExceptions.test_calm_slot_kept) ... ok
test_divisors (__main__.ObservationNorms.test_divisors) ... ok
test_eval_side (__main__.ObservationNorms.test_eval_side) ... ok
test_full_new_block (__main__.Preflight.test_full_new_block) ... ok
test_old_values_add_nothing (__main__.Preflight.test_old_values_add_nothing) ... ok
test_refusals (__main__.Preflight.test_refusals) ... ok
test_forced_crossing_route_field_is_continuous_through_the_gate (__main__.ProgressContinuity.test_forced_crossing_route_field_is_continuous_through_the_gate)
Spec 11 forced crossing: p must use the route THROUGH the gate; check that the discrete route field (the ... ok
test_hazard_nav_route_potential_has_no_jump (__main__.ProgressContinuity.test_hazard_nav_route_potential_has_no_jump)
scatter (geodesic route around the pillars): along a straight run Phi changes per tick by at most what ... ok
test_line_progress_gate_switch (__main__.ProgressContinuity.test_line_progress_gate_switch)
Owner answer 2 (controller-chosen change of spec 16.2): nearest point on the current or previous segment. ... ok
test_trapezoid_detour (__main__.ProgressContinuity.test_trapezoid_detour) ... ok
test_cli_values_are_the_shared_table (__main__.SwitchTable.test_cli_values_are_the_shared_table) ... ok
test_defaults_and_activity (__main__.SwitchTable.test_defaults_and_activity) ... ok
test_same_trajectory_returns (__main__.TenVersusSixtyFull.test_same_trajectory_returns) ... 
  budget rule, reach WAM-V 10 Hz (real pool medians 64.63 s WAM-V / 10.87 s BlueBoat): 96000 PPO steps = 9600 s simulated per env (old default 192000 steps at 60 Hz = 3200 s)

  budget rule (injected medians 21 / 66 s): WAM-V 10 Hz 51200 PPO steps (raw 50285.7), BlueBoat 16000
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  obstacle term on scatter (straight at the pillar): 474 ticks, h max 0.995, worst |diff - want| 1.09e-09
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  outcome            code  PPO steps  return(raw)  spec interval    inside  terms(raw: progress time obstacle astern circle)
  on_time               1         58      57.699   [  37.0,   60.0]  True   -0.252 0.657 0.000 0.000 0.000
  late                  1        129      31.481   [  17.0,   35.0]  True   -0.568 1.422 0.000 0.000 0.000
  safe_failure          3        190      -6.468   [ -16.0,   -4.0]  True   0.000 2.002 0.000 0.000 0.000
  abnormal(astern)      3        202     -24.597   [ -36.0,  -20.0]  True   0.000 2.000 0.000 0.048 0.000
  dangerous(out@30)     4          5     -59.913   [ -71.0,  -48.0]  True   0.000 0.055 0.000 0.000 0.000
  dangerous(99%,out)    4         90     -58.363   [ -71.0,  -48.0]  True   -0.390 0.949 0.000 0.000 0.000
  abnormal(circling)    3        199     -25.231   [ -36.0,  -20.0]  True   0.000 2.000 0.000 0.000 0.685
  dangerous(pillar)     2         80     -59.426   [ -71.0,  -48.0]  True   -0.096 0.539 0.038 0.000 0.000
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  moving basin: 20 D7-owned movers, speeds ['0.000', '0.000', '0.000', '0.000', '0.000', '0.000'] m/s; rows with D7 velocities read 30
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
  refused --a11-rw-time-cost vnext                                               rw_time_cost only together with rw_terminal tiers5 (owner answer 8, 2026-11-26: the spec-5
  refused --a11-rw-obstacle vnext                                                rw_obstacle only together with rw_terminal tiers5 (owner answer 8, 2026-11-26: the spec-5 
  refused --a11-rw-astern vnext                                                  rw_astern only together with rw_terminal tiers5 (owner answer 8, 2026-11-26: the spec-5 ca
  refused --a11-rw-circle on                                                     rw_circle only together with rw_terminal tiers5 (owner answer 8, 2026-11-26: the spec-5 ca
  refused --a11-rw-progress-amp vnext --a11-rw-progress-clawback on              rw_progress_clawback only together with rw_terminal tiers5 (owner answer 8, 2026-11-26: th
  refused --a11-rw-terminal tiers5 --a11-rw-progress-clawback on                 --a11-rw-progress-clawback on needs --a11-rw-progress-amp vnext (it acts on Phi = 20 p)
  refused --a11-rw-terminal tiers5 --a11-rw-offline on                           rw_offline=on has no hazard_nav carrier (defined for path_following, path_hazard)
  refused --a11-obs-sk-timer on                                                  obs_sk_timer=on has no hazard_nav carrier (defined for station_keeping)
  refused --a11-mixture-exceptions calm                                          --a11-mixture-exceptions calm: reach / blueboat_v2 has no J10 training-level exception (no
  refused --a11-budget-rule vnext --budget-timesteps 16000                       --a11-budget-rule vnext computes the budget: --budget-timesteps is refused with it

  forced crossing route field along start -> gate before / centre / after -> goal:
    blueboat_v2       env 0 ep 0  non-finite steps 0  max |dR|/ds 1.060  R(start) 27.21 m (nominal route 27.82 m)
    blueboat_v2       env 0 ep 1  non-finite steps 0  max |dR|/ds 1.204  R(start) 29.07 m (nominal route 30.87 m)
    blueboat_v2       env 0 ep 2  non-finite steps 0  max |dR|/ds 1.149  R(start) 28.04 m (nominal route 29.66 m)
    blueboat_v2       env 1 ep 0  non-finite steps 0  max |dR|/ds 1.185  R(start) 28.24 m (nominal route 30.93 m)
    blueboat_v2       env 1 ep 1  non-finite steps 0  max |dR|/ds 1.067  R(start) 27.00 m (nominal route 29.04 m)
    blueboat_v2       env 1 ep 2  non-finite steps 0  max |dR|/ds 1.169  R(start) 29.07 m (nominal route 30.16 m)
    wamv_vrx_v2_opt1  env 0 ep 0  non-finite steps 0  max |dR|/ds 1.063  R(start) 121.83 m (nominal route 124.64 m)
    wamv_vrx_v2_opt1  env 0 ep 1  non-finite steps 0  max |dR|/ds 1.213  R(start) 130.18 m (nominal route 138.76 m)
    wamv_vrx_v2_opt1  env 0 ep 2  non-finite steps 0  max |dR|/ds 1.156  R(start) 126.47 m (nominal route 133.05 m)
    wamv_vrx_v2_opt1  env 1 ep 0  non-finite steps 0  max |dR|/ds 1.193  R(start) 127.40 m (nominal route 138.69 m)
    wamv_vrx_v2_opt1  env 1 ep 1  non-finite steps 0  max |dR|/ds 1.070  R(start) 120.90 m (nominal route 130.03 m)
    wamv_vrx_v2_opt1  env 1 ep 2  non-finite steps 0  max |dR|/ds 1.176  R(start) 130.18 m (nominal route 135.40 m)
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  route potential continuity (scatter): 900 ticks, worst |dPhi| = 1.000 x 20 v dt / R0 (a jump of one gate radius would be > 50); held ticks 5; fields built 3 for 3 episodes

  line progress (answer 2): on the line worst |dPhi| 0.0111 (one tick = 0.0111), at the switch 0.0111; inside cut e = 0.5 m: worst 0.3444 (= 20 x 2e / 60 = 0.3333, at the corner bisector), at the switch 0.0111; spec 16.2 form at the switch 0.678 / 0.822
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  full new reward, 10 Hz vs 60 Hz returns (raw): ['57.3217', '-59.8184', '-24.7464', '-25.1965'] vs ['57.3217', '-59.8184', '-24.7464', '-25.1965']; tiers ['on_time', 'dangerous', 'abnormal_timeout', 'abnormal_timeout']; PPO steps [67, 11, 190, 202] vs [400, 61, 1137, 1212]ok

----------------------------------------------------------------------
Ran 24 tests in 149.090s

OK


[exit 0]

$ python -B tasks\hazard_nav\test_a11_route_more.py
test_episode_values (__main__.Arrival.test_episode_values)
Full episodes (scripted arrival time): a new task between T_std and the v2 line scores 50..60 and after the ... ok
test_families_pinned (__main__.Arrival.test_families_pinned) ... ok
test_doubling_back (__main__.Behaviour.test_doubling_back)
Forward to 1 m before the goal circle, back to 30 %, forward again: progress never decreases and ends at its ... ok
test_moving_basin_lines (__main__.Behaviour.test_moving_basin_lines)
gate_now on the env (the hull placed at the middle of each start segment and before the first row): the ... ok
test_moving_basin_route_starts (__main__.Behaviour.test_moving_basin_route_starts) ... ok
test_fortress_gates (__main__.Geometry.test_fortress_gates) ... ok
test_moving_basin_gates_and_segments (__main__.Geometry.test_moving_basin_gates_and_segments) ... ok
test_moving_basin_starts (__main__.Geometry.test_moving_basin_starts)
Each segment: the hull wholly between its planes, CLEARANCE_M from the walls AND from every mover at t = 0; ... ok
test_version_1_refused (__main__.Geometry.test_version_1_refused) ... ok
test_preflight (__main__.Tables.test_preflight) ... ok
test_tables (__main__.Tables.test_tables) ... ok

----------------------------------------------------------------------
Ran 11 tests in 961.486s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  arrival reach mid: t 10.37 (T_std 10.03, v2 10.70105758075353, T_ext 17.39) -> 55.000
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  arrival reach after: t 12.72 (T_std 10.03, v2 10.70105758075353, T_ext 17.39) -> 25.890
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  arrival fortress mid: t 59.13 (T_std 56.75, v2 61.48330851084728, T_ext 85.13) -> 54.969
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  arrival fortress after: t 63.48 (T_std 56.75, v2 61.48330851084728, T_ext 85.13) -> 43.234
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  arrival ring mid: t 17.40 (T_std 16.82, v2 None, T_ext 29.16) -> 58.831
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  arrival ring after: t 19.95 (T_std 16.82, v2 None, T_ext 29.16) -> 53.664
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  reach doubling back (max): ended [False, False, False], progress [17.0, 17.0, 17.0] (price 20.0), gates [0.0, 0.0, 0.0] (full 0.0), min step 0.00e+00
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  scatter doubling back (max): ended [False, False, False], progress [26.994273756526148, 27.079946129475058, 27.211738302647394] (price 30.0), gates [0.0, 0.0, 0.0] (full 0.0), min step 0.00e+00
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  fortress doubling back (max): ended [False, False, False], progress [20.58475162341849, 20.736290137852244, 20.714394021138364] (price 22.0), gates [10.0, 10.0, 10.0] (full 10.0), min step 0.00e+00
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  moving basin route starts: {'formal': 4, 'route': 4, 'intruder_formal': 0, 'no_point': 0, 'tries': 6, 'tries_max': 3, 'share_without_intruders': 0.5, 'segments': [1, 2, 1], 'moving_basin': {'versions': [2], 'layout_mover_speed_mps': [0.24002612], 'mover_speed_over_top': [0.08]}}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

[exit 0]

$ python -B tasks\hazard_nav\test_deadline_uncap_env.py
test_a11_lines (__main__.DeadlineUncapEnv.test_a11_lines) ... ok
test_v1_unchanged (__main__.DeadlineUncapEnv.test_v1_unchanged) ... ok
test_vnext_runs_to_the_extreme_time_past_the_frozen_deadline (__main__.DeadlineUncapEnv.test_vnext_runs_to_the_extreme_time_past_the_frozen_deadline) ... ok

----------------------------------------------------------------------
Ran 3 tests in 197.812s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

[exit 0]

~~~~
