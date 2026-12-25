# 02 堡垒训练改动记录

## 文件、规格与决定

| 工作树文件及行号 | 对应规格 | 实现与理由 |
|---|---|---|
| `tasks/hazard_nav/a11_route.py:35,70,331,335` | FO-P1，起点分段 | 堡垒登记三个区段。按正式路线各条直线段与外、内圆的首次向内交点计算累计弧长，用真实圆半径切段。共用顶点处允许十亿分之一米浮点误差。沿用正式起点概率 60%，其余 40% 等概率选区。 |
| `tasks/hazard_nav/a11_hazard_nav.py:425,430,440` | FO-P1、FO-P2，route_draw_starts | 将本局选中的区域传给抽样函数。移动水域继续避开其原生移动障碍在零时刻的位置。 |
| `tasks/hazard_nav/a11_route.py:410,415,455` | FO-P2，净距和朝向 | 沿用边界、目标距离、船体到静态柱的 1.5 米净距、相对路线朝向 ±30° 和整船过门判定。新参数只在堡垒启用，要求整船通过的墙数等于所选区域编号。抽不到合法点沿用既有重试上限和正式起点回退，并计入 no_point。 |
| `tasks/_shared/conditions/tests/test_training_mixture_d1_d2.py:261` | R7，训练配额 | 增加完整块回归。用实际调度接口逐局核对 12 个块，每块的 14 个“扰动种类、档位”组合逐个计数。既有五类配额见 `tasks/_shared/conditions/training_mixture.py:132`。 |
| `CHANGES_02_fortress.md:1`、`CHANGES_02_fortress_test_output.txt:1` | 00 Delivery | 记录本轮决定、验收结果和每次运行的原始输出。 |

## 沿用共享轮次的决定

- R1、R2 和起点开关。两份名单已含堡垒（`tasks/hazard_nav/a11_route.py:60`、`tasks/_shared/ppo_vnext_a11.py:213`）。课程与中途起点互斥（后者第 490 行）。碰撞或越界扣 65，显式 60 按 R1 拒绝（后者第 234 行及 `scripts/ppo_vnext_a11.py:499`）。
- 奖励表和观测。沿用进度单价 22、双门各 5、走廊 0 和新到达曲线（`tasks/hazard_nav/a11_route.py:61,63,133,148`）。历史最高进度、门的一次性计分和终局结算使用原路径。沿用训练时钟及 44 维观测接口。
- 中途重置。沿用 `tasks/hazard_nav/a11_hazard_nav.py:449,453,477,506` 的时间系数、时钟偏移、缩短期限和已过门预标记，开局已获门分清零。
- R5。用工作树原始字节与 git HEAD 对比，三份指定资产均相同。本轮三个改动的 Python 文件采用 LF。未修改外部验收目录，未提交。

## 验收结果与停止点

堡垒验收 10 项通过 9 项。144 次起点抽样中有 57 次中途起步，外侧 15 次、走廊 27 次、内侧 15 次。船体分区、净距、时钟、已过门预标记、奖励手算和碰撞终局均通过。200 步 CPU 运行通过，观测宽度 44，该次运行结束 0 局。六个旧任务的考试指纹全部匹配。

唯一的堡垒验收失败在 `test_accept_fortress.py:161`。它通过 `_accept_common.py:108` 统计 64 个环境的前 240 局后要求 D1 和 D2 总数相等。每个环境有 17 个完整的 14 局块，另加 2 局。完整块部分两档各为 5440 局，余下 128 局中平静 36、D1 49、D2 43，因此总数为平静 4388、D1 5489、D2 5483。动态、突然出现两类均为零。R7 规定的是完整块的配额；五类扰动回归逐块核对通过。按停止规则保留这条失败，未调整随机顺序、种子或外部测试。审核时可用验收助手已有的 `block_counts` 按完整块核对。

## CPU 测试清单

设置 USVB_TREE 为本工作树，清空 CUDA_VISIBLE_DEVICES，每个文件均用 python -B 执行。

| 文件 | 用例数 | 退出码 |
|---|---:|---:|
| test_training_mixture_d1_d2.py | 28 | 0 |
| test_accept_old_exam_fingerprints.py | 1 | 0 |
| test_accept_fortress.py | 10 | 1 |
| test_a11_harbour_route.py | 9 | 0 |
| test_a11_route.py | 8 | 0 |
| test_a11_route_max.py | 8 | 0 |
| test_a11_curriculum_t17.py | 19 | 0 |
| test_a11_obs_frames.py | 16 | 0 |
| test_a11_vnext_stage3_wiring.py | 24 | 0 |
| test_train_mbv2_d0_movers.py | 7 | 0 |
| test_a11_route_more.py | 11 | 0 |

## 每次运行的原始输出

~~~~text

$ python -B tasks/_shared/conditions/tests/test_training_mixture_d1_d2.py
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
test_fortress_five_family_blocks (__main__.Sampler.test_fortress_five_family_blocks) ... ok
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
Ran 28 tests in 21.443s

OK

[exit 0]

$ python -B <LOCAL>/D_Consolidated_20260929/claude code/codex_tasks/20261106_g77_ppo_step1/work/reward_audit_20261112/PPO_DESIGN_20261210/20_新题需求/acceptance/test_accept_old_exam_fingerprints.py
test_six_old_tasks (__main__.OldExamFingerprints.test_six_old_tasks) ... ok

----------------------------------------------------------------------
Ran 1 test in 72.462s

OK

  docking ('c7a9b212d79e64d2f423b49c05a9b1b966cea10955d355928a197dc8bdb406e7', 600, 15, 46)

  path_following ('c25baefb2b259b8bd0eedd91a9d7845bf0c59ae5e49767423bffb73f43dbc14d', 600, 15, 45)

  iceberg ('fba18590c5a1b1b020e5d622f08e98e8a4f2439d429d5672d5d3f7942f2aeefd', 600, 5, 44)

  ring ('710409a8539165aa69d9507d2ac9d59ec6d0cb309ac7f8c807d889ccba72828e', 600, 2, 44)

  forced_crossing ('188383eb391b3a5378f77424c5c294bfe257fa56ed8ed01cb56e4788d33fe7c3', 600, 2, 44)

  reach ('20faa0572b64a175c4e91ede4b1c828d695bef4047533d4b3258df722acd594c', 600, 1, 44)

[exit 0]

$ python -B <LOCAL>/D_Consolidated_20260929/claude code/codex_tasks/20261106_g77_ppo_step1/work/reward_audit_20261112/PPO_DESIGN_20261210/20_新题需求/acceptance/test_accept_fortress.py
test_C1_default_and_refusal (__main__.Crash.test_C1_default_and_refusal) ... ok
test_C1_episode (__main__.Crash.test_C1_episode) ... ok
test_no_dynamic_no_appearing (__main__.Mix.test_no_dynamic_no_appearing) ... FAIL
test_A1_new_family_smoothed (__main__.Reward.test_A1_new_family_smoothed) ... ok
test_G1_gates_single_ticks (__main__.Reward.test_G1_gates_single_ticks) ... ok
test_P1_progress_single_ticks (__main__.Reward.test_P1_progress_single_ticks) ... ok
test_200_ticks (__main__.Rollout.test_200_ticks) ... ok
test_S1_preflight (__main__.Starts.test_S1_preflight) ... ok
test_S1_reset_gates_and_clock (__main__.Starts.test_S1_reset_gates_and_clock)
After a real reset: a passed gate is pre-marked (never paid), the clock offset = fraction behind x T_direct x ... ok
test_S1_thirds_clearance_heading (__main__.Starts.test_S1_thirds_clearance_heading)
Many draws (route_draw_starts over 6 episode ordinals x 24 rows): about 40 % mid-route; each of the three ... ok

======================================================================
FAIL: test_no_dynamic_no_appearing (__main__.Mix.test_no_dynamic_no_appearing)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_fortress.py", line 161, in test_no_dynamic_no_appearing
    self.assertEqual(lvl[1], lvl[2])
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^
AssertionError: 5489 != 5483

----------------------------------------------------------------------
Ran 10 tests in 128.404s

FAILED (failures=1)
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  fortress d1_d2 schedule: families {'calm': 4388, 'current': 2193, 'wind': 2196, 'perception': 2192, 'waves': 2194, 'actuator': 2197}, levels {0: 4388, 1: 5489, 2: 5483}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  fortress rollout: {'ticks': 200, 'episode_ends': 0, 'obs_dim': 44}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  fortress starts: 57 of 144 mid-route, regions {'outside': 15, 'corridor': 27, 'inside': 15}

[exit 1]

$ python -B tasks/harbor_mission/test_a11_harbour_route.py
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
Ran 9 tests in 198.658s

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

$ python -B tasks/hazard_nav/test_a11_route.py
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
Ran 8 tests in 166.219s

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

$ python -B tasks/hazard_nav/test_a11_route_max.py
test_collect_then_crash_late (__main__.Behaviour.test_collect_then_crash_late)
Close to the goal with the whole progress and the gate, then out of bounds (code 4): dangerous -60, progress ... ok
test_doubling_back (__main__.Behaviour.test_doubling_back)
Forward to 1 m before the goal circle, back to 30 % of that, forward again: max pays the peak once and the ... ok
test_doubling_back_on_vs_max (__main__.Behaviour.test_doubling_back_on_vs_max)
The same out-and-back to the start: on (12-09) ends at progress 0 / gate 0; max keeps the peak and the gate ... ok
test_ring_edge_in_and_out (__main__.Behaviour.test_ring_edge_in_and_out)
Back and forth across the ring gate (+-2 m along the route): max pays + 10 once and keeps it; on keeps paying ... ok
test_seal_mask_keeps_the_gates_open (__main__.Sealed.test_seal_mask_keeps_the_gates_open)
The seal never covers a gate opening, and never a cell that has a geodesic value (it only closes what the ... ok
test_sealed_fortress_and_ring (__main__.Sealed.test_sealed_fortress_and_ring) ... ok
test_crash_and_arrival_on_one_tick (__main__.Tables.test_crash_and_arrival_on_one_tick)
The tier rule checks danger before success (ppo_vnext_a11.terminal_tier): a crash on the arrival tick is a ... ok
test_preflight (__main__.Tables.test_preflight) ... ok

----------------------------------------------------------------------
Ran 8 tests in 128.798s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  iceberg collect then crash: fed [-32.69790408224799, -32.754016641527414]
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  ring collect then crash: fed [-30.530968840932474, -30.52200093609281]
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  forced_crossing collect then crash: fed [-31.07366536790505, -31.03086105803959]
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  iceberg doubling back (max): end progress [27.87103205993181, 27.791836026903116] (price 30.0), gate [0.0, 0.0], min step 0.00e+00
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  ring doubling back (max): end progress [20.055449055607536, 20.017790878282646] (price 22.0), gate [10.0, 10.0], min step 0.00e+00
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  forced_crossing doubling back (max): end progress [19.509715983892946, 19.500114809179923] (price 22.0), gate [10.0, 10.0], min step 0.00e+00
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  ring there and back: on (tensor([0., 0.], dtype=torch.float64), tensor([0., 0.], dtype=torch.float64)) | max (tensor([20.0454, 20.0177], dtype=torch.float64), tensor([10., 10.], dtype=torch.float64))
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  ring edge max: gate sum [10.0, 10.0], gate payments [1.0, 1.0]
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  ring edge on: gate sum [10.0, 10.0], gate payments [7.0, 7.0]

  fortress sealed, reach 0.397: 294 gaps, 38648 samples, below the through-the-gates bound 0, jumps 0, smallest R - bound 1.651 m

  fortress sealed, reach 0.250: 294 gaps, 40819 samples, below the through-the-gates bound 0, jumps 0, smallest R - bound 1.651 m

  ring sealed, reach 0.397: 84 gaps, 10357 samples, below the through-the-gates bound 0, jumps 0, smallest R - bound 1.332 m

  ring sealed, reach 0.250: 84 gaps, 11645 samples, below the through-the-gates bound 0, jumps 0, smallest R - bound 1.350 m
  fortress UNSEALED, reach 0.25: 294 gaps, 44077 samples, below bound 14741, jumps 5955, smallest R - bound -49.424

[exit 0]

$ python -B tasks/hazard_nav/test_a11_curriculum_t17.py
test_curriculum_off_bit_identical (__main__.EnvWiring.test_curriculum_off_bit_identical) ... ok
test_phi_zero_at_curriculum_start_and_yaw (__main__.EnvWiring.test_phi_zero_at_curriculum_start_and_yaw)
Stage 0 (the easy kind for 80 % of draws): a row that starts at a curriculum point and stays still earns ... ok
test_ring_prelatch (__main__.EnvWiring.test_ring_prelatch)
Reward version 3 (the ring's milestone; version 5 = 3 + hold pays it the same way). The ring's curriculum ... ok
test_non_finite_is_null (__main__.HazardEpisodeLedger.test_non_finite_is_null) ... ok
test_rows_match_the_episodes (__main__.HazardEpisodeLedger.test_rows_match_the_episodes) ... ok
test_book (__main__.PureRules.test_book) ... ok
test_polyline_point (__main__.PureRules.test_polyline_point) ... ok
test_shares (__main__.PureRules.test_shares) ... ok
test_fallback_to_formal_is_full (__main__.Resets.test_fallback_to_formal_is_full) ... <LOCAL>/Python313\Lib\tempfile.py:941: ResourceWarning: Implicitly cleaning up <TemporaryDirectory '<LOCAL>/AppData\\Local\\Temp\\a11-test-hjc5qov0'>
  _warnings.warn(warn_message, ResourceWarning)
ok
test_iceberg_easy_past_the_last_berg (__main__.Resets.test_iceberg_easy_past_the_last_berg)
D20261202-03: the iceberg easy start is past the last berg (no berg between it and the goal: the straight ... ok
test_resets_training_and_validation (__main__.Resets.test_resets_training_and_validation) ... ok
test_three_tasks (__main__.StartGeometry.test_three_tasks) ... ok
test_early_stop (__main__.Supplement3.test_early_stop)
Pass threshold shrunk to 1 of 4 (module constants, test only): row 0 drives to the goal and succeeds within ... [WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  curriculum starts: rows [0, 1, 2, 3, 4], p0 [0.745, 0.74, 0.747, 0.745, 0.745], progress after 30 still ticks [-3.667796660167256e-08, -9.482357071455276e-07, 3.506707388227791e-06, -1.340380639636154e-06, -2.1793332866693062e-06]
  book: {"stage": 0, "starts_by_kind": {"easy": 5, "middle": 0, "full": 1}, "start_fallbacks_by_kind": {"easy": 0, "middle": 0, "full": 0}}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  hazard episode ledger: 2 rows, first [[None, 'on_time', 0.0, 59.454436, 57.147385, 571], [None, 'safe_failure', 0.0, -9.5375, -8.916543, 1089]]
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  iceberg easy starts checked past the last berg: 11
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

  start geometry (task, row, kind, x, y, heading deg, route fraction still to go, gate fraction walked, |xy|, gate |xy|):
    ('forced_crossing', 0, 'easy', 20.25, -0.474, 4.0, 0.25, 0.457, 20.255, 12.361)
    ('forced_crossing', 0, 'middle', 9.331, -0.81, -5.0, 0.654, 0.457, 9.366, 12.361)
    ('forced_crossing', 1, 'easy', 1.63, 20.331, 103.7, 0.25, 0.568, 20.396, 15.574)
    ('forced_crossing', 1, 'middle', 2.143, 12.418, 80.2, 0.541, 0.568, 12.602, 15.574)
    ('forced_crossing', 2, 'easy', -20.252, 0.218, -178.2, 0.25, 0.574, 20.253, 15.496)
    ('forced_crossing', 2, 'middle', -12.492, 0.281, 178.7, 0.537, 0.574, 12.495, 15.496)
    ('forced_crossing', 3, 'easy', -20.255, -0.746, 173.7, 0.25, 0.484, 20.268, 13.12)
    ('forced_crossing', 3, 'middle', -10.06, -1.206, -173.2, 0.627, 0.484, 10.132, 13.12)
    ('forced_crossing', 4, 'easy', -20.247, 0.989, -171.7, 0.25, 0.453, 20.271, 12.338)
    ('forced_crossing', 4, 'middle', -9.212, 1.705, 169.5, 0.657, 0.453, 9.368, 12.338)
    ('forced_crossing', 5, 'easy', 1.416, -20.213, -101.8, 0.25, 0.417, 20.262, 11.46)
    ('forced_crossing', 5, 'middle', 2.629, -8.136, -72.1, 0.692, 0.417, 8.55, 11.46)
    ('ring', 0, 'easy', -1.682, -8.598, -101.1, 0.736, 0.3, 8.761, 9.962)
    ('ring', 0, 'middle', -0.956, -4.888, -101.1, 0.85, 0.3, 4.981, 9.962)
    ('ring', 1, 'easy', 2.039, -8.527, -76.6, 0.738, 0.298, 8.767, 9.968)
    ('ring', 1, 'middle', 1.159, -4.847, -76.6, 0.851, 0.298, 4.984, 9.968)
    ('ring', 2, 'easy', 8.769, -0.381, -2.5, 0.743, 0.292, 8.777, 9.978)
    ('ring', 2, 'middle', 4.984, -0.217, -2.5, 0.854, 0.292, 4.989, 9.978)
    ('ring', 3, 'easy', -5.818, -6.569, -131.5, 0.733, 0.303, 8.775, 9.975)
    ('ring', 3, 'middle', -3.307, -3.734, -131.5, 0.848, 0.303, 4.988, 9.975)
    ('ring', 4, 'easy', -0.716, -8.738, -94.7, 0.715, 0.324, 8.768, 9.968)
    ('ring', 4, 'middle', -0.407, -4.968, -94.7, 0.838, 0.324, 4.984, 9.968)
    ('ring', 5, 'easy', -2.486, 8.415, 106.5, 0.744, 0.291, 8.775, 9.976)
    ('ring', 5, 'middle', -1.413, 4.783, 106.5, 0.854, 0.291, 4.988, 9.976)
    ('iceberg', 0, 'easy', -6.917, -26.122, -48.7, 0.25, None, 27.022, None)
    ('iceberg', 0, 'middle', -11.3, -16.962, -100.9, 0.5, None, 20.382, None)
    ('iceberg', 1, 'easy', -6.449, -26.311, -50.0, 0.25, None, 27.09, None)
    ('iceberg', 1, 'middle', -9.75, -17.258, -90.0, 0.5, None, 19.822, None)
    ('iceberg', 2, 'easy', -26.278, 7.613, -138.1, 0.25, None, 27.358, None)
    ('iceberg', 2, 'middle', -16.893, 12.402, -166.0, 0.5, None, 20.957, None)
    ('iceberg', 3, 'easy', -26.05, 7.273, -137.5, 0.25, None, 27.046, None)
    ('iceberg', 3, 'middle', -16.793, 12.114, -166.0, 0.5, None, 20.707, None)
    ('iceberg', 4, 'easy', 25.578, -5.484, 33.1, 0.25, None, 26.159, None)
    ('iceberg', 4, 'middle', 16.779, -9.898, -4.8, 0.5, None, 19.481, None)
    ('iceberg', 5, 'easy', 26.721, -8.046, 42.7, 0.25, None, 27.906, None)
    ('iceberg', 5, 'middle', 17.14, -12.716, 13.5, 0.5, None, 21.342, None)
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[A11-VALIDATION] {"index": 0, "timestep": 1, "stage": 0, "kind": "easy", "successes": 1, "episodes": 4, "passed": true, "streak": 1, "promoted": false, "wall_s": 1.164, "wall_with_resets_s": 1.288, "simulated_s": 2.0, "stopped_early": "passed", "undecided": 3, "over_time_limit": 0, "wall_total_s": 1.288, "wall_share": 0.9016, "validation_over_training": 9.1604, "errors": 0}
ok
test_screen_skips_without_training_successes (__main__.Supplement3.test_screen_skips_without_training_successes) ... 
  early stop: {"successes": 1, "stopped_early": "passed", "undecided": 3, "tiers": {"on_time": 1, "undecided": 3}, "simulated_s": 2.0}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[A11-VALIDATION] screened out {"timestep": 1, "stage": 0, "kind": "easy", "training_episodes": 0, "training_successes": 0, "screen_min": 16, "validate": false, "validated": false}
ok
test_three_tables_and_reasons (__main__.Tables.test_three_tables_and_reasons) ... <LOCAL>/Python313\Lib\tempfile.py:941: ResourceWarning: Implicitly cleaning up <TemporaryDirectory '<LOCAL>/AppData\\Local\\Temp\\a11-test-jsfr57r4'>
  _warnings.warn(warn_message, ResourceWarning)
ok
test_monitor_triggers_the_pause (__main__.ValidationPause.test_monitor_triggers_the_pause) ... 
  tables: curriculum / curriculum_promote_on in CARRIES['hazard_nav'], the trainer CLI and the evaluation's training-only list; 8 refusals with their reasons
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[A11-VALIDATION] {"index": 0, "timestep": 3, "stage": 0, "kind": "easy", "successes": 0, "episodes": 2, "passed": false, "streak": 0, "promoted": false, "wall_s": 11.372, "wall_with_resets_s": 12.578, "simulated_s": 17.5, "stopped_early": null, "undecided": 0, "over_time_limit": 2, "wall_total_s": 12.578, "wall_share": 0.9063, "validation_over_training": 9.669, "errors": 0}
[A11-VALIDATION] {"index": 1, "timestep": 6, "stage": 0, "kind": "easy", "successes": 0, "episodes": 2, "passed": false, "streak": 0, "promoted": false, "wall_s": 14.36, "wall_with_resets_s": 15.425, "simulated_s": 22.7, "stopped_early": null, "undecided": 0, "over_time_limit": 2, "wall_total_s": 28.003, "wall_share": 0.9497, "validation_over_training": 18.8635, "errors": 0}
ok
test_pause_cut_and_books (__main__.ValidationPause.test_pause_cut_and_books) ... [WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[A11-VALIDATION] {"index": 0, "timestep": 2, "stage": 0, "kind": "easy", "successes": 0, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 3.484, "wall_with_resets_s": 3.628, "simulated_s": 5.4, "stopped_early": null, "undecided": 0, "over_time_limit": 4, "wall_total_s": 3.628, "wall_share": 0.9368, "validation_over_training": 14.8114, "errors": 0}
ok
test_referee_tier_vs_promotion_success (__main__.ValidationRecordTiers.test_referee_tier_vs_promotion_success)
T-17 GPT review: 'tiers' / on_time are the referee's; a success past the validation time limit keeps its ... ok
test_reserve_of_selection_used_by_nothing_else (__main__.ValidationSeedGuard.test_reserve_of_selection_used_by_nothing_else)
大脑 2026-12-01: VALIDATION_SEED is a reserve of the registry's selection namespace and equals no seed ... ok

----------------------------------------------------------------------
Ran 19 tests in 141.301s

OK

  validation pause: record {"stage": 0, "kind": "easy", "episodes": 4, "successes": 0, "tiers": {"over_time_limit": 4}, "passed": false, "seed": 11003}

  validation seed 11003: the registry's only entry with it is {'id': 'selection-03', 'seed': 11003, 'role': 'reserve'} (role reserve)

[exit 0]

$ python -B tasks/hazard_nav/test_a11_obs_frames.py
test_head_on_pillar_with_ego_motion (__main__.FormulaAndBuffer.test_head_on_pillar_with_ego_motion)
Boat 1.5 m/s along +x, pillar (r 1) dead ahead moving away at 1.0 m/s: on the bow ray the current range ... ok
test_interp_rules (__main__.FormulaAndBuffer.test_interp_rules)
mode 'interp' (default): segments between hit points of source-adjacent rays; no bridge across a no-hit ray ... ok
test_interval_ticks (__main__.FormulaAndBuffer.test_interval_ticks) ... ok
test_lateral_pillar_boat_still (__main__.FormulaAndBuffer.test_lateral_pillar_boat_still)
Boat still (yaw 0.3), pillar (r 1.5) 5 m ahead moving sideways at 1.0 m/s: the circle fitted to the hit ... ok
test_offsets_per_vessel (__main__.FormulaAndBuffer.test_offsets_per_vessel)
2026-11-27 (GPT item 2 adopted): the env frames are t, t - K1, t - K2 with per-vessel constants. ... ok
test_pure_rotation_static_scene (__main__.FormulaAndBuffer.test_pure_rotation_static_scene)
Boat at the origin turning in place among 5 static pillars. (a) 10 deg per K ticks (a whole ray per ... ok
test_rebin_rules (__main__.FormulaAndBuffer.test_rebin_rules)
mode 'nearest' (800ceea, kept for comparison). Same pose: identity. Two points into one ray: the nearer. ... ok
test_static_pillar_ego_motion_alignment (__main__.FormulaAndBuffer.test_static_pillar_ego_motion_alignment)
Boat 1.5 m/s along +x, static pillar (r 1.5) 6 m ahead and 2 m left: after the alignment the fitted centre ... ok
test_eval_io (__main__.RealEnv.test_eval_io) ... ok
test_static_rotation_and_episode_ends_in_the_env (__main__.RealEnv.test_static_rotation_and_episode_ends_in_the_env)
Spin in place (the CPU-stub moving basin keeps its pillars where they are: checked) over several short ... ok
test_trainer_pipeline_114_inputs (__main__.RealEnv.test_trainer_pipeline_114_inputs) ... ok
test_width_prefix_and_first_frame (__main__.RealEnv.test_width_prefix_and_first_frame) ... ok
test_env_refuses_on_another_task (__main__.SwitchTable.test_env_refuses_on_another_task) ... ok
test_every_other_task_refuses_obs_frames_3 (__main__.SwitchTable.test_every_other_task_refuses_obs_frames_3) ... ok
test_preflight (__main__.SwitchTable.test_preflight) ... ok
test_table_cli_and_defaults (__main__.SwitchTable.test_table_cli_and_defaults) ... ok

----------------------------------------------------------------------
Ran 16 tests in 259.373s

OK

  interval: BlueBoat t_stop 0.808 s -> 0.25 t_stop = 0.2020 s -> 12 ticks (0.2000 s); WAM-V 1.930 s -> 0.4824 s -> 29 ticks (0.4833 s)

  lateral pillar, frame t-1K: recovered [-0.0591  0.1911] m, true [-0.0591  0.1911] m

  lateral pillar, frame t-2K: recovered [-0.1182  0.3821] m, true [-0.1182  0.3821] m

  pure rotation 0.7 rad/s, interp_fill: hit status agrees on 14581 / 15624 rays (93.3 %); range |diff| median 0.0727 m, 95 % 0.4903 m, worst 6.805 m

  whole-ray rotation, interp: 2 of 12 hit rays have no supporting partner (-> max range)

  pure rotation 0.7 rad/s, interp     : hit status agrees on 13447 / 15624 rays (86.1 %); range |diff| median 0.0541 m, 95 % 0.2549 m, worst 0.472 m

  pure rotation 0.7 rad/s, nearest    : hit status agrees on 14581 / 15624 rays (93.3 %); range |diff| median 0.1197 m, 95 % 0.6266 m, worst 6.805 m

  static pillar (9, 2) r 1.5, ego 1.5 m/s, t = 1.2 s, interp_fill frame t-1K: fitted-centre shift 0.083 m from 2 points (raw 0.300 m = ego)

  static pillar (9, 2) r 1.5, ego 1.5 m/s, t = 1.2 s, interp_fill frame t-2K: fitted-centre shift 0.159 m from 2 points (raw 0.600 m = ego)
  ... interp_fill over the run t = 0.4 .. 6 s: hit status agrees 98.6 % (23930 / 24264 rays), |range diff| on rays both hit: median 0.0218 m, 95 % 0.1613 m, worst 0.571 m

  static pillar (9, 2) r 1.5, ego 1.5 m/s, t = 1.2 s, interp      frame t-1K: fitted-centre shift nan m from 1 points (raw 0.300 m = ego)

  static pillar (9, 2) r 1.5, ego 1.5 m/s, t = 1.2 s, interp      frame t-2K: fitted-centre shift nan m from 1 points (raw 0.600 m = ego)
  ... interp      over the run t = 0.4 .. 6 s: hit status agrees 96.5 % (23409 / 24264 rays), |range diff| on rays both hit: median 0.0126 m, 95 % 0.0884 m, worst 0.358 m

  static pillar (9, 2) r 1.5, ego 1.5 m/s, t = 1.2 s, nearest     frame t-1K: fitted-centre shift 0.097 m from 2 points (raw 0.300 m = ego)

  static pillar (9, 2) r 1.5, ego 1.5 m/s, t = 1.2 s, nearest     frame t-2K: fitted-centre shift 0.203 m from 2 points (raw 0.600 m = ego)
  ... nearest     over the run t = 0.4 .. 6 s: hit status agrees 96.9 % (23506 / 24264 rays), |range diff| on rays both hit: median 0.0401 m, 95 % 0.2563 m, worst 0.772 m
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  env spin, interp_fill 4 episode ends: fills 6, stale 0; hit status agrees 40406 / 42192 (95.8 %); |diff| median 0.2443 m, 95% 6.1325 m, worst 23.482 m
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  env spin, interp  4 episode ends: fills 6, stale 0; hit status agrees 31750 / 42192 (75.3 %); |diff| median 0.1982 m, 95% 0.7946 m, worst 4.113 m
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  env spin, nearest 4 episode ends: fills 6, stale 0; hit status agrees 40406 / 42192 (95.8 %); |diff| median 0.2403 m, 95% 6.1325 m, worst 23.482 m
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  first observation, same pose: 68 hit rays, 16 without a supporting neighbour (kept by the fill)
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  refusal text (reach): obs_frames=3 is wired for the moving-obstacle task (moving_basin) only (spec 8, owner 2026-11-25: the one-frame vs three-frame comparison runs on the moving basin first); refused on 'reach'

[exit 0]

$ python -B tasks/hazard_nav/test_a11_vnext_stage3_wiring.py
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
Ran 24 tests in 121.778s

OK


[exit 0]

$ python -B tasks/hazard_nav/test_train_mbv2_d0_movers.py
test_eval_bridge_is_off (__main__.EvalPathUnchanged.test_eval_bridge_is_off) ... ok
test_eval_run_is_byte_identical_to_3fc027c (__main__.EvalPathUnchanged.test_eval_run_is_byte_identical_to_3fc027c) ... ok
test_d0_movers_only_on_the_basin (__main__.SweptContact.test_d0_movers_only_on_the_basin) ... ok
test_frozen_row_unchanged (__main__.SweptContact.test_frozen_row_unchanged) ... ok
test_moving_row_sweeps_with_the_movers_speed_bound (__main__.SweptContact.test_moving_row_sweeps_with_the_movers_speed_bound) ... ok
test_calm_arm (__main__.TrainingRows.test_calm_arm) ... ok
test_mixture_arm (__main__.TrainingRows.test_mixture_arm) ... ok

----------------------------------------------------------------------
Ran 7 tests in 372.983s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

[exit 0]

$ python -B tasks/hazard_nav/test_a11_route_more.py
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
Ran 11 tests in 805.176s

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
~~~~
