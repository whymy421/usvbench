# 04 避障循迹训练改动

`path_hazard` 的路线奖励使用 `--a11-rw-route max`，配合 `--a11-rw-progress-clawback off`。验收覆盖绕障进度的新高、连续及同拍过门、成功到达计分、碰撞配置、训练扰动和 200 步 CPU 环境。六项旧考试指纹均匹配。

## 逐文件改动与决定

| 工作树文件与行号 | 需求 | 改动与原因 |
|---|---|---|
| `tasks/hazard_nav/a11_route.py:58–65,94` | PH-P1、PH-P3，P1、G1、A1 | 将避障循迹列入路线奖励及仅支持 max 的任务。登记绕障进度满额 20 分、四道门每道 3 分，到达采用新曲线。沿用正式起点和零停留时间。 |
| `tasks/_shared/ppo_vnext_a11.py:211–212,285` | PH-P1 | 同步训练预检名单，在避障循迹的训练实现上登记 rw_route。已有组合检查要求 tiers5、新进度和关闭追扣。默认配置仍走原奖励。 |
| `tasks/path_hazard/a11_path_hazard.py:214–219,230–235` | PH-P1、PH-P2、A1 | 只在 max 打开时载入路线规则并建立每局的四个布尔标记和 v2 时间线。通过 reset_rows 已有的 reset_geometry 回调清除指定环境行的标记，按新局裁判时间参数计算 v2 线。此时裁判仍保存上局过门时间，因此仅在发奖时读取过门记录。 |
| `tasks/path_hazard/a11_path_hazard.py:255–265,304` | P1、G1、PH-P2 | 用已有 detour_progress 的绕障路线比例计算 20p，共享引擎只发超过历史最高值的增量。逐行比较裁判的有限过门时间与已付款标记，同拍新过几道门就计几次 3 分。沿用 old_progress 扣除底层原本发放的距离奖励和 25 分过门奖励。 |
| `tasks/_shared/a11_family.py:305–313,535–536` | PH-P2、G1，共享规则 3 | 将 gate_sum 累加放到公开的 route_gate_pay 内。直接调用和训练逐步发奖都从这里入账一次，stage3_delta 把同一金额加进本拍奖励。各任务的 route_gate_delta 只负责消费新事件和返回金额。 |
| `tasks/harbor_mission/a11_harbour.py:253`、`tasks/station_keeping/a11_station_keeping.py:195` | G1，共享规则 3 | 现有两个子类跟随上述公共入口更名其计算方法。港口过门和定点停留的原计算式、标记及逐步付款顺序均沿用。 |
| `tasks/path_hazard/a11_path_hazard.py:267–280` | PH-P3、A1、C1、S-P3 | 成功按正式裁判路线的直达、标准、v2 和极限时间走共享 arrival_for。沿用港口路线模式的安全失败分 −15 和本任务的危险分 −60。结算记录补充到达家族、直达时间、v2 线、过门总额。成功用时、标准及极限时间由父类记录。 |
| `tasks/hazard_nav/test_a11_route.py:50`、`tasks/hazard_nav/test_a11_route_max.py:55–57` | PH-P1、共享表“现有测试”、R6 | 第一处原本实际传入的是 on，细化为检查仅允许 max 的拒绝原因。第二处通过真正的训练预检确认 max 获准。 |
| `tasks/hazard_nav/test_a11_route_more.py:295–296` | PH-P3、共享表“现有测试”、R6 | 将避障循迹加入七项新到达任务的完整集合。沿用两处配置表一致性断言。 |
| `CHANGES_04_path_hazard.md:1`、`CHANGES_04_path_hazard_test_output.txt:1` | 00 Delivery | 记录逐文件改动、决定、运行命令、退出状态及原始输出。 |

## 验证范围

- P1 的四拍增量为 1、0、0、1。G1 的六拍过门奖励为 0、3、0、3、6、0，成功轨迹结算 12 分。另用两行环境验证局部重置，两行累计分从 6、9 变为 0、9，再过门后为 3、12。
- A1 的三个手算点分别为 55、42、10。成功轨迹也按本局的实际时间线核对了到达分。R1/C1 的碰撞配置默认 60，显式 65 被拒绝。
- M1 沿用七种扰动的 20 局块。验收采样共 15360 局，平静 4608、D1 和 D2 各 5376，动态障碍与突然出现的障碍各占 1536 局。沿用 46 个基础观测和两个时钟观测，训练环境 200 步均返回有限值。
- R5 所列船体资产和两份裁判数据表逐个核过工作树原始字节的 Git 对象哈希，均等于 HEAD。考试、裁判、验收目录和之前各轮记录均未编辑。无新增依赖，未提交。

## 扩展回归中的旧失败

| 测试 | 实际结果与对照 |
|---|---|
| `tasks/path_hazard/tests_journal/test_journal_env.py:226,302` | 默认环境测试有两项失败。D7 应发布的采样数期望 1、得到 0；分配档位期望 2、得到 0。使用同一数据、同一 CPU 环境，在独立进程内载入本轮前版本，两个断言逐项复现。对照通过内存导入替换本轮改过的生产模块，保留 00–03 轮的共享配置，没有覆盖文件。 |
| `tasks/docking/tests_journal/test_dock_pilot_20261201.py:22` | 四项在初始化导入时均缺少 gymnasium。03 轮记录了同一环境问题。 |
| `tasks/docking/tests_journal/test_dock_t20_20261202.py:172` | 任务表版本断言要求 v16，工作树是 v19。00、03 轮均有相同差异。 |
| `tasks/path_following/tests_journal/test_a11_circling_route_end.py` | 四个手工构造对象缺少 circle_record_L，03 轮已有同一异常和改动前对照记录。 |

依 R6 保留这些旧断言。04 的需求没有授权调整上述环境、版本号或绕圈规则。

## 最终结果与逐次原始输出

两次避障循迹验收各通过 8/8，两次旧考试指纹检查各匹配全部六项。第二次在将路线规则的导入限定到 max 开关后执行。三个经授权修改的仓库测试文件共通过 27/27。总共运行 34 份仓库测试文件，30 份通过，上表四份有旧失败。绕障距离连续性扫描按测试自身声明包含一项预期失败，整份测试正常退出。

下面依完成顺序收录 40 次运行，包括两轮外部验收、仓库测试、局部重置探针和改动前对照。每条命令与退出码之间是合并捕获的原始 stdout、stderr。均通过 CPU 和 `python -B` 运行，原始字节也单独保存在同名的 `_test_output.txt`。

~~~~text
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
Ran 28 tests in 29.855s

OK

[exit 0]

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_path_hazard.py
test_M1_both_families_30_35_35 (__main__.Mix.test_M1_both_families_30_35_35) ... ok
test_A1_new_family (__main__.Reward.test_A1_new_family) ... ok
test_A1_settled_episode_uses_the_new_family (__main__.Reward.test_A1_settled_episode_uses_the_new_family)
A scripted episode along the referee's route (the family test's own witness plan) succeeds; its arrival is ... ok
test_G1_gates_from_the_oracle (__main__.Reward.test_G1_gates_from_the_oracle) ... ok
test_P1_progress_single_ticks (__main__.Reward.test_P1_progress_single_ticks) ... ok
test_200_ticks (__main__.Rollout.test_200_ticks) ... ok
test_C1_crash (__main__.Switches.test_C1_crash) ... ok
test_preflight (__main__.Switches.test_preflight) ... ok

----------------------------------------------------------------------
Ran 8 tests in 37.078s

OK

  path hazard d1_d2 schedule: families {'calm': 4608, 'perception': 1536, 'waves': 1536, 'current': 1536, 'appearing': 1536, 'dynamic': 1536, 'wind': 1536, 'actuator': 1536}, levels {0: 4608, 1: 5376, 2: 5376}

  path hazard rollout: {'ticks': 200, 'episode_ends': 0, 'obs_dim': 48}

[exit 0]

$ python -B tasks\docking\test_a11_obstacle_hint_docking.py
test_per_tick (__main__.ChargeEqualsReference.test_per_tick) ... ok
test_tiers_inside_spec_intervals_and_ordered (__main__.FiveTiersHint.test_tiers_inside_spec_intervals_and_ordered) ... ok

----------------------------------------------------------------------
Ran 2 tests in 26.850s

OK

  docking hint1, scripted on-time docking: 666 ticks, min detected clearance 0.250 m (0.208 L), hint total 0.2555

  docking, BlueBoat, every reward switch on with rw_obstacle hint1 (10 Hz, 1/50, gamma vnext)
  trajectory             tier              code  PPO steps  return(raw) inside  terms(raw)
  on_time                on_time              1        109      55.813  True   prog -0.603 time 0.534 obst 0.255 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 1.000
  late                   late                 1        180      30.384  True   prog -0.874 time 1.163 obst 0.255 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.954
  stay                   safe_failure         3        221      -6.516  True   prog 0.000 time 2.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  astern 5 s             abnormal_timeout     3        218     -24.950  True   prog 0.000 time 2.000 obst 0.000 aste 0.014 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  spin                   abnormal_timeout     3        221     -25.589  True   prog 0.000 time 2.001 obst 0.000 aste 0.000 circ 0.716 offl 0.000 sk_w 0.000 dock 0.000
  out @30                dangerous            4          5     -59.935  True   prog 0.000 time 0.045 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  99% then out           dangerous            4         61     -60.215  True   prog -0.227 time 0.535 obst 0.055 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 1.000
  hint per episode (charged / encounters / peak h): [(0.255, 1, 0.341), (0.255, 1, 0.341), (0.0, 0, 0.0), (0.0, 0, 0.0), (0.0, 0, 0.0), (0.0, 0, 0.0), (0.055, 1, 0.073)]

[exit 0]

$ python -B tasks\docking\test_a11_obstacle_hint2_docking.py
test_per_tick (__main__.ChargeEqualsReference.test_per_tick) ... ok
test_tau_matches_reference_geometry (__main__.ChargeEqualsReference.test_tau_matches_reference_geometry)
The engine's per-disk tau = terms.hint2_geometry_ref on the hull-frame centre it used (to_body of the ... ok
test_tiers_inside_spec_intervals_and_ordered (__main__.FiveTiersHint2.test_tiers_inside_spec_intervals_and_ordered) ... ok

----------------------------------------------------------------------
Ran 3 tests in 34.988s

OK

  docking hint2, scripted on-time docking: 666 ticks, min detected clearance 0.250 m (0.208 L), hint total 0.6099 (hint1 on the same series 0.2555), ticks with h > 0: hint1-zone 307, time-zone-led 188

  docking, BlueBoat, every reward switch on with rw_obstacle hint2 (10 Hz, 1/50, gamma vnext)
  trajectory             tier              code  PPO steps  return(raw) inside  terms(raw)
  on_time                on_time              1        109      55.463  True   prog -0.603 time 0.534 obst 0.613 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 1.000
  late                   late                 1        180      30.186  True   prog -0.874 time 1.163 obst 0.463 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.954
  stay                   safe_failure         3        221      -6.516  True   prog 0.000 time 2.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  astern 5 s             abnormal_timeout     3        218     -24.950  True   prog 0.000 time 2.000 obst 0.000 aste 0.014 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  spin                   abnormal_timeout     3        221     -25.589  True   prog 0.000 time 2.001 obst 0.000 aste 0.000 circ 0.716 offl 0.000 sk_w 0.000 dock 0.000
  out @30                dangerous            4          5     -59.935  True   prog 0.000 time 0.045 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  99% then out           dangerous            4         61     -60.666  True   prog -0.227 time 0.535 obst 0.515 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 1.000
  hint2 per episode (charged / time-zone-led / encounters / peak h): [(0.613, 0.613, 1, 0.817), (0.463, 0.463, 1, 0.617), (0.0, 0.0, 0, 0.0), (0.0, 0.0, 0, 0.0), (0.0, 0.0, 0, 0.0), (0.0, 0.0, 0, 0.0), (0.515, 0.515, 1, 0.687)]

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
Ran 4 tests in 0.006s

FAILED (errors=4)

[exit 1]

$ python -B - (two-row gate reset probe)
Partial row reset passed. Gate totals before reset [6, 9], after reset [0, 9], after next gates [3, 12].

[exit 0]

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_old_exam_fingerprints.py
test_six_old_tasks (__main__.OldExamFingerprints.test_six_old_tasks) ... ok

----------------------------------------------------------------------
Ran 1 test in 87.100s

OK

  docking ('c7a9b212d79e64d2f423b49c05a9b1b966cea10955d355928a197dc8bdb406e7', 600, 15, 46)

  path_following ('c25baefb2b259b8bd0eedd91a9d7845bf0c59ae5e49767423bffb73f43dbc14d', 600, 15, 45)

  iceberg ('fba18590c5a1b1b020e5d622f08e98e8a4f2439d429d5672d5d3f7942f2aeefd', 600, 5, 44)

  ring ('710409a8539165aa69d9507d2ac9d59ec6d0cb309ac7f8c807d889ccba72828e', 600, 2, 44)

  forced_crossing ('188383eb391b3a5378f77424c5c294bfe257fa56ed8ed01cb56e4788d33fe7c3', 600, 2, 44)

  reach ('20faa0572b64a175c4e91ede4b1c828d695bef4047533d4b3258df722acd594c', 600, 1, 44)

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
Ran 6 tests in 125.282s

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
test_launcher_against_the_training_run (__main__.Evaluation.test_launcher_against_the_training_run) ... [a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-r1n8_df2\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-r1n8_df2\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 48 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 49; checkpoint value takes 48 observation numbers, the evaluation builds 49
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-r1n8_df2\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 49 observation numbers, the training run trained with 50 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 50 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 49; checkpoint value takes 50 observation numbers, the evaluation builds 49
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-r1n8_df2\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-r1n8_df2\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 51 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 51 observation numbers, the evaluation builds 49; checkpoint value takes 51 observation numbers, the evaluation builds 49
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-r1n8_df2\run: obs_dock_motion: the evaluation builds 'off', the training run 'on'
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
 "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-r1n8_df2\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-r1n8_df2\\stranger.pt (sha256 683e61c6e388b69c22bb9a84fc7375ee4d0a1a5a0b1ef7043b0a214cd038ab93) is not a checkpoint of the training record",
 "checkpoint of another width": "install: checkpoint policy takes 48 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 49; checkpoint value takes 48 observation numbers, the evaluation builds 49",
 "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-r1n8_df2\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-r1n8_df2\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-r1n8_df2\\run_running (no t",
 "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-r1n8_df2\\run_broken is missing or differs from the training record's log digest",
 "running run, checkpoint of another width": "install: checkpoint policy takes 51 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 51 observation numbers, the evaluation builds 49; checkpoint value takes 51 observation numbers, the evaluation builds 49",
 "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-r1n8_df2\\run: obs_dock_motion: the evaluation builds 'off', the training run 'on'",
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
Ran 25 tests in 75.950s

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
Ran 24 tests in 120.436s

OK

[exit 0]

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_path_hazard.py
test_M1_both_families_30_35_35 (__main__.Mix.test_M1_both_families_30_35_35) ... ok
test_A1_new_family (__main__.Reward.test_A1_new_family) ... ok
test_A1_settled_episode_uses_the_new_family (__main__.Reward.test_A1_settled_episode_uses_the_new_family)
A scripted episode along the referee's route (the family test's own witness plan) succeeds; its arrival is ... ok
test_G1_gates_from_the_oracle (__main__.Reward.test_G1_gates_from_the_oracle) ... ok
test_P1_progress_single_ticks (__main__.Reward.test_P1_progress_single_ticks) ... ok
test_200_ticks (__main__.Rollout.test_200_ticks) ... ok
test_C1_crash (__main__.Switches.test_C1_crash) ... ok
test_preflight (__main__.Switches.test_preflight) ... ok

----------------------------------------------------------------------
Ran 8 tests in 33.501s

OK

  path hazard d1_d2 schedule: families {'calm': 4608, 'perception': 1536, 'waves': 1536, 'current': 1536, 'appearing': 1536, 'dynamic': 1536, 'wind': 1536, 'actuator': 1536}, levels {0: 4608, 1: 5376, 2: 5376}

  path hazard rollout: {'ticks': 200, 'episode_ends': 0, 'obs_dim': 48}

[exit 0]

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_old_exam_fingerprints.py
test_six_old_tasks (__main__.OldExamFingerprints.test_six_old_tasks) ... ok

----------------------------------------------------------------------
Ran 1 test in 85.627s

OK

  docking ('c7a9b212d79e64d2f423b49c05a9b1b966cea10955d355928a197dc8bdb406e7', 600, 15, 46)

  path_following ('c25baefb2b259b8bd0eedd91a9d7845bf0c59ae5e49767423bffb73f43dbc14d', 600, 15, 45)

  iceberg ('fba18590c5a1b1b020e5d622f08e98e8a4f2439d429d5672d5d3f7942f2aeefd', 600, 5, 44)

  ring ('710409a8539165aa69d9507d2ac9d59ec6d0cb309ac7f8c807d889ccba72828e', 600, 2, 44)

  forced_crossing ('188383eb391b3a5378f77424c5c294bfe257fa56ed8ed01cb56e4788d33fe7c3', 600, 2, 44)

  reach ('20faa0572b64a175c4e91ede4b1c828d695bef4047533d4b3258df722acd594c', 600, 1, 44)

[exit 0]

$ python -B tasks\harbor_mission\test_a11_harbour_astern_refund.py
test_on_vs_off (__main__.FamilyRefund.test_on_vs_off) ... ok

----------------------------------------------------------------------
Ran 1 test in 188.365s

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
[A11-VALIDATION] {"index": 0, "timestep": 2, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 6.932, "wall_with_resets_s": 7.026, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 7.026, "wall_share": 0.9678, "validation_over_training": 30.0524, "errors": 0}
[A11-VALIDATION] {"index": 1, "timestep": 4, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": true, "streak": 1, "promoted": false, "wall_s": 6.19, "wall_with_resets_s": 6.271, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 13.297, "wall_share": 0.9765, "validation_over_training": 41.6296, "errors": 0}
[A11-VALIDATION] {"index": 2, "timestep": 6, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": true, "streak": 2, "promoted": true, "wall_s": 4.922, "wall_with_resets_s": 4.98, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 18.277, "wall_share": 0.9791, "validation_over_training": 46.8017, "errors": 0}
[A11-VALIDATION] {"index": 3, "timestep": 8, "stage": 1, "kind": "easy_2s_outside_mouth", "successes": 4, "episodes": 4, "passed": true, "streak": 1, "promoted": false, "wall_s": 6.08, "wall_with_resets_s": 6.18, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 24.457, "wall_share": 0.9781, "validation_over_training": 44.7152, "errors": 0}
ok
test_pause_on_a_natural_end_balances_the_ledger (__main__.ValidationArena.test_pause_on_a_natural_end_balances_the_ledger)
T-20 review: a row that ends on the pause step was auto-reset into a new training episode before the pause; ... 
  docking validation records: [{'stage': 0, 'kind': 'inside_berth', 'episodes': 4, 'successes': 4, 'passed': False, 'streak': 0, 'promoted': False}, {'stage': 0, 'kind': 'inside_berth', 'episodes': 4, 'successes': 4, 'passed': True, 'streak': 1, 'promoted': False}, {'stage': 0, 'kind': 'inside_berth', 'episodes': 4, 'successes': 4, 'passed': True, 'streak': 2, 'promoted': True}, {'stage': 1, 'kind': 'easy_2s_outside_mouth', 'episodes': 4, 'successes': 4, 'passed': True, 'streak': 1, 'promoted': False}]
  gate wall per validation (CPU stub, s): [7.026, 6.271, 4.98, 6.18]
[DOCK-CURR] mode inside5 stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3, 'mid_5s_outside_mouth': 0}
[A11-VALIDATION] {"index": 0, "timestep": 80, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 7.264, "wall_with_resets_s": 7.368, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 7.368, "wall_share": 0.5115, "validation_over_training": 1.047, "errors": 0}
Exception ignored in: <finalize object at 0x213df32d4e0; dead>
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
PermissionError: [WinError 32] 另一个程序正在使用此文件，进程无法访问。: '<LOCAL>/AppData\\Local\\Temp\\a11p2-test-knqnl0pg\\progress.log'
ok
test_time_limit_full_route (__main__.ValidationArena.test_time_limit_full_route)
Supplement 2: limit = 1.5 x the FULL route's standard time at every stage (no remaining-route shrink); a ... 
  ledger after a pause on a natural end (4 of 4 rows; fixture resets before: 4): {'started': 16, 'finished': 4, 'cut': 4, 'cut_fresh': 4, 'in_flight': 4, 'balanced': False}
[DOCK-CURR] mode inside5 stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3, 'mid_5s_outside_mouth': 0}

  docking validation time limits (s): [22.09, 22.47, 22.28, 21.99] (standard [14.72, 14.98, 14.85, 14.66])
[A11-VALIDATION] {"index": 0, "timestep": 2, "stage": 0, "kind": "inside_berth", "successes": 0, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 0.251, "wall_with_resets_s": 0.354, "simulated_s": 0.2, "stopped_early": null, "undecided": 0, "over_time_limit": 4, "wall_total_s": 0.354, "wall_share": 0.5954, "validation_over_training": 1.4715, "errors": 0}
Exception ignored in: <finalize object at 0x213dfaed740; dead>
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
PermissionError: [WinError 32] 另一个程序正在使用此文件，进程无法访问。: '<LOCAL>/AppData\\Local\\Temp\\a11p2-test-68xss64t\\progress.log'
ok
test_training_never_promotes_under_validation (__main__.ValidationArena.test_training_never_promotes_under_validation) ... [DOCK-CURR] mode inside5 stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1, 'mid_5s_outside_mouth': 0}
ok
test_book_rule_is_dockings (__main__.ValidationRules.test_book_rule_is_dockings) ... ok
test_diag_start_refused_in_training (__main__.ValidationRules.test_diag_start_refused_in_training) ... ok
test_exactly_64_rows (__main__.ValidationRules.test_exactly_64_rows) ... ok
test_ledger_in_flight_without_state_n (__main__.ValidationRules.test_ledger_in_flight_without_state_n)
hazard_nav (T-17) keeps no state.n: the rows in flight come from the env's num_envs. ... ok
test_rule_texts_follow_the_run (__main__.ValidationRules.test_rule_texts_follow_the_run) ... <LOCAL>/Python313\Lib\ast.py:50: ResourceWarning: unclosed file <_io.TextIOWrapper name='<LOCAL>/AppData\\Local\\Temp\\a11p2-test-knqnl0pg\\progress.log' mode='a' encoding='ascii'>
  return compile(source, filename, mode, flags,
ResourceWarning: Enable tracemalloc to get the object allocation traceback
<LOCAL>/Python313\Lib\ast.py:50: ResourceWarning: unclosed file <_io.TextIOWrapper name='<LOCAL>/AppData\\Local\\Temp\\a11p2-test-68xss64t\\progress.log' mode='a' encoding='ascii'>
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
Ran 30 tests in 254.090s

FAILED (failures=1)

[exit 1]

$ python -B tasks/path_hazard/tests_journal/test_journal_env.py
test_both_journal_cfgs_construct_with_the_family_edits (__main__.JournalCfg.test_both_journal_cfgs_construct_with_the_family_edits) ... ok
test_every_suite_admits_on_both_journal_cfgs (__main__.JournalCfg.test_every_suite_admits_on_both_journal_cfgs) ... ok
test_all_suites_on_three_control_steps_stamp_and_pair (__main__.JournalEnv.test_all_suites_on_three_control_steps_stamp_and_pair) ... FAIL
test_com_reference_and_estimate_driven_observation (__main__.JournalEnv.test_com_reference_and_estimate_driven_observation) ... ok
test_gate_bonus_is_the_threading_passage_payment (__main__.JournalEnv.test_gate_bonus_is_the_threading_passage_payment) ... ok
test_isaac_call_order_and_inner_substep_order (__main__.JournalEnv.test_isaac_call_order_and_inner_substep_order) ... ok
test_legacy_sampler_is_unreachable_from_the_journal_branch (__main__.JournalEnv.test_legacy_sampler_is_unreachable_from_the_journal_branch) ... ok
test_reset_row_isolation (__main__.JournalEnv.test_reset_row_isolation) ... ok
test_storage_width_split_masks_and_d7_publication (__main__.JournalEnv.test_storage_width_split_masks_and_d7_publication) ... FAIL
test_termination_codes_are_published_by_the_contract (__main__.JournalEnv.test_termination_codes_are_published_by_the_contract) ... ok
test_zero_dose_identity (__main__.JournalEnv.test_zero_dose_identity) ... ok
test_legacy_cfgs_keep_their_asserts_and_defaults (__main__.LegacyIdentity.test_legacy_cfgs_keep_their_asserts_and_defaults) ... ok
test_legacy_env_never_enters_the_journal_branch (__main__.LegacyIdentity.test_legacy_env_never_enters_the_journal_branch) ... ok
test_legacy_hook_sources_are_byte_identical_to_fbase (__main__.LegacyIdentity.test_legacy_hook_sources_are_byte_identical_to_fbase) ... ok

======================================================================
FAIL: test_all_suites_on_three_control_steps_stamp_and_pair (__main__.JournalEnv.test_all_suites_on_three_control_steps_stamp_and_pair)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\path_hazard\tests_journal\test_journal_env.py", line 302, in test_all_suites_on_three_control_steps_stamp_and_pair
    self.assertEqual(payload["assignment"]["dose"], 2)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 2

======================================================================
FAIL: test_storage_width_split_masks_and_d7_publication (__main__.JournalEnv.test_storage_width_split_masks_and_d7_publication)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\path_hazard\tests_journal\test_journal_env.py", line 226, in test_storage_width_split_masks_and_d7_publication
    self.assertEqual(len(env._journal_d7_samples[i]), 1 if i in adm else 0)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 1

----------------------------------------------------------------------
Ran 14 tests in 37.560s

FAILED (failures=2)

[exit 1]

$ python -B tasks\hazard_nav\test_a11_astern_event.py
test_drift_with_the_current_is_not_charged (__main__.EnvWiring.test_drift_with_the_current_is_not_charged)
Bow against the current, carried backwards over ground (0.6 x the current) but ahead through the water: ... ok
test_hysteresis_and_gap_in_the_env (__main__.EnvWiring.test_hysteresis_and_gap_in_the_env) ... ok
test_hysteresis (__main__.Formula.test_hysteresis) ... ok
test_numbers (__main__.Formula.test_numbers) ... ok
test_tensor_equals_scalar_reference (__main__.Formula.test_tensor_equals_scalar_reference) ... ok
test_needs_tiers5_and_every_task_carries_it (__main__.Preflight.test_needs_tiers5_and_every_task_carries_it) ... ok
test_same_trajectory_returns (__main__.TenVersusSixty.test_same_trajectory_returns) ... ok
test_order (__main__.TierOrdering.test_order) ... ok

----------------------------------------------------------------------
Ran 8 tests in 65.296s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  current drift (0.6 x the D3 current, bow upstream) 5 s: event charge 0.000000; same ground motion in calm water: 23.8963
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  hysteresis: 2.9 s + 0.2 s ahead + 2.9 s -> 15 at t = 3.100 s, total 27.933 (tier rule's longest run 2.900 s); 2.9 s + 1.2 s + 2.9 s -> -0.000; 2.9 s alone -> -0.000
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  spec 17, 10 Hz vs 60 Hz returns (raw): ['39.6481', '-6.5529', '-24.7464'] vs ['39.6481', '-6.5529', '-24.7464']; event charges ['17.0933', '27.3929', '23.1016']
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  spec 17 tiers (reach BlueBoat, every new term + event, 10 Hz, gamma vnext, from the PPO feed):
  trajectory             tier              code  return(raw)  spec-4 interval  inside  event  joined run  tier-rule run
  on_time                on_time              1      57.699  [  37.0,   60.0]  True    0.000     0.000 s     0.000 s
  on_time+astern 3.5 s   on_time              1      39.634  [  37.0,   60.0]  True   17.006     3.483 s     3.483 s
  late                   late                 1      31.391  [  17.0,   35.0]  True    0.000     0.000 s     0.000 s
  late+astern 3.5 s      late                 1      14.636  [  17.0,   35.0]  False  16.802     3.483 s     3.483 s
  safe (stay)            safe_failure         3      -6.491  [ -16.0,   -4.0]  True    0.000     0.000 s     0.000 s
  safe (2.9+0.2+2.9)     safe_failure         3      -6.533  [ -16.0,   -4.0]  True   26.941     5.983 s     2.900 s
  abnormal (astern 5 s)  abnormal_timeout     3     -24.636  [ -36.0,  -20.0]  True   22.722     4.983 s     4.983 s
  dangerous (out@30)     dangerous            4     -59.910  [ -71.0,  -48.0]  True    0.000     0.000 s     0.000 s

[exit 0]

$ python -B tasks\harbor_mission\test_a11_harbour.py
test_failure_tiers_from_the_trainer_reward (__main__.FailureTiers.test_failure_tiers_from_the_trainer_reward) ... ok
test_clock_and_divisors (__main__.Observation.test_clock_and_divisors) ... ok
test_old_clearance_terms_out_new_term_in (__main__.Obstacle.test_old_clearance_terms_out_new_term_in)
rw_obstacle: diff = -(new charge) + (barrier + log proximity term), the old part recomputed here from the ... ok
test_carried_and_refused (__main__.Preflight.test_carried_and_refused) ... ok
test_same_trajectory_returns (__main__.TenVersusSixty.test_same_trajectory_returns) ... ok

----------------------------------------------------------------------
Ran 5 tests in 302.447s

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

$ python -B tasks/path_hazard/tests_journal/test_a11_eval_path_hazard.py
test_10hz_clock_divisors (__main__.EvalObservation.test_10hz_clock_divisors) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_hazard", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-_qyriplt\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_hazard", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-_qyriplt\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 47 observation numbers, the evaluation builds 48; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 48; checkpoint value takes 47 observation numbers, the evaluation builds 48
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_hazard", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-_qyriplt\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 48 observation numbers, the training run trained with 49 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 49 observation numbers, the evaluation builds 48; checkpoint state_preprocessor takes 49 observation numbers, the evaluation builds 48; checkpoint value takes 49 observation numbers, the evaluation builds 48
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_hazard", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-_qyriplt\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_hazard", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-_qyriplt\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 50 observation numbers, the evaluation builds 48; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 48; checkpoint value takes 50 observation numbers, the evaluation builds 48
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-_qyriplt\run: decision_hz: the evaluation builds 60, the training run 10; hold_ticks: the evaluation builds 1, the training run 6
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 5 tests in 133.154s

OK

  {"base": 46, "clock_row0": {"first": [0.999496, 0.999709], "last": [0.3954, 0.651192]}, "control_ticks": 1200, "decisions": 200, "episode_ends": 30, "hold": 6, "mid_hold_ends": 20, "obs_dim": 48, "sk_timer": null, "task": "journal:path_hazard"}

  {"base": 46, "clock_row0": {"first": [0.999496, 0.999709], "last": [0.899233, 0.941865]}, "control_ticks": 200, "decisions": 200, "episode_ends": 5, "hold": 1, "mid_hold_ends": null, "obs_dim": 48, "sk_timer": null, "task": "journal:path_hazard"}

  {
 "--a11-obs-clock off --a11-decision-hz 10 --a11-obs-speed-norm vessel_top --a11-obs-yawrate-norm vessel_rmax": "46 != 48",
 "--a11-obs-clock on --a11-decision-hz 10 --a11-obs-speed-norm vessel_top": "False is not true : decision 0",
 "--a11-obs-clock on --a11-decision-hz 10 --a11-obs-yawrate-norm vessel_rmax": "False is not true : decision 0",
 "--a11-obs-clock on --a11-decision-hz 60 --a11-obs-speed-norm vessel_top --a11-obs-yawrate-norm vessel_rmax": "False is not true : tick 1"
}

  {
 "accepted": {
  "checkpoint_input_widths": {
   "policy": 48,
   "state_preprocessor": 48,
   "value": 48
  },
  "obs_dim_source": "ppo_fix.json a11_vnext.block.obs_dim",
  "sidecar_io": {
   "active": true,
   "carrier": "path_hazard",
   "decision_hz": 10,
   "hold_ticks": 6,
   "obs_base": 46,
   "obs_clock": "on",
   "obs_dim": 48,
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
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-_qyriplt\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-_qyriplt\\stranger.pt (sha256 79afa61b2eef4a2c8c5efb8571ed04c43d72d464617ced28d9622c4395c1a90b) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 47 observation numbers, the evaluation builds 48; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 48; checkpoint value takes 47 observation numbers, the evaluation builds 48",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-_qyriplt\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-_qyriplt\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-_qyriplt\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-_qyriplt\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 50 observation numbers, the evaluation builds 48; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 48; checkpoint value takes 50 observation numbers, the evaluation builds 48",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-_qyriplt\\run: decision_hz: the evaluation builds 60, the training run 10; hold_ticks: the evaluation builds 1, the training run 6",
  "task differs from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-_qyriplt\\run: obs_dim: the evaluation builds 44, the training run 48; task: the evaluation runs 'journal:reach', the training run trained 'path_hazard'",
  "trained width the env does not give": "install: the evaluation built 48 observation numbers, the training run trained with 49 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 49 observation numbers, the evaluation builds 48; checkpoint state_preprocessor takes 49 observation numbers, the evaluation builds 48; checkpoint value takes"
 },
 "task": "journal:path_hazard",
 "trained_obs_dim": 48
}

  {"steps": 200, "task": "journal:path_hazard", "tensors_compared": 1001}

[exit 0]

$ python -B tasks/harbor_mission/test_a11_eval_harbour.py
test_10hz_clock_divisors (__main__.EvalObservation.test_10hz_clock_divisors) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-a9qviidk\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-a9qviidk\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 50 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 51; checkpoint value takes 50 observation numbers, the evaluation builds 51
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-a9qviidk\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 51 observation numbers, the training run trained with 52 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 52 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 52 observation numbers, the evaluation builds 51; checkpoint value takes 52 observation numbers, the evaluation builds 51
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-a9qviidk\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-a9qviidk\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 53 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 53 observation numbers, the evaluation builds 51; checkpoint value takes 53 observation numbers, the evaluation builds 51
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-a9qviidk\run: obs_yawrate_norm: the evaluation builds 'fixed', the training run 'vessel_rmax'
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 5 tests in 140.029s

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
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-a9qviidk\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-a9qviidk\\stranger.pt (sha256 a1ccd0e3f1350633e59f10ef70eacc29ee26d484da2b2e0c73d7a06fd4d1ecd2) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 50 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 51; checkpoint value takes 50 observation numbers, the evaluation builds 51",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-a9qviidk\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-a9qviidk\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-a9qviidk\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-a9qviidk\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 53 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 53 observation numbers, the evaluation builds 51; checkpoint value takes 53 observation numbers, the evaluation builds 51",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-a9qviidk\\run: obs_yawrate_norm: the evaluation builds 'fixed', the training run 'vessel_rmax'",
  "task differs from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-a9qviidk\\run: obs_dim: the evaluation builds 44, the training run 51; task: the evaluation runs 'journal:reach', the training run trained 'harbour_mission'",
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

$ python -B - tasks/path_hazard/tests_journal/test_journal_env.py JournalEnv.test_all_suites_on_three_control_steps_stamp_and_pair JournalEnv.test_storage_width_split_masks_and_d7_publication (pre-04 source comparison)
test_all_suites_on_three_control_steps_stamp_and_pair (__main__.JournalEnv.test_all_suites_on_three_control_steps_stamp_and_pair) ... FAIL
test_storage_width_split_masks_and_d7_publication (__main__.JournalEnv.test_storage_width_split_masks_and_d7_publication) ... FAIL

======================================================================
FAIL: test_all_suites_on_three_control_steps_stamp_and_pair (__main__.JournalEnv.test_all_suites_on_three_control_steps_stamp_and_pair)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\path_hazard\tests_journal\test_journal_env.py", line 302, in test_all_suites_on_three_control_steps_stamp_and_pair
    self.assertEqual(payload["assignment"]["dose"], 2)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 2

======================================================================
FAIL: test_storage_width_split_masks_and_d7_publication (__main__.JournalEnv.test_storage_width_split_masks_and_d7_publication)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\path_hazard\tests_journal\test_journal_env.py", line 226, in test_storage_width_split_masks_and_d7_publication
    self.assertEqual(len(env._journal_d7_samples[i]), 1 if i in adm else 0)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 1

----------------------------------------------------------------------
Ran 2 tests in 21.828s

FAILED (failures=2)

[exit 1]

$ python -B tasks\hazard_nav\test_a11_curriculum_t17.py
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
test_fallback_to_formal_is_full (__main__.Resets.test_fallback_to_formal_is_full) ... <LOCAL>/Python313\Lib\tempfile.py:941: ResourceWarning: Implicitly cleaning up <TemporaryDirectory '<LOCAL>/AppData\\Local\\Temp\\a11-test-tca5abet'>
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
[A11-VALIDATION] {"index": 0, "timestep": 1, "stage": 0, "kind": "easy", "successes": 1, "episodes": 4, "passed": true, "streak": 1, "promoted": false, "wall_s": 1.493, "wall_with_resets_s": 1.628, "simulated_s": 2.0, "stopped_early": "passed", "undecided": 3, "over_time_limit": 0, "wall_total_s": 1.628, "wall_share": 0.8868, "validation_over_training": 7.8302, "errors": 0}
ok
test_screen_skips_without_training_successes (__main__.Supplement3.test_screen_skips_without_training_successes) ... 
  early stop: {"successes": 1, "stopped_early": "passed", "undecided": 3, "tiers": {"on_time": 1, "undecided": 3}, "simulated_s": 2.0}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[A11-VALIDATION] screened out {"timestep": 1, "stage": 0, "kind": "easy", "training_episodes": 0, "training_successes": 0, "screen_min": 16, "validate": false, "validated": false}
ok
test_three_tables_and_reasons (__main__.Tables.test_three_tables_and_reasons) ... <LOCAL>/Python313\Lib\tempfile.py:941: ResourceWarning: Implicitly cleaning up <TemporaryDirectory '<LOCAL>/AppData\\Local\\Temp\\a11-test-7zzkaxz2'>
  _warnings.warn(warn_message, ResourceWarning)
ok
test_monitor_triggers_the_pause (__main__.ValidationPause.test_monitor_triggers_the_pause) ... 
  tables: curriculum / curriculum_promote_on in CARRIES['hazard_nav'], the trainer CLI and the evaluation's training-only list; 8 refusals with their reasons
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[A11-VALIDATION] {"index": 0, "timestep": 3, "stage": 0, "kind": "easy", "successes": 0, "episodes": 2, "passed": false, "streak": 0, "promoted": false, "wall_s": 11.345, "wall_with_resets_s": 12.542, "simulated_s": 17.5, "stopped_early": null, "undecided": 0, "over_time_limit": 2, "wall_total_s": 12.542, "wall_share": 0.9022, "validation_over_training": 9.2275, "errors": 0}
[A11-VALIDATION] {"index": 1, "timestep": 6, "stage": 0, "kind": "easy", "successes": 0, "episodes": 2, "passed": false, "streak": 0, "promoted": false, "wall_s": 11.904, "wall_with_resets_s": 12.853, "simulated_s": 22.7, "stopped_early": null, "undecided": 0, "over_time_limit": 2, "wall_total_s": 25.395, "wall_share": 0.9425, "validation_over_training": 16.3846, "errors": 0}
ok
test_pause_cut_and_books (__main__.ValidationPause.test_pause_cut_and_books) ... [WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[A11-VALIDATION] {"index": 0, "timestep": 2, "stage": 0, "kind": "easy", "successes": 0, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 2.851, "wall_with_resets_s": 2.995, "simulated_s": 5.4, "stopped_early": null, "undecided": 0, "over_time_limit": 4, "wall_total_s": 2.995, "wall_share": 0.9313, "validation_over_training": 13.5479, "errors": 0}
ok
test_referee_tier_vs_promotion_success (__main__.ValidationRecordTiers.test_referee_tier_vs_promotion_success)
T-17 GPT review: 'tiers' / on_time are the referee's; a success past the validation time limit keeps its ... ok
test_reserve_of_selection_used_by_nothing_else (__main__.ValidationSeedGuard.test_reserve_of_selection_used_by_nothing_else)
大脑 2026-12-01: VALIDATION_SEED is a reserve of the registry's selection namespace and equals no seed ... ok

----------------------------------------------------------------------
Ran 19 tests in 149.599s

OK

  validation pause: record {"stage": 0, "kind": "easy", "episodes": 4, "successes": 0, "tiers": {"over_time_limit": 4}, "passed": false, "seed": 11003}

  validation seed 11003: the registry's only entry with it is {'id': 'selection-03', 'seed': 11003, 'role': 'reserve'} (role reserve)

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
Ran 9 tests in 248.643s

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
Ran 8 tests in 199.354s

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

$ python -B tasks\hazard_nav\test_a11_route_max.py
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
Ran 8 tests in 129.290s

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

$ python -B tasks\harbor_mission\test_a11_harbour_progress.py
test_both_versions (__main__.Decomposition.test_both_versions) ... ok
test_progress_now_carried (__main__.Preflight.test_progress_now_carried) ... ok
test_shape_along_the_witness (__main__.ProgressShape.test_shape_along_the_witness) ... ok
test_reverse_costs_less_than_one_point (__main__.ReverseCost.test_reverse_costs_less_than_one_point) ... ok
test_same_trajectory_returns (__main__.TenVersusSixty.test_same_trajectory_returns) ... ok
test_order (__main__.TierOrdering.test_order) ... ok
test_wait_vs_rush (__main__.WaitVersusRush.test_wait_vs_rush) ... ok

----------------------------------------------------------------------
Ran 7 tests in 527.896s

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
Ran 16 tests in 89.101s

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

$ python -B tasks\path_following\tests_journal\test_a11_eval_path_following.py
test_10hz_clock (__main__.EvalObservation.test_10hz_clock) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen) ... ok
test_motion_divisors_refused (__main__.Launcher.test_motion_divisors_refused) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-ogfmdqkn\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-ogfmdqkn\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 44 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 44 observation numbers, the evaluation builds 45; checkpoint value takes 44 observation numbers, the evaluation builds 45
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-ogfmdqkn\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 45 observation numbers, the training run trained with 46 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 46 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 46 observation numbers, the evaluation builds 45; checkpoint value takes 46 observation numbers, the evaluation builds 45
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-ogfmdqkn\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-ogfmdqkn\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 47 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 45; checkpoint value takes 47 observation numbers, the evaluation builds 45
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-ogfmdqkn\run: obs_clock: the evaluation builds 'off', the training run 'on'
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 6 tests in 29.053s

OK

  {"base": 43, "clock_row0": {"first": [0.999504, 0.999714], "last": [0.404254, 0.6563]}, "control_ticks": 1200, "decisions": 200, "episode_ends": 30, "hold": 6, "mid_hold_ends": 20, "obs_dim": 45, "sk_timer": null, "task": "journal:path_following"}

  {"base": 43, "clock_row0": {"first": [0.999504, 0.999714], "last": [0.900709, 0.942717]}, "control_ticks": 200, "decisions": 200, "episode_ends": 5, "hold": 1, "mid_hold_ends": null, "obs_dim": 45, "sk_timer": null, "task": "journal:path_following"}

  {
 "--a11-obs-clock off --a11-decision-hz 10": "43 != 45",
 "--a11-obs-clock on --a11-decision-hz 60": "False is not true : tick 1"
}

  {
 "accepted": {
  "checkpoint_input_widths": {
   "policy": 45,
   "state_preprocessor": 45,
   "value": 45
  },
  "obs_dim_source": "ppo_fix.json a11_vnext.block.obs_dim",
  "sidecar_io": {
   "active": true,
   "carrier": "path_following",
   "decision_hz": 10,
   "hold_ticks": 6,
   "obs_base": 43,
   "obs_clock": "on",
   "obs_dim": 45,
   "obs_dock_motion": "off",
   "obs_extra": 2,
   "obs_frames": 1,
   "obs_frames_reproject": "interp_fill",
   "obs_line": "off",
   "obs_sk_timer": "off",
   "obs_speed_norm": "fixed2",
   "obs_yawrate_norm": "fixed"
  }
 },
 "refused": {
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-ogfmdqkn\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-ogfmdqkn\\stranger.pt (sha256 414d8dd72f872fdca56414533feda26a951c8a49b9110eb6df66cf0e0886ee4b) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 44 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 44 observation numbers, the evaluation builds 45; checkpoint value takes 44 observation numbers, the evaluation builds 45",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-ogfmdqkn\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-ogfmdqkn\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-ogfmdqkn\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-ogfmdqkn\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 47 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 45; checkpoint value takes 47 observation numbers, the evaluation builds 45",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-ogfmdqkn\\run: obs_clock: the evaluation builds 'off', the training run 'on'",
  "task differs from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-ogfmdqkn\\run: obs_dim: the evaluation builds 44, the training run 45; task: the evaluation runs 'journal:reach', the training run trained 'path_following'",
  "trained width the env does not give": "install: the evaluation built 45 observation numbers, the training run trained with 46 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 46 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 46 observation numbers, the evaluation builds 45; checkpoint value takes"
 },
 "task": "journal:path_following",
 "trained_obs_dim": 45
}

  {"steps": 200, "task": "journal:path_following", "tensors_compared": 1001}

[exit 0]

$ python -B tasks\path_following\tests_journal\test_a11_circling_route_end.py
test_goal_gap_none_is_the_old_rule_bit_for_bit (__main__.EngineRule.test_goal_gap_none_is_the_old_rule_bit_for_bit) ... ERROR
test_miss_and_swing_is_not_circling (__main__.EngineRule.test_miss_and_swing_is_not_circling) ... ERROR
test_orbit_outside_the_circle_after_the_route_end_still_circles (__main__.EngineRule.test_orbit_outside_the_circle_after_the_route_end_still_circles) ... ERROR
test_spin_at_the_route_end_still_circles (__main__.EngineRule.test_spin_at_the_route_end_still_circles) ... ERROR
test_known_limit_record_phase (__main__.RealPathFollowingEnv.test_known_limit_record_phase)
KNOWN LIMIT of the Q1 rule as specified (reported, not fixed): the goal-circle record moves in steps of ... ok
test_miss_and_swing_in_the_env (__main__.RealPathFollowingEnv.test_miss_and_swing_in_the_env) ... ok

======================================================================
ERROR: test_goal_gap_none_is_the_old_rule_bit_for_bit (__main__.EngineRule.test_goal_gap_none_is_the_old_rule_bit_for_bit)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\path_following\tests_journal\test_a11_circling_route_end.py", line 144, in test_goal_gap_none_is_the_old_rule_bit_for_bit
    a.circling_step(yaw.clone(), prog.clone(), excl, restart)
    ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\a11_family.py", line 442, in circling_step
    record = fresh | (progressed > self.circle_best + self.circle_record_L * self.hull_length)
                                                      ^^^^^^^^^^^^^^^^^^^^
AttributeError: 'A11Family' object has no attribute 'circle_record_L'

======================================================================
ERROR: test_miss_and_swing_is_not_circling (__main__.EngineRule.test_miss_and_swing_is_not_circling)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\path_following\tests_journal\test_a11_circling_route_end.py", line 107, in test_miss_and_swing_is_not_circling
    old, new = run_track(miss_and_swing(), with_gap=False), run_track(miss_and_swing())
               ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\path_following\tests_journal\test_a11_circling_route_end.py", line 101, in run_track
    s.circling_step(*args, gap if with_gap else None)
    ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\a11_family.py", line 442, in circling_step
    record = fresh | (progressed > self.circle_best + self.circle_record_L * self.hull_length)
                                                      ^^^^^^^^^^^^^^^^^^^^
AttributeError: 'A11Family' object has no attribute 'circle_record_L'

======================================================================
ERROR: test_orbit_outside_the_circle_after_the_route_end_still_circles (__main__.EngineRule.test_orbit_outside_the_circle_after_the_route_end_still_circles)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\path_following\tests_journal\test_a11_circling_route_end.py", line 122, in test_orbit_outside_the_circle_after_the_route_end_still_circles
    s = run_track(track, total=28.0)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\path_following\tests_journal\test_a11_circling_route_end.py", line 101, in run_track
    s.circling_step(*args, gap if with_gap else None)
    ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\a11_family.py", line 442, in circling_step
    record = fresh | (progressed > self.circle_best + self.circle_record_L * self.hull_length)
                                                      ^^^^^^^^^^^^^^^^^^^^
AttributeError: 'A11Family' object has no attribute 'circle_record_L'

======================================================================
ERROR: test_spin_at_the_route_end_still_circles (__main__.EngineRule.test_spin_at_the_route_end_still_circles)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\path_following\tests_journal\test_a11_circling_route_end.py", line 131, in test_spin_at_the_route_end_still_circles
    self.assertTrue(bool(run_track(track).circled[0]))
                         ~~~~~~~~~^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\path_following\tests_journal\test_a11_circling_route_end.py", line 101, in run_track
    s.circling_step(*args, gap if with_gap else None)
    ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\a11_family.py", line 442, in circling_step
    record = fresh | (progressed > self.circle_best + self.circle_record_L * self.hull_length)
                                                      ^^^^^^^^^^^^^^^^^^^^
AttributeError: 'A11Family' object has no attribute 'circle_record_L'

----------------------------------------------------------------------
Ran 6 tests in 52.064s

FAILED (errors=4)

  path following env, miss 0.3 m: turns old 1.196 new 1.196 (both circling: record phase)

  path following env, miss + swing: ends tick 2526 code 1 success True; turns old 1.275 (circling True) new 0.890 (circling False)

[exit 1]

$ python -B tasks\hazard_nav\test_deadline_uncap_env.py
test_a11_lines (__main__.DeadlineUncapEnv.test_a11_lines) ... ok
test_v1_unchanged (__main__.DeadlineUncapEnv.test_v1_unchanged) ... ok
test_vnext_runs_to_the_extreme_time_past_the_frozen_deadline (__main__.DeadlineUncapEnv.test_vnext_runs_to_the_extreme_time_past_the_frozen_deadline) ... ok

----------------------------------------------------------------------
Ran 3 tests in 146.621s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

[exit 0]

$ python -B tasks\path_following\tests_journal\test_line_rule.py
test_certificate_fields (__main__.Env.test_certificate_fields) ... ok
test_danger_beats_line_short (__main__.Env.test_danger_beats_line_short) ... ok
test_observation_train_equals_eval (__main__.Env.test_observation_train_equals_eval) ... ok
test_observation_values (__main__.Env.test_observation_values) ... ok
test_off_cap (__main__.Env.test_off_cap) ... ok
test_settlement (__main__.Env.test_settlement) ... ok
test_bad_values (__main__.Refusals.test_bad_values) ... ok
test_needs_the_rule (__main__.Refusals.test_needs_the_rule) ... ok
test_off_is_the_old_rule (__main__.Refusals.test_off_is_the_old_rule) ... ok
test_trainer_combinations (__main__.Refusals.test_trainer_combinations) ... ok
test_circling_is_not_paid (__main__.Tracker.test_circling_is_not_paid) ... ok
test_corner_segment_is_locked (__main__.Tracker.test_corner_segment_is_locked)
Cutting across from leg 1 to leg 2 without gate 1: leg 2 is nearer, the boat is still judged on leg 1. ... ok
test_gate_tick_is_split (__main__.Tracker.test_gate_tick_is_split)
One long tick through gate 1: leg 1 up to the circle (18 m), the rest on leg 2 from its own projection. ... ok
test_going_back_is_not_paid_twice (__main__.Tracker.test_going_back_is_not_paid_twice) ... ok
test_half_weight_and_split_at_two_metres (__main__.Tracker.test_half_weight_and_split_at_two_metres) ... ok
test_ninety_percent_boundary (__main__.Tracker.test_ninety_percent_boundary) ... ok
test_off_line_metres_are_gone (__main__.Tracker.test_off_line_metres_are_gone) ... ok
test_offline_judge_equals_tracker (__main__.Tracker.test_offline_judge_equals_tracker) ... ok
test_on_the_line (__main__.Tracker.test_on_the_line) ... ok
test_pay_is_cut_at_two_metres (__main__.Tracker.test_pay_is_cut_at_two_metres) ... ok
test_signed_offset_and_direction (__main__.Tracker.test_signed_offset_and_direction) ... ok
test_standing_still (__main__.Tracker.test_standing_still) ... ok

----------------------------------------------------------------------
Ran 22 tests in 76.614s

OK

  line reward totals: ['88.00', '-2.41', '62.99', '-5.00', '-59.99', '-22.84']

[exit 0]

$ python -B tasks\path_following\tests_journal\test_a11_path_following.py
test_offline_charge (__main__.Decomposition.test_offline_charge)
rw_offline on the first segment at a constant lateral offset e: h = (e / R)^2 every tick. ... ok
test_progress_gate_bonus_out_line_phi_in (__main__.Decomposition.test_progress_gate_bonus_out_line_phi_in)
rw_progress_amp: diff = (gamma Phi' - Phi) - (old distance progress + gate bonus). The new part is ... ok
test_tiers_inside_spec_intervals_and_ordered (__main__.FiveTiers.test_tiers_inside_spec_intervals_and_ordered) ... ok
test_carried_and_refused (__main__.Preflight.test_carried_and_refused) ... ok
test_line_progress_in_the_env (__main__.ProgressContinuity.test_line_progress_in_the_env)
On the route (through the gate centres) and cutting every corner 0.5 R inside: |dPhi| per tick vs one ... ok
test_same_trajectory_returns (__main__.TenVersusSixty.test_same_trajectory_returns) ... ok

----------------------------------------------------------------------
Ran 6 tests in 123.614s

OK

  offline charge at e = 0.80 m, R = 2.00 m: per tick -4.728e-05 (want -4.728e-05)

  path following progress: 3 gate switches in 1500 ticks; worst |new(test) - new(env)| 9.01e-07, worst |diff - (new - old)| 4.10e-07; old removed at the switches ['10.82', '10.82', '10.82'] (gate bonus 10.0); Phi now 19.208

  path following, BlueBoat, every reward switch on (10 Hz, 1/50, gamma vnext)
  trajectory             tier              code  PPO steps  return(raw) inside  terms(raw)
  on_time                on_time              1        196      57.370  True   prog -0.322 time 0.671 obst 0.000 aste 0.000 circ 0.000 offl 0.011 sk_w 0.000 dock 0.000
  late                   late                 1        422      31.152  True   prog -0.695 time 1.453 obst 0.000 aste 0.000 circ 0.000 offl 0.023 sk_w 0.000 dock 0.000
  stay                   safe_failure         3        570      -6.444  True   prog 0.000 time 2.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  astern 5 s             abnormal_timeout     3        581     -24.680  True   prog -0.071 time 2.000 obst 0.000 aste 0.017 circ 0.000 offl 0.119 sk_w 0.000 dock 0.000
  spin                   abnormal_timeout     3        582     -25.391  True   prog 0.000 time 2.000 obst 0.000 aste 0.000 circ 0.892 offl 0.000 sk_w 0.000 dock 0.000
  out @30                dangerous            4          5     -59.968  True   prog 0.000 time 0.017 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  90% then out           dangerous            4        180     -58.817  True   prog -0.276 time 0.624 obst 0.000 aste 0.000 circ 0.000 offl 0.011 sk_w 0.000 dock 0.000

  path following budget rule, WAM-V 10 Hz: 96000 PPO steps = 9600 s per env (medians 194.10 / 32.64 s)

  path following line progress in the env: on the route worst |dPhi| = 1.000 ticks of motion (at the gate switch 1.000); cutting corners 1 m inside: worst 30.866 (at the switch 1.000) - the corner-bisector jump of owner answer 2, see the part-1 report section 2

  path following, 10 Hz vs 60 Hz returns (raw): ['56.9398', '-59.9333', '-25.5183', '-25.3947'] vs ['56.9398', '-59.9333', '-25.5183', '-25.3947']; tiers ['on_time', 'dangerous', 'abnormal_timeout', 'abnormal_timeout']; PPO steps [228, 11, 570, 581] vs [1366, 61, 3418, 3486]

[exit 0]

$ python -B tasks\path_following\tests_journal\test_train_mix_d2_env.py
test_delivery_ledger_counts_every_release_once (__main__.TrainMixD2PathFollowingEnv.test_delivery_ledger_counts_every_release_once)
GPT r2 item 2: a channel that released is `released` however its episode ends: still running at the ... ok
test_mixture_naming_another_sa_rule_is_refused_at_reset (__main__.TrainMixD2PathFollowingEnv.test_mixture_naming_another_sa_rule_is_refused_at_reset)
GPT r1 item 2: the mixture's hazard_rule (stamped, in the digest) must be the rule this process runs. ... ok
test_path_following (__main__.TrainMixD2PathFollowingEnv.test_path_following) ... ok
test_run20261210_02_real_a11_park_ends_every_class_at_its_tiers5_deadline (__main__.TrainMixD2PathFollowingEnv.test_run20261210_02_real_a11_park_ends_every_class_at_its_tiers5_deadline)
RUN20261210-02 finding A on the real env: with the real trainings' A11 block, a parked boat's episode ends by ... ok

----------------------------------------------------------------------
Ran 4 tests in 59.229s

OK
checker on the staggered run: {'E0 integrity': True, 'E1 spawn_d2': True, 'E2 health_d2': False, 'E3 timeout_d2': False, 'E4 release_appearing': False, 'E4 release_dynamic': False}

path_following: 96 finished episodes, 9 with a D2 hazard, 12 wave spawns (5 on the D2 sea); seen [('actuator.cap', 1), ('actuator.cap', 2), ('actuator.gain', 1), ('actuator.gain', 2), ('actuator.resistance', 1), ('actuator.resistance', 2), ('appearing', 1), ('appearing', 2), ('calm', 0), ('current', 1), ('current', 2), ('dynamic', 1), ('dynamic', 2), ('perception.bias', 1), ('perception.bias', 2), ('perception.latency', 1), ('perception.latency', 2), ('perception.noise', 1), ('perception.noise', 2), ('waves', 1), ('waves', 2), ('wind', 1), ('wind', 2)]
delivery (assigned, unavailable, released) {'appearing@D1': (4, 0, 0), 'appearing@D2': (4, 0, 0), 'dynamic@D1': (5, 2, 0), 'dynamic@D2': (6, 1, 0)}

real-A11 park: 12 first episodes ended (['out_of_bounds', 'timeout']), classes [('actuator.lag', 2), ('calm', 0), ('dynamic', 1), ('dynamic', 2), ('waves', 1), ('wind', 2)]
StepHold {'macro_steps': 651, 'mid_hold_ends': 8, 'timeouts_moved_to_terminated': 11}; guard {'done_rows': 12, 'extreme_time_end_rows': 11, 'mismatches': 0}
checker E3 (training + park): tiers5 True, runtime_cap False

[exit 0]

$ python -B tasks\path_hazard\tests_journal\test_a11_path_hazard.py
test_clock_appended_rest_unchanged (__main__.Clock.test_clock_appended_rest_unchanged)
obs_clock alone (allowed without tiers5): 46 -> 48 numbers, the first 46 bit-identical to the old env, the ... ok
test_detour_sides_continuous_and_monotone (__main__.DetourRoute.test_detour_sides_continuous_and_monotone)
Walking along either side of the trapezoid (left or right), the progress is continuous and increasing; ... ok
test_no_blocker_is_the_line_progress (__main__.DetourRoute.test_no_blocker_is_the_line_progress) ... ok
test_divisors (__main__.EnvWiring.test_divisors) ... ok
test_progress_amp_alone (__main__.EnvWiring.test_progress_amp_alone)
rw_progress_amp alone (no tiers5: allowed): the env reward changes by exactly (new - old) every tick, the old ... ok
test_tiers_inside_spec_intervals_and_ordered (__main__.FiveTiers.test_tiers_inside_spec_intervals_and_ordered) ... ok
test_version_1 (__main__.OldTerminalTakenBack.test_version_1) ... ok
test_version_2 (__main__.OldTerminalTakenBack.test_version_2) ... ok
test_lines_accepted_en_route_refused (__main__.Refusals.test_lines_accepted_en_route_refused) ... ok
test_same_trajectory_returns (__main__.TenVersusSixty.test_same_trajectory_returns) ... ok

----------------------------------------------------------------------
Ran 10 tests in 283.113s

OK

  clock: 240 ticks, first 46 numbers identical, clock vs clock_features worst 0.0e+00; T_std 34.655 s, T_ext 60.068 s (L 69.317 m = frozen deadline / 2)

  detour route: both sides continuous (|d arc / ds| <= 1.5) and monotone; total effective length 59.560 m (line 60.0 m, detour nominal 7.560 m)

  path hazard env: 800 ticks, worst |diff - (new - old)| 1.49e-08, largest |dPhi| 0.993 ticks of motion, blocked segments built 6, Phi now 0.000

  path hazard, BlueBoat, tiers5 + clock + progress + claw-back + divisors (10 Hz, 1/50, gamma vnext)
  trajectory             tier              code  PPO steps  return(raw) inside  terms(raw)
  on_time                on_time              1        193      58.062  True   prog -0.219 time 0.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  late                   late                 1        438      29.204  True   prog -0.510 time 0.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  stay                   safe_failure         3        589     -18.868  False  prog 0.000 time 0.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  astern 5 s             abnormal_timeout     3        600     -37.441  False  prog -0.048 time 0.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  spin                   abnormal_timeout     3        594     -37.629  False  prog 0.000 time 0.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  out @30                dangerous            4          5     -60.090  True   prog 0.000 time 0.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  90% then out           dangerous            4        186     -59.283  True   prog -0.200 time 0.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  stay         return -18.868, old swift tax (discounted) -14.206, without it -4.662, spec [-16, -4]
  astern 5 s   return -37.441, old swift tax (discounted) -14.163, without it -23.279, spec [-36, -20]
  spin         return -37.629, old swift tax (discounted) -14.334, without it -23.295, spec [-36, -20]

  reward version 1: success tick 1211 diff -35.2476 (want -35.2476); collision tick 187 diff -34.0000 (want -34.0000); every other tick identical

  reward version 2: success tick 1211 diff -35.2476 (want -35.2476); collision tick 187 diff -35.0000 (want -35.0000); every other tick identical

  path hazard budget rule, blueboat 10 Hz: 16000 PPO steps = 1600 s per env (medians 33.64 / 33.64 s)

  path hazard budget rule, wamv 10 Hz: 96000 PPO steps = 9600 s per env (medians 199.83 / 33.64 s)
  refused --a11-rw-time-cost vnext                                     rw_time_cost only together with rw_terminal tiers5 (owner answer 8, 2026-11-26: the spec-5 caps and 
  refused --a11-rw-obstacle vnext                                      rw_obstacle only together with rw_terminal tiers5 (owner answer 8, 2026-11-26: the spec-5 caps and t
  refused --a11-rw-astern vnext                                        rw_astern only together with rw_terminal tiers5 (owner answer 8, 2026-11-26: the spec-5 caps and the
  refused --a11-rw-circle on                                           rw_circle only together with rw_terminal tiers5 (owner answer 8, 2026-11-26: the spec-5 caps and the
  refused --a11-rw-offline on                                          rw_offline only together with rw_terminal tiers5 (owner answer 8, 2026-11-26: the spec-5 caps and th
  refused --a11-rw-terminal tiers5 --a11-rw-sk-window on               rw_sk_window=on has no path_hazard carrier (defined for station_keeping)
  refused --a11-rw-terminal tiers5 --a11-rw-dock-entry on              rw_dock_entry=on has no path_hazard carrier (defined for docking)
  refused --a11-rw-progress-amp vnext --a11-rw-progress-clawback on    rw_progress_clawback only together with rw_terminal tiers5 (owner answer 8, 2026-11-26: the spec-5 c

  path hazard, 10 Hz vs 60 Hz returns (raw): ['57.7432', '-60.1824', '-37.2054', '-37.7519'] vs ['57.7432', '-60.1824', '-37.2054', '-37.7519']; tiers ['on_time', 'dangerous', 'abnormal_timeout', 'abnormal_timeout']; PPO steps [225, 11, 589, 600] vs [1348, 61, 3530, 3599]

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
Ran 11 tests in 737.113s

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

$ python -B tasks\path_hazard\tests_journal\test_a11_path_hazard_terms_b4.py
test_no_switch_no_wrapper (__main__.DefaultsOld.test_no_switch_no_wrapper) ... ok
test_tiers5_alone_reward_unchanged_off_the_end (__main__.DefaultsOld.test_tiers5_alone_reward_unchanged_off_the_end)
tiers5 alone vs tiers5 + all five OFF explicitly: identical rewards every tick (the switches' old values ... ok
test_both_sides_reach_one_phi_continuous_at_gates (__main__.DetourProgressInEnv.test_both_sides_reach_one_phi_continuous_at_gates)
In the env, with every term on: walking either detour side, Phi rises (never drops by more than numerical ... ok
test_observation_equal (__main__.EvalWithAllTerms.test_observation_equal) ... ok
test_tiers_inside_ordered_capped (__main__.FiveTiersAllTerms.test_tiers_inside_ordered_capped) ... ok
test_detected_are_the_first_hits_of_the_observation_rays (__main__.ObstacleDetection.test_detected_are_the_first_hits_of_the_observation_rays)
Every tick: the rays over the DETECTED disks only give exactly the observation's own ray ranges (so no ... ok
test_inside_trapezoid_and_outside (__main__.OfflineCorridor.test_inside_trapezoid_and_outside) ... ok
test_on_either_leg_zero (__main__.OfflineCorridor.test_on_either_leg_zero) ... ok
test_unblocked_segment_is_the_referee (__main__.OfflineCorridor.test_unblocked_segment_is_the_referee) ... ok
test_astern (__main__.OldTermsTakenBack.test_astern)
The journal cfg's reverse-action tax (cfg.reward_reverse_action_scale) on a constant astern command. ... ok
test_circle_and_offline_have_no_old_term (__main__.OldTermsTakenBack.test_circle_and_offline_have_no_old_term) ... ok
test_obstacle (__main__.OldTermsTakenBack.test_obstacle) ... ok
test_time (__main__.OldTermsTakenBack.test_time) ... ok
test_same_trajectory_returns (__main__.TenVersusSixtyAllTerms.test_same_trajectory_returns) ... ok
test_shared_trainer_eval (__main__.ThreeTables.test_shared_trainer_eval) ... ok

----------------------------------------------------------------------
Ran 15 tests in 462.753s

OK

  detour side 0: 1 referee gate switches, largest |dPhi| 1.00 ticks of motion, 0 drops, p at the last live tick 0.298 (ended with code 2: a side polyline may clip a non-designated pillar, test_a11_path_hazard.info), Phi = 20 x p

  detour side 1: 1 referee gate switches, largest |dPhi| 1.00 ticks of motion, 0 drops, p at the last live tick 0.298 (ended with code 2: a side polyline may clip a non-designated pillar, test_a11_path_hazard.info), Phi = 20 x p

  {"base": 46, "clock_row0": {"first": [0.999496, 0.999709], "last": [0.3954, 0.651192]}, "control_ticks": 1200, "decisions": 200, "episode_ends": 30, "hold": 6, "mid_hold_ends": 20, "obs_dim": 48, "sk_timer": null, "task": "journal:path_hazard"}

  path hazard, BlueBoat, tiers5 + clock + progress + claw-back + the FIVE en-route terms + divisors (10 Hz, 1/50, gamma vnext)
  trajectory             tier              code  PPO steps  return(raw) inside  terms(raw)
  on_time                on_time              1        193      57.924  True   prog -0.219 time 0.671 obst 0.000 aste 0.000 circ 0.000 offl 0.056 sk_w 0.000 dock 0.000
  late                   late                 1        438      31.671  True   prog -0.510 time 1.455 obst 0.000 aste 0.000 circ 0.000 offl 0.139 sk_w 0.000 dock 0.000
  stay                   safe_failure         3        589      -6.594  True   prog 0.000 time 2.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  astern 5 s             abnormal_timeout     3        600     -25.416  True   prog -0.048 time 2.001 obst 0.000 aste 0.016 circ 0.000 offl 0.198 sk_w 0.000 dock 0.000
  spin                   abnormal_timeout     3        594     -26.087  True   prog 0.000 time 2.000 obst 0.000 aste 0.000 circ 0.894 offl 0.000 sk_w 0.000 dock 0.000
  out @30                dangerous            4          5     -59.983  True   prog 0.000 time 0.018 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  90% then out           dangerous            4        186     -59.358  True   prog -0.200 time 0.624 obst 0.002 aste 0.000 circ 0.000 offl 0.048 sk_w 0.000 dock 0.000
  into pillar            dangerous            2        129     -59.702  True   prog -0.043 time 0.442 obst 0.019 aste 0.000 circ 0.000 offl 0.153 sk_w 0.000 dock 0.000
  en-route sum per row (raw): ['0.727', '1.594', '2.000', '2.215', '2.895', '0.018', '0.674', '0.614'] (cap sum 8)

  obstacle detection: 686 ticks, rays over the detected disks vs the observation rays worst 9.5e-07 m; into-pillar row obstacle charge 0.0184 (raw) at its end

  offline corridor: 4000 random points, 183 inside a trapezoid (e = 0), 3817 outside (e = min(cross-track, distance to a leg))

  rw_astern     1952 ticks: worst |diff - (-charge - old)| 6.31e-09, |old| sum 0.5856, charge sum 0.0760, engine old vs recomputed 0.0e+00
  (reward_reverse_action_scale of the journal cfg 0.050)

  rw_circle     3000 ticks: worst |diff - (-charge - old)| 1.35e-10, |old| sum 0.0000, charge sum 0.6764, engine old vs recomputed 0.0e+00

  rw_offline    3000 ticks: worst |diff - (-charge - old)| 6.08e-07, |old| sum 0.0000, charge sum 0.3406, engine old vs recomputed 0.0e+00

  rw_obstacle   1965 ticks: worst |diff - (-charge - old)| 1.52e-08, |old| sum 0.6115, charge sum 0.0243, engine old vs recomputed 0.0e+00

  rw_time_cost  3000 ticks: worst |diff - (-charge - old)| 5.46e-09, |old| sum 10.6250, charge sum 1.6660, engine old vs recomputed 0.0e+00

  all terms, 10 Hz vs 60 Hz returns (raw): ['57.5818', '-59.9628', '-25.7433', '-26.0707'] vs ['57.5818', '-59.9628', '-25.7433', '-26.0707']; tiers ['on_time', 'dangerous', 'abnormal_timeout', 'abnormal_timeout']

  three tables: the five switches in CARRIES['path_hazard'], each a trainer flag accepted with tiers5 (refused without), each refused by the evaluation (training only); A11 a11-vnext-stage3-v19

[exit 0]

$ python -B tasks\station_keeping\tests_journal\test_a11_eval_station_keeping.py
test_10hz_clock_timer_divisors (__main__.EvalObservation.test_10hz_clock_timer_divisors) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_b06_hold_only (__main__.EvalObservation.test_b06_hold_only) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen)
Negative controls: an evaluation one switch off from the training FAILS the equality (clock, rate, timer, ... ok
test_tables_match_the_trainer (__main__.Launcher.test_tables_match_the_trainer) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-v4qxq_0d\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-v4qxq_0d\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 44 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 44 observation numbers, the evaluation builds 45; checkpoint value takes 44 observation numbers, the evaluation builds 45
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-v4qxq_0d\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 45 observation numbers, the training run trained with 46 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 46 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 46 observation numbers, the evaluation builds 45; checkpoint value takes 46 observation numbers, the evaluation builds 45
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-v4qxq_0d\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-v4qxq_0d\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 47 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 45; checkpoint value takes 47 observation numbers, the evaluation builds 45
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-v4qxq_0d\run: obs_sk_timer: the evaluation builds 'off', the training run 'on'
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 7 tests in 49.758s

OK

  {"base": 42, "clock_row0": {"first": [0.999804, 0.999813], "last": [0.765107, 0.775075]}, "control_ticks": 1200, "decisions": 200, "episode_ends": 30, "hold": 6, "mid_hold_ends": 20, "obs_dim": 45, "sk_timer": {"first": [-1.0, -1.0, -1.0, -1.0], "last": [0.237083, -1.0, -1.0, -1.0]}, "task": "journal:station_keeping"}

  {"base": 42, "clock_row0": {"first": [0.999804, 0.999813], "last": [0.960851, 0.962512]}, "control_ticks": 200, "decisions": 200, "episode_ends": 5, "hold": 1, "mid_hold_ends": null, "obs_dim": 45, "sk_timer": {"first": [-1.0, -1.0, -1.0, -1.0], "last": [0.02875, -1.0, -1.0, -1.0]}, "task": "journal:station_keeping"}

  {"base": 42, "clock_row0": null, "control_ticks": 1200, "decisions": 200, "episode_ends": 30, "hold": 6, "mid_hold_ends": 20, "obs_dim": 42, "sk_timer": null, "task": "journal:station_keeping"}

  {
 "--a11-obs-clock off --a11-decision-hz 10 --a11-obs-sk-timer on --a11-obs-speed-norm vessel_top --a11-obs-yawrate-norm vessel_rmax": "43 != 45",
 "--a11-obs-clock on --a11-decision-hz 10 --a11-obs-sk-timer on --a11-obs-speed-norm vessel_top": "False is not true : decision 0",
 "--a11-obs-clock on --a11-decision-hz 10 --a11-obs-sk-timer on --a11-obs-yawrate-norm vessel_rmax": "False is not true : decision 0",
 "--a11-obs-clock on --a11-decision-hz 10 --a11-obs-speed-norm vessel_top --a11-obs-yawrate-norm vessel_rmax": "44 != 45",
 "--a11-obs-clock on --a11-decision-hz 60 --a11-obs-sk-timer on --a11-obs-speed-norm vessel_top --a11-obs-yawrate-norm vessel_rmax": "False is not true : tick 1"
}

  {
 "accepted": {
  "checkpoint_input_widths": {
   "policy": 45,
   "state_preprocessor": 45,
   "value": 45
  },
  "obs_dim_source": "ppo_fix.json a11_vnext.block.obs_dim",
  "sidecar_io": {
   "active": true,
   "carrier": "station_keeping",
   "decision_hz": 10,
   "hold_ticks": 6,
   "obs_base": 42,
   "obs_clock": "on",
   "obs_dim": 45,
   "obs_dock_motion": "off",
   "obs_extra": 3,
   "obs_frames": 1,
   "obs_frames_reproject": "interp_fill",
   "obs_line": "off",
   "obs_sk_timer": "on",
   "obs_speed_norm": "vessel_top",
   "obs_yawrate_norm": "vessel_rmax"
  }
 },
 "refused": {
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-v4qxq_0d\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-v4qxq_0d\\stranger.pt (sha256 414d8dd72f872fdca56414533feda26a951c8a49b9110eb6df66cf0e0886ee4b) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 44 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 44 observation numbers, the evaluation builds 45; checkpoint value takes 44 observation numbers, the evaluation builds 45",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-v4qxq_0d\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-v4qxq_0d\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-v4qxq_0d\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-v4qxq_0d\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 47 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 45; checkpoint value takes 47 observation numbers, the evaluation builds 45",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-v4qxq_0d\\run: obs_sk_timer: the evaluation builds 'off', the training run 'on'",
  "task differs from the run": "prepare: obs_sk_timer=on is not carried by the hazard_nav family (task reach)",
  "trained width the env does not give": "install: the evaluation built 45 observation numbers, the training run trained with 46 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 46 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 46 observation numbers, the evaluation builds 45; checkpoint value takes"
 },
 "task": "journal:station_keeping",
 "trained_obs_dim": 45
}

  {"steps": 200, "task": "journal:station_keeping", "tensors_compared": 1001}

[exit 0]

$ python -B scripts\test_check_mix_d2_smoke.py
test_a_timeout_off_its_cap_anywhere_fails (__main__.CheckMixD2Smoke.test_a_timeout_off_its_cap_anywhere_fails) ... ok
test_decision_a_training_file_evidences_the_conversion_probes_the_classes (__main__.CheckMixD2Smoke.test_decision_a_training_file_evidences_the_conversion_probes_the_classes)
GPT r8 notes, coordinator decision (a) 2026-12-10: training episodes end by success / collision / line_short ... PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 5 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 2, 'guard_extreme_time_rows': 2, 'guard_mismatches': 0, 'evidence_timeouts': 2, 'hold_ticks': 6, 'timeouts': 2, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 5, 'episode': 0, 'component': 'wind', 'level': 1, 'elapsed_s': 30.0, 'line_short': None, 'deadline_s': 60.666666666666664, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 5 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 2, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 5, 'episode': 0, 'component': 'wind', 'level': 1, 'elapsed_s': 30.0, 'line_short': None, 'deadline_s': 130.0, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 1; problems []
FAIL E1 spawn_d2: D2 spawns 0 (|eta_f| >= 0.03 m: 0), bad 0; max |eta_f| None m; max |PhysX - predicted| None m; realised Hs []; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
FAIL E2 health_d2: D2 wave windows 0 (complete good 0), bad 0; max heave dev None m (limit 0.50), max tilt None deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 3 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 0 [], problems ['no training-smoke file (header meta.probe null): park / seek ends alone do not count']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
FAIL E4 release_appearing: dose-2 releases 0, nominal = ratio_2 x basis and handed to the publisher 0, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 0; e.g. None
FAIL E4 release_dynamic: dose-2 releases 0, nominal = ratio_2 x basis and handed to the publisher 0, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 0 [], problems ['no training-smoke file (header meta.probe null): park / seek ends alone do not count']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 0 [], problems ['no training-smoke file (header meta.probe null): park / seek ends alone do not count']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 0 [], problems ['no training-smoke file (header meta.probe null): park / seek ends alone do not count']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 1), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 1}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (path_following, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.01666666666667, 'line_short': True, 'deadline_s': 65.0, 'why': 'line_short not in (0, deadline] or on another task'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (path_following, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 64.0, 'line_short': None, 'deadline_s': 65.0, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 3 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 0, 'guard_extreme_time_rows': 0, 'guard_mismatches': 0, 'evidence_timeouts': 0, 'hold_ticks': 6, 'timeouts': 0, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: no TIMEOUT-coded end in the training file; TIMEOUT -> terminated: StepHold moved 0, guard extreme-time rows 0, evidence TIMEOUT ends 0 (need equal, >= 1)']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 3 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [0, 1, 1] (missing ['calm']); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 3 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 0, 1] (missing ['D1']); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 3 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 0] (missing ['D2']); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. None; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 3 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [0, 0, 0] (missing ['calm', 'D1', 'D2']); training files 1 [{'timeouts_moved_to_terminated': 3, 'guard_extreme_time_rows': 3, 'guard_mismatches': 0, 'evidence_timeouts': 3, 'hold_ticks': 6, 'timeouts': 3, 'deadline_driven': 3, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. None; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: no readable ppo_fix.json (FileNotFoundError)']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 1; problems []
FAIL E1 spawn_d2: D2 spawns 0 (|eta_f| >= 0.03 m: 0), bad 0; max |eta_f| None m; max |PhysX - predicted| None m; realised Hs []; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
FAIL E2 health_d2: D2 wave windows 0 (complete good 0), bad 0; max heave dev None m (limit 0.50), max tilt None deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 3 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 0 [], problems ['no training-smoke file (header meta.probe null): park / seek ends alone do not count']; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
FAIL E4 release_appearing: dose-2 releases 0, nominal = ratio_2 x basis and handed to the publisher 0, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 0; e.g. None
FAIL E4 release_dynamic: dose-2 releases 0, nominal = ratio_2 x basis and handed to the publisher 0, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 0 [], problems ['no training-smoke file (header meta.probe null): park / seek ends alone do not count']; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 0 [], problems ['no training-smoke file (header meta.probe null): park / seek ends alone do not count']; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 0 [], problems ['no training-smoke file (header meta.probe null): park / seek ends alone do not count']; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 1), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 1}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (path_following, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.01666666666668, 'line_short': True, 'deadline_s': 130.0, 'why': 'line_short not in (0, deadline] or on another task'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (path_following, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 129.0, 'line_short': None, 'deadline_s': 130.0, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 3 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 0, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: no TIMEOUT-coded end in the training file']; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 3 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [0, 1, 1] (missing ['calm']); training files 1 [{'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 3 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 0, 1] (missing ['D1']); training files 1 [{'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 3 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 0] (missing ['D2']); training files 1 [{'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. None; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 3 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [0, 0, 0] (missing ['calm', 'D1', 'D2']); training files 1 [{'timeouts': 3, 'deadline_driven': 3, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. None; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: no readable ppo_fix.json (FileNotFoundError)']; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 1, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: tiers5 terminal guard mismatches 1, bootstrap installed False / on False']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': None, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: tiers5 terminal guard mismatches None, bootstrap installed False / on False']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: tiers5 terminal guard mismatches 0, bootstrap installed True / on False']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: tiers5 terminal guard mismatches 0, bootstrap installed False / on True']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 0, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: TIMEOUT -> terminated: StepHold moved 1, guard extreme-time rows 0, evidence TIMEOUT ends 1 (need equal, >= 1)']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 2, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: TIMEOUT -> terminated: StepHold moved 1, guard extreme-time rows 2, evidence TIMEOUT ends 1 (need equal, >= 1)']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 0, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: TIMEOUT -> terminated: StepHold moved 0, guard extreme-time rows 1, evidence TIMEOUT ends 1 (need equal, >= 1)']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': None, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: TIMEOUT -> terminated: StepHold moved None, guard extreme-time rows 1, evidence TIMEOUT ends 1 (need equal, >= 1)']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: episodes started and ended inside one hold: 1']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 1, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: not the campaign's rates (decision 10 Hz, control 60 Hz, hold 6 ticks): {'StepHold hold_ticks': 1}"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: A11 summary not consistent: []']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: A11 summary not consistent: ['the step wrapper never ran']"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: A11 block rw_terminal 'old'"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: ppo_fix.json has no a11_vnext summary']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 1, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: not the campaign's rates (decision 10 Hz, control 60 Hz, hold 6 ticks): {'header decision_hz': 60, 'sidecar block decision_hz': 60, 'sidecar block hold_ticks': 1, 'StepHold hold_ticks': 1}"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 1, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: not the campaign's rates (decision 10 Hz, control 60 Hz, hold 6 ticks): {'header decision_hz': 60, 'sidecar block decision_hz': 60, 'sidecar block hold_ticks': 1, 'StepHold hold_ticks': 1}"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: not the campaign's rates (decision 10 Hz, control 60 Hz, hold 6 ticks): {'header decision_hz': 20}"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: not the campaign's rates (decision 10 Hz, control 60 Hz, hold 6 ticks): {'header decision_hz': True}"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: not the campaign's rates (decision 10 Hz, control 60 Hz, hold 6 ticks): {'header decision_hz': None}"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: not the campaign's rates (decision 10 Hz, control 60 Hz, hold 6 ticks): {'header a11 control_dt_s': 0.03333333333333333}"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: not the campaign's rates (decision 10 Hz, control 60 Hz, hold 6 ticks): {'sidecar block decision_hz': 20}"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: not the campaign's rates (decision 10 Hz, control 60 Hz, hold 6 ticks): {'sidecar block hold_ticks': 3}"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: not the campaign's rates (decision 10 Hz, control 60 Hz, hold 6 ticks): {'sidecar block hold_ticks': None}"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: not the campaign's rates (decision 10 Hz, control 60 Hz, hold 6 ticks): {'sidecar block control_hz': 120}"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}ok
test_each_tamper_fails_its_item (__main__.CheckMixD2Smoke.test_each_tamper_fails_its_item) ... 
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6.5, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ["mix_d2_evidence.jsonl: not the campaign's rates (decision 10 Hz, control 60 Hz, hold 6 ticks): {'StepHold hold_ticks': 6.5}"]; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 2, 'guard_extreme_time_rows': 2, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: TIMEOUT -> terminated: StepHold moved 2, guard extreme-time rows 2, evidence TIMEOUT ends 1 (need equal, >= 1)']; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems ['mix_d2_evidence.jsonl: ppo_fix.json runs rw_terminal tiers5']; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 2; problems ["mix_d2_evidence.jsonl: SA rule 'state_anchored_v4' / hazard rule 'state_anchored_v3', need state_anchored_v4"]
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 2; problems ["mix_d2_evidence.jsonl: header mode 'd1' / task 'iceberg'"]
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 2; problems ["mix_d2_evidence.jsonl: schema 'usvbench.mix_d2_evidence/1'"]
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 2; problems ['mix_d2_evidence.jsonl: lines of another run']
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 2; problems ['mix_d2_evidence.jsonl: an episode or release recorded twice or without its episode']
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.125]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.05 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 0 (|eta_f| >= 0.03 m: 0), bad 0; max |eta_f| None m; max |PhysX - predicted| None m; realised Hs []; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
FAIL E2 health_d2: D2 wave windows 1 (complete good 0), bad 1; max heave dev 0.9 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
FAIL E2 health_d2: D2 wave windows 1 (complete good 0), bad 1; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
FAIL E2 health_d2: D2 wave windows 1 (complete good 0), bad 1; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
FAIL E2 health_d2: D2 wave windows 1 (complete good 0), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 56.0, 'line_short': None, 'deadline_s': 65.0, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "runtime cap record labelled ['dynamic_D1'], episode dynamic level 2"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 1, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "runtime cap record labelled ['dynamic_D2'], episode dynamic level 1"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: referee is not vnext in every file (run with USVBENCH_REFEREE=vnext)
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.03333333333333, 'line_short': None, 'deadline_s': 65.0, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': 'the referee twin ran deadline 65.01666666666667, expected 65.0 (clock offset 0.0)'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.03333333333333, 'line_short': None, 'deadline_s': 130.0, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': 'the referee twin ran deadline 130.01666666666668, expected 130.0 (clock offset 0.0)'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 0, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 0, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 0, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 0, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []ok
test_good_file_passes_every_item (__main__.CheckMixD2Smoke.test_good_file_passes_every_item) ... 
FAIL E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 0; e.g. None
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
FAIL E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 0; e.g. None
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
FAIL E4 release_appearing: dose-2 releases 0, nominal = ratio_2 x basis and handed to the publisher 0, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 0; e.g. None
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
FAIL E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 0, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 0; e.g. None
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []ok
test_gpt_r3_empty_channel_declarations_keep_e4 (__main__.CheckMixD2Smoke.test_gpt_r3_empty_channel_declarations_keep_e4)
GPT r3 item 3: empty sa_channels dropped every E4 item in r2; the task's families are required. ... ok
test_gpt_r3_non_finite_readings_fail (__main__.CheckMixD2Smoke.test_gpt_r3_non_finite_readings_fail)
GPT r3 item 4: E1 and E3 passed with non-finite readings in r2. ... 
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 2; problems ["mix_d2_evidence.jsonl: hazard families declared [], required ['appearing', 'dynamic']"]
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
FAIL E4 release_appearing: dose-2 releases 0, nominal = ratio_2 x basis and handed to the publisher 0, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 0; e.g. None
FAIL E4 release_dynamic: dose-2 releases 0, nominal = ratio_2 x basis and handed to the publisher 0, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 2; problems ["mix_d2_evidence.jsonl: hazard families declared ['dynamic'], required ['appearing', 'dynamic']"]
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 0), bad 1; max |eta_f| None m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 0), bad 1; max |eta_f| None m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 0), bad 1; max |eta_f| None m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs []; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs []; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs []; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 'nan', 'line_short': None, 'deadline_s': 65.0, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "the referee twin ran deadline 'nan', expected 65.0 (clock offset 0.0)"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "runtime cap 'nan' != max(frozen 130.0, first tick >= 1.2 x extreme) 130.0"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "frozen deadline 'nan'"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "runtime-cap record extreme 'nan' (k 3.0, 'dynamic_D2') != the pinned table's 64.99292654423603 (k 3.0, 'dynamic_D2') for dynamic D2"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 'nan', 'line_short': None, 'deadline_s': 130.0, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': "the referee twin ran deadline 'nan', expected 130.0 (clock offset 0.0)"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': "runtime cap 'nan' != max(frozen 130.0, first tick >= 1.2 x extreme) 130.0"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': "frozen deadline 'nan'"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': "runtime-cap record extreme 'nan' (k 3.0, 'dynamic_D2') != the pinned table's 64.99292654423603 (k 3.0, 'dynamic_D2') for dynamic D2"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 'nan', 'episode_deadline_s': 65.0, 'a11_deadline_s': 65.0, 'k_extreme': 3.0, 'frozen_deadline_s': 130.0, 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 'nan', 'a11_deadline_s': 65.0, 'k_extreme': 3.0, 'frozen_deadline_s': 130.0, 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 65.0, 'a11_deadline_s': 'nan', 'k_extreme': 3.0, 'frozen_deadline_s': 130.0, 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 65.0, 'a11_deadline_s': 65.0, 'k_extreme': 'nan', 'frozen_deadline_s': 130.0, 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 65.0, 'a11_deadline_s': 65.0, 'k_extreme': 3.0, 'frozen_deadline_s': 'nan', 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 65.0, 'a11_deadline_s': 65.0, 'k_extreme': 3.0, 'frozen_deadline_s': 130.0, 'route_length_m': 'nan'} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 'inf', 'line_short': None, 'deadline_s': 65.0, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "the referee twin ran deadline 'inf', expected 65.0 (clock offset 0.0)"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "runtime cap 'inf' != max(frozen 130.0, first tick >= 1.2 x extreme) 130.0"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "frozen deadline 'inf'"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "runtime-cap record extreme 'inf' (k 3.0, 'dynamic_D2') != the pinned table's 64.99292654423603 (k 3.0, 'dynamic_D2') for dynamic D2"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 'inf', 'line_short': None, 'deadline_s': 130.0, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': "the referee twin ran deadline 'inf', expected 130.0 (clock offset 0.0)"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': "runtime cap 'inf' != max(frozen 130.0, first tick >= 1.2 x extreme) 130.0"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': "frozen deadline 'inf'"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': "runtime-cap record extreme 'inf' (k 3.0, 'dynamic_D2') != the pinned table's 64.99292654423603 (k 3.0, 'dynamic_D2') for dynamic D2"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 'inf', 'episode_deadline_s': 65.0, 'a11_deadline_s': 65.0, 'k_extreme': 3.0, 'frozen_deadline_s': 130.0, 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 'inf', 'a11_deadline_s': 65.0, 'k_extreme': 3.0, 'frozen_deadline_s': 130.0, 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 65.0, 'a11_deadline_s': 'inf', 'k_extreme': 3.0, 'frozen_deadline_s': 130.0, 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 65.0, 'a11_deadline_s': 65.0, 'k_extreme': 'inf', 'frozen_deadline_s': 130.0, 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 65.0, 'a11_deadline_s': 65.0, 'k_extreme': 3.0, 'frozen_deadline_s': 'inf', 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 65.0, 'a11_deadline_s': 65.0, 'k_extreme': 3.0, 'frozen_deadline_s': 130.0, 'route_length_m': 'inf'} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': None, 'line_short': None, 'deadline_s': 65.0, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': 'the referee twin ran deadline None, expected 65.0 (clock offset 0.0)'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': 'runtime cap None != max(frozen 130.0, first tick >= 1.2 x extreme) 130.0'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': 'frozen deadline None'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "runtime-cap record extreme None (k 3.0, 'dynamic_D2') != the pinned table's 64.99292654423603 (k 3.0, 'dynamic_D2') for dynamic D2"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': None, 'line_short': None, 'deadline_s': 130.0, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': 'the referee twin ran deadline None, expected 130.0 (clock offset 0.0)'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': 'runtime cap None != max(frozen 130.0, first tick >= 1.2 x extreme) 130.0'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': 'frozen deadline None'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': "runtime-cap record extreme None (k 3.0, 'dynamic_D2') != the pinned table's 64.99292654423603 (k 3.0, 'dynamic_D2') for dynamic D2"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': None, 'episode_deadline_s': 65.0, 'a11_deadline_s': 65.0, 'k_extreme': 3.0, 'frozen_deadline_s': 130.0, 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': None, 'a11_deadline_s': 65.0, 'k_extreme': 3.0, 'frozen_deadline_s': 130.0, 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 65.0, 'a11_deadline_s': None, 'k_extreme': 3.0, 'frozen_deadline_s': 130.0, 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 65.0, 'a11_deadline_s': 65.0, 'k_extreme': None, 'frozen_deadline_s': 130.0, 'route_length_m': 65.0} not finite"}]ok
test_gpt_r3_release_and_end_must_be_one_run_and_episode (__main__.CheckMixD2Smoke.test_gpt_r3_release_and_end_must_be_one_run_and_episode)
GPT r3 item 3: a release in one file paired with an episode end in another file passed E4 in r2. ... 
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 65.0, 'a11_deadline_s': 65.0, 'k_extreme': 3.0, 'frozen_deadline_s': None, 'route_length_m': 65.0} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "A11 lines {'extreme_time_s': 64.99292654423603, 'episode_deadline_s': 65.0, 'a11_deadline_s': 65.0, 'k_extreme': 3.0, 'frozen_deadline_s': 130.0, 'route_length_m': None} not finite"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
FAIL E2 health_d2: D2 wave windows 1 (complete good 0), bad 1; max heave dev None m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 3; problems []
PASS E1 spawn_d2: D2 spawns 2 (|eta_f| >= 0.03 m: 2), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 2 (complete good 2), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 5 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 2 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}, {'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []ok
test_gpt_r4_appearing_must_be_tracked_after_the_release (__main__.CheckMixD2Smoke.test_gpt_r4_appearing_must_be_tracked_after_the_release)
GPT r4 item 1: an episode ending ON the release tick has min_gap_m (set at release, bridge.py:550) and one ... 
PASS E4 release_appearing: dose-2 releases 2, nominal = ratio_2 x basis and handed to the publisher 2, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 2; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 3; problems ['mix_d2_evidence.jsonl: run id also in mix_d2_evidence.jsonl']
PASS E1 spawn_d2: D2 spawns 2 (|eta_f| >= 0.03 m: 2), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 2 (complete good 2), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 5 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 2 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}, {'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 2, nominal = ratio_2 x basis and handed to the publisher 2, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 2; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 2, nominal = ratio_2 x basis and handed to the publisher 2, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 2; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
FAIL E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 0; e.g. None
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
FAIL E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 0; e.g. None
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
FAIL E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 0; e.g. None
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
FAIL E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 0; e.g. None
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []ok
test_gpt_r4_inputs_must_be_the_campaign_configuration (__main__.CheckMixD2Smoke.test_gpt_r4_inputs_must_be_the_campaign_configuration)
GPT r4 item 2: a genuine v3 diagnostic run (both rule fields v3), another vessel, or another / missing ... 
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
FAIL E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 0; e.g. None
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
FAIL E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 0; e.g. None
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 2; problems ["mix_d2_evidence.jsonl: SA rule 'state_anchored_v3' / hazard rule 'state_anchored_v3', need state_anchored_v4"]
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 2; problems ["mix_d2_evidence.jsonl: vessel 'wamv', need blueboat_v2"]
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: the checker's referee reference: ["no pinned referee inputs for task 'iceberg' / vessel 'wamv'"]; files whose referee inputs (k table sha256s, U_top, dwell, margin) are not the pinned ones (d696b50e82aa, {'blueboat_v2': 3.000326502719915}, 0.0, 1.2): ['mix_d2_evidence.jsonl']
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 2; problems ['mix_d2_evidence.jsonl: vessel None, need blueboat_v2']
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %usage: test_check_mix_d2_smoke.py [-h] --task TASK --expect-tree SHA256
                                  --deadline-rule {a11_tiers5,runtime_cap}
                                  paths [paths ...]
test_check_mix_d2_smoke.py: error: the following arguments are required: --expect-tree, --deadline-rule
ok
test_gpt_r5_spawn_height_must_come_from_physx_after_a_step (__main__.CheckMixD2Smoke.test_gpt_r5_spawn_height_must_come_from_physx_after_a_step)
GPT r5: E1 compared the requested height with Isaac Lab's cached copy of the request. Now the PhysX ... 
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: the checker's referee reference: ["no pinned referee inputs for task 'iceberg' / vessel None"]; files whose referee inputs (k table sha256s, U_top, dwell, margin) are not the pinned ones (d696b50e82aa, {'blueboat_v2': 3.000326502719915}, 0.0, 1.2): ['mix_d2_evidence.jsonl']
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 2; problems ["mix_d2_evidence.jsonl: code tree 'cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd', expected abababababababababababababababababababababababababababababababab"]
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 2; problems ['mix_d2_evidence.jsonl: code tree None, expected abababababababababababababababababababababababababababababababab']
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
FAIL E0 integrity: files 3; problems ["mix_d2_evidence.jsonl: code tree 'cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd', expected abababababababababababababababababababababababababababababababab"]
PASS E1 spawn_d2: D2 spawns 2 (|eta_f| >= 0.03 m: 2), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 2 (complete good 2), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 5 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 2 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}, {'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 2, nominal = ratio_2 x basis and handed to the publisher 2, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 2; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 2, nominal = ratio_2 x basis and handed to the publisher 2, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 2; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}ok
test_gpt_r8_item1_a_shared_wrong_dose_lookup_fails (__main__.CheckMixD2Smoke.test_gpt_r8_item1_a_shared_wrong_dose_lookup_fails)
GPT r8 item 1 reproduction: a waves D2 episode whose shared k lookup took the D1 cell (2.7, not 2.9). The ... 
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 1; max |eta_f| 0.1 m; max |PhysX - predicted| None m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
FAIL E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 0), bad 0; max |eta_f| 0.02 m; max |PhysX - predicted| 8.673617379884035e-19 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 5 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 2, 'guard_extreme_time_rows': 2, 'guard_mismatches': 0, 'evidence_timeouts': 2, 'hold_ticks': 6, 'timeouts': 2, 'deadline_driven': 2, 'deadline_driven_d2': 2, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 5 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 2, 'guard_extreme_time_rows': 2, 'guard_mismatches': 0, 'evidence_timeouts': 2, 'hold_ticks': 6, 'timeouts': 2, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 11, 'episode': 0, 'component': 'waves', 'level': 2, 'elapsed_s': 57.6, 'line_short': None, 'deadline_s': None, 'why': "runtime-cap record extreme 57.59373182996916 (k 2.7, 'waves_D1') != the pinned table's 61.85993418774465 (k 2.9, 'waves_D2') for waves D2"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 5 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 2, 'guard_extreme_time_rows': 2, 'guard_mismatches': 0, 'evidence_timeouts': 2, 'hold_ticks': 6, 'timeouts': 2, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 11, 'episode': 0, 'component': 'waves', 'level': 2, 'elapsed_s': 57.6, 'line_short': None, 'deadline_s': None, 'why': "runtime-cap record extreme 57.59373182996916 (k 2.7, 'waves_D2') != the pinned table's 61.85993418774465 (k 2.9, 'waves_D2') for waves D2"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 5 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 2, 'deadline_driven': 2, 'deadline_driven_d2': 2, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 5 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 2, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 11, 'episode': 0, 'component': 'waves', 'level': 2, 'elapsed_s': 128.0, 'line_short': None, 'deadline_s': None, 'why': "runtime-cap record extreme 57.59373182996916 (k 2.7, 'waves_D1') != the pinned table's 61.85993418774465 (k 2.9, 'waves_D2') for waves D2"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 5 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 2, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 11, 'episode': 0, 'component': 'waves', 'level': 2, 'elapsed_s': 128.0, 'line_short': None, 'deadline_s': None, 'why': "runtime-cap record extreme 57.59373182996916 (k 2.7, 'waves_D2') != the pinned table's 61.85993418774465 (k 2.9, 'waves_D2') for waves D2"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 131.0, 'line_short': None, 'deadline_s': None, 'why': 'runtime cap 131.0 != max(frozen 130.0, first tick >= 1.2 x extreme) 130.0'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': 'runtime cap 131.0 != max(frozen 130.0, first tick >= 1.2 x extreme) 130.0'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: the checker's referee reference: ok; files whose referee inputs (k table sha256s, U_top, dwell, margin) are not the pinned ones (d696b50e82aa, {'blueboat_v2': 3.000326502719915}, 0.0, 1.2): ['mix_d2_evidence.jsonl']
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: the checker's referee reference: ok; files whose referee inputs (k table sha256s, U_top, dwell, margin) are not the pinned ones (d696b50e82aa, {'blueboat_v2': 3.000326502719915}, 0.0, 1.2): ['mix_d2_evidence.jsonl']
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: the checker's referee reference: ok; files whose referee inputs (k table sha256s, U_top, dwell, margin) are not the pinned ones (d696b50e82aa, {'blueboat_v2': 3.000326502719915}, 0.0, 1.2): ['mix_d2_evidence.jsonl']
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}ok
test_iceberg_route_start_clock_offset (__main__.CheckMixD2Smoke.test_iceberg_route_start_clock_offset)
Iceberg mix_d2 (schema /7): the control runs carry A11 route_starts on; a route start sets the clock forward ... 
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: the checker's referee reference: ok; files whose referee inputs (k table sha256s, U_top, dwell, margin) are not the pinned ones (d696b50e82aa, {'blueboat_v2': 3.000326502719915}, 0.0, 1.2): ['mix_d2_evidence.jsonl']
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: the checker's referee reference: ok; files whose referee inputs (k table sha256s, U_top, dwell, margin) are not the pinned ones (d696b50e82aa, {'blueboat_v2': 3.000326502719915}, 0.0, 1.2): ['mix_d2_evidence.jsonl']
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: the checker's referee reference: ok; files whose referee inputs (k table sha256s, U_top, dwell, margin) are not the pinned ones (d696b50e82aa, {'blueboat_v2': 3.000326502719915}, 0.0, 1.2): ['mix_d2_evidence.jsonl']
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 55.0, 'line_short': None, 'deadline_s': None, 'why': 'the referee twin ran deadline 65.0, expected 55.0 (clock offset 10.0)'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': 55.0, 'why': 'not at its own deadline'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 54.995, 'line_short': None, 'deadline_s': None, 'why': 'clock offset 10.005 not in [0, min(30.33836572064348, deadline 65.0)) on the 0.016666666666666666 s tick grid'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 75.0, 'line_short': None, 'deadline_s': None, 'why': 'clock offset -10.0 not in [0, min(30.33836572064348, deadline 65.0)) on the 0.016666666666666666 s tick grid'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 34.650000000000006, 'line_short': None, 'deadline_s': None, 'why': 'clock offset 30.349999999999998 not in [0, min(30.33836572064348, deadline 65.0)) on the 0.016666666666666666 s tick grid'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 65.0, 'line_short': None, 'deadline_s': None, 'why': "clock offset 'nan'"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 55.0, 'line_short': None, 'deadline_s': None, 'why': "the recorder says route_starts False, the header's A11 switch True"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 55.0, 'line_short': None, 'deadline_s': None, 'why': 'clock offset 10.0 without A11 route starts'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}ok
test_run20261210_02_finding_a_every_class_at_its_own_deadline (__main__.CheckMixD2Smoke.test_run20261210_02_finding_a_every_class_at_its_own_deadline)
RUN20261210-02 finding A: the real D02 path_following trainings (42L2-44L2 and 42M2-44M2) run A11 ... 
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [0, 1, 1] (missing ['calm']); training files 1 [{'timeouts_moved_to_terminated': 1, 'guard_extreme_time_rows': 1, 'guard_mismatches': 0, 'evidence_timeouts': 1, 'hold_ticks': 6, 'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 30, 'episode': 0, 'component': 'calm', 'level': 0, 'elapsed_s': 42.0, 'line_short': None, 'deadline_s': None, 'why': 'the referee twin ran deadline 52.0, expected 42.0 (clock offset 10.0)'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 1, 'deadline_driven_d2': 1, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 4 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 1, 'deadline_driven': 0, 'deadline_driven_d2': 0, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. [{'env': 2, 'episode': 0, 'component': 'dynamic', 'level': 2, 'elapsed_s': 130.0, 'line_short': None, 'deadline_s': None, 'why': "the recorder says route_starts None, the header's A11 switch False"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 5, 'deadline_driven_d2': 3, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap, but the header's A11 state does not run it in ['mix_d2_evidence.jsonl'] (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time))
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
PASS E3 timeout_d2: deadline rule runtime_cap (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 0; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts': 5, 'deadline_driven': 5, 'deadline_driven_d2': 3, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 124.0, 'deadline_s': 124.0}; off e.g. []
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL PASS (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5, but the header's A11 state does not run it in ['mix_d2_evidence.jsonl'] (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2))
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 3, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 6, 'episode': 0, 'component': 'calm', 'level': 0, 'elapsed_s': 124.0, 'line_short': None, 'deadline_s': None, 'why': 'the referee twin ran deadline 124.0, expected 53.733333333333334 (clock offset 0.0)'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 3, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 7, 'episode': 0, 'component': 'wind', 'level': 1, 'elapsed_s': 126.0, 'line_short': None, 'deadline_s': None, 'why': 'the referee twin ran deadline 126.0, expected 58.8 (clock offset 0.0)'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 2, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 8, 'episode': 0, 'component': 'current', 'level': 2, 'elapsed_s': 128.0, 'line_short': None, 'deadline_s': None, 'why': 'the referee twin ran deadline 128.0, expected 57.6 (clock offset 0.0)'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5, but the header's A11 state does not run it in ['mix_d2_evidence.jsonl'] (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2))
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5, but the header's A11 state does not run it in ['mix_d2_evidence.jsonl'] (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2))
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5, but the header's A11 state does not run it in ['mix_d2_evidence.jsonl'] (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2))
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5, but the header's A11 state does not run it in ['mix_d2_evidence.jsonl'] (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2))
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 3, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 7, 'episode': 0, 'component': 'wind', 'level': 1, 'elapsed_s': 58.8, 'line_short': None, 'deadline_s': None, 'why': "A11 lines (frozen 126.0, L 63.0, k 2.8, 'wind_D1', extreme 59.293601243093505) != the pinned table's (126.0, 63.0, 2.8, 'wind_D1', 58.793601243093505)"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 3, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 7, 'episode': 0, 'component': 'wind', 'level': 1, 'elapsed_s': 58.8, 'line_short': None, 'deadline_s': None, 'why': "A11 lines (frozen 126.0, L 63.0, k 2.8, 'wind_D2', extreme 58.793601243093505) != the pinned table's (126.0, 63.0, 2.8, 'wind_D1', 58.793601243093505)"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 3, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 7, 'episode': 0, 'component': 'wind', 'level': 1, 'elapsed_s': 58.8, 'line_short': None, 'deadline_s': None, 'why': "A11 lines (frozen 126.0, L 63.0, k 9.9, 'wind_D1', extreme 58.793601243093505) != the pinned table's (126.0, 63.0, 2.8, 'wind_D1', 58.793601243093505)"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 3, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 7, 'episode': 0, 'component': 'wind', 'level': 1, 'elapsed_s': 58.8, 'line_short': None, 'deadline_s': None, 'why': "A11 lines (frozen 126.0, L 64.0, k 2.8, 'wind_D1', extreme 58.793601243093505) != the pinned table's (126.0, 63.0, 2.8, 'wind_D1', 58.793601243093505)"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 3, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 7, 'episode': 0, 'component': 'wind', 'level': 1, 'elapsed_s': 58.8, 'line_short': None, 'deadline_s': None, 'why': "A11 lines (frozen 131.0, L 63.0, k 2.8, 'wind_D1', extreme 58.793601243093505) != the pinned table's (126.0, 63.0, 2.8, 'wind_D1', 58.793601243093505)"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 3, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 7, 'episode': 0, 'component': 'wind', 'level': 1, 'elapsed_s': 58.8, 'line_short': None, 'deadline_s': None, 'why': 'A11 extreme capped at the frozen deadline (not referee v-next)'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 3, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 7, 'episode': 0, 'component': 'wind', 'level': 1, 'elapsed_s': 58.8, 'line_short': None, 'deadline_s': None, 'why': 'A11 applied 58.8 / 58.81666666666666, first tick after the extreme 58.8'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 3, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 7, 'episode': 0, 'component': 'wind', 'level': 1, 'elapsed_s': 58.8, 'line_short': None, 'deadline_s': None, 'why': "the recorder names deadline rule 'runtime_cap'"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 3, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 6, 'episode': 0, 'component': 'wind', 'level': 0, 'elapsed_s': 53.733333333333334, 'line_short': None, 'deadline_s': None, 'why': 'runtime cap record labelled [], episode wind level 0'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 2, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 8, 'episode': 0, 'component': 'current', 'level': 2, 'elapsed_s': 57.6, 'line_short': None, 'deadline_s': None, 'why': "runtime cap record labelled ['current_D1'], episode current level 2"}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5 (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2)); timeouts 8 (path line rule, in (0, deadline]: 0), off their own deadline / mislabelled / non-finite 1; probe (park / seek) ends at their own deadline by class calm / D1 / D2 [1, 1, 1] (missing []); training files 1 [{'timeouts_moved_to_terminated': 5, 'guard_extreme_time_rows': 5, 'guard_mismatches': 0, 'evidence_timeouts': 5, 'hold_ticks': 6, 'timeouts': 5, 'deadline_driven': 4, 'deadline_driven_d2': 2, 'line_short': 0}], problems []; D2 e.g. {'component': 'current', 'elapsed_s': 55.8, 'deadline_s': 55.8}; off e.g. [{'env': 8, 'episode': 0, 'component': 'current', 'level': 3, 'elapsed_s': 57.6, 'line_short': None, 'deadline_s': None, 'why': 'level 3'}]
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule runtime_cap, but the header's A11 state does not run it in ['mix_d2_evidence.jsonl'] (no A11 tiers5: the v-next runtime cap max(frozen deadline, first tick >= 1.2 x extreme time))
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}usage: test_check_mix_d2_smoke.py [-h] --task TASK --expect-tree SHA256
                                  --deadline-rule {a11_tiers5,runtime_cap}
                                  paths [paths ...]
test_check_mix_d2_smoke.py: error: the following arguments are required: --deadline-rule
ok
test_run20261210_02_path_line_rule_timeout_is_no_cap_timeout (__main__.CheckMixD2Smoke.test_run20261210_02_path_line_rule_timeout_is_no_cap_timeout)
RUN20261210-02 (4080 GPU smoke of 509098b): with USVBENCH_PATH_LINE_RULE=line90_2m, path_following ends an ... ok
test_gpt_r5_spawn_line_reads_physx_not_the_written_buffer (__main__.RecorderRules.test_gpt_r5_spawn_line_reads_physx_not_the_written_buffer)
GPT r5 reproduction on the stub: the articulation data buffer echoes the requested height (as Isaac Lab ... ok
test_publication_counts_are_keyed_by_episode (__main__.RecorderRules.test_publication_counts_are_keyed_by_episode)
GPT r3 item 3: r2 keyed publication counts by id(row) (a reusable object id); one SA row OBJECT reused ... ok
test_run20261210_02_episode_carries_the_line_rule_flag (__main__.RecorderRules.test_run20261210_02_episode_carries_the_line_rule_flag)
RUN20261210-02: the episode line carries the path oracle's line_short of that row (read before the reset); ... ok
test_run20261210_02_finding_a_header_and_deadline_come_from_the_env (__main__.RecorderRules.test_run20261210_02_finding_a_header_and_deadline_come_from_the_env)
RUN20261210-02 finding A: the header carries the env's A11 state and each episode the deadline that ended ... ok
test_window_includes_the_last_steps_termination (__main__.RecorderRules.test_window_includes_the_last_steps_termination)
GPT r3 item 4: the 20-step window closed before the 20th step's dones were known (r2). ... ok

----------------------------------------------------------------------
Ran 19 tests in 3.768s

OK

PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)
PASS E0 integrity: files 2; problems []
PASS E1 spawn_d2: D2 spawns 1 (|eta_f| >= 0.03 m: 1), bad 0; max |eta_f| 0.1 m; max |PhysX - predicted| 0.002000000000000006 m; realised Hs [0.24]; tolerances: PhysX step 0.010 m, filtered 1e-04 m, clearance max(0.05 m, 0.5 x Hs), Hs +-25 %
PASS E2 health_d2: D2 wave windows 1 (complete good 1), bad 0; max heave dev 0.01 m (limit 0.50), max tilt 5.0 deg (limit 35)
FAIL E3 timeout_d2: deadline rule a11_tiers5, but the header's A11 state does not run it in ['mix_d2_evidence.jsonl'] (A11 rw_terminal tiers5: the first control tick at or after the episode's extreme time (the real D02 path_following trainings, 42L2-44L2 and 42M2-44M2))
PASS E4 release_appearing: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'appearing', 'env': 4, 'episode': 0}
PASS E4 release_dynamic: dose-2 releases 1, nominal = ratio_2 x basis and handed to the publisher 1, same-episode end with the obstacle live after the release (tracked >= 1 interval after the release, re-published on a later tick and moved) 1; e.g. {'nominal_s': 6.0, 'expected_nominal_s': 6.0, 'ratio': 3.0, 'release_mode': 'trigger', 'component': 'dynamic', 'env': 3, 'episode': 0}
OVERALL FAIL (iceberg, tree abababababababababababababababababababababababababababababababab)

[exit 0]

$ python -B tasks\station_keeping\tests_journal\test_a11_station_keeping.py
test_progress_old_distance_term_out_phi_in (__main__.Decomposition.test_progress_old_distance_term_out_phi_in) ... ok
test_rule12_tracker_matches_the_vnext_twin (__main__.Decomposition.test_rule12_tracker_matches_the_vnext_twin)
Under the v-next referee the twin computes rule 1.2 itself: A11's settlement equals the twin's latched ... ok
test_window_charge (__main__.Decomposition.test_window_charge) ... ok
test_tiers_inside_spec_intervals_and_ordered (__main__.FiveTiers.test_tiers_inside_spec_intervals_and_ordered) ... ok
test_timer_clock_and_divisors (__main__.Observation.test_timer_clock_and_divisors) ... ok
test_carried_and_refused (__main__.Preflight.test_carried_and_refused) ... ok
test_same_trajectory_returns (__main__.TenVersusSixty.test_same_trajectory_returns) ... ok

----------------------------------------------------------------------
Ran 7 tests in 202.841s

OK

  station keeping progress: worst |diff - (gamma Phi' - Phi + d / scale)| 1.12e-06 over 900 ticks; largest |dPhi| 0.09096 = 1.000 x one tick of motion (no jump at the entry, p = 1 from there on)

  rule 1.2: A11 tracker codes [1, 3, 1, 3] = the v-next twin's verdicts [True, False, True, False] (decided at ['82.067', '52.383', '82.433', '22.400'] s)

  window charge: first at a + 20.000 s, last at a + 79.983 s, total 0.5000 (= 2 x 0.25 over 60 s)

  station keeping, BlueBoat, every reward switch on (10 Hz, 1/50, gamma vnext)
  trajectory             tier              code  PPO steps  return(raw) inside  terms(raw)
  on_time                on_time              1        831      50.311  True   prog -3.430 time 0.069 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  late                   late                 1        878      28.934  True   prog -3.527 time 0.171 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  stay                   safe_failure         3        905      -5.955  True   prog 0.000 time 2.000 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  left in window         safe_failure         3        332      -4.734  True   prog -1.327 time 0.070 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.001 dock 0.000
  astern 5 s             abnormal_timeout     3        888     -22.578  True   prog 0.000 time 2.000 obst 0.000 aste 0.011 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  spin                   abnormal_timeout     3        917     -23.278  True   prog 0.000 time 2.000 obst 0.000 aste 0.000 circ 0.932 offl 0.000 sk_w 0.000 dock 0.000
  out @30                dangerous            4          5     -59.950  True   prog 0.000 time 0.011 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000
  99% then out           dangerous            4        201     -57.957  True   prog -0.417 time 0.440 obst 0.000 aste 0.000 circ 0.000 offl 0.000 sk_w 0.000 dock 0.000

  B06 settings on WAM-V station keeping: gamma 0.9999051 (N = 2352), budget 22400 PPO steps = 2240 s per env

  station keeping, 10 Hz vs 60 Hz returns (raw): ['50.3114', '-59.8964', '-22.4996'] vs ['50.3114', '-59.8964', '-22.4996']; tiers ['on_time', 'dangerous', 'abnormal_timeout']; PPO steps [831, 11, 905] vs [4986, 61, 5430]

[exit 0]

$ python -B tasks\path_hazard\tests_journal\test_deadline_uncap_path_hazard.py
test_a11_tiers5_end (__main__.DeadlineUncapPathHazard.test_a11_tiers5_end)
tiers5 under v-next: the twin deadline = the first tick at or after the UNCAPPED extreme (> frozen); under ... ok
test_v1_unchanged (__main__.DeadlineUncapPathHazard.test_v1_unchanged) ... ok
test_vnext_runs_to_the_extreme_time_past_the_frozen_deadline (__main__.DeadlineUncapPathHazard.test_vnext_runs_to_the_extreme_time_past_the_frozen_deadline) ... ok

----------------------------------------------------------------------
Ran 3 tests in 726.529s

OK

  A11 tiers5, WAM-V current D4: v-next end 723.767 s (extreme 723.750, frozen 616.950); v1 end 616.950 s (capped)

  v1: frozen 616.950 s, ended at step 37017 with code 3

  v-next: frozen 616.950 s, extreme 723.750 s, runtime cap 868.517 s, env cap 1338.567 s; ended at step 52111 (868.517 s) with code 3

[exit 0]

$ python -B tasks\path_hazard\tests_journal\test_offline_e_continuity_t25.py
test_candidate_all_segments_is_continuous (__main__.OfflineContinuity.test_candidate_all_segments_is_continuous)
Candidate B (not applied): e = min over every segment (the distance to the whole route and its corridors) ... ok
test_candidate_current_or_previous_does_not_fix_it (__main__.OfflineContinuity.test_candidate_current_or_previous_does_not_fix_it)
Candidate A (not applied): e = min(current, previous segment) after the switch (the progress's own rule) ... ok
test_continuous_across_the_switch (__main__.OfflineContinuity.test_continuous_across_the_switch)
FINDING (reported, not fixed): e jumps at the referee's segment switch (up to R + the step). ... expected failure
test_continuous_within_a_segment (__main__.OfflineContinuity.test_continuous_within_a_segment) ... ok
test_legs_meet_at_w (__main__.OfflineContinuity.test_legs_meet_at_w) ... ok
test_swept_switch_both_ends_outside (__main__.OfflineContinuity.test_swept_switch_both_ends_outside)
A 10 mm step that crosses the gate circle with BOTH end points outside it: the referee switches on it (the ... ok
test_switch_jump_bounded_by_the_gate_radius (__main__.OfflineContinuity.test_switch_jump_bounded_by_the_gate_radius)
|de| at the switch <= R + the step (the swept step reaches within R of W). ... ok
test_switches_observed (__main__.OfflineContinuity.test_switches_observed)
Every path on a layout whose legs meet at W (d = 2, 3) passes the switch: the expected failure below then ... ok

----------------------------------------------------------------------
Ran 8 tests in 784.441s

OK (expected failures=1)

  candidate B min over every segment: continuous on every path

  candidate A min(current, previous): largest jump beyond the step at the switch 0.9900 m (no fix)

  largest jump beyond the step at the switch (current rule): 0.9900 m

  within the current segment: max |de| / ds = 1.000000 over 84 paths (tolerance 1 + 1e-9)

  swept switch with both ends outside the circle: e 0.0000000 -> 1.0000025 m

  largest e jumps at the referee's segment switch (theta, d, path, |de| m; R = 1.0 m):
    (0, 2.0, 'route line', 1.0)
    (0, 3.0, 'route line', 1.0)
    (0, 4.5, 'R-R legs', 1.0)
    (0, 4.5, 'route line', 1.0)
    (30, 3.0, 'route line', 1.0)
    (30, 4.5, 'route line', 1.0)
    (90, 4.5, 'route line', 1.0)
    (90, 4.5, 'offset +1', 1.0)

  paths that pass the referee's switch: 83 of 84

[exit 0]

~~~~
