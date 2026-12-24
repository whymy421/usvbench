# 05 移动水域训练改动

**验收 10/11，通过六项旧考试指纹。按停止规则交还审核。** 唯一失败是 `Frames.test_O1_new_spacing` 在 k=0 比较第 60 步的第三帧和第 0 步的第二帧时要求逐位相等。下文给出相同训练环境的实际船姿和读帧证据。

移动水域的三帧策略现在可选 `--a11-obs-frames-spacing 0p5_1p5`。两种船都读取 0.5 秒和 1.5 秒前的观测。训练计划、环境缓存、考试启动器和训练记录核对使用同一个间距选项。

## 本轮改动

| 工作树文件与行号 | 对应需求 | 改了什么、为什么 |
|---|---|---|
| `tasks/_shared/ppo_vnext_a11_terms.py:968–972,984–987` | O1、MW-P3 | 增加按间距选项和船型索引的秒数表。旧调用默认用船型表，两种选项都使用原有的控制周期换算和取整规则。 |
| `tasks/_shared/ppo_vnext_a11.py:162,167,172,191–193,277,330,427–428` | O1、MW-P3 | 将间距列入观测开关、环境开关及避障任务支持表。非默认间距要求三帧，已有三帧准入规则只允许移动水域。默认值 vessel 可用于旧配置。 |
| `scripts/ppo_vnext_a11.py:75,119,316–317,651` | O1、MW-P3、S-P3 | 训练命令接受两种间距。预检用选定间距计算偏移，记录秒数、控制步数及所选开关。原 configure 已逐项把开关写入环境。 |
| `tasks/hazard_nav/a11_hazard_nav.py:223–225` | O1、MW-P3、MW-P4 | 将计划选定的两个偏移交给原三帧缓存。沿用原缓存的逐行重置、首帧填充、重投影和读取顺序。 |
| `scripts/a11_eval_launch.py:64,257,298` | O1、MW-P3 | 考试启动器读取间距，省略时取 vessel，将选择传给策略输入构造，并写入考试配套记录。 |
| `scripts/a11_eval_policy_io.py:115–118,128,138,146,197,243–246,253,293,314,354,476,486,492,577` | O1、MW-P3、共享规则 7 | 追加可选参数，保持原位置参数顺序。把间距纳入训练计划读取、考试配置、观测记录、环境安装检查和训练/考试匹配。历史记录缺少字段时按 vessel 解释。两种设置虽然宽度相同，仍单独校验间距。 |
| `CHANGES_05_moving_water.md:1`、`CHANGES_05_moving_water_test_output.txt:1` | 00 Delivery | 保存改动、决策、每次运行的原始输出和退出状态。 |

## 沿用的决定

- MW-P1、M1、R3。上一轮共享实现已按六种扰动安排 20 局。每种各有一局 D1 和一局 D2，额外的一对逐块轮换，另有六局平静。障碍扰动只含突然出现类。沿用 `training_mixture.py:294,328,429` 的分配及 `train_journal_ppo.py:1122` 的预检。
- MW-P2。基础训练场景中的柱子继续运动，L1/L2 不参与 D1/D2 分档。保留 R3 已授权修改的旧混合测试，本轮没有修改测试断言。
- MW-P3、MW-P4。按每秒 60 个控制步换算，固定间距为 30/90 步，10 Hz 决策下为 5/15 个决策间隔。默认 BlueBoat 为 12/36 步，WAM-V 为 30/84 步。观测排列为 42 个基础值、启用时的 2 个时钟值、两组各 36 个历史值，带时钟时共 116 个值。
- P1、G1、A1、C1、R1。沿用已有的进度新高增量、三条线各首次通过加 5、共享平滑到达曲线和危险惩罚 80。验收按手算样例以及真实训练预检检查这些路径。
- R5。按原始字节核对指定的船体资产和两份裁判数据，三个 Git 对象哈希均与 HEAD 一致。所有本轮代码编辑使用 LF。验收目录保持只读，工作树未提交。

## 需要审核人裁定的验收条件

`test_accept_moving_water.py:72–87,106–115` 使用三帧、固定间距和 d1_d2 训练池。第 0 行从平静局开始，第 1 行从 D1 波浪局开始。验收的比较以“船停住，每步重投影相同”为前提。对同一组输入作只读观测，结果如下。

| 实测量 | 第 0 行 | 第 1 行 |
|---|---:|---:|
| 第 60 步的回合步数 | 60 | 60 |
| 第 0 到第 60 步的估计位置变化 | (0, 0) | (0, 0) |
| 用于重投影的船首角变化（弧度） | 0 | −3.8418073167179045 × 10⁻⁸ |
| 第 60 步第三帧与第 0 步第二帧的最大绝对差 | 0 | 2.9802322387695312 × 10⁻⁸ |

两行都读到第 0 步的原始射线，射线数据逐位相等。两次首帧填充对应两个环境各重置一次；漏读总数为零。进一步只运行一步，已能复现同样的差值。波浪出生逻辑 `tasks/_shared/conditions/wave_spawn.py:120–124` 按水面法线设定横摇和纵摇。第 1 行在重置时的姿态四元数含非零横向分量；`tasks/hazard_nav/test_a11_curriculum_t17.py:97–103` 中的脚本每一步都写入纯航向四元数，清掉这两个分量。实际送入重投影的船首向量第一分量因此从 −0.7645635604858398 变成 −0.7645636200904846。

`RayFrames.observe` 按 MW-P4 读首帧，再按当前船姿重投影。即使两次读同一帧，在这两个实际不同的姿态下也不能保证输出逐位相等。请审核人裁定是否让这个逐位比较的专用用例保持重置时的完整船姿，同时继续用独立的 M1 和 200 步验收覆盖真实混合训练。当前按原规则执行，未更改抽样、波浪、停船脚本、重投影或验收文件。

## 已验证的结果

- 验收训练环境完成 200 个控制步，发生一次回合结束，观测宽度为 116。进度、三条线首次付款、平滑到达、碰撞 80、间距准入、考试配置和基础移动柱测试均通过。
- 混合验收共取 15360 局。其中平静 4608、D1 5376、D2 5376，每个 20 局整块恰有 6/7/7 局。六种扰动各 1792 局，包含突然出现障碍，动态障碍分配为零。
- 六项旧考试指纹逐项匹配。仓库原三帧测试 16/16 通过，包括真实 CPU 环境的观测宽度、重置和重投影。另对 WAM-V 的真实预检作交叉检查，旧计划去掉新字段时读作 vessel，得到 30/84 步；固定选项得到 30/90 步。两种训练/考试不匹配的方向均按间距拒绝。
- 扩展回归中，`test_dock_pilot_20261201.py:22` 导入时缺少 gymnasium；`test_dock_t20_20261202.py:172` 要求任务表版本 v16，当前为 v19；`test_a11_circling_route_end.py` 的四个用例缺少 circle_record_L。前几轮日志已记录相同问题。本轮保留原测试。泊船版本测试还输出了 Windows 临时日志文件被占用的清理信息。

## CPU 测试原始输出

共执行 43 次，含两份外部验收、38 份仓库测试及三次定位检查。仓库测试中 35 份通过，三份旧问题见上文；外部验收中移动水域 10/11、旧考试六项指纹匹配。三次定位检查均正常退出。以下命令和退出码之间为每次运行合并的标准输出、标准错误。CPU 运行使用 python -B、USVB_TREE 指向本工作树。前两份验收与仓库测试均在独立进程按文件执行。

~~~~text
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
Ran 19 tests in 3.495s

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
Ran 28 tests in 22.878s

OK

[exit 0]

$ python -B tasks\_shared\test_a11_vnext_stage3_terms.py
test_spec_13_5 (__main__.Astern.test_spec_13_5) ... ok
test_tensor_equals_reference (__main__.Astern.test_tensor_equals_reference) ... ok
test_each_term_at_most_its_cap_spec_13_7 (__main__.Caps.test_each_term_at_most_its_cap_spec_13_7) ... ok
test_offline (__main__.Caps.test_offline) ... ok
test_sk_window_and_dock_entry_spec_11 (__main__.Caps.test_sk_window_and_dock_entry_spec_11) ... ok
test_excluded_rows (__main__.Circle.test_excluded_rows) ... ok
test_spec_13_6 (__main__.Circle.test_spec_13_6) ... ok
test_switch_table (__main__.Constants.test_switch_table) ... ok
test_vessel_constants_match_spec_1_and_15 (__main__.Constants.test_vessel_constants_match_spec_1_and_15) ... ok
test_divisors_and_features (__main__.Observation.test_divisors_and_features) ... ok
test_sk_timer (__main__.Observation.test_sk_timer) ... ok
test_clearance_equals_journal_kernel (__main__.Obstacle.test_clearance_equals_journal_kernel) ... ok
test_contact_time_edge_cases (__main__.Obstacle.test_contact_time_edge_cases) ... ok
test_contact_time_vs_brute_force (__main__.Obstacle.test_contact_time_vs_brute_force) ... ok
test_first_hit_mask_matches_ray_kernel (__main__.Obstacle.test_first_hit_mask_matches_ray_kernel) ... ok
test_intensities_spec_5_2 (__main__.Obstacle.test_intensities_spec_5_2) ... ok
test_max_not_sum_and_detection (__main__.Obstacle.test_max_not_sum_and_detection) ... ok
test_tiers_inside_spec_4_intervals (__main__.Ordering.test_tiers_inside_spec_4_intervals) ... ok
test_clawback_and_telescoping_spec_3 (__main__.Progress.test_clawback_and_telescoping_spec_3) ... ok
test_fallback_holds_phi_no_jump (__main__.Progress.test_fallback_holds_phi_no_jump) ... ok
test_fraction_clipped_spec_16_1 (__main__.Progress.test_fraction_clipped_spec_16_1) ... ok
test_hold_merge_equals_one_ppo_step_spec_6 (__main__.Progress.test_hold_merge_equals_one_ppo_step_spec_6)
6 ticks merged with gamma_tick^j = one PPO step's gamma Phi(end) - Phi(start) (10 Hz vs 60 Hz, formula ... ok

----------------------------------------------------------------------
Ran 22 tests in 29.123s

OK

  formula-level returns: on_time (slowest) 50.41, late (fastest) 27.85, late (slowest) 22.73, safe failure (stops at 90 %) -10.56, abnormal (90 %) -27.20, dangerous (last tick, 99 %) -57.86

[exit 0]

$ python -B ..\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_old_exam_fingerprints.py
test_six_old_tasks (__main__.OldExamFingerprints.test_six_old_tasks) ... ok

----------------------------------------------------------------------
Ran 1 test in 75.150s

OK

  docking ('c7a9b212d79e64d2f423b49c05a9b1b966cea10955d355928a197dc8bdb406e7', 600, 15, 46)

  path_following ('c25baefb2b259b8bd0eedd91a9d7845bf0c59ae5e49767423bffb73f43dbc14d', 600, 15, 45)

  iceberg ('fba18590c5a1b1b020e5d622f08e98e8a4f2439d429d5672d5d3f7942f2aeefd', 600, 5, 44)

  ring ('710409a8539165aa69d9507d2ac9d59ec6d0cb309ac7f8c807d889ccba72828e', 600, 2, 44)

  forced_crossing ('188383eb391b3a5378f77424c5c294bfe257fa56ed8ed01cb56e4788d33fe7c3', 600, 2, 44)

  reach ('20faa0572b64a175c4e91ede4b1c828d695bef4047533d4b3258df722acd594c', 600, 1, 44)

[exit 0]

$ python -B tasks\docking\test_a11_eval_docking.py
test_10hz_clock_speed_divisor (__main__.EvalObservation.test_10hz_clock_speed_divisor) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-batlvgoz\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-batlvgoz\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 45 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 45 observation numbers, the evaluation builds 46; checkpoint value takes 45 observation numbers, the evaluation builds 46
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-batlvgoz\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 46 observation numbers, the training run trained with 47 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 47 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 46; checkpoint value takes 47 observation numbers, the evaluation builds 46
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-batlvgoz\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-batlvgoz\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 48 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 46; checkpoint value takes 48 observation numbers, the evaluation builds 46
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-batlvgoz\run: obs_speed_norm: the evaluation builds 'fixed2', the training run 'vessel_top'
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 5 tests in 42.717s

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
   "obs_frames_spacing": "vessel",
   "obs_line": "off",
   "obs_sk_timer": "off",
   "obs_speed_norm": "vessel_top",
   "obs_yawrate_norm": "fixed"
  }
 },
 "refused": {
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-batlvgoz\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-batlvgoz\\stranger.pt (sha256 2c3dd8c17d6c143bf77fa8b3765b29c0c835d88c0de24d19da830c66320d2a98) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 45 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 45 observation numbers, the evaluation builds 46; checkpoint value takes 45 observation numbers, the evaluation builds 46",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-batlvgoz\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-batlvgoz\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-batlvgoz\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-batlvgoz\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 48 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 46; checkpoint value takes 48 observation numbers, the evaluation builds 46",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-batlvgoz\\run: obs_speed_norm: the evaluation builds 'fixed2', the training run 'vessel_top'",
  "task differs from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-batlvgoz\\run: obs_dim: the evaluation builds 44, the training run 46; task: the evaluation runs 'journal:reach', the training run trained 'docking'",
  "trained width the env does not give": "install: the evaluation built 46 observation numbers, the training run trained with 47 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 47 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 46; checkpoint value takes"
 },
 "task": "journal:docking",
 "trained_obs_dim": 46
}

  {"steps": 200, "task": "journal:docking", "tensors_compared": 1001}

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
Ran 6 tests in 100.618s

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
Ran 4 tests in 0.007s

FAILED (errors=4)

[exit 1]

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
test_launcher_against_the_training_run (__main__.Evaluation.test_launcher_against_the_training_run) ... [a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-qyxe3osc\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-qyxe3osc\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 48 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 49; checkpoint value takes 48 observation numbers, the evaluation builds 49
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-qyxe3osc\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 49 observation numbers, the training run trained with 50 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 50 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 49; checkpoint value takes 50 observation numbers, the evaluation builds 49
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-qyxe3osc\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-qyxe3osc\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 51 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 51 observation numbers, the evaluation builds 49; checkpoint value takes 51 observation numbers, the evaluation builds 49
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-qyxe3osc\run: obs_dock_motion: the evaluation builds 'off', the training run 'on'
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
 "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-qyxe3osc\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-qyxe3osc\\stranger.pt (sha256 683e61c6e388b69c22bb9a84fc7375ee4d0a1a5a0b1ef7043b0a214cd038ab93) is not a checkpoint of the training record",
 "checkpoint of another width": "install: checkpoint policy takes 48 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 49; checkpoint value takes 48 observation numbers, the evaluation builds 49",
 "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-qyxe3osc\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-qyxe3osc\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-qyxe3osc\\run_running (no t",
 "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-qyxe3osc\\run_broken is missing or differs from the training record's log digest",
 "running run, checkpoint of another width": "install: checkpoint policy takes 51 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 51 observation numbers, the evaluation builds 49; checkpoint value takes 51 observation numbers, the evaluation builds 49",
 "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-qyxe3osc\\run: obs_dock_motion: the evaluation builds 'off', the training run 'on'",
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
Ran 25 tests in 68.214s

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

$ python -B tasks\hazard_nav\test_a11_obs_frames.py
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
Ran 16 tests in 218.543s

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
Ran 24 tests in 98.680s

OK

[exit 0]

$ python -B tasks\harbor_mission\test_a11_eval_harbour.py
test_10hz_clock_divisors (__main__.EvalObservation.test_10hz_clock_divisors) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-o48tludy\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-o48tludy\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 50 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 51; checkpoint value takes 50 observation numbers, the evaluation builds 51
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-o48tludy\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 51 observation numbers, the training run trained with 52 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 52 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 52 observation numbers, the evaluation builds 51; checkpoint value takes 52 observation numbers, the evaluation builds 51
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-o48tludy\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-o48tludy\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 53 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 53 observation numbers, the evaluation builds 51; checkpoint value takes 53 observation numbers, the evaluation builds 51
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-o48tludy\run: obs_yawrate_norm: the evaluation builds 'fixed', the training run 'vessel_rmax'
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 5 tests in 101.316s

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
   "obs_frames_spacing": "vessel",
   "obs_line": "off",
   "obs_sk_timer": "off",
   "obs_speed_norm": "vessel_top",
   "obs_yawrate_norm": "vessel_rmax"
  }
 },
 "refused": {
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-o48tludy\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-o48tludy\\stranger.pt (sha256 a1ccd0e3f1350633e59f10ef70eacc29ee26d484da2b2e0c73d7a06fd4d1ecd2) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 50 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 51; checkpoint value takes 50 observation numbers, the evaluation builds 51",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-o48tludy\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-o48tludy\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-o48tludy\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-o48tludy\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 53 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 53 observation numbers, the evaluation builds 51; checkpoint value takes 53 observation numbers, the evaluation builds 51",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-o48tludy\\run: obs_yawrate_norm: the evaluation builds 'fixed', the training run 'vessel_rmax'",
  "task differs from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-o48tludy\\run: obs_dim: the evaluation builds 44, the training run 51; task: the evaluation runs 'journal:reach', the training run trained 'harbour_mission'",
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
[A11-VALIDATION] {"index": 0, "timestep": 2, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 4.464, "wall_with_resets_s": 4.522, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 4.522, "wall_share": 0.9696, "validation_over_training": 31.8775, "errors": 0}
[A11-VALIDATION] {"index": 1, "timestep": 4, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": true, "streak": 1, "promoted": false, "wall_s": 4.549, "wall_with_resets_s": 4.622, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 9.144, "wall_share": 0.9792, "validation_over_training": 47.0612, "errors": 0}
[A11-VALIDATION] {"index": 2, "timestep": 6, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": true, "streak": 2, "promoted": true, "wall_s": 4.641, "wall_with_resets_s": 4.698, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 13.842, "wall_share": 0.9819, "validation_over_training": 54.2597, "errors": 0}
[A11-VALIDATION] {"index": 3, "timestep": 8, "stage": 1, "kind": "easy_2s_outside_mouth", "successes": 4, "episodes": 4, "passed": true, "streak": 1, "promoted": false, "wall_s": 4.833, "wall_with_resets_s": 4.897, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 18.739, "wall_share": 0.9808, "validation_over_training": 51.136, "errors": 0}
ok
test_pause_on_a_natural_end_balances_the_ledger (__main__.ValidationArena.test_pause_on_a_natural_end_balances_the_ledger)
T-20 review: a row that ends on the pause step was auto-reset into a new training episode before the pause; ... 
  docking validation records: [{'stage': 0, 'kind': 'inside_berth', 'episodes': 4, 'successes': 4, 'passed': False, 'streak': 0, 'promoted': False}, {'stage': 0, 'kind': 'inside_berth', 'episodes': 4, 'successes': 4, 'passed': True, 'streak': 1, 'promoted': False}, {'stage': 0, 'kind': 'inside_berth', 'episodes': 4, 'successes': 4, 'passed': True, 'streak': 2, 'promoted': True}, {'stage': 1, 'kind': 'easy_2s_outside_mouth', 'episodes': 4, 'successes': 4, 'passed': True, 'streak': 1, 'promoted': False}]
  gate wall per validation (CPU stub, s): [4.522, 4.622, 4.698, 4.897]
[DOCK-CURR] mode inside5 stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3, 'mid_5s_outside_mouth': 0}
[A11-VALIDATION] {"index": 0, "timestep": 80, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 4.699, "wall_with_resets_s": 4.773, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 4.773, "wall_share": 0.5048, "validation_over_training": 1.0193, "errors": 0}
Exception ignored in: <finalize object at 0x1a8e7b0dda0; dead>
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
PermissionError: [WinError 32] 另一个程序正在使用此文件，进程无法访问。: '<LOCAL>/AppData\\Local\\Temp\\a11p2-test-4z34o3yv\\progress.log'
ok
test_time_limit_full_route (__main__.ValidationArena.test_time_limit_full_route)
Supplement 2: limit = 1.5 x the FULL route's standard time at every stage (no remaining-route shrink); a ... 
  ledger after a pause on a natural end (4 of 4 rows; fixture resets before: 4): {'started': 16, 'finished': 4, 'cut': 4, 'cut_fresh': 4, 'in_flight': 4, 'balanced': False}
[DOCK-CURR] mode inside5 stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3, 'mid_5s_outside_mouth': 0}

  docking validation time limits (s): [22.09, 22.47, 22.28, 21.99] (standard [14.72, 14.98, 14.85, 14.66])
[A11-VALIDATION] {"index": 0, "timestep": 2, "stage": 0, "kind": "inside_berth", "successes": 0, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 0.139, "wall_with_resets_s": 0.206, "simulated_s": 0.2, "stopped_early": null, "undecided": 0, "over_time_limit": 4, "wall_total_s": 0.206, "wall_share": 0.592, "validation_over_training": 1.4508, "errors": 0}
Exception ignored in: <finalize object at 0x1a8e9403c80; dead>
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
PermissionError: [WinError 32] 另一个程序正在使用此文件，进程无法访问。: '<LOCAL>/AppData\\Local\\Temp\\a11p2-test-dskjlukr\\progress.log'
ok
test_training_never_promotes_under_validation (__main__.ValidationArena.test_training_never_promotes_under_validation) ... [DOCK-CURR] mode inside5 stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1, 'mid_5s_outside_mouth': 0}
ok
test_book_rule_is_dockings (__main__.ValidationRules.test_book_rule_is_dockings) ... ok
test_diag_start_refused_in_training (__main__.ValidationRules.test_diag_start_refused_in_training) ... ok
test_exactly_64_rows (__main__.ValidationRules.test_exactly_64_rows) ... ok
test_ledger_in_flight_without_state_n (__main__.ValidationRules.test_ledger_in_flight_without_state_n)
hazard_nav (T-17) keeps no state.n: the rows in flight come from the env's num_envs. ... ok
test_rule_texts_follow_the_run (__main__.ValidationRules.test_rule_texts_follow_the_run) ... <LOCAL>/Python313\Lib\ast.py:50: ResourceWarning: unclosed file <_io.TextIOWrapper name='<LOCAL>/AppData\\Local\\Temp\\a11p2-test-4z34o3yv\\progress.log' mode='a' encoding='ascii'>
  return compile(source, filename, mode, flags,
ResourceWarning: Enable tracemalloc to get the object allocation traceback
<LOCAL>/Python313\Lib\ast.py:50: ResourceWarning: unclosed file <_io.TextIOWrapper name='<LOCAL>/AppData\\Local\\Temp\\a11p2-test-dskjlukr\\progress.log' mode='a' encoding='ascii'>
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
Ran 30 tests in 199.237s

FAILED (failures=1)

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
Ran 8 tests in 45.794s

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
Ran 5 tests in 232.230s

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

$ python -B tasks\hazard_nav\test_a11_astern_refund.py
test_refusal_without_the_tick_discount (__main__.EnvNeedsTheDiscount.test_refusal_without_the_tick_discount) ... ok
test_refund_cancels_the_discounted_charges (__main__.Formula.test_refund_cancels_the_discounted_charges) ... ok
test_rates (__main__.TenVersusSixty.test_rates) ... ok
test_tiers_intervals_order_and_failure_equals_off (__main__.TiersAndSwitchOff.test_tiers_intervals_order_and_failure_equals_off) ... ok

----------------------------------------------------------------------
Ran 4 tests in 61.033s

OK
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

  10 Hz event on ['39.6481', '-6.5529', '-24.7464', '-58.1418'] / off ['56.4894', '-6.5529', '-24.7464', '-58.1418']; 60 Hz event on ['39.6481', '-6.5529', '-24.7464', '-58.1418'] / off ['56.4894', '-6.5529', '-24.7464', '-58.1418']; tiers ['on_time', 'safe_failure', 'abnormal_timeout', 'dangerous']
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  spec 17 item 8 (reach BlueBoat, every new term, 10 Hz, gamma vnext 0.99951003, from the PPO feed):
  trajectory                         tier               event on  event off      diff  spec-4 interval  inside  charged  refunded  paid
  on_time                            on_time             57.6987    57.6987   0.00000  [  37.0,   60.0]  True     0.000  False     0.000
  on_time+astern 3.5 s               on_time             39.6337    56.3890 -16.75525  [  37.0,   60.0]  True    17.006  False     0.000
  late                               late                31.3907    31.3907   0.00000  [  17.0,   35.0]  True     0.000  False     0.000
  late+astern 3.5 s                  late                14.6357    31.1905 -16.55479  [  17.0,   35.0]  False   16.802  False     0.000
  safe (stay)                        safe_failure        -6.4910    -6.4910   0.00000  [ -16.0,   -4.0]  True     0.000  True      0.000
  safe (2.9+0.2+2.9)                 safe_failure        -6.5330    -6.5330  -0.00000  [ -16.0,   -4.0]  True    26.941  True     29.012
  abnormal (astern 5 s)              abnormal_timeout   -24.6362   -24.6362  -0.00000  [ -36.0,  -20.0]  True    22.722  True     24.637
  dangerous (out@30)                 dangerous          -59.9099   -59.9099   0.00000  [ -71.0,  -48.0]  True     0.000  True      0.000
  dangerous (astern 4.5 s, out@600)  dangerous          -58.1680   -58.1680  -0.00000  [ -71.0,  -48.0]  True    20.811  True     21.514
  safe (2.9+0.2+2.9)                 undiscounted sum on - off: 2.07454 (the carried refund repays the discount too)
  abnormal (astern 5 s)              undiscounted sum on - off: 1.91093 (the carried refund repays the discount too)
  dangerous (astern 4.5 s, out@600)  undiscounted sum on - off: 0.69519 (the carried refund repays the discount too)

[exit 0]

$ python -B tasks\hazard_nav\test_a11_obstacle_hint.py
test_no_obstacle_near_is_bit_identical (__main__.EnvDecomposition.test_no_obstacle_near_is_bit_identical)
reach (no obstacle at all): hint1 on top of tiers5 = tiers5 alone, bit for bit (the old ray-log term is 0 ... ok
test_scatter_straight_at_the_pillar (__main__.EnvDecomposition.test_scatter_straight_at_the_pillar)
hint1 vs tiers5 alone, same scripted run into the blocking pillar: per tick the difference is the old ... ok
test_tiers (__main__.FiveTiersHint.test_tiers) ... ok
test_constants_and_switch (__main__.Formula.test_constants_and_switch) ... ok
test_encounters_reset_and_cap (__main__.Formula.test_encounters_reset_and_cap) ... ok
test_intensity (__main__.Formula.test_intensity) ... ok
test_tensor_equals_reference (__main__.Formula.test_tensor_equals_reference) ... ok
test_vessel_invariance (__main__.Formula.test_vessel_invariance)
The same clearance / L series pays the same on both vessels (everything in hull lengths). ... ok
test_same_trajectory (__main__.TenVersusSixtyHint.test_same_trajectory)
Same trajectories at 10 Hz and 60 Hz (gamma vnext at each rate): the episode hint totals are equal (the env ... ok

----------------------------------------------------------------------
Ran 9 tests in 45.257s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  hint1 on scatter (2 m/s straight at the pillar): 475 ticks, first charge 0.30 s before contact, total 0.750 (P x peak h, peak h 1.000), worst |diff - want| 1.85e-09, terminal -60
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  hint1, every stage-3 reward switch on (10 Hz, 1/50, gamma vnext):
    on_time           code 1 return   57.699  [  37.0,   60.0]  obstacle 0.0000
    late              code 1 return   31.481  [  17.0,   35.0]  obstacle 0.0000
    safe_failure      code 3 return   -6.468  [ -16.0,   -4.0]  obstacle 0.0000
    abnormal_timeout  code 3 return  -24.597  [ -36.0,  -20.0]  obstacle 0.0000
    dangerous         code 4 return  -59.913  [ -71.0,  -48.0]  obstacle 0.0000
    dangerous         code 4 return  -58.363  [ -71.0,  -48.0]  obstacle 0.0000
    abnormal_timeout  code 3 return  -25.231  [ -36.0,  -20.0]  obstacle 0.0000
    dangerous         code 2 return  -60.125  [ -71.0,  -48.0]  obstacle 0.7500
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  hint1 10 Hz vs 60 Hz: hint totals [0.75, 0.7500000000000001] vs [0.75, 0.7500000000000001]; returns ['-60.1247', '-59.6956'] vs ['-60.1247', '-59.6956']; tiers ['dangerous', 'dangerous']

[exit 0]

$ python -B ..\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_moving_water.py
test_C1_default_and_refusal (__main__.Crash.test_C1_default_and_refusal) ... ok
test_O1_exam_carries_the_spacing (__main__.Frames.test_O1_exam_carries_the_spacing) ... ok
test_O1_new_spacing (__main__.Frames.test_O1_new_spacing) ... FAIL
test_O1_old_spacing_unchanged (__main__.Frames.test_O1_old_spacing_unchanged)
Without the new switch: BlueBoat 0.2 / 0.6 s = 12 / 36 ticks, as at 58a23b8 (this test passes there). ... ok
test_O1_refusals (__main__.Frames.test_O1_refusals) ... ok
test_M1_appearing_only_30_35_35 (__main__.Mix.test_M1_appearing_only_30_35_35) ... ok
test_94246e4_mover_test_passes (__main__.MoversStillMove.test_94246e4_mover_test_passes) ... ok
test_A1_new_family_smoothed (__main__.Reward.test_A1_new_family_smoothed) ... ok
test_G1_lines_single_ticks (__main__.Reward.test_G1_lines_single_ticks) ... ok
test_P1_progress_single_ticks (__main__.Reward.test_P1_progress_single_ticks) ... ok
test_200_ticks (__main__.Rollout.test_200_ticks) ... ok

======================================================================
FAIL: test_O1_new_spacing (__main__.Frames.test_O1_new_spacing)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_moving_water.py", line 115, in test_O1_new_spacing
    self.check_shift(obs, 30, 90, 200)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_moving_water.py", line 87, in check_shift
    self.assertTrue(torch.equal(obs[k + shift][:, SLOT3], obs[k][:, SLOT2]), k)
    ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: False is not true : 0

----------------------------------------------------------------------
Ran 11 tests in 564.561s

FAILED (failures=1)
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  moving water d1_d2 schedule: block 20, families {'calm': 4608, 'perception': 1792, 'waves': 1792, 'current': 1792, 'appearing': 1792, 'wind': 1792, 'actuator': 1792}, levels {0: 4608, 1: 5376, 2: 5376}

  test_train_mbv2_d0_movers.py rc 0: ['OK']
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  moving water rollout: {'ticks': 200, 'episode_ends': 1, 'obs_dim': 116}

[exit 1]

$ python -B tasks\hazard_nav\test_a11_obstacle_hint2.py
test_no_obstacle_near_is_bit_identical (__main__.EnvDecomposition.test_no_obstacle_near_is_bit_identical) ... ok
test_straight_at_the_pillar (__main__.EnvDecomposition.test_straight_at_the_pillar) ... ok
test_summary_names_the_rule (__main__.EnvDecomposition.test_summary_names_the_rule) ... ok
test_weaving_approach_reads_the_yaw_rate (__main__.EnvDecomposition.test_weaving_approach_reads_the_yaw_rate) ... ok
test_tiers (__main__.FiveTiersHint2.test_tiers) ... ok
test_constants_are_the_calibration_ones (__main__.Formula.test_constants_are_the_calibration_ones)
tau0 = t_stop (manoeuvre table stop_s at top speed) = oh_lib VES t_stop of the calibration. ... ok
test_hand_cases (__main__.Formula.test_hand_cases)
BlueBoat at 2 m/s straight at a disk ahead; abeam disk passed at speed (not closing); turning in place ... ok
test_payment_tensor_equals_reference (__main__.Formula.test_payment_tensor_equals_reference) ... ok
test_switch_tables (__main__.Formula.test_switch_tables) ... ok
test_tensor_equals_reference_random_geometry (__main__.Formula.test_tensor_equals_reference_random_geometry) ... ok
test_time_intensity (__main__.Formula.test_time_intensity) ... ok
test_same_trajectory (__main__.TenVersusSixtyHint2.test_same_trajectory)
Same trajectories at 10 Hz and 60 Hz (gamma vnext at each rate): the episode hint totals are equal (the env ... ok

----------------------------------------------------------------------
Ran 12 tests in 53.222s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  hint2 on scatter (2 m/s straight at the pillar): 474 ticks before contact, first charge 0.82 s before contact (hint1 on the same run 0.30 s), charged before the contact tick 0.743 (time-zone-led 0.743), worst |diff - want| 9.11e-10, tau rel err 6.4e-16
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  hint2 weaving approach (1.5 m/s, yaw 0.5 sin 1.5 t): 632 ticks, code 2, charged 0.744, worst diff 9.13e-10
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  hint2, every stage-3 reward switch on (10 Hz, 1/50, gamma vnext):
    on_time           code 1 return   57.699  [  37.0,   60.0]  obstacle 0.0000
    late              code 1 return   31.481  [  17.0,   35.0]  obstacle 0.0000
    safe_failure      code 3 return   -6.468  [ -16.0,   -4.0]  obstacle 0.0000
    abnormal_timeout  code 3 return  -24.597  [ -36.0,  -20.0]  obstacle 0.0000
    dangerous         code 4 return  -59.913  [ -71.0,  -48.0]  obstacle 0.0000
    dangerous         code 4 return  -58.363  [ -71.0,  -48.0]  obstacle 0.0000
    abnormal_timeout  code 3 return  -25.231  [ -36.0,  -20.0]  obstacle 0.0000
    dangerous         code 2 return  -60.125  [ -71.0,  -48.0]  obstacle 0.7500
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  hint2 10 Hz vs 60 Hz: hint totals [0.7500000000000001, 0.7500000000000002] vs [0.7500000000000001, 0.7500000000000002]; returns ['-60.1250', '-59.6957'] vs ['-60.1250', '-59.6957']; tiers ['dangerous', 'dangerous']

[exit 0]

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
test_fallback_to_formal_is_full (__main__.Resets.test_fallback_to_formal_is_full) ... <LOCAL>/Python313\Lib\tempfile.py:941: ResourceWarning: Implicitly cleaning up <TemporaryDirectory '<LOCAL>/AppData\\Local\\Temp\\a11-test-zabdx4lm'>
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
[A11-VALIDATION] {"index": 0, "timestep": 1, "stage": 0, "kind": "easy", "successes": 1, "episodes": 4, "passed": true, "streak": 1, "promoted": false, "wall_s": 0.948, "wall_with_resets_s": 1.037, "simulated_s": 2.0, "stopped_early": "passed", "undecided": 3, "over_time_limit": 0, "wall_total_s": 1.037, "wall_share": 0.8888, "validation_over_training": 7.9965, "errors": 0}
ok
test_screen_skips_without_training_successes (__main__.Supplement3.test_screen_skips_without_training_successes) ... 
  early stop: {"successes": 1, "stopped_early": "passed", "undecided": 3, "tiers": {"on_time": 1, "undecided": 3}, "simulated_s": 2.0}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[A11-VALIDATION] screened out {"timestep": 1, "stage": 0, "kind": "easy", "training_episodes": 0, "training_successes": 0, "screen_min": 16, "validate": false, "validated": false}
ok
test_three_tables_and_reasons (__main__.Tables.test_three_tables_and_reasons) ... <LOCAL>/Python313\Lib\tempfile.py:941: ResourceWarning: Implicitly cleaning up <TemporaryDirectory '<LOCAL>/AppData\\Local\\Temp\\a11-test-x6yzjf0a'>
  _warnings.warn(warn_message, ResourceWarning)
ok
test_monitor_triggers_the_pause (__main__.ValidationPause.test_monitor_triggers_the_pause) ... 
  tables: curriculum / curriculum_promote_on in CARRIES['hazard_nav'], the trainer CLI and the evaluation's training-only list; 8 refusals with their reasons
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[A11-VALIDATION] {"index": 0, "timestep": 3, "stage": 0, "kind": "easy", "successes": 0, "episodes": 2, "passed": false, "streak": 0, "promoted": false, "wall_s": 7.66, "wall_with_resets_s": 8.375, "simulated_s": 17.5, "stopped_early": null, "undecided": 0, "over_time_limit": 2, "wall_total_s": 8.375, "wall_share": 0.9078, "validation_over_training": 9.843, "errors": 0}
[A11-VALIDATION] {"index": 1, "timestep": 6, "stage": 0, "kind": "easy", "successes": 0, "episodes": 2, "passed": false, "streak": 0, "promoted": false, "wall_s": 9.91, "wall_with_resets_s": 10.672, "simulated_s": 22.7, "stopped_early": null, "undecided": 0, "over_time_limit": 2, "wall_total_s": 19.047, "wall_share": 0.951, "validation_over_training": 19.4286, "errors": 0}
ok
test_pause_cut_and_books (__main__.ValidationPause.test_pause_cut_and_books) ... [WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[A11-VALIDATION] {"index": 0, "timestep": 2, "stage": 0, "kind": "easy", "successes": 0, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 2.495, "wall_with_resets_s": 2.596, "simulated_s": 5.4, "stopped_early": null, "undecided": 0, "over_time_limit": 4, "wall_total_s": 2.596, "wall_share": 0.9298, "validation_over_training": 13.2367, "errors": 0}
ok
test_referee_tier_vs_promotion_success (__main__.ValidationRecordTiers.test_referee_tier_vs_promotion_success)
T-17 GPT review: 'tiers' / on_time are the referee's; a success past the validation time limit keeps its ... ok
test_reserve_of_selection_used_by_nothing_else (__main__.ValidationSeedGuard.test_reserve_of_selection_used_by_nothing_else)
大脑 2026-12-01: VALIDATION_SEED is a reserve of the registry's selection namespace and equals no seed ... ok

----------------------------------------------------------------------
Ran 19 tests in 106.820s

OK

  validation pause: record {"stage": 0, "kind": "easy", "episodes": 4, "successes": 0, "tiers": {"over_time_limit": 4}, "passed": false, "seed": 11003}

  validation seed 11003: the registry's only entry with it is {'id': 'selection-03', 'seed': 11003, 'role': 'reserve'} (role reserve)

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
Ran 8 tests in 167.548s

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
Ran 8 tests in 134.778s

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
Ran 7 tests in 437.350s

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

$ python -B tasks\hazard_nav\test_a11_vnext_stage2.py
test_a11_run_requires_its_policy_io (__main__.CheckpointSelection.test_a11_run_requires_its_policy_io) ... ppo_checkpoint_eval: REFUSED: certificate <LOCAL>/AppData\Local\Temp\a11sel-ktpv0454\cert_321.json has no A11 evaluation sidecar cert_321.json.a11_eval.json
ok
test_run_without_a11_block_is_unchanged (__main__.CheckpointSelection.test_run_without_a11_block_is_unchanged) ... ok
test_circling_is_the_abnormal_tier (__main__.Circling.test_circling_is_the_abnormal_tier)
tiers5: spinning in place until the extreme time -> abnormal timeout (-25), not a safe failure; ... ok
test_env_stepper_equals_reference (__main__.Circling.test_env_stepper_equals_reference) ... ok
test_reference_rules (__main__.Circling.test_reference_rules) ... ok
test_configure_cfg (__main__.EvalPolicyIO.test_configure_cfg) ... ok
test_constants_match_the_trainer (__main__.EvalPolicyIO.test_constants_match_the_trainer) ... ok
test_eval_hold_equals_the_training_step_hold (__main__.EvalPolicyIO.test_eval_hold_equals_the_training_step_hold)
The commands the env applies, tick by tick, and the observation the policy decides on are identical ... ok
test_launcher_end_to_end_and_certificate_check (__main__.EvalPolicyIO.test_launcher_end_to_end_and_certificate_check) ... [a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "hazard_nav", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": 42, "obs_clock": "on", "obs_dim": 44, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11l-xqdxl2n_\cert.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "hazard_nav", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": 42, "obs_clock": "on", "obs_dim": 44, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11l-cdk2e3zu\cert.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": false, "carrier": "hazard_nav", "decision_hz": 60, "env_state": false, "hold_ticks": 1, "obs_base": 42, "obs_clock": "off", "obs_dim": 42, "obs_dock_motion": "off", "obs_extra": 0, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11l-1nih0rk5\cert.json.a11_eval.json
ok
test_launcher_refusals (__main__.EvalPolicyIO.test_launcher_refusals) ... A11L-REFUSED --a11-obs-clock is required
ok
test_old_io_is_a_pass_through (__main__.EvalPolicyIO.test_old_io_is_a_pass_through) ... ok
test_b05_arms_differ_only_in_rw_terminal (__main__.RewardScaleBudgetArms.test_b05_arms_differ_only_in_rw_terminal) ... ok
test_decision_hold_needs_an_explicit_budget_and_stamps_simulated_time (__main__.RewardScaleBudgetArms.test_decision_hold_needs_an_explicit_budget_and_stamps_simulated_time) ... ok
test_rw_scale_is_its_own_switch (__main__.RewardScaleBudgetArms.test_rw_scale_is_its_own_switch) ... ok

----------------------------------------------------------------------
Ran 14 tests in 58.532s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  circling episode under tiers5: return -27.128 (raw), tier abnormal_timeout
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  circling (env stepper = reference): spin 2.23, U-turn 0.50, half orbit 0.34, spiral-in 0.16, still 0.12 turns
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  eval hold = training StepHold: 360 ticks, 60 decisions, 5 mid-hold ends, outcomes {'on_time': 0, 'late': 0, 'safe_failure': 8, 'abnormal_timeout': 0, 'dangerous': 0}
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
Ran 16 tests in 117.323s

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
Ran 24 tests in 121.928s

OK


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
Ran 6 tests in 59.461s

FAILED (errors=4)

  path following env, miss 0.3 m: turns old 1.196 new 1.196 (both circling: record phase)

  path following env, miss + swing: ends tick 2526 code 1 success True; turns old 1.275 (circling True) new 0.890 (circling False)

[exit 1]

$ python -B tasks\hazard_nav\test_deadline_uncap_env.py
test_a11_lines (__main__.DeadlineUncapEnv.test_a11_lines) ... ok
test_v1_unchanged (__main__.DeadlineUncapEnv.test_v1_unchanged) ... ok
test_vnext_runs_to_the_extreme_time_past_the_frozen_deadline (__main__.DeadlineUncapEnv.test_vnext_runs_to_the_extreme_time_past_the_frozen_deadline) ... ok

----------------------------------------------------------------------
Ran 3 tests in 168.384s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

[exit 0]

$ python -B tasks\path_following\tests_journal\test_a11_eval_path_following.py
test_10hz_clock (__main__.EvalObservation.test_10hz_clock) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen) ... ok
test_motion_divisors_refused (__main__.Launcher.test_motion_divisors_refused) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-va0kdwx_\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-va0kdwx_\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 44 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 44 observation numbers, the evaluation builds 45; checkpoint value takes 44 observation numbers, the evaluation builds 45
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-va0kdwx_\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 45 observation numbers, the training run trained with 46 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 46 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 46 observation numbers, the evaluation builds 45; checkpoint value takes 46 observation numbers, the evaluation builds 45
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-va0kdwx_\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-va0kdwx_\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 47 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 45; checkpoint value takes 47 observation numbers, the evaluation builds 45
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-va0kdwx_\run: obs_clock: the evaluation builds 'off', the training run 'on'
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 6 tests in 34.052s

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
   "obs_frames_spacing": "vessel",
   "obs_line": "off",
   "obs_sk_timer": "off",
   "obs_speed_norm": "fixed2",
   "obs_yawrate_norm": "fixed"
  }
 },
 "refused": {
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-va0kdwx_\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-va0kdwx_\\stranger.pt (sha256 414d8dd72f872fdca56414533feda26a951c8a49b9110eb6df66cf0e0886ee4b) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 44 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 44 observation numbers, the evaluation builds 45; checkpoint value takes 44 observation numbers, the evaluation builds 45",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-va0kdwx_\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-va0kdwx_\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-va0kdwx_\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-va0kdwx_\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 47 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 45; checkpoint value takes 47 observation numbers, the evaluation builds 45",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-va0kdwx_\\run: obs_clock: the evaluation builds 'off', the training run 'on'",
  "task differs from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-va0kdwx_\\run: obs_dim: the evaluation builds 44, the training run 45; task: the evaluation runs 'journal:reach', the training run trained 'path_following'",
  "trained width the env does not give": "install: the evaluation built 45 observation numbers, the training run trained with 46 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 46 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 46 observation numbers, the evaluation builds 45; checkpoint value takes"
 },
 "task": "journal:path_following",
 "trained_obs_dim": 45
}

  {"steps": 200, "task": "journal:path_following", "tensors_compared": 1001}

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
Ran 22 tests in 85.435s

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
Ran 6 tests in 135.765s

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
Ran 4 tests in 62.845s

OK
checker on the staggered run: {'E0 integrity': True, 'E1 spawn_d2': True, 'E2 health_d2': False, 'E3 timeout_d2': False, 'E4 release_appearing': False, 'E4 release_dynamic': False}

path_following: 96 finished episodes, 9 with a D2 hazard, 12 wave spawns (5 on the D2 sea); seen [('actuator.cap', 1), ('actuator.cap', 2), ('actuator.gain', 1), ('actuator.gain', 2), ('actuator.resistance', 1), ('actuator.resistance', 2), ('appearing', 1), ('appearing', 2), ('calm', 0), ('current', 1), ('current', 2), ('dynamic', 1), ('dynamic', 2), ('perception.bias', 1), ('perception.bias', 2), ('perception.latency', 1), ('perception.latency', 2), ('perception.noise', 1), ('perception.noise', 2), ('waves', 1), ('waves', 2), ('wind', 1), ('wind', 2)]
delivery (assigned, unavailable, released) {'appearing@D1': (4, 0, 0), 'appearing@D2': (4, 0, 0), 'dynamic@D1': (5, 2, 0), 'dynamic@D2': (6, 1, 0)}

real-A11 park: 12 first episodes ended (['out_of_bounds', 'timeout']), classes [('actuator.lag', 2), ('calm', 0), ('dynamic', 1), ('dynamic', 2), ('waves', 1), ('wind', 2)]
StepHold {'macro_steps': 651, 'mid_hold_ends': 8, 'timeouts_moved_to_terminated': 11}; guard {'done_rows': 12, 'extreme_time_end_rows': 11, 'mismatches': 0}
checker E3 (training + park): tiers5 True, runtime_cap False

[exit 0]

$ python -B tasks\path_hazard\tests_journal\test_a11_eval_path_hazard.py
test_10hz_clock_divisors (__main__.EvalObservation.test_10hz_clock_divisors) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "path_hazard", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-tv1ybfmk\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "path_hazard", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-tv1ybfmk\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 47 observation numbers, the evaluation builds 48; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 48; checkpoint value takes 47 observation numbers, the evaluation builds 48
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "path_hazard", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-tv1ybfmk\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 48 observation numbers, the training run trained with 49 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 49 observation numbers, the evaluation builds 48; checkpoint state_preprocessor takes 49 observation numbers, the evaluation builds 48; checkpoint value takes 49 observation numbers, the evaluation builds 48
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "path_hazard", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-tv1ybfmk\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "path_hazard", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-tv1ybfmk\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 50 observation numbers, the evaluation builds 48; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 48; checkpoint value takes 50 observation numbers, the evaluation builds 48
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-tv1ybfmk\run: decision_hz: the evaluation builds 60, the training run 10; hold_ticks: the evaluation builds 1, the training run 6
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 5 tests in 116.485s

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
   "obs_frames_spacing": "vessel",
   "obs_line": "off",
   "obs_sk_timer": "off",
   "obs_speed_norm": "vessel_top",
   "obs_yawrate_norm": "vessel_rmax"
  }
 },
 "refused": {
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-tv1ybfmk\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-tv1ybfmk\\stranger.pt (sha256 79afa61b2eef4a2c8c5efb8571ed04c43d72d464617ced28d9622c4395c1a90b) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 47 observation numbers, the evaluation builds 48; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 48; checkpoint value takes 47 observation numbers, the evaluation builds 48",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-tv1ybfmk\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-tv1ybfmk\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-tv1ybfmk\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-tv1ybfmk\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 50 observation numbers, the evaluation builds 48; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 48; checkpoint value takes 50 observation numbers, the evaluation builds 48",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-tv1ybfmk\\run: decision_hz: the evaluation builds 60, the training run 10; hold_ticks: the evaluation builds 1, the training run 6",
  "task differs from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-tv1ybfmk\\run: obs_dim: the evaluation builds 44, the training run 48; task: the evaluation runs 'journal:reach', the training run trained 'path_hazard'",
  "trained width the env does not give": "install: the evaluation built 48 observation numbers, the training run trained with 49 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 49 observation numbers, the evaluation builds 48; checkpoint state_preprocessor takes 49 observation numbers, the evaluation builds 48; checkpoint value takes"
 },
 "task": "journal:path_hazard",
 "trained_obs_dim": 48
}

  {"steps": 200, "task": "journal:path_hazard", "tensors_compared": 1001}

[exit 0]

$ python -B tasks\hazard_nav\test_train_mbv2_d0_movers.py
test_eval_bridge_is_off (__main__.EvalPathUnchanged.test_eval_bridge_is_off) ... ok
test_eval_run_is_byte_identical_to_3fc027c (__main__.EvalPathUnchanged.test_eval_run_is_byte_identical_to_3fc027c) ... ok
test_d0_movers_only_on_the_basin (__main__.SweptContact.test_d0_movers_only_on_the_basin) ... ok
test_frozen_row_unchanged (__main__.SweptContact.test_frozen_row_unchanged) ... ok
test_moving_row_sweeps_with_the_movers_speed_bound (__main__.SweptContact.test_moving_row_sweeps_with_the_movers_speed_bound) ... ok
test_calm_arm (__main__.TrainingRows.test_calm_arm) ... ok
test_mixture_arm (__main__.TrainingRows.test_mixture_arm) ... ok

----------------------------------------------------------------------
Ran 7 tests in 392.243s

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
Ran 10 tests in 305.524s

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
Ran 11 tests in 841.876s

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

$ python -B tasks\station_keeping\tests_journal\test_a11_eval_station_keeping.py
test_10hz_clock_timer_divisors (__main__.EvalObservation.test_10hz_clock_timer_divisors) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_b06_hold_only (__main__.EvalObservation.test_b06_hold_only) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen)
Negative controls: an evaluation one switch off from the training FAILS the equality (clock, rate, timer, ... ok
test_tables_match_the_trainer (__main__.Launcher.test_tables_match_the_trainer) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-axvmgqyr\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-axvmgqyr\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 44 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 44 observation numbers, the evaluation builds 45; checkpoint value takes 44 observation numbers, the evaluation builds 45
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-axvmgqyr\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 45 observation numbers, the training run trained with 46 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 46 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 46 observation numbers, the evaluation builds 45; checkpoint value takes 46 observation numbers, the evaluation builds 45
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-axvmgqyr\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=b23e1a31c7120dc16e0e453c7597fe16f73aa4e71ddeffee8b46fa8abf21075e module_sha256=00077c9474ad307046e213a720947cf083932b57a11437368dd044f96c88bcc4 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_frames_spacing": "vessel", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-axvmgqyr\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 47 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 45; checkpoint value takes 47 observation numbers, the evaluation builds 45
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-axvmgqyr\run: obs_sk_timer: the evaluation builds 'off', the training run 'on'
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 7 tests in 59.633s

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
   "obs_frames_spacing": "vessel",
   "obs_line": "off",
   "obs_sk_timer": "on",
   "obs_speed_norm": "vessel_top",
   "obs_yawrate_norm": "vessel_rmax"
  }
 },
 "refused": {
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-axvmgqyr\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-axvmgqyr\\stranger.pt (sha256 414d8dd72f872fdca56414533feda26a951c8a49b9110eb6df66cf0e0886ee4b) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 44 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 44 observation numbers, the evaluation builds 45; checkpoint value takes 44 observation numbers, the evaluation builds 45",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-axvmgqyr\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-axvmgqyr\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-axvmgqyr\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-axvmgqyr\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 47 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 45; checkpoint value takes 47 observation numbers, the evaluation builds 45",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-axvmgqyr\\run: obs_sk_timer: the evaluation builds 'off', the training run 'on'",
  "task differs from the run": "prepare: obs_sk_timer=on is not carried by the hazard_nav family (task reach)",
  "trained width the env does not give": "install: the evaluation built 45 observation numbers, the training run trained with 46 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 46 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 46 observation numbers, the evaluation builds 45; checkpoint value takes"
 },
 "task": "journal:station_keeping",
 "trained_obs_dim": 45
}

  {"steps": 200, "task": "journal:station_keeping", "tensors_compared": 1001}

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
Ran 15 tests in 483.578s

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
Ran 7 tests in 214.966s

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
Ran 3 tests in 750.572s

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
Ran 8 tests in 820.950s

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

$ python -B - (WAM-V and both checkpoint mismatch directions)
eval vessel train vessel []
eval vessel train 0p5_1p5 ["obs_frames_spacing: the evaluation builds 'vessel', the training run '0p5_1p5'"]
eval 0p5_1p5 train vessel ["obs_frames_spacing: the evaluation builds '0p5_1p5', the training run 'vessel'"]
eval 0p5_1p5 train 0p5_1p5 []
WAM-V offsets: [30, 84] [30, 90]

[exit 0]

$ python -B - (frame source, offsets and pose at tick 60)
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
env 0 component for episodes 0,1: [('calm', 0), ('perception.noise', 1)]
env 1 component for episodes 0,1: [('waves', 1), ('calm', 0)]
tick 60 [60, 60] fills 2 stale reads 0
source tick [0, 0] source ranges unchanged True
estimated xy delta [[0.0, 0.0], [0.0, 0.0]] yaw delta [0.0, -3.8418073167179045e-08]
history observation max difference per row [0.0, 2.9802322387695312e-08]

[exit 0]

$ python -B - (actual reset pose and first scripted step)
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
quaternion at reset [[0.33348867297172546, 0.0, 0.0, 0.9427540898323059], [0.3430919647216797, -0.007173415273427963, -0.0027980180457234383, -0.9392703175544739]]
quaternion on first step [[0.33348867297172546, 0.0, 0.0, 0.9427540898323059], [0.3431008756160736, 0.0, 0.0, -0.9392985701560974]]
bow at reset [[-0.7775706052780151, 0.6287956237792969], [-0.7645635604858398, -0.6445483565330505]]
bow on first step [[-0.7775706052780151, 0.6287956237792969], [-0.7645636200904846, -0.6445483565330505]]
absolute max difference between first history observations per row [0.0, 2.9802322387695312e-08]

[exit 0]

~~~~
