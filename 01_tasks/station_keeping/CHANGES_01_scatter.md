# 01_scatter 散布任务验收记录

散布验收 8 项全过，六个旧任务的考试指纹全部匹配。共享轮次的实现已满足 01 的要求，本轮只新增以下两份交付文件。未提交。

| 本轮新增文件 | 内容与依据 |
|---|---|
| `CHANGES_01_scatter.md:1` | 按 00 Delivery 1 记录决定、对应代码位置和测试输出。 |
| `CHANGES_01_scatter_test_output.txt:1` | 按 00 Delivery 2 保存本轮全部测试的标准输出和标准错误。 |

## 逐项决定

| 规格行 | 工作树位置与核对结果 |
|---|---|
| SC-P1、观测 | `tasks/hazard_nav/a11_route.py:60` 已允许 scatter 使用中途起点，沿用训练开关。开启后实跑 200 步，结束 2 局，观测宽度为 44（42 个基础量和 2 个时钟量）。 |
| progress、只奖一次 | `tasks/hazard_nav/a11_route.py:61` 定价为 30，`tasks/hazard_nav/a11_hazard_nav.py:1033` 按历史最大进度的增量计分。单步手算序列 +3、0、0、+3 和往返回合均通过。 |
| arrival、00 第 1 行、S-P1 | `tasks/hazard_nav/a11_route.py:94,133,148` 已将 scatter 接入平滑到达曲线。越过 v2 后用剩余时长的一半从 50 降至 10。验收回合在 19.48 秒到达，实际和预期同为 39.948。沿用共享轮次对 reach 的归类。 |
| crash、00 第 3–4 行、R1 | `tasks/_shared/ppo_vnext_a11.py:233,238` 和 `scripts/ppo_vnext_a11.py:499` 为 scatter 选取 60，并拒绝显式传入 80。越界回合按 −60 结算。 |
| safe failure、abnormal timeout、time cost、circling | 沿用路线结算 `tasks/hazard_nav/a11_hazard_nav.py:1145`、安全失败值 `tasks/hazard_nav/a11_route.py:67`（−15）、异常超时值 `tasks/_shared/ppo_vnext_a11.py:242`（−25）及已有时间和绕圈计费。 |
| d1_d2、00 第 5 行、R7 | `tasks/_shared/conditions/training_mixture.py:132,291` 已为七种扰动配置 20 局配额。scatter 保留动态和突然出现两种障碍，实测平静、D1、D2 分别为 4608、5376、5376 局，比例为 30%、35%、35%。另按 R7 对堡垒、驻泊、港口各取 12 个完整块，核对每块 4/5/5 及每种扰动在两档各出现一次。 |
| 旧考试、S-P3、R5 | 沿用既有接口、字段名和考试文件。六个旧任务指纹通过；R5 列出的三个文件已逐字节与 git HEAD 比对，相同，工作树行尾均为 LF。 |

本轮没有编辑训练代码或仓库测试，因此没有由本轮代码改动引入的仓库回归测试。验收目录只读。共享轮次的历史运行另见 `CHANGES_00_shared.md`。

## 测试记录

设置 USVB_TREE 为当前工作树，禁用 CUDA。以下依次是用 `python -B` 执行的 scatter 验收、旧考试指纹验收和 R7 独立检查，退出码均为 0。两份验收均使用审核人提供的原文件；CPU 环境的 omni 可视化警告原样保留。

R7 检查通过标准输入交给 `python -B -`：

```python
import sys
from collections import Counter
sys.path.insert(0, 'tasks/_shared/conditions/tests')
from test_training_mixture_d1_d2 import mix
for task in ('fortress', 'station_keeping', 'harbour_mission'):
    schedule = mix(task=task)
    expected = Counter({('calm', 0): 4})
    expected.update((s, level) for s in ('waves', 'wind', 'current', 'actuator', 'perception') for level in (1, 2))
    assert schedule.block_length == 14
    for env in range(4):
        for start in (0, 14, 28):
            actual = Counter((schedule.component(env, k).split('.')[0], schedule.component_level(env, k)) for k in range(start, start + 14))
            assert actual == expected, (task, env, start, actual)
    print(task, '12 complete blocks OK: 4 calm, 5 D1, 5 D2; each family once per level')
```

## 全部原始输出

~~~~text
test_C1_default_and_refusal (__main__.Crash.test_C1_default_and_refusal) ... ok
test_C1_episode (__main__.Crash.test_C1_episode) ... ok
test_both_families_30_35_35 (__main__.Mix.test_both_families_30_35_35) ... ok
test_back_and_forth_episode (__main__.PaysOnce.test_back_and_forth_episode) ... ok
test_A1_episode_arrival_in_the_ramp (__main__.Reward.test_A1_episode_arrival_in_the_ramp)
A scripted arrival a quarter of w after the v2 line scores 50 - 40 x 0.25 = 40 (on the episode's own lines). ... ok
test_A1_smoothed_arrival (__main__.Reward.test_A1_smoothed_arrival) ... ok
test_P1_progress_single_ticks (__main__.Reward.test_P1_progress_single_ticks) ... ok
test_200_ticks (__main__.Rollout.test_200_ticks) ... ok

----------------------------------------------------------------------
Ran 8 tests in 35.078s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  scatter d1_d2 schedule: families {'calm': 4608, 'perception': 1536, 'waves': 1536, 'current': 1536, 'appearing': 1536, 'dynamic': 1536, 'wind': 1536, 'actuator': 1536}, levels {0: 4608, 1: 5376, 2: 5376}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  scatter arrival t 19.48 (v2 18.06, end 29.36) -> 39.948 (want 39.948)
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

  scatter rollout: {'ticks': 200, 'episode_ends': 2, 'obs_dim': 44}
test_six_old_tasks (__main__.OldExamFingerprints.test_six_old_tasks) ... ok

----------------------------------------------------------------------
Ran 1 test in 64.686s

OK

  docking ('c7a9b212d79e64d2f423b49c05a9b1b966cea10955d355928a197dc8bdb406e7', 600, 15, 46)

  path_following ('c25baefb2b259b8bd0eedd91a9d7845bf0c59ae5e49767423bffb73f43dbc14d', 600, 15, 45)

  iceberg ('fba18590c5a1b1b020e5d622f08e98e8a4f2439d429d5672d5d3f7942f2aeefd', 600, 5, 44)

  ring ('710409a8539165aa69d9507d2ac9d59ec6d0cb309ac7f8c807d889ccba72828e', 600, 2, 44)

  forced_crossing ('188383eb391b3a5378f77424c5c294bfe257fa56ed8ed01cb56e4788d33fe7c3', 600, 2, 44)

  reach ('20faa0572b64a175c4e91ede4b1c828d695bef4047533d4b3258df722acd594c', 600, 1, 44)
fortress 12 complete blocks OK: 4 calm, 5 D1, 5 D2; each family once per level
station_keeping 12 complete blocks OK: 4 calm, 5 D1, 5 D2; each family once per level
harbour_mission 12 complete blocks OK: 4 calm, 5 D1, 5 D2; each family once per level
~~~~
