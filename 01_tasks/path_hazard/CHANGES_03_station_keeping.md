# 03 定点任务训练改动记录

## 代码、规格与决定

| 文件及当前行号 | 规格 | 改动及原因 |
|---|---|---|
| `tasks/hazard_nav/a11_route.py:58–60`、`tasks/_shared/ppo_vnext_a11.py:211–213,286` | SK-P1 | 在两份路线名单登记 station_keeping，只接受 max，并登记 route_starts。使用既有预检约束，max 需要 tiers5、新进度和关闭进度追回。 |
| `tasks/station_keeping/a11_station_keeping.py:59–79` | SK-P1 至 SK-P4 | 在定点训练类读取两个开关。随机源由配置种子、固定命名空间、环境编号和局号生成，单行重置可复现。正式起点概率 1/2，其余等概率选刚入圈或已停留 20 + U[20,50] 秒。用平方根半径抽样保证半径 0.5R 的圆盘内面积均匀，船头角均匀。验证走正式起点。 |
| `tasks/station_keeping/station_keeping_env.py:1481–1484` | SK-P4 | 在构建位置、朝向张量前修改选中的行。实际写入的船体和本局计时器使用同一位置，沿用根状态的零速度。正式布局供场景、时间线及路线长度使用。 |
| `tasks/station_keeping/a11_station_keeping.py:80–94,105–106,153` | SK-P2、S1、观测 | 完成通用重置后设置首次入圈时间 −S、时钟偏移 S、剩余期限和开局势能。圈内起步时历史最高势能和上一拍势能均为 10，开局进度收入为零。成功时间加回 S。A11 记录精确剩余秒数，传给环境的物理期限向上取到第一个可执行控制拍，因为底层跟踪器要求恰好在期限采样。每次重置清空该行停留分。 |
| `tasks/station_keeping/station_keeping_env.py:1520–1524` | S1、SK-P5 | 虚拟起点可能只剩不足 60 秒。把旧统计窗口限制在剩余可观测时长，旧 hold 参数限制在本局 late interval 内，以满足现有跟踪器的构造约束。训练用的 20/80 秒规则继续按完整虚拟时钟判断。 |
| `tasks/station_keeping/a11_station_keeping.py:141–144,190–199` | P1、H1、H2、SK-P5 | 只在 max 下把接近势能改为 10p，复用通用引擎的历史最大值。首次入圈后满 20 秒、未到 80 秒并位于圈内时生成 0.25 × dt 的单拍奖励。真正离圈导致结束的当拍生成负的全部累计停留分，经同一奖励入口发放，单拍奖励消费后清零。普通期限耗尽也可能使用终止码 3，所以用离圈事件区分。 |
| `tasks/station_keeping/a11_station_keeping.py:201–221` | A1、H2、S-P3 | 成功走已有 arrival_for 和 v2_line_s，直接航行时间采用正式路线长度除以最高航速，计到达奖励时加 80 秒。沿用安全失败 −15。结算记录保存两种直接时间、v2 线、到达家族、停留净额、起点类别和偏移。 |
| `tasks/station_keeping/d7_pools*/station_keeping_{blueboat_v2,wamv_vrx_v2_opt1}_tier2_seed42{,.witnesses}.json:1` | 00 规则 2、8；CPU 测试输入 | 针对 d7_pools 和 d7_pools_approach 两目录中的开发种子清单及配套见证恢复 Git 原件 LF 字节。首次验收读到 CRLF 清单，在载入环境时哈希不符。BlueBoat approach 清单恢复后为固定值 c2b0b1d7167363fd038b666e8334010c47b4d2232e6f27e2965dba532c62636e。其他种子与索引维持检出时行尾。 |
| `CHANGES_03_station_keeping.md:1`、`CHANGES_03_station_keeping_test_output.txt:1` | 00 Delivery | 变更记录、运行结果、退出码、每次运行的标准输出与标准错误。 |

## 沿用共享实现

- **R1 与 C1**。沿用定点危险惩罚 60，预检拒绝 65。共享时钟和圆内计时观测沿用现有公式，训练配置读到 45 维。
- **R7**。沿用五类扰动的 14 局配额，动态及突然出现均为零。对验收种子的 64 个环境分别检查 17 个完整块，共 1088 块，逐块都是平静 4、D1 5、D2 5，每类在两档各出现一次。
- **R5**。指定的船体资产和两份时间系数表均与 Git HEAD 逐字节相同。沿用旧任务的训练路径、裁判、考试和证书。未编辑外部验收目录或已有测试，未提交。

## 验收计数冲突

`test_accept_station_keeping.py:226` 通过 `_accept_common.py:108` 比较每个环境前 240 局的两档合计。240 局包含 17 个完整块和下一块的前两局。完整部分的 D1、D2 各 5440 局；剩下 128 局为平静 36、D1 49、D2 43。合计平静 4388、D1 5489、D2 5483。R7 对完整块的规定已逐个验证。按停手要求保留这项失败及审核人的测试，未调整随机种子或打乱顺序来凑齐前缀。

## 最终结果与仓库回归

定点验收 9 项通过 8 项，仅上面的尾块计数失败。32 条起点记录中，正式 19、刚入圈 5、带停留历史 8。两条正式起点成功轨迹各拿满 15 分，到达得分均为 65。离圈追回和虚拟起点的成功时钟通过。200 步 CPU 训练环境运行通过，观测宽度 45。六个旧任务的考试指纹全部匹配。

仓库原有的定点 A11 奖励测试、定点评估测试、路线开关一致性及 14 局扰动配额测试均通过。扩大回归范围后有以下历史失败，按 R6 保留原断言，未修改考核规则。

- 定点旧场景测试 `test_g23e_station_approach.py`、`test_station_appearing_g20.py`、`test_station_journal_d16.py`、`test_station_journal_d24.py`、`test_station_journal_env.py`、`test_station_journal_trace.py`、`test_g19b_training_pool.py` 期望动态或突然出现的障碍实际启用。主表排除后，它们读到零剂量、缺失的活动字段或未释放的障碍。用本轮改动前的源码复跑，重现相同失败。
- 路径跟随的 `test_a11_circling_route_end.py` 有四个手工构造对象的用例缺少 `circle_record_L`。本轮前源码也在同处报错。
- 靠泊的 `test_dock_pilot_20261201.py` 缺少 gymnasium，`test_dock_t20_20261202.py` 仍断言版本 v16，而工作树为 v19。两项与 00 轮原始日志一致。
- 两个轨迹脚本首次直接运行缺少专用参数。按各自入口重跑定点轨迹，开关两组证书及逐步输出一致；经典控制器的定点轨迹 pytest 用例也通过。
- `test_g19b_training_pool.py` 的原始直接运行停在工作树以外的临时目录创建，调用栈两次定位到 `g19b_training_test_support.py:66`。停止该进程后，仅将测试临时目录引到工作树内重跑。五项中四项通过，剩下一项为上述旧动态障碍断言。单独复跑其预取用例通过。
- 首次定点验收包含开发数据 CRLF 哈希错误。恢复 LF 后的第二次运行暴露缩短期限与旧统计窗口冲突，修复后第三次运行得到上述最终结果。原始输出保留全部尝试。

对照运行在独立 CPU 子进程中用 Git HEAD 的两份定点模块，以及移除本轮新增名单项的两份路线模块，恢复 03 开始前的实现。其他共享改动、测试用例和数据均使用相同工作树。未覆盖工作树源码。

## 测试输出

下文是本轮每次测试运行的标准输出和标准错误，含命令标签和退出状态。相同字节另存于 `CHANGES_03_station_keeping_test_output.txt`。全部使用 `python -B` 和 CPU。

~~~~text


$ python -B scripts\test_classical_traces.py
A06 traces of the classical_baseline.py and classical_harbour.py evaluators (coordinator 2026-11-28, B13 finding).

B13 (4080, tree 1981701, USVB_TRACE=1): every classical_baseline.py cell (path following PID) wrote 0 episode traces
with the certificate intact ("[TRACE] 0 episode traces -> ...b13b_pid_pf_bb_calm.traces (0.0 MB gz, 0 inconsistent,
OK)"). Cause (classical_baseline.py): the evaluator wraps the env in isaaclab_rl's SkrlVecEnvWrapper and takes
``base = _base_env(env)``; skrl's wrapper forwards unknown attributes to the env (__getattr__), so
hasattr(wrapper, "episode_success") is true and _base_env returns the WRAPPER. usvb_trace.attach installed its step
hook as an instance attribute ``wrapper.journal_dones``, which the env never calls (it calls its own
self.journal_dones inside step) -> no step sample, no episode end, every cert.finish_episode found no recorded episode.
Fix (record only, scripts/usvb_trace.py): attach hooks the env that steps (usvb_trace.stepping_env: .unwrapped, else a
wrapper's _unwrapped / _env), never a forwarding wrapper; close() names a step hook that never fired.

One process per family arm (the CPU fixtures install family-specific isaaclab stubs), REAL family env on its CPU test
engine, REAL cert_v3.CertificateRun, and the evaluator's OWN loop code:
  * baseline arms (path_following, station_keeping, docking): classical_baseline.py's _base_env / _run_mission /
    _values_at / _completed_path_lengths / _initial_distances, taken from the evaluator source (ast), executed around
    a skrl-like forwarding wrapper (the SkrlVecEnvWrapper shape: _env, _unwrapped, __getattr__), env.step inside
    torch.inference_mode as in _run_mission; a test driver stands in for the controller (traces are the subject);
  * harbour arm: classical_harbour.py's _run_isaac_eval statements from env.reset() to usvb_trace.close (ast), with the
    REAL StagedHarbourController.
Checks per arm (2 envs x 1 episode = 2 records): one trace per record, index count = records, no recorder errors, the
trace's final outcome (termination_reason, success) and embedded record equal the certificate record.
Run: python -I -B -m pytest -p no:cacheprovider -q scripts/test_classical_traces.py
     python -I -B scripts/test_classical_traces.py arm FAMILY OUT_DIR      (one arm, prints ARM-RESULT json)


[exit 1]

$ python -B scripts\test_usvb_trace.py
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\test_usvb_trace.py", line 36, in <module>
    MODE = sys.argv[1]
           ~~~~~~~~^^^
IndexError: list index out of range

[exit 1]

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py
test_S1_starts (__main__.InCircleStarts.test_S1_starts) ... ERROR
test_no_dynamic_no_appearing (__main__.Mix.test_no_dynamic_no_appearing) ... FAIL
test_H1_full_hold_and_arrival (__main__.Reward.test_H1_full_hold_and_arrival) ... ERROR
test_H1_pays_once_per_tick_rule (__main__.Reward.test_H1_pays_once_per_tick_rule)
Out and back in before a+20 (allowed: the settle phase) then a full hold: still at most 15.0 in all. ... ERROR
test_H2_clawback_on_exit (__main__.Reward.test_H2_clawback_on_exit) ... ERROR
test_P1_approach_single_ticks (__main__.Reward.test_P1_approach_single_ticks) ... ERROR
test_200_ticks (__main__.Rollout.test_200_ticks) ... ok
test_C1_crash (__main__.Switches.test_C1_crash) ... ok
test_preflight_and_obs (__main__.Switches.test_preflight_and_obs) ... ERROR

======================================================================
ERROR: test_S1_starts (__main__.InCircleStarts.test_S1_starts)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 169, in test_S1_starts
    env = env_from_plan(plan, n)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 48, in env_from_plan
    return FC.configured_env(plan, make_cfg, F.make_env, n)
           ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\_fam_common.py", line 51, in configured_env
    return make_env(cfg)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\station_journal_fixtures.py", line 301, in make_env
    env = env_module().StationKeepingEnv(cfg)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 57, in __init__
    self._journal_post_init()
    ~~~~~~~~~~~~~~~~~~~~~~~^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 1061, in _journal_post_init
    pool = js.StationD7Pool.load(pool, getattr(cfg, "journal_d7_pool_sha256", None))
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\journal_station.py", line 576, in load
    raise ValueError("D7 pool manifest %s SHA-256 %s differs from the pinned %s" % (path, digest, sha256))
ValueError: D7 pool manifest <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\d7_pools_approach\station_keeping_blueboat_v2_tier2_seed42.json SHA-256 933acdc7819dd79870a97a7602232e9c0a2af11d2c3d20dad8070a2ad9f01101 differs from the pinned c2b0b1d7167363fd038b666e8334010c47b4d2232e6f27e2965dba532c62636e

======================================================================
ERROR: test_H1_full_hold_and_arrival (__main__.Reward.test_H1_full_hold_and_arrival)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 113, in test_H1_full_hold_and_arrival
    env = env_from_plan(plan, 2)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 48, in env_from_plan
    return FC.configured_env(plan, make_cfg, F.make_env, n)
           ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\_fam_common.py", line 51, in configured_env
    return make_env(cfg)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\station_journal_fixtures.py", line 301, in make_env
    env = env_module().StationKeepingEnv(cfg)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 57, in __init__
    self._journal_post_init()
    ~~~~~~~~~~~~~~~~~~~~~~~^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 1061, in _journal_post_init
    pool = js.StationD7Pool.load(pool, getattr(cfg, "journal_d7_pool_sha256", None))
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\journal_station.py", line 576, in load
    raise ValueError("D7 pool manifest %s SHA-256 %s differs from the pinned %s" % (path, digest, sha256))
ValueError: D7 pool manifest <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\d7_pools_approach\station_keeping_blueboat_v2_tier2_seed42.json SHA-256 933acdc7819dd79870a97a7602232e9c0a2af11d2c3d20dad8070a2ad9f01101 differs from the pinned c2b0b1d7167363fd038b666e8334010c47b4d2232e6f27e2965dba532c62636e

======================================================================
ERROR: test_H1_pays_once_per_tick_rule (__main__.Reward.test_H1_pays_once_per_tick_rule)
Out and back in before a+20 (allowed: the settle phase) then a full hold: still at most 15.0 in all.
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 154, in test_H1_pays_once_per_tick_rule
    env = env_from_plan(plan, 1)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 48, in env_from_plan
    return FC.configured_env(plan, make_cfg, F.make_env, n)
           ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\_fam_common.py", line 51, in configured_env
    return make_env(cfg)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\station_journal_fixtures.py", line 301, in make_env
    env = env_module().StationKeepingEnv(cfg)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 57, in __init__
    self._journal_post_init()
    ~~~~~~~~~~~~~~~~~~~~~~~^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 1061, in _journal_post_init
    pool = js.StationD7Pool.load(pool, getattr(cfg, "journal_d7_pool_sha256", None))
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\journal_station.py", line 576, in load
    raise ValueError("D7 pool manifest %s SHA-256 %s differs from the pinned %s" % (path, digest, sha256))
ValueError: D7 pool manifest <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\d7_pools_approach\station_keeping_blueboat_v2_tier2_seed42.json SHA-256 933acdc7819dd79870a97a7602232e9c0a2af11d2c3d20dad8070a2ad9f01101 differs from the pinned c2b0b1d7167363fd038b666e8334010c47b4d2232e6f27e2965dba532c62636e

======================================================================
ERROR: test_H2_clawback_on_exit (__main__.Reward.test_H2_clawback_on_exit)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 137, in test_H2_clawback_on_exit
    env = env_from_plan(plan, 2)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 48, in env_from_plan
    return FC.configured_env(plan, make_cfg, F.make_env, n)
           ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\_fam_common.py", line 51, in configured_env
    return make_env(cfg)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\station_journal_fixtures.py", line 301, in make_env
    env = env_module().StationKeepingEnv(cfg)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 57, in __init__
    self._journal_post_init()
    ~~~~~~~~~~~~~~~~~~~~~~~^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 1061, in _journal_post_init
    pool = js.StationD7Pool.load(pool, getattr(cfg, "journal_d7_pool_sha256", None))
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\journal_station.py", line 576, in load
    raise ValueError("D7 pool manifest %s SHA-256 %s differs from the pinned %s" % (path, digest, sha256))
ValueError: D7 pool manifest <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\d7_pools_approach\station_keeping_blueboat_v2_tier2_seed42.json SHA-256 933acdc7819dd79870a97a7602232e9c0a2af11d2c3d20dad8070a2ad9f01101 differs from the pinned c2b0b1d7167363fd038b666e8334010c47b4d2232e6f27e2965dba532c62636e

======================================================================
ERROR: test_P1_approach_single_ticks (__main__.Reward.test_P1_approach_single_ticks)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 94, in test_P1_approach_single_ticks
    env = env_from_plan(FC.preflight(TASK, base=TRAIN), 2)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 48, in env_from_plan
    return FC.configured_env(plan, make_cfg, F.make_env, n)
           ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\_fam_common.py", line 51, in configured_env
    return make_env(cfg)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\station_journal_fixtures.py", line 301, in make_env
    env = env_module().StationKeepingEnv(cfg)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 57, in __init__
    self._journal_post_init()
    ~~~~~~~~~~~~~~~~~~~~~~~^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 1061, in _journal_post_init
    pool = js.StationD7Pool.load(pool, getattr(cfg, "journal_d7_pool_sha256", None))
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\journal_station.py", line 576, in load
    raise ValueError("D7 pool manifest %s SHA-256 %s differs from the pinned %s" % (path, digest, sha256))
ValueError: D7 pool manifest <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\d7_pools_approach\station_keeping_blueboat_v2_tier2_seed42.json SHA-256 933acdc7819dd79870a97a7602232e9c0a2af11d2c3d20dad8070a2ad9f01101 differs from the pinned c2b0b1d7167363fd038b666e8334010c47b4d2232e6f27e2965dba532c62636e

======================================================================
ERROR: test_preflight_and_obs (__main__.Switches.test_preflight_and_obs)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 80, in test_preflight_and_obs
    env = env_from_plan(plan, 2)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 48, in env_from_plan
    return FC.configured_env(plan, make_cfg, F.make_env, n)
           ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\_fam_common.py", line 51, in configured_env
    return make_env(cfg)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\station_journal_fixtures.py", line 301, in make_env
    env = env_module().StationKeepingEnv(cfg)
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 57, in __init__
    self._journal_post_init()
    ~~~~~~~~~~~~~~~~~~~~~~~^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 1061, in _journal_post_init
    pool = js.StationD7Pool.load(pool, getattr(cfg, "journal_d7_pool_sha256", None))
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\journal_station.py", line 576, in load
    raise ValueError("D7 pool manifest %s SHA-256 %s differs from the pinned %s" % (path, digest, sha256))
ValueError: D7 pool manifest <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\d7_pools_approach\station_keeping_blueboat_v2_tier2_seed42.json SHA-256 933acdc7819dd79870a97a7602232e9c0a2af11d2c3d20dad8070a2ad9f01101 differs from the pinned c2b0b1d7167363fd038b666e8334010c47b4d2232e6f27e2965dba532c62636e

======================================================================
FAIL: test_no_dynamic_no_appearing (__main__.Mix.test_no_dynamic_no_appearing)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 226, in test_no_dynamic_no_appearing
    self.assertEqual(lvl[1], lvl[2])
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^
AssertionError: 5489 != 5483

----------------------------------------------------------------------
Ran 9 tests in 5.445s

FAILED (failures=1, errors=6)

  SK d1_d2 schedule: families {'calm': 4388, 'current': 2193, 'wind': 2196, 'perception': 2192, 'waves': 2194, 'actuator': 2197}, levels {0: 4388, 1: 5489, 2: 5483}

  SK rollout: {'ticks': 200, 'episode_ends': 0, 'obs_dim': 45}

[exit 1]

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_old_exam_fingerprints.py
test_six_old_tasks (__main__.OldExamFingerprints.test_six_old_tasks) ... ok

----------------------------------------------------------------------
Ran 1 test in 91.010s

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
Ran 6 tests in 128.866s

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

$ python -B - (station quotas and formal deadlines)
station_keeping: all 1088 complete 14-episode blocks matched all family/level quotas
Traceback (most recent call last):
  File "<stdin>", line 16, in <module>
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\station_journal_fixtures.py", line 186, in reset
    self._reset_idx(self.robot._ALL_INDICES)
    ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 1520, in _journal_reset_idx
    self._jtwin.reset(ids, start, station_xy, radius, deadline, hold_s=hold_s, late_interval_s=late,
    ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                      top_dose_start_s=js.TOP_DOSE_START_S, final_window_s=window)
                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\journal_station.py", line 1226, in reset
    contracts.StationKeepingEpisode(validity_limits=self.limits, **params)   # validation only
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\journal_contracts_v2.py", line 736, in __init__
    raise ValueError("invalid station radius/hold/window")
ValueError: invalid station radius/hold/window

[exit 1]

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py
test_S1_starts (__main__.InCircleStarts.test_S1_starts) ... ERROR
test_no_dynamic_no_appearing (__main__.Mix.test_no_dynamic_no_appearing) ... FAIL
test_H1_full_hold_and_arrival (__main__.Reward.test_H1_full_hold_and_arrival) ... ok
test_H1_pays_once_per_tick_rule (__main__.Reward.test_H1_pays_once_per_tick_rule)
Out and back in before a+20 (allowed: the settle phase) then a full hold: still at most 15.0 in all. ... ok
test_H2_clawback_on_exit (__main__.Reward.test_H2_clawback_on_exit) ... ok
test_P1_approach_single_ticks (__main__.Reward.test_P1_approach_single_ticks) ... ok
test_200_ticks (__main__.Rollout.test_200_ticks) ... ok
test_C1_crash (__main__.Switches.test_C1_crash) ... ok
test_preflight_and_obs (__main__.Switches.test_preflight_and_obs) ... ok

======================================================================
ERROR: test_S1_starts (__main__.InCircleStarts.test_S1_starts)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 171, in test_S1_starts
    obs = env.reset()[0]["policy"]
          ~~~~~~~~~^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\station_journal_fixtures.py", line 186, in reset
    self._reset_idx(self.robot._ALL_INDICES)
    ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\station_keeping_env.py", line 1520, in _journal_reset_idx
    self._jtwin.reset(ids, start, station_xy, radius, deadline, hold_s=hold_s, late_interval_s=late,
    ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                      top_dose_start_s=js.TOP_DOSE_START_S, final_window_s=window)
                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\journal_station.py", line 1226, in reset
    contracts.StationKeepingEpisode(validity_limits=self.limits, **params)   # validation only
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\journal_contracts_v2.py", line 736, in __init__
    raise ValueError("invalid station radius/hold/window")
ValueError: invalid station radius/hold/window

======================================================================
FAIL: test_no_dynamic_no_appearing (__main__.Mix.test_no_dynamic_no_appearing)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 226, in test_no_dynamic_no_appearing
    self.assertEqual(lvl[1], lvl[2])
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^
AssertionError: 5489 != 5483

----------------------------------------------------------------------
Ran 9 tests in 113.220s

FAILED (failures=1, errors=1)

  SK d1_d2 schedule: families {'calm': 4388, 'current': 2193, 'wind': 2196, 'perception': 2192, 'waves': 2194, 'actuator': 2197}, levels {0: 4388, 1: 5489, 2: 5483}

  SK row 0: tts 81.83 (direct+80 84.07, std 86.11, v2 86.51) -> arrival 65.000, hold 15.0000

  SK row 1: tts 83.70 (direct+80 84.10, std 86.15, v2 86.56) -> arrival 65.000, hold 15.0000

  SK rollout: {'ticks': 200, 'episode_ends': 0, 'obs_dim': 45}

[exit 1]

$ python -B - (station quotas and formal deadlines)
station_keeping: all 1088 complete 14-episode blocks matched all family/level quotas
start counts: Counter({'formal': 19, 'held': 8, 'just_entered': 5})
stationary formal rows and deadlines (s): [(1, 90.66666666666667), (2, 89.0), (3, 90.35), (4, 88.71666666666667), (5, 89.4), (8, 91.58333333333333), (9, 91.83333333333333), (11, 91.35), (13, 90.65), (14, 90.3), (15, 88.88333333333333), (17, 90.93333333333334), (18, 88.76666666666667), (20, 91.38333333333333), (22, 90.08333333333333), (24, 91.9), (28, 90.06666666666666), (29, 91.21666666666667), (30, 89.1)]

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
test_fallback_to_formal_is_full (__main__.Resets.test_fallback_to_formal_is_full) ... <LOCAL>/Python313\Lib\tempfile.py:941: ResourceWarning: Implicitly cleaning up <TemporaryDirectory '<LOCAL>/AppData\\Local\\Temp\\a11-test-4gxfmy85'>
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
[A11-VALIDATION] {"index": 0, "timestep": 1, "stage": 0, "kind": "easy", "successes": 1, "episodes": 4, "passed": true, "streak": 1, "promoted": false, "wall_s": 1.578, "wall_with_resets_s": 1.722, "simulated_s": 2.0, "stopped_early": "passed", "undecided": 3, "over_time_limit": 0, "wall_total_s": 1.722, "wall_share": 0.8805, "validation_over_training": 7.3661, "errors": 0}
ok
test_screen_skips_without_training_successes (__main__.Supplement3.test_screen_skips_without_training_successes) ... 
  early stop: {"successes": 1, "stopped_early": "passed", "undecided": 3, "tiers": {"on_time": 1, "undecided": 3}, "simulated_s": 2.0}
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[A11-VALIDATION] screened out {"timestep": 1, "stage": 0, "kind": "easy", "training_episodes": 0, "training_successes": 0, "screen_min": 16, "validate": false, "validated": false}
ok
test_three_tables_and_reasons (__main__.Tables.test_three_tables_and_reasons) ... <LOCAL>/Python313\Lib\tempfile.py:941: ResourceWarning: Implicitly cleaning up <TemporaryDirectory '<LOCAL>/AppData\\Local\\Temp\\a11-test-rz10zlr9'>
  _warnings.warn(warn_message, ResourceWarning)
ok
test_monitor_triggers_the_pause (__main__.ValidationPause.test_monitor_triggers_the_pause) ... 
  tables: curriculum / curriculum_promote_on in CARRIES['hazard_nav'], the trainer CLI and the evaluation's training-only list; 8 refusals with their reasons
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[A11-VALIDATION] {"index": 0, "timestep": 3, "stage": 0, "kind": "easy", "successes": 0, "episodes": 2, "passed": false, "streak": 0, "promoted": false, "wall_s": 11.711, "wall_with_resets_s": 12.852, "simulated_s": 17.5, "stopped_early": null, "undecided": 0, "over_time_limit": 2, "wall_total_s": 12.852, "wall_share": 0.902, "validation_over_training": 9.2032, "errors": 0}
[A11-VALIDATION] {"index": 1, "timestep": 6, "stage": 0, "kind": "easy", "successes": 0, "episodes": 2, "passed": false, "streak": 0, "promoted": false, "wall_s": 14.728, "wall_with_resets_s": 16.058, "simulated_s": 22.7, "stopped_early": null, "undecided": 0, "over_time_limit": 2, "wall_total_s": 28.91, "wall_share": 0.9486, "validation_over_training": 18.4471, "errors": 0}
ok
test_pause_cut_and_books (__main__.ValidationPause.test_pause_cut_and_books) ... [WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[A11-VALIDATION] {"index": 0, "timestep": 2, "stage": 0, "kind": "easy", "successes": 0, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 3.843, "wall_with_resets_s": 4.005, "simulated_s": 5.4, "stopped_early": null, "undecided": 0, "over_time_limit": 4, "wall_total_s": 4.005, "wall_share": 0.9308, "validation_over_training": 13.456, "errors": 0}
ok
test_referee_tier_vs_promotion_success (__main__.ValidationRecordTiers.test_referee_tier_vs_promotion_success)
T-17 GPT review: 'tiers' / on_time are the referee's; a success past the validation time limit keeps its ... ok
test_reserve_of_selection_used_by_nothing_else (__main__.ValidationSeedGuard.test_reserve_of_selection_used_by_nothing_else)
大脑 2026-12-01: VALIDATION_SEED is a reserve of the registry's selection namespace and equals no seed ... ok

----------------------------------------------------------------------
Ran 19 tests in 152.272s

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
Ran 9 tests in 256.575s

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

$ python -B scripts/test_usvb_trace.py arm station_keeping_calm off <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\sk_trace_kqe1bflj 9000
[TRACE] off (USVB_TRACE=0)
USVB-TRACE-ARM station_keeping_calm off cert=2f25e7485a027674 steps=9000 records=2 OK

[exit 0]

$ python -B tasks\harbor_mission\test_a11_harbour.py
test_failure_tiers_from_the_trainer_reward (__main__.FailureTiers.test_failure_tiers_from_the_trainer_reward) ... ok
test_clock_and_divisors (__main__.Observation.test_clock_and_divisors) ... ok
test_old_clearance_terms_out_new_term_in (__main__.Obstacle.test_old_clearance_terms_out_new_term_in)
rw_obstacle: diff = -(new charge) + (barrier + log proximity term), the old part recomputed here from the ... ok
test_carried_and_refused (__main__.Preflight.test_carried_and_refused) ... ok
test_same_trajectory_returns (__main__.TenVersusSixty.test_same_trajectory_returns) ... ok

----------------------------------------------------------------------
Ran 5 tests in 322.956s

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

$ python -B <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py
test_S1_starts (__main__.InCircleStarts.test_S1_starts) ... ok
test_no_dynamic_no_appearing (__main__.Mix.test_no_dynamic_no_appearing) ... FAIL
test_H1_full_hold_and_arrival (__main__.Reward.test_H1_full_hold_and_arrival) ... ok
test_H1_pays_once_per_tick_rule (__main__.Reward.test_H1_pays_once_per_tick_rule)
Out and back in before a+20 (allowed: the settle phase) then a full hold: still at most 15.0 in all. ... ok
test_H2_clawback_on_exit (__main__.Reward.test_H2_clawback_on_exit) ... ok
test_P1_approach_single_ticks (__main__.Reward.test_P1_approach_single_ticks) ... ok
test_200_ticks (__main__.Rollout.test_200_ticks) ... ok
test_C1_crash (__main__.Switches.test_C1_crash) ... ok
test_preflight_and_obs (__main__.Switches.test_preflight_and_obs) ... ok

======================================================================
FAIL: test_no_dynamic_no_appearing (__main__.Mix.test_no_dynamic_no_appearing)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112\PPO_DESIGN_20261210\20_新题需求\acceptance\test_accept_station_keeping.py", line 226, in test_no_dynamic_no_appearing
    self.assertEqual(lvl[1], lvl[2])
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^
AssertionError: 5489 != 5483

----------------------------------------------------------------------
Ran 9 tests in 192.480s

FAILED (failures=1)

  SK starts: {'formal': 19, 's0': 5, 'held': 8}, S values [0.0, 0.0, 0.0, 0.0, 0.0, 42.2, 42.9, 45.6, 45.9, 51.2, 61.6, 64.3, 67.5]

  SK d1_d2 schedule: families {'calm': 4388, 'current': 2193, 'wind': 2196, 'perception': 2192, 'waves': 2194, 'actuator': 2197}, levels {0: 4388, 1: 5489, 2: 5483}

  SK row 0: tts 81.83 (direct+80 84.07, std 86.11, v2 86.51) -> arrival 65.000, hold 15.0000

  SK row 1: tts 83.70 (direct+80 84.10, std 86.15, v2 86.56) -> arrival 65.000, hold 15.0000

  SK rollout: {'ticks': 200, 'episode_ends': 0, 'obs_dim': 45}

[exit 1]

$ python -B scripts/test_usvb_trace.py arm station_keeping_calm on <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\sk_trace_kqe1bflj 9000
[TRACE] on -> <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\sk_trace_kqe1bflj\station_keeping_calm\cert.traces (off: USVB_TRACE=0)
[TRACE] 2 episode traces -> <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\sk_trace_kqe1bflj\station_keeping_calm\cert.traces (0.0 MB gz, 0 inconsistent, OK)
PASS station_keeping_calm_tracer_alive  []
PASS station_keeping_calm_one_trace_per_record  {'traces': 2, 'records': 2}
PASS station_keeping_calm_index_written
PASS station_keeping_calm_e0_j0_samples_eq_steps_plus_1  {'samples': 6267, 'steps': 6266}
PASS station_keeping_calm_e0_j0_terminal_code  {'episode_elapsed_s': 104.43333333333334, 'min_clearance_m': None, 'outcome': 'success', 'success': True, 'terminal_code': 3, 'terminal_code_name': 'timeout', 'termination_reason': 'timeout', 'time_to_finish_s': 104.43333435058594}
PASS station_keeping_calm_e0_j0_consistency  []
PASS station_keeping_calm_e0_j0_decode
PASS station_keeping_calm_e0_j0_record_embedded
TRACE station_keeping_calm_e0_j0 e000_j000.trace.json.gz samples=6267 bytes=14343 reason=timeout contacts=[] haz={'appearing': None, 'intruder': None, 'intruder_ghost': None}
PASS station_keeping_calm_e1_j0_samples_eq_steps_plus_1  {'samples': 6277, 'steps': 6276}
PASS station_keeping_calm_e1_j0_terminal_code  {'episode_elapsed_s': 104.6, 'min_clearance_m': None, 'outcome': 'success', 'success': True, 'terminal_code': 3, 'terminal_code_name': 'timeout', 'termination_reason': 'timeout', 'time_to_finish_s': 104.5999984741211}
PASS station_keeping_calm_e1_j0_consistency  []
PASS station_keeping_calm_e1_j0_decode
PASS station_keeping_calm_e1_j0_record_embedded
TRACE station_keeping_calm_e1_j0 e001_j000.trace.json.gz samples=6277 bytes=15339 reason=timeout contacts=[] haz={'appearing': None, 'intruder': None, 'intruder_ghost': None}
USVB-TRACE-ARM station_keeping_calm on cert=2f25e7485a027674 steps=9000 records=2 OK

[exit 0]

$ python -B scripts/test_usvb_trace.py compare <LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\sk_trace_kqe1bflj
PASS station_keeping_calm_certificate_bit_identical_on_vs_off  {'off': '2f25e7485a0276741058bf89d8cf40f0224a1b2c65145367b375ece8de8c8c85', 'on': '2f25e7485a0276741058bf89d8cf40f0224a1b2c65145367b375ece8de8c8c85', 'records': 2, 'steps': 9000, 'shims': ['robot.data position views']}
PASS station_keeping_calm_env_outputs_bit_identical_on_vs_off  {'off': '47228097528f6a187c378efda3ffc455d09954686594f227f79621daa97ee68e', 'on': '47228097528f6a187c378efda3ffc455d09954686594f227f79621daa97ee68e'}
PASS station_keeping_calm_records_nonempty  2
PASS station_keeping_calm_off_wrote_no_traces
PASS station_keeping_calm_trace_checks  {'checks': 13, 'fails': []}
USVB-TRACE-COMPARE 5/5 PASS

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
Ran 16 tests in 292.070s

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
Ran 8 tests in 165.486s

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

$ python -B -m pytest -p no:cacheprovider -q scripts/test_classical_traces.py::test_station_keeping_baseline_traces
.                                                                        [100%]
1 passed in 50.08s
Exception ignored in atexit callback <function cleanup_numbered_dir at 0x000001FC98B02DE0>:
Traceback (most recent call last):
  File "<LOCAL>/Python313\Lib\site-packages\_pytest\pathlib.py", line 374, in cleanup_numbered_dir
    cleanup_dead_symlinks(root)
  File "<LOCAL>/Python313\Lib\site-packages\_pytest\pathlib.py", line 359, in cleanup_dead_symlinks
    if not left_dir.resolve().exists():
  File "<LOCAL>/Python313\Lib\pathlib\_abc.py", line 450, in exists
    self.stat(follow_symlinks=follow_symlinks)
  File "<LOCAL>/Python313\Lib\pathlib\_local.py", line 515, in stat
    return os.stat(self, follow_symlinks=follow_symlinks)
PermissionError: [WinError 5] 拒绝访问。: '<LOCAL>/AppData\\Local\\Temp\\pytest-of-<USER>\\pytest-current'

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
Ran 8 tests in 226.729s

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
Ran 16 tests in 109.245s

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

$ python -B tasks/station_keeping/tests_journal/test_station_journal_legacy.py
test_d10_rename_of_the_d1_calm_class (__main__.CfgLegacyIdentityTests.test_d10_rename_of_the_d1_calm_class) ... ok
test_envcfg_differs_only_by_the_post_init_journal_branch (__main__.CfgLegacyIdentityTests.test_envcfg_differs_only_by_the_post_init_journal_branch) ... ok
test_journal_ids_do_not_point_at_family_cfg_classes (__main__.CfgLegacyIdentityTests.test_journal_ids_do_not_point_at_family_cfg_classes) ... ok
test_legacy_cfg_sources_unchanged (__main__.CfgLegacyIdentityTests.test_legacy_cfg_sources_unchanged) ... ok
test_direct_comparison_with_fbase_when_present (__main__.EnvLegacyIdentityTests.test_direct_comparison_with_fbase_when_present) ... ok
test_e2_station_proof_keeps_using_the_d3_proof_copy (__main__.EnvLegacyIdentityTests.test_e2_station_proof_keeps_using_the_d3_proof_copy) ... ok
test_every_legacy_method_source_is_byte_identical_to_fbase (__main__.EnvLegacyIdentityTests.test_every_legacy_method_source_is_byte_identical_to_fbase) ... ok
test_init_differs_only_by_the_leading_journal_branch (__main__.EnvLegacyIdentityTests.test_init_differs_only_by_the_leading_journal_branch) ... ok
test_mixin_composed_and_legacy_publisher_replaced_only_in_journal_code (__main__.EnvLegacyIdentityTests.test_mixin_composed_and_legacy_publisher_replaced_only_in_journal_code) ... ok
test_new_methods_are_journal_only_and_bound_on_the_instance (__main__.EnvLegacyIdentityTests.test_new_methods_are_journal_only_and_bound_on_the_instance) ... ok

----------------------------------------------------------------------
Ran 10 tests in 0.223s

OK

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
Ran 24 tests in 123.760s

OK


[exit 0]

$ python -B tasks\station_keeping\test_station_error_metrics.py
PASS test_stationary_vessel_has_zero_error
PASS test_constant_displacement_is_reported_exactly
PASS test_final_60_seconds_excludes_earlier_samples
PASS test_mid_episode_partial_reset_does_not_leak_samples
PASS test_p95_uses_linear_quantile_interpolation
PASS test_station_evaluators_serialize_all_four_fields
PASS test_environment_records_after_existing_done_logic_and_resets_per_env
7/7 station-error tests passed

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
Ran 7 tests in 581.430s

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
Ran 28 tests in 38.302s

OK

[exit 0]

$ python -B tasks/docking/test_a11_eval_docking.py
test_10hz_clock_speed_divisor (__main__.EvalObservation.test_10hz_clock_speed_divisor) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-thho_sjg\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-thho_sjg\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 45 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 45 observation numbers, the evaluation builds 46; checkpoint value takes 45 observation numbers, the evaluation builds 46
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-thho_sjg\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 46 observation numbers, the training run trained with 47 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 47 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 46; checkpoint value takes 47 observation numbers, the evaluation builds 46
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-thho_sjg\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-thho_sjg\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 48 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 46; checkpoint value takes 48 observation numbers, the evaluation builds 46
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-thho_sjg\run: obs_speed_norm: the evaluation builds 'fixed2', the training run 'vessel_top'
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 5 tests in 75.547s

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
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-thho_sjg\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-thho_sjg\\stranger.pt (sha256 2c3dd8c17d6c143bf77fa8b3765b29c0c835d88c0de24d19da830c66320d2a98) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 45 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 45 observation numbers, the evaluation builds 46; checkpoint value takes 45 observation numbers, the evaluation builds 46",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-thho_sjg\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-thho_sjg\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-thho_sjg\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-thho_sjg\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 48 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 46; checkpoint value takes 48 observation numbers, the evaluation builds 46",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-thho_sjg\\run: obs_speed_norm: the evaluation builds 'fixed2', the training run 'vessel_top'",
  "task differs from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-thho_sjg\\run: obs_dim: the evaluation builds 44, the training run 46; task: the evaluation runs 'journal:reach', the training run trained 'docking'",
  "trained width the env does not give": "install: the evaluation built 46 observation numbers, the training run trained with 47 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 47 observation numbers, the evaluation builds 46; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 46; checkpoint value takes"
 },
 "task": "journal:docking",
 "trained_obs_dim": 46
}

  {"steps": 200, "task": "journal:docking", "tensors_compared": 1001}

[exit 0]

$ python -B tasks\station_keeping\tests_journal\test_a11_eval_station_keeping.py
test_10hz_clock_timer_divisors (__main__.EvalObservation.test_10hz_clock_timer_divisors) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_b06_hold_only (__main__.EvalObservation.test_b06_hold_only) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen)
Negative controls: an evaluation one switch off from the training FAILS the equality (clock, rate, timer, ... ok
test_tables_match_the_trainer (__main__.Launcher.test_tables_match_the_trainer) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-qedgbl1n\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-qedgbl1n\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 44 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 44 observation numbers, the evaluation builds 45; checkpoint value takes 44 observation numbers, the evaluation builds 45
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-qedgbl1n\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 45 observation numbers, the training run trained with 46 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 46 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 46 observation numbers, the evaluation builds 45; checkpoint value takes 46 observation numbers, the evaluation builds 45
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-qedgbl1n\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "station_keeping", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 3, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "on", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-qedgbl1n\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 47 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 45; checkpoint value takes 47 observation numbers, the evaluation builds 45
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-qedgbl1n\run: obs_sk_timer: the evaluation builds 'off', the training run 'on'
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 7 tests in 81.667s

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
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-qedgbl1n\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-qedgbl1n\\stranger.pt (sha256 414d8dd72f872fdca56414533feda26a951c8a49b9110eb6df66cf0e0886ee4b) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 44 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 44 observation numbers, the evaluation builds 45; checkpoint value takes 44 observation numbers, the evaluation builds 45",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-qedgbl1n\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-qedgbl1n\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-qedgbl1n\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-qedgbl1n\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 47 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 45; checkpoint value takes 47 observation numbers, the evaluation builds 45",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-qedgbl1n\\run: obs_sk_timer: the evaluation builds 'off', the training run 'on'",
  "task differs from the run": "prepare: obs_sk_timer=on is not carried by the hazard_nav family (task reach)",
  "trained width the env does not give": "install: the evaluation built 45 observation numbers, the training run trained with 46 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 46 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 46 observation numbers, the evaluation builds 45; checkpoint value takes"
 },
 "task": "journal:station_keeping",
 "trained_obs_dim": 45
}

  {"steps": 200, "task": "journal:station_keeping", "tensors_compared": 1001}

[exit 0]

$ python -B tasks\station_keeping\tests_journal\test_g11_sync_free.py
test_entry_checks_raise_the_reference_errors_in_order (__main__.G11StationKeeping.test_entry_checks_raise_the_reference_errors_in_order) ... ok
test_last_any_finished_tracks_the_codes (__main__.G11StationKeeping.test_last_any_finished_tracks_the_codes) ... ok
test_publish_equals_reference (__main__.G11StationKeeping.test_publish_equals_reference) ... ok

----------------------------------------------------------------------
Ran 3 tests in 0.326s

OK

[exit 0]

$ python -B tasks\hazard_nav\test_deadline_uncap_env.py
test_a11_lines (__main__.DeadlineUncapEnv.test_a11_lines) ... ok
test_v1_unchanged (__main__.DeadlineUncapEnv.test_v1_unchanged) ... ok
test_vnext_runs_to_the_extreme_time_past_the_frozen_deadline (__main__.DeadlineUncapEnv.test_vnext_runs_to_the_extreme_time_past_the_frozen_deadline) ... ok

----------------------------------------------------------------------
Ran 3 tests in 214.613s

OK
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'
[WARN] Static water visualization could not be created: No module named 'omni'
[WARN] Hazard visualization could not be created: No module named 'omni'

[exit 0]

$ python -B tasks\station_keeping\tests_journal\test_g23e_station_approach.py
test_blueboat_d1_is_refused_at_setup (__main__.EnvPath.test_blueboat_d1_is_refused_at_setup) ... ok
test_blueboat_d2_runs_the_approach_design (__main__.EnvPath.test_blueboat_d2_runs_the_approach_design) ... ERROR
test_env_reads_the_approach_folder (__main__.ShippedPools.test_env_reads_the_approach_folder) ... ok
test_excluded_tier_is_refused (__main__.ShippedPools.test_excluded_tier_is_refused) ... ok
test_forged_not_applicable_records_are_refused (__main__.ShippedPools.test_forged_not_applicable_records_are_refused) ... ok
test_in_memory_admission_reproduces_the_shipped_records (__main__.ShippedPools.test_in_memory_admission_reproduces_the_shipped_records) ... ok
test_not_applicable_tiers_and_counts (__main__.ShippedPools.test_not_applicable_tiers_and_counts) ... ok
test_side_balance (__main__.ShippedPools.test_side_balance) ... ok

======================================================================
ERROR: test_blueboat_d2_runs_the_approach_design (__main__.EnvPath.test_blueboat_d2_runs_the_approach_design)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_g23e_station_approach.py", line 151, in test_blueboat_d2_runs_the_approach_design
    self.assertTrue(rel["applies"])
                    ~~~^^^^^^^^^^^
TypeError: 'NoneType' object is not subscriptable

----------------------------------------------------------------------
Ran 8 tests in 2.759s

FAILED (errors=1)

[exit 1]

$ python -B tasks\station_keeping\tests_journal\test_sk_vnext_late_interval.py
test_cap_equal_frozen_v1_bitwise (__main__.SkVnextLateInterval.test_cap_equal_frozen_v1_bitwise) ... ok
test_cap_equal_frozen_vnext_bitwise (__main__.SkVnextLateInterval.test_cap_equal_frozen_vnext_bitwise) ... ok
test_cap_past_frozen_moves_late_interval (__main__.SkVnextLateInterval.test_cap_past_frozen_moves_late_interval) ... ok
test_real_vnext_helper_does_not_raise (__main__.SkVnextLateInterval.test_real_vnext_helper_does_not_raise) ... ok

----------------------------------------------------------------------
Ran 4 tests in 1.013s

OK

  real v-next: frozen [104.433, 104.6, 100.75] -> caps [108.717, 108.8, 106.8]

[exit 0]

$ python -B tasks/harbor_mission/test_a11_eval_harbour.py
test_10hz_clock_divisors (__main__.EvalObservation.test_10hz_clock_divisors) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-czm83qxf\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-czm83qxf\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 50 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 51; checkpoint value takes 50 observation numbers, the evaluation builds 51
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-czm83qxf\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 51 observation numbers, the training run trained with 52 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 52 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 52 observation numbers, the evaluation builds 51; checkpoint value takes 52 observation numbers, the evaluation builds 51
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-czm83qxf\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "harbor_mission", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "vessel_rmax"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-czm83qxf\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 53 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 53 observation numbers, the evaluation builds 51; checkpoint value takes 53 observation numbers, the evaluation builds 51
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-czm83qxf\run: obs_yawrate_norm: the evaluation builds 'fixed', the training run 'vessel_rmax'
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 5 tests in 163.241s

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
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-czm83qxf\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-czm83qxf\\stranger.pt (sha256 a1ccd0e3f1350633e59f10ef70eacc29ee26d484da2b2e0c73d7a06fd4d1ecd2) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 50 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 51; checkpoint value takes 50 observation numbers, the evaluation builds 51",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-czm83qxf\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-czm83qxf\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-czm83qxf\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-czm83qxf\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 53 observation numbers, the evaluation builds 51; checkpoint state_preprocessor takes 53 observation numbers, the evaluation builds 51; checkpoint value takes 53 observation numbers, the evaluation builds 51",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-czm83qxf\\run: obs_yawrate_norm: the evaluation builds 'fixed', the training run 'vessel_rmax'",
  "task differs from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-czm83qxf\\run: obs_dim: the evaluation builds 44, the training run 51; task: the evaluation runs 'journal:reach', the training run trained 'harbour_mission'",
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

$ python -B tasks\station_keeping\tests_journal\test_station_appearing_g20.py
test_beyond_grid_key_runs_d0_with_the_single_reason (__main__.BeyondGrid.test_beyond_grid_key_runs_d0_with_the_single_reason) ... ERROR
test_every_admitted_key_triggers_within_one_control_step (__main__.NominalReplayTrigger.test_every_admitted_key_triggers_within_one_control_step) ... ok
test_blueboat_d1_is_refused_at_reset (__main__.TriggerAtDeclaredGap.test_blueboat_d1_is_refused_at_reset) ... FAIL
test_contact_terminates_with_a_collision (__main__.TriggerAtDeclaredGap.test_contact_terminates_with_a_collision) ... ERROR
test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) ... 
  test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) (dose=2) ... ERROR
  test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) (dose=3) ... ERROR
  test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) (dose=4) ... ERROR
test_wamv_triggers_at_the_declared_gap (__main__.TriggerAtDeclaredGap.test_wamv_triggers_at_the_declared_gap) ... ERROR
test_route_block_keeps_the_station_clear (__main__.Wiring.test_route_block_keeps_the_station_clear) ... ok
test_slot_storage_and_header (__main__.Wiring.test_slot_storage_and_header) ... ERROR
test_d0_is_bit_identical_to_the_suite_absent_blueboat (__main__.ZeroDoseIdentity.test_d0_is_bit_identical_to_the_suite_absent_blueboat) ... ok
test_d0_is_bit_identical_to_the_suite_absent_wamv (__main__.ZeroDoseIdentity.test_d0_is_bit_identical_to_the_suite_absent_wamv) ... ok

======================================================================
ERROR: test_beyond_grid_key_runs_d0_with_the_single_reason (__main__.BeyondGrid.test_beyond_grid_key_runs_d0_with_the_single_reason)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 257, in test_beyond_grid_key_runs_d0_with_the_single_reason
    self.assertFalse(env._appearing_bridge.rows[row]["active"])
                     ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^
KeyError: 'active'

======================================================================
ERROR: test_contact_terminates_with_a_collision (__main__.TriggerAtDeclaredGap.test_contact_terminates_with_a_collision)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 188, in test_contact_terminates_with_a_collision
    env, row = self.run_dose("blueboat_v2", 2)
               ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 137, in run_dose
    self.assertTrue(bridge.rows[row]["active"])
                    ~~~~~~~~~~~~~~~~^^^^^^^^^^
KeyError: 'active'

======================================================================
ERROR: test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) (dose=2)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 173, in test_every_dose_triggers_at_the_declared_gap_blueboat
    self.run_dose("blueboat_v2", dose)
    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 137, in run_dose
    self.assertTrue(bridge.rows[row]["active"])
                    ~~~~~~~~~~~~~~~~^^^^^^^^^^
KeyError: 'active'

======================================================================
ERROR: test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) (dose=3)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 173, in test_every_dose_triggers_at_the_declared_gap_blueboat
    self.run_dose("blueboat_v2", dose)
    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 137, in run_dose
    self.assertTrue(bridge.rows[row]["active"])
                    ~~~~~~~~~~~~~~~~^^^^^^^^^^
KeyError: 'active'

======================================================================
ERROR: test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) (dose=4)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 173, in test_every_dose_triggers_at_the_declared_gap_blueboat
    self.run_dose("blueboat_v2", dose)
    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 137, in run_dose
    self.assertTrue(bridge.rows[row]["active"])
                    ~~~~~~~~~~~~~~~~^^^^^^^^^^
KeyError: 'active'

======================================================================
ERROR: test_wamv_triggers_at_the_declared_gap (__main__.TriggerAtDeclaredGap.test_wamv_triggers_at_the_declared_gap)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 178, in test_wamv_triggers_at_the_declared_gap
    self.run_dose("wamv_vrx_v2_opt1", AC.MAIN_DOSES[-1])
    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 137, in run_dose
    self.assertTrue(bridge.rows[row]["active"])
                    ~~~~~~~~~~~~~~~~^^^^^^^^^^
KeyError: 'active'

======================================================================
ERROR: test_slot_storage_and_header (__main__.Wiring.test_slot_storage_and_header)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 92, in test_slot_storage_and_header
    self.assertTrue(header["pool_pinned"])
                    ~~~~~~^^^^^^^^^^^^^^^
KeyError: 'pool_pinned'

======================================================================
FAIL: test_blueboat_d1_is_refused_at_reset (__main__.TriggerAtDeclaredGap.test_blueboat_d1_is_refused_at_reset)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 184, in test_blueboat_d1_is_refused_at_reset
    with self.assertRaisesRegex(ValueError, "not applicable by design"):
         ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: ValueError not raised

----------------------------------------------------------------------
Ran 10 tests in 16.248s

FAILED (failures=1, errors=7)

[exit 1]

$ python -B tasks/path_following/tests_journal/test_train_mix_d2_env.py
test_delivery_ledger_counts_every_release_once (__main__.TrainMixD2PathFollowingEnv.test_delivery_ledger_counts_every_release_once)
GPT r2 item 2: a channel that released is `released` however its episode ends: still running at the ... ok
test_mixture_naming_another_sa_rule_is_refused_at_reset (__main__.TrainMixD2PathFollowingEnv.test_mixture_naming_another_sa_rule_is_refused_at_reset)
GPT r1 item 2: the mixture's hazard_rule (stamped, in the digest) must be the rule this process runs. ... ok
test_path_following (__main__.TrainMixD2PathFollowingEnv.test_path_following) ... ok
test_run20261210_02_real_a11_park_ends_every_class_at_its_tiers5_deadline (__main__.TrainMixD2PathFollowingEnv.test_run20261210_02_real_a11_park_ends_every_class_at_its_tiers5_deadline)
RUN20261210-02 finding A on the real env: with the real trainings' A11 block, a parked boat's episode ends by ... ok

----------------------------------------------------------------------
Ran 4 tests in 85.709s

OK
checker on the staggered run: {'E0 integrity': True, 'E1 spawn_d2': True, 'E2 health_d2': False, 'E3 timeout_d2': False, 'E4 release_appearing': False, 'E4 release_dynamic': False}

path_following: 96 finished episodes, 9 with a D2 hazard, 12 wave spawns (5 on the D2 sea); seen [('actuator.cap', 1), ('actuator.cap', 2), ('actuator.gain', 1), ('actuator.gain', 2), ('actuator.resistance', 1), ('actuator.resistance', 2), ('appearing', 1), ('appearing', 2), ('calm', 0), ('current', 1), ('current', 2), ('dynamic', 1), ('dynamic', 2), ('perception.bias', 1), ('perception.bias', 2), ('perception.latency', 1), ('perception.latency', 2), ('perception.noise', 1), ('perception.noise', 2), ('waves', 1), ('waves', 2), ('wind', 1), ('wind', 2)]
delivery (assigned, unavailable, released) {'appearing@D1': (4, 0, 0), 'appearing@D2': (4, 0, 0), 'dynamic@D1': (5, 2, 0), 'dynamic@D2': (6, 1, 0)}

real-A11 park: 12 first episodes ended (['out_of_bounds', 'timeout']), classes [('actuator.lag', 2), ('calm', 0), ('dynamic', 1), ('dynamic', 2), ('waves', 1), ('wind', 2)]
StepHold {'macro_steps': 651, 'mid_hold_ends': 8, 'timeouts_moved_to_terminated': 11}; guard {'done_rows': 12, 'extreme_time_end_rows': 11, 'mismatches': 0}
checker E3 (training + park): tiers5 True, runtime_cap False

[exit 0]

$ python -B - tasks\station_keeping\tests_journal\test_g23e_station_approach.py (pre-03 source comparison)
test_blueboat_d1_is_refused_at_setup (__main__.EnvPath.test_blueboat_d1_is_refused_at_setup) ... ok
test_blueboat_d2_runs_the_approach_design (__main__.EnvPath.test_blueboat_d2_runs_the_approach_design) ... ERROR
test_env_reads_the_approach_folder (__main__.ShippedPools.test_env_reads_the_approach_folder) ... ok
test_excluded_tier_is_refused (__main__.ShippedPools.test_excluded_tier_is_refused) ... ok
test_forged_not_applicable_records_are_refused (__main__.ShippedPools.test_forged_not_applicable_records_are_refused) ... ok
test_in_memory_admission_reproduces_the_shipped_records (__main__.ShippedPools.test_in_memory_admission_reproduces_the_shipped_records) ... ok
test_not_applicable_tiers_and_counts (__main__.ShippedPools.test_not_applicable_tiers_and_counts) ... ok
test_side_balance (__main__.ShippedPools.test_side_balance) ... ok

======================================================================
ERROR: test_blueboat_d2_runs_the_approach_design (__main__.EnvPath.test_blueboat_d2_runs_the_approach_design)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_g23e_station_approach.py", line 151, in test_blueboat_d2_runs_the_approach_design
    self.assertTrue(rel["applies"])
                    ~~~^^^^^^^^^^^
TypeError: 'NoneType' object is not subscriptable

----------------------------------------------------------------------
Ran 8 tests in 3.114s

FAILED (errors=1)

[exit 1]

$ python -B - tasks\station_keeping\tests_journal\test_station_appearing_g20.py (pre-03 source comparison)
test_beyond_grid_key_runs_d0_with_the_single_reason (__main__.BeyondGrid.test_beyond_grid_key_runs_d0_with_the_single_reason) ... ERROR
test_every_admitted_key_triggers_within_one_control_step (__main__.NominalReplayTrigger.test_every_admitted_key_triggers_within_one_control_step) ... ok
test_blueboat_d1_is_refused_at_reset (__main__.TriggerAtDeclaredGap.test_blueboat_d1_is_refused_at_reset) ... FAIL
test_contact_terminates_with_a_collision (__main__.TriggerAtDeclaredGap.test_contact_terminates_with_a_collision) ... ERROR
test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) ... 
  test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) (dose=2) ... ERROR
  test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) (dose=3) ... ERROR
  test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) (dose=4) ... ERROR
test_wamv_triggers_at_the_declared_gap (__main__.TriggerAtDeclaredGap.test_wamv_triggers_at_the_declared_gap) ... ERROR
test_route_block_keeps_the_station_clear (__main__.Wiring.test_route_block_keeps_the_station_clear) ... ok
test_slot_storage_and_header (__main__.Wiring.test_slot_storage_and_header) ... ERROR
test_d0_is_bit_identical_to_the_suite_absent_blueboat (__main__.ZeroDoseIdentity.test_d0_is_bit_identical_to_the_suite_absent_blueboat) ... ok
test_d0_is_bit_identical_to_the_suite_absent_wamv (__main__.ZeroDoseIdentity.test_d0_is_bit_identical_to_the_suite_absent_wamv) ... ok

======================================================================
ERROR: test_beyond_grid_key_runs_d0_with_the_single_reason (__main__.BeyondGrid.test_beyond_grid_key_runs_d0_with_the_single_reason)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 257, in test_beyond_grid_key_runs_d0_with_the_single_reason
    self.assertFalse(env._appearing_bridge.rows[row]["active"])
                     ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^
KeyError: 'active'

======================================================================
ERROR: test_contact_terminates_with_a_collision (__main__.TriggerAtDeclaredGap.test_contact_terminates_with_a_collision)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 188, in test_contact_terminates_with_a_collision
    env, row = self.run_dose("blueboat_v2", 2)
               ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 137, in run_dose
    self.assertTrue(bridge.rows[row]["active"])
                    ~~~~~~~~~~~~~~~~^^^^^^^^^^
KeyError: 'active'

======================================================================
ERROR: test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) (dose=2)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 173, in test_every_dose_triggers_at_the_declared_gap_blueboat
    self.run_dose("blueboat_v2", dose)
    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 137, in run_dose
    self.assertTrue(bridge.rows[row]["active"])
                    ~~~~~~~~~~~~~~~~^^^^^^^^^^
KeyError: 'active'

======================================================================
ERROR: test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) (dose=3)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 173, in test_every_dose_triggers_at_the_declared_gap_blueboat
    self.run_dose("blueboat_v2", dose)
    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 137, in run_dose
    self.assertTrue(bridge.rows[row]["active"])
                    ~~~~~~~~~~~~~~~~^^^^^^^^^^
KeyError: 'active'

======================================================================
ERROR: test_every_dose_triggers_at_the_declared_gap_blueboat (__main__.TriggerAtDeclaredGap.test_every_dose_triggers_at_the_declared_gap_blueboat) (dose=4)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 173, in test_every_dose_triggers_at_the_declared_gap_blueboat
    self.run_dose("blueboat_v2", dose)
    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 137, in run_dose
    self.assertTrue(bridge.rows[row]["active"])
                    ~~~~~~~~~~~~~~~~^^^^^^^^^^
KeyError: 'active'

======================================================================
ERROR: test_wamv_triggers_at_the_declared_gap (__main__.TriggerAtDeclaredGap.test_wamv_triggers_at_the_declared_gap)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 178, in test_wamv_triggers_at_the_declared_gap
    self.run_dose("wamv_vrx_v2_opt1", AC.MAIN_DOSES[-1])
    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 137, in run_dose
    self.assertTrue(bridge.rows[row]["active"])
                    ~~~~~~~~~~~~~~~~^^^^^^^^^^
KeyError: 'active'

======================================================================
ERROR: test_slot_storage_and_header (__main__.Wiring.test_slot_storage_and_header)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 92, in test_slot_storage_and_header
    self.assertTrue(header["pool_pinned"])
                    ~~~~~~^^^^^^^^^^^^^^^
KeyError: 'pool_pinned'

======================================================================
FAIL: test_blueboat_d1_is_refused_at_reset (__main__.TriggerAtDeclaredGap.test_blueboat_d1_is_refused_at_reset)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_appearing_g20.py", line 184, in test_blueboat_d1_is_refused_at_reset
    with self.assertRaisesRegex(ValueError, "not applicable by design"):
         ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: ValueError not raised

----------------------------------------------------------------------
Ran 10 tests in 16.221s

FAILED (failures=1, errors=7)

[exit 1]

$ python -B tasks/harbor_mission/test_a11_harbour_astern_refund.py
test_on_vs_off (__main__.FamilyRefund.test_on_vs_off) ... ok

----------------------------------------------------------------------
Ran 1 test in 231.867s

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
Ran 7 tests in 317.317s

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

$ python -B tasks\station_keeping\tests_journal\test_station_journal_d16.py
test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) ... 
  test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) (dose=2) ... FAIL
  test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) (dose=3) ... FAIL
  test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) (dose=4) ... FAIL
test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) ... FAIL
test_pairing_other_suites_and_unexposed_for_dynamic (__main__.ForcedRejectionTests.test_pairing_other_suites_and_unexposed_for_dynamic) ... ERROR
test_real_e4_rejection_and_the_pool_view (__main__.ForcedRejectionTests.test_real_e4_rejection_and_the_pool_view) ... ok

======================================================================
ERROR: test_pairing_other_suites_and_unexposed_for_dynamic (__main__.ForcedRejectionTests.test_pairing_other_suites_and_unexposed_for_dynamic)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d16.py", line 219, in test_pairing_other_suites_and_unexposed_for_dynamic
    summary = pairing.validate_pair(self.level(0)[0][0], self.level(3)[0][0], "dynamic")
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\conditions\pairing.py", line 508, in validate_pair
    raise PairingError(f"no treatment difference: every primitive of {treatment!r} is identical")
_f4_tasks._shared.conditions.pairing.PairingError: no treatment difference: every primitive of 'dynamic' is identical

======================================================================
FAIL: test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) (dose=2)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d16.py", line 182, in test_not_admitted_key_runs_full_episodes_d0_to_d4
    self.assertEqual(payload["runtime"]["suite_dose"], dose)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 2

======================================================================
FAIL: test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) (dose=3)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d16.py", line 182, in test_not_admitted_key_runs_full_episodes_d0_to_d4
    self.assertEqual(payload["runtime"]["suite_dose"], dose)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 3

======================================================================
FAIL: test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) (dose=4)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d16.py", line 182, in test_not_admitted_key_runs_full_episodes_d0_to_d4
    self.assertEqual(payload["runtime"]["suite_dose"], dose)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 4

======================================================================
FAIL: test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d16.py", line 201, in test_not_admitted_key_runs_full_episodes_d0_to_d4
    self.assertEqual(len(admitted_hashes), len(DOSES))   # the admitted key IS exposed per dose
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 1 != 4

----------------------------------------------------------------------
Ran 3 tests in 225.725s

FAILED (failures=4, errors=1)

[exit 1]

$ python -B tasks\station_keeping\tests_journal\test_station_journal_env.py
test_journal_branch_rejects_legacy_names_and_ramp (__main__.CfgTests.test_journal_branch_rejects_legacy_names_and_ramp) ... ok
test_journal_cfg_fields_both_vessels (__main__.CfgTests.test_journal_cfg_fields_both_vessels) ... ok
test_legacy_and_jbase_calm_cfgs_stay_legacy (__main__.CfgTests.test_legacy_and_jbase_calm_cfgs_stay_legacy) ... ok
test_all_suites_on_blueboat (__main__.EnvTests.test_all_suites_on_blueboat) ... FAIL
test_all_suites_on_wamv (__main__.EnvTests.test_all_suites_on_wamv) ... FAIL
test_call_order_and_wrench_equal_direct_runtime (__main__.EnvTests.test_call_order_and_wrench_equal_direct_runtime) ... ok
test_journal_current_is_constant (__main__.EnvTests.test_journal_current_is_constant) ... ok
test_observation_uses_the_position_estimate (__main__.EnvTests.test_observation_uses_the_position_estimate) ... ok
test_pool_fail_closed (__main__.EnvTests.test_pool_fail_closed) ... ok
test_ray_block_point_return_visible_only (__main__.EnvTests.test_ray_block_point_return_visible_only) ... ok
test_reset_row_isolation (__main__.EnvTests.test_reset_row_isolation) ... ok
test_runtime_suite_must_match_the_admitted_suite (__main__.EnvTests.test_runtime_suite_must_match_the_admitted_suite) ... ok
test_validity_codes_survive_the_publisher (__main__.EnvTests.test_validity_codes_survive_the_publisher) ... ok
test_zero_dose_identity (__main__.EnvTests.test_zero_dose_identity) ... ok
test_hold_point_follows_the_layout (__main__.G6PublishedTargets.test_hold_point_follows_the_layout) ... ok

======================================================================
FAIL: test_all_suites_on_blueboat (__main__.EnvTests.test_all_suites_on_blueboat)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_env.py", line 272, in test_all_suites_on_blueboat
    self._all_suites("blueboat_v2")
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_env.py", line 254, in _all_suites
    self.assertEqual(envelope["payload"]["assignment"]["dose"], 2)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 2

======================================================================
FAIL: test_all_suites_on_wamv (__main__.EnvTests.test_all_suites_on_wamv)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_env.py", line 275, in test_all_suites_on_wamv
    self._all_suites("wamv_vrx_v2_opt1")
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_env.py", line 254, in _all_suites
    self.assertEqual(envelope["payload"]["assignment"]["dose"], 2)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 2

----------------------------------------------------------------------
Ran 15 tests in 3.623s

FAILED (failures=2)

[exit 1]

$ python -B tasks\station_keeping\tests_journal\test_station_journal_d24.py
test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) ... 
  test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) (dose=2) ... FAIL
  test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) (dose=3) ... FAIL
  test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) (dose=4) ... FAIL
test_preflight_errors_at_setup_and_reset (__main__.BeyondGridEnvTests.test_preflight_errors_at_setup_and_reset) ... ok
test_wamv_beyond_grid_reset_and_header (__main__.BeyondGridEnvTests.test_wamv_beyond_grid_reset_and_header) ... ok
test_beyond_grid_assignment_is_the_not_admitted_record (__main__.PoolGridTests.test_beyond_grid_assignment_is_the_not_admitted_record) ... ok
test_committed_pools_offered_grid_and_counts (__main__.PoolGridTests.test_committed_pools_offered_grid_and_counts) ... ok
test_keys_outside_the_grid_stay_preflight_errors (__main__.PoolGridTests.test_keys_outside_the_grid_stay_preflight_errors) ... ok
test_manifest_integrity_of_the_not_admitted_derivation (__main__.PoolGridTests.test_manifest_integrity_of_the_not_admitted_derivation) ... ok

======================================================================
FAIL: test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) (dose=2)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d24.py", line 221, in test_beyond_grid_episode_runs_at_every_level
    record, header0, header1, layout = self.run_level(dose)
                                       ~~~~~~~~~~~~~~^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d24.py", line 187, in run_level
    self.assertEqual(stamp["payload"]["assignment"]["dose"], dose)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 2

======================================================================
FAIL: test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) (dose=3)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d24.py", line 221, in test_beyond_grid_episode_runs_at_every_level
    record, header0, header1, layout = self.run_level(dose)
                                       ~~~~~~~~~~~~~~^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d24.py", line 187, in run_level
    self.assertEqual(stamp["payload"]["assignment"]["dose"], dose)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 3

======================================================================
FAIL: test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) (dose=4)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d24.py", line 221, in test_beyond_grid_episode_runs_at_every_level
    record, header0, header1, layout = self.run_level(dose)
                                       ~~~~~~~~~~~~~~^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d24.py", line 187, in run_level
    self.assertEqual(stamp["payload"]["assignment"]["dose"], dose)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 4

----------------------------------------------------------------------
Ran 7 tests in 48.529s

FAILED (failures=3)

[exit 1]

$ python -B tasks\hazard_nav\test_train_mbv2_d0_movers.py
test_eval_bridge_is_off (__main__.EvalPathUnchanged.test_eval_bridge_is_off) ... ok
test_eval_run_is_byte_identical_to_3fc027c (__main__.EvalPathUnchanged.test_eval_run_is_byte_identical_to_3fc027c) ... ok
test_d0_movers_only_on_the_basin (__main__.SweptContact.test_d0_movers_only_on_the_basin) ... ok
test_frozen_row_unchanged (__main__.SweptContact.test_frozen_row_unchanged) ... ok
test_moving_row_sweeps_with_the_movers_speed_bound (__main__.SweptContact.test_moving_row_sweeps_with_the_movers_speed_bound) ... ok
test_calm_arm (__main__.TrainingRows.test_calm_arm) ... ok
test_mixture_arm (__main__.TrainingRows.test_mixture_arm) ... ok

----------------------------------------------------------------------
Ran 7 tests in 479.964s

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

$ python -B tasks\station_keeping\tests_journal\test_station_twin_parity.py
test_py_hypot_is_bit_identical_to_math_hypot (__main__.HypotTests.test_py_hypot_is_bit_identical_to_math_hypot) ... ok
test_torch_hypot_alone_would_not_be_bit_exact (__main__.HypotTests.test_torch_hypot_alone_would_not_be_bit_exact) ... ok
test_200_randomized_traces_bitwise (__main__.TwinParityTests.test_200_randomized_traces_bitwise) ... ok
test_constructor_validation_is_the_scalar_one (__main__.TwinParityTests.test_constructor_validation_is_the_scalar_one) ... ok
test_reason_coverage (__main__.TwinParityTests.test_reason_coverage) ... ok
test_reset_row_isolation (__main__.TwinParityTests.test_reset_row_isolation) ... ok
test_step_guards_match_the_scalar_guards (__main__.TwinParityTests.test_step_guards_match_the_scalar_guards) ... ok

----------------------------------------------------------------------
Ran 7 tests in 16.284s

OK

[exit 0]

$ python -B tasks\station_keeping\tests_journal\test_station_referee_vnext.py
test_dwell_and_failure (__main__.JudgeTests.test_dwell_and_failure) ... ok
test_fastest_late (__main__.JudgeTests.test_fastest_late) ... ok
test_just_past_extreme_is_failure (__main__.JudgeTests.test_just_past_extreme_is_failure) ... ok
test_legacy_cap_kept_only_on_request (__main__.JudgeTests.test_legacy_cap_kept_only_on_request) ... ok
test_missing_length_gives_null_verdict (__main__.JudgeTests.test_missing_length_gives_null_verdict) ... ok
test_no_cap_at_frozen_deadline (__main__.JudgeTests.test_no_cap_at_frozen_deadline) ... ok
test_route_length_convention (__main__.JudgeTests.test_route_length_convention) ... ok
test_runtime_cap (__main__.JudgeTests.test_runtime_cap) ... ok
test_slowest_on_time (__main__.JudgeTests.test_slowest_on_time) ... ok
test_late_entry_cannot_finish_before_old_deadline (__main__.StationRule12Tests.test_late_entry_cannot_finish_before_old_deadline) ... ok
test_leave_and_return_inside_settle_window_succeeds (__main__.StationRule12Tests.test_leave_and_return_inside_settle_window_succeeds) ... ok
test_leave_during_hold_fails_at_exit (__main__.StationRule12Tests.test_leave_during_hold_fails_at_exit) ... ok
test_never_enters (__main__.StationRule12Tests.test_never_enters) ... ok
test_outside_at_settle_end_fails (__main__.StationRule12Tests.test_outside_at_settle_end_fails) ... ok
test_straight_hold_succeeds_at_a_plus_80 (__main__.StationRule12Tests.test_straight_hold_succeeds_at_a_plus_80) ... ok
test_v1_adds_no_field_and_keeps_the_legacy_verdict (__main__.StationRule12Tests.test_v1_adds_no_field_and_keeps_the_legacy_verdict) ... ok
test_fortress_columns (__main__.TableTests.test_fortress_columns) ... ok
test_lookup_max_over_components (__main__.TableTests.test_lookup_max_over_components) ... ok
test_pinned_hash_and_tamper_refused (__main__.TableTests.test_pinned_hash_and_tamper_refused) ... ok
test_version_guard (__main__.TableTests.test_version_guard) ... ok
test_v1_twin_unchanged_key_set (__main__.TwinVnextParityTests.test_v1_twin_unchanged_key_set) ... ok
test_vnext_twin_bitwise (__main__.TwinVnextParityTests.test_vnext_twin_bitwise) ... ok

----------------------------------------------------------------------
Ran 22 tests in 60.155s

OK

[exit 0]

$ python -B - tasks\station_keeping\tests_journal\test_station_journal_env.py (pre-03 source comparison)
test_journal_branch_rejects_legacy_names_and_ramp (__main__.CfgTests.test_journal_branch_rejects_legacy_names_and_ramp) ... ok
test_journal_cfg_fields_both_vessels (__main__.CfgTests.test_journal_cfg_fields_both_vessels) ... ok
test_legacy_and_jbase_calm_cfgs_stay_legacy (__main__.CfgTests.test_legacy_and_jbase_calm_cfgs_stay_legacy) ... ok
test_all_suites_on_blueboat (__main__.EnvTests.test_all_suites_on_blueboat) ... FAIL
test_all_suites_on_wamv (__main__.EnvTests.test_all_suites_on_wamv) ... FAIL
test_call_order_and_wrench_equal_direct_runtime (__main__.EnvTests.test_call_order_and_wrench_equal_direct_runtime) ... ok
test_journal_current_is_constant (__main__.EnvTests.test_journal_current_is_constant) ... ok
test_observation_uses_the_position_estimate (__main__.EnvTests.test_observation_uses_the_position_estimate) ... ok
test_pool_fail_closed (__main__.EnvTests.test_pool_fail_closed) ... ok
test_ray_block_point_return_visible_only (__main__.EnvTests.test_ray_block_point_return_visible_only) ... ok
test_reset_row_isolation (__main__.EnvTests.test_reset_row_isolation) ... ok
test_runtime_suite_must_match_the_admitted_suite (__main__.EnvTests.test_runtime_suite_must_match_the_admitted_suite) ... ok
test_validity_codes_survive_the_publisher (__main__.EnvTests.test_validity_codes_survive_the_publisher) ... ok
test_zero_dose_identity (__main__.EnvTests.test_zero_dose_identity) ... ok
test_hold_point_follows_the_layout (__main__.G6PublishedTargets.test_hold_point_follows_the_layout) ... ok

======================================================================
FAIL: test_all_suites_on_blueboat (__main__.EnvTests.test_all_suites_on_blueboat)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_env.py", line 272, in test_all_suites_on_blueboat
    self._all_suites("blueboat_v2")
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_env.py", line 254, in _all_suites
    self.assertEqual(envelope["payload"]["assignment"]["dose"], 2)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 2

======================================================================
FAIL: test_all_suites_on_wamv (__main__.EnvTests.test_all_suites_on_wamv)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_env.py", line 275, in test_all_suites_on_wamv
    self._all_suites("wamv_vrx_v2_opt1")
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_env.py", line 254, in _all_suites
    self.assertEqual(envelope["payload"]["assignment"]["dose"], 2)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 2

----------------------------------------------------------------------
Ran 15 tests in 4.532s

FAILED (failures=2)

[exit 1]

$ python -B tasks\station_keeping\tests_journal\test_station_journal_trace.py
test_blueboat_dynamic_d4_full_episodes_replay_bitwise (__main__.TraceParityTests.test_blueboat_dynamic_d4_full_episodes_replay_bitwise) ... FAIL
test_blueboat_full_episodes_replay_bitwise (__main__.TraceParityTests.test_blueboat_full_episodes_replay_bitwise) ... ok
test_wamv_with_suites_partial_trace_replays_bitwise (__main__.TraceParityTests.test_wamv_with_suites_partial_trace_replays_bitwise) ... ok

======================================================================
FAIL: test_blueboat_dynamic_d4_full_episodes_replay_bitwise (__main__.TraceParityTests.test_blueboat_dynamic_d4_full_episodes_replay_bitwise)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_trace.py", line 126, in test_blueboat_dynamic_d4_full_episodes_replay_bitwise
    self.assertGreater(detected, 0)
    ~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^
AssertionError: 0 not greater than 0

----------------------------------------------------------------------
Ran 3 tests in 123.247s

FAILED (failures=1)

[exit 1]

$ python -B - tasks\station_keeping\tests_journal\test_station_journal_d24.py (pre-03 source comparison)
test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) ... 
  test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) (dose=2) ... FAIL
  test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) (dose=3) ... FAIL
  test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) (dose=4) ... FAIL
test_preflight_errors_at_setup_and_reset (__main__.BeyondGridEnvTests.test_preflight_errors_at_setup_and_reset) ... ok
test_wamv_beyond_grid_reset_and_header (__main__.BeyondGridEnvTests.test_wamv_beyond_grid_reset_and_header) ... ok
test_beyond_grid_assignment_is_the_not_admitted_record (__main__.PoolGridTests.test_beyond_grid_assignment_is_the_not_admitted_record) ... ok
test_committed_pools_offered_grid_and_counts (__main__.PoolGridTests.test_committed_pools_offered_grid_and_counts) ... ok
test_keys_outside_the_grid_stay_preflight_errors (__main__.PoolGridTests.test_keys_outside_the_grid_stay_preflight_errors) ... ok
test_manifest_integrity_of_the_not_admitted_derivation (__main__.PoolGridTests.test_manifest_integrity_of_the_not_admitted_derivation) ... ok

======================================================================
FAIL: test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) (dose=2)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d24.py", line 221, in test_beyond_grid_episode_runs_at_every_level
    record, header0, header1, layout = self.run_level(dose)
                                       ~~~~~~~~~~~~~~^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d24.py", line 187, in run_level
    self.assertEqual(stamp["payload"]["assignment"]["dose"], dose)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 2

======================================================================
FAIL: test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) (dose=3)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d24.py", line 221, in test_beyond_grid_episode_runs_at_every_level
    record, header0, header1, layout = self.run_level(dose)
                                       ~~~~~~~~~~~~~~^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d24.py", line 187, in run_level
    self.assertEqual(stamp["payload"]["assignment"]["dose"], dose)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 3

======================================================================
FAIL: test_beyond_grid_episode_runs_at_every_level (__main__.BeyondGridEnvTests.test_beyond_grid_episode_runs_at_every_level) (dose=4)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d24.py", line 221, in test_beyond_grid_episode_runs_at_every_level
    record, header0, header1, layout = self.run_level(dose)
                                       ~~~~~~~~~~~~~~^^^^^^
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d24.py", line 187, in run_level
    self.assertEqual(stamp["payload"]["assignment"]["dose"], dose)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 4

----------------------------------------------------------------------
Ran 7 tests in 53.547s

FAILED (failures=3)

[exit 1]

$ python -B - tasks\station_keeping\tests_journal\test_station_journal_trace.py (pre-03 source comparison)
test_blueboat_dynamic_d4_full_episodes_replay_bitwise (__main__.TraceParityTests.test_blueboat_dynamic_d4_full_episodes_replay_bitwise) ... FAIL
test_blueboat_full_episodes_replay_bitwise (__main__.TraceParityTests.test_blueboat_full_episodes_replay_bitwise) ... ok
test_wamv_with_suites_partial_trace_replays_bitwise (__main__.TraceParityTests.test_wamv_with_suites_partial_trace_replays_bitwise) ... ok

======================================================================
FAIL: test_blueboat_dynamic_d4_full_episodes_replay_bitwise (__main__.TraceParityTests.test_blueboat_dynamic_d4_full_episodes_replay_bitwise)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_trace.py", line 126, in test_blueboat_dynamic_d4_full_episodes_replay_bitwise
    self.assertGreater(detected, 0)
    ~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^
AssertionError: 0 not greater than 0

----------------------------------------------------------------------
Ran 3 tests in 126.101s

FAILED (failures=1)

[exit 1]

$ python -B - tasks\station_keeping\tests_journal\test_station_journal_d16.py (pre-03 source comparison)
test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) ... 
  test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) (dose=2) ... FAIL
  test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) (dose=3) ... FAIL
  test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) (dose=4) ... FAIL
test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) ... FAIL
test_pairing_other_suites_and_unexposed_for_dynamic (__main__.ForcedRejectionTests.test_pairing_other_suites_and_unexposed_for_dynamic) ... ERROR
test_real_e4_rejection_and_the_pool_view (__main__.ForcedRejectionTests.test_real_e4_rejection_and_the_pool_view) ... ok

======================================================================
ERROR: test_pairing_other_suites_and_unexposed_for_dynamic (__main__.ForcedRejectionTests.test_pairing_other_suites_and_unexposed_for_dynamic)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d16.py", line 219, in test_pairing_other_suites_and_unexposed_for_dynamic
    summary = pairing.validate_pair(self.level(0)[0][0], self.level(3)[0][0], "dynamic")
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\conditions\pairing.py", line 508, in validate_pair
    raise PairingError(f"no treatment difference: every primitive of {treatment!r} is identical")
_f4_tasks._shared.conditions.pairing.PairingError: no treatment difference: every primitive of 'dynamic' is identical

======================================================================
FAIL: test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) (dose=2)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d16.py", line 182, in test_not_admitted_key_runs_full_episodes_d0_to_d4
    self.assertEqual(payload["runtime"]["suite_dose"], dose)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 2

======================================================================
FAIL: test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) (dose=3)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d16.py", line 182, in test_not_admitted_key_runs_full_episodes_d0_to_d4
    self.assertEqual(payload["runtime"]["suite_dose"], dose)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 3

======================================================================
FAIL: test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4) (dose=4)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d16.py", line 182, in test_not_admitted_key_runs_full_episodes_d0_to_d4
    self.assertEqual(payload["runtime"]["suite_dose"], dose)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0 != 4

======================================================================
FAIL: test_not_admitted_key_runs_full_episodes_d0_to_d4 (__main__.ForcedRejectionTests.test_not_admitted_key_runs_full_episodes_d0_to_d4)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_station_journal_d16.py", line 201, in test_not_admitted_key_runs_full_episodes_d0_to_d4
    self.assertEqual(len(admitted_hashes), len(DOSES))   # the admitted key IS exposed per dose
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 1 != 4

----------------------------------------------------------------------
Ran 3 tests in 222.414s

FAILED (failures=4, errors=1)

[exit 1]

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
Ran 11 tests in 989.904s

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
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\a11_family.py", line 436, in circling_step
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
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\a11_family.py", line 436, in circling_step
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
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\a11_family.py", line 436, in circling_step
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
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\a11_family.py", line 436, in circling_step
    record = fresh | (progressed > self.circle_best + self.circle_record_L * self.hull_length)
                                                      ^^^^^^^^^^^^^^^^^^^^
AttributeError: 'A11Family' object has no attribute 'circle_record_L'

----------------------------------------------------------------------
Ran 6 tests in 58.422s

FAILED (errors=4)

  path following env, miss 0.3 m: turns old 1.196 new 1.196 (both circling: record phase)

  path following env, miss + swing: ends tick 2526 code 1 success True; turns old 1.275 (circling True) new 0.890 (circling False)

[exit 1]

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
Ran 10 tests in 349.046s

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

$ python -B tasks\path_following\tests_journal\test_a11_eval_path_following.py
test_10hz_clock (__main__.EvalObservation.test_10hz_clock) ... ok
test_60hz_every_reward_switch_in_training (__main__.EvalObservation.test_60hz_every_reward_switch_in_training) ... ok
test_every_switch_is_seen (__main__.EvalObservation.test_every_switch_is_seen) ... ok
test_motion_divisors_refused (__main__.Launcher.test_motion_divisors_refused) ... ok
test_training_run_and_refusals (__main__.Launcher.test_training_run_and_refusals) ... [a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-68zwmywg\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-68zwmywg\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 44 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 44 observation numbers, the evaluation builds 45; checkpoint value takes 44 observation numbers, the evaluation builds 45
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-68zwmywg\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 45 observation numbers, the training run trained with 46 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 46 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 46 observation numbers, the evaluation builds 45; checkpoint value takes 46 observation numbers, the evaluation builds 45
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-68zwmywg\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "path_following", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "off", "obs_extra": 2, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "fixed2", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-68zwmywg\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 47 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 45; checkpoint value takes 47 observation numbers, the evaluation builds 45
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-68zwmywg\run: obs_clock: the evaluation builds 'off', the training run 'on'
ok
test_bit_identical (__main__.OldPath.test_bit_identical) ... ok

----------------------------------------------------------------------
Ran 6 tests in 33.729s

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
  "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-68zwmywg\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-68zwmywg\\stranger.pt (sha256 414d8dd72f872fdca56414533feda26a951c8a49b9110eb6df66cf0e0886ee4b) is not a checkpoint of the training record",
  "checkpoint of another width": "install: checkpoint policy takes 44 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 44 observation numbers, the evaluation builds 45; checkpoint value takes 44 observation numbers, the evaluation builds 45",
  "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-68zwmywg\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-68zwmywg\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-68zwmywg\\run_running (no t",
  "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-68zwmywg\\run_broken is missing or differs from the training record's log digest",
  "running run, checkpoint of another width": "install: checkpoint policy takes 47 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 47 observation numbers, the evaluation builds 45; checkpoint value takes 47 observation numbers, the evaluation builds 45",
  "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-68zwmywg\\run: obs_clock: the evaluation builds 'off', the training run 'on'",
  "task differs from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-68zwmywg\\run: obs_dim: the evaluation builds 44, the training run 45; task: the evaluation runs 'journal:reach', the training run trained 'path_following'",
  "trained width the env does not give": "install: the evaluation built 45 observation numbers, the training run trained with 46 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 46 observation numbers, the evaluation builds 45; checkpoint state_preprocessor takes 46 observation numbers, the evaluation builds 45; checkpoint value takes"
 },
 "task": "journal:path_following",
 "trained_obs_dim": 45
}

  {"steps": 200, "task": "journal:path_following", "tensors_compared": 1001}

[exit 0]

$ python -B - tasks\path_following\tests_journal\test_a11_circling_route_end.py (pre-03 source comparison)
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
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\a11_family.py", line 436, in circling_step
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
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\a11_family.py", line 436, in circling_step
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
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\a11_family.py", line 436, in circling_step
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
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\_shared\a11_family.py", line 436, in circling_step
    record = fresh | (progressed > self.circle_best + self.circle_record_L * self.hull_length)
                                                      ^^^^^^^^^^^^^^^^^^^^
AttributeError: 'A11Family' object has no attribute 'circle_record_L'

----------------------------------------------------------------------
Ran 6 tests in 64.135s

FAILED (errors=4)

  path following env, miss 0.3 m: turns old 1.196 new 1.196 (both circling: record phase)

  path following env, miss + swing: ends tick 2526 code 1 success True; turns old 1.275 (circling True) new 0.890 (circling False)

[exit 1]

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
Ran 22 tests in 98.673s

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
Ran 6 tests in 154.735s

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
Ran 4 tests in 0.009s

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
test_launcher_against_the_training_run (__main__.Evaluation.test_launcher_against_the_training_run) ... [a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-1mwjii6x\ok.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-1mwjii6x\w4.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 48 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 49; checkpoint value takes 48 observation numbers, the evaluation builds 49
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-1mwjii6x\w5.json.a11_eval.json
A11L-REFUSED the evaluation built 49 observation numbers, the training run trained with 50 (ppo_fix.json a11_vnext.block.obs_dim); checkpoint policy takes 50 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 50 observation numbers, the evaluation builds 49; checkpoint value takes 50 observation numbers, the evaluation builds 49
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-1mwjii6x\r2.json.a11_eval.json
[a11_eval_launch] a11-eval-launch-v5 sha256=cdd105eb66b0b54259a2ac414bfd6baf402e8bf1f04d3aa75632aa52b9bb132a module_sha256=92ab01fc0be355e964c0a7d1ec19aedfbffece17dc0ed13e2faa1abd41d78b46 io={"active": true, "carrier": "docking", "decision_hz": 10, "env_state": true, "hold_ticks": 6, "obs_base": null, "obs_clock": "on", "obs_dim": null, "obs_dock_motion": "on", "obs_extra": 5, "obs_frames": 1, "obs_frames_reproject": "interp_fill", "obs_line": "off", "obs_sk_timer": "off", "obs_speed_norm": "vessel_top", "obs_yawrate_norm": "fixed"} script=<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\eval_v6_frozen.py sidecar=<LOCAL>/AppData\Local\Temp\a11ev-1mwjii6x\w8.json.a11_eval.json
A11L-REFUSED checkpoint policy takes 51 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 51 observation numbers, the evaluation builds 49; checkpoint value takes 51 observation numbers, the evaluation builds 49
A11L-REFUSED the evaluation does not match training run <LOCAL>/AppData\Local\Temp\a11ev-1mwjii6x\run: obs_dock_motion: the evaluation builds 'off', the training run 'on'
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
 "checkpoint not in the record": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-1mwjii6x\\run: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-1mwjii6x\\stranger.pt (sha256 683e61c6e388b69c22bb9a84fc7375ee4d0a1a5a0b1ef7043b0a214cd038ab93) is not a checkpoint of the training record",
 "checkpoint of another width": "install: checkpoint policy takes 48 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 48 observation numbers, the evaluation builds 49; checkpoint value takes 48 observation numbers, the evaluation builds 49",
 "checkpoint outside a still-training run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-1mwjii6x\\run_running: checkpoint <LOCAL>/AppData\\Local\\Temp\\a11ev-1mwjii6x\\run\\skrl\\exp\\checkpoints\\agent_320.pt is not inside the training run <LOCAL>/AppData\\Local\\Temp\\a11ev-1mwjii6x\\run_running (no t",
 "ppo_fix.json not the record's": "prepare: --a11-training-run: ppo_fix.json of <LOCAL>/AppData\\Local\\Temp\\a11ev-1mwjii6x\\run_broken is missing or differs from the training record's log digest",
 "running run, checkpoint of another width": "install: checkpoint policy takes 51 observation numbers, the evaluation builds 49; checkpoint state_preprocessor takes 51 observation numbers, the evaluation builds 49; checkpoint value takes 51 observation numbers, the evaluation builds 49",
 "switches differ from the run": "prepare: the evaluation does not match training run <LOCAL>/AppData\\Local\\Temp\\a11ev-1mwjii6x\\run: obs_dock_motion: the evaluation builds 'off', the training run 'on'",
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
Ran 25 tests in 80.033s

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
Ran 15 tests in 561.459s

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
Ran 24 tests in 109.282s

OK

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
[A11-VALIDATION] {"index": 0, "timestep": 2, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 4.603, "wall_with_resets_s": 4.662, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 4.662, "wall_share": 0.9691, "validation_over_training": 31.3935, "errors": 0}
[A11-VALIDATION] {"index": 1, "timestep": 4, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": true, "streak": 1, "promoted": false, "wall_s": 4.461, "wall_with_resets_s": 4.522, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 9.184, "wall_share": 0.978, "validation_over_training": 44.3756, "errors": 0}
[A11-VALIDATION] {"index": 2, "timestep": 6, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": true, "streak": 2, "promoted": true, "wall_s": 4.554, "wall_with_resets_s": 4.618, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 13.802, "wall_share": 0.9815, "validation_over_training": 53.1363, "errors": 0}
[A11-VALIDATION] {"index": 3, "timestep": 8, "stage": 1, "kind": "easy_2s_outside_mouth", "successes": 4, "episodes": 4, "passed": true, "streak": 1, "promoted": false, "wall_s": 4.653, "wall_with_resets_s": 4.712, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 18.515, "wall_share": 0.9796, "validation_over_training": 47.9753, "errors": 0}
ok
test_pause_on_a_natural_end_balances_the_ledger (__main__.ValidationArena.test_pause_on_a_natural_end_balances_the_ledger)
T-20 review: a row that ends on the pause step was auto-reset into a new training episode before the pause; ... 
  docking validation records: [{'stage': 0, 'kind': 'inside_berth', 'episodes': 4, 'successes': 4, 'passed': False, 'streak': 0, 'promoted': False}, {'stage': 0, 'kind': 'inside_berth', 'episodes': 4, 'successes': 4, 'passed': True, 'streak': 1, 'promoted': False}, {'stage': 0, 'kind': 'inside_berth', 'episodes': 4, 'successes': 4, 'passed': True, 'streak': 2, 'promoted': True}, {'stage': 1, 'kind': 'easy_2s_outside_mouth', 'episodes': 4, 'successes': 4, 'passed': True, 'streak': 1, 'promoted': False}]
  gate wall per validation (CPU stub, s): [4.662, 4.522, 4.618, 4.712]
[DOCK-CURR] mode inside5 stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3, 'mid_5s_outside_mouth': 0}
[A11-VALIDATION] {"index": 0, "timestep": 80, "stage": 0, "kind": "inside_berth", "successes": 4, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 4.527, "wall_with_resets_s": 4.588, "simulated_s": 8.1, "stopped_early": null, "undecided": 0, "over_time_limit": 0, "wall_total_s": 4.588, "wall_share": 0.5006, "validation_over_training": 1.0022, "errors": 0}
Exception ignored in: <finalize object at 0x211696d9ba0; dead>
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
PermissionError: [WinError 32] 另一个程序正在使用此文件，进程无法访问。: '<LOCAL>/AppData\\Local\\Temp\\a11p2-test-ptth_rdy\\progress.log'
ok
test_time_limit_full_route (__main__.ValidationArena.test_time_limit_full_route)
Supplement 2: limit = 1.5 x the FULL route's standard time at every stage (no remaining-route shrink); a ... 
  ledger after a pause on a natural end (4 of 4 rows; fixture resets before: 4): {'started': 16, 'finished': 4, 'cut': 4, 'cut_fresh': 4, 'in_flight': 4, 'balanced': False}
[DOCK-CURR] mode inside5 stage 0 first draw 4 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 3, 'mid_5s_outside_mouth': 0}

  docking validation time limits (s): [22.09, 22.47, 22.28, 21.99] (standard [14.72, 14.98, 14.85, 14.66])
[A11-VALIDATION] {"index": 0, "timestep": 2, "stage": 0, "kind": "inside_berth", "successes": 0, "episodes": 4, "passed": false, "streak": 0, "promoted": false, "wall_s": 0.144, "wall_with_resets_s": 0.211, "simulated_s": 0.2, "stopped_early": null, "undecided": 0, "over_time_limit": 4, "wall_total_s": 0.211, "wall_share": 0.5959, "validation_over_training": 1.4747, "errors": 0}
Exception ignored in: <finalize object at 0x21169263be0; dead>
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
PermissionError: [WinError 32] 另一个程序正在使用此文件，进程无法访问。: '<LOCAL>/AppData\\Local\\Temp\\a11p2-test-iyp34bwj\\progress.log'
ok
test_training_never_promotes_under_validation (__main__.ValidationArena.test_training_never_promotes_under_validation) ... [DOCK-CURR] mode inside5 stage 0 first draw 2 rows, starts by kind {'easy_2s_outside_mouth': 0, 'half': 0, 'full': 1, 'inside_berth': 1, 'mid_5s_outside_mouth': 0}
ok
test_book_rule_is_dockings (__main__.ValidationRules.test_book_rule_is_dockings) ... ok
test_diag_start_refused_in_training (__main__.ValidationRules.test_diag_start_refused_in_training) ... ok
test_exactly_64_rows (__main__.ValidationRules.test_exactly_64_rows) ... ok
test_ledger_in_flight_without_state_n (__main__.ValidationRules.test_ledger_in_flight_without_state_n)
hazard_nav (T-17) keeps no state.n: the rows in flight come from the env's num_envs. ... ok
test_rule_texts_follow_the_run (__main__.ValidationRules.test_rule_texts_follow_the_run) ... <LOCAL>/Python313\Lib\ast.py:50: ResourceWarning: unclosed file <_io.TextIOWrapper name='<LOCAL>/AppData\\Local\\Temp\\a11p2-test-ptth_rdy\\progress.log' mode='a' encoding='ascii'>
  return compile(source, filename, mode, flags,
ResourceWarning: Enable tracemalloc to get the object allocation traceback
<LOCAL>/Python313\Lib\ast.py:50: ResourceWarning: unclosed file <_io.TextIOWrapper name='<LOCAL>/AppData\\Local\\Temp\\a11p2-test-iyp34bwj\\progress.log' mode='a' encoding='ascii'>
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
Ran 30 tests in 196.556s

FAILED (failures=1)

[exit 1]

$ python -B tasks\path_hazard\tests_journal\test_deadline_uncap_path_hazard.py
test_a11_tiers5_end (__main__.DeadlineUncapPathHazard.test_a11_tiers5_end)
tiers5 under v-next: the twin deadline = the first tick at or after the UNCAPPED extreme (> frozen); under ... ok
test_v1_unchanged (__main__.DeadlineUncapPathHazard.test_v1_unchanged) ... ok
test_vnext_runs_to_the_extreme_time_past_the_frozen_deadline (__main__.DeadlineUncapPathHazard.test_vnext_runs_to_the_extreme_time_past_the_frozen_deadline) ... ok

----------------------------------------------------------------------
Ran 3 tests in 815.504s

OK

  A11 tiers5, WAM-V current D4: v-next end 723.767 s (extreme 723.750, frozen 616.950); v1 end 616.950 s (capped)

  v1: frozen 616.950 s, ended at step 37017 with code 3

  v-next: frozen 616.950 s, extreme 723.750 s, runtime cap 868.517 s, env cap 1338.567 s; ended at step 52111 (868.517 s) with code 3

[exit 0]

$ python -B -c (faulthandler) test_g19b_training_pool.py Adapter.test_d_evaluation_seeds_refused_and_e_prefetch
test_d_evaluation_seeds_refused_and_e_prefetch (__main__.Adapter.test_d_evaluation_seeds_refused_and_e_prefetch) ... ok

----------------------------------------------------------------------
Ran 1 test in 0.710s

OK

[exit 0]

$ python -B -c (faulthandler) test_g19b_training_pool.py
test_a_non_component_keys (__main__.Adapter.test_a_non_component_keys) ... ok
test_b_offline_digests_and_c_forced_rejection (__main__.Adapter.test_b_offline_digests_and_c_forced_rejection) ... ok
test_d_evaluation_seeds_refused_and_e_prefetch (__main__.Adapter.test_d_evaluation_seeds_refused_and_e_prefetch) ... ok
test_code9_reward_is_replaced_in_the_real_env (__main__.Code9RealEnv.test_code9_reward_is_replaced_in_the_real_env) ... Timeout (0:00:30)!
Thread 0x0000099c (most recent call first):
  File "<LOCAL>/Python313\Lib\tempfile.py", line 385 in mkdtemp
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\g19b_training_test_support.py", line 66 in code9_run
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_g19b_training_pool.py", line 210 in test_code9_reward_is_replaced_in_the_real_env
  File "<LOCAL>/Python313\Lib\unittest\case.py", line 606 in _callTestMethod
  File "<LOCAL>/Python313\Lib\unittest\case.py", line 651 in run
  File "<LOCAL>/Python313\Lib\unittest\case.py", line 707 in __call__
  File "<LOCAL>/Python313\Lib\unittest\suite.py", line 122 in run
  File "<LOCAL>/Python313\Lib\unittest\suite.py", line 84 in __call__
  File "<LOCAL>/Python313\Lib\unittest\suite.py", line 122 in run
  File "<LOCAL>/Python313\Lib\unittest\suite.py", line 84 in __call__
  File "<LOCAL>/Python313\Lib\unittest\runner.py", line 240 in run
  File "<LOCAL>/Python313\Lib\unittest\main.py", line 270 in runTests
  File "<LOCAL>/Python313\Lib\unittest\main.py", line 104 in __init__
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_g19b_training_pool.py", line 216 in <module>
  File "<frozen runpy>", line 88 in _run_code
  File "<frozen runpy>", line 98 in _run_module_code
  File "<frozen runpy>", line 287 in run_path
  File "<string>", line 1 in <module>
Timeout (0:00:30)!
Thread 0x0000099c (most recent call first):
  File "<LOCAL>/Python313\Lib\tempfile.py", line 385 in mkdtemp
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\scripts\g19b_training_test_support.py", line 66 in code9_run
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_g19b_training_pool.py", line 210 in test_code9_reward_is_replaced_in_the_real_env
  File "<LOCAL>/Python313\Lib\unittest\case.py", line 606 in _callTestMethod
  File "<LOCAL>/Python313\Lib\unittest\case.py", line 651 in run
  File "<LOCAL>/Python313\Lib\unittest\case.py", line 707 in __call__
  File "<LOCAL>/Python313\Lib\unittest\suite.py", line 122 in run
  File "<LOCAL>/Python313\Lib\unittest\suite.py", line 84 in __call__
  File "<LOCAL>/Python313\Lib\unittest\suite.py", line 122 in run
  File "<LOCAL>/Python313\Lib\unittest\suite.py", line 84 in __call__
  File "<LOCAL>/Python313\Lib\unittest\runner.py", line 240 in run
  File "<LOCAL>/Python313\Lib\unittest\main.py", line 270 in runTests
  File "<LOCAL>/Python313\Lib\unittest\main.py", line 104 in __init__
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_g19b_training_pool.py", line 216 in <module>
  File "<frozen runpy>", line 88 in _run_code
  File "<frozen runpy>", line 98 in _run_module_code
  File "<frozen runpy>", line 287 in run_path
  File "<string>", line 1 in <module>

[exit timeout after 75 s]

$ python -B tasks\station_keeping\tests_journal\test_g19b_training_pool.py
test_a_non_component_keys (__main__.Adapter.test_a_non_component_keys) ... ok
test_b_offline_digests_and_c_forced_rejection (__main__.Adapter.test_b_offline_digests_and_c_forced_rejection) ... ok
test_d_evaluation_seeds_refused_and_e_prefetch (__main__.Adapter.test_d_evaluation_seeds_refused_and_e_prefetch) ... ok
test_code9_reward_is_replaced_in_the_real_env (__main__.Code9RealEnv.test_code9_reward_is_replaced_in_the_real_env) ... 
[exit 15]

$ python -B -c (workspace scratch directory) test_g19b_training_pool.py
test_a_non_component_keys (__main__.Adapter.test_a_non_component_keys) ... ok
test_b_offline_digests_and_c_forced_rejection (__main__.Adapter.test_b_offline_digests_and_c_forced_rejection) ... ok
test_d_evaluation_seeds_refused_and_e_prefetch (__main__.Adapter.test_d_evaluation_seeds_refused_and_e_prefetch) ... ok
test_code9_reward_is_replaced_in_the_real_env (__main__.Code9RealEnv.test_code9_reward_is_replaced_in_the_real_env) ... G46 PENALTY station_keeping blueboat_v2 gamma=0.99 H=100 N=6574 L=0 E=1 A=1 B=3.33333
ok
test_f_g_reset_path_through_every_component (__main__.StubEnvResets.test_f_g_reset_path_through_every_component) ... FAIL

======================================================================
FAIL: test_f_g_reset_path_through_every_component (__main__.StubEnvResets.test_f_g_reset_path_through_every_component)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_g19b_training_pool.py", line 179, in test_f_g_reset_path_through_every_component
    self.assertEqual(beyond, layer.training_component(i) != "dynamic", (r, i))
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: True != False : (0, 0)

----------------------------------------------------------------------
Ran 5 tests in 1.569s

FAILED (failures=1)

[exit 1]

$ python -B - tasks\station_keeping\tests_journal\test_g19b_training_pool.py StubEnvResets.test_f_g_reset_path_through_every_component (pre-03 source comparison)
test_f_g_reset_path_through_every_component (__main__.StubEnvResets.test_f_g_reset_path_through_every_component) ... FAIL

======================================================================
FAIL: test_f_g_reset_path_through_every_component (__main__.StubEnvResets.test_f_g_reset_path_through_every_component)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\g77dev_39_newtasks_wt\tasks\station_keeping\tests_journal\test_g19b_training_pool.py", line 179, in test_f_g_reset_path_through_every_component
    self.assertEqual(beyond, layer.training_component(i) != "dynamic", (r, i))
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: True != False : (0, 0)

----------------------------------------------------------------------
Ran 1 test in 0.586s

FAILED (failures=1)

[exit 1]

~~~~
