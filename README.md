# USVBench 最新版仓库

这里放论文现在用的代码、成绩、策略和图。同一样东西只放最新的正式版。

**In English.** USVBench is a simulation benchmark for small unmanned surface vessels. It has twelve tasks, from reaching a point to docking, sailed by two vessels under eleven kinds of disturbance, and it compares three controllers: PPO, PID and MPPI. This branch holds the code, results, trained policies and figures behind the current paper. To trace a number, open `00_index/总索引.csv`, search for the table, figure or task, and read the row: it gives the result file, the examination program and the policy. In that file 成绩 means result, 图表 means table or figure, 已考 means examined, and 待考 means not examined yet. The folder names are in English.

**状态（2026-12-25）：十二道题的代码都放了。小船的港口、堡垒和冰山分档都已考完，成绩也放了。大船的强化学习还没有正式成绩。这份代码没有在新机器上从头跑过。**

**Status (25 December 2026).** The code of all twelve tasks is here. The small vessel's harbour and fortress examinations and its iceberg examination with narrower gaps are finished, and their results are here. There are no formal PPO results for the large vessel yet. This copy of the code has not been run from scratch on a new machine.

## 想找什么，去哪找

| 想找 | 打开 |
|---|---|
| 论文某张表、某张图的数从哪来 | `00_index/总索引.csv` 的"图表"那几行 |
| 某一题、某个控制器的正式成绩 | `00_index/总索引.csv` 的"成绩"那几行 |
| 某颗策略用的是哪个存档 | `00_index/总索引.csv` 的"策略"一栏，存档在 `08_policies/` |
| 某一题的代码 | `01_tasks/<题名>/` |
| 准时线、极限线、奖励分值 | `02_reward_and_limits/`，小船和大船分开放 |
| 怎么训练 | `03_training/` |
| 怎么考试 | `04_exam/` |
| 怎么判分、怎么合成论文的表 | `05_scoring/` |
| PID、MPPI 的程序和参数 | `06_controllers/` |
| 旧版在哪 | `10_docs/旧版在哪.md` |

**找东西的顺序：** 先在总索引里搜表号、图名或题名。一行里从左到右就是：成绩文件、考试程序、策略。

## 十二道题的英文名

| 中文 | 文件夹 | 中文 | 文件夹 |
|---|---|---|---|
| 到点 | `reach` | 窄门 | `forced_crossing` |
| 定点 | `station_keeping` | 靠泊 | `docking` |
| 循线 | `path_following` | 移动水域 | `moving_basin` |
| 散布 | `scatter` | 带障循线（第 11 题） | `path_hazard` |
| 圆环 | `ring` | 港口 | `harbour` |
| 冰山 | `iceberg` | 堡垒 | `fortress` |

## 看成绩前要知道的

1. 一格是一道题加一种干扰的一个档位，一般 64 局。个别格少几局，原因是开局就坏或场地不适用，写在成绩表里。
2. 两条船各用各的时限表判：
   - 小船：`02_reward_and_limits/small/referee_kext_bing_v1.json`，指纹开头 `2397dd92`。
   - 大船：`02_reward_and_limits/large/referee_kext_wamv_v2.json`，指纹开头 `65e58fe1`，按小船的表逐格同比例换算来的。
3. 成绩先按极限线截断，再分类。极限线以后才撞的，不算这局的危险收场。
4. 直接数原始记录里的碰撞会多算，请用 `07_results/` 里的表。

## 怎么重跑一格

例子：小船、到点、静水、PID，64 局。这一格不需要存档。

1. 按 `10_docs/REPRODUCE_ONE_CELL.md` 第 2、3 节装好软件。版本要完全一样，不一样程序会拒绝。
2. 取小船模型。这个分支没放它，它在本仓库的 `journal/v2.6.6` 分支，路径是 `assets_v2/blueboat_v2.usda`，2,847,568 字节，sha256 开头 `fbd0e78a2617c569`。放到 `01_tasks/reach/assets_v2/`。
3. 场景文件已经放在 `04_exam/scenes/reach__blueboat_v2__seed41041.json.gz`，1.2 MB。把环境变量 `USVBENCH_D7_POOL_DIR` 设成 `04_exam/scenes` 的完整路径。
4. 进入 `01_tasks/reach/`，先加 `--dry-run` 空跑一次，再正式跑：

```
python -B scripts/run_cell.py --task journal:reach --vessel blueboat --controller classical --run-purpose final_test --seed-namespace final_test --eval-seed-block final-01 --level 0 --episodes 64 --num-envs 64 --out out/reach_blueboat_pid_calm.json
```

5. 看最后一行括号里的数，参考是 64 局成 64 局。63 局也可能，62 局以下算没对上。这条线是判断，不是测出来的。

注意：

- 这几条命令是从十月那版仓库的程序里读出来的。没有人在一台干净机器上照着走过，也没在现在的代码上试过。
- 种子 41041 和 11001 只用于正式考试，不拿来调参。
- 重跑强化学习的格，还要对应的存档和那次考试用的代码。两样都在总索引那一行里。

## 画图程序

`09_figures/` 里的程序不能保证下载就能重画全部图：

- `fig1.py`、`examples.py`、`fig8.py`、`supp_fig5.py` 要读逐拍的航迹，航迹没放。
- `fig1.py`、`supp_fig2.py` 要小船的网格，也没放。
- 下面这些缺我们自己写的辅助模块，单独跑不起来：`examples.py` 缺 `ex_flat_lib`，`fig1.py` 缺 `layout`，`fig2.py` 和 `supp_fig4.py` 缺 `visual`，`fig6.py` 要的 `slot_figs` 就是这里的 `fig9.py`，改过名，`fig8.py` 缺 `figstyle_usvb`，`fig9.py` 缺 `ex_flat_lib`，它要的 `ex_compose` 就是这里的 `examples.py`，`supp_fig1.py` 缺 `art` 和 `layout`，`supp_fig2.py` 和 `supp_fig6.py` 缺 `art`，`weak_spots.py` 要的 `fill_tables` 在 `05_scoring/`。
- `examples.py`、`fig3b.py`、`fig7b.py`、`supp_fig3.py`、`supp_fig5.py`、`weak_spots.py` 开头的 `<LOCAL>/` 是占位，要先改成你放数据的文件夹。
- 其余几个没有在这个文件夹里逐个试跑过。

## 判分和考试程序

- 判分程序也有缺的：`matched_pairs.py` 缺 `pairs`，`score.py` 缺 `quality_score`、`safety_score`、`trace_reader`，`station_hold/make_rows.py` 缺 `check_printed`。
- 考试程序是给我们自己的机器写的，会用到各题代码里的模块，也有几个模块没放。它们放在这里是为了说明当时怎么考的，不保证拿来就能跑。
- 有些代码文件里原来有登录名、机器名或租用机器的编号，已经换成 `<LOCAL>`、`<HOST>`、`<RENTED>` 这样的记号，所以指纹和考试时用的不一样。改了哪些文件、哪几处、原来的指纹，都写在 `10_docs/改过的代码.csv`。
- 堡垒和窄门分档的考试程序会核对机器名。看到它因为机器名停下，不是程序坏了。要改三处：程序里的 `HOST` 填你自己的主机名，全部用大写；`HOME` 填程序所在文件夹的完整路径，用反斜杠；再把 `MANIFEST.txt` 里这个程序的指纹重算一遍。冰山分档的考试程序也核对机器名，名字写在 `MACHINE.json` 里，这个文件没放。港口的考试程序也一样，主机名在 `MACHINES` 那一行，文件夹在 `HOME`、`LOOK` 两行；它要的策略、另外几棵训练代码和 `bundle_manifest.tsv` 没放在一起，光这个文件夹跑不起来。

## 还没有的

- 小船：堡垒用的是到点 43，路线是手工给定的，不是学出来的，写在 `00_index/目录说明.md`。靠泊 43 有补练前、补练后两个存档，哪场用哪个写在 `00_index/目录说明.md`。圆环 42 没学会，它的静水正式考试还没做。
- 大船：强化学习的正式成绩一格都没有。
- 八个来源不明的模型没放进来，名单在 `10_docs/没放进来的.md`。
- 每一步的逐拍记录不公开，这里只有每一局的结果和汇总表。
- 小船 PID、MPPI 的定点“守得多近”只有汇总，没有逐局。每局怎么收场是有逐局的。
- 逐局表里有几局不计进论文，`status` 一栏写明原因：`broken_start` 是开局就坏，`not_applicable` 是场地不适用。数局数时只数 `counted`。

## 许可

我们自己写的部分用 MIT 许可，见 `LICENSE`。别人写的代码和模型不算在内，各自照原来的许可，名单在 `THIRD_PARTY.md`。

The parts written by the USVBench authors are under the MIT License (`LICENSE`). Third-party code and models keep their own licences and are listed in `THIRD_PARTY.md`. Per-step recordings are not published; only per-voyage results and summary tables are.
