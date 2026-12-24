# 别人写的东西 / Third-party material

`LICENSE`（MIT）只管 USVBench 作者自己写的部分。下面这些各按原来的许可，文件里原有的版权说明一字不改。

The MIT licence in `LICENSE` covers only the parts written by the USVBench authors. The items below keep their own licences and copyright notices.

| 是什么 What | 在哪 Where | 许可 Licence |
|---|---|---|
| Isaac Lab：以它的模板为起点的代码。文件开头写着 "The Isaac Lab Project Developers" 的都算。Code that carries the Isaac Lab copyright header | `01_tasks/*/tasks/` 和 `04_exam/` 考试包里的同名文件 | BSD-3-Clause，全文在 `licenses/BSD-3-Clause_IsaacLab.txt` |
| 大船 WAM-V 的模型，取自 Virtual RobotX（osrf/vrx，提交 7609d1bd90ce7edb29d040a082f949e8b089c864），由我们改过；改动说明写在模型文件里。WAM-V model from VRX, modified by us | `assets_v2/wamv_vrx_v2_bare.usdc`、`assets_v2/wamv_vrx_v2_competition.usdc`；由后一个取出的网格 `09_figures/data/meshes_large_vessel.npz` | Apache-2.0，全文在同一文件夹的 `LICENSE_VRX.txt` |
| 实测海况数据，原文件写的是 "copyright New Forest DC; ack. Channel Coastal Observatory"。Measured sea data | `tasks/_shared/conditions/realsea_cases/` | Open Government Licence v3.0 |

## 没放进来的 / Not included

- 小船 BlueBoat 的模型来源和许可不清楚，这里没放，也不在 MIT 里。去哪取见 `README.md`。The BlueBoat model is not included and is not covered by the MIT licence.
- 其余来源不明的模型见 `10_docs/没放进来的.md`。

运行还要自己装 Isaac Sim、Isaac Lab、PyTorch、skrl 等软件，它们各有各的许可，这里没有附带。
