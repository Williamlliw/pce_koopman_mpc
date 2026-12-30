# 开源目录整理验收

日期：2026-12-30。工作目录为 `F:\lliw\Documents\python\MPC\project2.1_ast_release`，解释器为 `E:\anaconda3\envs\mpc_20250501\python.exe`，Python 3.11.11。依赖版本见 `requirements.txt`。

## 精简发布验收

公开版本排除约 495 MB 的 `results/03_hopper_closed_loop/pce_nmpc_koopman_monte_carlo.mat`，本地原件完整保留。该文件在迁移清单中标为可选：缺失时跳过，存在时仍核对原始 SHA-256；其余 35 份结果、脚本及训练缓存保持必检。

从待发布的 Git 索引导出独立目录，确认其中不包含该大文件后，实际运行 `verify_project.py`：35 份已发布文件校验、模块导入、VDP 数据核对、hopper 开环三步预测、两控制器三步闭环、两次配对试验的双进程运行及 MAT 导出全部通过。另验证了缺失可选文件可以通过，而可选文件损坏或必需文件缺失会报错。

修正忽略规则，保留原先误被排除的 `results/01_vdp/four_stat_run_20261217_213522/` 中四份历史结果。未修改原始数据内容。发布历史不再引用上述大型闭环 MAT；该文件需要时可通过完整闭环 MC 重新生成，闭环 PDF、统计表和训练缓存继续随仓库提供。

## 修改范围

- 算法与共用模型集中到 `pce_koopman_mpc/`，基线集中到 `baselines/`，实验分别迁移到 `sim1_vdp/`、`sim2_hopper/`、`sim3_mpc/`。
- 原模型、类、函数、变量和注释中的名称统一为 hopper；保留历史 SDE 缓存标识的兼容读取，不重写缓存。
- 拆出训练、预测、统计坐标和基线函数。原实验参数显式传给拆出的 VDP 基线，函数计算体保持一致。
- 实验结果统一写入 `results/` 对应分组的时间戳子目录，保留原有论文结果。MAT 变量名、数据排列与求解计时范围不变。
- 更新 README、AGENTS、依赖文件和复验入口；新增运行目录在 Git 中默认忽略。

开始本次任务时，`algorithm/`、`ast_paper/`、旧 `CLEANUP_MANIFEST.json` 和旧 `VALIDATION.md` 已在工作区删除。本次未恢复或继续删除论文与算法目录；这里是新建的本次验收记录，未修改历史算法日志。

## 实际检查结果

| 检查 | 范围 | 结果 |
|---|---|---|
| 数据保护 | 36 份原有结果、绘图脚本、导出工具及训练缓存的 SHA-256，仿真前后核对 | 全部一致 |
| 语法与导入 | 所有迁移后的 Python 模块 | 通过 |
| 依赖方向 | 算法库与基线均不导入三个实验目录 | 通过 |
| 源码对照 | 128 个原顶层函数和类，路径、命名规范化后比较 AST | 121 个 AST 一致；1 个计算体一致、增加显式参数；6 个差异仅涉及调用连接、缓存标识兼容与文件路径，已逐项检查 |
| 原始绘图数据 | 两份已有统计图 MAT 与对应原始 NPZ 数组逐项核对 | 完全一致 |
| VDP 论文主入口 | 1000 条 × 60 步训练，1000 条 MC，完整 3 s 预测 | 正常完成，复用原缓存 |
| VDP 数值对照 | MC、残差 MC、PCE、PCE 方差、两种 rollout、K、centers、残差 A 与原保存数据比较 | 所查数组最大绝对差均为 0 |
| VDP 四维入口 | 默认 1000 条 × 60 步训练，完整 3 s 预测 | 正常完成，输出到 results |
| hopper 均值与标准差 | 完整 1000 条 × 300 步训练，1000 条 MC，0.15 s 三步预测 | 正常完成，MAT 和两份 PNG 导出成功 |
| hopper 残差基线 | 完整训练规模，1 个诊断点，32 条 MC，0.15 s 三步预测 | 原 SDE 缓存兼容读取，三方对比和 MAT 导出成功 |
| 独立 Koopman MPC | 完整训练规模，40 步预测域，0.15 s 三步闭环 | 正常完成，NPZ、MAT、PNG 导出成功 |
| 两控制器短时闭环 | Koopman MPC 与 PCE-NMPC 各三步 | 均无求解失败，状态有限 |
| MC 多进程与导出 | 实际 MC worker，2 次配对试验 × 3 步、2 个进程，训练和预测域保持论文规模 | 两控制器噪声逐项相同，无试验失败，MAT 内容与维度检查通过 |
| MC 迁移前后对照 | 固定种子 42 的三步配对试验，逐项比较两控制器状态、控制指令与实际推力 | 完全一致，最大绝对差为 0 |

机器可读记录见 `STRUCTURE_MANIFEST.json`。验收生成的数据留在对应结果分组中的新目录，原始数据未覆盖。

## 复验命令

在上述环境和项目根目录运行：

```shell
python verify_project.py
python sim1_vdp/compare_mixed_moments.py
python sim1_vdp/run_pce_koopman.py
python sim2_hopper/sim_blnr.py --simulation-time 0.15 --no-show
python sim2_hopper/sim_comp.py --max-points 1 --samples 32 --simulation-time 0.15
python sim3_mpc/sim.py --max-time 0.15 --no-show
```

无图形界面时设置 `MPLBACKEND=Agg`。`verify_project.py` 会自行设置该后端，并运行包含双进程配对 MC 与 MAT 导出的验收。

## 验收边界

本次未运行完整的 1000 次、每次 100 s 闭环 MC，也未重新执行 MATLAB 绘图或覆盖论文 PDF。短时闭环用于验证程序连接与求解，不用于重新估计论文统计指标。

沿用原比较接口时，Koopman 适配器未填充的四类姿态诊断字段仍为 NaN；统计导出会产生 `Mean of empty slice` 提示。状态、控制和实际推力均有限，配对试验与导出检查通过。本次保持该接口原行为，未补造诊断数据。

原 MC 工具中的非论文演示移至 `sim2_hopper/legacy_mc_demo.py`，保留其过时接口说明；未将它列入可运行的论文实验入口。
