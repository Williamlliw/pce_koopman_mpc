# PCE–Koopman MPC

本项目为论文 **A Polynomial Chaos–Koopman Framework for Computationally Efficient Stochastic Guidance of Lunar Hoppers** 的配套代码。

论文方法“PCE 描述随机性、双线性 Koopman 建模、MPC 控制”的代码及三组数值实验。算法库、基线算法与实验入口分开组织；发布训练缓存和论文图件，大型历史闭环原始数据不随仓库分发。

## 目录结构

```text
pce_koopman_mpc/             可复用算法与共用模型，不包含论文实验入口
  koopman/                  EDMD、双线性 Koopman、通用 MPC 与闭环调用工具
  hopper.py                 随机 hopper 动力学（Hopper）
  hopper_pce.py             hopper 的 PCE 模型（HopperPCE）
  hopper_open_loop.py       开环统计状态、抬升及训练动力学配置
  hopper_closed_loop.py     闭环独立冻结配置
  training_open_loop.py     开环缓存读取与模型训练
  training_closed_loop.py   闭环缓存读取与模型训练
  prediction.py             双线性模型预测与解码
  mpc.py                    PCE–Koopman MPC
  koopman_adapter.py        统一控制器接口适配
  controller_protocol.py    共用控制器接口及返回数据
  environment.py            两控制器共用的真实 hopper 环境
  monte_carlo.py            通用 Monte Carlo 统计工具
  vdp/                      VDP 动力学、二阶 PCE 与统计 Koopman
baselines/                  可复用基线，不包含实验入口
  pce_nmpc_controller.py    PCE-NMPC
  vdp_residual.py            VDP 残差噪声 Koopman
  hopper_residual.py         hopper 状态 Koopman 与残差统计
sim1_vdp/                   实验 1：VDP 开环统计预测及训练缓存
sim2_hopper/                实验 2：hopper 开环对比及训练缓存
sim3_mpc/                   实验 3：hopper MPC 闭环对比及训练缓存
results/                    原有结果结构；新运行写入对应实验的子目录
verify_project.py           数据核对、导入检查与短时仿真验收
STRUCTURE_MANIFEST.json     迁移映射、原始数据哈希及源码对照记录
VALIDATION.md               本次实际验收范围与结果
requirements.txt            已验证环境中的 Python 依赖版本
```

算法库和基线不会导入三个实验目录。实验目录负责配置运行、组织对比、保存数据和绘图。开环与闭环各自的配置和训练缓存保持独立，避免调整开环时改变闭环基准。

## 安装与运行

已验证环境为 Conda `mpc_20250501`、Python 3.11.11，依赖版本见 `requirements.txt`。在自己的 Python 环境中可运行：

```shell
python -m pip install -r requirements.txt
python verify_project.py
```

本机使用 PowerShell 时，显式指定项目工作目录及解释器：

```powershell
Set-Location 'F:\lliw\Documents\python\MPC\project2.1_ast_release'
& 'E:\anaconda3\envs\mpc_20250501\python.exe' verify_project.py
```

三个实验均可从项目根目录直接运行，也可用 `python -m sim1_vdp.compare_mixed_moments` 等模块形式运行。代码依据自身文件位置寻找缓存与结果目录，不依赖启动时的工作目录。

| 实验 | 论文对应 | 仿真入口 | 结果目录 |
|---|---|---|---|
| VDP 五维统计预测 | Fig. 3 | `sim1_vdp/compare_mixed_moments.py` | `results/01_vdp/` |
| hopper 均值与 3σ | Fig. 4 | `sim2_hopper/sim_blnr.py` | `results/02_hopper_open_loop/` |
| hopper 标准差三方比较 | Fig. 5 | `sim2_hopper/sim_comp.py` | `results/02_hopper_open_loop/` |
| hopper MPC 配对 Monte Carlo | Fig. 6、Table 4 | `sim3_mpc/run_monte_carlo.py` | `results/03_hopper_closed_loop/` |

```shell
python sim1_vdp/compare_mixed_moments.py
python sim2_hopper/sim_blnr.py --no-show
python sim2_hopper/sim_comp.py
python sim3_mpc/run_monte_carlo.py
```

每次仿真写入相应结果目录下的 `run_时间戳/`，原有论文 MAT、PDF、raw 数据保持原位。VDP 四维独立入口写入 `four_stat_run_时间戳/`，VDP 独立残差实验写入 `results_时间戳/`；验收写入 `validation_时间戳/`。MAT 文件内部变量名及数据排列沿用原实现。新增运行目录保留在本地，默认由 `.gitignore` 排除；已跟踪的原始数据不受影响。

闭环 MC 默认运行 **1000 次配对试验，每次 100 s**，入口顶部保留原配置区（默认 4 个进程）。日常检查使用 `verify_project.py`：完整训练规模、40 步预测域均保留，只将验收仿真截为三步，并执行两次配对试验与双进程导出检查。

独立 Koopman 闭环入口为 `sim3_mpc/sim.py`，它保留自己的运行时长与停止条件；论文闭环对比使用上表中的 MC 入口。

## 缓存与实验设置

- VDP：论文主入口使用五维均值、标准差、协方差统计，训练 1000 条、每条 60 步，`dt=0.05 s`，MC 1000 条、80 个 RBF。`sim1_vdp/run_pce_koopman.py` 是四维独立入口。PCE 缓存保留方差，使用时转换为标准差。
- hopper 开环：训练 1000 条、每条 300 步，统计状态 17 维，抬升 189 维（170 个分组 RBF）。俯仰、偏航噪声均为 `0.1 rad/√s`。`sim_comp.py` 读取现有 PCE、SDE 两份缓存。
- hopper 闭环：1000 次配对试验，每次 100 s，`dt=0.05 s`，预测域 40，风险系数 `1.96`。两控制器共用初值与噪声。位置阶段权重为归一化坐标下的 `50I₃`，采用姿态机会约束与终端姿态代价。

所有原缓存已迁移至对应 `sim*/` 目录，内容与哈希不变。新源码统一使用 hopper 命名；读取历史 SDE 缓存时兼容其旧字符串标识。结果摘要中保留的旧路径属于来源记录，不是当前运行依赖。

## 绘图与现有数据

公开版本不包含 `results/03_hopper_closed_loop/pce_nmpc_koopman_monte_carlo.mat`（495,340,427 字节，约 495 MB）。本地原文件保留，已从 Git 跟踪和发布历史中排除，其 SHA-256 仍保存在迁移清单中。其余训练缓存、开环数据、闭环 PDF 和统计表继续发布。

闭环绘图脚本需要上述 MAT 文件；如需重新生成该文件，可运行完整闭环 MC 实验，输出位于对应的 `run_时间戳/` 目录。默认验收 `verify_project.py` 会在该历史文件缺失时跳过其哈希核对，仍检查所有随仓库发布的数据，并执行独立的短时闭环仿真。

| 结果目录 | MATLAB 绘图脚本 | 已保存的论文数据与图件 |
|---|---|---|
| `results/01_vdp/` | `plot_vdp_marginal_comparison.m` | `vdp_marginal_comparison.mat/.pdf`；`raw/results.npz` |
| `results/02_hopper_open_loop/` | `plot_bilinear_validation.m` | `bilinear_validation_results.mat`；`bilinear_validation_three_sigma.pdf` |
| `results/02_hopper_open_loop/` | `plot_hopper_std_comparison.m` | `hopper_std_comparison.mat/.pdf`；`raw/` 中的模型、MC 和协方差 |
| `results/03_hopper_closed_loop/` | `plot_monte_carlo_comparison.m`（需另行生成 MAT） | `pce_koopman_mpc_mc_states.pdf`；`table.txt`；原始 MC MAT 不随仓库发布 |

MATLAB 脚本默认绘制所在目录中的已有 MAT 数据。绘制新运行时，可把相应脚本复制到本次输出目录后运行；VDP 主入口输出的 `marginal_comparison.mat` 需另存为脚本读取的 `vdp_marginal_comparison.mat`。脚本会导出 PDF，重新绘制论文原图前请保留原 PDF。

`results/export_existing_data.py` 从保留的原始 NPZ 重新导出统计图 MAT；`results/render_pdf_preview.py` 是已有数据的 Python 绘图入口。它们使用固定输出文件名，执行会更新对应导出文件。`sim1_vdp/calculate_nrmse.py` 用于计算 VDP 表格误差。

`sim2_hopper/legacy_mc_demo.py` 仅保留原来的非论文 MC 演示，其示例接口已过时，不用于论文复现或验收。

本次仅调整结构、名称、导入及文件读写路径，并为拆出的 VDP 基线显式传递原实验参数；动力学、计算公式、权重、约束、随机种子和求解计时范围保持原实现。详细验证见 `VALIDATION.md`。
