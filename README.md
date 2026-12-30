# franka-actuator-twin（`franka_twin`）

本项目基于 `franky`（`import franky`），用于 Franka 机械臂的执行器动力学辨识、眼在手上（Eye-in-Hand）标定和 MuJoCo 数字孪生。真机控制仅使用 **1 kHz 纯力矩模式**，禁用原生位置和速度运动生成器，以降低 Panda 在自定义负载下发生抖振或触发反射保护的风险。

![Panda 与 DM4310 触觉夹爪及 D435i 相机的 MuJoCo 数字孪生、末端坐标系与辨识质心](docs/assets/figures/fig0_panda_twin_frames.png)

*MuJoCo 数字孪生（Panda + DM4310 夹爪 + D435i 相机）及法兰 `{F}`、`attachment`（+135° Z）、相机 `{C}` 与实测配对质心位置。*

## 核心功能

1. **控制延迟辨识（$L$）**  
   通过 `motion.register_callback` 以 1 kHz 同步记录状态、时间和下一条指令 `(robot_state, dt, rel_time, abs_time, next_command)`。从静止状态检测力矩阶跃的响应起点（`step`），用单步和多步广义动量平衡法扫描延迟，再用单轴对数扫频的频率响应函数（FRF）交叉验证。扫频分析包含时钟检查和零阶保持（ZOH）半个采样周期的修正。

2. **关节摩擦辨识（`M0–M5`）**  
   `M0` 为无摩擦基线，`M1/M2` 使用 MuJoCo 原生摩擦与阻尼项（包括 `dof_dampingpoly`），`M3` 采用非对称库仑摩擦与黏性摩擦模型，`M4` 通过带上下界约束的耦合二次规划求解 Stribeck 模型。`M5` 为神经网络摩擦模型，仅训练时需要 `[neural]`（PyTorch），回放与评测使用 NumPy。辨识流程会屏蔽受干扰的样本、隔离不同数据集的滚动子窗，并在各阶段保持 100 Hz 因果低通滤波一致。导出到 `franky` 时，在连续速度域内验证摩擦补偿的折扣上限。

3. **末端负载辨识**  
   将裸臂与带载时从两个方向到达同一姿态的静止数据严格配对，辨识质量 $m$ 和质心，并核对 `m_ee`、`m_load`、`m_total` 三项质量。支持 CAD 或球体模型先验，处理从 MuJoCo `attachment` 到法兰坐标系的 `+135°` 变换。通过静态验证后，可用腕部优化激励轨迹 `inertia_wrist` 和离散分部求和法辨识惯量张量的六个独立分量（`--full-inertia`），并将结果投影到满足物理约束的范围内。

4. **关节角零偏与手眼标定（$\delta q$、$^{F}T_C$）**  
   使用 NumPy 和 SciPy 实现 Tsai、Park 和 Daniilidis 三种 `AX=XB` 求解方法，支持基于 15 个姿态的视觉可观测性秩分析和像素级二维光束法平差（BA）。ChArUco 检测按需加载 `[handeye]` 依赖，配置 `dictionary: auto` 时在首帧自动识别并锁定字典。联合估计零偏时，对重力与视觉残差进行白化后再融合，仅估计可观测的 `J2–J6`，屏蔽 `J1/J7`。

5. **MuJoCo 数字孪生、`L1–L3` 评测与运行时控制**  
   Panda 和 FR3 的纯刚体动力学模型包含工具碰撞盒和运动学限位。`ActuatorPlant` 以 1 kHz 直接施加力矩，支持 `M0–M5` 摩擦模型和统一的 `L1/L2/L3` 评测。控制流程采用五态停止状态机。`CalibratedFrankaRuntime` 可应用经核准的负载、关节零偏和摩擦补偿参数，并支持通过 `rollback` 回退。

Panda 已完成 M1–M4 实机验证。裸臂与带载的 M0–M5 对比均选中 MuJoCo 原生 M2。将裸臂 M2 与配对负载组合后，带载终测的 100 ms 开环端点 MAE 从 9.494° 降至 0.164°。四组真机闭环消融经控制律反演逐拍参考对时核验（全部 4 组对齐残差 ≤ 0.0077 N·m），完整补偿相对基线的七轴跟踪 RMSE 降低 39.9%、法兰平移 RMSE 降低 70.1%。详见[实机标定与闭环实测报告](docs/real-robot-results.md)。

![跨负载终测的逐轴力矩误差、开环端点误差和闭环位置误差](docs/assets/figures/fig2_cross_load_generalization.png)

*裸臂 M2 配合辨识负载后，七轴力矩 RMSE 降低 80.6%，5 个一秒开环窗口全部完成。*

## CLI 命令速览

在仓库根目录运行 `uv run franka-twin calibrate --help` 查看标定参数，换用下表中的其他命令可查看相应帮助。全局选项 `-v` / `--verbose` 放在命令前，`--version` 显示版本。

| 命令 | 用途 | 需要硬件？ |
|---|---|---|
| `doctor` | 检查依赖、wheel、实时内核与只读 FCI 链路（速率/EEE/Desk `:443`），可选读取设备状态 | 本机、只读链路或回环无需，读机器人状态需机械臂 |
| `preview` | 在 MuJoCo Studio 中预览采集或手眼轨迹并检查净空 | 否 |
| `collect` | 预检或分阶段采集纯力矩 Run v2 | 默认无需，执行可用回环或真机 |
| `calibrate` | 辨识延迟、负载与摩擦，选模并导出参数 | 否 |
| `eval` | 在留出 Run 上比较标定模型与裸臂 M0 | 否 |
| `export-load` | 导出 Desk 参数、URDF / MJCF 片段与部署清单 | 否 |
| `joint-offset` | 从重力停留或手眼观测估计关节零偏 | 否 |
| `handeye` | 交互采图、自动走位采图或离线求解 | 采图需相机及 FCI（真机或回环），求解无需 |
| `ablation` | 逐项验证负载、零偏与摩擦补偿的闭环效果 | 复评分无需，执行可用回环或真机 |
| `panda-server` | 启动本机 Panda FCI 同步步进仿真 | 否 |
| `sim2sim` | 运行 M1、M2、M3 或全部合成实验 | 否 |

## 快速开始（`uv`）

### 先跑一次离线阶跃

在仓库根目录执行下面的命令。`uv` 会准备项目所需的 Python 3.12 环境，无需手动激活 `.venv`。首次安装依赖需要联网。默认配置适用于 Panda Server 5。使用 FR3 前，先按[机型与 wheel 配置指南](docs/real-robot-sop.md#22-选择匹配的-wheel)选择对应版本。

```bash
uv run examples/step_latency.py
```

默认示例在第 500 拍发出 J4 阶跃，第 503 拍检测到响应，输出 `Delay 2 ticks (2.000 ms)`。打开 [step_latency.py](examples/step_latency.py) 修改 `delay_steps`，再用 `uv run --no-sync examples/step_latency.py` 观察结果。需要逐行调试时，在编辑器里选择 `.venv/bin/python`。

### 选择示例或实验

用 [tests/](tests/) 验证算法和安全约束，用 [examples/](examples/) 逐步调试设备或模拟器，用 [experiments/](experiments/) 复现实验结果。`uv` 负责准备环境和启动脚本，参数与处理步骤都可以在 Python 文件里查看和修改。

下表中的命令都无需连接机械臂。

| 任务 | 在仓库根目录运行 | 脚本与结果 |
|---|---|---|
| 裸臂轨迹预检 | `uv run examples/check_panda.py` | [check_panda.py](examples/check_panda.py) 逐点检查 Panda 轨迹 |
| 本机采集 J4 正负阶跃 | `uv run --extra fci-sim examples/panda_step.py` | [panda_step.py](examples/panda_step.py) 自动启停回环模拟器，打印两个 Run 目录 |
| 七轴延迟交叉验证 | `uv run experiments/latency.py` | [latency.py](experiments/latency.py) 比较阶跃、动量和扫频结果 |
| 负载、摩擦与 L1–L3 评测 | `uv run experiments/calibrate.py` | [calibrate.py](experiments/calibrate.py) 生成合成会话并比较 M0–M4 |
| 手眼与关节零偏 | `uv run experiments/handeye.py` | [handeye.py](experiments/handeye.py) 比较四种零偏估计方法 |

完整合成实验会在 `outputs/` 下新建带时间戳的目录。只想查看本机依赖、wheel 版本和实时内核标志时，运行 `uv run franka-twin doctor`，不带 `--host`。

### 复用环境与数据

- **首次运行或依赖有变化**时用 `uv run`。按需添加 `--extra`。本机 FCI 回环仿真用 `fci-sim`，现场采图用 `handeye`，M5 训练用 `neural`，夹爪预览用 `gripper`。`--extra all` 只包含 `neural` 和 `handeye`，装齐四项用 `--all-extras`。
- **反复调参**时用 `uv run --no-sync` 跳过环境同步。它不会补装缺少的依赖。按锁文件复现实验时，先执行 `uv sync --locked`，并在同一次同步中指定所有需要保留的可选依赖。
- **已有采集数据**时，把目录作为参数传给脚本。下面三条命令相互独立，请替换成实际路径。

```bash
# 单次阶跃，传入包含 meta.json 的 Run 目录
uv run --no-sync examples/step_latency.py outputs/panda_sim_j4/steps/step_j4_pos

# 完整动力学会话，也可传入上次合成实验生成的 session/ 目录
uv run --no-sync experiments/calibrate.py outputs/real_session

# 手眼会话，直接打印外参、重投影误差和关节零偏
uv run --no-sync experiments/handeye.py outputs/real_handeye
```

阶跃脚本默认拒绝时钟不连续的数据。仅在三路时钟对丢包记录一致时，可加 `--allow-packet-drops` 分析阶跃所在的连续区间。请同时查看丢包警告。

标定脚本会输出 `report.md` 和 `calibrated_params.json`。需要指定输出目录、导出手眼结果或联合求解零偏时，参见 [M2 标定指南](docs/m2-calibration-and-eval.md) 和 [M3 手眼指南](docs/m3-handeye-and-runtime.md) 中的 CLI 示例。

### 日常开发与完整回归

```bash
uv run ruff check
uv run pytest
uv run --no-sync pytest tests/test_m1_latency.py
```

默认测试覆盖算法、数据契约和控制安全检查。指定文件时仍会应用默认筛选。按改动范围选择下面的一条命令，运行回环测试前先停止独立的 Panda 服务。

```bash
uv run --no-sync pytest -m integration -ra  # 采集、续跑、预览、回放、消融和 FCI
uv run --no-sync pytest -m slow             # 三项完整数值回归
uv run --no-sync pytest -m slow -k test_calibration  # 只验证完整标定
```

完整验收时，一次安装所有可选依赖并取消默认筛选。`-ra` 会列出跳过的测试及原因。

```bash
uv sync --locked --all-extras
uv run --no-sync pytest -m "" -ra
```

### Panda FCI 同步步进仿真

`fci-sim` 安装本机 FCI 模拟器依赖 `franky-sim`。真机通信使用默认安装的 `franky-control`，无需安装 `fci-sim`。

在 Linux x86-64 上准备好 C 编译器，确认 `127.0.0.1:1337` 空闲。单次采集使用上表中的 [panda_step.py](examples/panda_step.py) 即可。需要分别调试客户端和服务端时，在第一个终端启动本机 Server 5。

```bash
uv run --extra fci-sim franka-twin panda-server
```

等服务就绪，在第二个终端进入同一仓库目录，复用第一个终端准备好的环境。以下命令只连接本机回环地址。

```bash
uv run --no-sync franka-twin doctor --sim --host 127.0.0.1
uv run --no-sync franka-twin collect --sim --host 127.0.0.1 --profile configs/bare.yaml \
  --stages step --step-joints 3 --session outputs/panda_sim_j4 --execute --yes
```

服务端加 `--preview` 可在浏览器中只读观察仿真。每次采集使用新的会话目录。自定义 MJCF、标定参数、负载登记和步进时钟见 [Panda FCI 仿真指南](docs/panda-server.md)。

### 离线轨迹预览

先用 `--check-only` 逐点检查关节余量、速度、加速度和自碰撞。去掉该选项可启动 MuJoCo Studio 三维网页。可用 `--extra gripper` 自动挂载夹爪，或用 `--tool-mjcf <xml>` 指定工具。详见[预览与检查范围](docs/panda-server.md#离线轨迹预览)。

```bash
uv run franka-twin preview --profile configs/dm4310_d435i.yaml --stages all --check-only
uv run --extra gripper franka-twin preview --poses configs/handeye_auto_poses.yaml
```

### 真机采集

> **当前仅进行离线检查与回环预演。** 已有实测结果不授予采集或部署许可。以下命令仅供相应功能通过验收后，由获授权的操作员使用。连接前须按[真机安全与操作手册](docs/real-robot-sop.md)完成安全检查，核对 `m_ee`、`m_load` 和 `m_total`。即使只读取状态，连接时也会写入碰撞行为参数。

现场使用前先在离线阶段准备环境。需要 D435i 采图时，执行 `uv sync --locked --extra handeye`，同时指定其他所需的可选依赖。以下命令均使用 `--no-sync` 复用已核验的环境。

真机执行要求使用 `PREEMPT_RT` 内核和 `RealtimeConfig.Enforce` 实时调度策略，显式传入 `--approve-collision-behavior`，并在交互式终端（TTY）中确认。真机模式拒绝使用 `--yes` 跳过确认。`collect` 在每个大阶段完成预检后要求输入大写 `RUN`，一次确认覆盖提示中列出的所有子任务；使用 `--resume` 时请核对原会话和剩余子任务。`handeye auto` 默认使用 `--desk-load-mode runtime`（允许单源 Desk/FCI 负载或三零、严禁双倍负载），完成全姿态 `stride=1` 预检后默认统一确认一次 `RUN` 并增量保存（可选 `--confirm-per-pose`）。

推荐的标准真机顺序：**裸臂动力学采集（三零）→ 装紧夹爪定型后采带载动力学并标定负载 → 将夹爪负载登记到 Desk（`m_ee`）→ 在最终装夹与负载补偿下执行 `handeye auto` / `capture` 与 `joint-offset` 融合**，详见[M3/M4 指南](docs/m3-handeye-and-runtime.md#33-新实验放行与推荐顺序)。

```bash
# 仅适用于裸法兰 Panda。将 <robot_ip> 替换为已核准的地址。只取一次状态，不发送运动命令。
uv run --no-sync examples/check_panda.py --host "<robot_ip>" --approve-collision-behavior
```

以下两条使用带工具的配置，按现场工装和任务分别选择。确认配置中的机器人地址，并为每次采集指定新目录。

```bash
uv run --no-sync franka-twin collect --profile configs/dm4310_d435i.yaml \
  --stages all --session outputs/real_session --execute --approve-collision-behavior

uv run --no-sync franka-twin handeye capture --profile configs/dm4310_d435i.yaml \
  --session outputs/real_handeye --approve-collision-behavior
```

傅里叶激励默认用 `sin4`。平顶窗首次采集加 `--fourier-window flat_top`，可先在 `preview` 中传入相同的 `--fourier-window` 和 `--fourier-amplitude` 预演并检查净空。续跑时保留原会话和执行选项，使用 `--fourier-window flat_top --resume`。

采集后按 [M2 指南](docs/m2-calibration-and-eval.md) 用 `calibrate` 标定、`eval` 留出评测、`export-load` 核对负载。按 [M4 指南](docs/m3-handeye-and-runtime.md) 用 `ablation --score-dir` 复算已有对照，`ablation --execute` 会启动新的闭环实验。

## 项目文档

- [实机标定与闭环实测报告](docs/real-robot-results.md)
- [系统架构与 1 kHz 数据规范](docs/architecture.md)
- [M1 离线实验指南（控制延迟与执行器模型）](docs/m1-offline-experiment.md)
- [M2 离线标定与 L1–L3 评测指南](docs/m2-calibration-and-eval.md)
- [M3 手眼标定、关节零偏与 M4 运行时指南](docs/m3-handeye-and-runtime.md)
- [系统辨识方案（控制延迟、M0–M5 摩擦模型、负载与关节零偏）](docs/identification-plan.md)
- [开发路线与验收条件（M1–M4）](docs/roadmap.md)
- [真机安全与操作手册](docs/real-robot-sop.md)

### 静态文档站（本地预览与构建）

在仓库根目录运行第一条命令，打开终端显示的地址即可预览。按 `Ctrl+C` 停止预览后，运行第二条命令检查链接并生成 `site/`。

```bash
uv run --extra docs mkdocs serve
uv run --extra docs mkdocs build --strict
```

站点直接使用已生成的 9 张白底论文风格（`maniplot` `ieee` + MuJoCo EGL 三维渲染）配图，深色模式下自动以白底圆角卡片呈现。如需从实测归档重新绘制全部配图，请将下列路径替换为实验输出目录和拆装前复算目录；脚本只读取归档并将 PNG 写入 `docs/assets/figures/`（传入 `--skip-3d` 可跳过三维渲染，仅重绘 7 张二维曲线与统计图）。

```bash
MUJOCO_GL=egl uv run --extra gripper scripts/render_doc_figures.py \
  --outputs /path/to/outputs --he-check /path/to/he_check
```

## 许可证

本项目采用 [Apache License 2.0](LICENSE) 开源协议。
