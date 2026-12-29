# franka-actuator-twin（`franka_twin`）

本项目基于 `franky`（`import franky`），用于 Franka 机械臂的执行器动力学辨识、眼在手上（Eye-in-Hand）标定和 MuJoCo 数字孪生。真机控制仅使用 **1 kHz 纯力矩模式**，禁用原生位置和速度运动生成器，以降低 Panda 在自定义负载下发生抖振或触发反射保护的风险。

## 核心功能

1. **控制延迟辨识（$L$）**  
   通过 `motion.register_callback` 以 1 kHz 同步记录机器人状态与下一条指令 `(robot_state, next_command)`。从静止状态检测力矩阶跃的响应起点（`step`），用单步和多步广义动量平衡法扫描延迟，再用单轴对数扫频的频率响应函数（FRF）交叉验证。扫频分析包含时钟检查和零阶保持（ZOH）半个采样周期的修正。

2. **关节摩擦辨识（`M0–M5`）**  
   `M0` 为无摩擦基线，`M1/M2` 使用 MuJoCo 原生摩擦与阻尼项（包括 `dof_dampingpoly`），`M3` 采用非对称库仑摩擦与黏性摩擦模型，`M4` 通过带上下界约束的耦合二次规划求解 Stribeck 模型。`M5` 为神经网络摩擦模型，安装 `[neural]` 后按需加载 PyTorch。辨识流程会屏蔽受干扰的样本、隔离不同数据集的滚动子窗，并在各阶段保持 100 Hz 因果低通滤波一致。导出到 `franky` 时，在连续速度域内验证摩擦补偿的折扣上限。

3. **末端负载辨识**  
   将裸臂与带载时从两个方向到达同一姿态的静止数据严格配对，辨识质量 $m$ 和质心，并核对 `m_ee`、`m_load`、`m_total` 三项质量。支持 CAD 或球体模型先验，处理从 MuJoCo `attachment` 到法兰坐标系的 `+135°` 变换。通过静态验证后，可用腕部优化激励轨迹 `inertia_wrist` 和离散分部求和法辨识惯量张量的六个独立分量（`--full-inertia`），并将结果投影到满足物理约束的范围内。

4. **关节角零偏与手眼标定（$\delta q$、$^{F}T_C$）**  
   使用 NumPy 和 SciPy 实现 Tsai、Park 和 Daniilidis 三种 `AX=XB` 求解方法，支持基于 15 个姿态的视觉可观测性秩分析和像素级二维光束法平差（BA）。ChArUco 检测按需加载 `[handeye]` 依赖，配置 `dictionary: auto` 时在首帧自动识别并锁定字典。联合估计零偏时，对重力与视觉残差进行白化后再融合，仅估计可观测的 `J2–J6`，屏蔽 `J1/J7`。

5. **MuJoCo 数字孪生、`L1–L3` 评测与运行时控制**  
   Panda 和 FR3 的纯刚体动力学模型包含工具碰撞盒和运动学限位。`ActuatorPlant` 以 1 kHz 直接施加力矩，支持 `M0–M4` 摩擦模型和统一的 `L1/L2/L3` 评测。控制流程采用五态停止状态机。`CalibratedFrankaRuntime` 可应用经核准的负载、关节零偏和摩擦补偿参数，并支持通过 `rollback` 回退。

## 快速开始（`uv`）

### 安装环境

[pyproject.toml](pyproject.toml) 默认从适用于 Franka Panda FCI Server 5（`libfranka 0.9.2`）的 wheel 索引安装 `franky-control`。如果使用 FR3（Server 6–10），请先将 `[[tool.uv.index]]` 中的 URL 改为与服务器版本匹配的地址，再运行 `uv sync`。

```bash
# 安装核心依赖和开发工具（默认包含适用于 Panda Server 5 的 franky-control）
uv sync --group dev

# 如需 M5 神经网络摩擦模型（PyTorch）和手眼标定现场采集（OpenCV + RealSense），可同时安装可选依赖
uv sync --group dev --extra neural --extra handeye
```

### 从一个阶跃开始

在仓库根目录激活环境。后续脚本都可以在编辑器中直接运行，解释器选 `.venv/bin/python`。

```bash
source .venv/bin/activate
python examples/step_latency.py
```

打开 [step_latency.py](examples/step_latency.py)，把 `delay_steps=2` 改成其他值，就可以观察命令边沿、速度起跳和估计延迟。传入一个已有的阶跃 Run 目录可直接分析记录。默认拒绝时钟不连续的数据。仅在三路时钟对丢包记录一致时，可加 `--allow-packet-drops` 单独分析阶跃所在的连续区间。请同时查看输出的丢包警告。

| 想做什么 | 直接运行 | 输入与输出 |
|---|---|---|
| [裸臂轨迹预检](examples/check_panda.py) | `python examples/check_panda.py` | 默认离线逐点检查，不连接机器人 |
| [本机采集 J4 正负阶跃](examples/panda_step.py) | `python examples/panda_step.py` | 需要 `fci`，自动启停本机模拟器，输出到 `outputs/sim_j4_*/steps/` |
| [七轴延迟交叉验证](experiments/latency.py) | `python experiments/latency.py` | 生成阶跃、动量和扫频结果 |
| [负载、摩擦与 L1–L3 评测](experiments/calibrate.py) | `python experiments/calibrate.py` | 默认生成合成会话，附加会话目录可复用数据 |
| [手眼与关节零偏](experiments/handeye.py) | `python experiments/handeye.py` | 默认比较四种估计方法，附加手眼会话目录可直接求解并打印外参 |

完整合成实验会在 `outputs/` 下按时间新建目录。只调摩擦模型时，把上次生成的 `session/` 目录传给 `calibrate.py`，就能省去数据生成步骤。标定结果可在同一输出目录的 `report.md` 中查看，`calibrated_params.json` 可供离线回放使用。

### 日常测试与完整回归

```bash
python -m pytest                         # 日常算法、数据契约、控制和安全检查
python -m pytest tests/test_m1_latency.py # 只检查延迟算法
python -m pytest -m integration          # 采集与续跑、预览、回放、消融实验和本机 FCI
python -m pytest -m slow                 # 每个完整数值实验只跑一次
python -m pytest -m ""                   # 取消默认筛选，包含上述全部测试
```

直接指定测试文件也会应用默认筛选。只改标定流程时可用 `python -m pytest -m slow -k test_calibration`。这些测试不需要实机。运行回环测试前请先停止独立的 Panda 服务。

用 `-ra` 查看跳过原因。需要覆盖所有可选测试时，可一次安装 `uv sync --locked --group dev --extra fci --extra handeye --extra gripper --extra neural`。其中 `gripper` 用于夹爪模型预览，`neural` 用于 M5 训练与回读。

### 离线标定

将路径替换为实际的采集目录。下面的脚本读取已有数据，无需再次连接设备。

```bash
python examples/step_latency.py outputs/panda_sim_j4/steps/step_j4_pos
python experiments/calibrate.py outputs/real_session
python experiments/handeye.py outputs/real_handeye
```

需要指定导出目录或组合多组数据时，仍可使用 CLI。

```bash
franka-twin handeye solve --session <handeye_dir> --output <out_dir>
franka-twin joint-offset --dwell-run <bare> --loaded-dwell-run <loaded> --handeye-session <handeye_dir> --output <out_dir>
```

### Panda FCI 同步步进仿真

在 Linux x86-64 上准备好 C 编译器，使用 `uv sync --group dev --extra fci` 安装回环依赖。如需其他可选依赖，请在同一次同步中一并指定。单次采集可直接运行 [panda_step.py](examples/panda_step.py)。如需独立调试服务端和客户端，在第一个终端启动本机 Server 5。默认使用 MuJoCo Menagerie 的 Panda 裸臂。每收到一条匹配当前状态的力矩指令，`ActuatorPlant` 推进 1 ms。等待指令时仿真暂停。

```bash
franka-twin panda-server
```

在第二个终端激活同一环境后检查连接。下列阶跃示例使用默认裸臂服务，数据写入新的会话目录。

```bash
franka-twin doctor --sim --host 127.0.0.1
franka-twin collect --sim --host 127.0.0.1 --profile configs/bare.yaml \
  --stages step --step-joints 3 --session outputs/panda_sim_j4 --execute --yes
```

使用自己的七轴 MJCF 和辨识结果时，按 Ctrl+C 停止默认服务，替换下面的文件路径后重新启动。两个文件可以分别指定。

```bash
franka-twin panda-server --mjcf ./panda.xml \
  --params "outputs/calibration_<timestamp>/calibrated_params.json"
```

默认将辨识负载同时用于物理模型与控制器重力补偿。如果 MJCF 已包含同一工具的质量，请先移除重复的惯量。模型要求、`--unregistered` 和时钟限制见 [Panda FCI 仿真指南](docs/panda-server.md)。

### 真机采集

> **当前仅进行离线检查与回环预演。** 以下命令仅供相应功能通过验收后，由获授权的操作员使用。连接前须按[真机安全与操作手册](docs/real-robot-sop.md)完成安全检查，核对 `m_ee`、`m_load` 和 `m_total`。即使是 `doctor --host`，连接时也会写入碰撞行为参数。

真机执行要求使用 `PREEMPT_RT` 内核和 `RealtimeConfig.Enforce` 实时调度策略，显式传入 `--approve-collision-behavior`，并在交互式终端（TTY）中逐阶段确认。真机模式拒绝使用 `--yes` 跳过确认。`collect` 在每个大阶段完成预检后要求输入大写 `RUN`，一次确认覆盖提示中列出的所有子任务。使用 `--resume` 时请核对原会话和剩余子任务。

```bash
# 将 <robot_ip> 替换为已核准的机器人地址
# 仅适用于裸法兰 Panda。读取一次状态，检查三项质量，连接时会写入碰撞阈值，不发送运动命令。
python examples/check_panda.py --host <robot_ip> --approve-collision-behavior

# 以纯力矩模式分阶段采集辨识数据
franka-twin collect --profile configs/dm4310_d435i.yaml --stages all --session outputs/real_session --execute --approve-collision-behavior

# 采集眼在手上标定数据
franka-twin handeye capture --profile configs/dm4310_d435i.yaml --session outputs/real_handeye --approve-collision-behavior
```

## 项目文档

- [系统架构与 1 kHz 数据规范](docs/architecture.md)
- [M1 离线实验指南（控制延迟与执行器模型）](docs/m1-offline-experiment.md)
- [M2 离线标定与 L1–L3 评测指南](docs/m2-calibration-and-eval.md)
- [M3 手眼标定、关节零偏与 M4 运行时指南](docs/m3-handeye-and-runtime.md)
- [系统辨识方案（控制延迟、M0–M5 摩擦模型、负载与关节零偏）](docs/identification-plan.md)
- [开发路线与验收条件（M1–M4）](docs/roadmap.md)
- [真机安全与操作手册](docs/real-robot-sop.md)
