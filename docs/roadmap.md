# 开发路线图与自动化验收标准（M1–M4）

[项目首页](../README.md) · [架构与数据契约](architecture.md) · [辨识协议](identification-plan.md) · [真机 SOP](real-robot-sop.md)

本文档定义 `franka-actuator-twin` 的模块规划与 **M1–M4** 分阶段自动化验收门槛。所有模块均基于已安装的 `franky-control` wheel、MuJoCo 及标准科学计算 Python 栈独立设计与实现。

---

## 1. 模块规划总览

| 包 / 目录 | 职责边界 | 目标交付阶段 |
|---|---|---|
| [core/](../src/franka_twin/core/) | 硬件配置解析、Run HDF5 数据契约与严格读写校验、刚体/惯量物理一致性投影、来源指纹与数据分组隔离、负载导出 | M1–M2 |
| [robot/](../src/franka_twin/robot/) | 纯力矩模式 `franky` 客户端、安全守卫与限位、1 kHz 异步队列同步录包（`TorqueRunRecorder`）、激励轨迹生成与预检、`CalibratedFrankaRuntime` | M1、M4 |
| [ident/](../src/franka_twin/ident/) | 静止力矩阶跃与动量回退延迟估计、单轴 Chirp FRF 频域校验、双向停留配对负载与 6D 动态惯量、`M0–M5` 关节摩擦、重力与手眼联合关节角零偏 | M1–M3 |
| [sim/](../src/franka_twin/sim/) | MuJoCo 1 kHz 直接力矩数字孪生 `Plant`、Box-QP 耦合摩擦步进、Sim2Sim 已知真值闭环检验、`L1–L3` 评测报告与图表 | M2 |
| [handeye/](../src/franka_twin/handeye/) | D435i 无损采图与静止配对、ChArUco 内参审计、多算法 `AX=XB`、像素级 2D BA 与 `J2–J6` 零偏求解 | M3 |
| [cli.py](../src/franka_twin/cli.py) | 统一命令行入口：`doctor`、`collect`、`calibrate`、`joint-offset`、`handeye`、`sim2sim` | M1–M4 |

---

## 2. 当前基线（v0.1.0 · M1–M4 离线全链路版）

在仓库根目录运行日常检查。只修改某个模块时，可以给 `pytest` 传测试文件路径，例如 `uv run --no-sync pytest tests/test_m1_latency.py`。

```bash
uv run ruff check
uv run pytest
uv run examples/check_panda.py
```

里程碑验收时，先停止单独启动的 Panda 仿真服务，按锁文件准备全部可选依赖，再运行一次完整测试。`-m ""` 取消日常筛选，`-ra` 列出跳过原因。记录测试结果时应标明跳过项。

```bash
uv sync --locked --all-extras
uv run --no-sync pytest -m "" -ra
```

回归通过后，只有需要保存图表、数据或比较新参数时才需另跑[延迟](../experiments/latency.py)、[标定](../experiments/calibrate.py)或[手眼](../experiments/handeye.py)实验。脚本入口与数据复用方法见 [README](../README.md#选择示例或实验)。

目前 **M1–M4 离线工具链已全部就绪**，且两轮独立只读审查的 P0/P1 安全与数据完整性问题已全部闭环。详见 [M1 离线实验](m1-offline-experiment.md)、[M2 标定与评测](m2-calibration-and-eval.md) 与 [M3/M4 说明及真机过渡清单](m3-handeye-and-runtime.md)。

`uv run franka-twin collect` 默认只做离线预检。`collect --execute`、`handeye capture` 和 `handeye auto` 都是采集入口。真机执行前按[操作手册](real-robot-sop.md)核验 `PREEMPT_RT`、碰撞行为写入授权与人工确认流程。

> 注：下文 **M1–M4** 表示开发里程碑；摩擦模型编号 **M0–M5** 是独立的动力学模型系列编号。每个里程碑完成后都必须重跑前置阶段全部测试。CI 禁止访问真机，协议集成测试仅允许连接显式回环地址（`127.0.0.1`）。

---

## 3. 分阶段交付与自动化验收

### M1 · `franky` 1 kHz 同步采集与延迟阶跃

交付可离线预检的 `collect`、纯力矩会话编排、严格 Run 数据完整性检查与静止力矩阶跃估计。进入真机前须先修复以下骨架适配项：
1. 适配实际安装版 wheel 的 `RobotState.O_T_EE`（`franky.Affine` → `matrix.ravel(order="F")`）与 `franky.Errors`（使用 `robot.has_errors` 与具名标志而非迭代）；
2. 明确处理 `franky.Robot(host)` 构造时写入默认碰撞阈值的行为，确保诊断/连接前经显式核准；
3. 将 `move_joints_torque` 中的无条件 `recover_from_errors()` 拆分为显式恢复步骤，补齐路径净空预检与逐段人工确认；
4. 解决 `Tracker` 构造即启动导致的起拍回调窗口与 `TorqueStopMotion` 末帧排空证明。

| 自动化检查 | 通过条件 |
|---|---|
| 离线与许可边界 | 默认预检、拒绝确认、非法机型、机型与 wheel 不符均不创建真机客户端；`--sim` 配非回环地址被拒绝；拦截所有构造与运动调用，真机分支只出现 `RealtimeConfig.Enforce` 与白名单力矩对象（覆盖别名、属性访问与间接调用） |
| 绑定与记录 | 真实 wheel 状态对象可读，非对称测试位姿按列展开后精确还原；回环仿真中从基线到停止末帧可核对，时钟连续，无重复、缺拍或回调异常；20 个数据集类型与维度、6 个必填项、两处版本号、首尾与分段一致，读写往返相等 |
| 失败注入 | 注入掉帧、时钟回退、队列溢出、回调异常、末帧丢失、`NaN`、版本号错误或截断文件，每例均拒收或显式隔离，零跨缺口窗口，未验证目录不发布 |
| 延迟估计 | 7 轴、正负阶跃、合成 $L=0,\ldots,10$ 均恢复正确轴和整数拍数（如第 100 帧给 J4 命令、第 103 帧响应返回 `(2, 3)`）；缺基线、无响应、歧义边沿或不连续数据不得给出合格结果 |

---

### M2 · 离线辨识核心（`M0–M5` 摩擦、配对负载、动态惯量）与 MuJoCo 数字孪生

交付 `calibrate`、`sim2sim` 与完整离线评测流水线。按[辨识计划](identification-plan.md)固定训练、选模和独立终测分组，记录输入摘要、环境版本、随机种子与数值容差。

| 自动化检查 | 通过条件 |
|---|---|
| 轨迹与 `Plant` | 预检拒绝中途越限、碰撞及工具几何未确认的执行计划；1 ms 直接力矩步进与解析小系统一致，重力、转子、延迟、摩擦各计一次；已知延迟的充分激励无噪声样本中，动量回退与 Chirp FRF 均恢复真值 |
| 摩擦 `M0–M5` | 无 `torch` 时 `--no-neural` 完整跑通 `M0–M4`；无噪声满秩合成样本恢复对应力矩；正反分支、静止保持、Box-QP 边界与 KKT 条件通过；启用 `[neural]` 后 `M5` 能训练、存取与复算，输出有限且幅值非负，缺样本轴拒绝发布 |
| 静态与动态负载 | 8 个训练目标与 3 个留出目标双向配对，无噪声满秩样本恢复质量、法兰质心与惯量；漏配、方向错、重复、三质量异常、坐标系混用（`+135°` vs `+45°`）及秩亏均显式失败；`--full-inertia` 须通过 6 列秩、条件数、主惯量三角不等式投影与留出优于先验的检验，否则拒收 `full_dynamic`（可选的腕部专用优化轨迹 `inertia_wrist` 须先在无噪声与含噪 MuJoCo 合成实验中证明 $\sigma_{\min}(W_I)$ 提升与留出改善） |
| 评测与隔离 | 实验身份或数据重复、跨断点借用历史均被拒绝；`L1–L3` 在已知真值回放中与独立计算一致，逐轴及 `J1–J4` / `J5–J7` 分组同时报告；故意注入越限窗口时完成数必须减少且保留失败原因；缺同步参考时不得输出有效 `L3` |

---

### M3 · 手眼标定与关节角零偏联合辨识

交付 `handeye` 与 `joint-offset`，通过离线图像、合成相机与回环仿真会话完成自动化验收。

| 自动化检查 | 通过条件 |
|---|---|
| 观测与配对 | 已有观测可在无相机的环境中离线重放，错内参尺寸、板尺度或 ID 不符、静止区间无效、重复帧和跨会话误配均有拒收记录 |
| 变换与求解 | 合成多轴、多会话、无噪声满秩观测满足 $AX=XB$，重投影与重力残差收敛至预设数值容差内；[15 姿态合成算例](identification-plan.md#54-可复算的视觉秩检查) 消去外参后秩为 5，无噪声 `J2–J6` 最大恢复误差小于 $10^{-8}$ rad；注入偏心负载时验证零偏与质心分离 |
| 可观测性 | 无外部基准时 `J1/J7` 的部署量为 0、掩码为 `False`；退化单轴视角、共线重力信息及未知安装变化不得被先验伪装为满秩 |
| 泛化验证 | 分开定位帧与评分帧；固定种子带噪样本比较无修正、仅重力、仅视觉与联合四种方案；超预先登记容差的轴不导出部署修正 |

---

### M4 · `CalibratedFrankaRuntime` 与真机闭环验收

交付带来源追溯、可回读校验、可一键回退的 Python 部署封装。离线先通过替身对象、MuJoCo `Plant` 与回环仿真验证，再按 [真机 SOP](real-robot-sop.md) 独立批准现场实验。

| 自动化检查 | 通过条件 |
|---|---|
| 部署前拒绝路径 | 错设备、错构型、非有限值、重复质量、非物理惯量与未审核模型均在写入前失败；Desk 已登记末端负载时 `set_load` 调用数为 0；回读不符时运动调用数为 0 |
| 命令与坐标 | `raw_target_q(correct_q(q))` 在浮点容差内等于原始角；不可观测轴不修正；摩擦补偿关闭时复现基线，开启时严格服从 `tanh` 限幅公式与保守折扣上限，且部署不对指令额外排队延迟 $L$ 拍；任何异常均不触发原生位置运动或自动重试 |
| 现场记录复算 | 同参考、同增益、相近温态下提交基线及逐项启用（负载 → 零偏 → 摩擦）的完整 Run，核对负载回读、分组 `L1–L3`、双向停点误差、换向峰值、静止抖动与饱和率 |
| 回退与追溯 | 仿真故障注入后停止且无新目标；恢复上一核准配置后，负载、零偏、补偿与摘要一致；没有对应机型实测证据时仅标为离线通过 |

---

## 4. 后续真机实验与激励轨迹优化计划

结合首次上机前的轨迹幅值检查，当前各采集段的激励强度并非全部偏弱，后续按“保留合理小幅段、加强摩擦与惯量激励段”的原则推进：

### 4.1 激励轨迹幅值诊断与重采建议

| 阶段 | 当前默认参数与实际幅度 | 结论与后续调整 |
|---|---|---|
| `step`（延迟阶跃） | `tau_ff = [3,3,3,3,1.5,1.5,1] N·m`，静态偏转 `1.2°–4.6°`，持续 `0.15 s` | **保持不变**。小幅偏转便于在不晃动整臂的前提下捕捉 1 kHz 力矩边沿与起步延迟 |
| `chirp`（扫频校验） | 原地 `±2 N·m` 高频力矩激励 | **保持不变**。用于频响相位与延迟交叉校验 |
| `dwells`（11 位姿驻留） | `J5 ±40°`、`J7 ±35°`、`J6 -18°~+35°`；`pose_00` 为全 0 偏移（停在 `ready`） | **跨度充足**。后续可视现场节奏适当缩短 `dwell_transition_s`（需保证 `J5` 低于 `velocity_scale`），或跳过与 `ready` 重合的首点视觉误解 |
| `fourier`（摩擦辨识） | 默认 `0.25 rad`（仅为配置 `0.75 rad` 的 1/3），实际峰峰值 `6.5°–16.7°`、峰值速度 `8.6%–14.7%`（RMS `0.03–0.10 rad/s`）；且 `sin⁴(πt/T)` 包络使首尾约 20% 时间接近静止 | **需加大**。当前仅覆盖低速区，难以充分激励 `M2–M4` 的高速粘性/高阶阻尼项；后续优先按下方两档参数重采 |
| `wrist`（6D 惯量激励） | 原始多正弦加速度达 `100%`，被 `accel_scale=0.35` 自动缩放至 `alpha=0.332` 后，峰峰值仅 `0.6°–2.8°`（`J1–J4` `<1°`） | **需适当放宽缩放**。对约 `0.76 kg` 的小夹爪，过小的角加速度会压低惯性力矩信噪比 |

下列两档重采参数已通过 `dm4310_d435i.yaml` 工具碰撞盒预检（`stride=5`）。示例包含真机执行选项，仅供通过验收后获授权的操作员使用。先在离线阶段准备环境，并为每次重采指定新的会话目录。

- **稳妥档（优先使用）**：`fourier` 提升至 `0.50 rad`，不放宽速度/加速度缩放（峰峰值 `10°–33°`，峰值速度 `17%–29%`，加速度 `6%–16%`）：
  ```bash
  uv run --no-sync franka-twin collect --profile configs/dm4310_d435i.yaml \
    --stages fourier --load-state loaded --session outputs/fourier_050 \
    --fourier-amplitude 0.50 --execute --approve-collision-behavior
  ```
- **充分激励档（对齐 YAML 原始 `0.75 rad`，兼顾 `wrist`）**：`fourier` 峰峰值 `15°–50°`、峰值速度 `26%–44%`；`wrist` 在 `--accel-scale 0.65 --velocity-scale 0.50` 下缩放系数从 `0.33` 升至约 `0.62`：
  ```bash
  uv run --no-sync franka-twin collect --profile configs/dm4310_d435i.yaml \
    --stages fourier wrist --load-state loaded --session outputs/fourier_wrist_075 \
    --fourier-amplitude 0.75 --velocity-scale 0.50 --accel-scale 0.65 \
    --execute --approve-collision-behavior
  ```

### 4.2 后续待办

1. **包络与默认幅值调优**：用实测 `0.50 / 0.75 rad` 数据对比 `M1–M4` 留出误差后，评估将 `campaign.py` 默认 `fourier_amplitude_rad` 调整为 `0.50 rad`，并考虑将 `fourier` 窗函数由 `sin⁴` 改为平顶余弦渐入渐出以延长有效激励占比。
2. **补齐配对与神经摩擦依赖**：在有空余窗口时采集裸法兰 `bare_dwells` 完成质量/质心精配对；离线阶段执行 `uv sync --locked --extra handeye --extra neural` 安装 CPU 版 `torch` 后再运行 `M5` 神经摩擦对比。
3. **实机闭环消融对照**：基于实测标定结果，使用 `CalibratedFrankaRuntime` 依次验证“纯基线 → 负载 → 零偏 → 受限摩擦折扣”的 `L1–L3` 改善幅度与双向停点误差。
