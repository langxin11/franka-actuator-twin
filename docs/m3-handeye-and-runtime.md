# M3 手眼与关节零偏联合标定、M4 运行时与真机过渡清单

[项目首页](../README.md) · [M1 离线实验](m1-offline-experiment.md) · [M2 标定与评测](m2-calibration-and-eval.md) · [真机 SOP](real-robot-sop.md)

到这一步，**M1（采集与延迟）、M2（负载、动态惯量、M0–M5 摩擦与 L1–L3 评测）、M3（手眼标定与关节零偏联合优化）以及 M4（`CalibratedFrankaRuntime` 运行时封装）的离线工具链已全部打通**，并且两轮独立只读审查提出的 P0/P1 安全与数据完整性问题均已完成修复与回归测试。

## 1. 手眼标定与关节零偏联合优化

### 1.1 为什么 J1 和 J7 无法靠视觉或重力单独辨识？

在闭链约束 $P_i(\delta q) X Z_i = Y_s$ 中，若给首轴 J1 加上常数偏置 $a$、末轴 J7 加上常数偏置 $b$，只要同时令 $X' = Q_z(-b) X$、$Y'_s = Q_z(a) Y_s$，所有角点重投影完全不变；而对于竖直安装的基座，绕 J1 旋转也不改变重力势能。

因此在缺少外部基准时，求解器显式固定 $\delta q_1 = \delta q_7 = 0$（掩码置 `False`、标准差置 `inf`，导出严格 JSON 时序列化为 `null`），仅对 **J2–J6** 进行优化，并在每次求解前用 $J_{\mathrm{eff}} = J_\delta - J_\eta J_\eta^\dagger J_\delta$ 做秩检，防止退化视角被先验伪装成满秩。

### 1.2 为什么需要重力 + 视觉联合融合？

纯视觉光束法平差（BA）能压低重投影误差，但腕部小偏移与偏心负载质心容易发生耦合；纯重力残差对俯仰轴敏感，却受限于传感器零偏和低灵敏度轴。联合融合在统一的白化非线性最小二乘中同时求解 $\delta q_{2..6}$、外参 $X = {}^F T_C$、各会话板位姿 $\{Y_s\}$、负载参数 $\theta = (m, mr_F)$ 和力矩偏置 $\beta$，并在独立的**定位帧 / 评分帧**和留出停留姿态上检验泛化。

针对仅有一块 `DFOPTIX CC200-15-11.25` 标定板的使用场景，当配置为 `dictionary: auto` 时，OpenCV 检测入口会在首张有效图像上自动选出匹配角点最多、容量最小的 ArUco 字典，随后在整个会话内**强制冻结**，禁止跨帧切换。所有几何投影、PnP、多算法 `AX=XB`（Tsai / Park / Daniilidis）、可观测性秩检与 2D BA 均基于 NumPy/SciPy，可直接使用已保存的角点离线求解，无需安装 OpenCV 或 RealSense SDK。

### 1.3 运行方式与典型结果

在仓库根目录运行[手眼实验脚本](../experiments/handeye.py)。不传参数时，脚本比较四种估计方法，将报告和图表写入 `outputs/handeye_<时间戳>/`。传入已有的 Panda 手眼会话时，脚本读取保存的帧，打印外参、重投影误差与关节零偏。两种用法均无需连接相机或机械臂。

```bash
# 合成实验
uv run experiments/handeye.py

# 已准备好环境和采集数据时，可直接调试求解过程
uv run --no-sync experiments/handeye.py outputs/real_handeye
```

需要指定合成实验输出路径、保存 `handeye_result.json` 或联合求解零偏时，按任务选择对应的 CLI 命令。替换示例中的会话目录后再运行。

```bash
uv run franka-twin sim2sim --suite m3 --output outputs/m3_offline_handeye
uv run franka-twin handeye solve --session outputs/real_handeye --output outputs/real_he_solve
uv run franka-twin joint-offset --dwell-run outputs/real_bare_session/bare_dwells \
  --loaded-dwell-run outputs/real_session/loaded_dwells \
  --handeye-session outputs/real_handeye --output outputs/real_offset
```

在 [辨识协议 §5.4](identification-plan.md#54-可复算的视觉秩检查) 的 15 姿态合成算例上（输出至 `outputs/m3_offline_handeye/`）：

- 视觉可观测秩为 **5**，前五个奇异值为 `[636.99, 399.09, 269.33, 220.21, 71.31]` px/rad，后两个均小于 $10^{-6}$ px/rad；
- 无噪声注入 `[2, -1, 3, -2, 1.5]` mrad 偏移时，最大恢复误差为 **$4.19\times 10^{-14}$ rad**；
- 带噪四方案独立留出对比（`fig6`）中，`none` 为 `0.575 px / 4.25 mN·m`，纯视觉 `handeye` 虽将重投影压至 `0.500 px` 但重力误差升至 `5.85 mN·m`，而 `fusion` 同时压低两者（`0.502 px / 1.30 mN·m`）。

## 2. M4 运行时安全封装与 P0/P1 闭环

- **不可绕过的运动前检查**：`FrankaClient.move_joints_torque` 在真实硬件分支强制启用 `preflight_check`、显式工具几何（`tool_collision_box_m` 或 `bare_flange=True`），并基于官方速度/加速度限位（默认 0.5 倍缩放）做逐点 `stride=1` 自碰撞与运动学检查。`TorqueTrackingSession.set_target` 限制单步目标跳变（默认 `0.05 rad`）。
- **防双倍负载与状态联锁**：真实硬件强制 `require_idle=True` 与 `verify_post_stop=True`；`runtime` 模式分别按 `fci`（要求 `m_ee == 0`）、`desk`（要求 `m_load == 0`）和 `none`（仍禁止 `m_ee` 与 `m_load` 同时非零）执行防重计联锁。
- **显式五态停止状态机**：`idle -> running -> stopping -> stopped / stop_failed`。任何停止提交失败、超时、末帧缺失或停后未静止都会进入 `stop_failed` 并持续抛错，禁止静默吞错。
- **`CalibratedFrankaRuntime`**：支持参数 JSON 往返、仅在 `observable_mask=True` 轴应用零偏、受限折扣（`≤ 0.85`、`ε_v ≥ 0.02 rad/s` 且通过连续域上界验证）的真实 `franky.FrictionCompensationParams` 构建、`apply_payload`（Desk 模式零次调用 `set_load`，FCI 模式写前查 `m_ee == 0` 并核验读回）与 `rollback` 回退。

## 3. 快速上真机前的精简过渡核对单

既然本机 Panda 与 DM4310+D435i 工装此前已经完成过称重和真机联调，后续从离线进入真机实验时，建议按以下最短路径推进：

1. **离线已闭环（无需重复做）**：`franky-control 2.1.0+libfranka.0.9.2` 绑定适配、`PREEMPT_RT` 内核检查、Run v2 原子读写、延迟/负载/动态惯量/M0–M4 摩擦/L1–L3 评测、M3 手眼与零偏联合求解、M4 运行时与全部 P0/P1 安全守卫。
2. **可选依赖已锁版本安装**：`uv sync --locked --extra handeye --extra neural` 可一次性补齐 `opencv-contrib-python`、`pyrealsense2`（D435i 采图与 ChArUco 检测）和 `torch`（`M5` 神经摩擦）。
3. **上机前现场确认（每次开机一次）**：
   - 若工装/支架/走线自上次称重后未拆改，沿用现有实测参考；
   - 按 [real-robot-sop.md §4](real-robot-sop.md#4-现场准备与-desk-负载核查) 核对 Desk `m_ee`、FCI `m_load` 与 `m_total` 符合当前模式（辨识 `bare-only` 为三零，运行时只选单一登记来源）；
   - 带地址的 `check_panda.py` 和 `doctor --host` 连接时都会写入碰撞阈值。先核准写入参数和设备地址，获授权后再复核状态和三项质量。
4. **真机实验进度与必做待做清单**：

   **已完成（现有实测数据保留，勿删除）**
   - [x] 装夹爪态动力学采集（`outputs/real_session`：`step`、`loaded_dwells`、`03..06_fourier`、`inertia_wrist_*`、`chirp_j4`）
   - [x] D435i 交互式手眼采图与初版 BA 求解（`outputs/real_handeye`：18 帧，`DICT_5X5_100`，`rms=1.1104 px`）
   - [x] 实测 1–3 ms 一致 FCI 丢包的连续块容错（`step`、`chirp`、`dwells`、`friction` 全链路已打通）

   **必做待做项（下次进实验室按序完成）**
   - [ ] **空载裸法兰全套采集（核心必做，约 6–7 分钟）**：拆下夹爪并确认 Desk `m_ee == 0`，采集空载 `step`、`bare_dwells` 和 `03..06_fourier`，用于辨识不受末端负载和线缆拖拽污染的纯净本体延迟、传感器零偏与 `M0–M5` 摩擦，并为配对负载辨识提供裸臂基线。
   - [ ] **配对负载与 6D 惯量辨识**：将新采的 `bare_dwells` 放入 `outputs/real_session/bare_dwells`（与已有的 `loaded_dwells`、`inertia_wrist_*` 配对），解出精确夹爪质量、质心与 6D 惯量，彻底消除 J2/J4 重力向摩擦的泄漏。
   - [ ] **离线安装 CPU 版 PyTorch 并完成含 `M5` 的全量标定**：离线环境下安装 `[neural]` extra（已配置官方 `pytorch-cpu` 源，无 CUDA 冗余），在空载会话上跑完整 `M0–M5` 标定。
   - [ ] **重力 + 视觉零偏融合与留出校验**：联合 `bare_dwells`、`loaded_dwells` 与 `outputs/real_handeye` 运行 `joint-offset`，并做留出帧交叉验证，核查纯视觉 BA 中偏大的 J5/J6 零偏（约 `±0.85°`）是否与相机外参耦合。
   - [ ] **跨负载泛化验证与真机闭环消融对照**：用“空载本体摩擦 + 配对负载”预测已采的装夹爪 `03..06_fourier` 验证泛化能力；随后按 `CalibratedFrankaRuntime` 逐项启用（基线 → 负载 → 零偏 → 保守摩擦补偿）采集真机闭环对照。
   - [ ] **（可选）降低采集链路丢包率**：下次采集前检查笔记本有线网卡节能/中断延迟与 CPU 调频策略，尽量压低当前约 1% 的 2–4 ms FCI 短丢包。

5. **后续实机与离线命令参考**

以下真机步骤仅供通过验收后获授权的操作员使用，执行前按[真机操作手册](real-robot-sop.md)核对。将两处 `<robot_ip>` 替换为同一个已核准的机器人地址。离线准备好依赖后用 `uv run --no-sync` 复用环境。`collect` 在每个大阶段预检完成后要求人工输入大写 `RUN`，一次确认覆盖列出的所有子任务。

```bash
# 1) 确认获准写入碰撞阈值。拆夹爪后核对报错和 m_ee == m_load == m_total == 0
uv run --no-sync examples/check_panda.py --host "<robot_ip>" --approve-collision-behavior

# 2) 空载裸法兰全套辨识采集（本体 step + bare_dwells + 4 段 Fourier）
uv run --no-sync franka-twin collect --host "<robot_ip>" \
  --profile configs/bare.yaml --dwell-profile configs/dm4310_d435i.yaml \
  --stages ready step dwells fourier --load-state bare --session outputs/real_bare_session \
  --execute --approve-collision-behavior
```

后续处理使用已保存的数据，不需要连接机械臂。第 4 步仅在尚未安装所需依赖时执行。

```bash
# 3) 将 bare_dwells 复制到带载会话目录，完成配对负载与 6D 动态惯量标定
cp -r outputs/real_bare_session/bare_dwells outputs/real_session/bare_dwells

# 4) 离线补装 CPU 版 torch（随时可做，无需连接机器人）
uv sync --locked --extra handeye --extra neural

# 5) 分别跑空载本体标定（含 M5）与带载配对标定（含 6D 动态惯量）+ 重力视觉零偏融合
uv run --no-sync franka-twin calibrate --session outputs/real_bare_session --output outputs/real_bare_cal
uv run --no-sync franka-twin calibrate --session outputs/real_session --output outputs/real_cal --full-inertia
uv run --no-sync franka-twin joint-offset --dwell-run outputs/real_bare_session/bare_dwells \
  --loaded-dwell-run outputs/real_session/loaded_dwells --handeye-session outputs/real_handeye --output outputs/real_offset
```
