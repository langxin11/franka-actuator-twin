# M3 手眼与关节零偏联合标定、M4 运行时与真机过渡清单

[项目首页](../README.md) · [M1 离线实验](m1-offline-experiment.md) · [M2 标定与评测](m2-calibration-and-eval.md) · [真机 SOP](real-robot-sop.md)

本页说明如何验证手眼外参和关节零偏，再用同一条参考轨迹逐项检查负载、零偏和摩擦补偿。现场执行须另行通过[真机 SOP](real-robot-sop.md) 的验收和授权。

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

### 1.4 采图与留出验证

采图需要 `[handeye]`、相机和 FCI 连接。`handeye capture` 不发运动命令，回车采图，`d` 删除上一帧，`s` 查看状态，`q` 保存退出。`handeye auto --poses configs/handeye_auto_poses.yaml` 会以纯力矩模式走位，须预检并逐姿态确认，提前核对退出路径。离线预览包含返回 Ready，当前 `auto` 采图循环结束后不会自动回 Ready。两者均要求 `--session`，用 `--profile` 选择工具与标定板，真机连接须按 SOP 核准 `--host` 与 `--approve-collision-behavior`。

默认静止窗口 `--settle-s 0.5`，每帧至少 `--min-corners 12` 个角点。`--width` 和 `--height` 覆盖配置中的彩色图尺寸，`--no-save-images` 省略 PNG。回环使用 `--sim --host 127.0.0.1`，仍需相机。

对已有会话做一次可复现的留出检查，无需连接设备。

```bash
uv run franka-twin handeye solve --session outputs/real_handeye \
  --holdout-fraction 0.25 --holdout-seed 0 --output outputs/real_he_holdout
```

- `--holdout-fraction` 默认 0.0，不自动留出。示例留出 25%，`--holdout-seed` 默认 0。也可用 `--localization-frames` 和 `--scoring-frames` 分别指定两组不重叠的帧 ID。两组均不参与外参和零偏拟合，定位帧只估计板位姿，评分帧用于计算留出重投影误差。
- 保持相同划分，加 `--no-fit-offsets` 并换一个输出目录，固定关节零偏做对照。比较两次留出 RMS，检查零偏是否只降低了训练误差。
- `--output` 默认指向会话下的 `solve_out/`。`handeye_result.json` 保存外参、零偏及误差，`report.md` 用于复核训练和留出结果。求解与 `joint-offset` 均可用 `--model panda` 或 `--model fr3`，须与记录机型一致。

## 2. M4 运行时安全封装

- **不可绕过的运动前检查**：`FrankaClient.move_joints_torque` 在真实硬件分支强制启用 `preflight_check`、显式工具几何（`tool_collision_box_m` 或 `bare_flange=True`），并基于官方速度/加速度限位（默认 0.5 倍缩放）做逐点 `stride=1` 自碰撞与运动学检查。`TorqueTrackingSession.set_target` 限制单步目标跳变（默认 `0.05 rad`）。
- **防双倍负载与状态联锁**：真实硬件强制 `require_idle=True` 与 `verify_post_stop=True`；`runtime` 模式分别按 `fci`（要求 `m_ee == 0`）、`desk`（要求 `m_load == 0`）和 `none`（仍禁止 `m_ee` 与 `m_load` 同时非零）执行防重计联锁。
- **显式五态停止状态机**：`idle -> running -> stopping -> stopped / stop_failed`。任何停止提交失败、超时、末帧缺失或停后未静止都会进入 `stop_failed` 并持续抛错，禁止静默吞错。
- **`CalibratedFrankaRuntime`**：支持参数 JSON 往返、仅在 `observable_mask=True` 轴应用零偏、受限折扣（`≤ 0.85`、`ε_v ≥ 0.02 rad/s` 且通过连续域上界验证）的真实 `franky.FrictionCompensationParams` 构建、`apply_payload`（Desk 模式零次调用 `set_load`，FCI 模式写前查 `m_ee == 0` 并核验读回）与 `rollback` 回退。

### 2.1 M4 闭环消融验证（`franka-twin ablation`）

在同一条傅里叶参考轨迹和相同增益下，按 **基线 → 负载 → 零偏 → 摩擦** 逐项叠加。`--conditions` 可选子集，执行按表中顺序排列，Run 目录与条件同名。

| 条件 | 该步变化 |
|---|---|
| `baseline` | 不登记负载，`m_ee == m_load == m_total == 0`。实物带载须另获三零实验许可 |
| `payload` | 只增加已核准的负载登记 |
| `payload_offset` | 再校正可观测轴零偏 |
| `payload_offset_friction` | 再启用受限的对称摩擦近似，`--friction-discount` 默认 0.5，范围为 (0, 0.85] |

**离线复评分。** `--score-dir` 读取已有条件目录，默认将 `ablation_report.json` 和 `ablation_report.md` 写回该目录，可用 `--output` 另存。报告比较七轴关节与法兰平移 RMSE、换向峰值、静止抖动和饱和率。默认使用记录的零偏，可用 `--params` 指定同一次实验的运行时参数包，`--model` 指定与记录一致的机型。缺基线时无相对改善率，参考未验证时分数仅供诊断。

```bash
uv run franka-twin ablation --score-dir outputs/real_ablation --output outputs/real_rescore
```

**执行新对照。** `--execute` 与 `--score-dir` 互斥，必须提供 `--params` 和新的 `--output`。机型、wheel 和配置须匹配。所有条件都要求运行时参数包含显式负载，非基线条件还要求 `approved: true`。

`calibrate` 的输出用于离线评测，`joint-offset` 单独写出 `joint_offset.json`。`calibrated_params.json` 默认零偏为零，且含运行时加载器不接收的 `warnings`。保留原始报告与告警，单独按 [`CalibratedParameters`](../src/franka_twin/robot/runtime.py) 的字段准备运行时参数包，审核负载、零偏、可观测掩码和 `franky_friction_approx`，不能把训练结果直接当作核准参数。以下 `outputs/approved_runtime.json` 代表该参数包。

回环预演用[两个终端](panda-server.md)。服务端以 `--unregistered` 保留物理负载并让登记质量从零开始。客户端先核对 Ready 起点和三质量。

```bash
# 终端一
uv run --extra fci-sim franka-twin panda-server --params outputs/real_cal/calibrated_params.json \
  --unregistered --preview

# 终端二
uv run --no-sync franka-twin ablation --execute --sim --host 127.0.0.1 \
  --profile configs/dm4310_d435i.yaml --params outputs/approved_runtime.json \
  --output outputs/sim_ablation --load-registration fci
```

**真机只用纯力矩。** 仅在[现场验收与授权](real-robot-sop.md#6-逐段确认采集与交接)完成后使用。要求 PREEMPT_RT、`RealtimeConfig.Enforce`、明确批准写入碰撞参数、TTY 逐条件输入 `RUN`，严禁 `--yes`。默认 `--load-registration fci` 须在每次写入前确认 `m_ee == 0` 并核验读回。若已由 Desk 登记，必须保持 `m_load == 0`，选择 `desk` 并排除 `baseline`。下例仅适用于已核准的 Desk 工况，替换地址后再使用。

```bash
uv run --no-sync franka-twin ablation --execute --host "<robot_ip>" --approve-collision-behavior \
  --profile configs/dm4310_d435i.yaml --params outputs/approved_runtime.json \
  --load-registration desk --conditions payload payload_offset payload_offset_friction \
  --output outputs/real_ablation
```

默认 `--duration 6` 秒，`--fourier-amplitude 0.25` rad，`--velocity-scale` 和 `--accel-scale` 均为 0.35。预检覆盖运动学目标和启用零偏后的编码器目标。执行前确认已在起点附近，程序拒绝偏差超过 0.06 rad 的条件。拒绝确认只跳过当前条件，异常时按 SOP 停止。禁止用 `--overwrite` 覆盖现场证据。

## 3. 快速上真机前的精简过渡核对单

**保留已有实测数据。** `outputs/real_session` 已有带载阶跃、停留、四段傅里叶、腕部与扫频记录。`outputs/real_handeye` 有 18 帧，字典 `DICT_5X5_100`，初次 BA 的 RMS 为 1.1104 px。短时丢包需逐块核查，先排查有线网卡、调度和 CPU 调频。尚需补齐裸臂配对、M5 实测对比、J5/J6 零偏留出检验、跨负载泛化与真机消融。

**1. 离线准备与预览。** 一次同步所需依赖。以下示例检查裸法兰配对轨迹，带夹爪时换用对应配置。去掉 `--check-only` 可在网页查看三维轨迹。

```bash
uv sync --locked --extra handeye --extra neural --extra gripper
uv run --no-sync franka-twin preview --profile configs/bare.yaml \
  --dwell-profile configs/dm4310_d435i.yaml --stages ready step dwells fourier \
  --fourier-amplitude 0.40 --fourier-window flat_top --check-only
```

**2. 现场放行与裸臂采集。** 按 [SOP 第 4 节](real-robot-sop.md#4-现场准备与-desk-负载核查) 隔离换装、核对实物和三零。带地址的检查也会写入碰撞阈值。以下仅供通过验收的授权人员使用，两处地址须一致。真机实时、纯力矩和人工确认要求同上，`collect` 在整阶段预检后逐大阶段确认 `RUN`。

加强激励的候选为 `--fourier-amplitude 0.40 --fourier-window flat_top`（可在上一步预览中传入相同窗型与幅值直接三维预演，勿直接套用 `sin4` 的更高幅值，详见[轨迹检查](roadmap.md#41-激励轨迹幅值诊断与重采建议)）。

```bash
uv run --no-sync examples/check_panda.py --host "<robot_ip>" --approve-collision-behavior
uv run --no-sync franka-twin collect --host "<robot_ip>" \
  --profile configs/bare.yaml --dwell-profile configs/dm4310_d435i.yaml \
  --stages ready step dwells fourier --load-state bare --session outputs/real_bare_session \
  --fourier-amplitude 0.40 --fourier-window flat_top --execute --approve-collision-behavior
```

**3. 离线配对、评测与导出。** 核对停留目标、接近方向、安装记录和三质量。复制前确认目标不存在，保留原始数据。逐步查看报告，负载拟合未通过时停止导出。

```bash
test ! -e outputs/real_session/bare_dwells && \
  cp -R outputs/real_bare_session/bare_dwells outputs/real_session/bare_dwells
uv run --no-sync franka-twin calibrate --session outputs/real_bare_session --output outputs/real_bare_cal
uv run --no-sync franka-twin calibrate --session outputs/real_session --output outputs/real_cal --full-inertia
uv run --no-sync franka-twin joint-offset --dwell-run outputs/real_bare_session/bare_dwells \
  --loaded-dwell-run outputs/real_session/loaded_dwells --handeye-session outputs/real_handeye \
  --output outputs/real_offset
uv run --no-sync franka-twin eval --run outputs/real_session/06_fourier_test_final \
  --params outputs/real_cal/calibrated_params.json --output outputs/real_eval --plot
uv run --no-sync franka-twin export-load --params outputs/real_cal/calibrated_params.json \
  --output outputs/real_load
```

**4. 留出与闭环复核。** 按第 1.4 节比较固定和拟合零偏的留出误差。上面的 `eval` 检验带载模型，跨负载验证还需单独核对裸臂摩擦与配对负载的组合。按第 2.1 节先做回环消融，获准后再做真机对照。已有实测 Run 时离线复算。

```bash
uv run --no-sync franka-twin ablation --score-dir outputs/real_ablation
```
