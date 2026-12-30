# M3 手眼与关节零偏联合标定、M4 运行时与真机过渡清单

[项目首页](../README.md) · [M1 离线实验](m1-offline-experiment.md) · [M2 标定与评测](m2-calibration-and-eval.md) · [真机 SOP](real-robot-sop.md) · [实机标定与闭环实测报告](real-robot-results.md)

本页说明如何验证手眼外参和关节零偏，再用同一条参考轨迹逐项检查负载、零偏和摩擦补偿。现场执行须另行通过[真机 SOP](real-robot-sop.md) 的验收和授权。

## 1. 手眼标定与关节零偏联合优化

### 1.1 为什么 J1 和 J7 无法靠视觉或重力单独辨识？

在闭链约束 $P_i(\delta q) X Z_i = Y_s$ 中，若给首轴 J1 加上常数偏置 $a$、末轴 J7 加上常数偏置 $b$，只要同时令 $X' = Q_z(-b) X$、$Y'_s = Q_z(a) Y_s$，所有角点重投影完全不变；而对于竖直安装的基座，绕 J1 旋转也不改变重力势能。

因此在缺少外部基准时，求解器显式固定 $\delta q_1 = \delta q_7 = 0$（掩码置 `False`、标准差置 `inf`，导出严格 JSON 时序列化为 `null`），仅对 **J2–J6** 进行优化，并在每次求解前用 $J_{\mathrm{eff}} = J_\delta - J_\eta J_\eta^\dagger J_\delta$ 做秩检，防止退化视角被先验伪装成满秩。

![眼在手上闭链几何约束、J1 与 J7 不可观零空间及 18 帧实测视觉可观测奇异值谱](assets/figures/fig_m3_handeye_chain_principle.png)

*最终装夹首帧实测位姿在 MuJoCo 中的三维还原：(a) 闭链 $P_i(\delta q)\,X\,Z_i = Y_s$ 与 J1/J7 绕轴旋转规范自由度；(b) 消去外参与标定板位姿后，18 帧实测视觉雅可比呈严格 5/7 秩（$\kappa=2.48$），后两维奇异值低于 $10^{-6}$ px/rad。*

### 1.2 为什么需要重力 + 视觉联合融合？

纯视觉光束法平差（BA）能压低重投影误差，但腕部小偏移与偏心负载质心容易发生耦合；纯重力残差对俯仰轴敏感，却受限于传感器零偏和低灵敏度轴。联合融合在统一的白化非线性最小二乘中同时求解 $\delta q_{2..6}$、外参 $X = {}^F T_C$、各会话板位姿 $\{Y_s\}$、负载参数 $\theta = (m, mr_F)$ 和力矩偏置 $\beta$，并在独立的**定位帧 / 评分帧**和留出停留姿态上检验泛化。

针对仅有一块 `DFOPTIX CC200-15-11.25` 标定板的使用场景，当配置为 `dictionary: auto` 时，OpenCV 检测入口会在首张有效图像上自动选出匹配角点最多、容量最小的 ArUco 字典，随后在整个会话内**强制冻结**，禁止跨帧切换。所有几何投影、PnP、多算法 `AX=XB`（Tsai / Park / Daniilidis）、可观测性秩检与 2D BA 均基于 NumPy/SciPy，可直接使用已保存的角点离线求解，无需安装 OpenCV 或 RealSense SDK。

### 1.3 运行方式与典型结果

在仓库根目录运行[手眼实验脚本](../experiments/handeye.py)。不传参数时，脚本比较四种估计方法，将报告和图表写入 `outputs/handeye_<时间戳>/`。传入已有的 Panda 手眼会话时，脚本读取保存的帧，打印外参、重投影误差与关节零偏。两种用法均无需连接相机或机械臂。

```bash
# 合成实验
uv run experiments/handeye.py

# 用最终装夹会话的全部帧调试求解过程
uv run --no-sync experiments/handeye.py outputs/real_handeye_final
```

最终装夹的联合 BA 与固定零偏对照分别归档在 `outputs/real_handeye_final_solve` 和 `outputs/real_handeye_final_solve_fixed`，重力与视觉融合结果在 `outputs/real_joint_offset_final`。复现留出评分与融合零偏见[第 3.1 节](#31-复核已有记录)。

合成实验可用以下命令指定输出目录。

```bash
uv run franka-twin sim2sim --suite m3 --output outputs/m3_offline_handeye
```

在 [辨识协议 §5.4](identification-plan.md#54-可复算的视觉秩检查) 的 15 姿态合成算例上（输出至 `outputs/m3_offline_handeye/`）：

- 视觉可观测秩为 **5**，前五个奇异值为 `[636.99, 399.09, 269.33, 220.21, 71.31]` px/rad，后两个均小于 $10^{-6}$ px/rad；
- 无噪声注入 `[2, -1, 3, -2, 1.5]` mrad 偏移时，最大恢复误差为 **$4.19\times 10^{-14}$ rad**；
- 带噪四方案独立留出对比（`fig6`）中，`none` 为 `0.575 px / 4.25 mN·m`，纯视觉 `handeye` 虽将重投影压至 `0.500 px` 但重力误差升至 `5.85 mN·m`，而 `fusion` 同时压低两者（`0.502 px / 1.30 mN·m`）。

### 1.4 采图与留出验证

采图需要 `[handeye]`、相机和 FCI 连接（启动时先检测 RealSense USB 相机，未接入会直接提示并退出，不连接机械臂）。`handeye capture` 不发运动命令，回车采图，`d` 删除上一帧，`s` 查看状态，`q` 保存退出。`handeye auto --poses configs/handeye_auto_poses.yaml` 以纯力矩模式走位，仅做运动学与视觉采集，默认使用 `--desk-load-mode runtime`（允许三零、仅 Desk `m_ee` 或仅 FCI `m_load` 单源负载，仍严格拦截 `m_ee > 0` 且 `m_load > 0` 的双倍负载及总质量不一致；可用 `--desk-load-mode` 覆盖）。程序完成全部姿态、段间及返回 Ready 路径的 `stride=1` 预检后，在摘要中打印当前 `m_ee / m_load / m_total`，默认在开头统一确认一次 `RUN` 连续采集、每帧增量落盘，并在全部采图结束后自动平滑回到 Ready（需要逐姿态确认加 `--confirm-per-pose`，跳过回位加 `--no-return-to-ready`）。两者均要求 `--session`，用 `--profile` 选择工具与标定板，真机连接须按 SOP 核准 `--host` 与 `--approve-collision-behavior`。

默认静止窗口 `--settle-s 0.5`，每帧至少 `--min-corners 12` 个角点。`--width` 和 `--height` 覆盖配置中的彩色图尺寸，`--no-save-images` 省略 PNG。回环使用 `--sim --host 127.0.0.1`，仍需相机。

对最终装夹会话做留出检查，无需连接设备。下例与[第 3.1 节](#31-复核已有记录)的联合 BA 命令相同，运行一次即可。

```bash
uv run franka-twin handeye solve --session outputs/real_handeye_final \
  --holdout-fraction 0.25 --holdout-seed 0 --output outputs/recheck/real_handeye_final_solve
```

- `--holdout-fraction` 默认 0.0，不自动留出。示例按 25% 留出，`--holdout-seed` 取默认值 0。18 帧中，14 帧训练，`frame_002` 和 `frame_010` 只定位标定板，`frame_003` 和 `frame_012` 独立评分。两组留出帧均不参与外参和零偏拟合。也可用 `--localization-frames` 和 `--scoring-frames` 分别指定两组不重叠的帧 ID。
- 保持相同划分，加 `--no-fit-offsets` 并换一个输出目录，固定关节零偏做对照。比较两次留出 RMS，检查零偏是否只降低了训练误差。
- `--output` 默认指向会话下的 `solve_out/`。`handeye_result.json` 保存外参、零偏及误差，`report.md` 用于复核训练和留出结果。求解与 `joint-offset` 均可用 `--model panda` 或 `--model fr3`，须与记录机型一致。

![D435i 首帧的 88 个 ChArUco 角点及 18 帧逐帧重投影误差](assets/figures/fig5_charuco_capture_reproj.png)

*最终装夹会话中，蓝色帧号仅用于定位标定板，紫色帧号对应独立评分帧，另外 14 帧用于训练。*

## 2. M4 运行时安全封装

- **不可绕过的运动前检查**：`FrankaClient.move_joints_torque` 在真实硬件分支强制启用 `preflight_check`、显式工具几何（`tool_collision_box_m` 或 `bare_flange=True`），并基于官方速度/加速度限位（默认 0.5 倍缩放）做逐点 `stride=1` 自碰撞与运动学检查。`TorqueTrackingSession.set_target` 限制单步目标跳变（默认 `0.05 rad`）。
- **防双倍负载与状态联锁**：真实硬件强制 `require_idle=True` 与 `verify_post_stop=True`；`runtime` 模式分别按 `fci`（要求 `m_ee == 0`）、`desk`（要求 `m_load == 0`）和 `none`（仍禁止 `m_ee` 与 `m_load` 同时非零）执行防重计联锁。
- **显式五态停止状态机**：`idle -> running -> stopping -> stopped / stop_failed`。任何停止提交失败、超时、末帧缺失或停后未静止都会进入 `stop_failed` 并持续抛错，禁止静默吞错。
- **`CalibratedFrankaRuntime`**：支持参数 JSON 往返、仅在 `observable_mask=True` 轴应用零偏、受限折扣（`≤ 0.85`、`ε_v ≥ 0.02 rad/s` 且通过连续域上界验证）的真实 `franky.FrictionCompensationParams` 构建、`apply_payload`（Desk 模式零次调用 `set_load`，FCI 模式写前查 `m_ee == 0` 并核验读回）与 `rollback` 回退。

### 2.1 M4 闭环消融验证（franka-twin ablation）

在同一条傅里叶参考轨迹和相同增益下，按 **基线 → 负载 → 零偏 → 摩擦** 逐项叠加。`--conditions` 可选子集，执行按表中顺序排列，Run 目录与条件同名。

| 条件 | 该步变化 |
|---|---|
| `baseline` | 不登记负载，`m_ee == m_load == m_total == 0`。实物带载须另获三零实验许可 |
| `payload` | 只增加已核准的负载登记 |
| `payload_offset` | 再校正可观测轴零偏 |
| `payload_offset_friction` | 再启用受限的对称摩擦近似，`--friction-discount` 默认 0.5，范围为 (0, 0.85] |

**离线复评分与参考对时核验。** `--score-dir` 读取已有条件目录，默认将 `ablation_report.json` 和 `ablation_report.md` 写回该目录，可用 `--output` 另存。报告比较七轴关节与法兰平移 RMSE、换向峰值、静止抖动和饱和率。默认使用记录的零偏，可用 `--params` 指定同一次实验的运行时参数包，`--model` 指定与记录一致的机型。新采集的跟踪 Run 会在落盘前自动执行控制律反演参考对时；对早期未验证归档可追加 `--verify-reference`，在内存中进行因果单调对时并核验力矩律残差与 $\pm 2$ 拍时序敏感度，通过后清除参考未验证告警并在报告中输出 `Control-law reference sync` 核验表（不修改原始 Run 文件）。缺基线时无相对改善率，未验证时分数仅供诊断。

```bash
uv run franka-twin ablation --score-dir outputs/real_ablation_050 --verify-reference --output outputs/real_rescore
```

**执行新对照。** `--execute` 与 `--score-dir` 互斥，必须提供 `--params` 和新的 `--output`。机型、wheel 和配置须匹配。所有条件都要求运行时参数包含显式负载，非基线条件还要求 `approved: true`。

`calibrate` 的输出用于离线评测，`joint-offset` 单独写出 `joint_offset.json`。`calibrated_params.json` 默认关节角零偏为零。运行时加载器忽略 `bias_torque_nm` 和 `warnings` 等离线字段，力矩截距不会自动成为硬件补偿。保留原始报告与告警，单独按 [`CalibratedParameters`](../src/franka_twin/robot/runtime.py) 的字段准备运行时参数包，审核负载、零偏、可观测掩码和 `franky_friction_approx`，不能把训练结果直接当作核准参数。以下 `outputs/approved_runtime.json` 代表该参数包。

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

Panda 已完成 M1–M4 实机验证，包括裸臂和带载采集、两组 M0–M5 标定、跨负载终测、18 帧手眼留出、重力与视觉零偏融合、`export-load` 和四组闭环消融。完整数字与告警见[实机标定与闭环实测报告](real-robot-results.md)。**本次导出包仍为 `approved: false`。任何新实验均须独立验收和授权。**

### 3.1 复核已有记录

先按[实机报告第 7 节](real-robot-results.md#7-已知局限与后续优化方向)离线复算动力学标定、跨负载终测和消融。保留 `outputs/` 下原始会话和报告，使用新输出目录。确认同温态停留的安装记录、目标、接近方向与三质量一致。静态负载未通过时停止导出。跨负载参数应与裸臂标定逐字段相同，只有 `payload` 来自配对标定。

在含归档数据的仓库根目录运行以下命令。前两条对最终装夹会话使用相同的留出划分，第三条用完整手眼会话和裸臂、带载停留融合零偏。`outputs/real_final_loaded_session/loaded_dwells` 指向 `outputs/real_loaded_055/loaded_dwells`。复算结果均写入 `outputs/recheck/` 下的同名目录。

```bash
uv run franka-twin handeye solve --session outputs/real_handeye_final \
  --holdout-fraction 0.25 --holdout-seed 0 --output outputs/recheck/real_handeye_final_solve
uv run franka-twin handeye solve --session outputs/real_handeye_final \
  --holdout-fraction 0.25 --holdout-seed 0 --no-fit-offsets \
  --output outputs/recheck/real_handeye_final_solve_fixed
uv run franka-twin joint-offset --dwell-run outputs/real_bare_session/bare_dwells \
  --loaded-dwell-run outputs/real_final_loaded_session/loaded_dwells \
  --handeye-session outputs/real_handeye_final --output outputs/recheck/real_joint_offset_final
```

核对两份 `handeye_result.json` 的 `holdout_split` 是否一致。联合 BA 与固定零偏的留出评分 RMS 应分别为 **2.682 px** 和 **11.205 px**。`joint_offset.json` 中的重投影 RMS（1.143 px）来自全会话拟合。逐轴零偏与外参见[实机报告第 5 节](real-robot-results.md#5-手眼标定与关节零偏)。

复核拆装前后漂移时，将前两条命令的 `--session` 改为 `outputs/real_handeye`，保持留出比例和种子不变，结果分别另存至 `outputs/recheck/pre_solve` 和 `outputs/recheck/pre_solve_fixed`。按同一拟合方式比较两次的 `X_flange_to_cam`。检查零偏复现性时，保留两组停留，将第三条命令的 `--handeye-session` 改为 `outputs/real_handeye`，输出另存至 `outputs/recheck/offset_pre`。

负载导出使用 `real_final_paired_cal` 的同温态配对结果。按第 2.1 节独立核验运行时参数包。

```bash
uv run franka-twin export-load --params outputs/real_final_paired_cal/calibrated_params.json \
  --tool-name dm4310_d435i --output outputs/recheck/load
```

### 3.2 分工况离线预检

本次裸臂和带载分别使用 0.70 rad 与 0.55 rad 的 `flat_top`，速度和加速度缩放分别为 0.70 与 0.60。腕部单独采用 0.75 / 0.75。以下仅预检对应激励段。去掉 `--check-only` 可查看三维轨迹。须另行核对工具几何、起点、过渡段、停留、阶跃和完整路径，禁止在窗型或工装间照搬幅值，见[已知越限工况](roadmap.md#41-激励轨迹幅值诊断与重采建议)。

```bash
uv sync --locked --extra handeye --extra neural --extra gripper
uv run --no-sync franka-twin preview --profile configs/bare.yaml --stages fourier \
  --fourier-window flat_top --fourier-amplitude 0.70 --velocity-scale 0.70 --accel-scale 0.70 --check-only
uv run --no-sync franka-twin preview --profile configs/dm4310_d435i.yaml --stages fourier \
  --fourier-window flat_top --fourier-amplitude 0.55 --velocity-scale 0.60 --accel-scale 0.60 --check-only
uv run --no-sync franka-twin preview --profile configs/dm4310_d435i.yaml --stages wrist \
  --velocity-scale 0.75 --accel-scale 0.75 --check-only
```

### 3.3 新实验放行与推荐顺序

推荐的标准真机实验顺序（避免反复拆装夹爪导致手眼外参漂移，并让手眼走位在准确重力补偿下更平稳）：

1. **裸臂动力学采集**（Desk `m_ee == m_load == m_total == 0`）：使用 `configs/bare.yaml` + `--dwell-profile configs/dm4310_d435i.yaml` 采集 `step`、`bare_dwells` 与 `fourier`。
2. **装紧夹爪定型后采带载动力学并标定负载**（仍保持三零配对，或按批准方案采集）：采 `loaded_dwells`、`fourier`、`wrist`，离线跑 `calibrate` 配对解出质量/质心并用 `export-load` 核对 Desk 参数。
3. **将已核准的夹爪负载登记到 Desk（`m_ee = m, m_load = 0`）**：在机械臂静止时核对 `m_total == m_ee`，确保后续无须再拆卸夹爪。
4. **在最终装夹与负载补偿下执行手眼采图与零偏融合**：运行 `handeye auto`（默认 `--desk-load-mode runtime`，完成全量 `stride=1` 预检后统一确认一次 `RUN` 并增量保存）或 `handeye capture`，随后离线运行 `handeye solve` 与 `joint-offset` 融合，再视需要开展 M4 闭环消融。

放行要求：

- 按 [SOP 第 4 节](real-robot-sop.md#4-现场准备与-desk-负载核查)隔离换装，核对实物、地址、急停和净空。配对辨识须检查 `m_ee == m_load == m_total == 0`，实物带载三零另需专项许可。
- 先完成离线检查和回环预演。即使只读状态，连接也会写入碰撞阈值。仅限通过验收的授权人员使用 `PREEMPT_RT`、`RealtimeConfig.Enforce`、纯力矩模式和 `--approve-collision-behavior`。真机严禁 `--yes`。`collect` 整阶段预检后逐大阶段在 TTY 确认 `RUN`，`handeye auto` 全姿态预检后默认统一确认一次 `RUN`（可选 `--confirm-per-pose`），闭环消融逐条件确认。
- 新采集使用新会话目录，禁止覆盖现场证据。按第 2.1 节核准登记方式和起点，逐条件回读负载。出现异常按 [SOP 第 7 节](real-robot-sop.md#7-停止急停与错误恢复)停止和处置，禁止自动重试。
