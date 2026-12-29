# M2 离线系统辨识与 L1–L3 评测说明

[项目首页](../README.md) · [M1 离线实验](m1-offline-experiment.md) · [辨识协议](identification-plan.md) · [开发路线](roadmap.md)

完成控制延迟对齐和纯刚体动力学建模后，第二步是在统一的数据契约下依次辨识**末端负载**与**关节剩余摩擦**，再用独立留出数据完成 **L1–L3** 分层评测。

```mermaid
flowchart LR
    D["配对双向停留 Run<br/>bare / loaded"] --> P["静态负载辨识<br/>m, r_F (去均值消偏置)"]
    W["腕部优化轨迹 Run<br/>inertia_wrist"] --> I["6D 动态惯量<br/>离散分部求和 + 三角不等式投影"]
    P --> I
    F["7 轴傅里叶训练 Run<br/>train_slow / train_fast"] --> M["摩擦拟合 M0–M4<br/>(可选 M5 PyTorch)"]
    I --> M
    M --> V["val_select 选模<br/>L1 / L2 / L3"]
    V --> T["test_final 独立终测<br/>与校准参数导出"]
```

## 1. 末端负载：静态配对与动态 6D 惯量

### 1.1 为什么空载与带载必须双向配对？

静止时实测关节力矩 $\tau_J$ 同时包含重力矩、传感器零偏和静摩擦残余。如果在相同的目标姿态 $q^*$ 上，分别从负向（`+1`）和正向（`-1`）接近停稳，并对空载 $E$ 与带载 $P$ 做“先同向差分、再双向平均”：

$$
y_i^s = \big[\bar{\tau}_{J,P,i}^s - g_0(q_{P,i}^s)\big] - \big[\bar{\tau}_{J,E,i}^s - g_0(q_{E,i}^s)\big],
\qquad \bar{y}_i = \tfrac{1}{2}(y_i^+ + y_i^-),
$$

共同偏置与方向相关的滞回残余都会大幅抵消。随后在训练姿态（默认 8 个）间按轴去均值，求解 $\theta = (m,\, mr_F^\top)^\top$，并在未参与拟合的留出姿态（默认 3 个）上直接检验残差，与零负载和质心位于法兰原点两个基线对比。

### 1.2 为什么 6D 惯量需要 `inertia_wrist` 轨迹？

静止时惯量对重力矩的贡献恒为零。对于轻载小惯量夹爪（约 0.76 kg、惯量约 $1.5\times 10^{-3}\ \mathrm{kg\cdot m^2}$），常规整臂傅里叶轨迹的腕部角加速度不够强，惯量 6 列的回归矩阵条件数偏大。

`build_inertia_wrist_trajectory` 通过提高 J5–J7 的多频非相干角加速度并保持 J1–J4 小幅配合，显著改善回归矩阵的最小奇异值 $\sigma_{\min}(W_I)$。求解时采用离散分部求和避免对噪声角度二次差分，投影掉 21 列每轴干扰 $[1,\operatorname{sgn}(v),v]$，并通过二阶质量矩 $S = \tfrac{1}{2}\operatorname{tr}(I)\mathbf{I}_3 - I$ 强行满足主惯量三角不等式。只有当留出动态窗上的原始力矩 RMSE 严格优于先验惯量时，才接受 `full_dynamic`。

## 2. 摩擦模型 M0–M5 与多拍动量延迟

- **多拍积分动量窗**：第一阶段发现，1 ms 单步差分会放大速度噪声约 1000 倍。`estimate_momentum_latency(..., window_steps=20)` 在整个连续同向滑动窗内做积分再除以 $Wh$，把白速度噪声放大倍数压低了约 $1/W$。当刚体模型带负载且未提供 `reg_rb_model`/`g_cfg` 时，会显式告警防止抵消未登记重力残差。
- **M0–M4 经典拟合与 M5 懒加载**：M0–M4 仅依赖 NumPy/SciPy，不导入 `torch`。其中 M2 的 `(d2, d3)` 直接对齐已实证的 MuJoCo 4.2.0 `dof_dampingpoly` 项 $-(d_1 v + d_2|v|v + d_3 v^3)$；M3 对缺乏单向激励的轴自动退化回 M1 并写入 `degraded_joints`；M4 在 30 点对数网格上搜索特征速度 $v_s$。M5 使用懒加载 PyTorch（安装 `[neural]` extra 后可用）。
- **回填 `franky` 保守近似**：`fit_franky_symmetric_approximation` 强制限制折扣系数 $\le 0.85$、平滑阈值 $\varepsilon_v \ge 0.02\ \mathrm{rad/s}$，避免速度噪声诱发自激振荡。

## 3. 运行方式与结果解读

在仓库根目录运行[标定脚本](../experiments/calibrate.py)。不传参数时，它会生成一组带真值的合成数据，比较 M0–M4，完成负载辨识和 L1–L3 评测。

```bash
uv run experiments/calibrate.py
```

**复用同一组数据比较模型**时，在脚本中调整 `run_offline_calibration` 的 `models` 参数，把上次打印的 `session/` 目录传给脚本。也可以传入包含相应训练、验证和终测 Run 的采集会话。每次拟合都将结果写到新的 `outputs/calibration_<时间戳>/` 目录。`--no-sync` 仅跳过依赖同步，传入会话目录才会跳过数据生成。

```bash
uv run --no-sync experiments/calibrate.py "outputs/calibration_<时间戳>/session"
```

**固定输出目录**时可改用 CLI。按输入来源选择一条即可。

```bash
# 生成合成数据并标定
uv run franka-twin sim2sim --suite m2 --output outputs/m2_offline_calibration

# 读取已有会话并标定，按实际路径替换输入和输出目录
uv run franka-twin calibrate --session outputs/real_session --output outputs/real_cal \
  --no-neural --full-inertia
```

输出目录包含 `report.md`、`calibration_report.json`、`calibrated_params.json`（含 `armature`、`delay_steps`、负载与选中摩擦参数）、各模型 JSON 文件及两张双栏科研图：

1. **`fig4_m2_payload_and_inertia`**：左侧比较留出姿态上零负载（`1.63 N·m`）、质心置零（`0.14 N·m`）与辨识负载（`0.001 N·m`）的重力残差；中间展示各轴残差（约 `0.4–1.4 mN·m`）；右侧对比 6 个质心惯量分量真值、先验与动态辨识结果（`wrist` 激励使 $\sigma_{\min}$ 提升 `6.61×`）。
2. **`fig5_m2_friction_and_l1_l2_l3`**：左侧对比 M0–M4 在独立 `test_final` 上的分组 L1 力矩 RMSE；中间展示 100/500/1000 ms 开环端点 MAE（M0 `14.7°` → M3 `0.004°`）；右侧叠加 `test_final` 6 秒闭环回放的 J4 误差（M3 几乎贴零）。

## 4. 已知局限与真机放行前剩余项

- **单步/多拍动量噪声边界**：在 `2e-4 rad/s` 噪声与强非对称 M3 摩擦下，20 拍积分动量窗虽命中真值 `L=2`，但次优候选仍落在 2% 容差内，因此算法诚实地保持 `is_ambiguous=true`。实机仍应以静止阶跃和 Chirp FRF 交叉校验为主。
- **转子惯量与滤波链路**：当前合成标定脚本将 `ground_truth.armature` 显式标记为 `synthetic_ground_truth_prior` 并完整写入导出参数以便复现；真机流程需启用训练集估计或独立标定先验，并把 `libfranka` 默认 100 Hz 一阶低通滤波统一贯通到训练标签和仿真评估。
- **离线标定**直接读取已有数据，无需执行 `collect --execute`。正式真机放行前仍需核验强制绑定已审核工具几何和真实速度/加速度上限的预检（不允许普通开关跳过）、辨识 Run 强制要求三质量通道完整、运行时独立核验 `m_ee`、更严格的跨会话切片防泄漏检查，以及连续速度域上的 `franky` 摩擦折扣验证。
