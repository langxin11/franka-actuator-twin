# M1 与 M2 基础离线实验说明

[项目首页](../README.md) · [架构与数据契约](architecture.md) · [辨识协议](identification-plan.md) · [开发路线](roadmap.md)

在接入真实机械臂之前，我们需要先回答一个最基本的问题：**如果系统里真的存在 $L$ 拍控制延迟、转子惯量和关节摩擦，我们的采集契约、动力学模型和辨识算法能不能把它们准确还原出来？**

本文档介绍当前已经打通的离线实验闭环——从 MuJoCo 直接力矩仿真生成 1 kHz 同步数据，到原子落盘与严格回读，再用三种互补的延迟辨识算法交叉验证，并说明实验揭示的几个关键物理现象和当前边界。

```mermaid
flowchart LR
    P["MuJoCo ActuatorPlant<br/>1 kHz 直接力矩 + FIFO 延迟 L"] --> S["合成激励 Run v2<br/>阶跃 / 傅里叶 / Chirp"]
    S --> IO["原子保存与严格回读<br/>连续性、时钟与有限值校验"]
    IO --> E1["静止阶跃估计<br/>k_v - k_u - 1"]
    IO --> E2["广义动量平衡<br/>逐拍滞后扫描"]
    IO --> E3["单轴 Chirp FRF<br/>复频响 + ZOH 校正"]
    E1 --> R["summary.json 与科研曲线<br/>(outputs/m1_offline_experiment/)"]
    E2 --> R
    E3 --> R
```

## 1. 三种延迟辨识方法的物理直觉

### 1.1 静止力矩阶跃：为什么公式里要减一拍？

在 `franky` 的 1 kHz 回调里，每一拍的记录顺序都是“先读取当前状态 $x_k$，再计算本拍命令 $u_k$”。

假设真实控制链路没有额外延迟（$L = 0$）。第 500 拍发出阶跃力矩 $u_{500}$ 时，它作用于区间 $[500, 501)$，因此最早要在第 501 拍的状态 $\dot{q}_{501}$ 里才能看到速度变化。如果再叠加上 $L = 2$ 拍的纯延迟，那么 $u_{500}$ 直到区间 $[502, 503)$ 才真正作用到执行器上，速度最早在第 503 拍起跳：

$$
\hat{L} = k_v - k_u - 1 = 503 - 500 - 1 = 2.
$$

减去的那 1 拍，就是因果采样顺序本身占用的周期，而不是控制器的额外滞后。

对于带噪声数据，算法用起跳前基线速度的中位数和 MAD（中位绝对偏差）构造稳健阈值 $\max(5\times 10^{-4},\,3\sigma_{\mathrm{MAD}})$，只有连续 3 拍同号超过阈值时才认定起跳，并回标到这 3 拍的首拍 $k_v$。即使窗口内包含幅值更大的撤阶下降沿，边沿检测也会按时间顺序优先定位首个满足静止基线条件的起跳边沿，并拒绝多轴同时冲击、符号反向和时钟断点。

![Panda 实测 J4 阶跃的 100 Hz 低通边沿、因果速度起跳检测与 14 次双向阶跃延迟分布](assets/figures/fig_m1_latency_principle.png)

*Panda 实机裸臂阶跃实证：(a) 指令边沿 $k_u$ 后第 1 拍即在 `tau_J_d` 中按 100 Hz 一阶低通（$\alpha=0.386$）响应；(b) J4 负向阶跃中速度在 $k_v - k_u = \hat{L}+1 = 4$ ms 处突破 $\pm 3\sigma_{\mathrm{MAD}}$ 基线；(c) 七轴 14/14 有效阶跃的延迟分布，取重复出现的最短延迟 $L=3$ ticks。*

### 1.2 广义动量平衡：不靠静摩擦起跳的滞后扫描

在连续滑动段上，令刚体质量矩阵为 $M_r(q)$（不含转子惯量）、广义动量为 $p = M_r(q)v$、动能为 $T = \tfrac{1}{2}v^\top M_r(q)v$。对每个候选延迟 $L \in \{0, \dots, 10\}$，利用共同的有效样本掩码计算残差力矩：

$$
r_{k}(L) = u_{k-L} + g_{\mathrm{cfg},k} - g_k + \nabla_q T_k - b_k - \frac{p_{k+1} - p_k}{h}.
$$

只有当 $L$ 取到真实延迟时，命令力矩才能与动量变化在时间上精确对齐，剩余量才能被常数偏置、库仑摩擦、黏性阻尼和等效转子惯量 $\operatorname{diag}(a)$ 很好地线性解释。因此，分轴回归的残差均方根在真实延迟处会出现明显的极小值。

算法会先按时钟连续性切分数据块，并与 `segments.json` 中 `usable=true` 的有效区间及 `contiguous_start` 取交集，确保任何候选延迟都不会跨越缺拍借用历史指令。

### 1.3 单轴 Chirp FRF：为什么要扣除半拍 ZOH 滞后？

对单个关节施加对数扫频力矩 $u$（以闭环实测 `tau_cmd` 作为输入，速度 $\dot{q}$ 作为输出），通过 Welch 互谱法直接估计频响 $H(f) = S_{vu}(f) / S_{uu}(f)$ 和相干性 $\gamma^2(f)$，全程不使用零相移预滤波。

在 1 kHz 离散零阶保持（ZOH）仿真中，若 $v_{k+1} = v_k + \frac{h}{M}u_{k-L}$，其 Z 变换为

$$
H(e^{j\omega h}) = \frac{h}{M}\frac{e^{-j\omega(L+1)h}}{1 - e^{-j\omega h}}
= \frac{h}{M}\frac{e^{-j\omega(L+0.5)h}}{2j\sin(\omega h / 2)}
\approx \frac{e^{-j\omega(L+0.5)h}}{j\omega M}.
$$

也就是说，**因果零阶保持本身会带来 $0.5h$（0.5 ms）的等效相位滞后**。

同时，低频段黏性阻尼 $B$ 会使 $j\omega H(\omega) = \frac{j\omega}{j\omega M + B} e^{-j\omega \Delta t_{\mathrm{eff}}}$ 的相位明显下弯。如果直接对 $\angle(j\omega H)$ 做直线拟合，低频弯曲会把斜率拉偏。当前实现先以相干加权最小二乘拟合三参数复频响模型 $(M_{\mathrm{eff}}, B_{\mathrm{eff}}, \Delta t_{\mathrm{eff}})$ 分离阻尼相位，再扣除 0.5 ms 得到净延迟：

$$
\hat{L}h = \Delta t_{\mathrm{eff}} - 0.5h.
$$

## 2. MuJoCo 数字孪生模型约定

`RigidBodyModel` 与 `ActuatorPlant` 基于 `mujoco_menagerie` 的 `panda_nohand.xml` 和 `fr3.xml` 通过 `MjSpec` 在内存中构建，不修改缓存模型文件。

- **执行器与惯量分离**：移除 Menagerie 默认的位置伺服执行器，改为直接力矩 `<motor>` 执行器。裸臂刚体模型将 `armature`、`damping`、`frictionloss`、`dof_dampingpoly` 和 `body_gravcomp` 全部清零；等效转子惯量与摩擦只在 `ActuatorPlant` 中显式注入一次。
- **法兰与 `attachment` 坐标**：物理法兰 `panda_link8` 位于 `link7` 局部 $z$ 轴 0.107 m 处；Panda 的 `attachment` 相对物理法兰绕 $z$ 轴旋转 $+135^\circ$。负载 `PayloadSpec` 始终表达在法兰系，惯量绕负载质心、轴平行法兰，列主序 9 元存储。
- **MuJoCo 4.2.0 高阶阻尼实证**：通过单关节正负速度扫描实验确认，该版本的 `dof_dampingpoly` 产生被动阻尼力矩
  $$\tau_{\mathrm{passive}} = -\big(d_1 v + d_2 |v| v + d_3 v^3\big),$$
  因此 M2 模型的 `d2` 与 `d3` 分别写入 `dof_dampingpoly[:, 0]` 和 `[:, 1]`。
- **M3 / M4 耦合 Box-QP 摩擦步进**：非对称库仑（M3）与 Stribeck 弱化（M4）关闭原生摩擦约束，在含转子惯量的耦合质量矩阵 $M = M_r + A_r$ 上求解带框约束的二次规划，保证静止保持、方向非对称阻力与跨轴惯性耦合同时满足 KKT 条件。

在 `configs/dm4310_d435i.yaml` 的前 8 个停留目标上，去均值后的重力雅可比列范数为 `[0.00, 21.99, 16.46, 17.37, 3.09, 3.89, 0.18]` N·m/rad，负载回归矩阵列归一化条件数为 `2.04`，与[辨识协议 §5.1](identification-plan.md#51-先判断哪些轴可观测)的参考算例一致。

## 3. 运行方式与结果解读

只检查延迟估计时，先运行[单次阶跃示例](../examples/step_latency.py)。它会打印命令边沿、速度起跳和延迟拍数。需要七轴扫描、动量与扫频交叉验证时，再运行[完整实验](../experiments/latency.py)。

```bash
uv run examples/step_latency.py
uv run experiments/latency.py
```

完整实验把数据写入 `outputs/latency_<时间戳>/`。修改估计算法后，可直接读取其中的 `runs/step_j4_pos`，省去整套仿真。将下方路径换为脚本打印的实际目录。

```bash
uv run --no-sync examples/step_latency.py "outputs/latency_<时间戳>/runs/step_j4_pos"
```

如果下游流程要求固定输出路径，完整实验也可通过 CLI 启动。与上面的完整实验二选一即可。

```bash
uv run franka-twin sim2sim --suite m1 --output outputs/m1_offline_experiment
```

可通过 `--delay` 修改真值延迟拍数，`--seed` 固定随机种子，`--no-plot` 或 `--no-save-runs` 跳过绘图或落盘。默认会在输出目录生成 `summary.json`、合成 Run v2 样本以及三张双栏科研图（PDF 与 600 dpi PNG）：

1. **`fig1_step_response_latency`**：展示 J4 力矩阶跃边沿 `tau_cmd` 与前馈 `tau_ff` 的差异、起跳检测窗口内 `k_u` 到 `k_v` 的因果间隔（$\hat{L}+1=3$）、以及 $L=0..10$ 扫描与七轴正负双向恢复结果。
2. **`fig2_cross_validation_momentum_chirp`**：对比无噪与含噪单步动量平衡残差曲线、Chirp FRF 相干性 $\gamma^2(f)$，以及 `angle(j\omega H)` 实测点与复频响模型曲线的贴合情况（虚线标出纯延迟渐近斜率，直观体现低频黏性阻尼导致的相位弯曲）。
3. **`fig3_plant_dynamics_verification`**：在同一双向方波脉冲下对比 M0（无摩擦漂移）、M1（原生对称摩擦）与 M3（非对称 Box-QP 摩擦，正向加速更快、反向制动更强并最终被静摩擦锁定），右侧给出 8 个停留目标上的重力雅可比灵敏度柱状图。

默认参数（$L=2$）下，典型离线结果如下：

- 七轴正负双向含噪阶跃：14/14 准确恢复（共识延迟 `2` 拍）；
- J4 延迟扫描 $L=0..10$：11/11 准确恢复；
- 无噪广义动量平衡：7 个轴全部指向 `L=2`，曲线尖锐且无歧义；
- Chirp FRF（扣除 0.5 ms ZOH）：无噪 `1.867 ms`、含噪 `1.866 ms`，均取整为 `2` 拍。

## 4. 实验揭示的物理现象与当前局限

1. **大延迟下的阻抗保持稳定性**：使用 `DEFAULT_JOINT_STIFFNESS` 与 `DEFAULT_JOINT_DAMPING` 在无摩擦 M0 模型上做阶跃测试时，由于腕部惯量较小，延迟达到 $L \ge 6$ ms 后闭环阻尼项会激发振荡，命令力矩在 $L=9\sim10$ ms 甚至冲至 69–87 N·m。降低保持增益（如 `Kp/4, Kd/2`）后，$L=0..10$ 全部稳定。真机实验必须按实际延迟和刚度重新核验相位裕度。
2. **单步（1 ms）动量平衡的噪声放大**：在 $5\times 10^{-4}$ rad/s 的速度噪声下，1 ms 差分 $(p_{k+1}-p_k)/h$ 会把噪声放大 1000 倍，使残差平台抬高至约 `0.34 N·m`（远大于 1 拍延迟对应的约 `0.0007 N·m` 信号差）。算法已如实将含噪单步曲线标记为 `is_ambiguous=true`，而非强行给出结论。真机含噪场景应优先结合静止阶跃与 Chirp FRF，并在 M2 中采用多拍积分动量窗（如 20–40 ms）抑制差分噪声。
3. **真机默认低通滤波的影响**：`franky` / `libfranka` 在 `Robot.move` 默认启用 100 Hz 截止频率的一阶低通滤波。它本身会引入约 1.5–1.6 ms 的群延迟，若不单独建模，FRF 和阶跃都会把滤波滞后一并计入等效延迟。
4. **离线合成基准与真机实测的边界**：本文第 3 节的已知真值结果来自 MuJoCo 合成仿真；前述工具几何自碰撞预检、`Idle`/静止/`bare-only` 联锁、停止后实测速度与模式复核、带载 `g_cfg` 显式传递及 M3/M4 限位保护已在 `v0.1.0` 闭环，Panda 实机阶跃延迟与 100 Hz 低通实测见[实机标定与闭环实测报告](real-robot-results.md#2-延迟转子惯量与偏置诊断)。仅做离线预检时使用 `uv run franka-twin collect`（不要添加 `--execute`），任何新真机采集均须按[真机操作手册](real-robot-sop.md)重新核准。
