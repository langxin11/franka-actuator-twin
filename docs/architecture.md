# 系统架构与 1 kHz 数据契约

[项目首页](../README.md) · [辨识协议](identification-plan.md) · [开发路线与验收](roadmap.md) · [真机 SOP](real-robot-sop.md)

**设计目标**是在一个 Franka Control Interface（FCI）控制会话内，通过同一个力矩回调取得状态、时间和命令。每次实验直接保存为一个 v2 Run。离线辨识、仿真回放和参数部署共享这份数据契约。

**当前版本 0.1.0（M1–M4 离线全链路版）** 已完成 v2 Run 严格校验与原子发布、`franky 2.1.0` 真实绑定适配、两轮独立审查 P0/P1 安全与数据完整性加固（官方运动学限位与不可绕过的工具几何预检、运行时 `m_ee`/`m_load` 防重计联锁、五态停止状态机、三质量通道校验、子窗防泄漏、100 Hz 滤波贯通与连续速度域折扣上界）、延迟三方法、静态配对负载与 6D 动态惯量、`M0–M4`（及懒加载 `M5`）摩擦辨识、`L1–L3` 统一评测、零 ROS 手眼标定与重力/视觉零偏联合融合、以及 `CalibratedFrankaRuntime`（含负载回读、可观测轴零偏、`franky` 摩擦近似与回退）。`sim2sim --suite m1|m2|m3|all`、`calibrate`、`handeye solve` 与 `joint-offset` 均已离线可用，详见 [M1](m1-offline-experiment.md)、[M2](m2-calibration-and-eval.md) 与 [M3/M4 说明](m3-handeye-and-runtime.md)。真机执行入口（`collect --execute`、`handeye capture`）保留阻断保护，待现场授权后接入。

[控制与采集](#1-控制采集与离线计算) · [力矩模式](#2-真机只用力矩模式) · [回调时序](#3-1-khz-同步采样与异步回调) · [Run v2](#4-v2-run-的完整-schema) · [Runtime](#5-python-runtime-的安全导出边界)

## 1. 控制、采集与离线计算

```mermaid
flowchart TB
    P["YAML 配置与轨迹计划"] --> G["预演、负载核验、确认<br/>编排待实现"]
    G --> H["FrankaClient<br/>仅允许力矩控制"]
    H --> F["安装版 franky-control<br/>C++ Motion 与 libfranka"]
    F <-->|"FCI 真机"| R["Panda 或 FR3<br/>RealtimeConfig.Enforce"]
    F <-->|"FCI 回环"| S["franky-sim<br/>RealtimeConfig.Ignore"]
    F -->|"每拍复制五元组"| Q["SequentialExecutor<br/>后台顺序执行"]
    Q --> B["TorqueRunRecorder<br/>绑定适配待完成"]
    B --> D["RunData → v2 Run<br/>JSON 与 HDF5"]
    D --> I["离线辨识<br/>阶跃可用，其余待实现"]
    C["D435i 与 ChArUco<br/>采图和配对待实现"] --> I
    I --> M["MuJoCo Plant 与 L1–L3<br/>待实现"]
    M -->|"留出验证通过"| T["CalibratedFrankaRuntime<br/>角度映射可用，部署待完成"]
    T -.->|"下次会话重新核验"| G

    classDef control fill:#e7f0fd,stroke:#36618c,color:#142e47
    classDef record fill:#e6f5f0,stroke:#237861,color:#103d34
    classDef offline fill:#f4effb,stroke:#7854a9,color:#35214e
    classDef check fill:#fff2da,stroke:#a76c12,color:#583506
    class P,H,F,R,S control
    class Q,B,D,C record
    class I,M,T offline
    class G check
```

本架构在单个 Python 进程内通过 `franky` 直连 **FCI**，并在同一个 1 kHz 力矩回调中同步捕获状态、时间戳与命令。图中的真机与回环服务器是互斥的两个目标，每次只连接一个；图中的 MuJoCo Plant 则在离线进程中直接步进，用于已知真值实验和回放。

### 安装与机型边界

- [pyproject.toml](../pyproject.toml) 要求 Python 3.12，声明 `franky-control>=2.1.0`。`[[tool.uv.index]]` 的 `franky-server-5` 指向 [Server 5 索引](https://timschneider42.github.io/franky/whl/by-robot-server-version/5/)，设置 `explicit = true`，`[tool.uv.sources]` 将 `franky-control` 显式绑定到它。[uv.lock](../uv.lock) 把实际 wheel 锁为 `2.1.0+libfranka.0.9.2`。项目通过 `franky` 模块导入已安装的类，不复制 C++ 源码，不用相邻仓库覆盖包搜索路径。
- 本机 Panda 配置用 Server 5。FR3 的 Server 6–10 分别选匹配索引和独立锁文件，详见 [SOP](real-robot-sop.md)。一个 wheel 对应一个协议版本。`robot.server_version` 仅记录配置，改 YAML 不会改变已链接的 libfranka。`FrankaClient` 的 `model="fr3"` 参数只选择关节限位，不能切换 wheel，也不会替换默认 Panda 地址。两个现有 YAML 均为 Panda。
- [Panda 回环仿真](panda-server.md)通过可选依赖 `fci-sim` 安装项目锁定的[多协议版 franky-sim](https://github.com/TimSchneider42/franky-sim#robot-server-versions)，支持 Server 5。[PyPI 上的 franky-sim 1.0.4](https://pypi.org/project/franky-sim/1.0.4/) 只支持 Server 10。验证握手和回调后，仍须用对应机型模型独立检查几何与动力学。真机一律 `RealtimeConfig.Enforce`。仅本地模拟或离线测试可用 `RealtimeConfig.Ignore`。`sim=True` 只改变实时策略，不会启动仿真或验证地址。

### 模块职责与可用程度

| 入口 | 已有行为 | 后续边界 |
|---|---|---|
| [cli.py](../src/franka_twin/cli.py) | `doctor`、`collect` 逐点（`stride=1`）含工具碰撞盒离线预检、`calibrate`、`handeye solve`、`joint-offset`、`sim2sim --suite m1\|m2\|m3\|all` | 现场授权后的 `collect --execute` 与 `handeye capture` 编排 |
| [core/profile.py](../src/franka_twin/core/profile.py) | `load_profile` 校验机型、`torque_only`、关节限位与 `desk_load_mode`；`check_profile_wheel_compatibility` 核对已安装 wheel | 安装摘要绑定 |
| [robot/client.py](../src/franka_twin/robot/client.py) 与 [safety.py](../src/franka_twin/robot/safety.py) | 官方运动学限位、不可绕过的真机工具几何预检、FCI/Desk 防重计联锁、五态停止状态机与 `set_load_safe` 回读 | 现场实机联调 |
| [robot/excite.py](../src/franka_twin/robot/excite.py) | `build_safe_step_profile`、`build_fourier_trajectory`、`build_chirp_torque_profile` 及 `validate_joint_trajectory` | 现场分阶段调度 |
| [robot/recorder.py](../src/franka_twin/robot/recorder.py) 与 [core/run.py](../src/franka_twin/core/run.py) | 异常追踪、溢出检测、末帧排空、`require_complete` 严格检查、`reference_sync_verified`、v2 原子发布与严格回读 | 逐拍硬件参考对时验证 |
| [ident/](../src/franka_twin/ident/) | 延迟三方法（含 Chirp 时钟检查）、配对负载/6D 惯量（三质量与静态门禁）、`M0–M5` 摩擦（100 Hz 滤波、子窗防泄漏、连续域折扣）、重力/视觉零偏联合融合与 `calibrate` 流水线 | 真机实测数据标定与 M5 闭环评测 |
| [sim/](../src/franka_twin/sim/) | `RigidBodyModel`（含工具碰撞盒与 `stride=1` 预检）、`ActuatorPlant`（M0–M4、可选 100 Hz 滤波与限位/浅接触追踪）、`L1–L3` 评测套件、M1–M3 合成实验与 `maniplot` 绘图 | 真机实测回放 |
| [handeye/](../src/franka_twin/handeye/) | 会话校验、纯 NumPy/SciPy `AX=XB`（3 算法）、15 姿态秩检、像素级 2D BA 与懒加载 `dictionary: auto` 冻结检测 | 真机 D435i 采图联调 |
| [robot/runtime.py](../src/franka_twin/robot/runtime.py) | `CalibratedParameters` JSON 往返、可观测轴零偏、`franky.FrictionCompensationParams` 保守构建、`apply_payload` 与 `rollback` | 真机闭环消融对照 |

## 2. 真机只用力矩模式

[AGENTS.md](../AGENTS.md) 的限制覆盖 Panda 和 FR3 的进场、回 Ready、辨识、手眼采图、闭环验证和正常退出。自制末端在 Panda 原生位置伺服下有抖振和反射中止风险。**禁止** `JointMotion`、`CartesianMotion`、`JointWaypointMotion`、`CartesianWaypointMotion`、`JointVelocityMotion`、`CartesianVelocityMotion`，也禁止其他原生位置或速度生成器、对应路点变体及经 libfranka 绕行。`FORBIDDEN_NATIVE_MOTIONS` 与现有 AST 测试仅覆盖列出的六个直接导入名。

| 允许入口 | 力矩如何产生 | 约束 |
|---|---|---|
| `JointImpedanceTracker` | `set_target(q, dq, tau_ff)` 发布参考，C++ 计算七轴阻抗力矩 | 适合回 Ready、停留、滑移、傅里叶、带保持的阶跃 |
| `CartesianImpedanceTracker`、`CRISPTracker` | 笛卡尔阻抗映射到关节力矩，后者是带预设的工厂函数 | 记录增益、滤波、零空间任务与软限位。libfranka 低于 0.15 的构建无 `Robot.model_urdf`。使用 CRISP 时显式传入机型对应的上下限 |
| `SimpleTorqueMotion` | `set_torque` 更新七轴力矩，内部无位置保持律 | 必须有经验证的保持、刷新、超时及退出方案。默认 `signal_timeout=0.05` s |
| `TorqueStopMotion` | 将先前力矩渐变到阻尼律，可含科氏补偿 | 速度达标且渐变完成或达到时限会结束。结束后仍要确认静止，紧急情况使用物理急停 |

以无笛卡尔增益整形的关节阻抗为例，令 $q^r,v$ 为连杆编码器原始角和速度，$q_d,v_d$ 为控制器参考，$d_k$ 为本拍状态的 `tau_J_d`，$D$ 为 `max_delta_tau`。逐轴计算

$$
\begin{aligned}
\tilde u_k &= K_p\,\operatorname{clip}(q_d-q^r)
             + K_d(v_d-v) + \tau_{\rm offset}+\tau_{\rm ff}
             + \tau_{\rm friction}+\tau_{\rm limit}
             + \mathbf{1}_{\rm coriolis}\,c_{\rm model},\\
u_k &= d_k+\operatorname{clip}(\tilde u_k-d_k,-D,D).
\end{aligned}
$$

$u_k$ 是 `next_command.tau_J`。实际增益可平滑变化，成对设定上下限才启用软限位排斥。`relative_dynamics_factor` 不约束力矩跟踪器。控制器所有默认增益与滤波参数均须逐项记录。

安装版 `Robot.move` 的力矩重载默认 `limit_rate=False`、`cutoff_frequency=100.0` Hz，与上式的 franky 内部力矩变化限制分属两层。回调之后还可能有 libfranka 滤波、传输与固件处理。固件含重力及电机摩擦补偿，`friction=None` 关闭的是用户侧附加摩擦项。见 [FCI 控制链路](https://frankarobotics.github.io/docs/doc/libfranka/docs/overview.html) 和 [franky 力矩控制](https://timschneider42.github.io/franky/guide/torque-control.html)。

## 3. 1 kHz 同步采样与异步回调

在 Python 里，`franky.Motion` 是类型联合，文中以 `Motion.register_callback` 泛指在运动实例上注册回调。对力矩对象实际调用的是 `BaseTorqueMotion.register_callback`。下面的片段只在内存中注册，不连接设备。

```python
from franky import SimpleTorqueMotion
from franka_twin.robot import TorqueRunRecorder

recorder = TorqueRunRecorder()
motion = SimpleTorqueMotion(friction=None, compensate_coriolis=False)
motion.register_callback(recorder.on_step)
```

实现依据为已安装的 `franky-control`（上游 `franky` 实现），下表路径均相对上游仓库根目录。

| 顺序 | 文件及符号 | 时序与工程含义 |
|---|---|---|
| 1 | `src/motion/motion_generator.cpp` 的 `MotionGenerator::operator()` | 将本次 `period` 累加到 `abs_time`。替换 Motion 或触发切换时重置相对起点，`rel_time` 重新从零计。新控制循环可重置累计时间 |
| 2 | `src/motion/joint_impedance_base.cpp` 的 `computeCommand`、`src/motion/simple_torque_motion.cpp` 的 `nextCommandImpl` | 用当前状态计算力矩，按状态回读值限制每轴变化 |
| 3 | `src/motion/motion.cpp` 的 `Motion::nextCommand` | 先求 `nextCommandImpl`，再向已注册回调传入 `(robot_state, dt, rel_time, abs_time, next_command)`，最后返回同一命令 |
| 4 | `python/bind_reactions.cpp` 的 `register_callback` 绑定 | 用共享指针持有 Python 回调，控制线程按值捕获状态、三个 `Duration` 和控制信号，将任务交给 `SequentialExecutor`。反应条件的回调只有三个参数，不能替代运动回调 |
| 5 | `python/sequential_executor.hpp`、`python/sequential_executor.cpp` | 256 槽有界无锁入口，转发线程移入无界队列，执行线程依次调用 Python。入口满会丢回调并向标准错误报告，慢消费者会积压内存 |
| 6 | 本仓 `TorqueRunRecorder.on_step` | 在后台把时间转为秒、读取 `command.tau_J`，加锁追加到内存。停止并确认回调完成后再组装数组、写 HDF5 |

**“无抖动同步录包”指消除 Python 调度抖动对配对和采样时标的污染。** 它不承诺 CPU 无抖动、网络无丢包、队列无丢帧或 Python 每毫秒准时运行。禁止用 `time.perf_counter()` 包围 `set_target`、轮询 `robot.state`、用 `tracker.tick()` 返回值或 Python 回调到达时间估计 $L$。同拍只说明因果顺序为“先读 $x_k$，再算 $u_k$”，本拍状态尚未响应本拍新命令。

### 起止、参考值与质量检查

1. **注册时机**。`franky/tracker.py` 中两个 Tracker 的构造函数已调用 `robot.move(..., asynchronous=True)`。取得 `tracker.motion` 后注册可能漏掉开头，应在激励前验证基线和起始标志。要求从第一拍完整记录的段，应选择可在启动前注册的许可 Motion，或先解决 Tracker 注册时序。替换的 Motion 需单独注册，同一 Motion 对象不可重复启动。
2. **参考值的时效**。`src/motion/joint_impedance_tracking_motion.cpp` 经三缓冲区读取最新发布的关节参考，多次写入可能合并，停止更新时最后一份参考（含 `tau_ff`）可持续生效。须另设超时和撤除机制。`TorqueRunRecorder.set_reference` 更新记录器自己的最近值，与 Tracker 的 `set_target` 相互独立。`on_step` 在 Python 执行时才拷贝它们，可能读到较晚的参考。初始全零也可能代表从未设置。应记录参考来源、有效区间和对时证据。没有逐拍参考证据时，禁用依赖它的工具变量估计、精确参考配对与同控制器 L3。阶跃边沿只认 `tau_cmd`。
3. **判断缺拍**。保留首拍，允许首个 `dt=0`。对同一循环内 $k>0$ 核对 $t_{\rm abs}[k]-t_{\rm abs}[k-1]=dt[k]$，同时与独立的 `t_robot_ms` 差值交叉检查。连续 1 kHz 段应为 1 ms，浮点秒比较可用绝对容差 $10^{-7}$ s。若 `dt` 与两个时钟一起跳变，可能是控制周期缺失。若累计时差大于 `dt`，要查漏回调或切换。`success_rate` 反映机器人对控制命令的接收情况，不能替代上述检查。
4. **确认结尾**。`join_motion()` 只等待运动线程。采集编排应在已注册的 `TorqueStopMotion` 回调中，成功写入 `next_command.motion_finished` 为真的末行后发出完成事件，限时等待并核对计数和时钟。连续完整段应满足 $N=1+\operatorname{round}((t_{\rm abs}[N-1]-t_{\rm abs}[0])/0.001)$，同时单独核验首尾标志。此布尔量是回调字段，未列入 v2 HDF5。默认 `tracker.stop()` 自建的停止对象不继承记录回调。可预注册停止对象，再传给 `tracker.stop(stop_motion=stop_motion)`。仅睡眠、等待行数短暂不变或进程退出均不能证明排空。
5. **拒收或切段**。回调异常可只打印到标准错误。缺首尾、容量溢出、异常、时钟倒退和来源不清的记录应隔离诊断。按可定位的内部时间缺口切段，不插值。滤波、延迟历史和滑动窗禁止跨断点、控制会话或数据分组。上述质量检查属于采集协议，当前 `to_run_data` 只复制已收行，空表会抛错。

## 4. v2 Run 的完整 Schema

权威映射为 [core/run.py](../src/franka_twin/core/run.py) 的 `SCHEMA_VERSION = 2`、`DATASET_PATHS` 和 `REQUIRED_KEYS`。一次逻辑实验的最小目录如下。

```text
<run_dir>/
├── meta.json
├── segments.json
└── timeseries.h5
```

- `RunData(meta, segments, arrays)` 的 `num_samples` 取 `len(arrays["t_abs"])`。`save_run` 保留传入元数据并写定 `schema_version=2`、`num_samples=N`。HDF5 根属性 `schema_version` 同为 2。两个 JSON 文件均为 UTF-8。
- `segments.json` 是字典列表，允许 `[]`，暂无强制字段。建议用零起点半开区间 `[start, end)`，分离实验用途与段内角色。例如下列节选中，`end=650` 表示最后一行为 649。建议 `meta.role` 表示整次实验的数据用途（如 `train`），段内 `role` 表示实际动作（如 `step`）。`contiguous_start` 约束可回溯历史，静态段另需 `pair_id` 与 `approach_dir`（±1）。
- 建议 `meta` 保存唯一实验 ID、真实/仿真/合成来源、实体安装与配置摘要、设备和版本、控制器参数、负载快照、参考时效、断点与拒收原因。以下两个 JSON 示例分别表示元数据和段表，除版本与总数外均为协议建议，示例数据只用于离线测试。

```json
{
  "schema_version": 2, "num_samples": 650,
  "experiment_id": "synthetic-step-001", "source": "synthetic",
  "profile": "bare", "split": "training", "role": "train",
  "compensate_coriolis": false, "friction": null
}
```

```json
[
  {"id": 1, "role": "step", "start": 0, "end": 650, "contiguous_start": 0,
   "usable": true, "joint_index": 3}
]
```

### timeseries.h5

每个路径最后一段即 `RunData.arrays` 的键。下表列出全部 20 项，**必填**是 `save_run` 检查的六项。形状和类型是记录器与调用者应遵守的约定，通用写入器按 `np.asarray` 原样写入。七列按 J1 至 J7 排列，索引 0 至 6。

| HDF5 路径 | 必填 | 形状 | 类型 | 单位与来源 |
|---|:---:|---|---|---|
| `/time/t_abs` | 是 | `(N,)` | `float64` | s，`abs_time.to_sec()`，控制循环累计时长，非 UTC |
| `/time/t_rel` | 否 | `(N,)` | `float64` | s，`rel_time.to_sec()`，当前 Motion 内时间 |
| `/time/dt` | 是 | `(N,)` | `float64` | s，`time_step.to_sec()`，从上拍到本拍的周期 |
| `/time/t_robot_ms` | 否 | `(N,)` | `int64` | ms，`robot_state.time.to_msec()`，自机器人启动计时。若不可用则回退到 `round(t_abs*1000)`，回退值不能独立校时 |
| `/obs/q` | 是 | `(N,7)` | `float64` | rad，原始连杆关节角，永久保留原值 |
| `/obs/dq` | 是 | `(N,7)` | `float64` | rad/s，连杆角速度 |
| `/obs/tau_J` | 是 | `(N,7)` | `float64` | N·m，含重力响应的连杆实测力矩，用于负载回归 |
| `/obs/dtau_J` | 否 | `(N,7)` | `float64` | N·m/s，实测力矩导数 |
| `/obs/tau_ext` | 否 | `(N,7)` | `float64` | N·m，`tau_ext_hat_filtered`，仅作外力与异常诊断 |
| `/obs/O_T_EE` | 否 | `(N,16)` | `float64` | $^{O}T_{EE}$ 的 4×4 齐次矩阵按列展开，平移为 m，旋转无量纲。见下文绑定限制 |
| `/obs/m_ee` | 否 | `(N,)` | `float64` | kg，Desk 末端质量 |
| `/obs/m_load` | 否 | `(N,)` | `float64` | kg，FCI 附加载荷质量 |
| `/obs/m_total` | 否 | `(N,)` | `float64` | kg，前两者之和 |
| `/obs/success_rate` | 否 | `(N,)` | `float64` | `control_command_success_rate`，最近 100 条控制命令的接收比例，范围 0–1，非控制期可为 0 |
| `/obs/robot_mode` | 否 | `(N,)` | `int32` | `int(robot_state.robot_mode)`，按对应 wheel 的 `RobotMode` 解码 |
| `/cmd/tau_cmd` | 是 | `(N,7)` | `float64` | N·m，$u_k=$ `next_command.tau_J`，不提前平移，不含固件重力 |
| `/cmd/tau_J_d` | 否 | `(N,7)` | `float64` | N·m，本拍状态回读的无重力期望力矩，既不能充当新命令，也不能与实测力矩互换 |
| `/ref/q_ref` | 否 | `(N,7)` | `float64` | rad，最近的参考关节角快照 |
| `/ref/dq_ref` | 否 | `(N,7)` | `float64` | rad/s，最近的参考关节角速度快照 |
| `/ref/tau_ff` | 否 | `(N,7)` | `float64` | N·m，最近的力矩前馈快照，未含反馈及限幅 |

**实际绑定差异**。锁定 wheel 的 `RobotState.O_T_EE` 是 `franky.Affine`。当前 `np.asarray(robot_state.O_T_EE, dtype=np.float64)` 会抛 `TypeError`。目标转换为 `robot_state.O_T_EE.matrix.ravel(order="F")`，还原用 `row.reshape(4, 4, order="F")`。直接堆叠 4×4 矩阵会变成 `(4N,4)`。[骨架测试](../tests/test_skeleton.py) 使用已展平的假状态，不能证明真实绑定可采。另一个差异是 `current_errors` 为具名属性集合 `franky.Errors`，当前 `read_snapshot` 的迭代操作也会失败。在 [SOP 的回环环境](real-robot-sop.md#3-franky-sim-回环预演)中，另用本仓锁定的 Server 5 wheel 调用项目接口可复现这两项错误。仅在临时离线测试中对位姿做上述转换后，201 行、20 个字段可写入并读回。本仓实现仍需 M1 适配和回归。

### 读写校验与原子发布

`is_run_dir` 只查三文件齐备。`load_run` 按 `DATASET_PATHS` 一次读取存在的已知数据集，当前不强制版本、必填键、形状、有限值或连续性；`save_run` 检查必填键、白名单及首维等长，默认拒绝覆盖非空目录，当前没有跨文件的原子提交。正式使用前应写入新的暂存目录，回读核对 JSON 版本（`schema_version == 2`）与 HDF5 根属性、样本数、上述字段约定、段边界及来源，全部通过再发布。禁止凭目录名或 `is_run_dir` 跳过版本号与完整性检查。

## 5. Python Runtime 的安全导出边界

`CalibratedParameters` 接收 `delay_steps`、`payload`、`joint_offset_rad`、`friction_model` 和 `friction_params`。`CalibratedFrankaRuntime` 构造时只检查零偏形状并调用 `PayloadSpec.validate()`。**当前没有自动读模型、写机器人、注入补偿或延迟预测的实现。** 以下是部署层必须实现和验证的顺序。

1. **冻结输入**。核对机型、设备、固件、实物安装、开度、坐标系、单位、训练来源与独立验证结果。`delay_steps` 应为非负整数，只用于匹配条件的回放或单独验证的预测器，禁止给真机命令额外排队 $L$ 拍。
2. **加载负载**。`PayloadSpec` 用 kg、法兰系质心 m 和以质心为原点、轴平行法兰的惯量 kg·m²，`inertia_col_major` 为九元素列主序。现有校验检查质量在 0–3 kg、有限性、长度、对称性与正质量时的正定性。还应复核主惯量三角不等式、装配与验证来源。3 kg 是代码上限，不能当作任意构型的操作许可。
3. **只选一个负载来源**。核对 $m_{\rm total}=m_{\rm ee}+m_{\rm load}$。用 Desk 完整配置时不得再注入同一负载。用 FCI 时，在静止、无活动控制循环且设备允许修改的状态下，先确认 `m_ee` 为零，查清既有 `m_load`，再由 `FrankaClient.set_load_safe` 经 `assert_no_double_load` 调用 `robot.set_load`。回读质量、`F_x_Cload` 与 `I_load` 并复核总量。现有守卫只拒绝目标质量与 `m_ee` 同时超过 `1e-4` kg，未自动完成上述前后核查。辨识的三零规则另见 [SOP](real-robot-sop.md)。
4. **应用零偏**。`correct_q` 做 $q=q^r+\delta q$，`raw_target_q` 做 $q_d=q_{\rm kin,target}-\delta q$。仅对可观测且验收通过的轴启用。原始编码器空间检查真实限位，修正模型空间检查几何净空。不要修改日志或重复修正 Tracker 内部状态。笛卡尔 Tracker 使用自己的模型，单纯调用这两个函数不会修正其 FK 或雅可比。
5. **显式配置摩擦**。从关闭补偿的基线开始，只把验证过的对称库仑、黏性、逐轴上限和公共速度尺度映射到 `franky.FrictionCompensationParams`，在构造跟踪器时传入 `friction`。非对称、高阶和神经模型需单独验证近似误差，禁止将权重或任意字典直接传入。回路内不做 Python 训练或逐拍磁盘访问。
6. **闭环复核**。相同参考、增益、限幅和热状态下逐项启用负载、零偏、摩擦，记录每一版的回调、实际配置及停点误差。异常立即按 [SOP](real-robot-sop.md) 停止，查明原因后恢复上一次核准配置并复读。任何回退都不得切换到原生位置或速度模式。
