# Panda 与 FR3 真机操作手册

[架构与数据](architecture.md) · [辨识协议](identification-plan.md) · [开发路线与验收](roadmap.md)

> **未经独立安全核查、离线预演与现场人工授权，禁止执行真机采集或参数部署。** `v0.1.0` 已实现纯力矩白名单、`stride=1` 工具碰撞预检、防双倍负载联锁与五态停机保护并完成 Panda 首轮受控实测，但正式核准（`approved: true`）部署包与 6D 惯量独立核验仍待闭环，任何既有实测记录均不授予新的操作或部署许可。下文现场步骤仅供受训、获授权的操作员使用，以本机版本的[厂商手册](https://franka.de/documents)、现场风险评估和已验证的安全回路为准。任一项未确认就停在该步。
>
> **有人员危险、意外接触或失控趋势时，立即触发工作站已验证的物理急停，禁止进入危险区。** 不等待 Python、日志或软件停机。外部激活装置、键盘中断、网络断开和 `TorqueStopMotion` 均不能代替急停。危险解除和复位见[第 7 节](#7-停止急停与错误恢复)。[FCI 设备与启动说明](https://frankarobotics.github.io/docs/doc/libfranka/docs/getting_started.html)

[急停与恢复](#7-停止急停与错误恢复) · [排障](#8-排障速查) · [环境](#2-工作站与-uv-环境) · [回环预演](#3-franky-sim-回环预演) · [负载](#4-现场准备与-desk-负载核查) · [回 Ready](#5-纯力矩回-ready) · [采集](#6-逐段确认采集与交接)

## 1. 先决定能否开始

| 检查对象 | 当前事实 | 放行前应满足 |
|---|---|---|
| 连接 | [CLI](../src/franka_twin/cli.py) 的 `doctor --host` 会先执行 100% 只读的 FCI 链路自检（路由、`1000 Mb/s` 速率、网卡 EEE 与 `:443` Desk 活跃会话），随后才在传入 `--approve-collision-behavior` 时构造 [FrankaClient](../src/franka_twin/robot/client.py)（[裸臂检查脚本](../examples/check_panda.py)的带地址模式同样会构造客户端），默认传入 `default_torque_threshold=20.0`（N·m）与 `default_force_threshold=30.0`（N）。现场批准值需单独核对。 | **连接会写入碰撞行为**。未传 `--approve-collision-behavior` 时 `doctor --host` 只打印只读网络检查后安全退出；正式连接前须核准设备、碰撞参数及写入影响。 |
| 状态 | [read_snapshot](../src/franka_twin/robot/client.py) 已按安装版绑定读取 `robot.has_errors`、`current_errors`、`last_motion_errors` 及各命名标志 | 离线回归已覆盖有错、无错两种状态；现场仍需在首连时复核 |
| 采集 | [TorqueRunRecorder](../src/franka_twin/robot/recorder.py) 已按 `O_T_EE.matrix.ravel(order="F")` 转换并校验首帧、末帧、1 kHz 连续性与回调异常 | 现场首段采集前仍需在回环或低动态试跑确认无缺拍、无溢出 |
| 运动 | `move_joints_torque` 已分离 `recover_from_errors()`，强制启用 `stride=1` 预检、工具碰撞盒、官方速度/加速度缩放、五态停止状态机与停后静止核验 | 每次启动仍须人工核对起点、目标、增益、净空与急停 |
| 命令行 | `collect` 不带 `--execute` 时只做离线预检。`handeye capture` 和 `handeye auto` 是采集入口，复算已有数据使用 `handeye solve` | 真机执行必须显式传入 `--approve-collision-behavior`，严禁在真机绕过逐段确认或使用 `--yes` |

**真机控制白名单**为 `JointImpedanceTracker`、`CartesianImpedanceTracker`、`CRISPTracker`、`SimpleTorqueMotion`、`TorqueStopMotion`。从首次动作到退出均用纯力矩模式和 `RealtimeConfig.Enforce`。禁止 `JointMotion`、`CartesianMotion`、`JointWaypointMotion`、`CartesianWaypointMotion`、`JointVelocityMotion`、`CartesianVelocityMotion` 及 franky/libfranka 其他原生位置、速度生成器。严禁为排错临时切换。定制负载下 Panda 可能抖振或触发反射。

### 设备信息卡

| 项目 | 现场 Panda（FER） | FR3 |
|---|---|---|
| 设备身份 | 现场记录为 `172.16.1.2`，固件 4.2.2，Robot Server 5，libfranka 0.9.2。未在线核验 | 按铭牌、序列号、Desk 系统镜像和现场分配的 Control 地址核对。本项目覆盖 Server 6–10 |
| 工装 | [bare.yaml](../configs/bare.yaml) 或 [dm4310_d435i.yaml](../configs/dm4310_d435i.yaml)。DM4310、双 `pts_2_0`、D435i 合计约 0.758 kg，固定开度 0 rad，物理偏航 +45° | 重新核对实际质量、质心、惯量、几何、线缆、法兰和相机外参。仓库没有已核准的 FR3 配置 |
| 软件选择 | 当前默认锁文件与两份 YAML 均指向 Panda | 采用独立环境、`model="fr3"`、独立的批准配置和轨迹。禁止沿用 Panda 的主机默认值、Ready、限位或负载参数 |

真机分支可能使用现场 Panda 默认地址。仿真时先启动本机服务器，再显式传入 `--sim --host 127.0.0.1`。仿真客户端校验回环地址后使用 `RealtimeConfig.Ignore`，不会自动启动服务。**禁止将 `--sim` 用于真机。**

## 2. 工作站与 uv 环境

### 2.1 核验内核和运行身份

在将要启动控制进程的用户会话中执行以下本地检查，无需连接机器人。

```bash
uname -a
cat /sys/kernel/realtime
id -nG
ulimit -r
ulimit -l
grep -E 'Max locked memory|Max realtime priority' /proc/$$/limits
```

- 核验正在运行的 PREEMPT_RT 内核，`/sys/kernel/realtime` 应为 `1`。文件缺失、值为 0 或无法证明实时调度可用时停止。安装过内核并不代表本次启动已选中。
- 对照 [Franka 实时内核与权限指南](https://frankarobotics.github.io/docs/doc/libfranka/docs/real_time_kernel.html) 核对 `realtime` 组或等效授权。厂商示例的软硬限制为 `rtprio 99`、`priority 99`、`memlock 102400` KiB。`/proc` 中锁页内存单位为字节。修改组或 PAM 限制后重新登录，服务进程按实际启动环境复核。
- 核验 CPU 负载、调度延迟、网卡和电源管理。将训练、编译、可视化和大文件写入移出控制阶段。实时策略报错时停止，由管理员排查权限、宿主机、容器限制与内核，禁止用 `Ignore` 绕过。

### 2.2 选择匹配的 wheel

以下是本项目范围内的查表起点，按满足条件的**最高版本起点**选行，再依据实际服务器确认。系统镜像版本、Robot Server 编号、libfranka 版本和 Python 包版本是四个不同的量。依据[厂商兼容表](https://frankarobotics.github.io/docs/compatibility.html)、[franky 版本排查](https://timschneider42.github.io/franky/getting-started/troubleshooting.html)及各索引中的 Python 3.12 Linux x86-64 wheel。超出表中已核实范围时重新核对，不自动选最后一行。

| 机型与系统版本起点 | Robot Server / wheel 索引 | `franky-control` 2.1.0 的 libfranka 后缀 |
|---|---|---|
| 本机 Panda 4.2.2（Server 5 起点 4.2.1） | [5](https://timschneider42.github.io/franky/whl/by-robot-server-version/5/franky-control/) | `+libfranka.0.9.2` |
| FR3 5.2.0 | [6](https://timschneider42.github.io/franky/whl/by-robot-server-version/6/franky-control/) | `+libfranka.0.12.1` |
| FR3 5.5.0 | [7](https://timschneider42.github.io/franky/whl/by-robot-server-version/7/franky-control/) | `+libfranka.0.13.3` |
| FR3 5.7.0 | [8](https://timschneider42.github.io/franky/whl/by-robot-server-version/8/franky-control/) | `+libfranka.0.14.2` |
| FR3 5.7.2 | [9](https://timschneider42.github.io/franky/whl/by-robot-server-version/9/franky-control/) | `+libfranka.0.17.0` |
| FR3 5.9.0 | [10](https://timschneider42.github.io/franky/whl/by-robot-server-version/10/franky-control/) | `+libfranka.0.21.3` |

**Panda** 在仓库根目录按 [pyproject.toml](../pyproject.toml) 和 [uv.lock](../uv.lock) 准备环境。分发名为 `franky-control`，导入名为 `franky`。在连接设备前完成依赖同步，后续用 `uv run --no-sync` 复用已核验的环境。更换机型、锁文件或所需依赖后重新同步并核验。

下面以基础环境为例。本机回环仿真需要 `--extra fci-sim`，相机采集需要 `--extra handeye`。两者都需要时，把第一条命令换成 `uv sync --locked --extra fci-sim --extra handeye`。完整可选测试用 `uv sync --locked --all-extras`。请在同一次同步中指定需要保留的全部可选依赖。

```bash
uv sync --locked
uv run --no-sync python -c "import sys, franky; from importlib.metadata import version; print(sys.version, version('franky-control'), franky.__file__)"
uv run --no-sync pytest -m "" -ra
uv run --no-sync franka-twin doctor
```

检查 Python 为 3.12、包为 `2.1.0+libfranka.0.9.2`，模块路径应位于本环境的 `site-packages`。用 `-ra` 核对跳过的测试，未运行的项目不能记为通过。不带地址的 `doctor` 检查包导入、wheel 版本和实时内核标志。缺包时也可能返回 0，请逐项核对输出。此命令不验证实时权限、网络、碰撞行为或机器人状态。

**FR3** 使用单独工作副本与虚拟环境。在该副本替换原有的索引和源映射，不追加重复的 TOML 表。以下以 Server 10 为例，其他版本同步更新索引名称、URL 末段和源引用。详见 [uv 显式索引](https://docs.astral.sh/uv/concepts/indexes/)。

```toml
[[tool.uv.index]]
name = "franky-server-10"
url = "https://timschneider42.github.io/franky/whl/by-robot-server-version/10/"
explicit = true

[tool.uv.sources]
franky-control = { index = "franky-server-10" }
```

在 FR3 副本执行 `uv lock`，审阅版本和来源变化，随后执行上面的同步、导入和测试命令，按表核对对应后缀。保存该设备锁文件。返回 Panda 时切回原副本并重新核对。单改 YAML、`model` 或临时修改 `PYTHONPATH` 都无法切换 wheel 的协议。不得向本仓复制 franky C++ 源码。

## 3. franky-sim 回环预演

### 3.1 不接机器人即可复核的最小试验

**预演 Panda** 时先按第 2 节安装 `fci-sim`，停止占用回环端口的服务，再运行[本机采集脚本](../examples/panda_step.py)。需要分开调试服务端和客户端时，参见[同步步进指南](panda-server.md)。

```bash
uv run --no-sync examples/panda_step.py
```

以下独立示例用于排查上游通信协议，使用上游自带的 FR3 模型。指定协议只改变 FCI 通信。[franky-sim 1.0.4](https://pypi.org/project/franky-sim/1.0.4/) 固定使用 Server 10，不能直接用于本仓的 Server 5 客户端。

以下示例使用本仓相同的 Server 5 wheel，固定模拟器源码提交为 `3b2423f0580432dc291daaf4cd86bcd31c71b7de`。在 Linux x86-64 上用 **Bash** 整段执行。uv 用内联依赖创建独立脚本环境，不使用仓库配置，不写项目锁文件。首次需访问包索引与 GitHub。Server 5–9 的模拟模型库需本地 C 编译器，首次编译产物默认缓存在 `~/.cache/franky-sim`。服务器和客户端都限定为回环地址，端口被占用就停止检查。示例只在仿真上执行一次阻尼停止。

```bash
uv run --no-project --python 3.12 - <<'PY'
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "franky-control==2.1.0+libfranka.0.9.2",
#     "franky-sim @ https://github.com/TimSchneider42/franky-sim/archive/3b2423f0580432dc291daaf4cd86bcd31c71b7de.zip",
# ]
# [[tool.uv.index]]
# name = "franky-server-5"
# url = "https://timschneider42.github.io/franky/whl/by-robot-server-version/5/"
# explicit = true
# [tool.uv.sources]
# franky-control = { index = "franky-server-5" }
# ///

from threading import Event
import franky as f
from franky_sim import SimulationServer
from franky_sim.mujoco_simulator import MujocoSimulator

rows, done = [], Event()

def record(state, dt, rel_time, abs_time, next_command):
    rows.append((state.time.to_msec(), dt.to_msec(), rel_time.to_msec(),
                 abs_time.to_msec(), len(next_command.tau_J)))
    if next_command.motion_finished:
        done.set()

with MujocoSimulator(enable_visualization=False) as sim:
    arm = sim.add_robot()
    with SimulationServer(
        sim, hostname_candidates=["127.0.0.1"], robot_server_version=5
    ) as server:
        server.run_async()
        if arm.hostname != "127.0.0.1":
            raise RuntimeError("仿真地址不符")
        robot = f.Robot("127.0.0.1", realtime_config=f.RealtimeConfig.Ignore)
        stop = f.TorqueStopMotion()
        stop.register_callback(record)
        robot.move(stop)
        if not done.wait(3) or len(rows) < 2 or rows[0][1:4] != (0, 0, 0):
            raise RuntimeError("首尾回调不完整")
        if any(row[4] != 7 for row in rows):
            raise RuntimeError("力矩维度错误")
        for a, b in zip(rows, rows[1:]):
            if not (b[0]-a[0] == b[1] == b[2]-a[2] == b[3]-a[3] == 1):
                raise RuntimeError("时间不连续")
        if robot.state.robot_mode != f.RobotMode.Idle or robot.has_errors:
            raise RuntimeError("模拟器未正常结束")
        print(len(rows), rows[0], rows[-1], robot.state.robot_mode)
        del robot
PY
```

**切换协议**时，按第 2 节同时替换 `franky-control` 后缀、索引名称及其引用、URL 末段、`robot_server_version`。服务器绑定、地址校验和客户端连接三处均保留 `127.0.0.1`。这里的 `Ignore` 只允许用于本地仿真。

上述提交与表中六个 wheel 的回环试验均收到 201 行，`abs_time` 从 0 到 200 ms，第一拍 `dt=0`，随后每拍 1 ms，最后为 `RobotMode.Idle`。行数和机器人启动毫秒取决于仿真初态及停止条件。验收重点是**首尾完整、七轴命令、时钟连续、无异常并回到空闲**。此例没有经过项目的 `read_snapshot` 或 `TorqueRunRecorder`，不会验证它们的类型适配，也不能证明 Panda 的动力学、真实负载或现场安全。

### 3.2 正式采集前的预演要求

**先离线检查，再准备连接。** 按实物选择配置和计划阶段。以下为带工具示例，去掉 `--check-only` 可进入 MuJoCo Studio 三维网页。按[预览指南](panda-server.md#离线轨迹预览)安装 `--extra gripper` 或指定经核对的 `--tool-mjcf <xml>`。结束后关闭网页服务，控制期间不运行可视化。

```bash
uv run --no-sync franka-twin preview --profile configs/dm4310_d435i.yaml --stages all --check-only
uv run --no-sync franka-twin preview --profile configs/dm4310_d435i.yaml \
  --poses configs/handeye_auto_poses.yaml --check-only
```

- [ ] 逐段核对工具几何、关节余量、速度、加速度和碰撞帧数。出现 `fallback_collision_box_m` 提示时仅作初筛。任何未通过项均停止，修正后重新检查。
- [ ] 单独核对实际起点到 Ready、力矩激励响应和周围障碍。`preview` 对 `ready / step / chirp` 只显示保持目标；换用 `flat_top` 或修改幅值时必须在 `preview` 中显式传入对应的 `--fourier-window` 与 `--fourier-amplitude` 重新检查。`collect` 不带 `--execute` 时只做模板预检，不能替代现场实参预检与批准。

1. 使用对应机型的 MuJoCo Plant 和真实末端几何检查每个候选轨迹、停止段、撤阶段与返回路径。覆盖允许的初态偏差、延迟、重力登记差异、摩擦与跟踪误差。拒绝路径中途越限和净空不足，即便两个端点都合格。
2. 在相匹配的模拟服务器上回放实际控制编排。验证默认不执行、逐段确认、拒绝确认、目标超时、记录丢帧、控制异常、停止末帧和 v2 回读。故障注入仅在离线环境进行。模拟器初始 `m_ee` 可能非零，也要验证拒绝路径。
3. 核对项目版本、环境、轨迹摘要、增益、工具配置与计划一致。任一变化都要重新预演。模型或协议预演尚未实现时，最小试验不能替代这些步骤。

## 4. 现场准备与 Desk 负载核查

**以下均为通过软件验收后的现场流程。** 操作员先确认有权执行本段实验、清楚本机急停和复位步骤，且能持续观察工作区。无法同时监护和操作时须另设监护人。

### 4.1 接通控制前

- [ ] 确认急停、安全输入和现场防护已按本机手册测试有效，控制人员在危险区外，急停随手可及。清场并检查基座、工具紧固、夹爪开度、相机、线缆余量、桌面及全路径净空。考虑停机后夹持物或工具失去供电的危险。
- [ ] 更换工装前执行现场停机和能量隔离程序，确认不会意外启动或下落。安装后复核实物、序列号、称重和几何。禁止带电接线或带运动会话换装。
- [ ] 工作站使用专用有线链路，优先直连 **Control 控制箱的 LAN 口**，避开机械臂基座的管理网口、Wi-Fi、转发和共享繁忙网络。连接机械臂前运行只读检查 `uv run --no-sync franka-twin doctor --host <robot_ip>`（不传 `--approve-collision-behavior` 不会连接机器人），核对：链路速率为 **`1000 Mb/s`**（防止网线或重启后静默降速为 `100 Mb/s`）、网卡 **`EEE disabled`**（否则执行 `sudo ethtool --set-eee <dev> eee off`），并停止其他 FCI 客户端。见 [FCI 网络要求](https://frankarobotics.github.io/docs/doc/libfranka/docs/system_requirements.html)。
- [ ] 按铭牌和 Desk 核对目标、系统版本、已安装的 FCI 功能、控制权和安全配置。备份当前末端、负载、工具坐标及相关设置。先选定下表的一种方案，再由有权人员在安全状态下配置 Desk。在激活 FCI 后（FER 保持单点确认状态或确认本机版本允许断开界面后），关闭多余的浏览器 Franka Desk 标签页，确认 `doctor --host <robot_ip>` 中活跃 `:443` 连接数为 `0`（实测保持 Desk 网页连接会使控制箱 101 ms 周期性缺拍峰值由 3 ms 放大至 4–5 ms；详见[实机报告第 7 节](real-robot-results.md#7-已知局限与后续优化方向)）。控制期间禁止对板载 `e1000e` 网卡开启 `tcpdump -j adapter_unsynced` 硬件时间戳抓包，以免驱动锁阻塞触发 `communication_constraints_violation`。

### 4.2 三个质量必须一起看

[libfranka 0.9.2 的 RobotState 定义](https://github.com/frankarobotics/libfranka/blob/0.9.2/include/franka/robot_state.h) 中，Desk 末端 `m_ee` 与 FCI 附加载荷 `m_load` 相加得到 `m_total`。这些是**登记值**，不能据此判断法兰是否真的装了夹爪。

| 用途 | Desk `m_ee` | FCI `m_load` | 预期 `m_total` | 决策 |
|---|---:|---:|---:|---|
| `bare-only` 配对辨识，实物裸法兰 | 0 | 0 | 0 | 保存三零证据 |
| `bare-only` 配对辨识，实物已装夹爪 | 0 | 0 | 0 | 仅适用于明确允许未登记载荷的已评审实验。未补偿重力可能导致下沉或反射 |
| 运行时全部由 Desk 登记 | $m$ | 0 | $m$ | 不调用 `set_load` |
| 运行时全部由 FCI 登记 | 0 | $m$ | $m$ | 先核准参数和原状态，写一次再完整回读 |
| 同一夹爪被两处登记 | $m$ | $m$ | $2m$ | **禁止运动**，约 0.758 kg 的夹爪会被计成约 1.516 kg |

1. **确认清零适用性**。只有现场规则、厂商要求和实验风险评估都允许，才可在静止且允许修改的 Desk 末端设置中选用已核准的空载配置，核对并保存质量、质心和惯量。单独确认先前 FCI 附加载荷已按批准流程移除。不得假定切换配置、重连或改 YAML 会清零。不得清除实物碰撞几何、停用安全功能或修改阈值来满足三零。实物带载且不允许三零时，终止本协议。
2. **批准连接**。确认将写入的碰撞参数与现场要求一致。按本机流程完成解锁、控制权和 FCI 激活。FER 进入 FCI 后保持确认弹窗开启，FR3 按对应版本完成确认，界面操作以[厂商 FCI 启动说明](https://frankarobotics.github.io/docs/doc/libfranka/docs/getting_started.html)为准。此时才允许一个经审核的客户端按明确的主机、机型和 `RealtimeConfig.Enforce` 连接。
3. **从同一新鲜状态复核**。在无运动且模式允许时检查 `RobotMode.Idle`、`robot.has_errors` 为假、速度稳定、关节值有限及三个质量。每项须有限、非负，并核对 $\lvert m_{\rm total}-m_{\rm ee}-m_{\rm load}\rvert\le10^{-4}$ kg。辨识时另调用 [assert_bare_desk_load](../src/franka_twin/robot/safety.py)，逐项应不超过 `ZERO_LOAD_TOL_KG = 1e-4` kg。每次切换工具、重连、恢复和开始新段都重查。`allow_nonzero=True` 只跳过零值检查，例外协议须显式批准、单独建模并隔离数据。
4. **运行时加载**。对所有 `robot.set_load` 调用，**包括目标质量为零的调用**，先确认 `m_ee` 为零，查明已有 `m_load` 的来源。只在无控制循环且配置修改获准时，由审核过的 `set_load_safe` 路径调用 `robot.set_load(mass, com, inertia)`。单独使用 `assert_no_double_load` 无法代替这一流程。
5. **读回后才许可运动**。比较目标和新状态的 `m_load`、`F_x_Cload`、`I_load` 以及 `m_total`、`F_x_Ctotal`、`I_total`。Desk 路线也核对 `F_x_Cee`、`I_ee`。质心以法兰为原点，单位 m，惯量绕质心且轴平行法兰，单位 kg·m²，传参为九元素列主序。按事前规定的容差逐项比较，保留写前、写后快照。任何不一致都停止。`set_load_safe` 在写入后会短轮询等待 FCI UDP 状态刷新（默认每 15 ms、最长 250 ms）再核验回读，超时或防双倍负载违规时立即报错并打印期望与实测三质量及偏差，仍须独立核对总质心、总惯量和现场记录。

**推荐标准真机顺序。** 先完成裸臂动力学采集（三零）→ 装紧夹爪定型后采集带载动力学并标定配对负载 → 将核准后的夹爪负载登记到 Desk（`m_ee = m, m_load = 0`）→ 在最终装夹与负载补偿下运行 `handeye auto` / `handeye capture`（`auto` 默认 `--desk-load-mode runtime`，仍禁止双倍负载）与 `joint-offset` 融合，避免二次拆装破坏手眼外参。

**用 `export-load` 核对 Desk 部署。** 在离线工作站运行以下命令，导出不会改动 Desk，也不会批准参数。

```bash
uv run --no-sync franka-twin export-load --params outputs/real_cal/calibrated_params.json \
  --output outputs/real_load
```

- [ ] 对照 `deploy_summary.md` 核实审批、工装、机型、坐标系和惯量来源。未批准、先验惯量未复核或告警未处理时不部署。
- [ ] 选择 Desk 时，在获准修改且静止的状态下按 `desk_load.json` 逐项核对质量、质心、惯量及单位，保留设置前后记录。确认 `m_load == 0`，禁止调用 `set_load`。重读 `m_ee`、`F_x_Cee`、`I_ee` 和总量，按上面第 5 项逐项比对，任何差异都停止。

**数值防混淆**。0.758 kg 是该工装的常见实测参考量级，YAML 的 0.797 kg 是含紧固件的名义值，CAD 的 0.776955178 kg 用于缩放参考惯量。三者都不能代替本次实物核验。MuJoCo `attachment` 转法兰的 +135° 与物理安装偏航 +45° 各有用途，见[负载与坐标推导](identification-plan.md)。`MAX_SAFE_PAYLOAD_KG = 3.0` 只是代码校验上限。

## 5. 纯力矩回 Ready

**每次回 Ready 都要从当前姿态重新检查路径。** 本机两份 YAML 的 Panda 目标按 J1–J7 为 `[0, -45, 0, -135, 0, 90, 45]` 度，由 `load_profile` 转为 `ready_rad`。自定义工具和 FR3 必须重新核准。`Idle` 只描述控制模式，不能证明已到 Ready。

1. 从最新状态读原始角 $q_0^r$、速度和工具位姿。确认无错、静止、无接触、三质量符合本段方案。指定目标的坐标约定。若已审核为校正运动学目标，用 `raw_target_q` 转回原始编码器角一次，保留两份目标。
2. 对完整路径及停止余量检查七轴角度、速度、加速度、跃度、力矩和力矩变化率，核对自碰撞、桌面、工具、线缆及人员隔离。使用实测工具几何。`fallback_collision_box_m` 只供初筛。[get_joint_limits](../src/franka_twin/robot/safety.py) 仅给静态角度范围，FR3 还需核对随构型变化的速度限制及[机型接口限制](https://frankarobotics.github.io/docs/robot_specifications.html)。
3. 先展示并确认起点、终点、分段、持续时间、预演最小余量、停止方案和负载。初态变化超出批准范围就作废重算。**先确认，后构造 Tracker**。首次动作、每次恢复及新配置都从获准的低动态范围重新验证，禁止自动续跑。
4. 采用 `JointImpedanceTracker`。沿用 [quintic_blend](../src/franka_twin/robot/excite.py) 的 $s=10\lambda^3-15\lambda^4+6\lambda^5$，$\lambda=\operatorname{clip}(t/T,0,1)$。下发 $q_d=q_0^r+s(q_{\rm goal}^r-q_0^r)$ 与 $v_d=\dot s(q_{\rm goal}^r-q_0^r)$，首尾速度和加速度为零。按核准的关节上下限、增益、滤波和补偿跟踪。控制过程中持续检查实测跟踪误差、通信、负载和停止条件。
5. 到达后检查实际角误差、速度和停留波动满足本段事先规定的范围，确认仍有安全余量。超时、提前退出或无法保持时按第 7 节处置。不得因时长已到就判定成功。

[move_joints_torque](../src/franka_twin/robot/client.py) 的设计默认值为过渡 4 s、停留 0.5 s、外环更新 5 ms、`compensate_coriolis=True`。这只说明当前实现，时长和 [safety.py](../src/franka_twin/robot/safety.py) 中的默认增益均未经本手册批准。200 Hz 的 Python 目标更新与 1 kHz C++ 力矩计算应分开记录。不能靠调低 `relative_dynamics_factor` 限制力矩跟踪器。

## 6. 逐段确认、采集与交接

### 6.1 采集确认与续跑

- [ ] `collect --execute` 必须给出 `--session`。`--stages all` 按 `ready / step / dwells / fourier / wrist / chirp` 顺序执行，默认只选前四项。每个大阶段先核对最新状态并完成全部待执行子轨迹和必要返回路径的预检，再显示计划。
- [ ] 在 TTY 中逐大阶段输入大写 `RUN`。一次确认覆盖所列全部子任务，包括必要的回 Ready、各轴正负阶跃或多个傅里叶分段。其他输入跳过该阶段，仍可能提示下一阶段。若需中止实验，不得批准后续动作。执行异常会中断采集，禁止自动恢复。
- [ ] 每个采集子任务结束后单独校验、回读并原子发布 Run v2，再原子更新 `campaign_manifest.json`。`ready` 只记录完成状态。核对 `campaign.log`、清单与实际目录，标记 `done` 不代表数据质量合格。
- [ ] `handeye auto` 完成全部姿态与段间 `stride=1` 预检后，默认在摘要中展示当前 `m_ee / m_load / m_total` 并统一确认一次 `RUN` 连续采集且每帧增量保存（需要逐姿态确认可加 `--confirm-per-pose`）；默认 `--desk-load-mode runtime` 允许单源 Desk/FCI 负载或三零，严禁双倍负载。
- [ ] 仅在复核原会话后，在同一 `--execute --session <目录>` 命令上加 `--resume`，保留机型、配置、仿真或真机模式、负载、窗型、幅值和限位缩放。核实已完成 Run 的三文件与完整性，再逐阶段预检并确认余项。清单与文件不符时停下排查，禁止用 `--overwrite` 覆盖。故障后须先完成[第 7 节](#7-停止急停与错误恢复)，独立决定恢复和重新放行，不续接中断帧。

### 6.2 逐段放行

下表是每一段的放行单。批准仅对当前设备、配置、起点、计划和本次执行有效。未确认、超时或任一项变化时不启动。`--execute` 不能代替现场确认。

| 时机 | 操作员与程序共同核对 |
|---|---|
| 开始前 | 设备与操作员、日期、安装照片或记录、配置和软件摘要、三质量、机型与实时策略、急停可达、工作区无人。确认输出新目录可写且容量充足 |
| 选择段 | 显示段 ID、训练/选模/终测用途、目标和方向、幅值、时长、最大预期位移、最小净空、增益、力矩限制和退出路径。固定跟踪误差、漂移、速度、力矩、抖动、通信和超时的中止标准 |
| 确认 | 复读起点、安全状态和负载。由操作员明确批准本段，再启动相应力矩对象。取消须无动作，任何失败都不自动跳到下一段 |
| 记录 | 验证基线首帧，检查 `motion.register_callback` 的 `(robot_state, dt, rel_time, abs_time, next_command)`。更换 Motion 后重新确认回调。逐拍保留 `next_command.tau_J`，不取 Python 发令时间估计延迟 |
| 结束 | 完成已验证的撤阶、减速和正常停止。等待控制线程结束和末帧回调，确认实际静止、无错误、无异常载荷。核对 [v2 Run](architecture.md) 后再封存。缺拍、回调报错及异常中止须标明失败，保留原始证据 |

按[辨识协议](identification-plan.md)进一步核对本段特有条件。

- **阶跃**只选一轴。检查静止基线、实际命令边沿、撤阶、最大位移和停止保护。阻抗保持时只叠加批准的 `tau_ff`。`SimpleTorqueMotion` 无自身位置保持，必须有已验证的刷新、保持和失效退出方案。YAML 的幅值及阶跃模板不能直接播放。
- **配对停留**按目标、接近方向和安装状态登记。`bare.yaml` 的停留列表为空，须显式安排与夹爪相同的裸法兰目标。换装后从第 4 节重新开始。**滑移及傅里叶**辨识时 `friction=None`，明确记录 `compensate_coriolis`。出现限幅、漂移或抖振先处理安全问题，保留污染标记。
- **手眼**采集时，将 D435i 刚性安装在工具上，标定板在同一会话内相对基座固定。检查镜头、标定板、支架与线缆的完整扫掠空间。只有确认整段曝光都在静止区间内才接收图像，禁止为抢拍而骤停。
- **运行时验证**先用已核准的负载基线，再逐项启用可观测轴的零偏与受限摩擦近似。将 `friction=None` 与 `FrictionCompensationParams` 交替对照。记录双向停点、换向、速度纹波、力矩和饱和。任一安全异常都停止，禁止现场自动调参或切换运动模式。

### 6.3 M4 闭环消融与交接

- [ ] [`ablation --score-dir`](m3-handeye-and-runtime.md#21-m4-闭环消融验证franka-twin-ablation) 只离线复算。`ablation --execute` 会执行纯力矩运动，须先做回环预演，再按本节重新取得现场授权。核对 `--profile`、`--host`、`--params`、`--output`、起点与两套目标坐标下的预检结果。必须使用 PREEMPT_RT、`RealtimeConfig.Enforce` 和 `--approve-collision-behavior`，真机禁止 `--yes`。
- [ ] 逐条件核对参考、增益、登记来源、零偏和折扣，确认后才输入 `RUN`。`baseline` 必须三零，实物带载还须明确获准未登记实验。未获准时排除该条件，禁止为补齐对照清零。已由 Desk 登记时用 `--load-registration desk`，显式限定 `--conditions payload payload_offset payload_offset_friction`。使用默认 `fci` 时每次写前确认 `m_ee == 0`，写后按第 4 节核验。
- [ ] 非基线条件只用已批准参数。先核准负载，再加可观测轴零偏，最后加受限摩擦近似。拒绝确认只跳过该条件。任一异常立即按第 7 节停止。核对 `ablation_report.md` 与原始 Run，参考时序未经验证时只作诊断。退出前复查登记状态，不假定程序会自动复原。

**交接**。确认静止和无活动控制线程，按现场程序退出 FCI，核对并恢复与现有实物一致的批准配置，复核碰撞行为和工具设置。按厂商要求锁定或关机。记录最终配置、Run 路径、是否有效、故障和待处理事项，避免下一班沿用未登记载荷的辨识工况。

## 7. 停止、急停与错误恢复

| 情况 | 立即动作 |
|---|---|
| 正常结束或可控取消，控制链仍正常且无危险 | 执行已预演的受控退出，使用许可的 `TorqueStopMotion` 过渡。等待运动结束，检查实测速度、模式与错误。限时结束也可能仍有速度 |
| 发生反射、通信中断、控制线程异常 | 禁止继续给目标，保留故障，确认现场安全。若不能确认已安全停止或出现危险，立即触发物理急停。禁止依赖失联的软件发出停止命令 |
| 人员进入危险区、异常下坠、抖振失控、缠线、碰撞或其他迫近危险 | 立即触发已验证的物理急停并执行现场应急程序。保持隔离，防止重启及负载坠落。不要伸手扶臂或拆卸工具 |

遇险先保护人员。故障解除前保持停止，按本机[硬件与操作手册](https://franka.de/documents)处置。FR3 的安全输入、末端供电与恢复权限取决于具体版本和配置，参见 [FR3 5.10 操作手册](https://franka.de/hubfs/Operating%20Manual%20Franka%20Research%203_5.10_R02216_1.3_EN.pdf#page=96)。不能假设机械臂停止后自制夹爪也已无能量。

**恢复必须是单独决定，不能由下一次运动隐式触发。**

1. 确保危险区隔离、系统不会意外启动。在安全允许时保存 Desk 报错、异常文本、`current_errors`、`last_motion_errors`、`robot_mode`、最后有效状态与命令，以及成功率、时钟、工装和负载快照。异步异常可能在 `robot.join_motion()` 才抛出。不要发送新运动来探测异常。
2. 排查接触、线缆、负载重计或漏计、初态、轨迹、增益、关节限制、网络与实时调度。现场有权人员确认原因已消除，按对应手册处理急停复位、安全输入、关节位置或安全系统故障。软件恢复不能解除物理急停或替代安全操作员。原因未明、硬件损伤或反复故障时保持停用并联系维护人员。
3. 仅对厂商允许由 FCI 恢复的错误，在急停与安全条件已按规程处理、无在运行运动并单独获准后，才可调用一次 `robot.recover_from_errors()`。抛出异常或返回假立即停止，不循环重试。
4. 重新核对 `robot.has_errors` 为假、模式空闲、实际静止、三质量、碰撞参数、工具和实时状态。复位成功不等于允许开动。按最新位置重新规划并预演回 Ready，重新取得本段确认，不从中断帧续跑。将原 Run 标为中止，复测使用新 ID。

## 8. 排障速查

| 现象 | 排查顺序和处置 |
|---|---|
| `IncompatibleVersionException` | 对照 Desk 和第 2 节检查 Robot Server、索引、锁文件、wheel 后缀与导入位置。模拟器也要核对协议。不要为绕过版本错误升级现场固件 |
| `NetworkException`、连接超时或被占用 | 核对 Control 网口、地址与路由、FCI 功能、Desk 控制权、FER 弹窗及其他客户端。停止并核实前次会话状态 |
| `RealtimeException` 或实时优先级设置失败 | 查运行内核、会话组、软硬限制和服务或容器权限。不得以 `Ignore` 重连真机 |
| `communication_constraints_violation`、成功率下降 | 先运行只读 `franka-twin doctor --host <robot_ip>` 检查网口是否降速至 `100 Mb/s`、网卡 EEE 是否重新开启以及是否有浏览器 Desk `:443` 活跃会话或硬件时间戳抓包；再查调度抖动、共享网络、CPU 负载和回调耗时。对照 `t_abs`、`dt` 与机器人毫秒。空闲时成功率可为 0，控制期间也不能只靠成功率证明日志完整 |
| `joint_reflex`、`cartesian_reflex`、关节或力矩异常 | 先停止，查真实接触、线缆、末端质量与坐标、姿态、增益和限幅。禁止提高碰撞阈值、关闭保护或原样重试 |
| 无法保持、腕部抖动、漂移或工具突然下沉 | 立即按第 7 节判断危险。复核实物与三质量、控制模式、科氏开关、补偿符号和角度单位。退出未获准的三零带载工况 |
| 三零守卫或防重计守卫失败 | 逐项记录 `m_ee`、`m_load`、`m_total`。核对 Desk 与附加载荷来源。禁止删除守卫、改大容差或直接开启 `allow_nonzero` |
| `Errors` 不可迭代、`Affine` 转换失败、记录为空 | 归入绑定适配问题。停止使用此版本采集，回环复现并补回归。不得用空错误列表、单位矩阵或全零命令伪造缺失数据 |
| 回调队列溢出、末帧超时、时间倒退 | 保留标准错误和原始数据，隔离受影响的 Run。检查回调负载、注册时序和停止确认。不得插值后用于延迟辨识 |
| 命令或参数不可用 | 停止执行，核对安装版本和子命令 `--help`。返回[开发路线](roadmap.md)核对阶段，不改用原生运动示例 |

进一步诊断可查 [FCI 故障指南](https://frankarobotics.github.io/docs/troubleshooting.html) 和 [franky 异常说明](https://timschneider42.github.io/franky/getting-started/troubleshooting.html)。其中通用运动示例不构成本项目的真机许可。
