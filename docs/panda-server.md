# Panda FCI 同步步进仿真

这个服务用于在本机用 `franky` 测试纯力矩控制器和采集程序。它复用 `franky-sim` 的 Server 5 协议、状态编码和模型库编译器，由本仓的 [ActuatorPlant](../src/franka_twin/sim/plant.py) 推进 Panda。FCI 服务只监听 IPv4 回环地址，同时服务一个客户端，不连接真机。

## 离线轨迹预览

`franka-twin preview` 不连接机械臂、相机或 FCI 服务。它先逐采样点检查关节限位余量、速度、加速度和自碰撞，再用 MuJoCo Studio 在浏览器中播放三维目标轨迹。Menagerie 风格的深蓝棋盘地面只作视觉参照。加 `--check-only` 只打印分段表，不启动网页。全部通过返回 0，检查未通过返回 1，配置或启动错误返回 2。

```bash
# 采集轨迹，自动挂载 DM4310 夹爪和相机
uv run --extra gripper franka-twin preview --profile configs/dm4310_d435i.yaml \
  --stages dwells fourier wrist --port 8765

# 手眼巡回，从 Ready 出发，逐姿态停留后返回 Ready
uv run franka-twin preview --poses configs/handeye_auto_poses.yaml

# 仅审核指定工具的碰撞几何，将 ./tool.xml 换成实际工具 MJCF
uv run franka-twin preview --tool-mjcf ./tool.xml --stages all --check-only
```

| 预览模式 | CLI 选择方式 | 检查范围 |
|---|---|---|
| 采集（collect） | `--stages`，默认 `dwells fourier wrist`，可选 `all` | 裸臂配对停留用 `--profile configs/bare.yaml --dwell-profile configs/dm4310_d435i.yaml`。傅里叶幅值用 `--fourier-amplitude`（默认 0.25 rad），窗型用 `--fourier-window {sin4,flat_top}`（默认 `sin4`） |
| 手眼（handeye） | `--poses` 指向含 `poses_deg` 或 `poses_rad` 的 JSON/YAML（N×7） | 每段过渡 3.5 s，每姿态停留 0.5 s，结束后自动回 Ready（与 `handeye auto` 默认行为一致，可传 `--no-return-to-ready` 关闭）。`--board-pos X,Y,Z` 可覆盖文件中的 `board_center_in_base_m`（基座系，m），标定板只显示，不参与碰撞检查 |

当前 CLI 用互斥的 `--stages` 和 `--poses` 区分两种模式，不接受 `--mode collect` 或 `--mode handeye`。两者均可用 `--velocity-scale` 和 `--accel-scale` 指定限位比例（默认均为 0.35）。

**核对工具和轨迹。** `--tool-mjcf <xml>` 优先挂载指定工具。否则，默认配置在安装 `[gripper]` 时按传感器、相机和参考开度自动装配，缺包时提示并退回 `fallback_collision_box_m`。裸法兰配置不自动装夹爪。预览和网页使用同一套几何，现场采集预检仍按自身配置使用碰撞盒或裸法兰。

`ready`、`step`、`chirp` 只显示保持目标，不预测实际起点到 Ready 的路径或力矩响应。傅里叶预览默认使用 `sin4`，可加 `--fourier-window flat_top` 预演平顶窗四段轨迹。表中 `Margin` 是最小关节角余量，`Hits` 是碰撞帧数，仍须独立检查工作台、标定板及线缆净空。

**网页访问。** `--port` 默认 8765，占用时顺延，`--strict-port` 要求指定端口可用。按终端显示的实际网址打开，检测到局域网地址时会显示 LAN 链接。网页可经局域网访问，仅在受信任网络中开启，结束后按 Ctrl+C 退出。

## 启动和验证

使用 Linux x86-64、Python 3.12、可用的 C 编译器（`cc`）和项目默认的 Panda Server 5 客户端。首次安装需要下载依赖。`fci-sim` 会安装项目锁定的多协议版 `franky-sim`。

### 用脚本完成一次采集

在仓库根目录运行 [panda_step.py](../examples/panda_step.py)。脚本在本机启动服务、采集 J4 正负阶跃、严格回读记录，再关闭服务。如果已有进程占用 `127.0.0.1:1337`，请先停止该服务。

```bash
uv run --extra fci-sim examples/panda_step.py
```

脚本会打印两个 Run 目录。将其中一个路径传给[阶跃分析脚本](../examples/step_latency.py)，无需重启模拟器。下面的 `<时间戳>` 请替换为实际值。

```bash
uv run --no-sync examples/step_latency.py "outputs/sim_j4_<时间戳>/steps/step_j4_pos"
```

### 分别调试服务端和客户端

如需保留服务状态，改用两个终端，均在仓库根目录运行。第一个终端启动服务，看到 `ready at 127.0.0.1:1337` 后保持运行。

```bash
uv run --extra fci-sim franka-twin panda-server
```

第二个终端用 `--no-sync` 复用同一环境。先检查空闲状态和三项质量。默认裸臂应显示 `Idle`、无错误，`m_ee`、`m_load`、`m_total` 均为零。确认后再采集 J4 正负阶跃。`--step-joints` 从 0 编号，每次采集请指定新目录。

```bash
uv run --no-sync franka-twin doctor --sim --host 127.0.0.1
uv run --no-sync franka-twin collect --sim --host 127.0.0.1 \
  --profile configs/bare.yaml --stages step --step-joints 3 \
  --session outputs/panda_sim_j4 --execute --yes
```

在第一个终端按 Ctrl+C 退出。空闲、停止和重新连接均保留物理状态、滤波器、延迟队列和登记负载。要从初态开始新实验，请重启服务。

### 实时观察仿真

将第一个终端的启动命令换成下式。第二个终端照常运行回环客户端。

```bash
uv run --extra fci-sim franka-twin panda-server --preview --preview-port 8766
```

`--preview` 开启只读 MuJoCo Studio 观察器，`--preview-port` 可省略（首选 8766）。按网页横幅访问。观察器以最高 30 Hz 复制仿真时间、关节位置和速度，只保留最新帧。网页慢时丢弃显示帧，不改变 FCI 同步步进。此处显示 Plant 实际状态，离线 `preview` 显示目标轨迹。

### 只运行服务端回归

停止独立的服务后执行下面的命令。`-m ""` 取消默认筛选，包含需要绑定回环端口的集成测试。

```bash
uv run --extra fci-sim pytest -m "" tests/test_panda_server.py -ra
```

## 使用自己的模型

`--mjcf`、`--params` 和 `--q` 均可单独使用。以下示例假设自定义文件为 `./panda.xml`，辨识文件来自指定了固定输出目录的 `sim2sim --suite m2`。使用[标定脚本](../experiments/calibrate.py)时，将 `--params` 换成该次输出目录中的 `calibrated_params.json`。

```bash
uv run --extra fci-sim franka-twin panda-server --mjcf ./panda.xml \
  --params outputs/m2_offline_calibration/calibrated_params.json \
  --q 0 -0.785398 0 -2.356194 0 1.570796 0.785398
```

- 缺省模型为 Menagerie 的 `panda_nohand.xml`。自定义 MJCF 需要固定基座、按 J1 到 J7 串联的七个具名且有限位的铰链关节，重力向量为 `0 0 -9.81`。可包含固定几何体和网格。活动手指、自由物体等额外自由度超出当前七轴模型的范围。
- 建议在 J7 或与其固连的刚体上提供名为 `flange` 的 site，位置和方向以实际法兰为准。没有该 site 时使用 J7 刚体坐标系沿 Z 轴平移 0.107 m 的默认值。加载标定负载时，法兰所在刚体需要具名。当前末端帧与法兰重合。
- 服务从编译后的裸臂模型提取关节轴、固定变换和连杆惯量，合并固定子刚体，生成客户端使用的 Server 5 模型库。无需另配 URDF。这里只使用自定义 MJCF 中的刚体和几何信息。原有执行器、关键帧、转子惯量、关节阻尼、摩擦和刚体重力补偿由项目接管。请使用没有其他弹簧、耦合约束或额外驱动力的七轴模型。
- `--q` 指定七个物理关节角，单位 rad。默认角度对应 `[0, -45, 0, -135, 0, 90, 45]` 度。关节越限、穿透接触或状态异常会终止服务。此接口面向无接触辨识与控制，未实现夹爪、接触力传感器或真机碰撞反射。

## 辨识参数和负载

不传 `--params` 时使用 M0、零延迟、零关节偏置、零转子惯量和无附加负载。传入 Panda 的 `calibrated_params.json` 后，服务读取以下字段。

| 字段 | 在仿真中的含义 |
|---|---|
| `delay_steps`、`command_lpf_cutoff_hz` | 力矩先排队，再经过可选的一阶低通。每拍 1 ms |
| `friction_model`、`friction_params` | 使用 M0–M5 辨识参数。M5 从导出权重做 NumPy 回放，无需 PyTorch |
| `armature`、`bias_torque_nm` | 七轴转子惯量和可选力矩偏置 |
| `joint_offset_rad`、`observable_mask` | 上报角等于物理角减去零偏。如提供掩码，只在可观测轴应用 |
| `payload` | 法兰坐标系下的 `mass_kg`、`com_m`、`inertia_col_major`。为 `null` 时不添加工具质量 |

**同一负载只建模一次。** 若工具惯量来自辨识文件，请让自定义 MJCF 只保留相应工具的无质量几何。若工具惯量已并入 MJCF，把仿真用参数副本中的 `payload` 设为 `null`。服务无法从任意名称和连杆惯量中识别重复负载。

默认将辨识负载作为物理负载，也登记为控制器的 `m_load`，模拟的 `m_ee` 恒为零。加上 `--unregistered` 可让物理负载保留、初始登记为零，用于预演三项质量为零的辨识流程。此时未补偿的工具重力会引起运动。客户端在空闲时调用 `set_load` 只更新登记负载和重力模型，不会再次挂载工具。使用 `bare-only` 配置时，已登记的非零质量会触发采集检查。

## 同步语义和限制

1. 空闲状态包和切换控制模式时的握手包使用递增的 FCI 序号，供 libfranka 读取。此时物理仿真时间不变。
2. 进入力矩控制后，服务发送当前状态，等待对应序号的七轴力矩。每条有效指令（含结束帧）只调用一次 `ActuatorPlant.step`，再发送更新后的状态。旧包、重复包和未来序号不会推进仿真。等待期间仍可处理 TCP 停止或断开。
3. 运动段内可通过 `motion.register_callback` 检查状态、`dt`、相对时间、绝对时间和下一条指令。回调首帧 `dt=0`，之后为 1 ms。控制器或网络阻塞时不会自动补拍，客户端自身的超时约束仍然生效。
4. 当前 `collect` 的上层轨迹插值按主机时钟更新，单次采集的总帧数会随机器负载改变。客户端预检仍使用其配置指定的标准 Panda 几何，无法自动感知服务端的自定义碰撞几何。回环结果仅用于软件验证，不能证明真机时序或安全性。
