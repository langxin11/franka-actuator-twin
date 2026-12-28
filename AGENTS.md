# AGENTS.md

Engineering rules and safety invariants for `franka-actuator-twin`.

## Non-Negotiable Hardware Safety Rules

1. **Pure Torque Mode ONLY on Real Hardware**:
   - NEVER use `franky`'s native position/velocity motion generators (`JointMotion`, `CartesianMotion`, `JointWaypointMotion`, `CartesianWaypointMotion`, `JointVelocityMotion`, `CartesianVelocityMotion`) on the real Panda robot — Panda's native position servo easily triggers chatter and reflex aborts with custom payloads.
   - ALL real-robot motion MUST run through torque-mode controllers (`JointImpedanceTracker`, `CartesianImpedanceTracker`, `CRISPTracker`, `SimpleTorqueMotion`, `TorqueStopMotion`).
2. **Enforce Real-Time Scheduling on Real Hardware**:
   - Always connect to the real robot with `RealtimeConfig.Enforce`. Only use `RealtimeConfig.Ignore` in `franky-sim` or offline tests.
3. **Anti-Double-Load Invariant**:
   - Franka sums Desk `m_ee` + FCI `m_load` = `m_total`.
   - For payload identification (`desk_load_mode: bare-only`), assert `m_ee == 0`, `m_load == 0`, `m_total == 0` unless explicitly opted in.
   - Before calling `robot.set_load(mass, com, inertia)` in runtime control, assert `m_ee == 0` so mass is never double-counted.
4. **External Dependency Boundary**:
   - Import `franky` as a standard installed Python package (`franky-control` wheel via `uv`). Never vendor `franky` C++ sources into this repository.
5. **1 kHz Synchronized Logging**:
   - Never measure control latency using Python polling timestamps (`time.perf_counter()` around `set_target`). Always record `(robot_state, dt, rel_time, abs_time, next_command)` via `motion.register_callback(...)`.

## Clean-Room & Repository Independence Rule

6. **Strictly Self-Contained — No References to Legacy Repositories**:
   - This repository MUST remain 100% standalone, clean-room, and zero-ROS.
   - Do **NOT** mention, reference, link, import from, or assume compatibility with any historical/deprecated repository or ROS 2 driver stack in source code, docstrings, comments, configs, tests, or documentation.
   - Design and implement every module (`core/`, `robot/`, `ident/`, `sim/`, `handeye/`) cleanly from first principles around `franky`, MuJoCo, and standard scientific Python libraries so future development never inherits legacy architecture assumptions or hidden dependencies.
