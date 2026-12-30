"""Unit tests for read-only FCI network diagnostics and control-law reference sync."""

from __future__ import annotations

import socket
import struct
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from franka_twin import cli
from franka_twin.core.run import RunData
from franka_twin.robot import (
    PayloadSpec,
    TorqueRunRecorder,
    align_and_verify_reference,
    compare_ablation_runs,
    inspect_fci_network,
    render_ablation_report_md,
)
from franka_twin.robot.netdiag import count_established_tcp_connections
from franka_twin.robot.safety import (
    DEFAULT_JOINT_DAMPING,
    DEFAULT_JOINT_STIFFNESS,
    get_joint_limits,
)
from franka_twin.sim.controllers import JointImpedanceConfig, JointImpedanceController
from franka_twin.sim.dynamics import RigidBodyModel


def _write_proc_net_tcp(path: Path, entries: list[tuple[str, int, str]]) -> None:
    lines = ["  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid"]
    for idx, (ip, port, state) in enumerate(entries):
        ip_hex = f"{struct.unpack('=I', socket.inet_aton(ip))[0]:08X}"
        lines.append(
            f"   {idx}: 010110AC:D000 {ip_hex}:{port:04X} {state} 00000000:00000000 00:00000000 00000000 1000"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_proc_net_tcp_counts_only_established_target_port(tmp_path):
    tcp = tmp_path / "tcp"
    _write_proc_net_tcp(
        tcp,
        [
            ("172.16.1.2", 443, "01"),  # ESTABLISHED -> count
            ("172.16.1.2", 443, "01"),  # ESTABLISHED -> count
            ("172.16.1.2", 443, "08"),  # CLOSE_WAIT -> ignore
            ("172.16.1.2", 443, "06"),  # TIME_WAIT -> ignore
            ("172.16.1.2", 1337, "01"),  # FCI TCP port -> ignore
            ("192.168.0.1", 443, "01"),  # Different host -> ignore
        ],
    )
    assert count_established_tcp_connections("172.16.1.2", 443, proc_net_tcp=tcp) == 2
    assert count_established_tcp_connections("172.16.1.3", 443, proc_net_tcp=tcp) == 0


def test_inspect_fci_network_loopback_and_warnings(tmp_path, monkeypatch):
    lo = inspect_fci_network("127.0.0.1")
    assert lo.interface == "lo"
    assert lo.warnings == ()

    sys_net = tmp_path / "net"
    iface = sys_net / "enp0s31f6"
    iface.mkdir(parents=True)
    (iface / "carrier").write_text("1\n", encoding="utf-8")
    (iface / "speed").write_text("100\n", encoding="utf-8")
    (iface / "duplex").write_text("full\n", encoding="utf-8")
    tcp = tmp_path / "tcp"
    _write_proc_net_tcp(tcp, [("172.16.1.2", 443, "01"), ("172.16.1.2", 443, "01")])

    monkeypatch.setattr("franka_twin.robot.netdiag.sys.platform", "linux")
    monkeypatch.setattr(
        "franka_twin.robot.netdiag._lookup_route", lambda ip: ("enp0s31f6", "172.16.1.1")
    )
    monkeypatch.setattr(
        "franka_twin.robot.netdiag._read_eee_status", lambda dev: "enabled - active"
    )

    rep = inspect_fci_network("172.16.1.2", sys_net_root=sys_net, proc_net_tcp=tcp)
    assert rep.speed_mbps == 100
    assert rep.desk_https_connections == 2
    assert len(rep.warnings) == 3
    assert any("100 Mb/s" in w for w in rep.warnings)
    assert any("ethtool --set-eee enp0s31f6 eee off" in w for w in rep.warnings)
    assert any("2 active TCP connection(s)" in w for w in rep.warnings)

    # Healthy Gigabit + EEE disabled + Desk closed
    (iface / "speed").write_text("1000\n", encoding="utf-8")
    _write_proc_net_tcp(tcp, [])
    monkeypatch.setattr("franka_twin.robot.netdiag._read_eee_status", lambda dev: "disabled")
    ok = inspect_fci_network("172.16.1.2", sys_net_root=sys_net, proc_net_tcp=tcp)
    assert ok.speed_mbps == 1000
    assert ok.desk_https_connections == 0
    assert ok.warnings == ()


def test_doctor_prints_readonly_network_table_before_refusal(monkeypatch, capsys):
    fake_report = Mock(
        rows=(
            ("FCI route", "OK", "172.16.1.2 via enp0s31f6 (src 172.16.1.1)"),
            ("Link speed", "OK", "1000 Mb/s (full duplex)"),
            ("NIC EEE", "OK", "disabled"),
            ("Franka Desk :443", "OK", "0 active HTTPS/WebSocket sessions to 172.16.1.2:443"),
        ),
        warnings=(),
    )
    monkeypatch.setattr("franka_twin.robot.netdiag.inspect_fci_network", lambda host: fake_report)
    rc = cli.main(["doctor", "--host", "172.16.1.2"])
    assert rc == 2
    out = capsys.readouterr().out
    assert "FCI network check" in out and "1000 Mb/s" in out and "Franka Desk :443" in out


def _build_control_law_run(
    *,
    n: int = 300,
    update_period: int = 5,
    race_ticks: tuple[int, ...] = (19, 44, 104, 199),
    compensate_coriolis: bool = False,
    offset: np.ndarray | None = None,
    payload: PayloadSpec | None = None,
    friction: dict | None = None,
    kp: np.ndarray | None = None,
    kd: np.ndarray | None = None,
    max_delta_tau: float | None = 1.0,
) -> tuple[RunData, np.ndarray]:
    """Generate a deterministic 1 kHz Run with realistic outer-loop async race ticks."""
    rb = RigidBodyModel("panda", payload=payload)
    lo, hi = get_joint_limits("panda")
    stiffness = DEFAULT_JOINT_STIFFNESS if kp is None else kp
    damping = DEFAULT_JOINT_DAMPING if kd is None else kd
    off = np.zeros(7) if offset is None else offset
    cfg = JointImpedanceConfig(
        stiffness=stiffness,
        damping=damping,
        lower_joint_limits=lo,
        upper_joint_limits=hi,
        compensate_coriolis=compensate_coriolis,
        max_delta_tau=1.0 if max_delta_tau is None else max_delta_tau,
        friction_comp=friction,
    )
    ctrl = JointImpedanceController(cfg, rb_model=rb)

    t = np.arange(n, dtype=np.float64) * 0.001
    q0 = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
    # Smooth kinematic trajectory published every update_period ticks
    q_kin_true = np.zeros((n, 7))
    dq_true = np.zeros((n, 7))
    tau_ff_true = np.zeros((n, 7))
    for k in range(n):
        k_pub = (k // update_period) * update_period
        tp = k_pub * 0.001
        q_kin_true[k] = q0 + 0.12 * np.sin(2.0 * np.pi * 1.5 * tp + np.arange(7) * 0.3)
        dq_true[k] = 0.12 * 2.0 * np.pi * 1.5 * np.cos(2.0 * np.pi * 1.5 * tp + np.arange(7) * 0.3)

    # Plant state lags slightly behind kinematic target
    q_raw = q0 - off + 0.10 * np.sin(2.0 * np.pi * 1.5 * (t[:, None] - 0.015) + np.arange(7) * 0.3)
    dq = (
        0.10
        * 2.0
        * np.pi
        * 1.5
        * np.cos(2.0 * np.pi * 1.5 * (t[:, None] - 0.015) + np.arange(7) * 0.3)
    )

    tau_cmd = np.zeros((n, 7))
    tau_J_d = np.zeros((n, 7))
    for k in range(n):
        tau_J_d[k] = tau_cmd[k - 1] if k > 0 else np.zeros(7)
        tau_cmd[k] = ctrl.compute_torque(
            q_raw[k], dq[k], q_kin_true[k] - off, dq_true[k], tau_ff_true[k], tau_J_d=tau_J_d[k]
        )

    # Inject realistic SequentialExecutor race: recorder sees the NEXT published ref 1 tick early
    q_ref_recorded = q_kin_true.copy()
    dq_ref_recorded = dq_true.copy()
    for k in race_ticks:
        if k + 1 < n:
            q_ref_recorded[k] = q_kin_true[k + 1]
            dq_ref_recorded[k] = dq_true[k + 1]

    meta: dict = {
        "robot_model": "panda",
        "stiffness": stiffness.tolist(),
        "damping": damping.tolist(),
        "compensate_coriolis": compensate_coriolis,
        "max_delta_tau": max_delta_tau,
        "friction": friction,
        "applied_offset_rad": off.tolist(),
        "reference_active": True,
        "reference_sync_verified": False,
        "condition": "payload_offset_friction" if friction else "baseline",
    }
    if payload is not None:
        meta["payload"] = {
            "mass_kg": payload.mass_kg,
            "com_m": list(payload.com_m),
            "inertia_col_major": list(payload.inertia_col_major),
        }
    run = RunData(
        meta=meta,
        segments=[{"id": 1, "role": "ablation", "start": 10, "end": n - 10, "usable": True}],
        arrays={
            "t_abs": t,
            "dt": np.r_[0.0, np.full(n - 1, 0.001)],
            "t_robot_ms": np.arange(n, dtype=np.int64),
            "q": q_raw,
            "dq": dq,
            "tau_J": np.zeros((n, 7)),
            "tau_cmd": tau_cmd,
            "tau_J_d": tau_J_d,
            "q_ref": q_ref_recorded,
            "dq_ref": dq_ref_recorded,
            "tau_ff": tau_ff_true,
        },
    )
    return run, q_kin_true


def test_align_and_verify_reference_recovers_exact_ticks():
    race = (19, 44, 104, 199)
    run, q_kin_true = _build_control_law_run(race_ticks=race, compensate_coriolis=False)
    raw_ref_before = run.arrays["q_ref"].copy()

    aligned, report = align_and_verify_reference(run)
    assert report.verified is True
    assert report.aligned_ticks == len(race)
    assert report.raw_max_err_nm is not None and report.raw_max_err_nm > 0.1
    assert report.aligned_max_err_nm is not None and report.aligned_max_err_nm < 1e-10
    assert aligned.meta["reference_sync_verified"] is True
    # Input Run must never be mutated in place
    np.testing.assert_array_equal(run.arrays["q_ref"], raw_ref_before)
    assert run.meta["reference_sync_verified"] is False
    # Usable span matches ground-truth kinematic reference exactly
    np.testing.assert_allclose(aligned.arrays["q_ref"][10:290], q_kin_true[10:290], atol=1e-12)


def test_align_and_verify_coriolis_offset_payload_friction_and_ablation():
    payload = PayloadSpec(0.77, (0.004, -0.008, 0.044), tuple((np.eye(3) * 0.0015).flatten()))
    offset = np.array([0.0, 0.001, 0.006, -0.004, 0.014, -0.015, 0.0])
    friction = {
        "coulomb": [0.0, 0.25, 0.2, 0.18, 0.18, 0.17, 0.1],
        "viscous": [0.2, 0.15, 0.25, 0.12, 0.04, 0.05, 0.03],
        "max_torque": [0.35, 0.5, 0.6, 0.4, 0.25, 0.25, 0.15],
        "velocity_epsilon": 0.03,
    }
    base_run, _ = _build_control_law_run(compensate_coriolis=True)
    full_run, _ = _build_control_law_run(
        compensate_coriolis=True, offset=offset, payload=payload, friction=friction
    )

    rb = RigidBodyModel("panda")
    # Default compare_ablation_runs keeps diagnostic warning
    diag = compare_ablation_runs(
        {"baseline": base_run, "payload_offset_friction": full_run}, rb, verify_reference=False
    )
    assert any("Reference timing is unverified" in w for w in diag["warnings"])

    # With verify_reference=True, both runs certify and clear the unverified warning
    verified = compare_ablation_runs(
        {"baseline": base_run, "payload_offset_friction": full_run}, rb, verify_reference=True
    )
    assert not any("Reference timing is unverified" in w for w in verified["warnings"])
    assert verified["reference_sync"]["baseline"]["verified"] is True
    assert verified["reference_sync"]["payload_offset_friction"]["verified"] is True
    md = render_ablation_report_md(verified)
    assert "## Control-law reference sync" in md


def test_align_and_verify_rejects_missing_delta_bad_torque_and_zero_gains():
    run_no_delta, _ = _build_control_law_run(max_delta_tau=None)
    _, rep = align_and_verify_reference(run_no_delta)
    assert rep.verified is False and "max_delta_tau" in rep.reason
    # Explicitly supplying fallback max_delta_tau allows legacy audit
    _, rep_ok = align_and_verify_reference(run_no_delta, default_max_delta_tau=1.0)
    assert rep_ok.verified is True and rep_ok.assumed_max_delta_tau is True

    # Corrupted torque command must fail
    bad_tau, _ = _build_control_law_run()
    bad_tau.arrays["tau_cmd"][100] += 0.5
    _, rep_bad = align_and_verify_reference(bad_tau)
    assert rep_bad.verified is False and "exceeds tolerance" in rep_bad.reason

    # Degenerate zero-gain controller must fail timing sensitivity gate
    zero_gain, _ = _build_control_law_run(kp=np.zeros(7), kd=np.zeros(7))
    _, rep_zero = align_and_verify_reference(zero_gain)
    assert rep_zero.verified is False and "not identifiable" in rep_zero.reason


def test_recorder_reference_history_recovers_skipped_intermediate_publish():
    """If Python publishes ref_1 and ref_2 before on_step drains tick k, history preserves ref_1."""
    rec = TorqueRunRecorder()
    q0 = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
    r0 = q0.copy()
    r1 = q0 + 0.02
    r2 = q0 + 0.04
    zeros = np.zeros(7)
    rec.set_reference(r0, zeros, zeros)
    rec.set_reference(r1, zeros, zeros)
    rec.set_reference(r2, zeros, zeros)
    assert len(rec.reference_history) == 3
    np.testing.assert_array_equal(rec.reference_history[1][0], r1)

    # Build a Run where tick 15 used an intermediate published reference (skipped_q)
    # that was superseded by history[17] before on_step drained tick 15.
    run, _ = _build_control_law_run(n=60, update_period=5, race_ticks=(), compensate_coriolis=False)
    rb = RigidBodyModel("panda")
    lo, hi = get_joint_limits("panda")
    ctrl = JointImpedanceController(
        JointImpedanceConfig(
            stiffness=DEFAULT_JOINT_STIFFNESS,
            damping=DEFAULT_JOINT_DAMPING,
            lower_joint_limits=lo,
            upper_joint_limits=hi,
            compensate_coriolis=False,
            max_delta_tau=1.0,
        ),
        rb_model=rb,
    )
    history = [
        (
            run.arrays["q_ref"][k].copy(),
            run.arrays["dq_ref"][k].copy(),
            run.arrays["tau_ff"][k].copy(),
        )
        for k in range(60)
    ]
    # Midpoint across the tick 14 -> tick 15 update boundary (distinct from both!)
    skipped_q = 0.5 * (run.arrays["q_ref"][14] + run.arrays["q_ref"][15])
    skipped_dq = 0.5 * (run.arrays["dq_ref"][14] + run.arrays["dq_ref"][15])
    history.insert(15, (skipped_q, skipped_dq, zeros.copy()))
    row_idx = [k if k < 15 else k + 1 for k in range(60)]
    # Tick 15 actually computed tau_cmd from skipped_q (history[15]),
    # while the async recorder already saw history[16] (the next target).
    run.arrays["tau_cmd"][15] = ctrl.compute_torque(
        run.arrays["q"][15],
        run.arrays["dq"][15],
        skipped_q,
        skipped_dq,
        zeros,
        tau_J_d=run.arrays["tau_J_d"][15],
    )

    # Without history, skipped_q is absent from recorded q_ref -> cannot recover!
    _, rep_no_hist = align_and_verify_reference(run)
    assert rep_no_hist.verified is False
    # With recorder history, skipped_q is recovered to machine precision!
    aligned, rep_hist = align_and_verify_reference(
        run, reference_history=history, row_reference_indices=row_idx
    )
    assert rep_hist.verified is True
    assert rep_hist.aligned_max_err_nm is not None and rep_hist.aligned_max_err_nm < 1e-10
    np.testing.assert_allclose(aligned.arrays["q_ref"][15], skipped_q, atol=1e-12)


def test_eval_report_verify_reference_end_to_end(tmp_path):
    from franka_twin.core.run import save_run
    from franka_twin.sim.report import evaluate_run_against_params

    run, _ = _build_control_law_run(n=120, race_ticks=(19, 44, 89), max_delta_tau=None)
    run.meta.update(
        {
            "run_id": "test_sync_eval",
            "source": "sim",
            "control_mode": "joint_impedance_torque",
            "split": "test_final",
            "created_at_utc": "2026-12-30T00:00:00Z",
        }
    )
    run_dir = tmp_path / "run"
    save_run(run_dir, run)
    params_path = tmp_path / "params.json"
    params_path.write_text(
        (
            '{"robot_model":"panda","friction_model":"M0","friction_params":{},'
            '"delay_steps":0,"command_lpf_cutoff_hz":null,"payload":null,'
            '"joint_offset_rad":[0,0,0,0,0,0,0],"warnings":[]}\n'
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "eval_out"
    rep = evaluate_run_against_params(run_dir, params_path, out_dir, verify_reference=True)
    assert rep["reference_sync_verified"] is True
    assert rep["reference_sync"]["verified"] is True
    assert rep["reference_sync"]["assumed_max_delta_tau"] is True
    assert rep["reference_sync"]["aligned_max_err_nm"] < 1e-10
    md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "## Reference sync" in md and "verified" in md
