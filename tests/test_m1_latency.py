"""Offline regression tests for causal command latency identification."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import chirp

from franka_twin.core.run import RunData
from franka_twin.ident import (
    ChirpLatencyResult,
    MomentumLatencyResult,
    StepLatencyResult,
    StepLatencySummary,
    estimate_chirp_frf_latency,
    estimate_momentum_latency,
    estimate_step_latency,
    estimate_step_latency_detailed,
    summarize_step_latency,
)
from franka_twin.ident.latency import aggregate_step_latencies, check_desired_torque_lpf

H = 0.001
LAGS = [0, 1, 2, 3, 5, 8]


def _clocks(n):
    return dict(t_abs=2 + H * np.arange(n), dt=np.full(n, H), t_robot_ms=9000 + np.arange(n))


def _step(j=3, sign=1, lag=2, edge=100):
    u = np.zeros((200, 7))
    v = np.zeros_like(u)
    u[edge:, j] = 1.5 * sign
    v[edge + lag + 1 :, j] = 0.01 * sign
    return u, v


def _desired_torque(u):
    alpha = 2 * np.pi * 100 * H / (1 + 2 * np.pi * 100 * H)
    desired = np.empty_like(u)
    desired[0] = u[0]
    for k in range(len(u) - 1):
        desired[k + 1] = desired[k] + alpha * (u[k] - desired[k])
    return desired


def test_desired_torque_lpf_checks_whole_transitions_and_skips_drops():
    u = np.random.default_rng(5).normal(size=(50, 7))
    desired = _desired_torque(u)
    ticks = np.delete(np.arange(len(u)), 15)
    cmd, observed = u[ticks], desired[ticks]
    assert check_desired_torque_lpf(cmd, observed)["inconsistent_transitions"] == 1
    result = check_desired_torque_lpf(cmd, observed, t_robot_ms=ticks)
    assert result["expected_alpha"] == pytest.approx(0.385869545)
    assert result["contiguous_transitions"] == 47  # 49 retained samples, one gap
    assert result["inconsistent_transitions"] == 0
    assert result["match_fraction"] == 1.0
    assert result["max_residual_nm"] < 1e-12

    observed[-1, [2, 6]] += [0.1, -0.3]
    result = check_desired_torque_lpf(cmd, observed, t_robot_ms=ticks)
    assert result["inconsistent_transitions"] == 1
    assert result["match_fraction"] == pytest.approx(46 / 47)
    assert result["max_residual_nm"] == pytest.approx(0.3)
    json.dumps(result, allow_nan=False)

    no_pairs = check_desired_torque_lpf(cmd, observed, t_robot_ms=2 * ticks)
    assert no_pairs["contiguous_transitions"] == no_pairs["inconsistent_transitions"] == 0
    assert no_pairs["match_fraction"] == no_pairs["max_residual_nm"] == 0.0


def _step_run(lag, j=0, sign=1):
    u, v = _step(j, sign, lag)
    u += 0.5
    return RunData(
        meta={"joint_index": j},
        arrays=dict(tau_cmd=u, dq=v, tau_J_d=_desired_torque(u), **_clocks(len(u))),
    )


def test_aggregate_directional_steps_with_breakaway_lag_and_rejection():
    delays = [3, 3, 3, 3, 4, 6, 6, 7, 7, 7, 8, 8, 9, 11]
    runs = {f"step{i}": _step_run(lag, i // 2, (-1) ** i) for i, lag in enumerate(delays)}
    runs["rejected"] = _step_run(2)
    runs["rejected"].arrays["dq"] *= -1
    result = aggregate_step_latencies(runs)
    assert result["valid_count"] == 14 and result["total_count"] == 15
    assert result["valid_delays"] == delays
    assert result["recommended_delay_steps"] == result["min_delay_steps"] == 3
    assert result["median_delay_steps"] == 6.5
    assert result["p25_delay_steps"] == 3
    assert list(result["per_run"]) == sorted(runs)
    assert result["per_run"]["step13"] == {
        "valid": True,
        "delay_steps": 11,
        "joint_index": 6,
        "edge_index": 100,
        "onset_index": 112,
        "tau_jd_onset_ticks": 1,
        "warnings": [],
    }
    assert result["per_run"]["rejected"] == {
        "valid": False,
        "error": "Velocity response sign contradicts torque step",
    }
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "delays, expected", [([5], 5), ([6, 3, 4], 3), ([0, 3, 3, 6, 6, 6], 3), ([], None)]
)
def test_aggregate_step_support_and_fallbacks(delays, expected):
    runs = {str(i): _step_run(lag) for i, lag in enumerate(delays)}
    for run in runs.values():
        del run.arrays["tau_J_d"]
    runs["failed"] = _step_run(25)
    result = aggregate_step_latencies(runs)
    assert result["recommended_delay_steps"] == expected
    assert result["valid_delays"] == sorted(delays)
    if delays:
        assert result["per_run"]["0"]["tau_jd_onset_ticks"] is None
    else:
        assert result["valid_count"] == 0
        assert result["min_delay_steps"] is result["median_delay_steps"] is None
        assert result["p25_delay_steps"] is None


def test_aggregate_desired_onset_is_directional_and_cannot_cross_a_gap():
    run = _step_run(3, sign=-1)
    a = run.arrays
    a["tau_J_d"][101:110, 0] = 0.7
    a["dt"][110] += H
    a["t_abs"][110:] += H
    a["t_robot_ms"][110:] += 1
    row = aggregate_step_latencies({"step": run})["per_run"]["step"]
    assert row["valid"] and row["tau_jd_onset_ticks"] is None
    assert any("packet drop" in warning for warning in row["warnings"])
    assert any("100 Hz LPF" in warning for warning in row["warnings"])
    assert aggregate_step_latencies({"step": run}, allow_packet_drops=False)["valid_count"] == 0
    a["tau_J_d"][102:104, 0] = [0.46, 0.44]
    assert aggregate_step_latencies({"step": run})["per_run"]["step"]["tau_jd_onset_ticks"] == 3


@pytest.mark.parametrize("j", range(7))
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("lag", range(11))
def test_step_all_joints_and_directions(j, sign, lag):
    u, v = _step(j, sign, lag)
    times = _clocks(len(u))
    times["dt"][0] = 0
    result = estimate_step_latency_detailed(u, v, **times)
    assert isinstance(result, StepLatencyResult)
    assert (result.joint_index, result.delay_steps) == (j, lag)
    assert (result.edge_index, result.onset_index) == (100, 101 + lag)
    assert result.delay_s == pytest.approx(lag * H)
    assert result.step_sign == sign
    assert result.step_torque_nm == sign * 1.5
    assert result.baseline_median_rad_s == result.baseline_mad_rad_s == 0
    assert result.threshold_rad_s == 5e-4
    assert estimate_step_latency(u, v, noisy=False) == (lag, j)


@pytest.mark.parametrize("release", [1.5, 2.8])
@pytest.mark.parametrize("expected", [None, 3])
def test_step_first_edge_before_release(release, expected):
    u, v = _step()
    u[150:, 3] -= release
    v[153:, 3] = 0
    result = estimate_step_latency_detailed(u, v, expected_joint=expected)
    assert (result.edge_index, result.delay_steps, result.step_sign) == (100, 2, 1)


def test_step_ramp_and_expected_joint_threshold():
    u, v = _step()
    u[100:102, 3] = [0.2, 0.5]
    # Peak on J4 is above 40%, below 50% of the largest increment.
    u[160:, 0] = 2.1
    result = estimate_step_latency_detailed(u, v, expected_joint=3)
    assert (result.edge_index, result.onset_index) == (100, 103)
    with pytest.raises(ValueError):
        estimate_step_latency_detailed(u, v, expected_joint=2)


def test_step_noisy_onset_requires_three_consecutive_same_sign_samples():
    u, v = _step(lag=7)
    v[:101, 3] = np.tile([-0.0002, 0.0002], 51)[:101]
    v[101:108, 3] = [0.002, -0.002, 0.002, 0.002, -0.002, 0, 0]
    result = estimate_step_latency_detailed(u, v)
    assert result.onset_index == 108
    assert result.baseline_median_rad_s == pytest.approx(-0.0002)
    assert result.baseline_mad_rad_s == 0
    assert estimate_step_latency(u, v, noisy=False) == (0, 3)


def test_step_thresholds_and_single_tick_response():
    u, v = _step()
    v[:101, 3] = np.linspace(-0.001, 0.001, 101)
    v[101:103, 3] = 0.0015
    result = estimate_step_latency_detailed(u, v)
    assert result.threshold_rad_s == pytest.approx(3 * 1.4826 * 0.0005)
    assert result.onset_index == 103
    v[104:, 3] = 0
    with pytest.raises(ValueError, match="onset"):
        estimate_step_latency(u, v)
    clean = estimate_step_latency_detailed(u, v, noisy=False)
    assert clean.threshold_rad_s == pytest.approx(7 * v[:101, 3].std())
    assert clean.delay_steps == 2


@pytest.mark.parametrize("lag", [-1, 21])
def test_reject_noncausal_or_late_onset(lag):
    with pytest.raises(ValueError, match="delay"):
        estimate_step_latency(*_step(lag=lag))


def test_reject_bad_rest_or_excitation():
    with pytest.raises(ValueError, match="baseline"):
        estimate_step_latency(*_step(edge=19))
    u, v = _step()
    for torque, velocity in [
        (u * 0.01, v),
        (u, v * 0),
        (u, v + 0.004),
        (u[:, :-1], v),
        (u, v[:-1]),
        (u[:0], v[:0]),
    ]:
        with pytest.raises(ValueError):
            estimate_step_latency(torque, velocity)
    v[15, 3] = 0.01
    with pytest.raises(ValueError, match="baseline"):
        estimate_step_latency(u, v, noisy=False)
    assert estimate_step_latency(u, v) == (2, 3)


@pytest.mark.parametrize("offset", [-5, 0, 5])
@pytest.mark.parametrize("expected", [None, 3])
def test_reject_simultaneous_jumps(offset, expected):
    u, v = _step()
    u[100 + offset :, 1] = -0.8
    with pytest.raises(ValueError, match="multiple"):
        estimate_step_latency_detailed(u, v, expected_joint=expected)


def test_wrong_sign_is_explicitly_opt_in():
    u, v = _step()
    with pytest.raises(ValueError, match="sign"):
        estimate_step_latency(u, -v)
    result = estimate_step_latency_detailed(u, -v, check_sign=False)
    assert result.delay_steps == 2 and result.warnings


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
@pytest.mark.parametrize("key", ["tau_cmd", "dq", "dt", "t_abs", "t_robot_ms"])
def test_reject_nonfinite_anywhere(key, bad):
    u, v = _step()
    inputs = dict(tau_cmd=u, dq=v, **_clocks(len(u)))
    inputs[key] = inputs[key].astype(float)
    inputs[key].flat[-1] = bad
    with pytest.raises(ValueError, match="finite"):
        estimate_step_latency_detailed(**inputs)


@pytest.mark.parametrize("key", ["t_abs", "dt", "t_robot_ms"])
@pytest.mark.parametrize("ticks", [-1, 0, 2])
def test_step_rejects_any_clock_break(key, ticks):
    u, v = _step()
    times = _clocks(len(u))
    if key == "dt":
        times[key][170] = ticks * H
    else:
        times[key][170:] += (ticks - 1) * (1 if key == "t_robot_ms" else H)
    with pytest.raises(ValueError, match="discontinuity"):
        estimate_step_latency_detailed(u, v, **times)
    with pytest.raises(ValueError):
        estimate_step_latency_detailed(u, v, **{key: times[key]})


@pytest.mark.parametrize("first", [-1e-10, H / 2, H * 2])
def test_reject_bad_initial_dt(first):
    u, v = _step()
    times = _clocks(len(u))
    times["dt"][0] = first
    with pytest.raises(ValueError, match="dt"):
        estimate_step_latency_detailed(u, v, **times)


def test_clock_agreement_within_tolerance():
    u, v = _step()
    times = _clocks(len(u))
    times["dt"][42] -= 8e-8
    assert estimate_step_latency_detailed(u, v, **times).delay_steps == 2
    times["t_abs"][42:] += 8e-8
    with pytest.raises(ValueError, match="discontinuity"):
        estimate_step_latency_detailed(u, v, **times)


def test_summary_groups_polarities_and_keeps_failures():
    positive = estimate_step_latency_detailed(*_step())
    negative = estimate_step_latency_detailed(*_step(sign=-1, lag=3))
    other = estimate_step_latency_detailed(*_step(j=1, lag=1))
    summary = summarize_step_latency(
        [positive, positive, negative, None, ValueError(), other], failed_count=2
    )
    assert isinstance(summary, StepLatencySummary)
    assert summary.consensus_delay_steps == summary.mode_delay_steps == 2
    assert (summary.min_delay_steps, summary.max_delay_steps) == (1, 3)
    assert (summary.valid_count, summary.total_count, summary.failed_count) == (4, 8, 4)
    assert summary.failure_rate == 0.5
    assert summary.by_joint_and_sign[3, 1].valid_count == 2
    assert summary.by_joint_and_sign[3, -1].mode_delay_steps == 3
    assert summary.by_joint_and_sign[1, 1].mode_delay_steps == 1
    assert summarize_step_latency([positive, negative]).consensus_delay_steps is None
    failed = summarize_step_latency([None])
    assert failed.failure_rate == 1 and failed.consensus_delay_steps is None
    assert summarize_step_latency([]).valid_count == 0


class _CoupledArm:
    """Constant off-diagonal inertia and configuration-dependent diagonal entries."""

    def mass_matrix(self, q):
        return np.diag(0.6 + 0.2 * np.sin(q)) + 0.05

    def gravity(self, q):
        return 3 * np.cos(q)

    def kinetic_energy_grad_q(self, q, dq):
        return 0.1 * np.cos(q) * dq**2


def _dynamic_run(lag, custom_compensation=False):
    # Inverse dynamics gives an exact discrete trajectory including rotor and friction.
    n = 1200
    t = H * np.arange(n)[:, None]
    phase = np.arange(7) * 0.3
    v = 0.4 * np.sin(13 * t + phase) + 0.04 * np.cos(135 * t - phase)
    q = 0.4 + H * np.cumsum(v, axis=0)
    p = (0.6 + 0.2 * np.sin(q)) * v + 0.05 * v.sum(axis=1, keepdims=True)
    mean_v = (v[1:] + v[:-1]) / 2
    friction = 0.12 + 0.15 * np.sign(mean_v) + 0.3 * mean_v
    drive = np.diff(p + 0.04 * v, axis=0) / H + friction
    drive -= 0.1 * np.cos(q[:-1]) * v[:-1] ** 2
    if custom_compensation:
        drive += 3 * np.cos(q[:-1]) - np.sin(q[:-1]) + 2 * q[:-1]
    u = np.zeros_like(v)
    u[: n - 1 - lag] = drive[lag:]
    return dict(q=q, dq=v, tau_cmd=u, **_clocks(n))


@pytest.mark.parametrize("lag", LAGS)
@pytest.mark.parametrize("gap", [False, True])
def test_momentum_exact_on_common_samples(lag, gap):
    data = _dynamic_run(lag, custom_compensation=gap)
    options = {}
    if gap:
        data = {key: np.delete(val, np.s_[373:380], axis=0) for key, val in data.items()}
        data["dt"][373] = 8 * H
        # No legal interval can use the last command before the gap, even at L=0.
        data["tau_cmd"][372] = 1e6
        options = dict(g_cfg=np.sin, bias_torque=2 * data["q"])
    result = estimate_momentum_latency(
        SimpleNamespace(arrays=data) if gap else data, _CoupledArm(), **options
    )
    assert isinstance(result, MomentumLatencyResult)
    assert result.best_lag == lag
    assert result.is_ambiguous == (lag == 0)
    assert result.valid_joints == result.bidirectional_joints == list(range(7))
    assert result.per_joint_best_lag == dict.fromkeys(range(7), lag)
    assert result.scores_by_lag[lag] < 1e-10
    assert max(result.scores_by_lag.values()) < 10
    if lag == 0:
        assert any("boundary" in w for w in result.warnings)
    if gap:
        assert any("discontinuit" in w for w in result.warnings)

    # Independently derive usable positions using the original integer time labels.
    ms = data["t_robot_ms"]
    k = np.arange(10, len(ms) - 1)
    k = k[ms[k + 1] - ms[k - 10] == 11]
    v = data["dq"]
    eligible = (np.minimum(abs(v[k]), abs(v[k + 1])) > 0.02) & (v[k] * v[k + 1] > 0)
    np.testing.assert_array_equal(result.sample_counts_per_joint, eligible.sum(axis=0))
    assert list(result.scores_by_lag) == list(range(11))
    np.testing.assert_allclose(
        list(result.scores_by_lag.values()),
        np.sqrt(np.mean(list(result.per_joint_scores.values()), axis=0)),
    )


@pytest.mark.parametrize("key", ["t_abs", "t_robot_ms", "dt"])
def test_momentum_single_clock_break_is_enough(key):
    run = _dynamic_run(3)
    if key == "dt":
        run[key][420] = 0
    else:
        run[key][420:] = run[key][420:] - run[key][420]
    run["tau_cmd"][419] = 1e7
    result = estimate_momentum_latency(run, _CoupledArm())
    assert result.best_lag == 3
    assert max(result.scores_by_lag.values()) < 10


def test_momentum_boundary_flat_and_unobservable_cases():
    run = _dynamic_run(5)
    upper = estimate_momentum_latency(run, _CoupledArm(), max_lag=5)
    assert upper.best_lag == 5 and upper.is_ambiguous
    run["tau_cmd"][:] = 0
    flat = estimate_momentum_latency(run, _CoupledArm())
    assert flat.valid_joints and flat.is_ambiguous
    assert any("flat" in w.lower() for w in flat.warnings)
    run["dq"][:] = 0
    run["dq"][:, 0] = 0.1
    invalid = estimate_momentum_latency(run, _CoupledArm())
    assert invalid.is_ambiguous and invalid.best_lag is None
    assert invalid.valid_joints == invalid.bidirectional_joints == []
    assert invalid.per_joint_best_lag == dict.fromkeys(range(7), None)
    assert any("rank" in w for w in invalid.warnings)
    assert any("insufficient" in w for w in invalid.warnings)


def _damped_chirp(lag, noise, method="logarithmic", n=16000):
    joint = 4
    mass, damping = 0.4, 1.6
    u = np.zeros((n, 7))
    v = np.zeros_like(u)
    u[:, joint] = chirp(H * np.arange(n), 1, n * H, 30, method=method)
    for k in range(lag, n - 1):
        v[k + 1, joint] = v[k, joint] + H / mass * (u[k - lag, joint] - damping * v[k, joint])
    v[:, joint] += np.random.default_rng(103 + lag).normal(0, noise, n)
    return u, v, joint


@pytest.mark.parametrize("lag", LAGS)
@pytest.mark.parametrize("noise", [0, 0.0005])
@pytest.mark.parametrize("nperseg", [512, 2048])
def test_chirp_damped_discrete_dynamics(lag, noise, nperseg):
    result = estimate_chirp_frf_latency(*_damped_chirp(lag, noise), nperseg=nperseg)
    assert isinstance(result, ChirpLatencyResult)
    assert result.delay_steps == lag
    assert result.effective_delay_s == pytest.approx((lag + 0.5) * H, abs=0.2 * H)
    assert result.zoh_corrected_delay_s == pytest.approx(lag * H, abs=0.2 * H)
    # Ignoring damping biases the phase-only fit at low frequency.
    assert result.phase_slope_delay_s > result.effective_delay_s + H
    assert result.m_eff == pytest.approx(0.4, rel=0.15)
    assert result.b_eff == pytest.approx(1.6, rel=0.4 if nperseg == 512 else 0.06)
    assert 0 <= result.fit_rmse < 0.006
    freqs, mask = result.freqs_hz, result.fit_mask
    assert mask.shape == freqs.shape == result.coherence.shape == (nperseg // 2 + 1,)
    assert result.frf_complex.shape == result.unwrapped_phase_rad.shape == freqs.shape
    assert np.all((result.coherence >= 0) & (result.coherence <= 1))
    assert mask.sum() >= 8
    assert np.all((freqs[mask] >= 2) & (freqs[mask] <= 20) & (result.coherence[mask] >= 0.75))
    np.testing.assert_allclose(
        result.unwrapped_phase_rad[mask], np.unwrap(np.angle(1j * result.frf_complex[mask]))
    )


@pytest.mark.parametrize("lag", LAGS)
def test_fast_linear_chirp_preserves_initial_low_frequency_response(lag):
    signals = _damped_chirp(lag, 0.0005, method="linear", n=8000)
    result = estimate_chirp_frf_latency(*signals, nperseg=2048)
    assert result.delay_steps == lag
    assert result.b_eff == pytest.approx(1.6, rel=0.1)


def test_chirp_rejects_invalid_signal_or_band():
    u, v, j = _damped_chirp(2, 0)
    with pytest.raises(ValueError, match="varying"):
        estimate_chirp_frf_latency(u, v, 0)
    with pytest.raises(ValueError, match="bins"):
        estimate_chirp_frf_latency(u, v, j, f_min_hz=18)
    with pytest.raises(ValueError, match="joint"):
        estimate_chirp_frf_latency(u, v, 7)
    with pytest.raises(ValueError, match="coherence"):
        estimate_chirp_frf_latency(u, v, j, coherence_min=1.1)


def test_consistent_packet_drops_allowed_while_corrupt_clocks_rejected():
    # 1. Step latency with consistent 2 ms packet drop well before the edge
    u, v = _step(lag=2)
    times = _clocks(len(u))
    drop_idx = 40
    times["t_abs"][drop_idx:] += 2 * H
    times["dt"][drop_idx] = 3 * H
    times["t_robot_ms"][drop_idx:] += 2
    with pytest.raises(ValueError, match="Clock discontinuity"):
        estimate_step_latency_detailed(u, v, **times, allow_packet_drops=False)
    res = estimate_step_latency_detailed(u, v, **times, allow_packet_drops=True)
    assert res.delay_steps == 2
    assert any("consistent packet drop" in w for w in res.warnings)

    # Disagreement between clocks is STILL rejected even with allow_packet_drops=True
    bad_times = {k: arr.copy() for k, arr in times.items()}
    bad_times["dt"][drop_idx] = 2 * H  # disagrees with +3 ms in t_abs & t_robot_ms
    with pytest.raises(ValueError, match="Clock discontinuity"):
        estimate_step_latency_detailed(u, v, **bad_times, allow_packet_drops=True)

    # 2. Chirp FRF with consistent packet drops pools Welch segments across contiguous blocks
    uc, vc, jc = _damped_chirp(2, 0.0005, n=6000)
    ctimes = _clocks(len(uc))
    for d in (1500, 3500):
        ctimes["t_abs"][d:] += H
        ctimes["dt"][d] = 2 * H
        ctimes["t_robot_ms"][d:] += 1
    with pytest.raises(ValueError, match="Clock discontinuity"):
        estimate_chirp_frf_latency(
            uc, vc, jc,
            t_abs=ctimes["t_abs"], dt_array=ctimes["dt"], t_robot_ms=ctimes["t_robot_ms"],
            nperseg=512, allow_packet_drops=False,
        )
    cres = estimate_chirp_frf_latency(
        uc, vc, jc,
        t_abs=ctimes["t_abs"], dt_array=ctimes["dt"], t_robot_ms=ctimes["t_robot_ms"],
        nperseg=512, allow_packet_drops=True,
    )
    assert cres.delay_steps == 2
    assert any("Pooled" in w for w in cres.warnings)

    # Backwards clock jump is STILL rejected even with allow_packet_drops=True
    ctimes["t_robot_ms"][2000] = ctimes["t_robot_ms"][1999] - 1
    with pytest.raises(ValueError, match="Clock discontinuity"):
        estimate_chirp_frf_latency(
            uc, vc, jc,
            t_abs=ctimes["t_abs"], dt_array=ctimes["dt"], t_robot_ms=ctimes["t_robot_ms"],
            nperseg=512, allow_packet_drops=True,
        )
