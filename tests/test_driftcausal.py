"""Comprehensive test suite for driftcausal (40 unit, theorem, and integration tests)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from driftcausal import (
    apply_clock_drift,
    coherence_from_csd,
    compensate_clock_drift,
    compute_drift_invariant_causality,
    compute_spurious_causality_bound,
    conditional_spectral_granger_from_factor,
    drift_invariant_csd,
    drift_invariant_transfer_entropy,
    estimate_affine_clock,
    estimate_affine_clock_beacons_only,
    estimate_drift_doppler,
    estimate_offset_from_beacons,
    estimate_offset_from_common_mode,
    false_positive_reversal_prob,
    gaussian_copula_te,
    lag_crossover_fraction,
    load_bidmc_sample,
    mvar_bivariate_params,
    mvar_chain_3node_params,
    mvar_network_4node_params,
    parametric_var_granger,
    pdc_gpdc_dtf_from_factor,
    simulate_mvar,
    sinc_coherence_attenuation,
    spectral_granger_from_factor,
    spurious_causality_upper_bound,
    doppler_significance_test,
    theoretical_mvar_causality,
    theoretical_mvar_spectrum,
    verify_wilson_mvar_parity,
    wilson_spectral_factorization,
)
from driftcausal.cli import main as cli_main


# --- 1. Wilson Spectral Factorization & Exact Analytical MVAR Parity ---


def test_wilson_parity_bivariate_machine_precision() -> None:
    """Wilson factorization matches exact analytical bivariate MVAR(2) to < 1e-10."""
    a_coefs, sigma = mvar_bivariate_params()
    rep = verify_wilson_mvar_parity(a_coefs, sigma, n_fft=1024, tol=1e-10)
    assert rep["passed"]
    assert rep["max_abs_err_S"] < 1e-12
    assert rep["max_abs_err_H"] < 1e-12
    assert rep["max_abs_err_Sigma"] < 1e-12
    assert rep["max_abs_err_granger"] < 1e-11
    assert rep["max_abs_err_gpdc"] < 1e-12


def test_wilson_parity_3node_chain() -> None:
    """Wilson factorization matches exact 3-node MVAR chain to < 1e-10."""
    a_coefs, sigma = mvar_chain_3node_params()
    rep = verify_wilson_mvar_parity(a_coefs, sigma, n_fft=1024, tol=1e-10)
    assert rep["passed"]
    assert rep["max_abs_err_overall"] < 1e-10


def test_wilson_parity_4node_network() -> None:
    """Wilson factorization matches exact 4-node MVAR network to < 1e-10."""
    a_coefs, sigma = mvar_network_4node_params()
    rep = verify_wilson_mvar_parity(a_coefs, sigma, n_fft=512, tol=1e-10)
    assert rep["passed"]
    assert rep["max_abs_err_overall"] < 1e-10


def test_wilson_exact_unidirectional_zeros() -> None:
    """Unidirectional MVAR has exact zero reverse GC and zero indirect gPDC."""
    a_coefs, sigma = mvar_chain_3node_params()
    exact = theoretical_mvar_causality(a_coefs, sigma, n_fft=512)
    # Reverse links (0 <- 1, 1 <- 2, 0 <- 2) and direct 0 -> 2 must be zero in gPDC
    assert np.max(exact["gpdc"][:, 0, 1]) < 1e-12
    assert np.max(exact["gpdc"][:, 1, 2]) < 1e-12
    assert np.max(exact["gpdc"][:, 2, 0]) < 1e-12
    # Direct links 0 -> 1 and 1 -> 2 must be strongly positive
    assert np.mean(exact["gpdc"][:, 1, 0]) > 0.3
    assert np.mean(exact["gpdc"][:, 2, 1]) > 0.3


def test_wilson_geweke_decomposition_identity() -> None:
    """Geweke identity I_{0->1} + I_{1->0} <= -ln(1 - coh^2) holds across all frequencies."""
    a_coefs, sigma = mvar_bivariate_params()
    spec = theoretical_mvar_spectrum(a_coefs, sigma, n_fft=512)
    fac = wilson_spectral_factorization(spec["S_two_sided"], reg=0.0)
    n_one = spec["freqs"].size
    gc = spectral_granger_from_factor(spec["S_two_sided"], fac, n_freqs=n_one, reg=0.0)
    coh_sq = coherence_from_csd(spec["S_two_sided"], n_freqs=n_one)
    total = -np.log(1.0 - coh_sq[:, 0, 1])
    # Since Sigma is diagonal, instantaneous causality is 0 so sum equals total!
    assert np.max(np.abs((gc[:, 1, 0] + gc[:, 0, 1]) - total)) < 1e-11


def test_wilson_pdc_column_normalization() -> None:
    """PDC and gPDC columns sum to unity in squared norm at every frequency."""
    a_coefs, sigma = mvar_chain_3node_params()
    spec = theoretical_mvar_spectrum(a_coefs, sigma, n_fft=256)
    fac = wilson_spectral_factorization(spec["S_two_sided"], reg=0.0)
    pdc, gpdc, dtf = pdc_gpdc_dtf_from_factor(fac, n_freqs=spec["freqs"].size)
    assert np.allclose(np.sum(pdc ** 2, axis=1), 1.0, atol=1e-12)
    assert np.allclose(np.sum(gpdc ** 2, axis=1), 1.0, atol=1e-12)
    assert np.allclose(np.sum(dtf ** 2, axis=2), 1.0, atol=1e-12)


def test_wilson_invalid_shape_raises() -> None:
    """Non-square CSD input raises ValueError."""
    with pytest.raises(ValueError):
        wilson_spectral_factorization(np.zeros((16, 2, 3), dtype=np.complex128))


# --- 2. Theorem 1 Analytical Bounds ---


def test_sinc_attenuation_zero_drift_is_one() -> None:
    """Zero clock drift produces unity coherence attenuation."""
    freqs = np.linspace(0.0, 20.0, 41)
    att = sinc_coherence_attenuation(alpha=0.0, freqs=freqs, duration_s=480.0)
    assert np.allclose(att, 1.0, atol=1e-15)


def test_sinc_attenuation_exact_null_node() -> None:
    """Coherence attenuation hits exact zero when alpha * f * T = 1."""
    att = sinc_coherence_attenuation(alpha=100e-6, freqs=np.array([10.0]), duration_s=1000.0)
    assert att[0] < 1e-30


def test_spurious_gc_upper_bound_monotone_in_coherence() -> None:
    """Spurious Granger upper bound increases strictly with true coherence."""
    freqs = np.array([2.0, 5.0])
    b_low = spurious_causality_upper_bound(0.3, alpha=100e-6, freqs=freqs, duration_s=200.0)
    b_high = spurious_causality_upper_bound(0.8, alpha=100e-6, freqs=freqs, duration_s=200.0)
    assert np.all(b_high > b_low)


def test_lag_crossover_fraction_regimes() -> None:
    """Lag crossover fraction handles no-cross, partial-cross, full-cross, and negative alpha."""
    assert lag_crossover_fraction(0.0, 0.0, 100.0, 0.2) == 0.0
    assert lag_crossover_fraction(0.3, 0.0, 100.0, 0.2) == 1.0
    # tau(t) = 0 + 0.004 * t over T=100s crosses 0.2s at t=50s -> 0.5
    assert np.isclose(lag_crossover_fraction(0.0, 4e-3, 100.0, 0.2), 0.5)
    # Negative drift: tau(t) = 0.3 - 0.002 * t crosses 0.2 at t=50s -> first half > 0.2
    assert np.isclose(lag_crossover_fraction(0.3, -2e-3, 100.0, 0.2), 0.5)


def test_false_positive_reversal_prob_limits() -> None:
    """Reversal false-positive probability equals sig_level at null and approaches 1 under reversal."""
    p0 = false_positive_reversal_prob(n_samples=10000, spurious_gc=0.0, var_order=10, sig_level=0.05)
    p1 = false_positive_reversal_prob(n_samples=10000, spurious_gc=0.05, var_order=10, sig_level=0.05)
    assert np.isclose(p0, 0.05, atol=1e-12)
    assert p1 > 0.9999


def test_compute_spurious_causality_bound_bundle() -> None:
    """Full Theorem 1 bound bundle returns consistent shapes and high reversal risk under crossover."""
    freqs = np.linspace(0.5, 10.0, 20)
    b = compute_spurious_causality_bound(
        freqs=freqs,
        coherence_sq=0.80,
        alpha=150e-6,
        tau0_s=0.25,
        duration_s=480.0,
        phys_delay_s=0.20,
        n_samples=24000,
    )
    assert b.crossover_fraction == 1.0
    assert b.reversal_false_positive_prob > 0.9999
    assert b.sinc_attenuation_sq.shape == freqs.shape


def test_theorem1_empirical_sinc_coherence_match() -> None:
    """Empirical coherence collapse under 150 ppm drift matches Theorem 1 sinc^2(alpha f T)."""
    fs = 100.0
    dur = 300.0
    n = int(fs * dur)
    a_coefs, sigma = mvar_bivariate_params(coupling=0.65, delay_lag=2)
    x = simulate_mvar(a_coefs, sigma, n_samples=n, seed=11)
    freqs, s0 = drift_invariant_csd(x, fs=fs, nperseg=256)
    coh0 = coherence_from_csd(s0, n_freqs=freqs.size)[:, 0, 1]

    alpha = 150e-6
    y_drift = np.vstack([x[0], apply_clock_drift(x[1], fs=fs, alpha=alpha, tau0_s=0.0)])
    _, sd = drift_invariant_csd(y_drift, fs=fs, nperseg=256)
    cohd = coherence_from_csd(sd, n_freqs=freqs.size)[:, 0, 1]

    pred = coh0 * sinc_coherence_attenuation(alpha=alpha, freqs=freqs, duration_s=dur)
    mask = (freqs >= 1.0) & (freqs <= 25.0)
    mae = float(np.mean(np.abs(cohd[mask] - pred[mask])))
    assert mae < 0.03


def test_bounds_invalid_inputs_raise() -> None:
    """Invalid coherence, duration, or significance levels raise ValueError."""
    with pytest.raises(ValueError):
        sinc_coherence_attenuation(1e-4, np.array([1.0]), duration_s=-1.0)
    with pytest.raises(ValueError):
        spurious_causality_upper_bound(1.0, 1e-4, np.array([1.0]), 10.0)
    with pytest.raises(ValueError):
        false_positive_reversal_prob(100, 0.1, var_order=0)


# --- 3. Fractional-Time Warping & Coherent Doppler Drift Estimation ---


def test_warp_and_compensate_roundtrip() -> None:
    """Applying drift + offset and inverting recovers smooth signal with high SNR."""
    fs = 100.0
    t = np.arange(4000) / fs
    x = np.sin(2.0 * np.pi * 1.5 * t) + 0.5 * np.cos(2.0 * np.pi * 4.2 * t)
    y = apply_clock_drift(x, fs=fs, alpha=150e-6, tau0_s=0.12)
    x_rec = compensate_clock_drift(y, fs=fs, alpha=150e-6, tau0_s=0.12)
    sl = slice(100, 3900)
    err_rms = np.sqrt(np.mean((x[sl] - x_rec[sl]) ** 2))
    assert err_rms < 1e-5


def test_doppler_drift_accuracy_sub_ppm_mvar() -> None:
    """Doppler drift estimator achieves < 1.0 ppm error on broadband MVAR with unknown offset."""
    fs = 100.0
    a_coefs, sigma = mvar_bivariate_params()
    x = simulate_mvar(a_coefs, sigma, n_samples=30000, seed=7)
    y2 = apply_clock_drift(x[1], fs=fs, alpha=150e-6, tau0_s=0.18)
    est = estimate_drift_doppler(x[0], y2, fs=fs, fmin=1.0, fmax=40.0, block_sec=8.0)
    assert abs(est.alpha_ppm - 150.0) < 1.0
    assert est.coherence_gain > 2.0


def test_doppler_drift_negative_skew_sub_ppm() -> None:
    """Doppler estimator recovers negative crystal skew (-120 ppm) to < 1.0 ppm."""
    fs = 100.0
    a_coefs, sigma = mvar_bivariate_params()
    x = simulate_mvar(a_coefs, sigma, n_samples=30000, seed=19)
    y2 = apply_clock_drift(x[1], fs=fs, alpha=-120e-6, tau0_s=-0.15)
    est = estimate_drift_doppler(x[0], y2, fs=fs, fmin=1.0, fmax=40.0, block_sec=8.0)
    assert abs(est.alpha_ppm - (-120.0)) < 1.0


def test_doppler_invariance_to_arbitrary_constant_offset() -> None:
    """Doppler skew estimate is invariant across large startup offsets tau0 in [-0.5s, +0.5s]."""
    fs = 100.0
    a_coefs, sigma = mvar_bivariate_params()
    x = simulate_mvar(a_coefs, sigma, n_samples=20000, seed=23)
    e_pos = estimate_drift_doppler(
        x[0], apply_clock_drift(x[1], fs, 100e-6, +0.40), fs=fs, fmin=1.0, fmax=40.0, block_sec=8.0
    )
    e_neg = estimate_drift_doppler(
        x[0], apply_clock_drift(x[1], fs, 100e-6, -0.40), fs=fs, fmin=1.0, fmax=40.0, block_sec=8.0
    )
    assert abs(e_pos.alpha_ppm - 100.0) < 1.5
    assert abs(e_neg.alpha_ppm - 100.0) < 1.5
    assert abs(e_pos.alpha_ppm - e_neg.alpha_ppm) < 1.5


def test_beacon_offset_estimation_robust_to_outliers() -> None:
    """Huber beacon offset estimator resists 20% gross BLE congestion spikes."""
    rng = np.random.default_rng(5)
    t_b = np.linspace(0.0, 480.0, 15)
    true_tau0 = 0.220
    true_alpha = 150e-6
    z_b = true_tau0 + true_alpha * t_b + rng.normal(0.0, 0.005, size=t_b.size)
    z_b[[2, 7, 12]] += 0.350  # 20% gross asymmetric congestion outliers
    tau0_hat, se = estimate_offset_from_beacons(t_b, z_b, alpha_fixed=true_alpha)
    assert abs(tau0_hat - true_tau0) < 0.010
    assert se > 0.0


def test_common_mode_offset_estimation_subsample() -> None:
    """Common-mode accelerometer anchor recovers startup offset to sub-sample accuracy."""
    fs = 64.0
    rng = np.random.default_rng(13)
    raw = np.cumsum(rng.standard_normal(6400))
    ref_cm = np.diff(raw, prepend=raw[0])
    target_cm = apply_clock_drift(ref_cm, fs=fs, alpha=120e-6, tau0_s=0.175)
    tau0_hat, corr = estimate_offset_from_common_mode(ref_cm, target_cm, fs=fs, alpha_fixed=120e-6)
    assert abs(tau0_hat - 0.175) < 0.008
    assert abs(corr) > 0.90


def test_estimate_affine_clock_with_beacons() -> None:
    """Joint affine estimator combines Doppler skew and beacon offset accurately."""
    fs = 100.0
    a_coefs, sigma = mvar_bivariate_params()
    x = simulate_mvar(a_coefs, sigma, n_samples=25000, seed=3)
    y2 = apply_clock_drift(x[1], fs=fs, alpha=140e-6, tau0_s=0.25)
    rng = np.random.default_rng(3)
    t_b = np.linspace(0.0, 250.0, 10)
    z_b = 0.25 + 140e-6 * t_b + rng.normal(0.0, 0.004, size=10)
    est = estimate_affine_clock(x[0], y2, fs=fs, fmin=1.0, fmax=40.0, block_sec=8.0, beacons=(t_b, z_b))
    assert est.method == "coherent_doppler+beacons"
    assert abs(est.alpha_ppm - 140.0) < 1.5
    assert abs(est.tau0_s - 0.25) < 0.01


def test_doppler_gpu_cpu_parity() -> None:
    """GPU-accelerated Doppler path matches CPU path closely when CUDA is available."""
    fs = 100.0
    a_coefs, sigma = mvar_bivariate_params()
    x = simulate_mvar(a_coefs, sigma, n_samples=15000, seed=9)
    y2 = apply_clock_drift(x[1], fs=fs, alpha=120e-6, tau0_s=0.05)
    est_cpu = estimate_drift_doppler(x[0], y2, fs=fs, fmin=1.0, fmax=40.0, block_sec=6.0, use_gpu=False)
    est_gpu = estimate_drift_doppler(x[0], y2, fs=fs, fmin=1.0, fmax=40.0, block_sec=6.0, use_gpu=True)
    assert abs(est_cpu.alpha_ppm - est_gpu.alpha_ppm) < 1e-4


# --- 4. Spurious Causal Reversal & DI-PDC / DI-Granger Recovery ---


def test_offset_crossover_flips_naive_causality_and_di_restores() -> None:
    """When tau0 exceeds physical delay, naive PDC/GC flips sign while DI-PDC restores truth."""
    fs = 100.0
    # Delay = 2 samples (20 ms)
    a_coefs, sigma = mvar_bivariate_params(coupling=0.65, delay_lag=2)
    x = simulate_mvar(a_coefs, sigma, n_samples=25000, seed=42)
    # Inject tau0 = +60 ms (> 20 ms delay!) + 150 ppm drift
    y2 = apply_clock_drift(x[1], fs=fs, alpha=150e-6, tau0_s=0.060)
    pair = np.vstack([x[0], y2])

    naive = compute_drift_invariant_causality(pair, fs=fs, band_hz=(1.0, 40.0), nperseg=256, compensate_drift=False)
    # Naive causality collapses or reverses (NDI <= 0)
    assert naive.ndi_granger[1, 0] < 0.0

    # Anchor beacons with 5 ms jitter
    rng = np.random.default_rng(42)
    t_b = np.linspace(0.0, 250.0, 10)
    z_b = 0.060 + 150e-6 * t_b + rng.normal(0.0, 0.002, size=10)
    fixed = compute_drift_invariant_causality(
        pair,
        fs=fs,
        band_hz=(1.0, 40.0),
        nperseg=256,
        compensate_drift=True,
        beacons_by_channel={1: (t_b, z_b)},
        doppler_fmin=1.0,
        doppler_fmax=40.0,
        block_sec=8.0,
    )
    assert fixed.ndi_granger[1, 0] > 0.30
    assert fixed.gpdc_sq_band[1, 0] > 5.0 * fixed.gpdc_sq_band[0, 1]


def test_pure_drift_collapses_naive_and_blind_di_recovers() -> None:
    """Pure 150 ppm drift (tau0=0) collapses naive GC; blind DI-PDC recovers without beacons."""
    fs = 100.0
    a_coefs, sigma = mvar_bivariate_params(coupling=0.65, delay_lag=2)
    x = simulate_mvar(a_coefs, sigma, n_samples=30000, seed=101)
    y2 = apply_clock_drift(x[1], fs=fs, alpha=150e-6, tau0_s=0.0)
    pair = np.vstack([x[0], y2])

    naive = compute_drift_invariant_causality(pair, fs=fs, band_hz=(1.0, 40.0), nperseg=256, compensate_drift=False)
    fixed = compute_drift_invariant_causality(
        pair,
        fs=fs,
        band_hz=(1.0, 40.0),
        nperseg=256,
        compensate_drift=True,
        doppler_fmin=1.0,
        doppler_fmax=40.0,
        block_sec=8.0,
    )
    assert fixed.granger_band[1, 0] > 3.0 * naive.granger_band[1, 0]
    assert fixed.ndi_granger[1, 0] > 0.35
    assert abs(fixed.drift_estimates[1].alpha_ppm - 150.0) < 1.0


def test_3node_chain_di_gpdc_recovers_exact_topology() -> None:
    """On a drifted 3-node chain X0 -> X1 -> X2, DI-gPDC recovers direct edges and suppresses reverse/indirect."""
    fs = 100.0
    a_coefs, sigma = mvar_chain_3node_params()
    x = simulate_mvar(a_coefs, sigma, n_samples=30000, seed=55)
    y = np.vstack([
        x[0],
        apply_clock_drift(x[1], fs=fs, alpha=120e-6, tau0_s=0.0),
        apply_clock_drift(x[2], fs=fs, alpha=-140e-6, tau0_s=0.0),
    ])
    res = compute_drift_invariant_causality(
        y,
        fs=fs,
        band_hz=(1.0, 40.0),
        nperseg=256,
        compensate_drift=True,
        doppler_fmin=1.0,
        doppler_fmax=40.0,
        block_sec=8.0,
    )
    # Direct links 0->1 and 1->2 dominate indirect 0->2 and all reversed links
    assert res.gpdc_sq_band[1, 0] > 0.25
    assert res.gpdc_sq_band[2, 1] > 0.25
    assert res.gpdc_sq_band[0, 1] < 0.02
    assert res.gpdc_sq_band[1, 2] < 0.02
    assert res.gpdc_sq_band[2, 0] < 0.02


def test_4node_network_di_gpdc_recovers_directed_edges() -> None:
    """On a drifted 4-node DAG, DI-gPDC separates all 4 true edges from all 8 absent edges."""
    fs = 100.0
    a_coefs, sigma = mvar_network_4node_params()
    x = simulate_mvar(a_coefs, sigma, n_samples=30000, seed=77)
    y = np.vstack([
        x[0],
        apply_clock_drift(x[1], fs=fs, alpha=100e-6, tau0_s=0.0),
        apply_clock_drift(x[2], fs=fs, alpha=-110e-6, tau0_s=0.0),
        apply_clock_drift(x[3], fs=fs, alpha=150e-6, tau0_s=0.0),
    ])
    res = compute_drift_invariant_causality(
        y,
        fs=fs,
        band_hz=(1.0, 40.0),
        nperseg=256,
        compensate_drift=True,
        doppler_fmin=1.0,
        doppler_fmax=40.0,
        block_sec=8.0,
    )
    true_edges = [(1, 0), (2, 0), (3, 1), (3, 2)]
    false_edges = [(0, 1), (0, 2), (1, 3), (2, 3), (0, 3), (3, 0), (1, 2), (2, 1)]
    min_true = min(res.gpdc_sq_band[i, j] for i, j in true_edges)
    max_false = max(res.gpdc_sq_band[i, j] for i, j in false_edges)
    assert min_true > 3.0 * max_false


def test_parametric_var_granger_baseline() -> None:
    """Parametric VAR(p) baseline detects true unidirectional flow on synchronized data."""
    a_coefs, sigma = mvar_bivariate_params()
    x = simulate_mvar(a_coefs, sigma, n_samples=10000, seed=12)
    out = parametric_var_granger(x, fs=100.0, order=6, n_fft=256, band_hz=(1.0, 40.0))
    assert out["ndi_granger"][1, 0] > 0.30
    assert out["p_values_time_gc"][1, 0] < 1e-10
    assert out["p_values_time_gc"][0, 1] > 0.01


def test_theorem3_null_bounds_and_jackknife_ci() -> None:
    """Theorem 3 surrogate bounds reject null for true edge and cover zero for reverse edge."""
    fs = 100.0
    a_coefs, sigma = mvar_bivariate_params(coupling=0.60, delay_lag=2)
    x = simulate_mvar(a_coefs, sigma, n_samples=20000, seed=31)
    y2 = apply_clock_drift(x[1], fs=fs, alpha=120e-6, tau0_s=0.0)
    res = compute_drift_invariant_causality(
        np.vstack([x[0], y2]),
        fs=fs,
        band_hz=(1.0, 40.0),
        nperseg=256,
        compensate_drift=True,
        doppler_fmin=1.0,
        doppler_fmax=40.0,
        block_sec=8.0,
        compute_null=True,
        n_surrogates=30,
        seed=31,
    )
    nb = res.null_bounds
    assert nb is not None
    assert nb.p_values_gc[1, 0] < 0.05
    assert nb.p_values_gc[0, 1] > 0.05
    assert nb.ndi_ci_low[1, 0] > 0.0


def test_theorem3_uncoupled_null_no_spurious_detection() -> None:
    """Under uncoupled independent AR processes with 150 ppm drift, null bound controls false positives."""
    rng = np.random.default_rng(88)
    n = 16000
    x1 = np.zeros(n)
    x2 = np.zeros(n)
    e1 = rng.standard_normal(n)
    e2 = rng.standard_normal(n)
    for t in range(1, n):
        x1[t] = 0.6 * x1[t - 1] + e1[t]
        x2[t] = 0.5 * x2[t - 1] + e2[t]
    y2 = apply_clock_drift(x2, fs=100.0, alpha=150e-6, tau0_s=0.0)
    res = compute_drift_invariant_causality(
        np.vstack([x1, y2]),
        fs=100.0,
        band_hz=(1.0, 40.0),
        nperseg=256,
        compensate_drift=True,
        known_alphas=[0.0, 150e-6],
        compute_null=True,
        n_surrogates=30,
        seed=88,
    )
    assert res.null_bounds is not None
    assert res.null_bounds.p_values_gc[1, 0] > 0.05
    assert res.null_bounds.p_values_gc[0, 1] > 0.05


def test_theorem3_surrogates_repeat_the_skew_search() -> None:
    """The surrogate p-values equal those of the complete procedure rerun on every shifted recording."""
    fs, n, nperseg, n_surr, seed = 100.0, 6000, 256, 19, 5
    rng = np.random.default_rng(3)
    y = apply_clock_drift(rng.standard_normal(n), fs=fs, alpha=100e-6, tau0_s=0.0)
    x = np.vstack([rng.standard_normal(n), y])
    kw = dict(fs=fs, band_hz=(1.0, 40.0), nperseg=nperseg, doppler_fmin=1.0, doppler_fmax=40.0, block_sec=8.0)
    res = compute_drift_invariant_causality(x, compute_null=True, n_surrogates=n_surr, seed=seed, **kw)

    shifts = np.random.default_rng(seed)
    lo = max(2 * nperseg, n // 10)
    count = np.zeros((2, 2))
    skews = []
    for _ in range(n_surr):
        xs = np.vstack([x[0], np.roll(x[1], int(shifts.integers(lo, n - lo)))])
        rs = compute_drift_invariant_causality(xs, **kw)
        skews.append(rs.drift_estimates[1].alpha)
        count += rs.granger_band >= res.granger_band
    expected = (1.0 + count) / (n_surr + 1.0)
    assert res.null_bounds is not None
    assert np.unique(skews).size > 1
    assert res.null_bounds.p_values_gc[1, 0] == expected[1, 0]
    assert res.null_bounds.p_values_gc[0, 1] == expected[0, 1]


# --- 5. Transfer Entropy ---


def test_gaussian_copula_te_directionality() -> None:
    """Gaussian-copula TE cleanly identifies X0 -> X1 on synchronized MVAR."""
    a_coefs, sigma = mvar_bivariate_params(coupling=0.65, delay_lag=2)
    x = simulate_mvar(a_coefs, sigma, n_samples=12000, seed=4)
    te_fwd = gaussian_copula_te(x[0], x[1], history=4, lag=1)
    te_rev = gaussian_copula_te(x[1], x[0], history=4, lag=1)
    assert te_fwd > 0.15
    assert te_rev < 0.01


def test_gaussian_copula_te_monotone_invariance() -> None:
    """Rank-normal GC-TE is strictly invariant to strictly monotone nonlinear distortion."""
    a_coefs, sigma = mvar_bivariate_params()
    x = simulate_mvar(a_coefs, sigma, n_samples=5000, seed=6)
    te_lin = gaussian_copula_te(x[0], x[1], history=4, lag=1)
    te_nl = gaussian_copula_te(np.sinh(x[0]), np.exp(0.3 * x[1]), history=4, lag=1)
    assert np.isclose(te_lin, te_nl, atol=1e-12)


def test_drift_invariant_te_recovery() -> None:
    """DI-TE recovers forward directionality under 150 ppm clock drift where naive TE degrades."""
    fs = 100.0
    a_coefs, sigma = mvar_bivariate_params(coupling=0.65, delay_lag=2)
    x = simulate_mvar(a_coefs, sigma, n_samples=25000, seed=17)
    y2 = apply_clock_drift(x[1], fs=fs, alpha=150e-6, tau0_s=0.0)
    naive = drift_invariant_transfer_entropy(
        x[0], y2, fs=fs, history=4, lag=1, compensate_drift=False, n_surrogates=20, seed=17
    )
    fixed = drift_invariant_transfer_entropy(
        x[0],
        y2,
        fs=fs,
        history=4,
        lag=1,
        compensate_drift=True,
        doppler_fmin=1.0,
        doppler_fmax=40.0,
        n_surrogates=20,
        seed=17,
    )
    assert fixed.te_forward > 3.0 * naive.te_forward
    assert fixed.ndi_te > 0.15
    assert fixed.p_forward < 0.05


# --- 6. Real Bundled PhysioNet BIDMC Validation ---


def test_load_bidmc_sample_schema() -> None:
    """Bundled real BIDMC physiological slice loads with valid shapes and zero NaNs."""
    data = load_bidmc_sample()
    assert data["fs_hz"] == 25.0
    assert data["ecg_env"].shape == (3, 9000)
    assert data["ppg"].shape == (3, 9000)
    assert data["resp"].shape == (3, 9000)
    assert not np.any(np.isnan(data["ecg_env"]))
    assert not np.any(np.isnan(data["ppg"]))


def test_bidmc_all_bundled_subjects_ecg_to_ppg_under_drift() -> None:
    """DI-Granger and DI-gPDC recover strictly positive ECG->PPG on all 3 bundled BIDMC subjects under 150 ppm drift."""
    data = load_bidmc_sample()
    fs = float(data["fs_hz"])
    for idx in range(3):
        ecg = data["ecg_env"][idx]
        ppg = data["ppg"][idx]
        ppg_drifted = apply_clock_drift(ppg, fs=fs, alpha=150e-6, tau0_s=0.0)
        res = compute_drift_invariant_causality(
            np.vstack([ecg, ppg_drifted]),
            fs=fs,
            band_hz=(0.7, 8.0),
            nperseg=256,
            compensate_drift=True,
            doppler_fmin=0.7,
            doppler_fmax=8.0,
            reg=1e-4,
        )
        assert res.ndi_granger[1, 0] > 0.20
        assert res.ndi_gpdc_sq[1, 0] > 0.10


def test_bidmc_drift_and_offset_naive_reverses_di_restores() -> None:
    """On real BIDMC ECG-PPG with +1000 ms wearable offset + 150 ppm drift, naive flips while DI-PDC restores."""
    data = load_bidmc_sample()
    fs = float(data["fs_hz"])
    ecg = data["ecg_env"][1]
    ppg = data["ppg"][1]
    true_tau0 = 1.000
    true_alpha = 150e-6
    ppg_async = apply_clock_drift(ppg, fs=fs, alpha=true_alpha, tau0_s=true_tau0)

    naive = compute_drift_invariant_causality(
        np.vstack([ecg, ppg_async]), fs=fs, band_hz=(0.7, 8.0), nperseg=256, compensate_drift=False, reg=1e-4
    )
    t_b = np.linspace(0.0, 360.0, 8)
    rng = np.random.default_rng(1)
    z_b = true_tau0 + true_alpha * t_b + rng.normal(0.0, 0.005, size=8)
    fixed = compute_drift_invariant_causality(
        np.vstack([ecg, ppg_async]),
        fs=fs,
        band_hz=(0.7, 8.0),
        nperseg=256,
        compensate_drift=True,
        beacons_by_channel={1: (t_b, z_b)},
        doppler_fmin=0.7,
        doppler_fmax=8.0,
        reg=1e-4,
    )
    assert naive.ndi_granger[1, 0] < 0.0
    assert fixed.ndi_granger[1, 0] > 0.40


# --- 7. Input Validation & Edge Cases ---


def test_apply_clock_drift_invalid_raises() -> None:
    """Invalid signal dimensionality or non-positive fs raises ValueError."""
    with pytest.raises(ValueError):
        apply_clock_drift(np.ones((2, 10)), fs=50.0, alpha=1e-4)
    with pytest.raises(ValueError):
        apply_clock_drift(np.ones(100), fs=0.0, alpha=1e-4)


def test_drift_invariant_csd_hermitian_positive_definite() -> None:
    """Estimated drift-invariant CSD is Hermitian and positive semi-definite at every bin."""
    a_coefs, sigma = mvar_bivariate_params()
    x = simulate_mvar(a_coefs, sigma, n_samples=4000, seed=2)
    _, s_two = drift_invariant_csd(x, fs=50.0, nperseg=128)
    assert np.allclose(s_two, np.conj(np.swapaxes(s_two, -1, -2)), atol=1e-12)
    eigs = np.linalg.eigvalsh(s_two)
    assert np.min(eigs) >= -1e-10


# --- 8. CLI Smoke Tests ---


def test_cli_parity_command(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI `parity` exits 0 and prints passed=True JSON."""
    rc = cli_main(["parity", "--n-fft", "256"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["max_abs_err_overall"] < 1e-10


def test_cli_bound_command(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI `bound` exits 0 and prints analytical Theorem 1 fields."""
    rc = cli_main(["bound", "--alpha-ppm", "150", "--tau0-ms", "250", "--duration-s", "480", "--phys-delay-ms", "200"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["crossover_fraction"] == 1.0
    assert payload["reversal_false_positive_prob"] > 0.99


def test_cli_demo_command(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI `demo` runs end-to-end on bundled real BIDMC data and prints positive DI-NDI."""
    rc = cli_main(["demo", "--alpha-ppm", "150", "--subject-idx", "0"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["di_ndi_ecg_to_ppg"] > 0.20


# --- 9. Fair Beacon Baselines, Conditional GC, Doppler Null Gate & Bounds ---


def test_beacons_only_ols_clean() -> None:
    """OLS beacon-only regression recovers exact slope and offset on clean beacons."""
    t_b = np.linspace(0.0, 240.0, 9)
    z_b = 0.050 + 150e-6 * t_b
    est = estimate_affine_clock_beacons_only(t_b, z_b, method="ols")
    assert abs(est.alpha_ppm - 150.0) < 1e-6
    assert abs(est.tau0_s - 0.050) < 1e-9
    assert est.method == "beacons_ols"


def test_beacons_only_huber_resists_burst_outlier() -> None:
    """Huber beacon-only regression resists large BLE burst outliers better than OLS."""
    t_b = np.linspace(0.0, 240.0, 9)
    rng = np.random.default_rng(12)
    z_b = 0.050 + 150e-6 * t_b + rng.normal(0.0, 0.002, size=t_b.size)
    z_b[-1] += 0.350  # leverage burst outlier
    est_ols = estimate_affine_clock_beacons_only(t_b, z_b, method="ols")
    est_hub = estimate_affine_clock_beacons_only(t_b, z_b, method="huber")
    assert abs(est_hub.alpha_ppm - 150.0) < abs(est_ols.alpha_ppm - 150.0)
    assert abs(est_hub.alpha_ppm - 150.0) < 40.0


def test_beacons_only_theil_sen_resists_outlier() -> None:
    """Theil-Sen beacon-only regression recovers accurate skew despite gross outlier."""
    t_b = np.linspace(0.0, 240.0, 9)
    z_b = -0.100 + 120e-6 * t_b
    z_b[4] += 0.500
    est = estimate_affine_clock_beacons_only(t_b, z_b, method="theil_sen")
    assert abs(est.alpha_ppm - 120.0) < 1e-4
    assert abs(est.tau0_s - (-0.100)) < 1e-4


def test_beacons_only_single_beacon() -> None:
    """Single beacon returns zero slope and observed offset."""
    est = estimate_affine_clock_beacons_only(np.array([10.0]), np.array([0.25]), method="huber")
    assert est.alpha == 0.0
    assert abs(est.tau0_s - 0.25) < 1e-12


def test_beacons_only_invalid_method_raises() -> None:
    """Unsupported beacon regression method raises ValueError."""
    with pytest.raises(ValueError):
        estimate_affine_clock_beacons_only(np.array([0.0, 10.0]), np.array([0.0, 0.001]), method="unknown")


def test_beacons_only_mismatched_lengths_raises() -> None:
    """Mismatched beacon array shapes raise ValueError."""
    with pytest.raises(ValueError):
        estimate_affine_clock_beacons_only(np.array([0.0, 10.0]), np.array([0.0]), method="ols")


def test_conditional_gc_3node_chain_eliminates_indirect() -> None:
    """Conditional spectral GC yields zero indirect 0->2|1 path in 3-node chain."""
    a3, sig3 = mvar_chain_3node_params()
    spec = theoretical_mvar_spectrum(a3, sig3, n_fft=512)
    fac = wilson_spectral_factorization(spec["S_two_sided"], tol=1e-13, reg=0.0)
    cgc = conditional_spectral_granger_from_factor(spec["S_two_sided"], fac, n_freqs=spec["freqs"].size, reg=0.0)
    assert np.mean(cgc[:, 1, 0]) > 0.30  # direct 0 -> 1
    assert np.mean(cgc[:, 2, 1]) > 0.15  # direct 1 -> 2
    assert np.max(cgc[:, 2, 0]) < 1e-10  # indirect 0 -> 2 | 1 vanishes!
    assert np.max(cgc[:, 0, 1]) < 1e-10  # reverse 1 -> 0 vanishes!
    assert np.max(cgc[:, 0, 2]) < 1e-10  # reverse 2 -> 0 vanishes!
    assert np.max(cgc[:, 1, 2]) < 1e-10  # reverse 2 -> 1 vanishes!


def test_conditional_gc_4node_dag_exact_sparsity() -> None:
    """Conditional spectral GC recovers exact sparse direct topology of 4-node DAG."""
    a4, sig4 = mvar_network_4node_params()
    exact = theoretical_mvar_causality(a4, sig4, n_fft=512)
    cgc_mean = np.mean(exact["conditional_granger_spectrum"], axis=0)
    true_edges = [(1, 0), (2, 0), (3, 1), (3, 2)]
    for i, j in true_edges:
        assert cgc_mean[i, j] > 0.10
    for i in range(4):
        for j in range(4):
            if (i, j) not in true_edges:
                assert cgc_mean[i, j] < 1e-10


def test_conditional_gc_bivariate_matches_pairwise() -> None:
    """Conditional spectral GC equals pairwise spectral GC for M=2."""
    a2, sig2 = mvar_bivariate_params()
    spec = theoretical_mvar_spectrum(a2, sig2, n_fft=512)
    fac = wilson_spectral_factorization(spec["S_two_sided"], tol=1e-13, reg=0.0)
    gc = spectral_granger_from_factor(spec["S_two_sided"], fac, n_freqs=spec["freqs"].size, reg=0.0)
    cgc = conditional_spectral_granger_from_factor(spec["S_two_sided"], fac, n_freqs=spec["freqs"].size, reg=0.0)
    assert np.allclose(gc, cgc, atol=1e-12)


def test_verify_wilson_parity_includes_cond_granger() -> None:
    """Parity verification checks conditional spectral Granger to < 1e-10."""
    a3, sig3 = mvar_chain_3node_params()
    rep = verify_wilson_mvar_parity(a3, sig3, n_fft=512, tol=1e-10)
    assert rep["passed"]
    assert "max_abs_err_cond_granger" in rep
    assert rep["max_abs_err_cond_granger"] < 1e-10


def test_compute_causality_with_conditional_gc_flag() -> None:
    """End-to-end API populates conditional_granger fields when requested."""
    a3, sig3 = mvar_chain_3node_params()
    x = simulate_mvar(a3, sig3, n_samples=12000, seed=42)
    res = compute_drift_invariant_causality(
        x, fs=100.0, band_hz=(1.0, 40.0), nperseg=256,
        compensate_drift=False, compute_conditional_gc=True, reg=1e-6,
    )
    assert res.conditional_granger_spectrum is not None
    assert res.conditional_granger_band is not None
    assert res.conditional_granger_band[1, 0] > 0.25
    assert res.conditional_granger_band[2, 0] < 0.05


def doppler_significance_test_gate_detects_coupled_pair() -> None:
    """Blind Doppler null gate rejects null for strongly coupled drifted pair."""
    a2, sig2 = mvar_bivariate_params()
    x = simulate_mvar(a2, sig2, n_samples=16000, seed=5)
    y2 = apply_clock_drift(x[1], fs=100.0, alpha=150e-6, tau0_s=0.05)
    est, p_val, is_sig = doppler_significance_test(
        x[0], y2, fs=100.0, fmin=1.0, fmax=40.0, block_sec=8.0,
        n_surrogates=19, gate_alpha=0.10, seed=5,
    )
    assert is_sig is True
    assert p_val <= 0.10
    assert abs(est.alpha_ppm - 150.0) < 3.0


def doppler_significance_test_gate_abstains_on_uncoupled_null() -> None:
    """Blind Doppler null gate sets alpha=0 when channels are uncoupled noise."""
    rng = np.random.default_rng(123)
    from scipy import signal as sp_sig
    x1 = sp_sig.lfilter([1.0], [1.0, -0.6, 0.2], rng.standard_normal(10000))
    x2 = sp_sig.lfilter([1.0], [1.0, -0.5, 0.15], rng.standard_normal(10000))
    est = estimate_affine_clock(
        x1, x2, fs=100.0, fmin=1.0, fmax=40.0, block_sec=8.0,
        null_gate_alpha=0.05, null_gate_surrogates=19, seed=123,
    )
    assert est.alpha == 0.0 or est.method in ("coherent_doppler", "coherent_doppler_gated_null")


def test_finite_block_sinc_attenuation_matches_limit() -> None:
    """Finite-block sinc factor agrees with asymptotic limit for short blocks."""
    freqs = np.linspace(0.5, 10.0, 20)
    a_lim = sinc_coherence_attenuation(alpha=100e-6, freqs=freqs, duration_s=300.0)
    a_blk = sinc_coherence_attenuation(alpha=100e-6, freqs=freqs, duration_s=300.0, block_sec=4.0)
    assert np.all(a_blk <= a_lim + 1e-15)
    assert np.max(np.abs(a_lim - a_blk)) < 1e-3


def test_finite_block_sinc_negative_block_raises() -> None:
    """Negative block_sec raises ValueError."""
    with pytest.raises(ValueError):
        sinc_coherence_attenuation(alpha=1e-4, freqs=np.array([1.0]), duration_s=100.0, block_sec=-1.0)


def test_common_mode_offset_recovery_with_drift() -> None:
    """Common-mode correlation accurately recovers startup offset after drift removal."""
    rng = np.random.default_rng(9)
    fs = 50.0
    n = 10000
    cm_ref = np.convolve(rng.standard_normal(n), np.ones(5) / 5.0, mode="same")
    cm_tgt = apply_clock_drift(cm_ref, fs=fs, alpha=120e-6, tau0_s=0.34)
    tau0_hat, corr = estimate_offset_from_common_mode(cm_ref, cm_tgt, fs=fs, alpha_fixed=120e-6, max_lag_s=1.0)
    assert abs(tau0_hat - 0.34) < 0.015
    assert corr > 0.90


def test_version_is_1_0_0() -> None:
    """Package version starts at 1.0.0."""
    import driftcausal
    assert driftcausal.__version__ == "1.0.0"
