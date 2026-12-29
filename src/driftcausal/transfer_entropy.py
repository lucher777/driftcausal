"""Drift-invariant Gaussian-copula Transfer Entropy estimator."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy import stats

from .drift import compensate_clock_drift, estimate_affine_clock
from .types import DriftEstimate, TransferEntropyResult


def _rank_normal_transform(x: np.ndarray) -> np.ndarray:
    """Transform a 1D marginal array to standard normal via Blom rank scores."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    ranks = stats.rankdata(arr, method="average")
    u = (ranks - 0.375) / (n + 0.25)
    return stats.norm.ppf(np.clip(u, 1e-12, 1.0 - 1e-12))


def gaussian_copula_te(
    source: np.ndarray,
    target: np.ndarray,
    history: int = 6,
    lag: int = 1,
    stride: int = 1,
) -> float:
    """Compute Gaussian-copula Transfer Entropy ``TE(source -> target)`` in nats.

    Applies marginal rank-normal transformation (Ince et al., 2017) so that
    estimates are invariant to monotone nonlinearities while matching exact
    conditional Granger causality (``TE = 0.5 * GC``) for Gaussian processes
    (Barnett, Barrett & Seth, 2009).

    Args:
        source: Source 1D time series ``X``.
        target: Target 1D time series ``Y``.
        history: Number of embedded past samples per channel.
        lag: Minimum prediction lag in samples (``>= 1``).
        stride: Subsampling stride between embedding taps.

    Returns:
        Non-negative Transfer Entropy ``TE(source -> target)`` in nats.
    """
    x = _rank_normal_transform(source)
    y = _rank_normal_transform(target)
    n = min(x.size, y.size)
    max_back = lag + (history - 1) * stride
    if n <= max_back + 2 * history + 4:
        raise ValueError("Time series too short for requested history and lag.")
    x = x[:n]
    y = y[:n]

    y_fut = y[max_back:]
    n_eff = y_fut.size
    y_past = np.column_stack(
        [y[max_back - (k * stride + 1) : n - (k * stride + 1)] for k in range(history)]
    )
    x_past = np.column_stack(
        [x[max_back - (lag + k * stride) : n - (lag + k * stride)] for k in range(history)]
    )

    # Conditional variance of Y_t given Y_past vs given (Y_past, X_past)
    beta_r, _, _, _ = np.linalg.lstsq(y_past, y_fut, rcond=None)
    var_r = max(float(np.mean((y_fut - y_past @ beta_r) ** 2)), 1e-18)

    yx_past = np.hstack([y_past, x_past])
    beta_f, _, _, _ = np.linalg.lstsq(yx_past, y_fut, rcond=None)
    var_f = max(float(np.mean((y_fut - yx_past @ beta_f) ** 2)), 1e-18)

    return max(0.5 * float(np.log(var_r / var_f)), 0.0)


def drift_invariant_transfer_entropy(
    x_ref: np.ndarray,
    y_target: np.ndarray,
    fs: float,
    history: int = 6,
    lag: int = 1,
    stride: int = 1,
    compensate_drift: bool = True,
    known_alpha: Optional[float] = None,
    known_tau0_s: float = 0.0,
    beacons: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    common_mode_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    doppler_fmin: float = 0.5,
    doppler_fmax: Optional[float] = None,
    alpha_max: float = 300e-6,
    n_surrogates: int = 40,
    seed: int = 0,
) -> TransferEntropyResult:
    """Compute drift-invariant bidirectional Gaussian-copula Transfer Entropy.

    Estimates and removes affine clock drift between ``x_ref`` and
    ``y_target`` before computing ``TE(X -> Y)``, ``TE(Y -> X)``, Net
    Directional TE, and circular-shift surrogate p-values.

    Args:
        x_ref: Reference channel 1D signal.
        y_target: Asynchronous target channel 1D signal.
        fs: Sampling frequency in Hz.
        history: Embedding history length in taps.
        lag: Minimum lag in samples.
        stride: Tap stride in samples.
        compensate_drift: If ``False``, computes naive TE without drift correction.
        known_alpha: Optional known drift value (skips Doppler estimation).
        known_tau0_s: Optional known constant offset in seconds.
        beacons: Optional tuple ``(beacon_times_s, beacon_offsets_s)``.
        common_mode_pair: Optional tuple ``(ref_common, target_common)``.
        doppler_fmin: Lower Doppler frequency bound in Hz.
        doppler_fmax: Upper Doppler frequency bound in Hz.
        alpha_max: Half-width of drift search interval.
        n_surrogates: Number of circular-shift surrogates for p-values.
        seed: Random seed for surrogate shifts.

    Returns:
        A populated :class:`TransferEntropyResult` dataclass.
    """
    x = np.asarray(x_ref, dtype=np.float64)
    y = np.asarray(y_target, dtype=np.float64)
    n = min(x.size, y.size)
    x = x[:n]
    y = y[:n]
    est: Optional[DriftEstimate] = None

    if compensate_drift:
        if known_alpha is not None:
            alpha = float(known_alpha)
            tau0 = float(known_tau0_s)
        else:
            est = estimate_affine_clock(
                ref=x,
                target=y,
                fs=fs,
                fmin=doppler_fmin,
                fmax=doppler_fmax,
                alpha_max=alpha_max,
                beacons=beacons,
                common_mode_pair=common_mode_pair,
            )
            alpha = est.alpha
            tau0 = est.tau0_s if (beacons is not None or common_mode_pair is not None) else float(known_tau0_s)
        if abs(alpha) > 1e-15 or abs(tau0) > 1e-15:
            y = compensate_clock_drift(y, fs=fs, alpha=alpha, tau0_s=tau0)
            trim = int(np.ceil((abs(alpha) * (n / fs) + abs(tau0)) * fs)) + 4
            if 0 < trim < n // 4:
                x = x[trim : n - trim]
                y = y[trim : n - trim]

    te_fwd = gaussian_copula_te(x, y, history=history, lag=lag, stride=stride)
    te_rev = gaussian_copula_te(y, x, history=history, lag=lag, stride=stride)

    rng = np.random.default_rng(seed)
    n_cur = x.size
    min_shift = max(history * stride * 4, n_cur // 10)
    max_shift = max(min_shift + 1, n_cur - min_shift)
    c_fwd = 0
    c_rev = 0
    for _ in range(n_surrogates):
        sh = int(rng.integers(min_shift, max_shift))
        y_s = np.roll(y, sh)
        if gaussian_copula_te(x, y_s, history=history, lag=lag, stride=stride) >= te_fwd:
            c_fwd += 1
        if gaussian_copula_te(y_s, x, history=history, lag=lag, stride=stride) >= te_rev:
            c_rev += 1

    p_fwd = (1.0 + c_fwd) / (n_surrogates + 1.0)
    p_rev = (1.0 + c_rev) / (n_surrogates + 1.0)
    return TransferEntropyResult(
        te_forward=te_fwd,
        te_reverse=te_rev,
        ndi_te=te_fwd - te_rev,
        p_forward=p_fwd,
        p_reverse=p_rev,
        drift_estimate=est,
    )
