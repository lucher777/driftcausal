"""Broadband cross-spectral Doppler drift estimation and fractional-time warping."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import interpolate, optimize, signal

from .types import DriftEstimate


def apply_clock_drift(
    x: np.ndarray,
    fs: float,
    alpha: float,
    tau0_s: float = 0.0,
) -> np.ndarray:
    """Apply affine clock drift and startup offset to a uniformly sampled signal.

    Evaluates ``y(t) = x((1 + alpha) * t + tau0_s)`` on the nominal grid
    ``t[n] = n / fs`` using exact C2 cubic-spline interpolation with constant
    boundary clamping.

    Args:
        x: Input 1D signal array of shape ``(N,)``.
        fs: Sampling frequency in Hz.
        alpha: Relative crystal frequency skew (dimensionless; e.g., ``150e-6``
            for ``+150 ppm``).
        tau0_s: Constant clock offset in seconds.

    Returns:
        Time-warped 1D signal array of shape ``(N,)``.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 4:
        raise ValueError("Input x must be a 1D array with at least 4 samples.")
    if fs <= 0.0:
        raise ValueError("fs must be strictly positive.")
    if abs(alpha) < 1e-15 and abs(tau0_s) < 1e-15:
        return arr.copy()
    n = arr.size
    t = np.arange(n, dtype=np.float64) / fs
    t_query = (1.0 + alpha) * t + tau0_s
    cs = interpolate.CubicSpline(t, arr, bc_type="not-a-knot", extrapolate=False)
    out = cs(t_query)
    valid = ~np.isnan(out)
    if not np.all(valid):
        idx = np.flatnonzero(valid)
        if idx.size == 0:
            raise ValueError("Clock offset/drift shifts entire signal outside support.")
        out[: idx[0]] = out[idx[0]]
        out[idx[-1] + 1 :] = out[idx[-1]]
    return out


def compensate_clock_drift(
    y: np.ndarray,
    fs: float,
    alpha: float,
    tau0_s: float = 0.0,
) -> np.ndarray:
    """Invert affine clock drift and startup offset via fractional-time warping.

    Given ``y(t) = x((1 + alpha) * t + tau0_s)``, recovers ``x(t)`` by
    evaluating ``y((t - tau0_s) / (1 + alpha))``.

    Args:
        y: Observed drifted 1D signal array of shape ``(N,)``.
        fs: Sampling frequency in Hz.
        alpha: Estimated relative crystal frequency skew (dimensionless).
        tau0_s: Estimated startup clock offset in seconds.

    Returns:
        Drift-compensated 1D signal array of shape ``(N,)``.
    """
    if 1.0 + alpha <= 0.0:
        raise ValueError("1 + alpha must be strictly positive.")
    inv_alpha = (1.0 / (1.0 + alpha)) - 1.0
    inv_tau0 = -tau0_s / (1.0 + alpha)
    return apply_clock_drift(y, fs=fs, alpha=inv_alpha, tau0_s=inv_tau0)


def _huber_location(values: np.ndarray, delta: float = 1.345, max_iter: int = 30) -> float:
    """Compute Huber M-estimate of location with MAD scale normalization."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return 0.0
    med = float(np.median(v))
    if v.size <= 2:
        return med
    mad = float(np.median(np.abs(v - med)))
    scale = 1.4826 * mad
    if scale < 1e-12:
        return float(np.mean(v))
    loc = med
    for _ in range(max_iter):
        r = (v - loc) / scale
        w = np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-12))
        loc_new = float(np.sum(w * v) / np.sum(w))
        if abs(loc_new - loc) < 1e-12:
            loc = loc_new
            break
        loc = loc_new
    return loc


def estimate_offset_from_beacons(
    beacon_times_s: np.ndarray,
    beacon_offsets_s: np.ndarray,
    alpha_fixed: float,
) -> Tuple[float, float]:
    """Estimate startup clock offset ``tau0_s`` from sparse jittered beacons.

    Given known/estimated drift slope ``alpha_fixed`` from cross-spectral
    Doppler maximization, removes the linear drift component
    ``alpha_fixed * t_k`` from each noisy synchronization beacon offset
    ``z_k = tau0 + alpha * t_k + eps_k`` and computes a Huber-robust location
    estimate with its asymptotic standard error.

    Args:
        beacon_times_s: Beacon arrival timestamps in seconds of shape ``(K,)``.
        beacon_offsets_s: Measured clock offsets ``t_remote - t_ref`` in
            seconds of shape ``(K,)``.
        alpha_fixed: Relative clock skew estimated from waveform Doppler slope.

    Returns:
        Tuple ``(tau0_hat_s, tau0_se_s)``.
    """
    t_b = np.asarray(beacon_times_s, dtype=np.float64)
    z_b = np.asarray(beacon_offsets_s, dtype=np.float64)
    if t_b.ndim != 1 or z_b.ndim != 1 or t_b.size != z_b.size or t_b.size == 0:
        raise ValueError("beacon_times_s and beacon_offsets_s must be non-empty 1D arrays of equal length.")
    residuals = z_b - alpha_fixed * t_b
    tau0_hat = _huber_location(residuals)
    if residuals.size > 1:
        mad = float(np.median(np.abs(residuals - np.median(residuals))))
        sigma = max(1.4826 * mad, float(np.std(residuals, ddof=1)))
        se = sigma / np.sqrt(residuals.size)
    else:
        se = float("nan")
    return tau0_hat, float(se)


def _huber_linear_fit(
    x: np.ndarray,
    y: np.ndarray,
    delta: float = 1.345,
    max_iter: int = 50,
) -> Tuple[float, float, float, float]:
    """Fit ``y = intercept + slope * x`` via IRLS Huber regression.

    Returns ``(slope, intercept, slope_se, intercept_se)``.
    """
    n = x.size
    x_mean = float(np.mean(x))
    xc = x - x_mean
    # Initialize from median pairwise (Theil-Sen) slope for breakdown robustness
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[j] - x[i]
            if abs(dx) > 1e-12:
                slopes.append((y[j] - y[i]) / dx)
    slope = float(np.median(slopes)) if slopes else 0.0
    intercept_c = float(np.median(y - slope * xc))
    w = np.ones(n, dtype=np.float64)
    for _ in range(max_iter):
        resid = y - (intercept_c + slope * xc)
        mad = float(np.median(np.abs(resid - np.median(resid))))
        scale = 1.4826 * mad
        if scale < 1e-12:
            break
        r = resid / scale
        w = np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-12))
        sw = float(np.sum(w))
        xm = float(np.sum(w * xc) / sw)
        ym = float(np.sum(w * y) / sw)
        dx = xc - xm
        denom = float(np.sum(w * dx * dx))
        if denom < 1e-18:
            break
        slope_new = float(np.sum(w * dx * (y - ym)) / denom)
        ic_new = ym - slope_new * xm
        if abs(slope_new - slope) < 1e-14 and abs(ic_new - intercept_c) < 1e-14:
            slope, intercept_c = slope_new, ic_new
            break
        slope, intercept_c = slope_new, ic_new
    intercept = intercept_c - slope * x_mean
    resid = y - (intercept + slope * x)
    mad = float(np.median(np.abs(resid - np.median(resid))))
    sigma = max(1.4826 * mad, float(np.std(resid, ddof=2)) if n > 2 else 0.0)
    sw = float(np.sum(w))
    xm = float(np.sum(w * x) / sw)
    denom = float(np.sum(w * (x - xm) ** 2))
    slope_se = float(sigma / np.sqrt(denom)) if denom > 1e-18 else float("nan")
    intercept_se = float(sigma * np.sqrt(1.0 / sw + (xm * xm) / max(denom, 1e-18)))
    return float(slope), float(intercept), slope_se, intercept_se


def estimate_affine_clock_beacons_only(
    beacon_times_s: np.ndarray,
    beacon_offsets_s: np.ndarray,
    method: str = "huber",
) -> DriftEstimate:
    """Estimate both ``(alpha, tau0_s)`` solely from synchronization beacons.

    Provides a fair same-beacon baseline against Doppler-assisted estimation
    (which estimates ``alpha`` from physiological waveforms and reserves the
    beacons strictly for Huber location anchoring of ``tau0_s``).

    Args:
        beacon_times_s: Beacon arrival timestamps in seconds of shape ``(K,)``.
        beacon_offsets_s: Measured clock offsets ``t_remote - t_ref`` in
            seconds of shape ``(K,)``.
        method: Regression estimator: ``"huber"`` (default), ``"ols"``, or
            ``"theil_sen"``.

    Returns:
        A :class:`DriftEstimate` instance containing fitted ``alpha`` and
        ``tau0_s``. When ``K == 1``, slope ``alpha`` is set to ``0.0``.
    """
    t_b = np.asarray(beacon_times_s, dtype=np.float64)
    z_b = np.asarray(beacon_offsets_s, dtype=np.float64)
    if t_b.ndim != 1 or z_b.ndim != 1 or t_b.size != z_b.size or t_b.size == 0:
        raise ValueError("beacon_times_s and beacon_offsets_s must be non-empty 1D arrays of equal length.")
    if t_b.size == 1 or float(np.ptp(t_b)) < 1e-12:
        tau0 = float(np.median(z_b))
        return DriftEstimate(
            alpha=0.0,
            alpha_ppm=0.0,
            tau0_s=tau0,
            alpha_se=float("nan"),
            tau0_se_s=float("nan"),
            peak_coherence_score=float("nan"),
            zero_drift_score=float("nan"),
            coherence_gain=1.0,
            method=f"beacons_{method}",
        )

    m = method.lower()
    if m == "ols":
        t_mean = float(np.mean(t_b))
        z_mean = float(np.mean(z_b))
        dt = t_b - t_mean
        denom = float(np.sum(dt * dt))
        slope = float(np.sum(dt * (z_b - z_mean)) / denom)
        intercept = z_mean - slope * t_mean
        resid = z_b - (intercept + slope * t_b)
        dof = max(t_b.size - 2, 1)
        sigma = float(np.sqrt(np.sum(resid * resid) / dof)) if t_b.size > 2 else 0.0
        slope_se = float(sigma / np.sqrt(denom))
        intercept_se = float(sigma * np.sqrt(1.0 / t_b.size + (t_mean * t_mean) / denom))
    elif m == "huber":
        slope, intercept, slope_se, intercept_se = _huber_linear_fit(t_b, z_b)
    elif m == "theil_sen":
        slopes = []
        n = t_b.size
        for i in range(n):
            for j in range(i + 1, n):
                dx = t_b[j] - t_b[i]
                if abs(dx) > 1e-12:
                    slopes.append((z_b[j] - z_b[i]) / dx)
        slope = float(np.median(slopes))
        res_ic = z_b - slope * t_b
        intercept = float(np.median(res_ic))
        mad = float(np.median(np.abs(res_ic - intercept)))
        sigma = 1.4826 * mad
        denom = float(np.sum((t_b - np.mean(t_b)) ** 2))
        slope_se = float(sigma / np.sqrt(max(denom, 1e-18)))
        intercept_se = float(sigma / np.sqrt(n))
    else:
        raise ValueError(f"Unsupported beacon regression method: {method!r}.")

    return DriftEstimate(
        alpha=slope,
        alpha_ppm=slope * 1e6,
        tau0_s=intercept,
        alpha_se=slope_se,
        tau0_se_s=intercept_se,
        peak_coherence_score=float("nan"),
        zero_drift_score=float("nan"),
        coherence_gain=1.0,
        method=f"beacons_{m}",
    )


def estimate_offset_from_common_mode(
    ref_common: np.ndarray,
    target_common: np.ndarray,
    fs: float,
    alpha_fixed: float,
    max_lag_s: float = 1.0,
) -> Tuple[float, float]:
    """Estimate startup clock offset ``tau0_s`` from a zero-lag common-mode pair.

    Compensates the drift slope ``alpha_fixed`` on ``target_common`` (e.g., a
    wrist accelerometer paired with a chest accelerometer), then locates the
    sub-sample cross-correlation peak via parabolic refinement.

    Args:
        ref_common: Reference common-mode 1D signal.
        target_common: Remote common-mode 1D signal.
        fs: Sampling frequency in Hz.
        alpha_fixed: Relative clock skew estimated via Doppler maximization.
        max_lag_s: Maximum search lag magnitude in seconds.

    Returns:
        Tuple ``(tau0_hat_s, peak_corr)``.
    """
    n = min(len(ref_common), len(target_common))
    r = np.asarray(ref_common[:n], dtype=np.float64)
    y = compensate_clock_drift(np.asarray(target_common[:n], dtype=np.float64), fs=fs, alpha=alpha_fixed, tau0_s=0.0)
    r = (r - np.mean(r)) / (np.std(r) + 1e-12)
    y = (y - np.mean(y)) / (np.std(y) + 1e-12)
    max_lag = min(int(round(max_lag_s * fs)), n // 4)
    cc = signal.correlate(y, r, mode="full") / n
    mid = n - 1
    seg = cc[mid - max_lag : mid + max_lag + 1]
    idx = int(np.argmax(np.abs(seg)))
    # Sub-sample parabolic interpolation around peak
    if 0 < idx < len(seg) - 1:
        y0, y1, y2 = abs(seg[idx - 1]), abs(seg[idx]), abs(seg[idx + 1])
        denom = (y0 - 2.0 * y1 + y2)
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-15 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0
    lag_samples = (idx - max_lag) + delta
    # If y(t) = r(t + tau0), correlate(y, r) peaks at lag = -tau0 * fs
    tau0_hat = -lag_samples / fs
    return float(tau0_hat), float(seg[idx])


def estimate_drift_doppler(
    ref: np.ndarray,
    target: np.ndarray,
    fs: float,
    fmin: float = 0.5,
    fmax: Optional[float] = None,
    block_sec: Optional[float] = None,
    alpha_max: float = 300e-6,
    n_grid: int = 241,
    use_gpu: bool = False,
) -> DriftEstimate:
    """Estimate relative clock drift ``alpha`` via lag-invariant Doppler maximization.

    Maximizes the coherent broadband cross-spectral Doppler functional

    ``J(alpha) = sum_{f in [fmin, fmax]} | (1/B) sum_{b=1}^B C_{12}^{(b)}(f) * exp(+j 2 pi f alpha t_b) |^2``

    which is algebraically invariant to any unknown constant clock offset
    ``tau_0`` and any unknown stationary physiological delay ``delta_phys``,
    requires no beat detection or phase unwrapping, and attains the asymptotic
    ``O(T^{-3/2})`` Cramér-Rao rate.

    Args:
        ref: Reference channel 1D signal of shape ``(N,)``.
        target: Asynchronous target channel 1D signal of shape ``(N,)``.
        fs: Nominal sampling frequency in Hz.
        fmin: Lower frequency bound in Hz.
        fmax: Upper frequency bound in Hz (defaults to ``0.4 * fs``).
        block_sec: Short-time block duration in seconds (defaults to
            ``clip(T / 15, 2.0, 24.0)``).
        alpha_max: Half-width of drift search interval (dimensionless; default
            ``300e-6`` = ``+/- 300 ppm``).
        n_grid: Number of coarse grid points prior to Brent refinement.
        use_gpu: If ``True`` and PyTorch CUDA is available, accelerates the
            coarse grid evaluation on GPU.

    Returns:
        A :class:`DriftEstimate` instance with ``tau0_s = 0.0``.
    """
    x1 = np.asarray(ref, dtype=np.float64)
    y2 = np.asarray(target, dtype=np.float64)
    n = min(x1.size, y2.size)
    if n < 64:
        raise ValueError("Signals must have at least 64 samples.")
    if fs <= 0.0:
        raise ValueError("fs must be strictly positive.")
    x1 = x1[:n] - np.mean(x1[:n])
    y2 = y2[:n] - np.mean(y2[:n])
    duration_s = n / fs
    if fmax is None:
        fmax = 0.4 * fs
    if block_sec is None:
        block_sec = float(np.clip(duration_s / 16.0, 2.0, 24.0))
    nperseg = int(round(block_sec * fs))
    nperseg = max(32, min(nperseg, n // 3))
    step = max(1, nperseg // 2)
    win = signal.windows.hann(nperseg, sym=False)
    win_norm = float(np.sum(win ** 2))
    starts = np.arange(0, n - nperseg + 1, step)
    if starts.size < 3:
        raise ValueError("Recording too short for multi-block Doppler drift estimation.")
    t_centers = (starts + 0.5 * nperseg) / fs
    t_centers = t_centers - np.mean(t_centers)

    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    fmask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(fmask):
        raise ValueError("No FFT frequency bins fall inside [fmin, fmax].")
    f_use = freqs[fmask]

    n_blocks = starts.size
    n_f = f_use.size
    s12 = np.empty((n_blocks, n_f), dtype=np.complex128)
    s11 = np.empty((n_blocks, n_f), dtype=np.float64)
    s22 = np.empty((n_blocks, n_f), dtype=np.float64)
    for b, st in enumerate(starts):
        xf = np.fft.rfft(x1[st : st + nperseg] * win)[fmask]
        yf = np.fft.rfft(y2[st : st + nperseg] * win)[fmask]
        s12[b] = (xf * np.conj(yf)) / win_norm
        s11[b] = (np.abs(xf) ** 2) / win_norm
        s22[b] = (np.abs(yf) ** 2) / win_norm

    denom = np.sqrt(np.mean(s11, axis=0) * np.mean(s22, axis=0)) + 1e-12
    c12 = s12 / denom[None, :]
    two_pi_tf = 2.0 * np.pi * np.outer(t_centers, f_use)

    grid = np.linspace(-alpha_max, alpha_max, n_grid)
    scores: Optional[np.ndarray] = None
    if use_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                dev = torch.device("cuda:0")
                c_r = torch.as_tensor(c12.real, dtype=torch.float64, device=dev)
                c_i = torch.as_tensor(c12.imag, dtype=torch.float64, device=dev)
                tf_t = torch.as_tensor(two_pi_tf, dtype=torch.float64, device=dev)
                g_t = torch.as_tensor(grid, dtype=torch.float64, device=dev)
                # Process grid in chunks to keep memory tiny
                out_scores = []
                chunk = 64
                for i in range(0, len(grid), chunk):
                    ang = g_t[i : i + chunk, None, None] * tf_t[None, :, :]
                    ca = torch.cos(ang)
                    sa = torch.sin(ang)
                    re = (c_r[None, :, :] * ca - c_i[None, :, :] * sa).mean(dim=1)
                    im = (c_r[None, :, :] * sa + c_i[None, :, :] * ca).mean(dim=1)
                    out_scores.append((re * re + im * im).sum(dim=1))
                scores = torch.cat(out_scores).detach().cpu().numpy()
        except Exception:
            scores = None

    def _objective(alpha_val: float) -> float:
        phase = np.exp(1j * alpha_val * two_pi_tf)
        mean_c = np.mean(c12 * phase, axis=0)
        return float(np.sum(np.abs(mean_c) ** 2))

    if scores is None:
        scores = np.array([_objective(float(a)) for a in grid], dtype=np.float64)

    best_idx = int(np.argmax(scores))
    best_a = float(grid[best_idx])
    grid_step = float(grid[1] - grid[0]) if n_grid > 1 else alpha_max
    lo = max(-alpha_max, best_a - 2.0 * grid_step)
    hi = min(alpha_max, best_a + 2.0 * grid_step)
    opt = optimize.minimize_scalar(
        lambda a: -_objective(a),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-10},
    )
    alpha_hat = float(opt.x)
    peak_score = float(-opt.fun)
    zero_score = _objective(0.0)

    # Local curvature-based asymptotic standard error estimate
    h = 1e-6
    f_p = _objective(alpha_hat + h)
    f_m = _objective(alpha_hat - h)
    curv = max(-(f_p - 2.0 * peak_score + f_m) / (h * h), 1e-12)
    # Residual noise floor across blocks at alpha_hat
    aligned = c12 * np.exp(1j * alpha_hat * two_pi_tf)
    resid_var = float(np.mean(np.var(aligned.real, axis=0) + np.var(aligned.imag, axis=0)))
    alpha_se = float(np.sqrt(max(resid_var, 1e-12) / (n_blocks * curv)))

    return DriftEstimate(
        alpha=alpha_hat,
        alpha_ppm=alpha_hat * 1e6,
        tau0_s=0.0,
        alpha_se=alpha_se,
        tau0_se_s=0.0,
        peak_coherence_score=peak_score,
        zero_drift_score=zero_score,
        coherence_gain=peak_score / max(zero_score, 1e-12),
        method="coherent_doppler",
    )


def doppler_significance_test(
    ref: np.ndarray,
    target: np.ndarray,
    fs: float,
    fmin: float = 0.5,
    fmax: Optional[float] = None,
    block_sec: Optional[float] = None,
    alpha_max: float = 300e-6,
    n_grid: int = 241,
    n_surrogates: int = 39,
    gate_alpha: float = 0.05,
    use_gpu: bool = False,
    seed: int = 0,
) -> Tuple[DriftEstimate, float, bool]:
    """Null-calibrated significance gate for blind Doppler skew detection.

    Compares the observed maximum Doppler functional ``max_alpha J(alpha)``
    against circularly shifted surrogates (which preserve exact marginal
    autospectra while destroying cross-channel coupling). Under the global
    null of uncoupled channels, this gate prevents post-selection false
    positives induced by maximizing coherence over the drift grid.

    Args:
        ref: Reference channel 1D signal.
        target: Target channel 1D signal.
        fs: Sampling frequency in Hz.
        fmin: Lower Doppler frequency bound in Hz.
        fmax: Upper Doppler frequency bound in Hz.
        block_sec: Short-time block duration in seconds.
        alpha_max: Half-width of drift search interval (dimensionless).
        n_grid: Coarse grid points prior to Brent refinement.
        n_surrogates: Number of circular-shift null surrogates.
        gate_alpha: Significance level for retaining a non-zero drift estimate.
        use_gpu: Enable CUDA acceleration for the coarse Doppler grid.
        seed: Random seed for reproducible surrogate shifts.

    Returns:
        Tuple ``(estimate, p_value, significant)`` where ``p_value`` is the
        circular-shift permutation p-value for ``peak_coherence_score``.
    """
    est = estimate_drift_doppler(
        ref=ref,
        target=target,
        fs=fs,
        fmin=fmin,
        fmax=fmax,
        block_sec=block_sec,
        alpha_max=alpha_max,
        n_grid=n_grid,
        use_gpu=use_gpu,
    )
    x1 = np.asarray(ref, dtype=np.float64)
    y2 = np.asarray(target, dtype=np.float64)
    n = min(x1.size, y2.size)
    min_shift = max(int(round((block_sec or 4.0) * fs * 2.0)), n // 10)
    max_shift = max(min_shift + 1, n - min_shift)
    rng = np.random.default_rng(seed)
    n_ge = 0
    for _ in range(n_surrogates):
        shift = int(rng.integers(min_shift, max_shift))
        y_surr = np.roll(y2[:n], shift)
        est_s = estimate_drift_doppler(
            ref=x1[:n],
            target=y_surr,
            fs=fs,
            fmin=fmin,
            fmax=fmax,
            block_sec=block_sec,
            alpha_max=alpha_max,
            n_grid=min(n_grid, 121),
            use_gpu=use_gpu,
        )
        if est_s.peak_coherence_score >= est.peak_coherence_score:
            n_ge += 1
    p_val = float((1 + n_ge) / (n_surrogates + 1))
    return est, p_val, bool(p_val <= gate_alpha)


def estimate_affine_clock(
    ref: np.ndarray,
    target: np.ndarray,
    fs: float,
    fmin: float = 0.5,
    fmax: Optional[float] = None,
    block_sec: Optional[float] = None,
    alpha_max: float = 300e-6,
    beacons: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    common_mode_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    null_gate_alpha: Optional[float] = None,
    null_gate_surrogates: int = 39,
    seed: int = 0,
    use_gpu: bool = False,
) -> DriftEstimate:
    """Jointly estimate affine clock parameters ``(alpha, tau0_s)``.

    Estimates relative crystal skew ``alpha`` via lag-invariant broadband
    cross-spectral Doppler maximization (``O(T^{-3/2})`` rate), and optionally
    anchors the startup offset ``tau0_s`` using either sparse jittered
    synchronization beacons or a zero-lag common-mode sensor pair. When
    ``null_gate_alpha`` is provided, performs a circular-shift significance
    test on the peak Doppler score and sets ``alpha = 0.0`` if the channel
    pair shows no significant cross-spectral coupling.

    Args:
        ref: Reference channel 1D signal.
        target: Asynchronous target channel 1D signal.
        fs: Sampling frequency in Hz.
        fmin: Lower Doppler frequency bound in Hz.
        fmax: Upper Doppler frequency bound in Hz.
        block_sec: Short-time window length in seconds.
        alpha_max: Search half-width for ``alpha`` (dimensionless).
        beacons: Optional tuple ``(beacon_times_s, beacon_offsets_s)``.
        common_mode_pair: Optional tuple ``(ref_common, target_common)``.
        null_gate_alpha: Optional significance threshold for gating blind
            Doppler warping under uncoupled nulls.
        null_gate_surrogates: Number of circular-shift surrogates for gating.
        seed: Random seed for null gating surrogates.
        use_gpu: Enable CUDA acceleration for the coarse Doppler grid.

    Returns:
        A populated :class:`DriftEstimate` instance.
    """
    if null_gate_alpha is not None:
        base, _, is_sig = doppler_significance_test(
            ref=ref,
            target=target,
            fs=fs,
            fmin=fmin,
            fmax=fmax,
            block_sec=block_sec,
            alpha_max=alpha_max,
            n_surrogates=null_gate_surrogates,
            gate_alpha=null_gate_alpha,
            use_gpu=use_gpu,
            seed=seed,
        )
        if not is_sig:
            base = DriftEstimate(
                alpha=0.0,
                alpha_ppm=0.0,
                tau0_s=0.0,
                alpha_se=base.alpha_se,
                tau0_se_s=0.0,
                peak_coherence_score=base.peak_coherence_score,
                zero_drift_score=base.zero_drift_score,
                coherence_gain=1.0,
                method="coherent_doppler_gated_null",
            )
    else:
        base = estimate_drift_doppler(
            ref=ref,
            target=target,
            fs=fs,
            fmin=fmin,
            fmax=fmax,
            block_sec=block_sec,
            alpha_max=alpha_max,
            use_gpu=use_gpu,
        )
    tau0_hat = 0.0
    tau0_se = 0.0
    method = base.method
    if beacons is not None:
        tau0_hat, tau0_se = estimate_offset_from_beacons(
            beacon_times_s=beacons[0],
            beacon_offsets_s=beacons[1],
            alpha_fixed=base.alpha,
        )
        method = "coherent_doppler+beacons"
    elif common_mode_pair is not None:
        tau0_hat, _ = estimate_offset_from_common_mode(
            ref_common=common_mode_pair[0],
            target_common=common_mode_pair[1],
            fs=fs,
            alpha_fixed=base.alpha,
        )
        tau0_se = 0.5 / fs
        method = "coherent_doppler+common_mode"

    return DriftEstimate(
        alpha=base.alpha,
        alpha_ppm=base.alpha_ppm,
        tau0_s=tau0_hat,
        alpha_se=base.alpha_se,
        tau0_se_s=tau0_se,
        peak_coherence_score=base.peak_coherence_score,
        zero_drift_score=base.zero_drift_score,
        coherence_gain=base.coherence_gain,
        method=method,
    )


def drift_invariant_csd(
    signals: np.ndarray,
    fs: float,
    alphas: Optional[Sequence[float]] = None,
    tau0s_s: Optional[Sequence[float]] = None,
    nperseg: int = 512,
    noverlap: Optional[int] = None,
    window: str = "hann",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute drift-compensated two-sided Hermitian cross-spectral density.

    Applies exact fractional-time inverse warping to each channel ``m >= 1``
    using ``(alphas[m], tau0s_s[m])``, trims any boundary-clamped margin, and
    estimates the Welch cross-spectral density matrix on the full unit circle
    ``[0, 2*pi)``.

    Args:
        signals: Array of shape ``(M, N)`` containing ``M`` channels.
        fs: Nominal sampling frequency in Hz.
        alphas: Optional per-channel relative drift values of length ``M``.
        tau0s_s: Optional per-channel startup offsets in seconds of length ``M``.
        nperseg: Welch segment length (must be even).
        noverlap: Welch segment overlap (defaults to ``nperseg // 2``).
        window: Scipy Welch window name.

    Returns:
        Tuple ``(freqs_one_sided, S_two_sided)`` where ``freqs_one_sided`` has
        shape ``(nperseg // 2 + 1,)`` and ``S_two_sided`` has shape
        ``(nperseg, M, M)`` following ``S_{ij}(f) = E[X_i(f) X_j^*(f)]``.
    """
    arr = np.asarray(signals, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("signals must be a 2D array of shape (M, N).")
    n_ch, n_samples = arr.shape
    if nperseg % 2 != 0 or nperseg < 16:
        raise ValueError("nperseg must be an even integer >= 16.")
    if noverlap is None:
        noverlap = nperseg // 2

    comp = arr.copy()
    max_trim = 0
    if alphas is not None or tau0s_s is not None:
        a_list = list(alphas) if alphas is not None else [0.0] * n_ch
        t_list = list(tau0s_s) if tau0s_s is not None else [0.0] * n_ch
        if len(a_list) != n_ch or len(t_list) != n_ch:
            raise ValueError("alphas and tau0s_s must match the number of channels M.")
        duration_s = n_samples / fs
        for m in range(n_ch):
            if abs(a_list[m]) > 1e-15 or abs(t_list[m]) > 1e-15:
                comp[m] = compensate_clock_drift(comp[m], fs=fs, alpha=a_list[m], tau0_s=t_list[m])
                edge_s = abs(a_list[m]) * duration_s + abs(t_list[m])
                max_trim = max(max_trim, int(np.ceil(edge_s * fs)) + 4)

    if max_trim > 0 and n_samples - 2 * max_trim >= 2 * nperseg:
        comp = comp[:, max_trim : n_samples - max_trim]

    comp = comp - np.mean(comp, axis=1, keepdims=True)
    n_one = nperseg // 2 + 1
    s_one = np.zeros((n_one, n_ch, n_ch), dtype=np.complex128)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    for i in range(n_ch):
        for j in range(i, n_ch):
            _, pij = signal.csd(
                comp[i],
                comp[j],
                fs=fs,
                window=window,
                nperseg=nperseg,
                noverlap=noverlap,
                return_onesided=True,
                scaling="density",
            )
            # scipy.signal.csd(x, y) returns E[X^* Y]; conjugate gives E[X Y^*]
            s_one[:, i, j] = np.conj(pij)
            if i != j:
                s_one[:, j, i] = pij

    s_two = np.zeros((nperseg, n_ch, n_ch), dtype=np.complex128)
    s_two[:n_one] = s_one
    s_two[n_one:] = np.conj(s_one[1 : n_one - 1][::-1])
    return freqs, s_two
