"""Wilson (1972) nonparametric spectral factorization and drift-invariant PDC/Granger."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from .drift import compensate_clock_drift, drift_invariant_csd, estimate_affine_clock
from .types import CausalityResult, DriftEstimate, NullBoundResult, SpectralFactorization


def wilson_spectral_factorization(
    s_two_sided: np.ndarray,
    max_iter: int = 120,
    tol: float = 1e-12,
    reg: float = 0.0,
) -> SpectralFactorization:
    """Factorize a two-sided Hermitian spectral matrix via Wilson's (1972) algorithm.

    Computes the unique causal minimum-phase monic transfer function ``H(w)``
    and real symmetric positive-definite innovation covariance ``Sigma`` such
    that ``S(w) = H(w) @ Sigma @ H(w)^H`` on the unit circle.

    Args:
        s_two_sided: Two-sided Hermitian positive-definite CSD array of shape
            ``(n_fft, M, M)`` ordered as standard FFT bins ``[0, 2*pi)``.
        max_iter: Maximum Newton iterations.
        tol: Frobenius-norm convergence tolerance on ``Psi``.
        reg: Optional relative diagonal Tikhonov ridge (e.g., ``1e-9`` for
            noisy empirical CSDs; keep ``0.0`` for exact theoretical parity).

    Returns:
        A :class:`SpectralFactorization` instance containing ``H``, ``Sigma``,
        ``A = H^{-1}``, iteration count, and max reconstruction error.
    """
    s_arr = np.asarray(s_two_sided, dtype=np.complex128)
    if s_arr.ndim != 3 or s_arr.shape[1] != s_arr.shape[2]:
        raise ValueError("s_two_sided must have shape (n_fft, M, M).")
    n_fft, n_ch, _ = s_arr.shape
    eye = np.eye(n_ch, dtype=np.complex128)

    # Enforce exact Hermitian symmetry
    s_herm = 0.5 * (s_arr + np.conj(np.swapaxes(s_arr, -1, -2)))
    if reg > 0.0:
        scale = float(np.trace(np.real(np.mean(s_herm, axis=0)))) / max(n_ch, 1)
        s_work = s_herm + (reg * max(scale, 1e-12)) * eye[None, :, :]
    else:
        s_work = s_herm

    gamma0 = np.real(np.mean(s_work, axis=0))
    gamma0 = 0.5 * (gamma0 + gamma0.T)
    try:
        l0 = np.linalg.cholesky(gamma0)
    except np.linalg.LinAlgError:
        scale = max(float(np.trace(gamma0)) / n_ch, 1e-12)
        s_work = s_herm + (1e-7 * scale) * eye[None, :, :]
        gamma0 = np.real(np.mean(s_work, axis=0))
        gamma0 = 0.5 * (gamma0 + gamma0.T)
        l0 = np.linalg.cholesky(gamma0)

    psi = np.broadcast_to(l0.astype(np.complex128), (n_fft, n_ch, n_ch)).copy()
    converged = False
    n_iter = 0
    for it in range(max_iter):
        n_iter = it + 1
        psi_inv = np.linalg.inv(psi)
        g = psi_inv @ s_work @ np.conj(np.swapaxes(psi_inv, -1, -2)) + eye
        gam = np.fft.ifft(g, axis=0)

        gp = np.zeros_like(gam)
        g0 = np.real(gam[0])
        gp[0] = np.tril(g0, -1) + 0.5 * np.diag(np.diag(g0))
        gp[1 : n_fft // 2] = gam[1 : n_fft // 2]
        if n_fft % 2 == 0:
            gp[n_fft // 2] = 0.5 * gam[n_fft // 2]

        psi_new = psi @ np.fft.fft(gp, axis=0)
        diff = float(np.max(np.linalg.norm(psi_new - psi, axis=(-2, -1))))
        psi = psi_new
        if diff < tol:
            converged = True
            break

    a0 = np.real(np.mean(psi, axis=0))
    sigma = a0 @ a0.T
    sigma = 0.5 * (sigma + sigma.T)
    a0_inv = np.linalg.inv(a0)
    h_mat = psi @ a0_inv
    a_mat = np.linalg.inv(h_mat)

    s_rec = h_mat @ sigma @ np.conj(np.swapaxes(h_mat, -1, -2))
    rec_err = float(np.max(np.abs(s_rec - s_work)))
    return SpectralFactorization(
        H=h_mat,
        Sigma=sigma,
        A=a_mat,
        n_iter=n_iter,
        converged=converged,
        reconstruction_error=rec_err,
    )


def coherence_from_csd(s_two_sided: np.ndarray, n_freqs: int) -> np.ndarray:
    """Compute one-sided magnitude-squared coherence from a two-sided CSD.

    Args:
        s_two_sided: Two-sided CSD array of shape ``(n_fft, M, M)``.
        n_freqs: Number of one-sided frequency bins ``n_fft // 2 + 1``.

    Returns:
        Real array of shape ``(n_freqs, M, M)`` in ``[0, 1]``.
    """
    s_one = s_two_sided[:n_freqs]
    diag = np.maximum(np.real(np.diagonal(s_one, axis1=1, axis2=2)), 1e-18)
    denom = diag[:, :, None] * diag[:, None, :]
    coh_sq = (np.abs(s_one) ** 2) / np.maximum(denom, 1e-30)
    return np.clip(np.real(coh_sq), 0.0, 1.0)


def spectral_granger_from_factor(
    s_two_sided: np.ndarray,
    factorization: SpectralFactorization,
    n_freqs: int,
    reg: float = 1e-9,
) -> np.ndarray:
    """Compute pairwise Geweke-Dhamala spectral Granger causality ``I_{j->i}(f)``.

    For ``M = 2``, directly evaluates the exact Geweke (1982) formula using the
    provided factorization. For ``M > 2``, evaluates exact pairwise marginal
    factorizations on every ``(i, j)`` submatrix so that total pairwise
    interdependence identities hold strictly. For direct multivariate
    conditioning that eliminates indirect paths, use
    :func:`conditional_spectral_granger_from_factor`.

    Args:
        s_two_sided: Two-sided CSD array of shape ``(n_fft, M, M)``.
        factorization: Full-system :class:`SpectralFactorization`.
        n_freqs: Number of one-sided frequency bins.
        reg: Relative regularization passed to pairwise sub-factorizations.

    Returns:
        Array ``gc`` of shape ``(n_freqs, M, M)`` in nats where
        ``gc[:, i, j]`` is ``I_{j -> i}(f)`` and diagonal entries are zero.
    """
    n_ch = s_two_sided.shape[1]
    gc = np.zeros((n_freqs, n_ch, n_ch), dtype=np.float64)
    if n_ch == 2:
        s_one = s_two_sided[:n_freqs]
        h_one = factorization.H[:n_freqs]
        sig = factorization.Sigma
        for i in range(2):
            j = 1 - i
            cond_var = max(sig[j, j] - (sig[i, j] ** 2) / max(sig[i, i], 1e-18), 0.0)
            s_ii = np.maximum(np.real(s_one[:, i, i]), 1e-18)
            denom = np.maximum(s_ii - cond_var * (np.abs(h_one[:, i, j]) ** 2), 1e-18)
            gc[:, i, j] = np.log(np.maximum(s_ii / denom, 1.0))
        return gc

    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            idx = np.array([i, j])
            s_sub = s_two_sided[:, idx[:, None], idx[None, :]]
            fac_sub = wilson_spectral_factorization(s_sub, reg=reg)
            s_one = s_sub[:n_freqs]
            h_one = fac_sub.H[:n_freqs]
            sig = fac_sub.Sigma
            # j -> i is sub-index (0, 1); i -> j is sub-index (1, 0)
            for a_idx, b_idx, tgt, src in [(0, 1, i, j), (1, 0, j, i)]:
                cv = max(sig[b_idx, b_idx] - (sig[a_idx, b_idx] ** 2) / max(sig[a_idx, a_idx], 1e-18), 0.0)
                s_aa = np.maximum(np.real(s_one[:, a_idx, a_idx]), 1e-18)
                den = np.maximum(s_aa - cv * (np.abs(h_one[:, a_idx, b_idx]) ** 2), 1e-18)
                gc[:, tgt, src] = np.log(np.maximum(s_aa / den, 1.0))
    return gc


def conditional_spectral_granger_from_factor(
    s_two_sided: np.ndarray,
    factorization: SpectralFactorization,
    n_freqs: int,
    reg: float = 1e-9,
) -> np.ndarray:
    """Compute Geweke (1984) multivariate conditional spectral Granger causality.

    Evaluates ``I_{j->i | rest}(f)`` using the full-system Wilson spectral
    factor and reduced ``(M-1)``-channel Wilson factorizations omitting source
    channel ``j``. Properly eliminates indirect mediation pathways (e.g.,
    ``X_0 -> X_2 | X_1 = 0`` in a chain ``X_0 -> X_1 -> X_2``). For ``M = 2``,
    reduces identically to :func:`spectral_granger_from_factor`.

    Args:
        s_two_sided: Two-sided Hermitian CSD array of shape ``(n_fft, M, M)``.
        factorization: Full-system :class:`SpectralFactorization`.
        n_freqs: Number of one-sided frequency bins.
        reg: Relative regularization passed to reduced Wilson factorizations.

    Returns:
        Array ``cgc`` of shape ``(n_freqs, M, M)`` in nats where
        ``cgc[:, i, j]`` is ``I_{j -> i | rest}(f)`` and diagonals are zero.
    """
    n_fft, n_ch, _ = s_two_sided.shape
    if n_ch == 2:
        return spectral_granger_from_factor(s_two_sided, factorization, n_freqs=n_freqs, reg=reg)

    cgc = np.zeros((n_freqs, n_ch, n_ch), dtype=np.float64)
    eye_m = np.eye(n_ch, dtype=np.complex128)
    for i in range(n_ch):
        for j in range(n_ch):
            if i == j:
                continue
            k = [c for c in range(n_ch) if c != i and c != j]
            perm = [i, j] + k  # target=0, source=1, conditioning=2..M-1
            ix_p = np.ix_(perm, perm)
            h_p = factorization.H[:, ix_p[0], ix_p[1]]
            sig_p = factorization.Sigma[ix_p]

            p_full = eye_m.copy()
            p_full[1:, 0] = -sig_p[1:, 0] / max(float(np.real(sig_p[0, 0])), 1e-18)
            p_full_inv = np.linalg.inv(p_full)
            h_norm = h_p @ p_full_inv
            sig_norm = p_full @ sig_p @ p_full.conj().T

            r_idx = [i] + k
            ix_r = np.ix_(r_idx, r_idx)
            s_red = s_two_sided[:, ix_r[0], ix_r[1]]
            fac_red = wilson_spectral_factorization(s_red, tol=1e-12, reg=reg)
            om_r = fac_red.Sigma
            p_red = np.eye(n_ch - 1, dtype=np.complex128)
            p_red[1:, 0] = -om_r[1:, 0] / max(float(np.real(om_r[0, 0])), 1e-18)
            p_red_inv = np.linalg.inv(p_red)
            g_norm = fac_red.H @ p_red_inv
            om_norm = p_red @ om_r @ p_red.conj().T
            g_inv = np.linalg.inv(g_norm)

            g_emb_inv = np.broadcast_to(eye_m, (n_fft, n_ch, n_ch)).copy()
            emb_idx = [0] + list(range(2, n_ch))
            ix_e = np.ix_(emb_idx, emb_idx)
            g_emb_inv[:, ix_e[0], ix_e[1]] = g_inv
            q_one = (g_emb_inv @ h_norm)[:n_freqs]

            num = max(float(np.real(om_norm[0, 0])), 1e-18)
            den = np.maximum(float(np.real(sig_norm[0, 0])) * (np.abs(q_one[:, 0, 0]) ** 2), 1e-18)
            cgc[:, i, j] = np.log(np.maximum(num / den, 1.0))
    return cgc


def pdc_gpdc_dtf_from_factor(
    factorization: SpectralFactorization,
    n_freqs: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute PDC, Generalized PDC (gPDC), and DTF from Wilson factors.

    Follows Baccalá & Sameshima (2001) for PDC, Baccalá et al. (2007) for
    scale-invariant gPDC, and Kaminski & Blinowska (1991) for DTF. All outputs
    satisfy ``metric[:, i, j]`` for directed coupling ``j -> i``.

    Args:
        factorization: :class:`SpectralFactorization` object.
        n_freqs: Number of one-sided frequency bins.

    Returns:
        Tuple ``(pdc, gpdc, dtf)``, each of shape ``(n_freqs, M, M)`` in ``[0, 1]``.
    """
    h_one = factorization.H[:n_freqs]
    a_one = factorization.A[:n_freqs]
    sig_diag = np.maximum(np.diag(factorization.Sigma), 1e-18)

    # PDC: column-normalized |A_{ij}(f)|
    abs_a = np.abs(a_one)
    col_norm_pdc = np.sqrt(np.sum(abs_a ** 2, axis=1, keepdims=True)) + 1e-18
    pdc = abs_a / col_norm_pdc

    # gPDC: variance-scaled column-normalized |A_{ij}(f)| / sqrt(Sigma_{ii})
    scaled_a = abs_a / np.sqrt(sig_diag)[None, :, None]
    col_norm_gpdc = np.sqrt(np.sum(scaled_a ** 2, axis=1, keepdims=True)) + 1e-18
    gpdc = scaled_a / col_norm_gpdc

    # DTF: row-normalized |H_{ij}(f)|
    abs_h = np.abs(h_one)
    row_norm_dtf = np.sqrt(np.sum(abs_h ** 2, axis=2, keepdims=True)) + 1e-18
    dtf = abs_h / row_norm_dtf
    return pdc, gpdc, dtf


def parametric_var_granger(
    signals: np.ndarray,
    fs: float,
    order: int = 10,
    n_fft: int = 512,
    band_hz: Optional[Tuple[float, float]] = None,
) -> Dict[str, np.ndarray]:
    """Fit a classical OLS MVAR(p) baseline and compute parametric GC and gPDC.

    Provides an exact parametric baseline for head-to-head comparison against
    nonparametric ``DI-PDC`` and ``DI-Granger``.

    Args:
        signals: Array of shape ``(M, N)``.
        fs: Sampling frequency in Hz.
        order: VAR lag order ``p``.
        n_fft: FFT grid size for spectral evaluation.
        band_hz: Optional frequency band ``(fmin, fmax)`` in Hz.

    Returns:
        Dictionary with keys ``freqs``, ``granger_spectrum``, ``gpdc``,
        ``granger_band``, ``gpdc_sq_band``, ``ndi_granger``, ``time_gc``,
        and ``p_values_time_gc``.
    """
    arr = np.asarray(signals, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("signals must have shape (M, N).")
    n_ch, n_samples = arr.shape
    if n_samples <= order + n_ch + 2:
        raise ValueError("Signal length too short for requested VAR order.")
    x = arr - np.mean(arr, axis=1, keepdims=True)
    n_eff = n_samples - order

    # Build lagged design matrix Z of shape (n_eff, M * order)
    z_cols = [x[:, order - lag : n_samples - lag].T for lag in range(1, order + 1)]
    z_mat = np.hstack(z_cols)
    y_mat = x[:, order:].T  # (n_eff, M)

    coef, _, _, _ = np.linalg.lstsq(z_mat, y_mat, rcond=None)  # (M*order, M)
    resid = y_mat - z_mat @ coef
    sigma = (resid.T @ resid) / max(n_eff - n_ch * order, 1)
    sigma = 0.5 * (sigma + sigma.T)

    # Reshape coefficients to A_coefs: (order, M, M) where x[t] = sum_k A_k x[t-k] + e[t]
    a_coefs = np.zeros((order, n_ch, n_ch), dtype=np.float64)
    for lag in range(order):
        a_coefs[lag] = coef[lag * n_ch : (lag + 1) * n_ch, :].T

    # Time-domain pairwise Granger F/chi2 test for each (i, j)
    time_gc = np.zeros((n_ch, n_ch), dtype=np.float64)
    p_vals = np.ones((n_ch, n_ch), dtype=np.float64)
    for i in range(n_ch):
        # Restricted model: all channels except j
        for j in range(n_ch):
            if i == j:
                continue
            keep_cols = [
                lag * n_ch + ch
                for lag in range(order)
                for ch in range(n_ch)
                if ch != j
            ]
            z_red = z_mat[:, keep_cols]
            c_red, _, _, _ = np.linalg.lstsq(z_red, y_mat[:, i], rcond=None)
            r_red = y_mat[:, i] - z_red @ c_red
            var_full = max(float(np.mean(resid[:, i] ** 2)), 1e-18)
            var_red = max(float(np.mean(r_red ** 2)), 1e-18)
            gc_val = max(float(np.log(var_red / var_full)), 0.0)
            time_gc[i, j] = gc_val
            p_vals[i, j] = float(stats.chi2.sf(n_eff * gc_val, df=order))

    # Spectral evaluation on full unit circle
    freqs_two = np.fft.fftfreq(n_fft, d=1.0)
    omega = 2.0 * np.pi * freqs_two
    eye = np.eye(n_ch, dtype=np.complex128)
    a_freq = np.broadcast_to(eye, (n_fft, n_ch, n_ch)).copy()
    for lag in range(1, order + 1):
        exp_term = np.exp(-1j * omega * lag)[:, None, None]
        a_freq -= a_coefs[lag - 1][None, :, :] * exp_term
    h_freq = np.linalg.inv(a_freq)
    s_two = h_freq @ sigma @ np.conj(np.swapaxes(h_freq, -1, -2))

    n_one = n_fft // 2 + 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    fac = SpectralFactorization(
        H=h_freq,
        Sigma=sigma,
        A=a_freq,
        n_iter=0,
        converged=True,
        reconstruction_error=0.0,
    )
    gc_spec = spectral_granger_from_factor(s_two, fac, n_freqs=n_one, reg=1e-9)
    _, gpdc, _ = pdc_gpdc_dtf_from_factor(fac, n_freqs=n_one)

    if band_hz is None:
        band_hz = (0.0, 0.5 * fs)
    mask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    if not np.any(mask):
        mask = np.ones_like(freqs, dtype=bool)
    gc_band = np.mean(gc_spec[mask], axis=0)
    gpdc_sq_band = np.mean(gpdc[mask] ** 2, axis=0)
    return {
        "freqs": freqs,
        "granger_spectrum": gc_spec,
        "gpdc": gpdc,
        "granger_band": gc_band,
        "gpdc_sq_band": gpdc_sq_band,
        "ndi_granger": gc_band - gc_band.T,
        "time_gc": time_gc,
        "p_values_time_gc": p_vals,
    }


def _compute_null_and_jackknife(
    raw_signals: np.ndarray,
    comp_signals: np.ndarray,
    estimate_clocks: Callable[[np.ndarray], Tuple[Optional[Sequence[float]], Optional[Sequence[float]]]],
    fs: float,
    nperseg: int,
    band_hz: Tuple[float, float],
    gc_band_obs: np.ndarray,
    n_surrogates: int = 40,
    n_jackknife: int = 8,
    sig_level: float = 0.05,
    reg: float = 1e-8,
    seed: int = 0,
) -> NullBoundResult:
    """Compute selection-aware circular-shift thresholds and block-jackknife NDI CIs.

    ``raw_signals`` are the recordings before clock correction. Each surrogate
    shifts them and then reruns the complete procedure, including the skew
    search in ``estimate_clocks``, as Theorem 3 requires. Holding the observed
    skew fixed would make the test anti-conservative. ``comp_signals`` are the
    corrected recordings; they are used only for the jackknife, whose intervals
    are conditional on the estimated clock parameters.
    """
    rng = np.random.default_rng(seed)
    n_ch, n_samples = raw_signals.shape
    n_one = nperseg // 2 + 1
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    fmask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    if not np.any(fmask):
        fmask = np.ones_like(freqs, dtype=bool)

    # Circular shifts destroy cross-channel dependence and preserve each autospectrum
    min_shift = max(int(2.0 * nperseg), n_samples // 10)
    max_shift = max(min_shift + 1, n_samples - min_shift)
    null_gc = np.zeros((n_surrogates, n_ch, n_ch), dtype=np.float64)
    null_gpdc_sq = np.zeros((n_surrogates, n_ch, n_ch), dtype=np.float64)
    for s_idx in range(n_surrogates):
        surr = raw_signals.copy()
        for ch in range(1, n_ch):
            shift = int(rng.integers(min_shift, max_shift))
            surr[ch] = np.roll(surr[ch], shift)
        alphas_s, tau0s_s = estimate_clocks(surr)
        _, s_two_s = drift_invariant_csd(surr, fs=fs, alphas=alphas_s, tau0s_s=tau0s_s, nperseg=nperseg)
        fac_s = wilson_spectral_factorization(s_two_s, reg=reg)
        gc_s = spectral_granger_from_factor(s_two_s, fac_s, n_freqs=n_one, reg=reg)
        _, gpdc_s, _ = pdc_gpdc_dtf_from_factor(fac_s, n_freqs=n_one)
        null_gc[s_idx] = np.mean(gc_s[fmask], axis=0)
        null_gpdc_sq[s_idx] = np.mean(gpdc_s[fmask] ** 2, axis=0)

    q = 1.0 - sig_level
    gc_thresh = np.quantile(null_gc, q, axis=0)
    gpdc_thresh = np.quantile(null_gpdc_sq, q, axis=0)
    p_vals = (1.0 + np.sum(null_gc >= gc_band_obs[None, :, :], axis=0)) / (n_surrogates + 1.0)
    np.fill_diagonal(p_vals, 1.0)

    # Leave-one-block-out jackknife for NDI confidence intervals (clock parameters held fixed)
    n_samples = comp_signals.shape[1]
    n_blocks = max(4, min(n_jackknife, n_samples // max(2 * nperseg, 1)))
    block_len = n_samples // n_blocks
    ndi_obs = gc_band_obs - gc_band_obs.T
    if block_len >= nperseg and n_blocks >= 4:
        jk_ndis = np.zeros((n_blocks, n_ch, n_ch), dtype=np.float64)
        for b in range(n_blocks):
            left = comp_signals[:, : b * block_len]
            right = comp_signals[:, (b + 1) * block_len :]
            sub = np.hstack([left, right])
            _, s_sub = drift_invariant_csd(sub, fs=fs, nperseg=nperseg)
            fac_b = wilson_spectral_factorization(s_sub, reg=reg)
            gc_b = spectral_granger_from_factor(s_sub, fac_b, n_freqs=n_one, reg=reg)
            gc_band_b = np.mean(gc_b[fmask], axis=0)
            jk_ndis[b] = gc_band_b - gc_band_b.T
        jk_mean = np.mean(jk_ndis, axis=0)
        jk_var = ((n_blocks - 1.0) / n_blocks) * np.sum((jk_ndis - jk_mean[None, :, :]) ** 2, axis=0)
        jk_se = np.sqrt(np.maximum(jk_var, 0.0))
        t_crit = float(stats.t.ppf(1.0 - 0.5 * sig_level, df=n_blocks - 1))
        ci_low = ndi_obs - t_crit * jk_se
        ci_high = ndi_obs + t_crit * jk_se
    else:
        ci_low = ndi_obs.copy()
        ci_high = ndi_obs.copy()

    return NullBoundResult(
        gc_threshold=gc_thresh,
        gpdc_sq_threshold=gpdc_thresh,
        ndi_ci_low=ci_low,
        ndi_ci_high=ci_high,
        p_values_gc=p_vals,
        sig_level=sig_level,
    )


def compute_drift_invariant_causality(
    signals: np.ndarray,
    fs: float,
    band_hz: Optional[Tuple[float, float]] = None,
    nperseg: int = 512,
    compensate_drift: bool = True,
    known_alphas: Optional[Sequence[float]] = None,
    known_tau0s_s: Optional[Sequence[float]] = None,
    beacons_by_channel: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    common_mode_by_channel: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    doppler_fmin: float = 0.5,
    doppler_fmax: Optional[float] = None,
    block_sec: Optional[float] = None,
    alpha_max: float = 300e-6,
    reg: float = 1e-8,
    compute_null: bool = False,
    n_surrogates: int = 40,
    sig_level: float = 0.05,
    doppler_gate_alpha: Optional[float] = None,
    doppler_gate_surrogates: int = 39,
    compute_conditional_gc: bool = False,
    use_gpu: bool = False,
    seed: int = 0,
) -> CausalityResult:
    """Run Algorithm 1: Drift-Invariant Spectral Factorization & PDC/Granger (`DI-PDC`).

    Channel 0 serves as the reference clock. For every asynchronous channel
    ``m >= 1``, estimates relative crystal skew ``alpha_m`` via broadband
    cross-spectral Doppler maximization (and optional startup offset
    ``tau0_m`` via beacons or a common-mode reference), applies fractional-time
    warping to construct ``S_DI(f)``, factorizes ``S_DI(f)`` via Wilson's
    algorithm, and returns spectral Granger causality, PDC, gPDC, DTF, and NDI.

    Args:
        signals: Array of shape ``(M, N)``.
        fs: Nominal sampling frequency in Hz.
        band_hz: Integration band ``(fmin, fmax)`` in Hz for summary matrices.
        nperseg: Even Welch segment length for CSD estimation.
        compensate_drift: If ``False``, computes naive (uncompensated)
            nonparametric Wilson spectral causality for baseline comparison.
        known_alphas: Optional fixed per-channel drift values (skips estimation).
        known_tau0s_s: Optional fixed per-channel startup offsets in seconds.
        beacons_by_channel: Optional dict mapping channel index ``m -> (times, offsets)``.
        common_mode_by_channel: Optional dict mapping ``m -> (ref_cm, target_cm)``.
        doppler_fmin: Lower frequency bound for Doppler drift estimation (Hz).
        doppler_fmax: Upper frequency bound for Doppler drift estimation (Hz).
        block_sec: Short-time block length for Doppler estimation (seconds).
        alpha_max: Half-width of drift search interval (dimensionless).
        reg: Relative diagonal regularization for Wilson factorization.
        compute_null: If ``True``, runs the selection-aware surrogate test of
            Theorem 3 and computes jackknife CIs. When the skew is estimated,
            the skew search (and the gate, if enabled) is repeated on every
            surrogate, so run time grows with ``n_surrogates``. The test is of
            independence between channels, not of direction.
        n_surrogates: Number of circular-shift surrogates if ``compute_null``.
        sig_level: Per-link significance level. Thresholds and p-values are not
            adjusted for the number of links; for family-wise control compare
            p-values with ``sig_level / (M * (M - 1))``, which needs
            ``n_surrogates >= M * (M - 1) / sig_level - 1``.
        doppler_gate_alpha: Optional circular-shift null gate threshold for
            blind Doppler estimation (prevents post-selection warping on
            uncoupled nulls).
        doppler_gate_surrogates: Number of circular-shift surrogates for the
            Doppler significance gate.
        compute_conditional_gc: If ``True``, also computes Geweke (1984)
            multivariate conditional spectral Granger causality (for ``M >= 3``).
        use_gpu: Enable CUDA acceleration for Doppler coarse grid search.
        seed: Random seed for surrogate generation.

    Returns:
        A complete :class:`CausalityResult` dataclass.
    """
    arr = np.asarray(signals, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("signals must be a 2D array with M >= 2 channels.")
    n_ch, n_samples = arr.shape
    if band_hz is None:
        band_hz = (0.5, min(0.4 * fs, 10.0))

    def _estimate_clocks(x: np.ndarray) -> Tuple[List[float], List[float], Dict[int, DriftEstimate]]:
        """Clock parameters of every channel of ``x`` (steps 1-3 of Algorithm 1)."""
        ests: Dict[int, DriftEstimate] = {}
        alphas = [0.0] * n_ch
        tau0s = [0.0] * n_ch
        if not compensate_drift:
            return alphas, tau0s, ests
        if known_alphas is not None:
            alphas = [float(a) for a in known_alphas]
            tau0s = [float(t) for t in known_tau0s_s] if known_tau0s_s is not None else [0.0] * n_ch
        else:
            for m in range(1, n_ch):
                beac = beacons_by_channel.get(m) if beacons_by_channel else None
                cm = common_mode_by_channel.get(m) if common_mode_by_channel else None
                est = estimate_affine_clock(
                    ref=x[0],
                    target=x[m],
                    fs=fs,
                    fmin=doppler_fmin,
                    fmax=doppler_fmax,
                    block_sec=block_sec,
                    alpha_max=alpha_max,
                    beacons=beac,
                    common_mode_pair=cm,
                    null_gate_alpha=doppler_gate_alpha,
                    null_gate_surrogates=doppler_gate_surrogates,
                    seed=seed + m * 101,
                    use_gpu=use_gpu,
                )
                ests[m] = est
                alphas[m] = est.alpha
                tau0s[m] = est.tau0_s
            if known_tau0s_s is not None:
                tau0s = [float(t) for t in known_tau0s_s]
        return alphas, tau0s, ests

    alphas, tau0s, drift_estimates = _estimate_clocks(arr)

    freqs, s_two = drift_invariant_csd(
        signals=arr,
        fs=fs,
        alphas=alphas if compensate_drift else None,
        tau0s_s=tau0s if compensate_drift else None,
        nperseg=nperseg,
    )
    n_one = freqs.size
    fac = wilson_spectral_factorization(s_two, reg=reg)
    coh_sq = coherence_from_csd(s_two, n_freqs=n_one)
    gc_spec = spectral_granger_from_factor(s_two, fac, n_freqs=n_one, reg=reg)
    cgc_spec: Optional[np.ndarray] = None
    cgc_band: Optional[np.ndarray] = None
    if compute_conditional_gc:
        cgc_spec = conditional_spectral_granger_from_factor(s_two, fac, n_freqs=n_one, reg=reg)
    pdc, gpdc, dtf = pdc_gpdc_dtf_from_factor(fac, n_freqs=n_one)

    fmask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    if not np.any(fmask):
        fmask = np.ones_like(freqs, dtype=bool)
    gc_band = np.mean(gc_spec[fmask], axis=0)
    if cgc_spec is not None:
        cgc_band = np.mean(cgc_spec[fmask], axis=0)
    gpdc_sq_band = np.mean(gpdc[fmask] ** 2, axis=0)
    ndi_gc = gc_band - gc_band.T
    ndi_gpdc_sq = gpdc_sq_band - gpdc_sq_band.T

    null_res: Optional[NullBoundResult] = None
    if compute_null:
        comp = arr.copy()
        if compensate_drift:
            max_trim = 0
            dur_s = n_samples / fs
            for m in range(1, n_ch):
                if abs(alphas[m]) > 1e-15 or abs(tau0s[m]) > 1e-15:
                    comp[m] = compensate_clock_drift(comp[m], fs=fs, alpha=alphas[m], tau0_s=tau0s[m])
                    edge_s = abs(alphas[m]) * dur_s + abs(tau0s[m])
                    max_trim = max(max_trim, int(np.ceil(edge_s * fs)) + 4)
            if max_trim > 0 and n_samples - 2 * max_trim >= 2 * nperseg:
                comp = comp[:, max_trim : n_samples - max_trim]
        null_res = _compute_null_and_jackknife(
            raw_signals=arr,
            comp_signals=comp,
            estimate_clocks=(lambda x: _estimate_clocks(x)[:2]) if compensate_drift else (lambda x: (None, None)),
            fs=fs,
            nperseg=nperseg,
            band_hz=band_hz,
            gc_band_obs=gc_band,
            n_surrogates=n_surrogates,
            sig_level=sig_level,
            reg=reg,
            seed=seed,
        )

    return CausalityResult(
        freqs=freqs,
        csd=s_two,
        coherence_sq=coh_sq,
        granger_spectrum=gc_spec,
        pdc=pdc,
        gpdc=gpdc,
        dtf=dtf,
        granger_band=gc_band,
        gpdc_sq_band=gpdc_sq_band,
        ndi_granger=ndi_gc,
        ndi_gpdc_sq=ndi_gpdc_sq,
        band_hz=band_hz,
        factorization=fac,
        drift_estimates=drift_estimates,
        null_bounds=null_res,
        conditional_granger_spectrum=cgc_spec,
        conditional_granger_band=cgc_band,
    )
