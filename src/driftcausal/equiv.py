"""Exact theoretical MVAR(p) spectral causality and Wilson nonparametric parity verification."""

from __future__ import annotations

from typing import Dict

import numpy as np

from .spectral_causality import (
    conditional_spectral_granger_from_factor,
    pdc_gpdc_dtf_from_factor,
    spectral_granger_from_factor,
    wilson_spectral_factorization,
)
from .types import SpectralFactorization


def theoretical_mvar_spectrum(
    a_coefs: np.ndarray,
    sigma: np.ndarray,
    n_fft: int = 1024,
    fs: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Compute exact analytical MVAR(p) transfer matrix and two-sided CSD.

    For the stable process ``x[t] = sum_{k=1}^p A_k x[t-k] + e[t]`` with
    ``Cov(e[t]) = Sigma``, evaluates ``A(w) = I - sum_k A_k exp(-j w k)``,
    ``H(w) = A(w)^{-1}``, and ``S(w) = H(w) Sigma H(w)^H``.

    Args:
        a_coefs: Array of shape ``(p, M, M)`` containing lag coefficient
            matrices ``A_1, ..., A_p``.
        sigma: Symmetric positive-definite innovation covariance ``(M, M)``.
        n_fft: Number of two-sided FFT frequency points.
        fs: Sampling frequency in Hz.

    Returns:
        Dictionary with keys ``freqs``, ``A``, ``H``, ``S_two_sided``, and
        ``Sigma``.
    """
    a_arr = np.asarray(a_coefs, dtype=np.float64)
    sig = np.asarray(sigma, dtype=np.float64)
    if a_arr.ndim != 3 or a_arr.shape[1] != a_arr.shape[2]:
        raise ValueError("a_coefs must have shape (p, M, M).")
    order, n_ch, _ = a_arr.shape
    if sig.shape != (n_ch, n_ch):
        raise ValueError("sigma shape must match (M, M).")

    freqs_two = np.fft.fftfreq(n_fft, d=1.0)
    omega = 2.0 * np.pi * freqs_two
    eye = np.eye(n_ch, dtype=np.complex128)
    a_freq = np.broadcast_to(eye, (n_fft, n_ch, n_ch)).copy()
    for lag in range(1, order + 1):
        a_freq -= a_arr[lag - 1][None, :, :] * np.exp(-1j * omega * lag)[:, None, None]
    h_freq = np.linalg.inv(a_freq)
    s_two = h_freq @ sig @ np.conj(np.swapaxes(h_freq, -1, -2))
    freqs_one = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    return {
        "freqs": freqs_one,
        "A": a_freq,
        "H": h_freq,
        "S_two_sided": s_two,
        "Sigma": sig,
    }


def theoretical_mvar_causality(
    a_coefs: np.ndarray,
    sigma: np.ndarray,
    n_fft: int = 1024,
    fs: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Compute exact analytical spectral Granger, PDC, gPDC, and DTF for MVAR(p).

    Args:
        a_coefs: Lag coefficient matrices of shape ``(p, M, M)``.
        sigma: Innovation covariance matrix of shape ``(M, M)``.
        n_fft: Number of FFT bins.
        fs: Sampling frequency in Hz.

    Returns:
        Dictionary with keys ``freqs``, ``S_two_sided``, ``H``, ``A``,
        ``Sigma``, ``granger_spectrum``, ``pdc``, ``gpdc``, and ``dtf``.
    """
    spec = theoretical_mvar_spectrum(a_coefs=a_coefs, sigma=sigma, n_fft=n_fft, fs=fs)
    n_one = spec["freqs"].size
    fac = SpectralFactorization(
        H=spec["H"],
        Sigma=spec["Sigma"],
        A=spec["A"],
        n_iter=0,
        converged=True,
        reconstruction_error=0.0,
    )
    gc_spec = spectral_granger_from_factor(spec["S_two_sided"], fac, n_freqs=n_one, reg=0.0)
    cgc_spec = conditional_spectral_granger_from_factor(spec["S_two_sided"], fac, n_freqs=n_one, reg=0.0)
    pdc, gpdc, dtf = pdc_gpdc_dtf_from_factor(fac, n_freqs=n_one)
    return {
        **spec,
        "granger_spectrum": gc_spec,
        "conditional_granger_spectrum": cgc_spec,
        "pdc": pdc,
        "gpdc": gpdc,
        "dtf": dtf,
    }


def verify_wilson_mvar_parity(
    a_coefs: np.ndarray,
    sigma: np.ndarray,
    n_fft: int = 1024,
    fs: float = 1.0,
    tol: float = 1e-10,
) -> Dict[str, float | bool]:
    """Verify strict ``< tol`` numerical parity between Wilson and exact MVAR(p).

    Factorizes the exact theoretical MVAR(p) spectral density matrix ``S(w)``
    using Wilson's nonparametric algorithm (without providing ``a_coefs`` or
    ``sigma``) and compares the recovered ``H(w)``, ``Sigma``, ``S(w)``,
    spectral Granger causality, PDC, gPDC, and DTF against analytical truth.

    Args:
        a_coefs: Lag coefficient matrices of shape ``(p, M, M)``.
        sigma: Innovation covariance matrix of shape ``(M, M)``.
        n_fft: Number of FFT bins.
        fs: Sampling frequency in Hz.
        tol: Strict maximum absolute error threshold (default ``1e-10``).

    Returns:
        Dictionary of maximum absolute errors across every spectral quantity
        and a boolean ``passed`` flag.
    """
    exact = theoretical_mvar_causality(a_coefs=a_coefs, sigma=sigma, n_fft=n_fft, fs=fs)
    n_one = exact["freqs"].size
    fac_w = wilson_spectral_factorization(exact["S_two_sided"], max_iter=120, tol=1e-13, reg=0.0)
    gc_w = spectral_granger_from_factor(exact["S_two_sided"], fac_w, n_freqs=n_one, reg=0.0)
    cgc_w = conditional_spectral_granger_from_factor(exact["S_two_sided"], fac_w, n_freqs=n_one, reg=0.0)
    pdc_w, gpdc_w, dtf_w = pdc_gpdc_dtf_from_factor(fac_w, n_freqs=n_one)

    metrics = {
        "max_abs_err_S": fac_w.reconstruction_error,
        "max_abs_err_H": float(np.max(np.abs(fac_w.H - exact["H"]))),
        "max_abs_err_Sigma": float(np.max(np.abs(fac_w.Sigma - exact["Sigma"]))),
        "max_abs_err_granger": float(np.max(np.abs(gc_w - exact["granger_spectrum"]))),
        "max_abs_err_cond_granger": float(np.max(np.abs(cgc_w - exact["conditional_granger_spectrum"]))),
        "max_abs_err_pdc": float(np.max(np.abs(pdc_w - exact["pdc"]))),
        "max_abs_err_gpdc": float(np.max(np.abs(gpdc_w - exact["gpdc"]))),
        "max_abs_err_dtf": float(np.max(np.abs(dtf_w - exact["dtf"]))),
        "wilson_iterations": int(fac_w.n_iter),
    }
    max_all = max(
        metrics["max_abs_err_S"],
        metrics["max_abs_err_H"],
        metrics["max_abs_err_Sigma"],
        metrics["max_abs_err_granger"],
        metrics["max_abs_err_cond_granger"],
        metrics["max_abs_err_pdc"],
        metrics["max_abs_err_gpdc"],
        metrics["max_abs_err_dtf"],
    )
    metrics["max_abs_err_overall"] = float(max_all)
    metrics["passed"] = bool(max_all < tol and fac_w.converged)
    return metrics
