"""Bundled real physiological datasets and canonical coupled MVAR benchmarks."""

from __future__ import annotations

from importlib import resources
from typing import Dict, Tuple

import numpy as np


def load_bidmc_sample() -> Dict[str, np.ndarray | float]:
    """Load the bundled multi-subject PhysioNet BIDMC cardiorespiratory slice.

    Contains three real ICU patient recordings (``bidmc_02``, ``bidmc_11``,
    ``bidmc_13``) resampled to 25 Hz over 360 seconds with synchronized
    high-pass filtered ECG QRS envelope (``ecg_env``), photoplethysmography
    (``ppg``), and impedance respiration (``resp``) channels.

    Returns:
        Dictionary with keys ``ecg_env`` (shape ``(3, 9000)``), ``ppg``
        (shape ``(3, 9000)``), ``resp`` (shape ``(3, 9000)``), ``fs_hz``
        (float ``25.0``), ``duration_s`` (float ``360.0``), and
        ``subject_ids`` (array of strings).
    """
    data_ref = resources.files("driftcausal.data").joinpath("bidmc_cardiorespiratory_slice.npz")
    with resources.as_file(data_ref) as path:
        with np.load(path, allow_pickle=False) as npz:
            return {
                "ecg_env": npz["ecg_env"].astype(np.float64),
                "ppg": npz["ppg"].astype(np.float64),
                "resp": npz["resp"].astype(np.float64),
                "fs_hz": float(npz["fs_hz"]),
                "duration_s": float(npz["duration_s"]),
                "subject_ids": npz["subject_ids"].astype(str),
            }


def mvar_bivariate_params(
    coupling: float = 0.60,
    delay_lag: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return a strictly unidirectional bivariate MVAR system ``X_0 -> X_1``.

    Args:
        coupling: Directed coupling strength from channel 0 to channel 1.
        delay_lag: Causal lag in samples (``>= 1``).

    Returns:
        Tuple ``(a_coefs, sigma)`` with ``a_coefs`` of shape ``(p, 2, 2)`` and
        ``sigma`` of shape ``(2, 2)``.
    """
    if delay_lag < 1:
        raise ValueError("delay_lag must be >= 1.")
    order = max(2, delay_lag)
    a_coefs = np.zeros((order, 2, 2), dtype=np.float64)
    a_coefs[0] = np.array([[0.65, 0.0], [0.0, 0.55]], dtype=np.float64)
    a_coefs[1] = np.array([[-0.25, 0.0], [0.0, -0.20]], dtype=np.float64)
    a_coefs[delay_lag - 1, 1, 0] += float(coupling)
    sigma = np.array([[1.0, 0.0], [0.0, 0.36]], dtype=np.float64)
    return a_coefs, sigma


def mvar_chain_3node_params() -> Tuple[np.ndarray, np.ndarray]:
    """Return a canonical 3-node unidirectional chain ``X_0 -> X_1 -> X_2``.

    Direct edges exist only for ``0 -> 1`` (lag 2) and ``1 -> 2`` (lag 2),
    providing a clean benchmark for testing direct gPDC selectivity (zero
    direct ``0 -> 2`` and zero reversed links).

    Returns:
        Tuple ``(a_coefs, sigma)`` with shapes ``(3, 3, 3)`` and ``(3, 3)``.
    """
    a_coefs = np.zeros((3, 3, 3), dtype=np.float64)
    a_coefs[0] = np.diag([0.65, 0.55, 0.50])
    a_coefs[1] = np.array(
        [
            [-0.25, 0.00, 0.00],
            [0.55, -0.20, 0.00],
            [0.00, 0.55, -0.20],
        ],
        dtype=np.float64,
    )
    a_coefs[2] = np.diag([0.05, 0.04, 0.04])
    sigma = np.diag([1.0, 0.40, 0.40])
    return a_coefs, sigma


def mvar_network_4node_params() -> Tuple[np.ndarray, np.ndarray]:
    """Return a 4-node directed acyclic MVAR(2) network.

    True directed edges are ``0 -> 1``, ``0 -> 2``, ``1 -> 3``, and ``2 -> 3``.
    All reversed edges and ``1 <-> 2`` are strictly zero.

    Returns:
        Tuple ``(a_coefs, sigma)`` with shapes ``(2, 4, 4)`` and ``(4, 4)``.
    """
    a_coefs = np.zeros((2, 4, 4), dtype=np.float64)
    a_coefs[0] = np.diag([0.62, 0.54, 0.50, 0.48])
    a_coefs[1] = np.array(
        [
            [-0.24, 0.00, 0.00, 0.00],
            [0.50, -0.20, 0.00, 0.00],
            [0.45, 0.00, -0.22, 0.00],
            [0.00, 0.42, 0.38, -0.18],
        ],
        dtype=np.float64,
    )
    sigma = np.diag([1.0, 0.45, 0.45, 0.40])
    return a_coefs, sigma


def simulate_mvar(
    a_coefs: np.ndarray,
    sigma: np.ndarray,
    n_samples: int,
    burn_in: int = 500,
    seed: int = 0,
) -> np.ndarray:
    """Simulate a realization of a stationary MVAR(p) process.

    Args:
        a_coefs: Lag coefficient matrices of shape ``(p, M, M)``.
        sigma: Symmetric positive-definite innovation covariance ``(M, M)``.
        n_samples: Number of post-burn-in output samples ``N``.
        burn_in: Number of initial samples discarded to reach stationarity.
        seed: Random number generator seed.

    Returns:
        Simulated multivariate array of shape ``(M, n_samples)``.
    """
    a_arr = np.asarray(a_coefs, dtype=np.float64)
    sig = np.asarray(sigma, dtype=np.float64)
    order, n_ch, _ = a_arr.shape
    total = n_samples + burn_in + order
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(sig)
    innov = rng.standard_normal((total, n_ch)) @ chol.T
    x = np.zeros((total, n_ch), dtype=np.float64)
    for t in range(order, total):
        val = innov[t].copy()
        for lag in range(1, order + 1):
            val += a_arr[lag - 1] @ x[t - lag]
        x[t] = val
    return x[burn_in + order :].T
