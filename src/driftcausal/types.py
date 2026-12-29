"""Core typed result structures for drift-invariant spectral causality."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class DriftEstimate:
    """Estimated affine clock skew and offset between two sensor channels.

    Models remote channel timing relative to the reference channel as
    ``y(t) = x((1 + alpha) * t + tau0_s)``.

    Attributes:
        alpha: Estimated relative crystal frequency skew (dimensionless;
            multiply by ``1e6`` for parts per million).
        alpha_ppm: Estimated relative crystal frequency skew in ppm.
        tau0_s: Estimated initial clock offset in seconds (``0.0`` when
            running pure blind Doppler slope estimation without anchors).
        alpha_se: Asymptotic standard error of ``alpha`` (dimensionless).
        tau0_se_s: Asymptotic standard error of ``tau0_s`` in seconds.
        peak_coherence_score: Peak value of the coherent Doppler objective.
        zero_drift_score: Value of the coherent Doppler objective at
            ``alpha = 0``.
        coherence_gain: Ratio ``peak_coherence_score / max(zero_drift_score, eps)``.
        method: Estimator identifier string.
    """

    alpha: float
    alpha_ppm: float
    tau0_s: float
    alpha_se: float
    tau0_se_s: float
    peak_coherence_score: float
    zero_drift_score: float
    coherence_gain: float
    method: str = "coherent_doppler"


@dataclass(frozen=True)
class SpectralFactorization:
    """Result of Wilson (1972) nonparametric spectral matrix factorization.

    Satisfies ``S(w) = H(w) @ Sigma @ H(w)^H`` with minimum-phase causal
    monic transfer matrix ``H(w)`` and real symmetric positive-definite
    innovation covariance ``Sigma``.

    Attributes:
        H: Two-sided transfer function array of shape ``(n_fft, M, M)``.
        Sigma: Innovation covariance matrix of shape ``(M, M)``.
        A: Inverse transfer matrix ``H(w)^{-1}`` of shape ``(n_fft, M, M)``.
        n_iter: Number of Wilson Newton iterations executed.
        converged: Whether the iteration met the requested tolerance.
        reconstruction_error: Maximum absolute reconstruction error
            ``max |H Sigma H^H - S|``.
    """

    H: np.ndarray
    Sigma: np.ndarray
    A: np.ndarray
    n_iter: int
    converged: bool
    reconstruction_error: float


@dataclass(frozen=True)
class NullBoundResult:
    """Selection-aware circular-shift null thresholds and jackknife NDI intervals.

    Attributes:
        gc_threshold: Upper ``(1 - sig_level)`` null threshold matrix of shape
            ``(M, M)`` for band-averaged spectral Granger causality.
        gpdc_sq_threshold: Upper ``(1 - sig_level)`` null threshold matrix of
            shape ``(M, M)`` for band-averaged squared generalized PDC.
        ndi_ci_low: Lower confidence bound matrix of shape ``(M, M)`` for the
            net directional index ``NDI[i, j] = GC[j->i] - GC[i->j]``.
        ndi_ci_high: Upper confidence bound matrix of shape ``(M, M)`` for NDI.
        p_values_gc: Surrogate rank p-value matrix of shape ``(M, M)`` for
            ``j -> i`` causality, not adjusted for the number of links.
        sig_level: Nominal per-link significance level.
    """

    gc_threshold: np.ndarray
    gpdc_sq_threshold: np.ndarray
    ndi_ci_low: np.ndarray
    ndi_ci_high: np.ndarray
    p_values_gc: np.ndarray
    sig_level: float


@dataclass(frozen=True)
class CausalityResult:
    """Full spectral causality analysis result for an M-channel recording.

    All directed matrices follow the standard convention ``entry[i, j]``
    representing causal flow from source channel ``j`` to target channel ``i``
    (``j -> i``).

    Attributes:
        freqs: One-sided frequency grid in Hz of shape ``(n_freqs,)``.
        csd: Two-sided Hermitian cross-spectral density of shape
            ``(n_fft, M, M)``.
        coherence_sq: Magnitude-squared coherence of shape
            ``(n_freqs, M, M)``.
        granger_spectrum: Spectral Granger causality ``I_{j->i}(f)`` of shape
            ``(n_freqs, M, M)``.
        pdc: Partial Directed Coherence ``PDC_{j->i}(f)`` of shape
            ``(n_freqs, M, M)``.
        gpdc: Generalized PDC ``gPDC_{j->i}(f)`` of shape ``(n_freqs, M, M)``.
        dtf: Directed Transfer Function ``DTF_{j->i}(f)`` of shape
            ``(n_freqs, M, M)``.
        granger_band: Band-averaged spectral Granger matrix ``(M, M)``.
        gpdc_sq_band: Band-averaged squared gPDC matrix ``(M, M)``.
        ndi_granger: Net Directional Index ``granger_band[i, j] - granger_band[j, i]``.
        ndi_gpdc_sq: Net Directional Index ``gpdc_sq_band[i, j] - gpdc_sq_band[j, i]``.
        band_hz: Frequency integration band ``(fmin, fmax)`` in Hz.
        factorization: Underlying Wilson spectral factorization object.
        drift_estimates: Per-channel clock drift estimates relative to channel 0.
        null_bounds: Optional null threshold and confidence interval object.
    """

    freqs: np.ndarray
    csd: np.ndarray
    coherence_sq: np.ndarray
    granger_spectrum: np.ndarray
    pdc: np.ndarray
    gpdc: np.ndarray
    dtf: np.ndarray
    granger_band: np.ndarray
    gpdc_sq_band: np.ndarray
    ndi_granger: np.ndarray
    ndi_gpdc_sq: np.ndarray
    band_hz: Tuple[float, float]
    factorization: SpectralFactorization
    drift_estimates: Dict[int, DriftEstimate] = field(default_factory=dict)
    null_bounds: Optional[NullBoundResult] = None
    conditional_granger_spectrum: Optional[np.ndarray] = None
    conditional_granger_band: Optional[np.ndarray] = None


@dataclass(frozen=True)
class SpuriousCausalityBound:
    """Analytical Theorem 1 coherence-collapse and spurious-causality bounds.

    Attributes:
        freqs: Frequency grid in Hz.
        sinc_attenuation_sq: Exact Doppler coherence attenuation factor
            ``sinc^2(alpha * f * T)``.
        observed_coherence_sq: Predicted naive coherence
            ``gamma_true^2(f) * sinc^2(alpha * f * T)``.
        spurious_gc_upper_bound: ``-ln(1 - gamma_obs^2(f))``. Its average over the
            full band bounds the summed time-domain Granger causality of the
            drifted recording; it is not a bound at individual frequencies.
        crossover_fraction: Fraction of the observation horizon ``[0, T]``
            during which relative clock lag exceeds physiological delay
            ``tau(t) > delta_phys``.
        reversal_false_positive_prob: Heuristic noncentral chi-square false
            positive probability for the reversed causal link ``Y -> X``.
    """

    freqs: np.ndarray
    sinc_attenuation_sq: np.ndarray
    observed_coherence_sq: np.ndarray
    spurious_gc_upper_bound: np.ndarray
    crossover_fraction: float
    reversal_false_positive_prob: float


@dataclass(frozen=True)
class TransferEntropyResult:
    """Drift-invariant Gaussian-copula Transfer Entropy result.

    Attributes:
        te_forward: Transfer entropy ``TE(X -> Y)`` in nats.
        te_reverse: Transfer entropy ``TE(Y -> X)`` in nats.
        ndi_te: Net directional transfer entropy ``te_forward - te_reverse``.
        p_forward: Surrogate p-value for ``X -> Y``.
        p_reverse: Surrogate p-value for ``Y -> X``.
        drift_estimate: Optional clock drift estimate applied before TE.
    """

    te_forward: float
    te_reverse: float
    ndi_te: float
    p_forward: float
    p_reverse: float
    drift_estimate: Optional[DriftEstimate] = None
