"""Analytical Theorem 1 bounds for clock-drift coherence collapse and spurious causality."""

from __future__ import annotations

import numpy as np
from scipy import stats

from .types import SpuriousCausalityBound


def sinc_coherence_attenuation(
    alpha: float,
    freqs: np.ndarray,
    duration_s: float,
    block_sec: float = 0.0,
) -> np.ndarray:
    """Compute exact Doppler coherence attenuation ``sinc^2(alpha * f * T)``.

    Under affine clock drift ``y_2(t) = x_2((1 + alpha) * t + tau_0)`` averaged
    uniformly over observation horizon ``[0, T]``, the empirical cross-spectral
    density is attenuated by ``sinc(alpha * f * T) = sin(pi * alpha * f * T) /
    (pi * alpha * f * T)``, reducing magnitude-squared coherence by
    ``sinc^2(alpha * f * T)``. When ``block_sec > 0``, also includes the
    finite-block intra-segment factor ``sinc^2(alpha * f * block_sec)``.

    Args:
        alpha: Relative crystal frequency skew (dimensionless, e.g., ``150e-6``
            for 150 ppm).
        freqs: One-sided frequency grid in Hz.
        duration_s: Total recording duration ``T`` in seconds.
        block_sec: Optional Welch segment duration ``L_b`` in seconds to
            include the intra-block Doppler factor (default ``0.0``).

    Returns:
        Array of coherence attenuation factors in ``[0, 1]`` with the same
        shape as ``freqs``.
    """
    freqs_arr = np.asarray(freqs, dtype=np.float64)
    if duration_s <= 0.0:
        raise ValueError("duration_s must be strictly positive.")
    if block_sec < 0.0:
        raise ValueError("block_sec must be non-negative.")
    arg = alpha * freqs_arr * duration_s
    # numpy.sinc(u) computes sin(pi * u) / (pi * u)
    att = np.sinc(arg) ** 2
    if block_sec > 0.0:
        att = att * (np.sinc(alpha * freqs_arr * block_sec) ** 2)
    return att


def spurious_causality_upper_bound(
    coherence_sq: np.ndarray | float,
    alpha: float,
    freqs: np.ndarray,
    duration_s: float,
) -> np.ndarray:
    """Integrand of the Theorem 1 (iv) bound on time-domain Granger causality.

    Returns ``-ln(1 - gamma_{12}^2(f) * sinc^2(alpha * f * T))``. Its average
    over the full band ``[0, f_s / 2]`` bounds ``F_{1->2} + F_{2->1}`` computed
    from the drifted recording (Geweke 1982).

    Warning: the values are NOT a frequency-wise bound. Spectral Granger
    causality at a single frequency can exceed them, because Geweke's
    instantaneous term may be negative at individual frequencies.

    Args:
        coherence_sq: True squared coherence ``gamma_{12}^2(f)`` in ``[0, 1)``.
        alpha: Relative crystal frequency skew (dimensionless).
        freqs: Frequency grid in Hz.
        duration_s: Recording duration in seconds.

    Returns:
        Integrand in nats at each frequency; average it over the full band to
        obtain the bound.
    """
    coh_arr = np.asarray(coherence_sq, dtype=np.float64)
    if np.any(coh_arr < 0.0) or np.any(coh_arr >= 1.0):
        raise ValueError("coherence_sq must lie in [0, 1).")
    att = sinc_coherence_attenuation(alpha=alpha, freqs=freqs, duration_s=duration_s)
    obs_coh = np.clip(coh_arr * att, 0.0, 1.0 - 1e-15)
    return -np.log(1.0 - obs_coh)


def lag_crossover_fraction(
    tau0_s: float,
    alpha: float,
    duration_s: float,
    phys_delay_s: float,
) -> float:
    """Compute fraction of ``[0, T]`` where clock advance exceeds physiological delay.

    For a strictly unidirectional system ``X -> Y`` with physical transmission
    latency ``delta_phys > 0`` and remote clock trajectory
    ``tau(t) = tau0_s + alpha * t``, the apparent lag is negative whenever
    ``tau(t) > delta_phys``. A fraction of 0 implies no reversed link
    (Theorem 1 (ii)); a fraction of 1 implies a reversed link (Theorem 1
    (iii)); intermediate values do not determine the sign of the net direction.

    Args:
        tau0_s: Initial clock offset in seconds.
        alpha: Relative crystal frequency skew (dimensionless).
        duration_s: Total recording duration ``T`` in seconds.
        phys_delay_s: True positive physiological delay ``delta_phys`` in seconds.

    Returns:
        Fraction in ``[0.0, 1.0]`` of the recording in the reversed-causality
        regime ``tau(t) > phys_delay_s``.
    """
    if duration_s <= 0.0:
        raise ValueError("duration_s must be strictly positive.")
    t_start = tau0_s
    t_end = tau0_s + alpha * duration_s
    if abs(alpha) < 1e-15:
        return 1.0 if t_start > phys_delay_s else 0.0
    t_cross = (phys_delay_s - tau0_s) / alpha
    if alpha > 0.0:
        if t_cross <= 0.0:
            return 1.0
        if t_cross >= duration_s:
            return 0.0
        return float((duration_s - t_cross) / duration_s)
    # alpha < 0: tau(t) decreases over time
    if t_cross <= 0.0:
        return 0.0
    if t_cross >= duration_s:
        return 1.0
    return float(t_cross / duration_s)


def false_positive_reversal_prob(
    n_samples: int,
    spurious_gc: float,
    var_order: int = 10,
    sig_level: float = 0.05,
) -> float:
    """Compute asymptotic false-positive probability for spurious reversed causality.

    Under a non-zero population spurious Granger causality ``I_{Y->X} > 0``,
    the likelihood-ratio test statistic ``T_GC = n_samples * I_hat_{Y->X}``
    follows a noncentral chi-square distribution with ``var_order`` degrees of
    freedom and noncentrality parameter ``lambda_nc = n_samples * spurious_gc``.

    Args:
        n_samples: Effective sample size ``N``.
        spurious_gc: Population spurious reversed Granger causality in nats.
        var_order: Autoregressive lag order ``p`` (degrees of freedom).
        sig_level: Nominal Type-I error rate in ``(0, 1)``.

    Returns:
        Analytical probability of falsely rejecting ``H_0: Y -/-> X``.
    """
    if n_samples <= 0 or var_order <= 0:
        raise ValueError("n_samples and var_order must be positive integers.")
    if not (0.0 < sig_level < 1.0):
        raise ValueError("sig_level must lie strictly in (0, 1).")
    crit = float(stats.chi2.ppf(1.0 - sig_level, df=var_order))
    nc = max(float(n_samples) * max(float(spurious_gc), 0.0), 0.0)
    if nc == 0.0:
        return float(sig_level)
    return float(stats.ncx2.sf(crit, df=var_order, nc=nc))


def compute_spurious_causality_bound(
    freqs: np.ndarray,
    coherence_sq: np.ndarray | float,
    alpha: float,
    tau0_s: float,
    duration_s: float,
    phys_delay_s: float,
    n_samples: int,
    var_order: int = 10,
    sig_level: float = 0.05,
) -> SpuriousCausalityBound:
    """Evaluate drift attenuation, crossover fraction and a heuristic test power.

    Note: ``spurious_gc_upper_bound`` is the integrand of a band-integrated
    bound, not a frequency-wise bound (see
    :func:`spurious_causality_upper_bound`). The noncentral chi-square
    reversal probability is a local-alternative approximation for a constant
    offset with full crossover (``crossover_fraction == 1``, ``alpha == 0``)
    and a rough heuristic otherwise; it is not part of the published theorem.

    Args:
        freqs: One-sided frequency grid in Hz.
        coherence_sq: True magnitude-squared coherence over ``freqs``.
        alpha: Relative crystal frequency skew (dimensionless).
        tau0_s: Startup clock offset in seconds.
        duration_s: Observation horizon in seconds.
        phys_delay_s: True physiological delay ``delta_phys`` in seconds.
        n_samples: Effective number of time-domain samples ``N``.
        var_order: VAR order for chi-square false-positive calculation.
        sig_level: Nominal significance level.

    Returns:
        A populated :class:`SpuriousCausalityBound` dataclass.
    """
    freqs_arr = np.asarray(freqs, dtype=np.float64)
    coh_arr = np.broadcast_to(np.asarray(coherence_sq, dtype=np.float64), freqs_arr.shape)
    att = sinc_coherence_attenuation(alpha=alpha, freqs=freqs_arr, duration_s=duration_s)
    obs_coh = np.clip(coh_arr * att, 0.0, 1.0 - 1e-15)
    gc_ub = -np.log(1.0 - obs_coh)
    frac = lag_crossover_fraction(
        tau0_s=tau0_s,
        alpha=alpha,
        duration_s=duration_s,
        phys_delay_s=phys_delay_s,
    )
    # Effective band-averaged spurious reversed GC scales with crossover fraction
    eff_spurious_gc = float(np.mean(gc_ub)) * frac
    fp_prob = false_positive_reversal_prob(
        n_samples=n_samples,
        spurious_gc=eff_spurious_gc,
        var_order=var_order,
        sig_level=sig_level,
    )
    return SpuriousCausalityBound(
        freqs=freqs_arr,
        sinc_attenuation_sq=att,
        observed_coherence_sq=obs_coh,
        spurious_gc_upper_bound=gc_ub,
        crossover_fraction=frac,
        reversal_false_positive_prob=fp_prob,
    )
