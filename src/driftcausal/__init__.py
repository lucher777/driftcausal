"""driftcausal: Clock-drift-invariant nonparametric spectral causality and bounds."""

from __future__ import annotations

from .bounds import (
    compute_spurious_causality_bound,
    false_positive_reversal_prob,
    lag_crossover_fraction,
    sinc_coherence_attenuation,
    spurious_causality_upper_bound,
)
from .datasets import (
    load_bidmc_sample,
    mvar_bivariate_params,
    mvar_chain_3node_params,
    mvar_network_4node_params,
    simulate_mvar,
)
from .drift import (
    apply_clock_drift,
    compensate_clock_drift,
    drift_invariant_csd,
    estimate_affine_clock,
    estimate_affine_clock_beacons_only,
    estimate_drift_doppler,
    estimate_offset_from_beacons,
    estimate_offset_from_common_mode,
    doppler_significance_test,
)
from .equiv import (
    theoretical_mvar_causality,
    theoretical_mvar_spectrum,
    verify_wilson_mvar_parity,
)
from .spectral_causality import (
    coherence_from_csd,
    compute_drift_invariant_causality,
    conditional_spectral_granger_from_factor,
    parametric_var_granger,
    pdc_gpdc_dtf_from_factor,
    spectral_granger_from_factor,
    wilson_spectral_factorization,
)
from .transfer_entropy import (
    drift_invariant_transfer_entropy,
    gaussian_copula_te,
)
from .types import (
    CausalityResult,
    DriftEstimate,
    NullBoundResult,
    SpectralFactorization,
    SpuriousCausalityBound,
    TransferEntropyResult,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "CausalityResult",
    "DriftEstimate",
    "NullBoundResult",
    "SpectralFactorization",
    "SpuriousCausalityBound",
    "TransferEntropyResult",
    "apply_clock_drift",
    "coherence_from_csd",
    "compensate_clock_drift",
    "compute_drift_invariant_causality",
    "compute_spurious_causality_bound",
    "conditional_spectral_granger_from_factor",
    "drift_invariant_csd",
    "drift_invariant_transfer_entropy",
    "estimate_affine_clock",
    "estimate_affine_clock_beacons_only",
    "estimate_drift_doppler",
    "estimate_offset_from_beacons",
    "estimate_offset_from_common_mode",
    "false_positive_reversal_prob",
    "gaussian_copula_te",
    "lag_crossover_fraction",
    "load_bidmc_sample",
    "mvar_bivariate_params",
    "mvar_chain_3node_params",
    "mvar_network_4node_params",
    "parametric_var_granger",
    "pdc_gpdc_dtf_from_factor",
    "simulate_mvar",
    "sinc_coherence_attenuation",
    "spectral_granger_from_factor",
    "spurious_causality_upper_bound",
    "doppler_significance_test",
    "theoretical_mvar_causality",
    "theoretical_mvar_spectrum",
    "verify_wilson_mvar_parity",
    "wilson_spectral_factorization",
]
