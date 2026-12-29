# driftcausal

**Clock-Drift- and Offset-Corrected Spectral Granger Causality and Partial Directed Coherence for Asynchronous Physiological Recordings**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

`driftcausal` is a lightweight Python library implementing **Drift-Invariant Nonparametric Spectral Factorization and Partial Directed Coherence (`DI-PDC`)**, **Drift-Invariant Spectral Granger Causality (`DI-Granger`)**, **Drift-Invariant Gaussian-Copula Transfer Entropy (`DI-TE`)**, and closed-form expressions for drift-induced coherence loss for asynchronous wearable and multimodal physiological sensors.

## Why `driftcausal`?

Consumer-grade wearable crystal oscillators (e.g., chest ECG patches paired with wrist PPG sensors) exhibit uncompensated frequency skews of $\alpha \in [20, 200]\text{ ppm}$ atop cold-start Bluetooth offsets $\tau_0$. Under an affine clock mismatch $\tau(t) = \tau_0 + \alpha t$, standard stationary Granger causality, PDC, DTF, and Transfer Entropy are affected in two distinct ways:

1. **Sinc Doppler Coherence Collapse (Theorem 1):** Cross-spectral coherence attenuates by $\mathrm{sinc}^2(\alpha f T)$, collapsing sensitivity at cardiac harmonics and multi-minute horizons.
2. **Offset-Driven Reversal:** If the clock advance $\tau(t)$ stays below the transmission latency $\delta_{\mathrm{phys}}$ throughout the recording, no reversed link appears; if it exceeds the latency throughout, a unidirectional link (e.g., $\text{ECG} \to \text{PPG}$) acquires a spurious reversed component. In practice this is governed mainly by the net offset, not by the skew.

`driftcausal` corrects both effects without beat detection. Skew is estimated from the waveforms; the offset is **not** identifiable from them and needs timestamps (beacons):
- Estimates relative skew $\hat{\alpha}$ via **Lag-Invariant Broadband Cross-Spectral Doppler Maximization** ($O(T^{-3/2})$ rate, invariant to unknown $\tau_0$ and $\delta_{\mathrm{phys}}$), with an optional circular-shift significance gate (`doppler_significance_test`) to prevent post-selection false positives on uncoupled nulls.
- Optionally fuses sparse jittered BLE beacons (`estimate_offset_from_beacons`) or a common-mode reference (`estimate_offset_from_common_mode`) to pin $\hat{\tau}_0$, and includes fair beacon-only baselines (`estimate_affine_clock_beacons_only`: OLS, Huber, Theil-Sen).
- Constructs the exact fractional-time-warped cross-spectral matrix $\hat{\mathbf{S}}_{\mathrm{DI}}(f)$ and factorizes it via **Wilson (1972) quadratic Newton spectral factorization** (`< 1e-13` exact analytical MVAR parity), supporting both pairwise and Geweke (1984) multivariate conditional spectral Granger causality (`conditional_spectral_granger_from_factor`).
- Tests coupling with circular-shift surrogates that repeat the skew search on every surrogate (`compute_null=True`, Theorem 3). P-values are per link; divide the level by $M(M-1)$ for family-wise control. The test is of independence, not of direction. Block-jackknife confidence intervals for the Net Directional Index (NDI) are conditional on the estimated skew.

## Quickstart

```python
import numpy as np
from driftcausal import (
    apply_clock_drift,
    compute_drift_invariant_causality,
    load_bidmc_sample,
)

data = load_bidmc_sample()
fs = float(data["fs_hz"])
ecg = data["ecg_env"][0]
ppg_drifted = apply_clock_drift(data["ppg"][0], fs=fs, alpha=150e-6, tau0_s=0.0)

res = compute_drift_invariant_causality(
    np.vstack([ecg, ppg_drifted]),
    fs=fs,
    band_hz=(0.5, 10.0),
    compensate_drift=True,
    doppler_fmin=0.7,
    doppler_fmax=10.0,
)
print(f"Estimated drift: {res.drift_estimates[1].alpha_ppm:+.2f} ppm")
print(f"DI-Granger NDI (ECG -> PPG): {res.ndi_granger[1, 0]:+.3f} nats")
print(f"DI-gPDC^2 (ECG -> PPG vs PPG -> ECG): {res.gpdc_sq_band[1, 0]:.3f} vs {res.gpdc_sq_band[0, 1]:.3f}")
```

## CLI Usage

```bash
python -m driftcausal.cli parity
python -m driftcausal.cli bound --alpha-ppm 150 --duration-s 480 --phys-delay-ms 200
python -m driftcausal.cli demo --alpha-ppm 150 --subject-idx 0
```

## Citation

See [`CITATION.cff`](CITATION.cff) for citation metadata.
