# Tutorial

## 1. Diagnosing Spurious Causality Risk (Theorem 1)

```python
import numpy as np
from driftcausal import compute_spurious_causality_bound

freqs = np.linspace(0.5, 10.0, 20)
bound = compute_spurious_causality_bound(
    freqs=freqs,
    coherence_sq=0.85,
    alpha=150e-6,
    tau0_s=0.22,
    duration_s=480.0,
    phys_delay_s=0.20,
    n_samples=24000,
)
print("Crossover fraction:", bound.crossover_fraction)
print("Reversal false-positive probability:", bound.reversal_false_positive_prob)
```

## 2. Drift-Invariant Spectral Causality on Real ECG-PPG Data

```python
import numpy as np
from driftcausal import (
    apply_clock_drift,
    compute_drift_invariant_causality,
    load_bidmc_sample,
)

sample = load_bidmc_sample()
fs = float(sample["fs_hz"])
ecg = sample["ecg_env"][0]
ppg_async = apply_clock_drift(sample["ppg"][0], fs=fs, alpha=150e-6, tau0_s=0.0)

res = compute_drift_invariant_causality(
    np.vstack([ecg, ppg_async]),
    fs=fs,
    band_hz=(0.5, 10.0),
    compensate_drift=True,
    compute_null=True,
    n_surrogates=40,
)
print("Estimated drift (ppm):", res.drift_estimates[1].alpha_ppm)
print("DI-Granger NDI (ECG -> PPG):", res.ndi_granger[1, 0])
print("95% Jackknife CI:", res.null_bounds.ndi_ci_low[1, 0], res.null_bounds.ndi_ci_high[1, 0])
```
