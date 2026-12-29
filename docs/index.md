# driftcausal Documentation

`driftcausal` provides exact, drift-invariant nonparametric spectral causality estimators (`DI-PDC`, `DI-Granger`, `DI-DTF`), drift-invariant Gaussian-copula Transfer Entropy (`DI-TE`), and closed-form Theorem 1 spurious-causality bounds for asynchronous multimodal physiological and sensor recordings.

## Core Capabilities

- **Lag-Invariant Coherent Broadband Doppler Estimation (`estimate_drift_doppler`)**: Recovers relative crystal oscillator skew $\alpha$ without beat detection or phase unwrapping, invariant to arbitrary startup offsets $\tau_0$ and physiological delays $\delta_{\mathrm{phys}}$.
- **Wilson (1972) Nonparametric Spectral Factorization (`wilson_spectral_factorization`)**: Quadratic Newton factorization matching analytical MVAR($p$) spectra to $< 10^{-13}$.
- **Drift-Invariant PDC, gPDC, DTF & Spectral Granger (`compute_drift_invariant_causality`)**: Eliminates sinc Doppler coherence collapse and spurious causal reversals across wearable crystal drift regimes.
- **Theorem 1 Analytical Bounds (`compute_spurious_causality_bound`)**: Evaluates $\mathrm{sinc}^2(\alpha f T)$ coherence attenuation, the lag-crossover fraction, the integrand of the band-integrated Granger bound (not a frequency-wise bound), and a heuristic noncentral $\chi^2$ reversal probability.
- **Theorem 3 Selection-Aware Surrogate Test & Block-Jackknife CIs (`compute_null=True`)**: Repeats the skew search on every circular-shift surrogate. Under the global null of no coupling, comparing the per-link p-values with `sig_level / (M * (M - 1))` controls the family-wise error rate. The test does not establish direction. Jackknife intervals are conditional on the estimated skew.
