# API Reference

## Drift Estimation & Warping (`driftcausal.drift`)

- `apply_clock_drift(x, fs, alpha, tau0_s=0.0)`
- `compensate_clock_drift(y, fs, alpha, tau0_s=0.0)`
- `estimate_drift_doppler(ref, target, fs, fmin=0.5, fmax=None, block_sec=None, alpha_max=300e-6, n_grid=241, use_gpu=False)`
- `doppler_significance_test(ref, target, fs, ..., n_surrogates=39, gate_alpha=0.05)`
- `estimate_affine_clock(ref, target, fs, ..., beacons=None, common_mode_pair=None, null_gate_alpha=None)`
- `estimate_affine_clock_beacons_only(beacon_times_s, beacon_offsets_s, method="huber")`
- `estimate_offset_from_beacons(beacon_times_s, beacon_offsets_s, alpha_fixed)`
- `estimate_offset_from_common_mode(ref_common, target_common, fs, alpha_fixed)`
- `drift_invariant_csd(signals, fs, alphas=None, tau0s_s=None, nperseg=512)`

## Spectral Factorization & Causality (`driftcausal.spectral_causality`)

- `wilson_spectral_factorization(s_two_sided, max_iter=120, tol=1e-12, reg=0.0)`
- `spectral_granger_from_factor(s_two_sided, factorization, n_freqs, reg=1e-9)`
- `conditional_spectral_granger_from_factor(s_two_sided, factorization, n_freqs, reg=1e-9)`
- `pdc_gpdc_dtf_from_factor(factorization, n_freqs)`
- `parametric_var_granger(signals, fs, order=10, n_fft=512, band_hz=None)`
- `compute_drift_invariant_causality(signals, fs, ..., compute_null=False, n_surrogates=40, sig_level=0.05, doppler_gate_alpha=None, compute_conditional_gc=False)`
  - `compute_null=True` repeats the skew search on every surrogate, so run time grows with `n_surrogates`. P-values are per link and unadjusted.

## Analytical Bounds (`driftcausal.bounds`)

- `sinc_coherence_attenuation(alpha, freqs, duration_s, block_sec=0.0)`
- `spurious_causality_upper_bound(coherence_sq, alpha, freqs, duration_s)`
- `lag_crossover_fraction(tau0_s, alpha, duration_s, phys_delay_s)`
- `false_positive_reversal_prob(n_samples, spurious_gc, var_order=10, sig_level=0.05)`
- `compute_spurious_causality_bound(...)`

## Transfer Entropy (`driftcausal.transfer_entropy`)

- `gaussian_copula_te(source, target, history=6, lag=1, stride=1)`
- `drift_invariant_transfer_entropy(x_ref, y_target, fs, ...)`

## Verification & Datasets (`driftcausal.equiv`, `driftcausal.datasets`)

- `theoretical_mvar_spectrum(a_coefs, sigma, n_fft=1024, fs=1.0)`
- `theoretical_mvar_causality(a_coefs, sigma, n_fft=1024, fs=1.0)`
- `verify_wilson_mvar_parity(a_coefs, sigma, n_fft=1024, fs=1.0, tol=1e-10)`
- `load_bidmc_sample()`, `mvar_bivariate_params()`, `mvar_chain_3node_params()`, `mvar_network_4node_params()`, `simulate_mvar(...)`
