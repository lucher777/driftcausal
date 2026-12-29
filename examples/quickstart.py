"""Quickstart demonstration of driftcausal on synthetic MVAR and real BIDMC data."""

from __future__ import annotations

import numpy as np

from driftcausal import (
    apply_clock_drift,
    compute_drift_invariant_causality,
    load_bidmc_sample,
    mvar_chain_3node_params,
    verify_wilson_mvar_parity,
)


def main() -> None:
    """Run Wilson parity verification and real BIDMC drift recovery demo."""
    a_coefs, sigma = mvar_chain_3node_params()
    parity = verify_wilson_mvar_parity(a_coefs, sigma, n_fft=1024)
    print(f"[Parity] Wilson vs analytical MVAR(3) max abs error: {parity['max_abs_err_overall']:.2e}")

    sample = load_bidmc_sample()
    fs = float(sample["fs_hz"])
    ecg = sample["ecg_env"][0]
    ppg = sample["ppg"][0]
    ppg_drifted = apply_clock_drift(ppg, fs=fs, alpha=150e-6, tau0_s=0.0)

    naive = compute_drift_invariant_causality(
        np.vstack([ecg, ppg_drifted]), fs=fs, band_hz=(0.7, 8.0), nperseg=256, compensate_drift=False, reg=1e-4
    )
    fixed = compute_drift_invariant_causality(
        np.vstack([ecg, ppg_drifted]),
        fs=fs,
        band_hz=(0.7, 8.0),
        nperseg=256,
        compensate_drift=True,
        doppler_fmin=0.7,
        doppler_fmax=8.0,
        reg=1e-4,
    )
    print(f"[BIDMC {sample['subject_ids'][0]}] Injected +150.0 ppm -> Estimated {fixed.drift_estimates[1].alpha_ppm:+.2f} ppm")
    print(f"  Naive NDI (ECG->PPG): {naive.ndi_granger[1, 0]:+.3f} nats | DI-Granger NDI: {fixed.ndi_granger[1, 0]:+.3f} nats")


if __name__ == "__main__":
    main()
