"""Command-line interface for driftcausal."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

import numpy as np

from .bounds import compute_spurious_causality_bound
from .datasets import load_bidmc_sample, mvar_chain_3node_params
from .drift import apply_clock_drift
from .equiv import verify_wilson_mvar_parity
from .spectral_causality import compute_drift_invariant_causality


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI argument parser for ``driftcausal``.

    Returns:
        Configured :class:`argparse.ArgumentParser` instance.
    """
    parser = argparse.ArgumentParser(
        prog="driftcausal",
        description="Drift-invariant nonparametric spectral causality and spurious-causality bounds.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_parity = sub.add_parser("parity", help="Verify Wilson vs. analytical MVAR(p) machine-precision parity.")
    p_parity.add_argument("--n-fft", type=int, default=1024, help="FFT size for spectral verification.")

    p_bound = sub.add_parser("bound", help="Evaluate Theorem 1 coherence-collapse and reversal bounds.")
    p_bound.add_argument("--alpha-ppm", type=float, default=150.0, help="Clock drift in ppm.")
    p_bound.add_argument("--tau0-ms", type=float, default=0.0, help="Initial clock offset in ms.")
    p_bound.add_argument("--duration-s", type=float, default=480.0, help="Recording duration in seconds.")
    p_bound.add_argument("--phys-delay-ms", type=float, default=200.0, help="True physiological delay in ms.")
    p_bound.add_argument("--coh-sq", type=float, default=0.80, help="True squared coherence in [0, 1).")
    p_bound.add_argument("--freq-hz", type=float, default=5.0, help="Target frequency in Hz.")

    p_demo = sub.add_parser("demo", help="Run end-to-end drift recovery demo on bundled BIDMC ECG-PPG data.")
    p_demo.add_argument("--alpha-ppm", type=float, default=150.0, help="Injected crystal drift in ppm.")
    p_demo.add_argument("--subject-idx", type=int, default=0, choices=[0, 1, 2], help="Bundled subject index.")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the ``driftcausal`` command-line interface.

    Args:
        argv: Optional list of command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit status code (``0`` on success).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "parity":
        a_coefs, sigma = mvar_chain_3node_params()
        report = verify_wilson_mvar_parity(a_coefs, sigma, n_fft=args.n_fft)
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    if args.command == "bound":
        b = compute_spurious_causality_bound(
            freqs=np.array([args.freq_hz], dtype=np.float64),
            coherence_sq=args.coh_sq,
            alpha=args.alpha_ppm * 1e-6,
            tau0_s=args.tau0_ms * 1e-3,
            duration_s=args.duration_s,
            phys_delay_s=args.phys_delay_ms * 1e-3,
            n_samples=int(args.duration_s * 50.0),
        )
        out = {
            "freq_hz": args.freq_hz,
            "sinc_attenuation_sq": float(b.sinc_attenuation_sq[0]),
            "observed_coherence_sq": float(b.observed_coherence_sq[0]),
            "spurious_gc_upper_bound_nats": float(b.spurious_gc_upper_bound[0]),
            "crossover_fraction": b.crossover_fraction,
            "reversal_false_positive_prob": b.reversal_false_positive_prob,
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "demo":
        data = load_bidmc_sample()
        fs = float(data["fs_hz"])
        ecg = data["ecg_env"][args.subject_idx]
        ppg = data["ppg"][args.subject_idx]
        sid = str(data["subject_ids"][args.subject_idx])
        ppg_drifted = apply_clock_drift(ppg, fs=fs, alpha=args.alpha_ppm * 1e-6, tau0_s=0.0)
        pair = np.vstack([ecg, ppg_drifted])

        naive = compute_drift_invariant_causality(
            pair, fs=fs, band_hz=(0.7, 8.0), nperseg=256, compensate_drift=False, reg=1e-4
        )
        fixed = compute_drift_invariant_causality(
            pair,
            fs=fs,
            band_hz=(0.7, 8.0),
            nperseg=256,
            compensate_drift=True,
            doppler_fmin=0.7,
            doppler_fmax=8.0,
            reg=1e-4,
        )
        out = {
            "subject_id": sid,
            "injected_alpha_ppm": args.alpha_ppm,
            "estimated_alpha_ppm": round(fixed.drift_estimates[1].alpha_ppm, 3),
            "naive_ndi_ecg_to_ppg": round(float(naive.ndi_granger[1, 0]), 4),
            "di_ndi_ecg_to_ppg": round(float(fixed.ndi_granger[1, 0]), 4),
            "naive_gpdc_sq_e2p": round(float(naive.gpdc_sq_band[1, 0]), 4),
            "di_gpdc_sq_e2p": round(float(fixed.gpdc_sq_band[1, 0]), 4),
        }
        print(json.dumps(out, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
