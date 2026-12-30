"""Compare PCE, residual Koopman MC, and PCE Koopman against SDE MC.

NRMSE = sqrt(mean((prediction - reference)**2)) / (max(reference) - min(reference)).
The range is computed independently for each of the four SDE MC time series.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


DEFAULT_RESULTS = (Path(__file__).resolve().parents[1]
                   / "results/01_vdp/raw/results.npz")
COORDINATES = ("mean(x1)", "std(x1)", "mean(x2)", "std(x2)")
PREDICTIONS = (("PCE", "pce"),
               ("Residual Koopman MC", "residual_koopman_mc"),
               ("PCE Koopman", "joint_rollout"))


def calculate(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return SDE MC ranges and NRMSE for the four physical statistics."""
    with np.load(path, allow_pickle=False) as saved:
        required = ("mc", *(key for _, key in PREDICTIONS))
        missing = [key for key in required if key not in saved]
        if missing:
            raise ValueError(f"missing arrays in {path}: {missing}")
        reference = np.asarray(saved["mc"], dtype=float)
        predictions = {name: np.asarray(saved[key], dtype=float)[:, :4]
                       for name, key in PREDICTIONS}

    if reference.ndim != 2 or reference.shape[1] != 4:
        raise ValueError(f"mc must have shape (time, 4), got {reference.shape}")
    if reference.shape[0] < 2 or not np.isfinite(reference).all():
        raise ValueError("mc must contain at least two finite time points")
    scale = np.ptp(reference, axis=0)
    if np.any(scale == 0):
        constant = [COORDINATES[i] for i in np.flatnonzero(scale == 0)]
        raise ValueError(f"SDE MC range is zero for {constant}; NRMSE is undefined")

    scores = {}
    for name, estimate in predictions.items():
        if estimate.shape != reference.shape or not np.isfinite(estimate).all():
            raise ValueError(f"{name} must have finite shape {reference.shape}")
        scores[name] = np.sqrt(np.mean((estimate - reference) ** 2, axis=0)) / scale
    return scale, scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=DEFAULT_RESULTS,
                        help="path to results.npz")
    args = parser.parse_args()
    scale, scores = calculate(args.results)
    lines = [f"Reference: {args.results}",
             "NRMSE denominator: each SDE MC series' max minus min over all saved time points",
             f"{'Statistic':<12} {'SDE range':>12} {'PCE':>12} {'Residual Koopman MC':>21} {'PCE Koopman':>14}"]
    for i, label in enumerate(COORDINATES):
        lines.append(f"{label:<12} {scale[i]:12.6g} {scores['PCE'][i]:12.6g} "
                     f"{scores['Residual Koopman MC'][i]:21.6g} {scores['PCE Koopman'][i]:14.6g}")
    report = "\n".join(lines) + "\n"
    output = args.results.parent / "nrmse.txt"
    output.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
