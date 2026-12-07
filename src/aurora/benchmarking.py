"""Paired, descriptive comparisons for repeated held-out benchmark splits."""
from __future__ import annotations

import numpy as np


def paired_rmse_comparison(
    reference_rmse: list[float] | np.ndarray,
    candidate_rmse: list[float] | np.ndarray,
    *,
    reference_name: str,
    candidate_name: str,
) -> dict:
    """Summarize per-split RMSE changes without treating repeats as independent samples.

    Positive reductions mean the candidate has lower RMSE than the reference.
    This is descriptive split-to-split stability, not a confidence interval.
    """
    reference = np.asarray(reference_rmse, dtype=float)
    candidate = np.asarray(candidate_rmse, dtype=float)
    if reference.ndim != 1 or candidate.ndim != 1 or reference.shape != candidate.shape:
        raise ValueError("paired RMSE arrays must be one-dimensional and have identical shapes")
    if reference.size < 2:
        raise ValueError("at least two paired splits are required")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("RMSE values must be finite")
    if np.any(reference <= 0) or np.any(candidate < 0):
        raise ValueError("reference RMSE must be positive and candidate RMSE non-negative")

    absolute = reference - candidate
    relative = 100.0 * absolute / reference
    return {
        "reference_model": reference_name,
        "candidate_model": candidate_name,
        "paired_split_count": int(reference.size),
        "median_absolute_rmse_reduction": float(np.median(absolute)),
        "minimum_absolute_rmse_reduction": float(np.min(absolute)),
        "maximum_absolute_rmse_reduction": float(np.max(absolute)),
        "median_relative_rmse_reduction_percent": float(np.median(relative)),
        "minimum_relative_rmse_reduction_percent": float(np.min(relative)),
        "maximum_relative_rmse_reduction_percent": float(np.max(relative)),
        "candidate_better_splits": int(np.count_nonzero(absolute > 0)),
        "reference_better_splits": int(np.count_nonzero(absolute < 0)),
        "tied_splits": int(np.count_nonzero(absolute == 0)),
        "interpretation": (
            "Descriptive paired results across the generated splits only; "
            "not a confidence interval or proof of independent sampling."
        ),
    }
