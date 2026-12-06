"""Model diagnostics and cautious candidate ranking utilities."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class ResidualDiagnostics:
    """Descriptive residual checks; none establishes model truth."""

    count: int
    mean: float
    standard_deviation: float
    rmse: float
    mean_absolute_error: float
    lag1_correlation: float | None
    standardized_outlier_fraction: float
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateScore:
    """Transparent ranking fields for candidates evaluated on the same observations."""

    name: str
    rmse: float
    parameter_count: int
    aicc: float
    score: float
    warnings: tuple[str, ...] = ()


def residual_diagnostics(observed: ArrayLike, predicted: ArrayLike) -> ResidualDiagnostics:
    """Summarize residual bias, spread, lag-1 structure, and large standardized errors."""
    y = np.asarray(observed, dtype=float).reshape(-1)
    yhat = np.asarray(predicted, dtype=float).reshape(-1)
    if y.size != yhat.size or y.size < 3:
        raise ValueError("observed and predicted must have equal length of at least 3")
    if not np.isfinite(y).all() or not np.isfinite(yhat).all():
        raise ValueError("observed and predicted must contain only finite values")
    residual = y - yhat
    mean = float(np.mean(residual))
    std = float(np.std(residual, ddof=1))
    if np.std(residual[:-1]) > 0 and np.std(residual[1:]) > 0:
        lag1 = float(np.corrcoef(residual[:-1], residual[1:])[0, 1])
    else:
        lag1 = None
    standardized = np.abs(residual - mean) / std if std > 0 else np.zeros_like(residual)
    outlier_fraction = float(np.mean(standardized > 3.0))
    warnings: list[str] = []
    scale = max(float(np.std(y, ddof=1)), np.finfo(float).eps)
    if abs(mean) > 0.1 * scale:
        warnings.append("Residual mean is substantial relative to target spread; inspect bias.")
    if lag1 is not None and abs(lag1) > 0.3:
        warnings.append("Residuals show lag-1 correlation; independence may be implausible.")
    if outlier_fraction > 0.01:
        warnings.append("Some residuals exceed three sample standard deviations.")
    return ResidualDiagnostics(
        count=int(y.size),
        mean=mean,
        standard_deviation=std,
        rmse=float(np.sqrt(np.mean(residual**2))),
        mean_absolute_error=float(np.mean(np.abs(residual))),
        lag1_correlation=lag1,
        standardized_outlier_fraction=outlier_fraction,
        warnings=tuple(warnings),
    )


def compare_candidates(
    observations: ArrayLike,
    predictions: Sequence[tuple[str, ArrayLike, int]],
) -> list[CandidateScore]:
    """Rank predictions on identical observations using AICc and RMSE.

    Each prediction item is (name, predicted_values, fitted_parameter_count).
    AICc assumes an independent Gaussian-error likelihood and is only a heuristic
    when those assumptions are inappropriate. Scores are not scientific evidence.
    """
    y = np.asarray(observations, dtype=float).reshape(-1)
    if y.size < 4 or not np.isfinite(y).all():
        raise ValueError("observations must contain at least 4 finite values")
    scores: list[CandidateScore] = []
    for name, raw_prediction, parameter_count in predictions:
        pred = np.asarray(raw_prediction, dtype=float).reshape(-1)
        if pred.size != y.size or not np.isfinite(pred).all():
            raise ValueError(f"prediction for {name!r} must match observations and be finite")
        if not name or parameter_count < 1:
            raise ValueError("candidate names and positive parameter counts are required")
        n = y.size
        if n <= parameter_count + 1:
            raise ValueError(f"not enough observations for AICc of candidate {name!r}")
        rss = max(float(np.sum((y - pred) ** 2)), np.finfo(float).tiny)
        rmse = float(np.sqrt(rss / n))
        aic = n * np.log(rss / n) + 2 * parameter_count
        aicc = aic + (2 * parameter_count * (parameter_count + 1)) / (
            n - parameter_count - 1
        )
        scores.append(CandidateScore(name, rmse, parameter_count, float(aicc), float(aicc)))
    return sorted(scores, key=lambda item: item.aicc)


def bootstrap_linear_coefficient_intervals(
    design: ArrayLike,
    target: ArrayLike,
    *,
    repetitions: int = 500,
    confidence: float = 0.95,
    random_state: int = 42,
) -> tuple[tuple[float, float], ...]:
    """Percentile bootstrap intervals for a fixed linear design.

    These intervals are conditional on the supplied feature set and row-resampling
    scheme. They do not include feature-selection uncertainty or systematic error.
    """
    x = np.asarray(design, dtype=float)
    y = np.asarray(target, dtype=float).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y.size or x.shape[0] < 5:
        raise ValueError("design must be 2D, row-aligned with target, and have >=5 rows")
    if x.shape[1] < 1 or x.shape[0] <= x.shape[1]:
        raise ValueError("design must have features and more rows than columns")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("design and target must contain only finite values")
    if repetitions < 50:
        raise ValueError("repetitions must be at least 50")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    rng = np.random.default_rng(random_state)
    samples = np.empty((repetitions, x.shape[1]), dtype=float)
    for i in range(repetitions):
        idx = rng.integers(0, x.shape[0], size=x.shape[0])
        samples[i] = np.linalg.lstsq(x[idx], y[idx], rcond=None)[0]
    alpha = (1.0 - confidence) / 2.0
    bounds = np.quantile(samples, [alpha, 1.0 - alpha], axis=0)
    return tuple((float(bounds[0, j]), float(bounds[1, j])) for j in range(x.shape[1]))
