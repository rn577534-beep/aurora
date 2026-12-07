"""Integrated, evidence-aware review of scientific model predictions.

This module combines held-out prediction checks, baseline skill, residual
structure, and optional design-matrix conditioning. It deliberately returns
bounded assessments rather than declaring a discovered equation to be true.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike

from aurora.evaluation import ResidualDiagnostics, residual_diagnostics


@dataclass(frozen=True)
class ScientificReviewReport:
    """Auditable summary of one candidate on one supplied evaluation set."""

    sample_count: int
    parameter_count: int
    rmse: float
    baseline_rmse: float
    mae: float
    r2: float
    skill_vs_baseline: float | None
    normalized_rmse: float | None
    residuals: ResidualDiagnostics
    design_rank: int | None
    design_columns: int | None
    design_condition_number: float | None
    assessment: str
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly report."""
        return asdict(self)


def review_candidate_predictions(
    observed: ArrayLike,
    predicted: ArrayLike,
    baseline_predicted: ArrayLike,
    *,
    parameter_count: int,
    design_matrix: ArrayLike | None = None,
    observations_are_ordered: bool = False,
) -> ScientificReviewReport:
    """Review candidate predictions against a baseline on identical rows.

    The baseline must be generated without using the held-out target values
    (for example, a training-mean predictor). If row order has no temporal or
    spatial meaning, lag-1 residual correlation is not interpreted.
    """
    y = np.asarray(observed, dtype=float).reshape(-1)
    pred = np.asarray(predicted, dtype=float).reshape(-1)
    base = np.asarray(baseline_predicted, dtype=float).reshape(-1)
    if y.size < 4 or pred.size != y.size or base.size != y.size:
        raise ValueError("observed, predicted and baseline must have equal length >= 4")
    if not np.isfinite(y).all() or not np.isfinite(pred).all() or not np.isfinite(base).all():
        raise ValueError("all prediction arrays must contain only finite values")
    if not isinstance(parameter_count, int) or parameter_count < 1:
        raise ValueError("parameter_count must be a positive integer")

    residuals = residual_diagnostics(y, pred)
    rmse = residuals.rmse
    mae = residuals.mean_absolute_error
    baseline_rmse = float(np.sqrt(np.mean((y - base) ** 2)))
    target_mean = float(np.mean(y))
    total = float(np.sum((y - target_mean) ** 2))
    residual_sum = float(np.sum((y - pred) ** 2))
    r2 = 1.0 - residual_sum / total if total > 0 else float("nan")
    baseline_sum = float(np.sum((y - base) ** 2))
    skill = 1.0 - residual_sum / baseline_sum if baseline_sum > 0 else None
    target_scale = float(np.std(y, ddof=1))
    normalized_rmse = rmse / target_scale if target_scale > 0 else None

    design_rank = design_columns = None
    condition = None
    warnings = list(residuals.warnings)
    if not observations_are_ordered:
        warnings.append(
            "Lag-1 residual correlation is descriptive only and was not interpreted: "
            "the caller did not declare a meaningful row order."
        )
    if y.size <= parameter_count + 1:
        warnings.append("Evaluation sample is small relative to the fitted parameter count.")
    elif parameter_count / y.size > 0.1:
        warnings.append("Parameter-to-observation ratio exceeds 10%; overfitting risk is elevated.")

    if design_matrix is not None:
        design = np.asarray(design_matrix, dtype=float)
        if design.ndim != 2 or design.shape[0] != y.size or design.shape[1] < 1:
            raise ValueError("design_matrix must be 2D, non-empty and row-aligned")
        if not np.isfinite(design).all():
            raise ValueError("design_matrix must contain only finite values")
        design_rank = int(np.linalg.matrix_rank(design))
        design_columns = int(design.shape[1])
        condition = float(np.linalg.cond(design))
        if design_rank < design_columns:
            warnings.append("Design matrix is rank-deficient; some coefficients are not identifiable.")
        if not np.isfinite(condition) or condition > 1e8:
            warnings.append("Design matrix is severely ill-conditioned; coefficient estimates may be unstable.")

    if skill is None:
        warnings.append("Baseline has zero error on this evaluation set; relative skill is undefined.")
        assessment = "insufficient_baseline_information"
    elif skill <= 0:
        warnings.append("Candidate does not outperform the supplied baseline on this holdout.")
        assessment = "weak_on_supplied_holdout"
    else:
        assessment = "promising_on_supplied_holdout"
    warnings.append(
        "This is one evaluation dataset/split: predictive success does not establish "
        "causality, a physical law, mechanism, or cross-experiment generalization."
    )

    return ScientificReviewReport(
        sample_count=int(y.size),
        parameter_count=parameter_count,
        rmse=rmse,
        baseline_rmse=baseline_rmse,
        mae=mae,
        r2=float(r2),
        skill_vs_baseline=float(skill) if skill is not None else None,
        normalized_rmse=normalized_rmse,
        residuals=residuals,
        design_rank=design_rank,
        design_columns=design_columns,
        design_condition_number=condition,
        assessment=assessment,
        warnings=tuple(warnings),
    )
