"""Pre-registered held-out checks for attempting to falsify candidate models."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike

from aurora.evaluation import residual_diagnostics
from aurora.provenance import DatasetRecord


@dataclass(frozen=True)
class FalsificationProtocol:
    """Thresholds declared before evaluating the independent dataset."""

    protocol_id: str
    target_description: str
    max_rmse: float
    min_r2: float | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.protocol_id.strip() or not self.target_description.strip():
            raise ValueError("protocol_id and target_description must not be empty")
        if not np.isfinite(self.max_rmse) or self.max_rmse < 0:
            raise ValueError("max_rmse must be finite and non-negative")
        if self.min_r2 is not None and not np.isfinite(self.min_r2):
            raise ValueError("min_r2 must be finite")


@dataclass(frozen=True)
class FalsificationResult:
    protocol_id: str
    dataset_id: str
    rmse: float
    r2: float
    passed_thresholds: bool
    status: str
    reasons: tuple[str, ...]
    diagnostics: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def evaluate_falsification(
    protocol: FalsificationProtocol,
    dataset: DatasetRecord,
    observed: ArrayLike,
    predicted: ArrayLike,
) -> FalsificationResult:
    """Evaluate a frozen prediction against a separately identified dataset.

    A failed threshold contradicts this protocol's stated acceptance criterion.
    Passing means only 'not falsified by this test'; it is not proof of truth.
    """
    y = np.asarray(observed, dtype=float).reshape(-1)
    yhat = np.asarray(predicted, dtype=float).reshape(-1)
    if y.size != yhat.size or y.size < 3:
        raise ValueError("observed and predicted must have equal length of at least 3")
    if not np.isfinite(y).all() or not np.isfinite(yhat).all():
        raise ValueError("observed and predicted must contain only finite values")
    residuals = residual_diagnostics(y, yhat)
    denominator = float(np.sum((y - np.mean(y)) ** 2))
    r2 = (
        1.0 - float(np.sum((y - yhat) ** 2)) / denominator
        if denominator > 0
        else float("nan")
    )
    reasons: list[str] = []
    if residuals.rmse > protocol.max_rmse:
        reasons.append(
            f"RMSE {residuals.rmse:.6g} exceeds pre-registered maximum "
            f"{protocol.max_rmse:.6g}"
        )
    if protocol.min_r2 is not None and (not np.isfinite(r2) or r2 < protocol.min_r2):
        reasons.append(
            f"R² {r2:.6g} is below pre-registered minimum {protocol.min_r2:.6g}"
        )
    passed = not reasons
    return FalsificationResult(
        protocol_id=protocol.protocol_id,
        dataset_id=dataset.dataset_id,
        rmse=residuals.rmse,
        r2=r2,
        passed_thresholds=passed,
        status="not_falsified_by_this_test" if passed else "contradicted_by_this_test",
        reasons=tuple(reasons),
        diagnostics=residuals.to_dict(),
    )
