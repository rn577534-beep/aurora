"""Evaluation across separate datasets without silently pooling observations."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from numpy.typing import ArrayLike

from aurora.evaluation import residual_diagnostics


@dataclass(frozen=True)
class DatasetEvaluation:
    """Predictions evaluated on one independently identified dataset."""

    dataset_id: str
    observed: ArrayLike
    predicted: ArrayLike
    independence_group: str | None = None


@dataclass(frozen=True)
class MultiDatasetReport:
    """Per-dataset metrics and transparent macro/worst-case summaries."""

    dataset_metrics: tuple[dict[str, Any], ...]
    dataset_count: int
    declared_independence_groups: tuple[str, ...]
    datasets_without_declared_group: tuple[str, ...]
    macro_rmse: float
    worst_dataset_id: str
    worst_dataset_rmse: float
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_across_datasets(
    evaluations: tuple[DatasetEvaluation, ...] | list[DatasetEvaluation],
) -> MultiDatasetReport:
    """Evaluate each dataset separately and summarize equal-weight dataset RMSE.

    No rows are pooled. Macro RMSE weights each dataset equally, regardless of size.
    Declared independence groups are metadata, not verified scientific independence.
    """
    if not evaluations:
        raise ValueError("at least one dataset evaluation is required")
    ids = [item.dataset_id for item in evaluations]
    if any(not item.strip() for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("dataset IDs must be non-empty and unique")

    metrics: list[dict[str, Any]] = []
    groups: set[str] = set()
    ungrouped: list[str] = []
    for item in evaluations:
        diagnostic = residual_diagnostics(item.observed, item.predicted)
        metrics.append({
            "dataset_id": item.dataset_id,
            "independence_group": item.independence_group,
            "count": diagnostic.count,
            "rmse": diagnostic.rmse,
            "mae": diagnostic.mean_absolute_error,
            "residual_mean": diagnostic.mean,
            "warnings": list(diagnostic.warnings),
        })
        if item.independence_group and item.independence_group.strip():
            groups.add(item.independence_group)
        else:
            ungrouped.append(item.dataset_id)

    worst = max(metrics, key=lambda entry: entry["rmse"])
    warnings = [
        "Independence groups are user-declared and have not been independently verified.",
        "Macro RMSE gives each dataset equal weight; inspect per-dataset metrics and sample counts.",
    ]
    if ungrouped:
        warnings.append("Some datasets have no declared independence group.")
    return MultiDatasetReport(
        dataset_metrics=tuple(metrics),
        dataset_count=len(metrics),
        declared_independence_groups=tuple(sorted(groups)),
        datasets_without_declared_group=tuple(ungrouped),
        macro_rmse=sum(entry["rmse"] for entry in metrics) / len(metrics),
        worst_dataset_id=str(worst["dataset_id"]),
        worst_dataset_rmse=float(worst["rmse"]),
        warnings=tuple(warnings),
    )
