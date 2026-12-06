"""Shared, serializable records used by discovery and simulation engines."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelMetrics:
    """Evaluation metrics calculated on data not used for fitting."""

    train_rmse: float
    test_rmse: float
    test_r2: float
    sample_count: int
    train_count: int
    test_count: int


@dataclass(frozen=True)
class CandidateModel:
    """A proposed mathematical relationship, not an established scientific law."""

    equation: str
    feature_names: tuple[str, ...]
    coefficients: tuple[float, ...]
    terms: tuple[str, ...]
    method: str
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    metrics: ModelMetrics | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return asdict(self)


@dataclass(frozen=True)
class DiscoveryResult:
    """Result envelope for a model-discovery run."""

    status: str
    candidate: CandidateModel
    warnings: tuple[str, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return asdict(self)
