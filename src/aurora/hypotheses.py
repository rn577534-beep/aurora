"""Transparent comparison of competing scientific hypotheses.

Candidates are compared on the same observed rows using small-sample AICc.
The ranking is statistical evidence for relative predictive fit only; physical
constraints, falsification, and independent replication remain separate axes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class HypothesisCandidate:
    """One candidate prediction set and independently supplied scientific checks."""

    name: str
    predicted: ArrayLike
    parameter_count: int
    dimensionally_consistent: bool | None = None
    falsified: bool = False
    independent_replications: int = 0


@dataclass(frozen=True)
class HypothesisScore:
    """AICc-based comparison and separate scientific evidence annotations."""

    name: str
    parameter_count: int
    rmse: float
    aicc: float
    delta_aicc: float
    akaike_weight: float
    dimensionally_consistent: bool | None
    falsified: bool
    independent_replications: int
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class HypothesisComparison:
    """Comparable candidate scores, ordered by AICc among non-falsified models."""

    sample_count: int
    scores: tuple[HypothesisScore, ...]
    ranking_interpretation: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly report."""
        return asdict(self)


def compare_hypotheses(
    observed: ArrayLike,
    candidates: Sequence[HypothesisCandidate],
) -> HypothesisComparison:
    """Compare candidates on identical observations using Gaussian-error AICc.

    AICc values are only comparable when all predictions use the same response
    observations and likelihood assumptions. Falsification and dimensional
    status are caller-supplied results, not inferred by this function.
    Akaike weights are relative support within this candidate set, not
    probabilities that a hypothesis is true.
    """
    y = np.asarray(observed, dtype=float).reshape(-1)
    if y.size < 4 or not np.isfinite(y).all():
        raise ValueError("observed must contain at least four finite values")
    if len(candidates) < 2:
        raise ValueError("at least two competing hypotheses are required")

    names = [candidate.name for candidate in candidates]
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("candidate names must be non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError("candidate names must be unique")

    raw = []
    for candidate in candidates:
        prediction = np.asarray(candidate.predicted, dtype=float).reshape(-1)
        if prediction.size != y.size or not np.isfinite(prediction).all():
            raise ValueError(f"predictions for {candidate.name!r} must match observed finite rows")
        if (not isinstance(candidate.parameter_count, int)
                or isinstance(candidate.parameter_count, bool)
                or candidate.parameter_count < 1):
            raise ValueError("parameter_count must be a positive integer")
        if (not isinstance(candidate.independent_replications, int)
                or isinstance(candidate.independent_replications, bool)
                or candidate.independent_replications < 0):
            raise ValueError("independent_replications must be a non-negative integer")

        residual = y - prediction
        rss = float(residual @ residual)
        rmse = float(np.sqrt(rss / y.size))
        k = candidate.parameter_count
        warnings = []
        if y.size <= k + 1:
            aicc = float("inf")
            warnings.append("AICc is undefined because sample_count must exceed parameter_count + 1.")
        else:
            safe_rss = max(rss, np.finfo(float).tiny)
            aic = y.size * np.log(safe_rss / y.size) + 2.0 * k
            aicc = float(aic + (2.0 * k * (k + 1)) / (y.size - k - 1))
        if candidate.falsified:
            warnings.append("Caller marked this candidate as falsified; it is excluded from the leading ranking.")
        if candidate.dimensionally_consistent is False:
            warnings.append("Caller reports dimensional inconsistency; this is a serious physical-model defect.")
        elif candidate.dimensionally_consistent is None:
            warnings.append("Dimensional consistency has not been assessed.")
        if candidate.independent_replications == 0:
            warnings.append("No independent replication was reported.")
        raw.append((candidate, rmse, aicc, tuple(warnings)))

    eligible = [item for item in raw if not item[0].falsified and np.isfinite(item[2])]
    if eligible:
        minimum = min(item[2] for item in eligible)
        unnormalized = [np.exp(-0.5 * (item[2] - minimum)) for item in eligible]
        total_weight = float(sum(unnormalized))
        weights = {item[0].name: weight / total_weight
                   for item, weight in zip(eligible, unnormalized, strict=True)}
    else:
        minimum = float("inf")
        weights = {}

    ordered = sorted(raw, key=lambda item: (item[0].falsified, not np.isfinite(item[2]), item[2], item[0].name))
    scores = tuple(
        HypothesisScore(
            name=candidate.name, parameter_count=candidate.parameter_count, rmse=rmse,
            aicc=aicc,
            delta_aicc=(aicc - minimum) if np.isfinite(aicc) and np.isfinite(minimum) else float("inf"),
            akaike_weight=weights.get(candidate.name, 0.0),
            dimensionally_consistent=candidate.dimensionally_consistent,
            falsified=candidate.falsified,
            independent_replications=candidate.independent_replications,
            warnings=warnings,
        )
        for candidate, rmse, aicc, warnings in ordered
    )
    return HypothesisComparison(
        sample_count=int(y.size), scores=scores,
        ranking_interpretation=(
            "AICc ranks relative fit-complexity trade-offs among the supplied non-falsified candidates on these same observations. "
            "Akaike weights are relative candidate-set support, not probabilities of truth. "
            "A low AICc cannot establish causality, mechanism, physical validity, or generalization beyond this dataset."
        ),
    )