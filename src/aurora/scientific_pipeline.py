"""Evidence-aware orchestration for a bounded scientific research case."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike

from aurora.hypotheses import HypothesisCandidate, HypothesisComparison, compare_hypotheses
from aurora.scientific_review import ScientificReviewReport, review_candidate_predictions


@dataclass(frozen=True)
class ExperimentSuggestion:
    """A candidate condition ranked by expected separation of model predictions."""
    condition_index: int
    predicted_values: Mapping[str, float]
    separation_in_noise_units: float
    most_discriminating_pair: tuple[str, str]
    rationale: str


@dataclass(frozen=True)
class ScientificCaseReport:
    """Machine-readable output from one fully specified analysis case."""
    question: str
    subquestions: tuple[str, ...]
    assumptions: tuple[str, ...]
    unresolved_questions: tuple[str, ...]
    comparison: HypothesisComparison
    selected_candidate: str | None
    selected_candidate_review: ScientificReviewReport | None
    experiment_suggestions: tuple[ExperimentSuggestion, ...]
    evidence_gaps: tuple[str, ...]
    conclusion: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def suggest_discriminating_experiments(
    candidate_names: Sequence[str],
    predicted_responses: ArrayLike,
    *,
    measurement_noise_std: float,
    top_k: int = 5,
) -> tuple[ExperimentSuggestion, ...]:
    """Rank conditions by maximum pairwise prediction gap / measurement noise.

    This is a screening heuristic, not a Bayesian optimal-design calculation.
    """
    names = tuple(candidate_names)
    predictions = np.asarray(predicted_responses, dtype=float)
    if len(names) < 2 or len(set(names)) != len(names) or any(not n.strip() for n in names):
        raise ValueError("at least two unique non-empty candidate names are required")
    if predictions.ndim != 2 or predictions.shape[1] != len(names) or predictions.shape[0] < 1:
        raise ValueError("predicted_responses must be a non-empty 2D matrix with one column per candidate")
    if not np.isfinite(predictions).all():
        raise ValueError("predicted_responses must contain only finite values")
    if not np.isfinite(measurement_noise_std) or measurement_noise_std <= 0:
        raise ValueError("measurement_noise_std must be finite and positive")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    ranked = []
    for row_index, row in enumerate(predictions):
        best_pair = (names[0], names[1])
        max_gap = abs(float(row[0] - row[1]))
        for left in range(len(names)):
            for right in range(left + 1, len(names)):
                gap = abs(float(row[left] - row[right]))
                if gap > max_gap:
                    max_gap, best_pair = gap, (names[left], names[right])
        ranked.append(ExperimentSuggestion(
            condition_index=row_index,
            predicted_values={name: float(row[i]) for i, name in enumerate(names)},
            separation_in_noise_units=max_gap / measurement_noise_std,
            most_discriminating_pair=best_pair,
            rationale=(
                "This condition maximizes the largest pairwise prediction gap "
                "relative to supplied measurement noise. Feasibility and safety "
                "must be assessed independently."
            ),
        ))
    ranked.sort(key=lambda item: (-item.separation_in_noise_units, item.condition_index))
    return tuple(ranked[:top_k])


def run_scientific_case(
    *,
    question: str,
    observed: ArrayLike,
    baseline_predicted: ArrayLike,
    candidates: Sequence[HypothesisCandidate],
    subquestions: Sequence[str] = (),
    assumptions: Sequence[str] = (),
    unresolved_questions: Sequence[str] = (),
    design_matrix: ArrayLike | None = None,
    candidate_condition_predictions: ArrayLike | None = None,
    measurement_noise_std: float | None = None,
    experiment_top_k: int = 5,
) -> ScientificCaseReport:
    """Coordinate comparison, holdout review, evidence gaps and experiment design.

    Predictions must be generated without leakage from the supplied evaluation
    observations. Candidate-condition predictions are a separate matrix.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if len(candidates) < 2:
        raise ValueError("at least two candidate hypotheses are required")
    y = np.asarray(observed, dtype=float).reshape(-1)
    baseline = np.asarray(baseline_predicted, dtype=float).reshape(-1)
    if y.size != baseline.size or y.size < 4:
        raise ValueError("observed and baseline_predicted must have equal length >= 4")
    if not np.isfinite(y).all() or not np.isfinite(baseline).all():
        raise ValueError("observed and baseline predictions must be finite")

    comparison = compare_hypotheses(y, candidates)
    eligible = [s for s in comparison.scores if not s.falsified and np.isfinite(s.aicc)]
    selected_name = eligible[0].name if eligible else None
    selected_review = None
    if selected_name is not None:
        selected = next(item for item in candidates if item.name == selected_name)
        selected_review = review_candidate_predictions(
            y, selected.predicted, baseline,
            parameter_count=selected.parameter_count,
            design_matrix=design_matrix,
        )

    gaps = []
    if not any(item.dimensionally_consistent is True for item in candidates):
        gaps.append("No candidate is explicitly marked as dimensionally consistent.")
    if not any(item.independent_replications > 0 for item in candidates):
        gaps.append("No independent replication is reported for any candidate.")
    if not assumptions:
        gaps.append("No modeling assumptions were supplied.")
    gaps.append("Evidence authenticity, source independence, and experimental-unit structure require external review.")

    suggestions = ()
    if candidate_condition_predictions is not None:
        if measurement_noise_std is None:
            raise ValueError("measurement_noise_std is required with candidate_condition_predictions")
        suggestions = suggest_discriminating_experiments(
            [item.name for item in candidates], candidate_condition_predictions,
            measurement_noise_std=measurement_noise_std, top_k=experiment_top_k,
        )
    elif measurement_noise_std is not None:
        raise ValueError("candidate_condition_predictions are required when measurement_noise_std is supplied")

    if selected_name is None:
        conclusion = (
            "No non-falsified candidate with a defined AICc is available. "
            "The supplied evidence is insufficient for a preferred candidate."
        )
    else:
        conclusion = (
            f"{selected_name!r} ranks highest among supplied eligible candidates "
            "on these observations. This is a relative statistical preference, "
            "not confirmation of a mechanism, causal explanation, or physical law."
        )
    return ScientificCaseReport(
        question=question.strip(),
        subquestions=tuple(str(item) for item in subquestions),
        assumptions=tuple(str(item) for item in assumptions),
        unresolved_questions=tuple(str(item) for item in unresolved_questions),
        comparison=comparison,
        selected_candidate=selected_name,
        selected_candidate_review=selected_review,
        experiment_suggestions=suggestions,
        evidence_gaps=tuple(gaps),
        conclusion=conclusion,
    )
