import numpy as np
import pytest

from aurora.hypotheses import HypothesisCandidate
from aurora.scientific_pipeline import run_scientific_case, suggest_discriminating_experiments


def test_experiment_design_ranks_conditions_by_model_separation():
    suggestions = suggest_discriminating_experiments(
        ["linear", "quadratic", "constant"],
        [[1.0, 1.1, 1.05], [2.0, 5.0, 0.0], [3.0, 3.1, 3.05]],
        measurement_noise_std=0.5,
        top_k=2,
    )
    assert [item.condition_index for item in suggestions] == [1, 2]
    assert suggestions[0].most_discriminating_pair == ("quadratic", "constant")
    assert suggestions[0].separation_in_noise_units == 10.0


def test_scientific_case_connects_comparison_review_and_design():
    x = np.linspace(-1, 1, 30)
    y = 2 * x + 0.05 * np.sin(7 * x)
    baseline = np.zeros_like(y)
    candidates = [
        HypothesisCandidate("constant", baseline, 1),
        HypothesisCandidate("linear", 2 * x, 2, dimensionally_consistent=True, independent_replications=1),
    ]
    report = run_scientific_case(
        question="Does response vary linearly with the control variable?",
        observed=y,
        baseline_predicted=baseline,
        candidates=candidates,
        subquestions=["Is the slope non-zero?"],
        assumptions=["Rows are held-out observations.", "The supplied baseline was trained elsewhere."],
        unresolved_questions=["Does the relationship persist in another laboratory?"],
        candidate_condition_predictions=[[0.0, 0.1], [0.0, 2.0]],
        measurement_noise_std=0.2,
    )
    assert report.selected_candidate == "linear"
    assert report.selected_candidate_review is not None
    assert report.selected_candidate_review.assessment == "promising_on_supplied_holdout"
    assert report.experiment_suggestions[0].condition_index == 1
    assert "not confirmation" in report.conclusion


def test_case_does_not_select_candidate_when_all_are_falsified():
    y = np.linspace(0, 1, 12)
    candidates = [
        HypothesisCandidate("a", y, 1, falsified=True),
        HypothesisCandidate("b", y + 0.1, 2, falsified=True),
    ]
    report = run_scientific_case(
        question="Test", observed=y, baseline_predicted=np.zeros_like(y), candidates=candidates
    )
    assert report.selected_candidate is None
    assert report.selected_candidate_review is None
    assert "insufficient" in report.conclusion


@pytest.mark.parametrize("noise", [0.0, -1.0, float("nan")])
def test_experiment_design_rejects_invalid_noise(noise):
    with pytest.raises(ValueError):
        suggest_discriminating_experiments(["a", "b"], [[1.0, 2.0]], measurement_noise_std=noise)


def test_case_requires_noise_when_design_predictions_are_supplied():
    y = np.arange(10, dtype=float)
    candidates = [HypothesisCandidate("a", y, 1), HypothesisCandidate("b", y + 1, 2)]
    with pytest.raises(ValueError, match="measurement_noise_std"):
        run_scientific_case(
            question="Test", observed=y, baseline_predicted=np.zeros_like(y),
            candidates=candidates, candidate_condition_predictions=[[1.0, 2.0]],
        )
