import numpy as np
import pytest

from aurora.hypotheses import HypothesisCandidate, compare_hypotheses


def test_comparison_prefers_better_fit_and_penalizes_complexity():
    x = np.linspace(-1.0, 1.0, 60)
    y = 1.5 * x + 0.2 * np.sin(5 * x)
    result = compare_hypotheses(y, [
        HypothesisCandidate("constant", np.zeros_like(y), 1),
        HypothesisCandidate("linear", 1.5 * x, 2, dimensionally_consistent=True, independent_replications=1),
        HypothesisCandidate("overfit", 1.5 * x + 0.2 * np.sin(5 * x), 8),
    ])
    assert result.scores[0].name == "overfit"
    assert result.scores[0].akaike_weight > 0.9
    assert result.scores[-1].name == "constant"
    assert "not probabilities of truth" in result.ranking_interpretation


def test_falsified_candidate_is_not_given_akaike_weight():
    y = np.linspace(0.0, 1.0, 20)
    result = compare_hypotheses(y, [
        HypothesisCandidate("rejected", y, 1, falsified=True),
        HypothesisCandidate("alternative", y + 0.1, 2),
    ])
    rejected = next(score for score in result.scores if score.name == "rejected")
    assert rejected.akaike_weight == 0.0
    assert result.scores[0].name == "alternative"


def test_dimension_status_and_replication_are_reported_separately():
    y = np.linspace(0.0, 1.0, 20)
    result = compare_hypotheses(y, [
        HypothesisCandidate("a", y + 0.01, 1, dimensionally_consistent=False),
        HypothesisCandidate("b", y + 0.02, 1, dimensionally_consistent=None),
    ])
    assert any("dimensional inconsistency" in w for w in result.scores[0].warnings)
    assert any("not been assessed" in w for w in result.scores[1].warnings)
    assert all(score.independent_replications == 0 for score in result.scores)


@pytest.mark.parametrize("observed,candidates", [
    ([1, 2, 3], [HypothesisCandidate("a", [1, 2, 3], 1), HypothesisCandidate("b", [1, 2, 3], 1)]),
    ([1, 2, 3, 4], [HypothesisCandidate("a", [1, 2, 3, 4], 1)]),
    ([1, 2, 3, 4], [HypothesisCandidate("a", [1, 2], 1), HypothesisCandidate("b", [1, 2, 3, 4], 1)]),
])
def test_invalid_comparison_inputs_are_rejected(observed, candidates):
    with pytest.raises(ValueError):
        compare_hypotheses(observed, candidates)


def test_aicc_is_undefined_for_too_many_parameters():
    y = np.linspace(0.0, 1.0, 8)
    result = compare_hypotheses(y, [
        HypothesisCandidate("too_complex", y, 7),
        HypothesisCandidate("simple", y + 0.1, 2),
    ])
    complex_score = next(score for score in result.scores if score.name == "too_complex")
    assert np.isinf(complex_score.aicc)
    assert complex_score.akaike_weight == 0.0