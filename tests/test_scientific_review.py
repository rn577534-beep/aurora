import numpy as np
import pytest

from aurora.scientific_review import review_candidate_predictions


def test_review_identifies_candidate_that_beats_baseline_and_reports_conditioning():
    x = np.linspace(-1.0, 1.0, 40)
    y = 2.0 * x + 0.1 * np.sin(8 * x)
    prediction = 2.0 * x
    baseline = np.zeros_like(y)
    design = np.column_stack((np.ones_like(x), x, x))
    report = review_candidate_predictions(
        y, prediction, baseline, parameter_count=2, design_matrix=design
    )
    assert report.assessment == "promising_on_supplied_holdout"
    assert report.skill_vs_baseline > 0
    assert report.design_rank == 2
    assert report.design_columns == 3
    assert any("rank-deficient" in item for item in report.warnings)
    assert any("does not establish" in item for item in report.warnings)


def test_review_flags_candidate_that_loses_to_baseline():
    y = np.linspace(0.0, 1.0, 30)
    report = review_candidate_predictions(
        y, np.zeros_like(y), y + 0.05, parameter_count=2
    )
    assert report.assessment == "weak_on_supplied_holdout"
    assert report.skill_vs_baseline < 0


def test_review_does_not_interpret_row_lag_when_order_is_unknown():
    y = np.linspace(0.0, 1.0, 20)
    report = review_candidate_predictions(
        y, y + 0.01, np.full_like(y, y.mean()), parameter_count=2
    )
    assert any("was not interpreted" in item for item in report.warnings)


@pytest.mark.parametrize(
    "observed,predicted,baseline",
    [
        ([1, 2, 3], [1, 2, 3], [1, 2, 3]),
        ([1, 2, 3, 4], [1, 2], [1, 2, 3, 4]),
        ([1, 2, 3, 4], [1, 2, 3, 4], [1, 2, float("nan"), 4]),
    ],
)
def test_review_rejects_invalid_prediction_arrays(observed, predicted, baseline):
    with pytest.raises(ValueError):
        review_candidate_predictions(observed, predicted, baseline, parameter_count=1)


def test_review_rejects_invalid_design_matrix():
    y = np.arange(10, dtype=float)
    with pytest.raises(ValueError, match="row-aligned"):
        review_candidate_predictions(
            y, y, np.zeros_like(y), parameter_count=1, design_matrix=np.ones((9, 1))
        )
