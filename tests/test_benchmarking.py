import numpy as np
import pytest

from aurora.benchmarking import paired_rmse_comparison


def test_paired_rmse_comparison_reports_direction_and_split_stability():
    report = paired_rmse_comparison(
        [10.0, 12.0, 8.0], [8.0, 13.0, 8.0],
        reference_name="linear", candidate_name="sparse",
    )
    assert report["paired_split_count"] == 3
    assert report["candidate_better_splits"] == 1
    assert report["reference_better_splits"] == 1
    assert report["tied_splits"] == 1
    assert report["median_absolute_rmse_reduction"] == pytest.approx(0.0)
    assert report["median_relative_rmse_reduction_percent"] == pytest.approx(0.0)
    assert "not a confidence interval" in report["interpretation"]


@pytest.mark.parametrize(
    "reference,candidate",
    [
        ([1.0], [0.5]),
        ([1.0, 2.0], [1.0]),
        ([1.0, np.nan], [0.5, 1.0]),
        ([0.0, 2.0], [0.0, 1.0]),
        ([1.0, 2.0], [-1.0, 1.0]),
    ],
)
def test_paired_rmse_comparison_rejects_invalid_inputs(reference, candidate):
    with pytest.raises(ValueError):
        paired_rmse_comparison(reference, candidate, reference_name="a", candidate_name="b")
