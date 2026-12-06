import numpy as np
import pytest

from aurora.evaluation import (
    bootstrap_linear_coefficient_intervals,
    compare_candidates,
    residual_diagnostics,
)


def test_residual_diagnostics_detect_bias_and_serial_structure():
    x = np.arange(100, dtype=float)
    residual = 2.0 + 0.8 * np.sin(x / 8.0)
    report = residual_diagnostics(residual, np.zeros_like(residual))
    assert report.rmse > 1.0
    assert report.mean > 1.5
    assert report.lag1_correlation is not None
    assert len(report.warnings) >= 1


def test_candidate_comparison_ranks_better_fit_first():
    y = np.linspace(0.0, 1.0, 30)
    good = y + 0.01 * np.sin(np.arange(30))
    poor = np.zeros_like(y)
    ranked = compare_candidates(y, [("poor", poor, 2), ("good", good, 2)])
    assert ranked[0].name == "good"
    assert ranked[0].aicc < ranked[1].aicc


def test_candidate_comparison_rejects_insufficient_sample_size():
    with pytest.raises(ValueError, match="not enough observations"):
        compare_candidates(np.arange(4), [("too-large", np.arange(4), 3)])


def test_bootstrap_intervals_cover_exact_linear_coefficients():
    x = np.column_stack((np.ones(100), np.linspace(-2.0, 2.0, 100)))
    y = 1.25 + 2.5 * x[:, 1]
    intervals = bootstrap_linear_coefficient_intervals(
        x, y, repetitions=100, random_state=3
    )
    assert intervals[0][0] <= 1.25 <= intervals[0][1]
    assert intervals[1][0] <= 2.5 <= intervals[1][1]


def test_bootstrap_is_reproducible():
    rng = np.random.default_rng(4)
    x = np.column_stack((np.ones(80), rng.normal(size=80)))
    y = 1.0 + 0.7 * x[:, 1] + rng.normal(0, 0.1, 80)
    first = bootstrap_linear_coefficient_intervals(x, y, repetitions=80)
    second = bootstrap_linear_coefficient_intervals(x, y, repetitions=80)
    assert first == second
