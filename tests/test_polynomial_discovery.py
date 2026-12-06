import numpy as np
import pytest

from aurora.discovery.polynomial import SparsePolynomialDiscovery


def test_recovers_simple_quadratic_relationship():
    x = np.linspace(-2.0, 2.0, 250).reshape(-1, 1)
    y = 3.0 + 2.0 * x[:, 0] - 0.5 * x[:, 0] ** 2

    result = SparsePolynomialDiscovery(
        degree=2, threshold=1e-8, random_state=7
    ).discover(x, y, feature_names=["x"])

    assert result.status == "candidate"
    assert result.candidate.metrics is not None
    assert result.candidate.metrics.test_rmse < 1e-7
    assert result.candidate.metrics.test_r2 > 0.999999
    assert "x" in result.candidate.equation


def test_rejects_non_finite_input():
    x = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [np.nan]])
    y = np.arange(8, dtype=float)

    with pytest.raises(ValueError, match="finite"):
        SparsePolynomialDiscovery().discover(x, y)


def test_rejects_mismatched_rows():
    x = np.arange(10, dtype=float)
    y = np.arange(9, dtype=float)

    with pytest.raises(ValueError, match="same number of rows"):
        SparsePolynomialDiscovery().discover(x, y)


def test_rejects_unsafe_feature_names():
    x = np.linspace(0.0, 1.0, 20)
    y = 2.0 * x + 1.0

    with pytest.raises(ValueError, match="identifiers"):
        SparsePolynomialDiscovery().discover(x, y, feature_names=["x + 1"])


def test_split_is_reproducible():
    engine = SparsePolynomialDiscovery(random_state=123)
    train_a, test_a = engine._split(100)
    train_b, test_b = engine._split(100)

    np.testing.assert_array_equal(train_a, train_b)
    np.testing.assert_array_equal(test_a, test_b)


def test_recovers_two_feature_sparse_equation_with_different_scales():
    x1 = np.linspace(-2.0, 2.0, 300)
    rng = np.random.default_rng(31)
    x2 = rng.uniform(-100.0, 100.0, 300)
    x = np.column_stack([x1, x2])
    y = 1.5 + 2.0 * x1 - 0.25 * x2

    result = SparsePolynomialDiscovery(
        degree=1, threshold=1e-8, random_state=11
    ).discover(x, y, feature_names=["position", "time"])

    assert result.candidate.metrics is not None
    assert result.candidate.metrics.test_rmse < 1e-6
    assert result.candidate.metrics.test_r2 > 0.999999
    assert len(result.candidate.terms) == 3
    assert result.candidate.metadata["normalized_design_rank"] == 3


def test_noisy_data_reports_finite_metrics_and_conditioning():
    rng = np.random.default_rng(19)
    x = np.linspace(-1.0, 1.0, 400)
    y = 2.0 - 0.7 * x + 0.3 * x**2 + rng.normal(0.0, 0.03, x.size)

    result = SparsePolynomialDiscovery(
        degree=2, threshold=1e-5, random_state=5
    ).discover(x, y, feature_names=["x"])

    metrics = result.candidate.metrics
    assert metrics is not None
    assert np.isfinite(metrics.train_rmse)
    assert np.isfinite(metrics.test_rmse)
    assert np.isfinite(metrics.test_r2)
    assert np.isfinite(result.candidate.metadata["normalized_design_condition_number"])


def test_discovery_accepts_explicit_group_aware_train_test_indices():
    x = np.linspace(-2.0, 2.0, 40)
    y = 1.0 + 2.0 * x
    train = np.arange(0, 30)
    test = np.arange(30, 40)
    result = SparsePolynomialDiscovery(
        degree=1, threshold=1e-9
    ).discover(x, y, feature_names=["x"], split_indices=(train, test))
    np.testing.assert_array_equal(result.provenance["train_indices"], train.tolist())
    np.testing.assert_array_equal(result.provenance["test_indices"], test.tolist())
    assert result.candidate.metrics.test_rmse < 1e-7


@pytest.mark.parametrize(
    "train, test, message",
    [
        ([0, 1, 2], [2, 3, 4, 5, 6, 7], "unique and disjoint"),
        ([0, 1, 2], [4, 5, 6, 7], "cover every observation"),
        ([0, 1, 2, 99], [3, 4, 5, 6, 7], "out of range"),
    ],
)
def test_custom_split_rejects_leakage_or_incomplete_partitions(train, test, message):
    x = np.arange(8, dtype=float)
    y = 2.0 * x + 1.0
    with pytest.raises(ValueError, match=message):
        SparsePolynomialDiscovery(degree=1).discover(
            x, y, feature_names=["x"], split_indices=(train, test)
        )
