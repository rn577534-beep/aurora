import numpy as np

from scripts.benchmark_airfoil_real_data import _regression_baselines


def test_grouped_baselines_use_training_only_statistics_and_score_same_holdout():
    rng = np.random.default_rng(12)
    features = rng.normal(size=(80, 5))
    target = 7.0 + features @ np.array([1.5, -2.0, 0.25, 3.0, -0.5])
    train = np.arange(60)
    test = np.arange(60, 80)

    results = _regression_baselines(features, target, train, test)

    assert set(results) == {"train_mean", "linear_least_squares"}
    assert results["linear_least_squares"]["test_rmse_db"] < 1e-10
    assert results["linear_least_squares"]["test_r2"] > 0.999999
    assert results["train_mean"]["test_rmse_db"] > 0.0
    assert np.isfinite(
        [value for model in results.values() for value in model.values()]
    ).all()
