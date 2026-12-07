"""Reusable simple regression baselines for scientific benchmark protocols."""
from __future__ import annotations

import numpy as np


def regression_baselines(
    features: np.ndarray,
    target: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    *,
    target_unit: str,
) -> dict[str, dict[str, float]]:
    """Fit a training-mean and standardized ordinary-least-squares reference."""
    if not target_unit.strip():
        raise ValueError("target_unit must be a non-empty label")
    x_train, x_test = features[train], features[test]
    y_train, y_test = target[train], target[test]

    def score(prediction: np.ndarray) -> dict[str, float]:
        rmse = float(np.sqrt(np.mean((y_test - prediction) ** 2)))
        denominator = float(np.sum((y_test - np.mean(y_test)) ** 2))
        r2 = (
            1.0 - float(np.sum((y_test - prediction) ** 2)) / denominator
            if denominator > 0.0 else float("nan")
        )
        return {f"test_rmse_{target_unit}": rmse, "test_r2": r2}

    mean_prediction = np.full(y_test.shape, float(np.mean(y_train)))
    means = np.mean(x_train, axis=0)
    scales = np.std(x_train, axis=0)
    scales = np.where(scales > 0.0, scales, 1.0)
    design_train = np.column_stack((np.ones(x_train.shape[0]), (x_train - means) / scales))
    design_test = np.column_stack((np.ones(x_test.shape[0]), (x_test - means) / scales))
    coefficients = np.linalg.lstsq(design_train, y_train, rcond=None)[0]
    return {
        "train_mean": score(mean_prediction),
        "linear_least_squares": score(design_test @ coefficients),
    }
