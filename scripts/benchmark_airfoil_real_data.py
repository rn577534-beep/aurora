"""Compare sparse discovery with simple baselines on UCI Airfoil Self-Noise."""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from aurora.datasets.airfoil import COLUMN_NAMES, make_group_holdout_indices
from aurora.discovery.polynomial import SparsePolynomialDiscovery


def _regression_baselines(
    features: np.ndarray,
    target: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Fit train-mean and standardized ordinary-least-squares baselines."""
    x_train, x_test = features[train], features[test]
    y_train, y_test = target[train], target[test]

    def score(prediction: np.ndarray) -> dict[str, float]:
        rmse = float(np.sqrt(np.mean((y_test - prediction) ** 2)))
        denominator = float(np.sum((y_test - np.mean(y_test)) ** 2))
        r2 = (
            1.0 - float(np.sum((y_test - prediction) ** 2)) / denominator
            if denominator > 0.0 else float("nan")
        )
        return {"test_rmse_db": rmse, "test_r2": r2}

    mean_prediction = np.full(y_test.shape, float(np.mean(y_train)))
    means = np.mean(x_train, axis=0)
    scales = np.std(x_train, axis=0)
    scales = np.where(scales > 0.0, scales, 1.0)
    design_train = np.column_stack((np.ones(x_train.shape[0]), (x_train - means) / scales))
    design_test = np.column_stack((np.ones(x_test.shape[0]), (x_test - means) / scales))
    coefficients = np.linalg.lstsq(design_train, y_train, rcond=None)[0]
    linear_prediction = design_test @ coefficients
    return {
        "train_mean": score(mean_prediction),
        "linear_least_squares": score(linear_prediction),
    }


def benchmark(csv_path: Path, provenance_path: Path, *, repeats: int = 5) -> dict:
    """Evaluate three models across identical repeated held-out condition groups."""
    if repeats < 2:
        raise ValueError("repeats must be at least 2 for a repeatability report")
    metadata = json.loads(provenance_path.read_text(encoding="utf-8"))
    if metadata.get("dataset_id") != "uci-airfoil-self-noise-291":
        raise ValueError("provenance file does not identify the expected UCI dataset")
    data = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=float)
    if data.dtype.names != COLUMN_NAMES:
        raise ValueError("CSV headers do not match the curated Airfoil Self-Noise schema")
    matrix = np.column_stack([data[name] for name in COLUMN_NAMES])
    if matrix.shape != (1503, 6) or not np.isfinite(matrix).all():
        raise ValueError("expected 1503 complete finite measurements")

    features, target = matrix[:, :5], matrix[:, 5]
    results = []
    group_count = None
    for seed in range(repeats):
        train, test, observed_group_count = make_group_holdout_indices(
            features[:, 1:5], test_fraction=0.2, random_state=seed
        )
        if group_count is None:
            group_count = observed_group_count
        elif group_count != observed_group_count:
            raise RuntimeError("experimental group count changed between repeats")

        baselines = _regression_baselines(features, target, train, test)
        discovery = SparsePolynomialDiscovery(
            degree=2, threshold=1e-7, random_state=seed
        ).discover(
            features,
            target,
            feature_names=(
                "frequency", "angle", "chord", "flow_speed", "displacement_thickness"
            ),
            split_indices=(train, test),
        )
        metrics = discovery.candidate.metrics
        if metrics is None:
            raise RuntimeError("discovery engine did not return held-out metrics")
        results.append({
            "seed": seed,
            "train_rows": metrics.train_count,
            "test_rows": metrics.test_count,
            "baselines": baselines,
            "sparse_polynomial": {
                "test_rmse_db": metrics.test_rmse,
                "test_r2": metrics.test_r2,
                "train_rmse_db": metrics.train_rmse,
                "selected_terms": len(discovery.candidate.terms),
                "equation": discovery.candidate.equation,
                "warnings": list(discovery.warnings),
            },
        })

    def metric_values(model: str, metric: str) -> np.ndarray:
        if model == "sparse_polynomial":
            return np.asarray([r[model][metric] for r in results], dtype=float)
        return np.asarray([r["baselines"][model][metric] for r in results], dtype=float)

    summary = {}
    for model in ("train_mean", "linear_least_squares", "sparse_polynomial"):
        rmse = metric_values(model, "test_rmse_db")
        r2 = metric_values(model, "test_r2")
        summary[model] = {
            "median_test_rmse_db": float(np.median(rmse)),
            "min_test_rmse_db": float(np.min(rmse)),
            "max_test_rmse_db": float(np.max(rmse)),
            "median_test_r2": float(np.median(r2)),
        }

    return {
        "dataset_id": metadata["dataset_id"],
        "dataset_title": metadata["title"],
        "source_doi": metadata["doi"],
        "license": metadata["license"],
        "csv_sha256": metadata["csv_sha256"],
        "row_count": int(matrix.shape[0]),
        "grouping_columns": [
            "angle_of_attack_deg", "chord_length_m", "free_stream_velocity_m_s",
            "suction_side_displacement_thickness_m"
        ],
        "experimental_group_count": group_count,
        "split_policy": "hold out complete unique experimental-condition groups",
        "models": {
            "train_mean": "constant prediction equal to training-target mean",
            "linear_least_squares": "ordinary least squares with training-standardized inputs and intercept",
            "sparse_polynomial": "AURORA SparsePolynomialDiscovery, degree=2, threshold=1e-7",
        },
        "repeats": repeats,
        "summary": summary,
        "runs": results,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "interpretation_limits": [
            "All three models use exactly the same grouped train/test rows for each seed.",
            "This is a predictive comparison on one published wind-tunnel dataset.",
            "Grouping holds out complete recorded conditions but does not prove statistical independence.",
            "A lower prediction error does not establish a validated aeroacoustic law or causal explanation.",
            "No hyperparameter tuning was performed on the held-out groups.",
            "The dB target is logarithmic and is not treated as a linearly scalable SI quantity.",
            "The simple linear model is a generic statistical baseline, not a domain-expert physical model.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path,
        default=Path("artifacts/real-data/airfoil-self-noise/airfoil_self_noise.csv"),
    )
    parser.add_argument(
        "--provenance", type=Path,
        default=Path("artifacts/real-data/airfoil-self-noise/airfoil_self_noise.provenance.json"),
    )
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("airfoil-real-data-benchmark.json"))
    args = parser.parse_args()
    report = benchmark(args.data, args.provenance, repeats=args.repeats)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for model, metrics in report["summary"].items():
        print(
            f"{model}: median RMSE={metrics['median_test_rmse_db']:.4f} dB, "
            f"median R²={metrics['median_test_r2']:.4f}"
        )
    print(f"Benchmark report: {args.output}")


if __name__ == "__main__":
    main()
