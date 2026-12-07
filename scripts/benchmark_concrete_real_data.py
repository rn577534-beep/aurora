"""Compare AURORA and generic baselines on UCI concrete test measurements."""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from aurora.datasets.concrete import COLUMN_NAMES
from aurora.datasets.airfoil import make_group_holdout_indices
from aurora.discovery.polynomial import SparsePolynomialDiscovery


def _baseline_scores(
    features: np.ndarray, target: np.ndarray, train: np.ndarray, test: np.ndarray
) -> dict[str, dict[str, float]]:
    x_train, x_test = features[train], features[test]
    y_train, y_test = target[train], target[test]

    def score(prediction: np.ndarray) -> dict[str, float]:
        residual = y_test - prediction
        rmse = float(np.sqrt(np.mean(residual**2)))
        denominator = float(np.sum((y_test - np.mean(y_test)) ** 2))
        r2 = 1.0 - float(np.sum(residual**2)) / denominator if denominator > 0 else float("nan")
        return {"test_rmse_mpa": rmse, "test_r2": r2}

    mean_prediction = np.full(y_test.shape, float(np.mean(y_train)))
    means = np.mean(x_train, axis=0)
    scales = np.std(x_train, axis=0)
    scales = np.where(scales > 0, scales, 1.0)
    design_train = np.column_stack((np.ones(len(train)), (x_train - means) / scales))
    design_test = np.column_stack((np.ones(len(test)), (x_test - means) / scales))
    coefficients = np.linalg.lstsq(design_train, y_train, rcond=None)[0]
    return {
        "train_mean": score(mean_prediction),
        "linear_least_squares": score(design_test @ coefficients),
    }


def benchmark(csv_path: Path, provenance_path: Path, *, repeats: int = 10) -> dict:
    """Evaluate identical repeated recipe-group holdouts across three models."""
    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    metadata = json.loads(provenance_path.read_text(encoding="utf-8"))
    if metadata.get("dataset_id") != "uci-concrete-compressive-strength-165":
        raise ValueError("provenance file does not identify the expected UCI concrete dataset")
    data = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=float)
    if data.dtype.names != COLUMN_NAMES:
        raise ValueError("CSV headers do not match the curated concrete schema")
    matrix = np.column_stack([data[name] for name in COLUMN_NAMES])
    if matrix.shape != (1030, 9) or not np.isfinite(matrix).all():
        raise ValueError("expected 1030 complete finite measurements")

    features, target = matrix[:, :8], matrix[:, 8]
    # Keep all testing ages for an identical ingredient recipe in one partition.
    results = []
    group_count = None
    for seed in range(repeats):
        train, test, observed_groups = make_group_holdout_indices(
            features[:, :7], test_fraction=0.2, random_state=seed
        )
        if group_count is None:
            group_count = observed_groups
        elif group_count != observed_groups:
            raise RuntimeError("ingredient recipe group count changed between repeats")
        baselines = _baseline_scores(features, target, train, test)
        discovered = SparsePolynomialDiscovery(
            degree=2, threshold=1e-7, random_state=seed
        ).discover(
            features,
            target,
            feature_names=(
                "cement", "blast_furnace_slag", "fly_ash", "water",
                "superplasticizer", "coarse_aggregate", "fine_aggregate", "age_days",
            ),
            split_indices=(train, test),
        )
        metrics = discovered.candidate.metrics
        if metrics is None:
            raise RuntimeError("discovery engine did not return held-out metrics")
        results.append({
            "seed": seed,
            "train_rows": metrics.train_count,
            "test_rows": metrics.test_count,
            "baselines": baselines,
            "sparse_polynomial": {
                "test_rmse_mpa": metrics.test_rmse,
                "test_r2": metrics.test_r2,
                "train_rmse_mpa": metrics.train_rmse,
                "selected_terms": len(discovered.candidate.terms),
                "equation": discovered.candidate.equation,
                "warnings": list(discovered.warnings),
            },
        })

    summary = {}
    for model in ("train_mean", "linear_least_squares", "sparse_polynomial"):
        if model == "sparse_polynomial":
            rmse = np.asarray([row[model]["test_rmse_mpa"] for row in results])
            r2 = np.asarray([row[model]["test_r2"] for row in results])
        else:
            rmse = np.asarray([row["baselines"][model]["test_rmse_mpa"] for row in results])
            r2 = np.asarray([row["baselines"][model]["test_r2"] for row in results])
        summary[model] = {
            "median_test_rmse_mpa": float(np.median(rmse)),
            "min_test_rmse_mpa": float(np.min(rmse)),
            "max_test_rmse_mpa": float(np.max(rmse)),
            "median_test_r2": float(np.median(r2)),
        }

    unique_recipes, recipe_counts = np.unique(features[:, :7], axis=0, return_counts=True)
    return {
        "dataset_id": metadata["dataset_id"],
        "dataset_title": metadata["title"],
        "source_doi": metadata["doi"],
        "license": metadata["license"],
        "csv_sha256": metadata["csv_sha256"],
        "row_count": int(matrix.shape[0]),
        "unique_ingredient_recipes": int(unique_recipes.shape[0]),
        "largest_recipe_group_rows": int(np.max(recipe_counts)),
        "grouping_columns": list(COLUMN_NAMES[:7]),
        "split_policy": "hold out complete identical ingredient recipes; no specimen/batch IDs supplied",
        "models": {
            "train_mean": "constant training-target mean",
            "linear_least_squares": "ordinary least squares with training-only standardization",
            "sparse_polynomial": "AURORA SparsePolynomialDiscovery, degree=2, threshold=1e-7",
        },
        "repeats": repeats,
        "summary": summary,
        "runs": results,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "interpretation_limits": [
            "The source supplies no laboratory, specimen, or batch identifiers.",
            "Ingredient recipe grouping prevents identical recipes crossing splits but cannot prove independent specimens.",
            "Results are predictive evaluation on one public concrete dataset, not a constitutive law.",
            "No domain-expert concrete constitutive model baseline is included.",
            "This dataset does not certify concrete mix suitability or structural safety.",
            "No hyperparameter tuning was performed on held-out recipes.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path,
        default=Path("artifacts/real-data/concrete-compressive-strength/concrete_compressive_strength.csv"),
    )
    parser.add_argument(
        "--provenance", type=Path,
        default=Path("artifacts/real-data/concrete-compressive-strength/concrete_compressive_strength.provenance.json"),
    )
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--output", type=Path,
        default=Path("artifacts/real-data/concrete-compressive-strength/benchmark-report.json"),
    )
    args = parser.parse_args()
    report = benchmark(args.data, args.provenance, repeats=args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for model, metrics in report["summary"].items():
        print(
            f"{model}: median RMSE={metrics['median_test_rmse_mpa']:.4f} MPa, "
            f"median R²={metrics['median_test_r2']:.4f}"
        )
    print(f"Benchmark report: {args.output}")


if __name__ == "__main__":
    main()
