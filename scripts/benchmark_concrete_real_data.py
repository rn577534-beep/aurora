"""Compare AURORA and generic baselines on UCI concrete test measurements."""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from aurora.baselines import regression_baselines as _baseline_scores
from aurora.benchmarking import paired_rmse_comparison
from aurora.datasets.concrete import COLUMN_NAMES
from aurora.discovery.expression_tree import discover_expression_basis, evaluate_expression
from aurora.discovery.polynomial import SparsePolynomialDiscovery
from aurora.validation import make_grouped_split_indices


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
        split = make_grouped_split_indices(
            features[:, :7], test_fraction=0.2, validation_fraction=0.2,
            random_state=seed,
        )
        train, validation, test = split.train, split.validation, split.test
        observed_groups = int(np.unique(features[:, :7], axis=0).shape[0])
        if group_count is None:
            group_count = observed_groups
        elif group_count != observed_groups:
            raise RuntimeError("ingredient recipe group count changed between repeats")
        baselines = _baseline_scores(features, target, train, test, target_unit="mpa")
        polynomial_rows = np.concatenate((train, test))
        polynomial_train = np.arange(train.size, dtype=np.int64)
        polynomial_test = np.arange(train.size, polynomial_rows.size, dtype=np.int64)
        discovered = SparsePolynomialDiscovery(
            degree=2, threshold=1e-7, random_state=seed
        ).discover(
            features[polynomial_rows],
            target[polynomial_rows],
            feature_names=(
                "cement", "blast_furnace_slag", "fly_ash", "water",
                "superplasticizer", "coarse_aggregate", "fine_aggregate", "age_days"
            ),
            split_indices=(polynomial_train, polynomial_test),
        )
        x_mean = np.mean(features[train], axis=0)
        x_scale = np.std(features[train], axis=0)
        x_scale = np.where(x_scale > 0.0, x_scale, 1.0)
        tree_train = (features[train] - x_mean) / x_scale
        tree_validation = (features[validation] - x_mean) / x_scale
        tree_test = (features[test] - x_mean) / x_scale
        tree_fit = discover_expression_basis(
            tree_train, target[train], tree_validation, target[validation],
            max_terms=4, max_depth=3, max_nodes=4, max_candidates=192,
        )
        tree_prediction = sum(
            coefficient * evaluate_expression(feature, tree_test)
            for feature, coefficient in zip(
                tree_fit.features, tree_fit.coefficients, strict=True
            )
        )
        tree_residual = target[test] - tree_prediction
        tree_rmse = float(np.sqrt(np.mean(tree_residual ** 2)))
        tree_denominator = float(np.sum((target[test] - np.mean(target[test])) ** 2))
        tree_r2 = (
            1.0 - float(np.sum(tree_residual ** 2)) / tree_denominator
            if tree_denominator > 0 else float("nan")
        )
        metrics = discovered.candidate.metrics
        if metrics is None:
            raise RuntimeError("discovery engine did not return held-out metrics")
        results.append({
            "seed": seed,
            "train_rows": metrics.train_count,
            "validation_rows": int(validation.size),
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
            "expression_tree": {
                "test_rmse_mpa": tree_rmse,
                "test_r2": tree_r2,
                "train_rmse": tree_fit.training_rmse,
                "validation_rmse": tree_fit.validation_rmse,
                "selected_terms": [feature.canonical() for feature in tree_fit.features],
                "coefficients": list(tree_fit.coefficients),
                "candidate_features": tree_fit.candidate_count,
                "input_scaling": "training-only standardization; reported tree is in normalized coordinates",
            },
        })

    summary = {}
    for model in ("train_mean", "linear_least_squares", "sparse_polynomial", "expression_tree"):
        if model in {"sparse_polynomial", "expression_tree"}:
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

    linear_rmse = [row["baselines"]["linear_least_squares"]["test_rmse_mpa"] for row in results]
    sparse_rmse = [row["sparse_polynomial"]["test_rmse_mpa"] for row in results]
    paired_comparison = paired_rmse_comparison(
        linear_rmse,
        sparse_rmse,
        reference_name="linear_least_squares",
        candidate_name="sparse_polynomial",
    )
    tree_rmse_values = [row["expression_tree"]["test_rmse_mpa"] for row in results]
    paired_tree_comparison = paired_rmse_comparison(
        linear_rmse,
        tree_rmse_values,
        reference_name="linear_least_squares",
        candidate_name="expression_tree",
    )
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
            "expression_tree": "AURORA sparse multi-term expression trees, max 4 terms; validation-selected; input coordinates standardized on training rows",
        },
        "repeats": repeats,
        "summary": summary,
        "paired_comparison_vs_linear": paired_comparison,
        "paired_expression_tree_vs_linear": paired_tree_comparison,
        "runs": results,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "interpretation_limits": [
            "The source supplies no laboratory, specimen, or batch identifiers.",
            "Ingredient recipe grouping prevents identical recipes crossing splits but cannot prove independent specimens.",
            "All models use identical group-disjoint train/test rows; expression trees additionally use a disjoint validation partition.",
            "Expression-tree equations are expressed in training-standardized coordinates, not raw physical units.",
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
