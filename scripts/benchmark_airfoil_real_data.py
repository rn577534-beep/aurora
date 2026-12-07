"""Compare sparse discovery with simple baselines on UCI Airfoil Self-Noise."""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from aurora.baselines import regression_baselines as _regression_baselines
from aurora.benchmarking import paired_rmse_comparison
from aurora.datasets.airfoil import COLUMN_NAMES
from aurora.discovery.expression_tree import discover_expression_basis, evaluate_expression
from aurora.discovery.polynomial import SparsePolynomialDiscovery
from aurora.validation import make_grouped_split_indices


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
        split = make_grouped_split_indices(
            features[:, 1:5], test_fraction=0.2, validation_fraction=0.2,
            random_state=seed,
        )
        train, validation, test = split.train, split.validation, split.test
        observed_group_count = int(np.unique(features[:, 1:5], axis=0).shape[0])
        if group_count is None:
            group_count = observed_group_count
        elif group_count != observed_group_count:
            raise RuntimeError("experimental group count changed between repeats")

        baselines = _regression_baselines(features, target, train, test, target_unit="db")
        polynomial_rows = np.concatenate((train, test))
        polynomial_train = np.arange(train.size, dtype=np.int64)
        polynomial_test = np.arange(train.size, polynomial_rows.size, dtype=np.int64)
        discovery = SparsePolynomialDiscovery(
            degree=2, threshold=1e-7, random_state=seed
        ).discover(
            features[polynomial_rows],
            target[polynomial_rows],
            feature_names=(
                "frequency", "angle", "chord", "flow_speed", "displacement_thickness"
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
        metrics = discovery.candidate.metrics
        if metrics is None:
            raise RuntimeError("discovery engine did not return held-out metrics")
        results.append({
            "seed": seed,
            "train_rows": metrics.train_count,
            "validation_rows": int(validation.size),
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
            "expression_tree": {
                "test_rmse_db": tree_rmse,
                "test_r2": tree_r2,
                "train_derivative_rmse": tree_fit.training_rmse,
                "validation_rmse": tree_fit.validation_rmse,
                "selected_terms": [feature.canonical() for feature in tree_fit.features],
                "coefficients": list(tree_fit.coefficients),
                "candidate_features": tree_fit.candidate_count,
                "input_scaling": "training-only standardization; reported tree is in normalized coordinates",
            },
        })

    def metric_values(model: str, metric: str) -> np.ndarray:
        if model in {"sparse_polynomial", "expression_tree"}:
            return np.asarray([r[model][metric] for r in results], dtype=float)
        return np.asarray([r["baselines"][model][metric] for r in results], dtype=float)

    summary = {}
    for model in ("train_mean", "linear_least_squares", "sparse_polynomial", "expression_tree"):
        rmse = metric_values(model, "test_rmse_db")
        r2 = metric_values(model, "test_r2")
        summary[model] = {
            "median_test_rmse_db": float(np.median(rmse)),
            "min_test_rmse_db": float(np.min(rmse)),
            "max_test_rmse_db": float(np.max(rmse)),
            "median_test_r2": float(np.median(r2)),
        }

    paired_comparison = paired_rmse_comparison(
        metric_values("linear_least_squares", "test_rmse_db"),
        metric_values("sparse_polynomial", "test_rmse_db"),
        reference_name="linear_least_squares",
        candidate_name="sparse_polynomial",
    )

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
            "expression_tree": "AURORA sparse multi-term expression trees, max 4 terms; validation-selected; input coordinates standardized on training rows",
        },
        "repeats": repeats,
        "summary": summary,
        "paired_comparison_vs_linear": paired_comparison,
        "paired_expression_tree_vs_linear": paired_rmse_comparison(
            metric_values("linear_least_squares", "test_rmse_db"),
            metric_values("expression_tree", "test_rmse_db"),
            reference_name="linear_least_squares", candidate_name="expression_tree",
        ),
        "runs": results,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "interpretation_limits": [
            "All models use identical group-disjoint train/test rows; expression trees additionally use a disjoint validation partition.",
            "Expression-tree equations are expressed in training-standardized coordinates, not raw physical units.",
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
