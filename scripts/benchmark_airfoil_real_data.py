"""Run a group-held-out sparse-polynomial baseline on UCI Airfoil Self-Noise."""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from aurora.datasets.airfoil import COLUMN_NAMES, make_group_holdout_indices
from aurora.discovery.polynomial import SparsePolynomialDiscovery


def benchmark(csv_path: Path, provenance_path: Path, *, repeats: int = 5) -> dict:
    """Evaluate across repeated held-out experimental-condition groups."""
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

    features = matrix[:, :5]
    target = matrix[:, 5]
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
            "train_rmse_db": metrics.train_rmse,
            "test_rmse_db": metrics.test_rmse,
            "test_r2": metrics.test_r2,
            "selected_terms": len(discovery.candidate.terms),
            "equation": discovery.candidate.equation,
            "warnings": list(discovery.warnings),
        })

    rmse = np.asarray([item["test_rmse_db"] for item in results], dtype=float)
    r2 = np.asarray([item["test_r2"] for item in results], dtype=float)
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
        "algorithm": "AURORA SparsePolynomialDiscovery, degree=2, threshold=1e-7",
        "repeats": repeats,
        "test_rmse_db_median": float(np.median(rmse)),
        "test_rmse_db_min": float(np.min(rmse)),
        "test_rmse_db_max": float(np.max(rmse)),
        "test_r2_median": float(np.median(r2)),
        "runs": results,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "interpretation_limits": [
            "This is a predictive benchmark on one published wind-tunnel dataset.",
            "Grouping holds out complete recorded conditions but does not prove statistical independence.",
            "The polynomial model is not a validated aeroacoustic law or causal explanation.",
            "No hyperparameter tuning was performed on the held-out groups.",
            "The dataset's dB target is retained as a logarithmic measurement and is not treated as a linear SI quantity.",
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
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("airfoil-real-data-benchmark.json"))
    args = parser.parse_args()
    report = benchmark(args.data, args.provenance, repeats=args.repeats)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Benchmark report: {args.output}")
    print(f"Median grouped-holdout RMSE: {report['test_rmse_db_median']:.4f} dB")
    print(f"Median grouped-holdout R²: {report['test_r2_median']:.4f}")


if __name__ == "__main__":
    main()
