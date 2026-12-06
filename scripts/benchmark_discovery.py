"""Reproducible synthetic benchmark for AURORA's baseline equation discovery.

All generated observations are mathematical test fixtures, not empirical science data.
Run: python scripts/benchmark_discovery.py --samples 2000 --repeats 5
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from aurora.discovery.polynomial import SparsePolynomialDiscovery


def run_case(samples: int, noise: float, repeats: int, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2.0, 2.0, size=(samples, 2))
    clean = 1.2 + 2.0 * x[:, 0] - 0.75 * x[:, 1] + 0.4 * x[:, 0] ** 2
    y = clean + rng.normal(0.0, noise, size=samples)

    durations: list[float] = []
    test_rmse: list[float] = []
    test_r2: list[float] = []
    term_counts: list[int] = []
    for repeat in range(repeats):
        engine = SparsePolynomialDiscovery(
            degree=2, threshold=1e-5, random_state=seed + repeat
        )
        started = time.perf_counter()
        result = engine.discover(x, y, feature_names=["x_position", "x_velocity"])
        durations.append(time.perf_counter() - started)
        metrics = result.candidate.metrics
        if metrics is None:
            raise RuntimeError("Discovery returned no evaluation metrics")
        test_rmse.append(metrics.test_rmse)
        test_r2.append(metrics.test_r2)
        term_counts.append(len(result.candidate.terms))

    return {
        "noise_std": noise,
        "samples": samples,
        "repeats": repeats,
        "median_runtime_seconds": float(np.median(durations)),
        "runtime_p95_seconds": float(np.percentile(durations, 95)),
        "median_test_rmse": float(np.median(test_rmse)),
        "test_rmse_interval_95_percentile": [float(v) for v in np.percentile(test_rmse, [2.5, 97.5])],
        "median_test_r2": float(np.median(test_r2)),
        "test_r2_interval_95_percentile": [float(v) for v in np.percentile(test_r2, [2.5, 97.5])],
        "median_selected_terms": float(np.median(term_counts)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results.json"))
    args = parser.parse_args()
    if args.samples < 20 or args.repeats < 1:
        parser.error("--samples must be >= 20 and --repeats must be >= 1")

    report = {
        "benchmark_type": "synthetic_controlled_fixture_not_empirical_evidence",
        "engine": "sparse-polynomial-discovery",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "seed": args.seed,
        "cases": [
            run_case(args.samples, noise, args.repeats, args.seed)
            for noise in (0.0, 0.01, 0.05, 0.1)
        ],
        "interpretation": (
            "Compare noise sensitivity and runtime only within this controlled "
            "synthetic setup. These results do not establish scientific validity."
        ),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
