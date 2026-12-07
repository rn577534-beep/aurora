"""Measure runtime and solver-owned memory scaling for the FDTD baselines.

These are machine-specific software performance measurements, not accuracy claims.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from aurora.electromagnetics.fdtd1d import FDTD1DConfig, simulate_fdtd_1d
from aurora.electromagnetics.fdtd2d import FDTD2DTMzConfig, simulate_fdtd_2d_tmz


def _measure(run, repeats: int) -> dict[str, float | int]:
    durations = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = run()
        durations.append(time.perf_counter() - started)
    assert result is not None
    median = statistics.median(durations)
    return {
        "repeats": repeats,
        "median_seconds": median,
        "min_seconds": min(durations),
        "max_seconds": max(durations),
        "steps_completed": result.execution_usage.steps_completed
        if result.execution_usage is not None else 0,
    }


def benchmark(*, repeats: int = 3) -> dict[str, object]:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    cases: list[dict[str, object]] = []
    c0 = 299_792_458.0

    for cells, steps in ((256, 200), (512, 400), (1024, 800)):
        dx = 1e-3
        dt = 0.5 * dx / c0
        cfg = FDTD1DConfig(
            cells=cells, steps=steps, dx=dx, dt=dt,
            source_index=cells // 3, source_amplitude=1.0,
            source_center_time=8 * dt, source_width=3 * dt,
        )
        estimated_bytes = 8 * (
            (steps + 1) * cells + steps * (cells - 1)
            + 2 * (steps + 1) + steps
        )
        timing = _measure(lambda cfg=cfg: simulate_fdtd_1d(cfg), repeats)
        updates = cells * steps
        cases.append({
            "solver": "fdtd1d", "cells": cells, "steps": steps,
            "estimated_solver_bytes": estimated_bytes,
            "cell_updates": updates,
            "cell_updates_per_second": updates / timing["median_seconds"],
            **timing,
        })

    for n, steps in ((24, 80), (40, 120), (56, 160)):
        dx = dy = 1e-3
        dt = 0.45 * dx / (c0 * np.sqrt(2.0))
        cfg = FDTD2DTMzConfig(
            nx=n, ny=n, steps=steps, dx=dx, dy=dy, dt=dt,
            source_i=n // 2, source_j=n // 2,
            source_amplitude=1.0, source_center_time=8 * dt,
            source_width=3 * dt, boundary_condition="mur1",
        )
        estimated_bytes = 8 * (
            (steps + 1) * n * n
            + steps * n * (n - 1)
            + steps * (n - 1) * n
            + steps + 1
        )
        timing = _measure(lambda cfg=cfg: simulate_fdtd_2d_tmz(cfg), repeats)
        updates = n * n * steps
        cases.append({
            "solver": "fdtd2d_tmz_mur1", "nx": n, "ny": n, "steps": steps,
            "estimated_solver_bytes": estimated_bytes,
            "cell_updates": updates,
            "cell_updates_per_second": updates / timing["median_seconds"],
            **timing,
        })

    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "method": (
            "Median wall-clock over repeated full-history simulations. "
            "Memory is the solver's analytical NumPy-array estimate, not RSS "
            "or total process memory. Cell-updates/s is a rough workload "
            "normalizer, not a cross-solver FLOP metric."
        ),
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--output", type=Path,
        default=Path("artifacts/performance/fdtd-performance.json"),
    )
    args = parser.parse_args()
    report = benchmark(repeats=args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for case in report["cases"]:
        print(
            f"{case['solver']}: {case['cell_updates_per_second']:.0f} cell-updates/s, "
            f"{case['median_seconds']:.4f}s median, "
            f"{case['estimated_solver_bytes'] / 1024**2:.2f} MiB estimated arrays"
        )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
