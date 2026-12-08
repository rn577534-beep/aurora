"""Run provenance-aware symbolic discovery on sampled trajectory CSV data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.discovery.timeseries import run_timeseries_ode_discovery


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--polynomial-degree", type=int, default=3)
    parser.add_argument("--max-candidates", type=int, default=64)
    args = parser.parse_args()

    report = run_timeseries_ode_discovery(
        args.manifest,
        args.csv,
        seed=args.seed,
        window=args.window,
        polynomial_degree=args.polynomial_degree,
        max_candidates=args.max_candidates,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\\n",
        encoding="utf-8",
    )
    print(f"Saved derivative-space ODE discovery report: {args.output}")


if __name__ == "__main__":
    main()
