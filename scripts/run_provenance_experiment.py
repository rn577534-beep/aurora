from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.datasets.experiment import (
    frozen_model_from_report,
    run_provenance_linear_experiment,
    save_frozen_linear_model,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a group-disjoint train/validation/test linear baseline experiment."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-output", help="Optional path for the frozen JSON model artifact")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha-grid", type=float, nargs="+", default=[0, 0.001, 0.01, 0.1, 1, 10])
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    args = parser.parse_args()

    report = run_provenance_linear_experiment(
        args.manifest,
        args.csv,
        experiment_id=args.experiment_id,
        alpha_grid=tuple(args.alpha_grid),
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    if args.model_output:
        model = frozen_model_from_report(report)
        save_frozen_linear_model(model, args.model_output)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
