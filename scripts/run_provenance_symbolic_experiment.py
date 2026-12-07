from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.datasets.experiment import (
    run_provenance_symbolic_experiment,
    save_frozen_symbolic_model,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run provenance-aware symbolic discovery with a frozen held-out test."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-terms", type=int, default=3)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--max-nodes", type=int, default=4)
    parser.add_argument("--max-candidates", type=int, default=96)
    args = parser.parse_args()

    report, model = run_provenance_symbolic_experiment(
        args.manifest,
        args.csv,
        experiment_id=args.experiment_id,
        seed=args.seed,
        max_terms=args.max_terms,
        max_depth=args.max_depth,
        max_nodes=args.max_nodes,
        max_candidates=args.max_candidates,
    )
    report_path = Path(args.output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report.to_dict(), indent=2, allow_nan=False) + chr(10),
        encoding="utf-8",
    )
    save_frozen_symbolic_model(model, args.model_output)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
