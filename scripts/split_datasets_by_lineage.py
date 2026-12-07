from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.datasets.splitting import split_datasets_by_lineage


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Split verified dataset files without separating declared provenance components."
    )
    parser.add_argument("--root", required=True, help="Directory containing CSV/provenance pairs")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve(strict=True)
    manifests = sorted(root.rglob("*.provenance.json"))
    report = split_datasets_by_lineage(
        manifests,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
