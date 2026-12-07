"""Run a frozen linear baseline on a compatible second dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.datasets.cross_dataset import run_frozen_linear_cross_dataset_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--source-csv", required=True, type=Path)
    parser.add_argument("--target-manifest", required=True, type=Path)
    parser.add_argument("--target-csv", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_frozen_linear_cross_dataset_evaluation(
        args.source_manifest, args.source_csv, args.target_manifest, args.target_csv
    )
    rendered = json.dumps(report.to_dict(), indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
