"""Audit provenance links and sample overlap between two compatible datasets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.datasets.independence import audit_dataset_independence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, required=True)
    parser.add_argument("--target-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_dataset_independence(
        args.source_manifest, args.source_csv, args.target_manifest, args.target_csv
    )
    payload = report.to_dict()
    rendered = json.dumps(payload, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\\n", encoding="utf-8")
    if report.reasons:
        return 2
    if report.warnings:
        return 1
    # A clean metadata audit is not proof of independent sampling.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
