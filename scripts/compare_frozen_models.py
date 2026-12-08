"""Compete frozen vector-field candidates on validation, then audit the winner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.discovery.frozen_model import load_frozen_model
from aurora.discovery.model_competition import compare_frozen_model_family


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--source-csv", required=True, type=Path)
    parser.add_argument("--validation-manifest", required=True, type=Path)
    parser.add_argument("--validation-csv", required=True, type=Path)
    parser.add_argument("--audit-manifest", required=True, type=Path)
    parser.add_argument("--audit-csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    models = [load_frozen_model(path) for path in args.model]
    result = compare_frozen_model_family(
        models,
        args.source_manifest,
        args.source_csv,
        args.validation_manifest,
        args.validation_csv,
        args.audit_manifest,
        args.audit_csv,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Selected model: {result['selected_model_fingerprint']}")
    print(f"Untouched audit dataset: {result['audit_dataset_id']}")
    print(f"Audit rollout RMSE: {result['audit_result']['rollout_rmse']:.8g}")
    print("Audit used for selection: False")


if __name__ == "__main__":
    main()
