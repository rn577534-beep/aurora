"""Audit and replay a frozen vector-field model on a new trajectory dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.discovery.frozen_model import (
    evaluate_frozen_model_on_independent_data,
    load_frozen_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--source-csv", required=True, type=Path)
    parser.add_argument("--target-manifest", required=True, type=Path)
    parser.add_argument("--target-csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    model = load_frozen_model(args.model)
    result = evaluate_frozen_model_on_independent_data(
        model,
        args.source_manifest,
        args.source_csv,
        args.target_manifest,
        args.target_csv,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved audited frozen-model replay report: {args.output}")
    print(f"Independence audit: {result['independence_audit_status']}")
    print(f"Independent holdout verified: {result['independent_holdout_verified']}")
    print(
        "Uncertainty-aware validation ready: "
        f"{result['target_evidence_readiness']['ready_for_uncertainty_aware_validation']}"
    )


if __name__ == "__main__":
    main()
