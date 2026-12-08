"""Generate a reproducible family of frozen candidates from one trajectory dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.discovery.candidate_generation import (
    DEFAULT_SEARCH_CONFIGURATIONS,
    generate_frozen_model_candidates,
)
from aurora.discovery.frozen_model import write_frozen_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--polynomial-degree", type=int, default=3)
    args = parser.parse_args()

    candidates = generate_frozen_model_candidates(
        args.manifest,
        args.csv,
        seed=args.seed,
        window=args.window,
        polynomial_degree=args.polynomial_degree,
        configurations=DEFAULT_SEARCH_CONFIGURATIONS,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for index, model in enumerate(candidates, start=1):
        path = args.output_dir / f"candidate-{index:02d}.json"
        fingerprint = write_frozen_model(path, model)
        entries.append({
            "path": str(path),
            "fingerprint": fingerprint,
            "search_configuration": model["discovery"]["search_configuration"],
            "joint_validation_score": model["discovery"]["joint_validation_score"],
        })
    manifest = {
        "candidate_count": len(entries),
        "source_dataset_id": candidates[0]["source"]["dataset_id"],
        "source_manifest_sha256": candidates[0]["source"]["manifest_sha256"],
        "source_data_sha256": candidates[0]["source"]["data_sha256"],
        "split_sha256": candidates[0]["source"]["split_sha256"],
        "candidates": entries,
    }
    (args.output_dir / "candidate-family.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Generated {len(entries)} frozen candidates in {args.output_dir}")


if __name__ == "__main__":
    main()
