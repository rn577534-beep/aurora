"""Fetch and fingerprint the official UCI Concrete Compressive Strength workbook."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from aurora.datasets.concrete import (
    COLUMN_NAMES,
    COLUMN_UNITS,
    DATASET_CITATION,
    DATASET_DOI,
    DATASET_LICENSE,
    UCI_DATASET_PAGE,
    UCI_DATASET_URL,
    parse_concrete_compressive_strength,
)


def fetch_dataset(output_dir: Path) -> tuple[Path, Path]:
    """Download the official archive, validate the XLS workbook, and write CSV/provenance."""
    output_dir.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        UCI_DATASET_URL,
        headers={"User-Agent": "AURORA-Research/0.1 (dataset provenance fetcher)"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        archive_bytes = response.read(5_000_000 + 1)
    if len(archive_bytes) > 5_000_000:
        raise ValueError("UCI archive exceeded the 5 MB safety limit")
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        candidates = [
            name for name in archive.namelist()
            if Path(name).name.lower() == "concrete_data.xls"
        ]
        if len(candidates) != 1:
            raise ValueError("archive must contain exactly one Concrete_Data.xls")
        raw_workbook = archive.read(candidates[0])

    parsed = parse_concrete_compressive_strength(raw_workbook)
    csv_path = output_dir / "concrete_compressive_strength.csv"
    metadata_path = output_dir / "concrete_compressive_strength.provenance.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMN_NAMES)
        writer.writerows(parsed.values.tolist())

    metadata = {
        "dataset_id": "uci-concrete-compressive-strength-165",
        "title": "Concrete Compressive Strength",
        "source_page": UCI_DATASET_PAGE,
        "source_archive": UCI_DATASET_URL,
        "doi": DATASET_DOI,
        "citation": DATASET_CITATION,
        "license": DATASET_LICENSE,
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
        "workbook_sha256": parsed.source_sha256,
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "row_count": parsed.row_count,
        "column_names": list(COLUMN_NAMES),
        "column_units": list(COLUMN_UNITS),
        "column_roles": ["feature"] * 8 + ["target"],
        "column_quantities": [
            "cement_content", "blast_furnace_slag_content", "fly_ash_content",
            "water_content", "superplasticizer_content", "coarse_aggregate_content",
            "fine_aggregate_content", "curing_age", "compressive_strength",
        ],
        "phenomenon": "concrete_compressive_strength",
        "experimental_unit": "concrete_mixture_age_observation",
        "measurement_method": "reported_compressive_strength_test",
        "measurement_origin": (
            "Concrete mixture ingredient quantities and measured compressive strength "
            "records, attributed by UCI to Yeh (1998)."
        ),
        "limitations": [
            "The source provides no laboratory, specimen, or batch identifier.",
            "Ingredient-recipe grouping can keep repeated recipes together but cannot prove independence.",
            "This dataset is not a structural-design or safety certification dataset.",
            "The CSV is a parsed derivative; original workbook and archive hashes are retained.",
        ],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return csv_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("artifacts/real-data/concrete-compressive-strength"),
    )
    args = parser.parse_args()
    csv_path, metadata_path = fetch_dataset(args.output_dir)
    print(f"Validated dataset CSV: {csv_path}")
    print(f"Provenance manifest: {metadata_path}")


if __name__ == "__main__":
    main()
