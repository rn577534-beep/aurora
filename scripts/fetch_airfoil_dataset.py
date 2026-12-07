"""Fetch and fingerprint the official UCI Airfoil Self-Noise dataset."""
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

from aurora.datasets.airfoil import (
    COLUMN_NAMES,
    COLUMN_UNITS,
    DATASET_CITATION,
    DATASET_DOI,
    DATASET_LICENSE,
    UCI_DATASET_PAGE,
    UCI_DATASET_URL,
    parse_airfoil_self_noise,
)


def fetch_dataset(output_dir: Path) -> tuple[Path, Path]:
    """Download from UCI, validate all rows, and write CSV plus provenance JSON."""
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
            if Path(name).name.lower() == "airfoil_self_noise.dat"
        ]
        if len(candidates) != 1:
            raise ValueError("archive must contain exactly one airfoil_self_noise.dat")
        raw_data = archive.read(candidates[0])

    parsed = parse_airfoil_self_noise(raw_data)
    csv_path = output_dir / "airfoil_self_noise.csv"
    metadata_path = output_dir / "airfoil_self_noise.provenance.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMN_NAMES)
        writer.writerows(parsed.values.tolist())

    metadata = {
        "dataset_id": "uci-airfoil-self-noise-291",
        "title": "Airfoil Self-Noise",
        "source_page": UCI_DATASET_PAGE,
        "source_archive": UCI_DATASET_URL,
        "doi": DATASET_DOI,
        "citation": DATASET_CITATION,
        "license": DATASET_LICENSE,
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
        "extracted_data_sha256": parsed.source_sha256,
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "row_count": parsed.row_count,
        "column_names": list(COLUMN_NAMES),
        "column_units": list(COLUMN_UNITS),
        "column_roles": ["feature", "feature", "feature", "feature", "feature", "target"],
        "column_quantities": [
            "frequency", "angle_of_attack", "chord_length", "free_stream_velocity",
            "suction_side_displacement_thickness", "scaled_sound_pressure_level",
        ],
        "phenomenon": "airfoil_self_noise",
        "experimental_unit": "airfoil_condition_frequency_measurement",
        "measurement_method": "anechoic_wind_tunnel_acoustic_measurement",
        "measurement_origin": (
            "NASA aerodynamic and acoustic tests of airfoil blade sections "
            "conducted in an anechoic wind tunnel, distributed by UCI."
        ),
        "limitations": [
            "This is one historical wind-tunnel dataset, not universal airfoil evidence.",
            "The CSV is a parsed derivative; archive and extracted-file hashes are retained.",
            "The dataset source does not establish that all observations are statistically independent.",
        ],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return csv_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/real-data/airfoil-self-noise")
    )
    args = parser.parse_args()
    csv_path, metadata_path = fetch_dataset(args.output_dir)
    print(f"Validated dataset CSV: {csv_path}")
    print(f"Provenance manifest: {metadata_path}")


if __name__ == "__main__":
    main()
