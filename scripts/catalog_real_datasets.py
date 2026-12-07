"""Register every verified dataset manifest below a local data directory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.datasets.catalog import DatasetCatalog, register_dataset_directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("artifacts/real-data"),
        help="directory recursively containing CSV and .provenance.json pairs",
    )
    parser.add_argument(
        "--database", type=Path,
        default=Path("artifacts/scientific-data/catalog.sqlite"),
        help="SQLite catalog path",
    )
    args = parser.parse_args()
    with DatasetCatalog(args.database) as catalog:
        report = register_dataset_directory(catalog, args.root)
        print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.successful and report.registered else 1


if __name__ == "__main__":
    raise SystemExit(main())
