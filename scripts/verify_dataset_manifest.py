"""Verify a normalized CSV against its JSON provenance manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.datasets.manifest import verify_dataset_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON .provenance.json file")
    parser.add_argument("data", type=Path, help="normalized CSV file")
    args = parser.parse_args()
    report = verify_dataset_manifest(args.manifest, args.data)
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
