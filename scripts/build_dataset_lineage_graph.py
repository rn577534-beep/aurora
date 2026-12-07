from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.datasets.lineage import build_dataset_lineage_graph


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a provenance graph from verified scientific dataset manifests."
    )
    parser.add_argument("--root", required=True, help="Directory containing provenance JSON and CSV pairs")
    parser.add_argument("--output", help="Optional JSON report path")
    args = parser.parse_args()

    report = build_dataset_lineage_graph(args.root)
    rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    return 1 if report.failed_manifests else 0


if __name__ == "__main__":
    raise SystemExit(main())
