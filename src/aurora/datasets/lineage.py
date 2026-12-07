"""Build a metadata-declared provenance graph for verified scientific datasets.

The graph records only relationships explicitly present in dataset manifests.
It is a discovery aid for lineage review, not authentication of sources or proof
that two datasets are scientifically dependent/independent.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from aurora.datasets.manifest import verify_dataset_manifest


@dataclass(frozen=True, order=True)
class LineageNode:
    node_id: str
    node_type: str
    label: str


@dataclass(frozen=True, order=True)
class LineageEdge:
    source: str
    target: str
    relationship: str


@dataclass(frozen=True)
class DatasetLineageGraph:
    root: str
    nodes: tuple[LineageNode, ...]
    edges: tuple[LineageEdge, ...]
    verified_dataset_ids: tuple[str, ...]
    failed_manifests: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "root": self.root,
            "nodes": [asdict(node) for node in self.nodes],
            "edges": [asdict(edge) for edge in self.edges],
            "verified_dataset_ids": list(self.verified_dataset_ids),
            "failed_manifests": [
                {"manifest": path, "error": error}
                for path, error in self.failed_manifests
            ],
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "verified_dataset_count": len(self.verified_dataset_ids),
            "failed_manifest_count": len(self.failed_manifests),
            "relationship_basis": "manifest-declared metadata only",
        }


def build_dataset_lineage_graph(root: str | Path) -> DatasetLineageGraph:
    """Verify manifests below root and connect their declared provenance IDs.

    Each .provenance.json is paired with a sibling CSV of the same stem.
    Invalid pairs are reported and excluded; later manifests are still scanned.
    """
    directory = Path(root).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("root must be an existing directory")

    nodes: dict[str, LineageNode] = {}
    edges: set[LineageEdge] = set()
    failures: list[tuple[str, str]] = []
    datasets: dict[str, dict[str, object]] = {}

    for manifest_path in sorted(directory.rglob("*.provenance.json")):
        data_path = manifest_path.with_name(
            manifest_path.name.removesuffix(".provenance.json") + ".csv"
        )
        try:
            if not data_path.is_file():
                raise ValueError(f"matching CSV not found: {data_path}")
            integrity = verify_dataset_manifest(manifest_path, data_path)
            if not integrity.verified:
                raise ValueError(
                    "manifest verification failed: " + ", ".join(integrity.errors)
                )
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            if integrity.dataset_id in datasets:
                raise ValueError(f"duplicate dataset_id in lineage scan: {integrity.dataset_id}")
            datasets[integrity.dataset_id] = payload
            node_id = f"dataset:{integrity.dataset_id}"
            nodes[node_id] = LineageNode(
                node_id=node_id,
                node_type="dataset",
                label=str(payload["title"]),
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append((str(manifest_path), str(exc)))

    dataset_ids = set(datasets)
    for dataset_id, payload in sorted(datasets.items()):
        child = f"dataset:{dataset_id}"
        upstream_ids = payload.get("upstream_source_ids", [])
        if isinstance(upstream_ids, list):
            for source_id in upstream_ids:
                if not isinstance(source_id, str) or not source_id.strip():
                    continue
                source_id = source_id.strip()
                if source_id in dataset_ids:
                    parent = f"dataset:{source_id}"
                    edges.add(LineageEdge(parent, child, "derived_from_dataset"))
                else:
                    source = f"source:{source_id}"
                    nodes[source] = LineageNode(source, "upstream_source", source_id)
                    edges.add(LineageEdge(source, child, "declared_upstream_source"))

        for field, node_type, relationship in (
            ("collection_id", "collection", "member_of_collection"),
            ("study_id", "study", "part_of_study"),
            ("laboratory_id", "laboratory", "measured_at_laboratory"),
            ("batch_id", "batch", "member_of_batch"),
        ):
            value = payload.get(field)
            if isinstance(value, str) and value.strip():
                group = f"{node_type}:{value.strip()}"
                nodes[group] = LineageNode(group, node_type, value.strip())
                edges.add(LineageEdge(child, group, relationship))

        for field in ("archive_sha256", "workbook_sha256", "extracted_data_sha256"):
            digest = payload.get(field)
            if isinstance(digest, str) and digest.strip():
                artifact = f"artifact:{field}:{digest.lower()}"
                nodes[artifact] = LineageNode(artifact, "source_artifact", f"{field}:{digest.lower()}")
                edges.add(LineageEdge(artifact, child, "derived_from_artifact"))

        source_archive = payload.get("source_archive")
        if isinstance(source_archive, str) and source_archive.strip():
            archive = f"archive_url:{source_archive.strip()}"
            nodes[archive] = LineageNode(archive, "source_archive", source_archive.strip())
            edges.add(LineageEdge(archive, child, "retrieved_from_archive"))

    return DatasetLineageGraph(
        root=str(directory),
        nodes=tuple(sorted(nodes.values())),
        edges=tuple(sorted(edges)),
        verified_dataset_ids=tuple(sorted(datasets)),
        failed_manifests=tuple(failures),
    )
