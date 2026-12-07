from __future__ import annotations

import hashlib
import json

from aurora.datasets.lineage import build_dataset_lineage_graph


def _write_pair(root, dataset_id, *, upstream=(), collection=None, study=None, batch=None):
    value = sum(ord(character) for character in dataset_id)
    data = f"time_s,value_m\\n0,{value}\\n1,{value + 1}\\n".encode()
    csv_path = root / f"{dataset_id}.csv"
    csv_path.write_bytes(data)
    payload = {
        "dataset_id": dataset_id,
        "title": f"Dataset {dataset_id}",
        "source_page": "https://example.org/data",
        "license": "CC BY 4.0",
        "retrieved_at_utc": "2026-12-07T12:00:00+00:00",
        "csv_sha256": hashlib.sha256(data).hexdigest(),
        "row_count": 2,
        "column_names": ["time_s", "value_m"],
        "column_units": ["s", "m"],
        "upstream_source_ids": list(upstream),
    }
    for key, value in (
        ("collection_id", collection),
        ("study_id", study),
        ("batch_id", batch),
    ):
        if value is not None:
            payload[key] = value
    manifest_path = root / f"{dataset_id}.provenance.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return manifest_path, csv_path


def test_lineage_graph_links_common_upstream_and_shared_study_without_row_overlap(tmp_path):
    _write_pair(tmp_path, "derived-a", upstream=("archive-record-42",), study="study-9")
    _write_pair(tmp_path, "derived-b", upstream=("archive-record-42",), study="study-9")

    assert (tmp_path / "derived-a.csv").read_bytes() != (tmp_path / "derived-b.csv").read_bytes()
    graph = build_dataset_lineage_graph(tmp_path)
    edges = {(edge.source, edge.target, edge.relationship) for edge in graph.edges}

    assert graph.verified_dataset_ids == ("derived-a", "derived-b")
    assert ("source:archive-record-42", "dataset:derived-a", "declared_upstream_source") in edges
    assert ("source:archive-record-42", "dataset:derived-b", "declared_upstream_source") in edges
    assert ("dataset:derived-a", "study:study-9", "part_of_study") in edges
    assert ("dataset:derived-b", "study:study-9", "part_of_study") in edges


def test_lineage_graph_resolves_upstream_dataset_id_to_parent_edge(tmp_path):
    _write_pair(tmp_path, "raw-source")
    _write_pair(tmp_path, "cleaned-data", upstream=("raw-source",))

    graph = build_dataset_lineage_graph(tmp_path)
    assert any(
        edge.source == "dataset:raw-source"
        and edge.target == "dataset:cleaned-data"
        and edge.relationship == "derived_from_dataset"
        for edge in graph.edges
    )


def test_lineage_graph_reports_invalid_manifest_and_continues(tmp_path):
    _write_pair(tmp_path, "valid")
    (tmp_path / "broken.provenance.json").write_text("{not json", encoding="utf-8")

    graph = build_dataset_lineage_graph(tmp_path)
    assert graph.verified_dataset_ids == ("valid",)
    assert len(graph.failed_manifests) == 1
    assert graph.failed_manifests[0][0].endswith("broken.provenance.json")


def test_lineage_graph_serialization_explains_metadata_basis(tmp_path):
    _write_pair(tmp_path, "one", collection="collection-a")
    payload = build_dataset_lineage_graph(tmp_path).to_dict()
    assert payload["relationship_basis"] == "manifest-declared metadata only"
    assert payload["edge_count"] == 1
