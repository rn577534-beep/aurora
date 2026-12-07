from __future__ import annotations

import hashlib
import json

import pytest

from aurora.datasets.catalog import DatasetCatalog


def _make_pair(tmp_path, *, dataset_id="sample-v1", title="Sample measurements"):
    data = b"time_s,velocity_m_s\n0,1.0\n1,2.0\n"
    csv_path = tmp_path / f"{dataset_id}.csv"
    csv_path.write_bytes(data)
    manifest = {
        "dataset_id": dataset_id,
        "title": title,
        "source_page": "https://data.example.org/sample",
        "license": "CC BY 4.0",
        "retrieved_at_utc": "2026-12-07T12:00:00+00:00",
        "csv_sha256": hashlib.sha256(data).hexdigest(),
        "row_count": 2,
        "column_names": ["time_s", "velocity_m_s"],
        "column_units": ["s", "m/s"],
        "measurement_origin": "Controlled sample measurements",
    }
    manifest_path = tmp_path / f"{dataset_id}.provenance.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, csv_path


def test_catalog_register_search_reopen_and_verify(tmp_path):
    database = tmp_path / "catalog.sqlite"
    manifest, data = _make_pair(tmp_path)

    with DatasetCatalog(database) as catalog:
        record, report = catalog.register(manifest, data)
        assert report.verified
        assert record.columns == (("time_s", "s"), ("velocity_m_s", "m/s"))
        assert catalog.search("velocity")[0].dataset_id == "sample-v1"
        assert catalog.search(license="CC BY 4.0")[0].title == "Sample measurements"
        assert catalog.get("sample-v1").sha256 == hashlib.sha256(data.read_bytes()).hexdigest()

    with DatasetCatalog(database) as reopened:
        assert reopened.get("sample-v1").row_count == 2


def test_catalog_refuses_unverified_files_and_detects_later_tampering(tmp_path):
    database = tmp_path / "catalog.sqlite"
    manifest, data = _make_pair(tmp_path)
    with DatasetCatalog(database) as catalog:
        catalog.register(manifest, data)
        data.write_text("time_s,velocity_m_s\n0,999\n1,2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="changed"):
            catalog.get("sample-v1")

        with pytest.raises(ValueError, match="verification failed"):
            catalog.register(manifest, data)


def test_catalog_updates_same_dataset_id_and_validates_limits(tmp_path):
    database = tmp_path / "catalog.sqlite"
    first_manifest, first_data = _make_pair(tmp_path)
    second_manifest, second_data = _make_pair(
        tmp_path, dataset_id="sample-v1", title="Updated sample title"
    )
    with DatasetCatalog(database) as catalog:
        catalog.register(first_manifest, first_data)
        updated, _ = catalog.register(second_manifest, second_data)
        assert updated.title == "Updated sample title"
        assert len(catalog.search()) == 1
        with pytest.raises(ValueError, match="limit"):
            catalog.search(limit=0)
