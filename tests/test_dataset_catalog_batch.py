from __future__ import annotations

import hashlib
import json

from aurora.datasets.catalog import DatasetCatalog, register_dataset_directory


def _pair(directory, dataset_id, *, valid=True):
    directory.mkdir(parents=True, exist_ok=True)
    data = b"time_s,position_m\n0,1.0\n1,2.0\n"
    csv_path = directory / f"{dataset_id}.csv"
    csv_path.write_bytes(data)
    manifest = {
        "dataset_id": dataset_id,
        "title": f"{dataset_id} measurements",
        "source_page": "https://data.example.org/dataset",
        "license": "CC BY 4.0",
        "retrieved_at_utc": "2026-12-07T12:00:00+00:00",
        "csv_sha256": hashlib.sha256(data).hexdigest() if valid else "0" * 64,
        "row_count": 2,
        "column_names": ["time_s", "position_m"],
        "column_units": ["s", "m"],
    }
    (directory / f"{dataset_id}.provenance.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


def test_register_dataset_directory_indexes_nested_valid_manifests(tmp_path):
    root = tmp_path / "real-data"
    _pair(root / "airfoil", "airfoil-v1")
    _pair(root / "concrete", "concrete-v1")

    with DatasetCatalog(tmp_path / "catalog.sqlite") as catalog:
        report = register_dataset_directory(catalog, root)
        assert report.successful
        assert set(report.registered) == {"airfoil-v1", "concrete-v1"}
        assert report.to_dict()["registered_count"] == 2
        assert len(catalog.search()) == 2


def test_register_dataset_directory_reports_bad_pairs_and_continues(tmp_path):
    root = tmp_path / "real-data"
    _pair(root, "valid-v1")
    _pair(root, "bad-hash-v1", valid=False)
    missing = root / "missing-csv.provenance.json"
    missing.write_text(
        json.dumps({
            "dataset_id": "missing-v1",
            "title": "Missing CSV",
            "license": "CC BY 4.0",
            "retrieved_at_utc": "2026-12-07T12:00:00+00:00",
            "csv_sha256": "a" * 64,
            "row_count": 1,
            "column_names": ["x"],
            "column_units": ["m"],
        }),
        encoding="utf-8",
    )

    with DatasetCatalog(tmp_path / "catalog.sqlite") as catalog:
        report = register_dataset_directory(catalog, root)
        assert report.registered == ("valid-v1",)
        assert len(report.failed) == 2
        assert not report.successful
        assert len(catalog.search()) == 1


def test_register_dataset_directory_rejects_non_directory(tmp_path):
    file_path = tmp_path / "not-a-directory"
    file_path.write_text("no", encoding="utf-8")
    with DatasetCatalog(tmp_path / "catalog.sqlite") as catalog:
        try:
            register_dataset_directory(catalog, file_path)
        except ValueError as exc:
            assert "directory" in str(exc)
        else:
            raise AssertionError("expected non-directory root to be rejected")
