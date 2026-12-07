from __future__ import annotations

import hashlib
import json

import pytest

from aurora.datasets.manifest import verify_dataset_manifest


def _write_pair(tmp_path, *, csv_bytes=None, manifest_overrides=None):
    data = csv_bytes or b"time_s,position_m\n0,1.0\n1,2.0\n"
    csv_path = tmp_path / "measurements.csv"
    csv_path.write_bytes(data)
    manifest = {
        "dataset_id": "example-measurements-v1",
        "title": "Example measurements",
        "source_page": "https://data.example.org/measurements",
        "license": "CC BY 4.0",
        "retrieved_at_utc": "2026-12-07T12:00:00+00:00",
        "csv_sha256": hashlib.sha256(data).hexdigest(),
        "row_count": 2,
        "column_names": ["time_s", "position_m"],
        "column_units": ["s", "m"],
    }
    manifest.update(manifest_overrides or {})
    manifest_path = tmp_path / "measurements.provenance.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, csv_path


def test_manifest_verifier_accepts_matching_csv_and_provenance(tmp_path):
    manifest, data = _write_pair(tmp_path)
    report = verify_dataset_manifest(manifest, data)

    assert report.verified
    assert report.dataset_id == "example-measurements-v1"
    assert report.actual_row_count == 2
    assert report.actual_columns == ("time_s", "position_m")
    assert all(passed for _, passed in report.checks)
    assert report.to_dict()["verified"] is True


@pytest.mark.parametrize(
    ("csv_bytes", "manifest_overrides", "expected_error"),
    [
        (b"time_s,position_m\n0,1.0\n", None, "row_count_matches"),
        (b"time_s,velocity_m_s\n0,1.0\n1,2.0\n", None, "column_names_match"),
        (b"time_s,position_m\n0,1.0\n1,2.0\n", {"csv_sha256": "a" * 64}, "sha256_matches"),
    ],
)
def test_manifest_verifier_reports_integrity_mismatches(
    tmp_path, csv_bytes, manifest_overrides, expected_error
):
    manifest, data = _write_pair(
        tmp_path, csv_bytes=csv_bytes, manifest_overrides=manifest_overrides
    )
    report = verify_dataset_manifest(manifest, data)

    assert not report.verified
    assert expected_error in report.errors


@pytest.mark.parametrize(
    "override",
    [
        {"csv_sha256": "bad"},
        {"row_count": True},
        {"column_names": ["x", "x"]},
        {"column_units": ["m"]},
        {"retrieved_at_utc": "last week"},
        {"source_page": "file:///etc/passwd"},
    ],
)
def test_manifest_verifier_rejects_malformed_manifest(tmp_path, override):
    manifest, data = _write_pair(tmp_path, manifest_overrides=override)
    with pytest.raises(ValueError):
        verify_dataset_manifest(manifest, data)


def test_manifest_verifier_does_not_modify_inputs(tmp_path):
    manifest, data = _write_pair(tmp_path)
    before = (manifest.read_bytes(), data.read_bytes())

    verify_dataset_manifest(manifest, data)

    assert (manifest.read_bytes(), data.read_bytes()) == before

def test_manifest_verifier_detects_ragged_csv_rows(tmp_path):
    manifest, data = _write_pair(
        tmp_path, csv_bytes=b"time_s,position_m\n0,1.0\n1\n"
    )
    report = verify_dataset_manifest(manifest, data)

    assert not report.verified
    assert "row_width_matches_header" in report.errors



@pytest.mark.parametrize(
    "override",
    [
        {"collection_id": ""},
        {"study_id": 7},
        {"laboratory_id": ""},
        {"batch_id": ""},
        {"upstream_source_ids": "not-a-list"},
        {"upstream_source_ids": ["source-a", "source-a"]},
        {"upstream_source_ids": [""]},
    ],
)
def test_manifest_rejects_malformed_independence_metadata(tmp_path, override):
    manifest, data = _write_pair(tmp_path, manifest_overrides=override)
    with pytest.raises(ValueError):
        verify_dataset_manifest(manifest, data)
