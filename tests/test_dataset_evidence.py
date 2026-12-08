import csv
import hashlib
import json

from aurora.datasets.evidence import audit_experimental_evidence


def _write_evidence_fixture(tmp_path, *, complete=True):
    csv_path = tmp_path / "trajectories.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["trajectory", "time", "state", "state_sigma"]
        )
        writer.writeheader()
        writer.writerows([
            {"trajectory": "run-a", "time": "0", "state": "1.0", "state_sigma": "0.02"},
            {"trajectory": "run-a", "time": "1", "state": "0.7", "state_sigma": "0.02"},
            {"trajectory": "run-b", "time": "0", "state": "1.2", "state_sigma": "0.02"},
            {"trajectory": "run-b", "time": "1", "state": "0.8", "state_sigma": "0.02"},
        ])
    manifest = {
        "dataset_id": "documented-lab-trajectories",
        "title": "Documented experimental trajectories",
        "license": "CC-BY-4.0",
        "retrieved_at_utc": "2026-12-08T00:00:00Z",
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "row_count": 4,
        "column_names": ["trajectory", "time", "state", "state_sigma"],
        "column_units": ["1", "s", "m", "m"],
        "column_roles": ["group", "time", "feature", "metadata"],
        "column_quantities": ["trajectory_id", "time", "position", "position_sigma"],
    }
    if complete:
        manifest.update({
            "source_page": "https://example.org/dataset",
            "phenomenon": "one-dimensional motion",
            "experimental_unit": "individual experimental run",
            "measurement_method": "optical position measurement",
            "collection_id": "collection-2026-01",
            "study_id": "study-2026-01",
            "laboratory_id": "lab-01",
            "upstream_source_ids": ["instrument-export-01"],
            "measurement_uncertainty_columns": {"position": "state_sigma"},
            "measurement_uncertainty_kind": "standard_deviation",
        })
    manifest_path = tmp_path / "trajectories.provenance.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, csv_path


def test_evidence_audit_marks_complete_metadata_and_uncertainty(tmp_path):
    manifest, data = _write_evidence_fixture(tmp_path)
    report = audit_experimental_evidence(manifest, data)
    assert report.integrity_verified is True
    assert report.metadata_complete is True
    assert report.measurement_uncertainty_complete is True
    assert report.measurement_uncertainty_values_valid is True
    assert report.ready_for_uncertainty_aware_validation is True
    assert report.independence_proven is False
    assert report.scientific_validity_verified is False


def test_evidence_audit_lists_missing_provenance_and_uncertainty(tmp_path):
    manifest, data = _write_evidence_fixture(tmp_path, complete=False)
    report = audit_experimental_evidence(manifest, data)
    assert report.metadata_complete is False
    assert report.measurement_uncertainty_complete is False
    assert report.ready_for_uncertainty_aware_validation is False
    assert "source_location_declared" in report.missing_requirements
    assert "all_state_measurement_uncertainties_declared" in report.missing_requirements


def test_evidence_audit_does_not_mark_nonpositive_sigma_ready(tmp_path):
    manifest_path, csv_path = _write_evidence_fixture(tmp_path)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    rows[0]["state_sigma"] = "-0.01"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["csv_sha256"] = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report = audit_experimental_evidence(manifest_path, csv_path)
    assert report.measurement_uncertainty_complete is True
    assert report.measurement_uncertainty_values_valid is False
    assert report.ready_for_uncertainty_aware_validation is False
    assert "measurement_uncertainty_values_valid" in report.missing_requirements
