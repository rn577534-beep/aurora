from __future__ import annotations

import hashlib
import json

import pytest

from aurora.datasets.compatibility import compare_dataset_compatibility
from aurora.datasets.manifest import verify_dataset_manifest


def _manifest(tmp_path, dataset_id, phenomenon, *, units=("s", "m"), roles=("feature", "target"),
              quantities=("time", "position")):
    csv_path = tmp_path / f"{dataset_id}.csv"
    offset = sum(dataset_id.encode("utf-8")) % 97\n    csv_path.write_text(f"time,position\\n0,{offset}\\n1,{offset + 1}\\n", encoding="utf-8")
    payload = {
        "dataset_id": dataset_id,
        "title": dataset_id,
        "license": "CC BY 4.0",
        "retrieved_at_utc": "2026-12-07T12:00:00+00:00",
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "row_count": 2,
        "column_names": ["time", "position"],
        "column_units": list(units),
        "column_roles": list(roles),
        "column_quantities": list(quantities),
        "phenomenon": phenomenon,
    }
    manifest_path = tmp_path / f"{dataset_id}.provenance.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return manifest_path, csv_path


def test_manifest_accepts_valid_semantic_metadata(tmp_path):
    manifest, data = _manifest(tmp_path, "position-a", "motion")
    assert verify_dataset_manifest(manifest, data).verified


@pytest.mark.parametrize(
    "override",
    [
        {"column_roles": ["feature"]},
        {"column_roles": ["feature", "invented"]},
        {"column_quantities": ["time"]},
        {"phenomenon": ""},
    ],
)
def test_manifest_rejects_malformed_semantic_metadata(tmp_path, override):
    manifest, data = _manifest(tmp_path, "bad-schema", "motion")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload.update(override)
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_dataset_manifest(manifest, data)


def test_compatibility_accepts_same_quantities_with_convertible_units(tmp_path):
    source, _ = _manifest(tmp_path, "motion-a", "motion", units=("s", "m"))
    target, _ = _manifest(tmp_path, "motion-b", "motion", units=("ms", "cm"))
    report = compare_dataset_compatibility(source, target)
    assert report.compatible
    assert report.reasons == ()


def test_compatibility_rejects_different_phenomena_and_targets(tmp_path):
    source, _ = _manifest(tmp_path, "airfoil", "airfoil_acoustics",
                           quantities=("frequency", "sound_pressure_level"),
                           units=("Hz", "dB"))
    target, _ = _manifest(tmp_path, "concrete", "concrete_strength",
                           quantities=("age", "compressive_strength"),
                           units=("day", "MPa"))
    report = compare_dataset_compatibility(source, target)
    assert not report.compatible
    assert any("phenomenon mismatch" in reason for reason in report.reasons)
    assert any("target quantity mismatch" in reason for reason in report.reasons)


def test_compatibility_rejects_same_dataset_and_unknown_units(tmp_path):
    source, _ = _manifest(tmp_path, "same", "motion")
    duplicate, _ = _manifest(tmp_path, "same", "motion", units=("fortnight", "m"))
    report = compare_dataset_compatibility(source, duplicate)
    assert not report.compatible
    assert any("same dataset_id" in reason for reason in report.reasons)
    assert any("not safely convertible" in reason for reason in report.reasons)


def test_compatibility_rejects_duplicate_semantic_quantities(tmp_path):
    source, _ = _manifest(tmp_path, "ambiguous", "motion",
                          quantities=("position", "position"))
    target, _ = _manifest(tmp_path, "valid", "motion")
    with pytest.raises(ValueError, match="duplicate"):
        compare_dataset_compatibility(source, target)



def test_compatibility_reports_target_to_source_unit_scales_and_converts(tmp_path):
    source, _ = _manifest(tmp_path, "motion-source", "motion", units=("s", "m"))
    target, _ = _manifest(tmp_path, "motion-target", "motion", units=("ms", "cm"))
    report = compare_dataset_compatibility(source, target)
    assert report.compatible
    scales = dict(report.target_to_source_scales)
    assert scales == {"position": 0.01, "time": 0.001}
    converted = report.convert_target_values_to_source_units("position", [100, 250])
    assert converted.tolist() == [1.0, 2.5]


def test_compatibility_rejects_identical_csv_even_with_different_ids(tmp_path):
    source, _ = _manifest(tmp_path, "copied-source", "motion")
    target, data = _manifest(tmp_path, "copied-target", "motion")
    source_payload = json.loads(source.read_text(encoding="utf-8"))
    target_payload = json.loads(target.read_text(encoding="utf-8"))
    # A copied byte-identical CSV must not masquerade as an independent holdout.
    target_payload["csv_sha256"] = source_payload["csv_sha256"]
    target.write_text(json.dumps(target_payload), encoding="utf-8")
    report = compare_dataset_compatibility(source, target)
    assert not report.compatible
    assert any("same CSV SHA-256" in reason for reason in report.reasons)


def test_incompatible_report_cannot_convert_values(tmp_path):
    source, _ = _manifest(tmp_path, "source-a", "motion")
    target, _ = _manifest(tmp_path, "target-b", "different-motion")
    report = compare_dataset_compatibility(source, target)
    with pytest.raises(ValueError, match="incompatible"):
        report.convert_target_values_to_source_units("position", [1.0])
