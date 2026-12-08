from __future__ import annotations

import hashlib
import json

import pytest

from aurora.datasets.independence import audit_dataset_independence


def _pair(root, source_id, target_id, source_rows, target_rows, *, extra_source=None, extra_target=None):
    def write(dataset_id, rows, extra):
        csv_path = root / f"{dataset_id}.csv"
        csv_path.write_text(
            "time,position,subject\n" + "".join(
                f"{t},{x},{subject}\n" for t, x, subject in rows
            ),
            encoding="utf-8",
        )
        payload = {
            "dataset_id": dataset_id,
            "title": dataset_id,
            "license": "CC BY 4.0",
            "retrieved_at_utc": "2026-12-07T12:00:00+00:00",
            "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            "row_count": len(rows),
            "column_names": ["time", "position", "subject"],
            "column_units": ["s", "m", "1"],
            "column_roles": ["feature", "target", "group"],
            "column_quantities": ["time", "position", "subject_id"],
            "phenomenon": "uniform_motion",
            "collection_id": dataset_id,
            "study_id": dataset_id,
            "laboratory_id": "lab-1",
        }
        payload.update(extra or {})
        manifest_path = root / f"{dataset_id}.provenance.json"
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")
        return manifest_path, csv_path
    return (
        *write(source_id, source_rows, extra_source),
        *write(target_id, target_rows, extra_target),
    )


def test_detects_normalized_row_overlap_across_different_units(tmp_path):
    source_m, source_c, target_m, target_c = _pair(
        tmp_path, "source", "target",
        [(1, 2, "s1"), (2, 4, "s2")],
        [(1000, 200, "t1"), (3000, 600, "t3")],
    )
    payload = json.loads(target_m.read_text(encoding="utf-8"))
    payload["column_units"] = ["ms", "cm", "1"]
    payload["csv_sha256"] = hashlib.sha256(target_c.read_bytes()).hexdigest()
    target_m.write_text(json.dumps(payload), encoding="utf-8")
    report = audit_dataset_independence(source_m, source_c, target_m, target_c)
    assert report.overlapping_row_count == 1
    assert report.status == "dependent_or_overlapping"
    assert not report.safe_for_independent_holdout


def test_detects_shared_group_and_upstream_source_ids(tmp_path):
    source_m, source_c, target_m, target_c = _pair(
        tmp_path, "source", "target",
        [(1, 2, "subject-1"), (2, 4, "subject-2")],
        [(3, 6, "subject-2"), (4, 8, "subject-4")],
        extra_source={"upstream_source_ids": ["source-archive-A"]},
        extra_target={"upstream_source_ids": ["source-archive-A"]},
    )
    report = audit_dataset_independence(source_m, source_c, target_m, target_c)
    assert report.shared_upstream_source_ids == ("source-archive-A",)
    assert report.shared_laboratory_ids == ("lab-1",)
    assert report.reasons
    assert any("group IDs" in reason for reason in report.reasons)


def test_no_observed_overlap_does_not_claim_independence(tmp_path):
    source_m, source_c, target_m, target_c = _pair(
        tmp_path, "source", "target",
        [(1, 2, "s1"), (2, 4, "s2")],
        [(3, 6, "t3"), (4, 8, "t4")],
    )
    report = audit_dataset_independence(source_m, source_c, target_m, target_c)
    assert report.overlapping_row_count == 0
    assert report.status == "independence_not_established"
    assert any("same laboratory" in warning for warning in report.warnings)
    assert not report.safe_for_independent_holdout


def test_rejects_incompatible_dataset_pair(tmp_path):
    source_m, source_c, target_m, target_c = _pair(
        tmp_path, "source", "target",
        [(1, 2, "s1"), (2, 4, "s2")],
        [(3, 6, "t3"), (4, 8, "t4")],
    )
    payload = json.loads(target_m.read_text(encoding="utf-8"))
    payload["phenomenon"] = "different"
    target_m.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="semantically compatible"):
        audit_dataset_independence(source_m, source_c, target_m, target_c)


def test_complete_declared_metadata_still_does_not_prove_independence(tmp_path):
    source_m, source_c, target_m, target_c = _pair(
        tmp_path, "complete-source", "complete-target",
        [(1, 2, "source-group-1"), (2, 4, "source-group-2")],
        [(3, 6, "target-group-3"), (4, 8, "target-group-4")],
        extra_source={"upstream_source_ids": ["source-A"]},
        extra_target={"upstream_source_ids": ["source-B"], "laboratory_id": "lab-2"},
    )
    report = audit_dataset_independence(source_m, source_c, target_m, target_c)
    assert report.status == "no_declared_overlap_detected"
    assert report.warnings == ()
    assert report.safe_for_independent_holdout is False


def test_vector_field_independence_audit_supports_multiple_states_and_si_units(tmp_path):
    def write(dataset_id, unit, position_values, trajectory):
        csv_path = tmp_path / f"{dataset_id}.csv"
        csv_path.write_text(
            "trajectory,time,position\\n"
            + "".join(
                f"{trajectory},{time},{value}\\n"
                for time, value in position_values
            ),
            encoding="utf-8",
        )
        manifest = {
            "dataset_id": dataset_id,
            "title": dataset_id,
            "license": "CC0-1.0",
            "retrieved_at_utc": "2026-12-08T00:00:00Z",
            "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            "row_count": len(position_values),
            "column_names": ["trajectory", "time", "position"],
            "column_units": ["1", "s", unit],
            "column_roles": ["group", "time", "feature"],
            "column_quantities": ["trajectory_id", "time", "position"],
            "phenomenon": "one-dimensional motion",
            "experimental_unit": "trajectory",
            "collection_id": dataset_id,
            "study_id": dataset_id,
            "laboratory_id": dataset_id,
            "upstream_source_ids": [dataset_id],
        }
        manifest_path = tmp_path / f"{dataset_id}.provenance.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest_path, csv_path

    source = write("vector-source", "m", [(0, 1), (1, 2)], "source-run")
    target = write("vector-target", "cm", [(0, 100), (1, 200)], "target-run")
    report = audit_dataset_independence(*source, *target)
    assert report.overlapping_row_count == 2
    assert report.status == "dependent_or_overlapping"
    assert report.compared_semantic_quantities == ("position",)
