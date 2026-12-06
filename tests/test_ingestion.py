import hashlib

import numpy as np
import pytest

from aurora.ingestion import load_numeric_csv


def _load(path):
    return load_numeric_csv(
        path,
        dataset_id="measurements-v1",
        title="Measurements",
        source_uri="https://example.org/measurements.csv",
        license="CC0-1.0",
        retrieved_at="2026-12-07T12:00:00+00:00",
        columns=("time", "value"),
    )


def test_numeric_csv_ingestion_records_exact_file_digest(tmp_path):
    path = tmp_path / "measurements.csv"
    raw = b"time,value\n0,1.5\n1,2.5\n"
    path.write_bytes(raw)
    table = _load(path)
    assert table.row_count == 2
    assert table.dataset.sha256 == hashlib.sha256(raw).hexdigest()
    assert table.matrix(("time", "value")).shape == (2, 2)
    assert table.audit_trail.current_sha256 == table.dataset.sha256


def test_ingestion_rejects_unknown_and_non_numeric_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("time,value\n0,a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-numeric"):
        _load(path)
    with pytest.raises(ValueError, match="unknown"):
        load_numeric_csv(
            path, dataset_id="bad", title="Bad",
            source_uri="https://example.org/bad.csv", license="CC0-1.0",
            retrieved_at="2026-12-07T12:00:00+00:00", columns=("missing",),
        )


def test_ingestion_rejects_non_finite_and_empty_data(tmp_path):
    path = tmp_path / "bad.csv"
    kwargs = dict(
        dataset_id="bad", title="Bad", source_uri="https://example.org/bad.csv",
        license="CC0-1.0", retrieved_at="2026-12-07T12:00:00+00:00",
    )
    path.write_text("x\nNaN\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        load_numeric_csv(path, **kwargs)
    path.write_text("x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least one data row"):
        load_numeric_csv(path, **kwargs)


def test_csv_parser_supports_quoted_newlines_and_rejects_duplicate_headers(tmp_path):
    path = tmp_path / "quoted.csv"
    path.write_text('time,value,note\n0,1.5,"first line\nsecond line"\n', encoding="utf-8")
    table = load_numeric_csv(
        path, dataset_id="quoted", title="Quoted", source_uri="https://example.org/q",
        license="CC0-1.0", retrieved_at="2026-12-07T12:00:00+00:00",
        columns=("time", "value"),
    )
    assert table.row_count == 1
    path.write_text("x,x\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        load_numeric_csv(
            path, dataset_id="dup", title="Duplicate", source_uri="https://example.org/d",
            license="CC0-1.0", retrieved_at="2026-12-07T12:00:00+00:00",
        )


def test_transformation_audit_and_experiment_manifest_are_bound_to_derived_content(tmp_path):
    path = tmp_path / "measurements.csv"
    path.write_text("time,value\n0,1\n1,2\n", encoding="utf-8")
    original = _load(path)
    derived = original.apply_declared_transformation(
        {"time": original.columns["time"], "value": original.columns["value"] * 1000},
        operation="scale_value",
        parameters={"column": "value", "factor": 1000},
        code_reference="tests.scale:v1",
    )
    assert derived.dataset.sha256 == derived.audit_trail.current_sha256
    assert derived.dataset.sha256 != original.dataset.sha256
    assert derived.dataset.transformations == ("scale_value",)
    manifest = derived.create_experiment_record(
        experiment_id="run-001", engine_name="sparse-polynomial", engine_version="0.1",
        configuration={"degree": 2}, random_seed=42, code_revision="abc123",
    )
    provenance = manifest.configuration["aurora_data_provenance"]
    assert manifest.dataset_ids == ("measurements-v1",)
    assert provenance["source_sha256"] == original.dataset.sha256
    assert provenance["current_sha256"] == derived.dataset.sha256
    assert provenance["transformation_audit"]["verified_chain"] is True
    assert len(manifest.configuration_hash) == 64


def test_transformation_rejects_invalid_shapes_and_non_finite_values(tmp_path):
    path = tmp_path / "measurements.csv"
    path.write_text("time,value\n0,1\n1,2\n", encoding="utf-8")
    table = _load(path)
    with pytest.raises(ValueError, match="row count"):
        table.apply_declared_transformation(
            {"time": [0], "value": [2]}, operation="bad",
        )
    with pytest.raises(ValueError, match="finite"):
        table.apply_declared_transformation(
            {"time": [0, 1], "value": [1, np.inf]}, operation="bad",
        )
