import hashlib

import pytest

from aurora.ingestion import load_numeric_csv


def test_numeric_csv_ingestion_records_exact_file_digest(tmp_path):
    path = tmp_path / "measurements.csv"
    raw = b"time,value\n0,1.5\n1,2.5\n"
    path.write_bytes(raw)
    table = load_numeric_csv(
        path,
        dataset_id="measurements-v1",
        title="Measurements",
        source_uri="https://example.org/measurements.csv",
        license="CC0-1.0",
        retrieved_at="2026-12-07T12:00:00+00:00",
        columns=("time", "value"),
    )
    assert table.row_count == 2
    assert table.dataset.sha256 == hashlib.sha256(raw).hexdigest()
    assert table.matrix(("time", "value")).shape == (2, 2)


def test_ingestion_rejects_unknown_and_non_numeric_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("x,y\n1,a\n", encoding="utf-8")
    kwargs = dict(
        dataset_id="bad",
        title="Bad",
        source_uri="https://example.org/bad.csv",
        license="CC0-1.0",
        retrieved_at="2026-12-07T12:00:00+00:00",
    )
    with pytest.raises(ValueError, match="non-numeric"):
        load_numeric_csv(path, **kwargs)
    with pytest.raises(ValueError, match="unknown"):
        load_numeric_csv(path, columns=("missing",), **kwargs)


def test_ingestion_rejects_non_finite_and_empty_data(tmp_path):
    path = tmp_path / "bad.csv"
    kwargs = dict(
        dataset_id="bad",
        title="Bad",
        source_uri="https://example.org/bad.csv",
        license="CC0-1.0",
        retrieved_at="2026-12-07T12:00:00+00:00",
    )
    path.write_text("x\nNaN\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        load_numeric_csv(path, **kwargs)
    path.write_text("x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least one data row"):
        load_numeric_csv(path, **kwargs)
