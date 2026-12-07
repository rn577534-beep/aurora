from __future__ import annotations

import hashlib

import pytest


def test_duckdb_profiles_csv_without_materializing_rows(tmp_path):
    pytest.importorskip("duckdb")
    from aurora.datasets.analytics import profile_dataset

    source = tmp_path / "measurements.csv"
    raw = b"time_s,position_m,temperature_c\n0,1.0,20.0\n1,2.0,\n2,3.0,22.0\n"
    source.write_bytes(raw)

    result = profile_dataset(source)

    assert result.format == "csv"
    assert result.row_count == 3
    assert result.columns == (
        ("time_s", "BIGINT"),
        ("position_m", "DOUBLE"),
        ("temperature_c", "DOUBLE"),
    )
    assert result.null_counts == (
        ("time_s", 0),
        ("position_m", 0),
        ("temperature_c", 1),
    )
    assert result.sha256 == hashlib.sha256(raw).hexdigest()


def test_polars_lazy_conversion_and_duckdb_parquet_profile(tmp_path):
    pytest.importorskip("polars")
    pytest.importorskip("duckdb")
    from aurora.datasets.analytics import convert_dataset_to_parquet, profile_dataset

    source = tmp_path / "observations.csv"
    source.write_text("x,y\n1,2.5\n2,3.5\n3,4.5\n", encoding="utf-8")
    destination = tmp_path / "observations.parquet"

    conversion = convert_dataset_to_parquet(source, destination)
    profile = profile_dataset(destination)

    assert conversion.row_count == 3
    assert conversion.source_sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert len(conversion.destination_sha256) == 64
    assert profile.format == "parquet"
    assert profile.row_count == 3
    assert profile.null_counts == (("x", 0), ("y", 0))


def test_parquet_conversion_never_overwrites_existing_file(tmp_path):
    pytest.importorskip("polars")
    from aurora.datasets.analytics import convert_dataset_to_parquet

    source = tmp_path / "source.csv"
    source.write_text("x\n1\n", encoding="utf-8")
    destination = tmp_path / "existing.parquet"
    destination.write_bytes(b"keep")

    with pytest.raises(FileExistsError):
        convert_dataset_to_parquet(source, destination)
    assert destination.read_bytes() == b"keep"


def test_analytics_rejects_unsupported_format_and_same_source_destination(tmp_path):
    pytest.importorskip("polars")
    from aurora.datasets.analytics import convert_dataset_to_parquet, profile_dataset

    unsupported = tmp_path / "measurements.json"
    unsupported.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="must end"):
        profile_dataset(unsupported)

    source = tmp_path / "measurements.csv"
    source.write_text("x\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must differ"):
        convert_dataset_to_parquet(source, source)
