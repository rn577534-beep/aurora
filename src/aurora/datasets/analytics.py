"""Optional DuckDB/Polars analytics for large scientific dataset files.

Install with `pip install aurora-research[analytics]`. The core package remains
NumPy-first; importing AURORA does not require DuckDB or Polars.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetProfile:
    """Column-level profile computed by DuckDB without loading the full table into Python."""

    path: str
    format: str
    row_count: int
    columns: tuple[tuple[str, str], ...]
    null_counts: tuple[tuple[str, int], ...]
    sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ParquetConversion:
    """Auditable summary of a CSV/Parquet conversion performed by Polars."""

    source_path: str
    destination_path: str
    row_count: int
    source_sha256: str
    destination_sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _file_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix in {".parquet", ".pq"}:
        return "parquet"
    raise ValueError("dataset path must end in .csv, .parquet, or .pq")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _duckdb_relation(path: Path, file_format: str) -> str:
    # The path is escaped as a SQL string literal; no user-supplied SQL is accepted.
    escaped = str(path).replace("'", "''")
    reader = "read_csv_auto" if file_format == "csv" else "read_parquet"
    return f"{reader}('{escaped}')"


def profile_dataset(path: str | Path) -> DatasetProfile:
    """Profile CSV or Parquet data with DuckDB and stream its source hash.

    DuckDB performs counting and null aggregation inside its query engine. Only
    schema and aggregate results cross into Python, avoiding a full DataFrame
    materialization. This routine does not infer scientific units or provenance.
    """
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError(
            "Dataset profiling requires the optional analytics extra: "
            "pip install aurora-research[analytics]"
        ) from exc

    source = Path(path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError("dataset path must identify a regular file")
    file_format = _file_format(source)
    relation = _duckdb_relation(source, file_format)
    connection = duckdb.connect(database=":memory:")
    try:
        schema_rows = connection.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()
        columns = tuple((str(row[0]), str(row[1])) for row in schema_rows)
        if not columns:
            raise ValueError("dataset has no columns")
        row_count = int(connection.execute(
            f"SELECT COUNT(*) FROM {relation}"
        ).fetchone()[0])
        null_expr = ", ".join(
            f'COUNT(*) FILTER (WHERE "{name.replace(chr(34), chr(34) * 2)}" IS NULL)'
            for name, _ in columns
        )
        null_values = connection.execute(
            f"SELECT {null_expr} FROM {relation}"
        ).fetchone()
        null_counts = tuple(
            (name, int(null_values[index])) for index, (name, _) in enumerate(columns)
        )
    finally:
        connection.close()
    return DatasetProfile(
        path=str(source),
        format=file_format,
        row_count=row_count,
        columns=columns,
        null_counts=null_counts,
        sha256=_sha256_file(source),
    )


def convert_dataset_to_parquet(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    compression: str = "zstd",
) -> ParquetConversion:
    """Convert CSV/Parquet to Parquet with Polars lazy execution and file hashes.

    Existing destinations are never overwritten. Source and destination must
    differ. Conversion preserves parsed values, not original CSV formatting or
    source provenance; hashes allow the resulting artifact to be tracked.
    """
    try:
        import polars as pl
    except ImportError as exc:
        raise RuntimeError(
            "Parquet conversion requires the optional analytics extra: "
            "pip install aurora-research[analytics]"
        ) from exc

    source = Path(source_path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError("source_path must identify a regular file")
    source_format = _file_format(source)
    destination = Path(destination_path).expanduser().resolve()
    if destination == source:
        raise ValueError("source and destination paths must differ")
    if destination.suffix.lower() not in {".parquet", ".pq"}:
        raise ValueError("destination_path must end in .parquet or .pq")
    if destination.exists():
        raise FileExistsError(f"destination already exists: {destination}")
    if not destination.parent.is_dir():
        raise ValueError("destination parent directory must already exist")

    lazy = (
        pl.scan_csv(source, try_parse_dates=False)
        if source_format == "csv"
        else pl.scan_parquet(source)
    )
    row_count = int(lazy.select(pl.len()).collect().item())
    lazy.sink_parquet(destination, compression=compression)
    return ParquetConversion(
        source_path=str(source),
        destination_path=str(destination),
        row_count=row_count,
        source_sha256=_sha256_file(source),
        destination_sha256=_sha256_file(destination),
    )
