"""Small, auditable numeric CSV ingestion path using only the Python standard library."""
from __future__ import annotations

import csv
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from aurora.provenance import DatasetRecord


@dataclass(frozen=True)
class NumericTable:
    """Numeric columns and a provenance record for one exact CSV file version."""

    columns: dict[str, NDArray[np.float64]]
    row_count: int
    dataset: DatasetRecord

    def matrix(self, feature_names: Sequence[str]) -> NDArray[np.float64]:
        if not feature_names:
            raise ValueError("at least one feature column is required")
        missing = [name for name in feature_names if name not in self.columns]
        if missing:
            raise ValueError(f"unknown feature columns: {missing}")
        return np.column_stack([self.columns[name] for name in feature_names])


def load_numeric_csv(
    path: str | Path,
    *,
    dataset_id: str,
    title: str,
    source_uri: str,
    license: str,
    retrieved_at: str,
    columns: Sequence[str] | None = None,
) -> NumericTable:
    """Load selected finite numeric CSV columns and hash the original file bytes.

    This intentionally does not infer units, repair missing values, or transform data.
    The caller must document those steps separately in the experiment manifest.
    """
    file_path = Path(path)
    raw = file_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must be UTF-8 encoded") from exc
    reader = csv.DictReader(text.splitlines())
    if not reader.fieldnames:
        raise ValueError("CSV must include a header row")
    selected = list(columns) if columns is not None else list(reader.fieldnames)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("selected columns must be non-empty and unique")
    missing = [name for name in selected if name not in reader.fieldnames]
    if missing:
        raise ValueError(f"unknown CSV columns: {missing}")
    values: dict[str, list[float]] = {name: [] for name in selected}
    for row_number, row in enumerate(reader, start=2):
        for name in selected:
            try:
                value = float(row[name])  # type: ignore[arg-type]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"non-numeric value in column {name!r} at CSV row {row_number}"
                ) from exc
            if not np.isfinite(value):
                raise ValueError(
                    f"non-finite value in column {name!r} at CSV row {row_number}"
                )
            values[name].append(value)
    if not values or not next(iter(values.values()), []):
        raise ValueError("CSV must contain at least one data row")
    arrays = {name: np.asarray(items, dtype=float) for name, items in values.items()}
    row_count = len(next(iter(arrays.values())))
    if any(len(items) != row_count for items in arrays.values()):
        raise ValueError("CSV columns have inconsistent row counts")
    record = DatasetRecord(
        dataset_id=dataset_id,
        title=title,
        source_uri=source_uri,
        license=license,
        retrieved_at=retrieved_at,
        sha256=digest,
        description=f"Numeric CSV ingested from local file {file_path.name}",
    )
    return NumericTable(arrays, row_count, record)
