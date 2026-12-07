"""Curated parser and provenance constants for UCI Concrete Compressive Strength."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

UCI_DATASET_ID = 165
UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/165/concrete%2Bcompressive%2Bstrength.zip"
)
UCI_DATASET_PAGE = "https://archive.ics.uci.edu/dataset/165/concrete-compressive-strength"
DATASET_DOI = "https://doi.org/10.24432/C5PK67"
DATASET_LICENSE = "CC BY 4.0"
DATASET_CITATION = (
    "Yeh, I. (1998). Concrete Compressive Strength [Dataset]. "
    "UCI Machine Learning Repository. https://doi.org/10.24432/C5PK67."
)
COLUMN_NAMES = (
    "cement_kg_m3",
    "blast_furnace_slag_kg_m3",
    "fly_ash_kg_m3",
    "water_kg_m3",
    "superplasticizer_kg_m3",
    "coarse_aggregate_kg_m3",
    "fine_aggregate_kg_m3",
    "age_days",
    "strength_mpa",
)
COLUMN_UNITS = ("kg/m^3", "kg/m^3", "kg/m^3", "kg/m^3", "kg/m^3", "kg/m^3", "kg/m^3", "day", "MPa")


@dataclass(frozen=True)
class ConcreteDataset:
    """Parsed experimental measurements and exact workbook fingerprint."""

    values: NDArray[np.float64]
    source_sha256: str
    row_count: int


def parse_concrete_compressive_strength(
    raw_workbook: bytes, *, expected_rows: int = 1030
) -> ConcreteDataset:
    """Parse UCI's original XLS workbook; xlrd is an optional dataset extra."""
    if not isinstance(raw_workbook, bytes) or not raw_workbook:
        raise ValueError("raw workbook must be non-empty bytes")
    try:
        import xlrd
    except ImportError as exc:
        raise RuntimeError(
            "Parsing .xls datasets requires the optional dependency: pip install aurora-research[datasets]"
        ) from exc
    try:
        workbook = xlrd.open_workbook(file_contents=raw_workbook, on_demand=True)
        sheet = workbook.sheet_by_index(0)
        if sheet.nrows != expected_rows + 1 or sheet.ncols != len(COLUMN_NAMES):
            raise ValueError(
                f"expected a header plus {expected_rows} rows and nine columns; "
                f"found {sheet.nrows} rows and {sheet.ncols} columns"
            )
        headers = [str(value).strip().lower() for value in sheet.row_values(0)]
        if not all(headers) or "cement" not in headers[0] or "age" not in headers[7]:
            raise ValueError("workbook headers do not match the UCI concrete schema")
        values = np.asarray(
            [sheet.row_values(index) for index in range(1, sheet.nrows)], dtype=float
        )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("could not parse the official UCI concrete XLS workbook") from exc
    finally:
        if "workbook" in locals():
            workbook.release_resources()
    if values.shape != (expected_rows, len(COLUMN_NAMES)):
        raise ValueError("concrete dataset shape does not match the declared schema")
    if not np.isfinite(values).all():
        raise ValueError("concrete dataset contains non-finite values")
    if np.any(values[:, :7] < 0) or np.any(values[:, 7] <= 0) or np.any(values[:, 8] <= 0):
        raise ValueError("ingredient quantities must be non-negative; age and strength positive")
    return ConcreteDataset(
        values=values,
        source_sha256=hashlib.sha256(raw_workbook).hexdigest(),
        row_count=int(values.shape[0]),
    )
