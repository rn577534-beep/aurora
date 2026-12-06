"""Curated parser and provenance constants for UCI's Airfoil Self-Noise data.

The measurements originate from NASA aerodynamic/acoustic wind-tunnel tests.
The parser itself is tested with fixtures; fetching the full upstream archive
is a separate explicit operation performed by scripts/fetch_airfoil_dataset.py.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

UCI_DATASET_ID = 291
UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/291/airfoil%2Bself%2Bnoise.zip"
UCI_DATASET_PAGE = "https://archive.ics.uci.edu/dataset/291/airfoil%2Bself-noise"
DATASET_DOI = "https://doi.org/10.24432/C5VW2C"
DATASET_LICENSE = "CC BY 4.0"
DATASET_CITATION = (
    "Brooks, T., Pope, D., & Marcolini, M. (1989). Airfoil Self-Noise "
    "[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VW2C."
)
COLUMN_NAMES = (
    "frequency_hz",
    "angle_of_attack_deg",
    "chord_length_m",
    "free_stream_velocity_m_s",
    "suction_side_displacement_thickness_m",
    "scaled_sound_pressure_level_db",
)
COLUMN_UNITS = ("Hz", "deg", "m", "m/s", "m", "dB")


@dataclass(frozen=True)
class AirfoilDataset:
    """Parsed measurement matrix plus exact source-file fingerprint."""

    values: NDArray[np.float64]
    source_sha256: str
    row_count: int


def parse_airfoil_self_noise(
    raw_data: bytes, *, expected_rows: int = 1503
) -> AirfoilDataset:
    """Parse the official whitespace-delimited UCI data file and validate schema."""
    if not isinstance(raw_data, bytes) or not raw_data:
        raise ValueError("raw dataset must be non-empty bytes")
    try:
        text = raw_data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("dataset must be UTF-8 text") from exc
    rows = [line.split() for line in text.splitlines() if line.strip()]
    if len(rows) != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, found {len(rows)}")
    if any(len(row) != len(COLUMN_NAMES) for row in rows):
        raise ValueError("each data row must contain exactly six numeric columns")
    try:
        values = np.asarray(rows, dtype=float)
    except ValueError as exc:
        raise ValueError("dataset contains a non-numeric value") from exc
    if values.shape != (expected_rows, len(COLUMN_NAMES)):
        raise ValueError("dataset shape does not match the declared schema")
    if not np.isfinite(values).all():
        raise ValueError("dataset contains non-finite values")
    if np.any(values[:, 0] <= 0) or np.any(values[:, 2:5] <= 0):
        raise ValueError("frequency, chord length, velocity, and displacement thickness must be positive")
    return AirfoilDataset(
        values=values,
        source_sha256=hashlib.sha256(raw_data).hexdigest(),
        row_count=int(values.shape[0]),
    )
