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


def make_group_holdout_indices(
    grouping_values: NDArray[np.float64],
    *,
    test_fraction: float = 0.2,
    random_state: int = 42,
) -> tuple[NDArray[np.int64], NDArray[np.int64], int]:
    """Split by unique experimental condition rows, never by individual records.

    The caller chooses grouping columns that represent the experimental unit.
    For this dataset, grouping by angle, chord, flow speed, and displacement
    thickness holds out complete condition groups while retaining frequency
    sweeps together. This does not prove independence between different groups.
    """
    groups = np.asarray(grouping_values, dtype=float)
    if groups.ndim != 2 or groups.shape[0] < 6 or groups.shape[1] < 1:
        raise ValueError("grouping_values must be a 2D array with at least six rows")
    if not np.isfinite(groups).all():
        raise ValueError("grouping_values must contain only finite values")
    if not 0.0 < test_fraction < 0.5:
        raise ValueError("test_fraction must be between 0 and 0.5")
    _, inverse = np.unique(groups, axis=0, return_inverse=True)
    group_count = int(inverse.max()) + 1
    if group_count < 2:
        raise ValueError("at least two distinct experimental groups are required")
    rng = np.random.default_rng(random_state)
    shuffled_groups = rng.permutation(group_count)
    test_group_count = max(1, int(round(group_count * test_fraction)))
    held_out_groups = shuffled_groups[:test_group_count]
    test_mask = np.isin(inverse, held_out_groups)
    train_indices = np.flatnonzero(~test_mask).astype(np.int64)
    test_indices = np.flatnonzero(test_mask).astype(np.int64)
    if train_indices.size < 2 or test_indices.size < 1:
        raise ValueError("group split produced too few train or test observations")
    return train_indices, test_indices, group_count
