"""Deterministic data splitting utilities for scientific model validation.

Splits are bookkeeping tools, not guarantees against leakage. Grouped, temporal,
spatial, and experimental-unit structure must be represented by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class DataSplit:
    """Disjoint row indices for model fitting, tuning, and final evaluation."""

    train: NDArray[np.int64]
    validation: NDArray[np.int64]
    test: NDArray[np.int64]
    strategy: str

    def __post_init__(self) -> None:
        combined = np.concatenate((self.train, self.validation, self.test))
        if combined.size == 0 or np.unique(combined).size != combined.size:
            raise ValueError("split indices must be non-empty in total and disjoint")
        if min(int(self.train.min()), int(self.validation.min()), int(self.test.min())) < 0:
            raise ValueError("split indices must be non-negative")


def make_split(
    sample_count: int,
    *,
    test_fraction: float = 0.2,
    validation_fraction: float = 0.2,
    strategy: str = "random",
    random_state: int = 42,
) -> DataSplit:
    """Create random or forward-ordered train/validation/test row indices.

    Fractions refer to the complete dataset. The remaining rows are training data.
    Forward mode assumes rows are already ordered by time or another meaningful axis.
    """
    if sample_count < 6:
        raise ValueError("at least 6 samples are required for three-way splitting")
    if not 0.0 < test_fraction < 1.0 or not 0.0 < validation_fraction < 1.0:
        raise ValueError("test_fraction and validation_fraction must be between 0 and 1")
    if test_fraction + validation_fraction >= 0.8:
        raise ValueError("test and validation fractions must leave at least 20% for training")
    if strategy not in {"random", "forward"}:
        raise ValueError("strategy must be 'random' or 'forward'")

    indices = np.arange(sample_count, dtype=np.int64)
    if strategy == "random":
        indices = np.random.default_rng(random_state).permutation(indices)
    test_count = max(1, int(round(sample_count * test_fraction)))
    validation_count = max(1, int(round(sample_count * validation_fraction)))
    train_count = sample_count - test_count - validation_count
    if train_count < 2:
        raise ValueError("split leaves too few training samples")
    train = np.sort(indices[:train_count])
    validation = np.sort(indices[train_count : train_count + validation_count])
    test = np.sort(indices[train_count + validation_count :])
    return DataSplit(train, validation, test, strategy)


def make_grouped_split_indices(
    grouping_values: NDArray[np.float64],
    *,
    test_fraction: float = 0.2,
    validation_fraction: float = 0.2,
    random_state: int = 42,
) -> DataSplit:
    """Split whole groups into disjoint train, validation, and test partitions.

    Group identifiers are derived from exact rows of grouping_values. This
    prevents records sharing a declared group from crossing split boundaries.
    It cannot establish that the supplied grouping columns represent truly
    independent experimental units.
    """
    groups = np.asarray(grouping_values, dtype=float)
    if groups.ndim != 2 or groups.shape[0] < 6 or groups.shape[1] < 1:
        raise ValueError("grouping_values must be a 2D array with at least six rows")
    if not np.isfinite(groups).all():
        raise ValueError("grouping_values must contain only finite values")
    if not 0.0 < test_fraction < 0.5 or not 0.0 < validation_fraction < 0.5:
        raise ValueError("test_fraction and validation_fraction must be between 0 and 0.5")
    if test_fraction + validation_fraction >= 0.8:
        raise ValueError("test and validation fractions must leave at least 20% for training")
    _, inverse = np.unique(groups, axis=0, return_inverse=True)
    group_count = int(inverse.max()) + 1
    if group_count < 3:
        raise ValueError("at least three distinct groups are required")
    rng = np.random.default_rng(random_state)
    order = rng.permutation(group_count)
    test_count = max(1, int(round(group_count * test_fraction)))
    validation_count = max(1, int(round(group_count * validation_fraction)))
    if test_count + validation_count >= group_count:
        raise ValueError("group split leaves no training groups")
    test_groups = order[:test_count]
    validation_groups = order[test_count:test_count + validation_count]
    test_mask = np.isin(inverse, test_groups)
    validation_mask = np.isin(inverse, validation_groups)
    train = np.flatnonzero(~test_mask & ~validation_mask).astype(np.int64)
    validation = np.flatnonzero(validation_mask).astype(np.int64)
    test = np.flatnonzero(test_mask).astype(np.int64)
    if min(train.size, validation.size, test.size) == 0:
        raise ValueError("group split produced an empty partition")
    return DataSplit(train, validation, test, "grouped")
