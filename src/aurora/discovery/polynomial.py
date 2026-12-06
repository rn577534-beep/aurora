"""Sparse polynomial equation discovery from tabular observations.

This baseline builds a bounded polynomial library and uses iterative
hard-thresholded least squares to select a sparse candidate equation.
It is a transparent starting point, not a general-purpose law-discovery method.
"""

from __future__ import annotations

import keyword
import re
from collections.abc import Sequence
from itertools import combinations_with_replacement

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike, NDArray

from aurora.models import CandidateModel, DiscoveryResult, ModelMetrics


class SparsePolynomialDiscovery:
    """Discover a sparse polynomial relationship y = f(x).

    Parameters
    ----------
    degree:
        Maximum total polynomial degree in the candidate feature library.
    threshold:
        Absolute coefficient threshold used during sparse selection.
    test_fraction:
        Fraction of rows reserved for held-out evaluation.
    random_state:
        Seed for deterministic data splitting.
    max_iterations:
        Maximum number of threshold/refit iterations.
    """

    def __init__(
        self,
        degree: int = 3,
        threshold: float = 1e-6,
        test_fraction: float = 0.2,
        random_state: int = 42,
        max_iterations: int = 20,
    ) -> None:
        if degree < 1:
            raise ValueError("degree must be at least 1")
        if threshold < 0:
            raise ValueError("threshold must be non-negative")
        if not 0.0 < test_fraction < 1.0:
            raise ValueError("test_fraction must be between 0 and 1")
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        self.degree = degree
        self.threshold = threshold
        self.test_fraction = test_fraction
        self.random_state = random_state
        self.max_iterations = max_iterations

    @property
    def name(self) -> str:
        return "sparse-polynomial-discovery"

    @property
    def version(self) -> str:
        return "0.1.0"

    def discover(
        self,
        x: ArrayLike,
        y: ArrayLike,
        feature_names: Sequence[str] | None = None,
        *,
        split_indices: tuple[ArrayLike, ArrayLike] | None = None,
    ) -> DiscoveryResult:
        """Fit a sparse polynomial candidate and evaluate it on held-out rows."""
        features = np.asarray(x, dtype=float)
        target = np.asarray(y, dtype=float).reshape(-1)

        if features.ndim == 1:
            features = features.reshape(-1, 1)
        if features.ndim != 2:
            raise ValueError("x must be a one- or two-dimensional numeric array")
        if features.shape[0] != target.shape[0]:
            raise ValueError("x and y must contain the same number of rows")
        if features.shape[0] < 8:
            raise ValueError("at least 8 observations are required")
        if features.shape[1] < 1:
            raise ValueError("x must contain at least one feature")
        if not np.isfinite(features).all() or not np.isfinite(target).all():
            raise ValueError("x and y must contain only finite values")

        names = tuple(feature_names or [f"x{i}" for i in range(features.shape[1])])
        if len(names) != features.shape[1]:
            raise ValueError("feature_names length must match the number of columns")
        if len(set(names)) != len(names):
            raise ValueError("feature_names must be unique")
        if any(
            not isinstance(name, str)
            or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None
            or keyword.iskeyword(name)
            for name in names
        ):
            raise ValueError("feature_names must be simple, non-keyword identifiers")

        if split_indices is None:
            train_idx, test_idx = self._split(features.shape[0])
        else:
            train_idx, test_idx = self._validate_split_indices(
                split_indices, features.shape[0]
            )
        x_train, x_test = features[train_idx], features[test_idx]
        y_train, y_test = target[train_idx], target[test_idx]

        train_library, terms = self._build_library(x_train, names)
        test_library, _ = self._build_library(x_test, names)
        column_norms = np.linalg.norm(train_library, axis=0)
        safe_norms = np.where(column_norms > 0.0, column_norms, 1.0)
        normalized_library = train_library / safe_norms
        normalized_test_library = test_library / safe_norms
        scaled_coefficients = self._fit_sparse(normalized_library, y_train)
        coefficients = scaled_coefficients / safe_norms

        active = np.flatnonzero(np.abs(scaled_coefficients) > 0)
        if active.size == 0:
            raise ValueError(
                "discovery selected no terms; lower threshold or inspect the input data"
            )

        train_prediction = normalized_library[:, active] @ scaled_coefficients[active]
        test_prediction = normalized_test_library[:, active] @ scaled_coefficients[active]
        metrics = self._metrics(y_train, train_prediction, y_test, test_prediction)

        active_terms = tuple(terms[i] for i in active)
        active_coefficients = tuple(float(coefficients[i]) for i in active)
        equation = self._format_equation(active_terms, active_coefficients, names)

        candidate = CandidateModel(
            equation=equation,
            feature_names=names,
            coefficients=active_coefficients,
            terms=active_terms,
            method=self.name,
            assumptions=(
                "The target is approximated by a polynomial of total degree "
                f"at most {self.degree}.",
                "Rows are treated as independent observations for the random split.",
            ),
            limitations=(
                "The feature library is polynomial and bounded by the configured degree.",
                "No physical units, causal structure, or conservation laws are inferred.",
                "Held-out predictive fit does not establish scientific validity or novelty.",
            ),
            metrics=metrics,
            metadata={
                "degree": self.degree,
                "threshold": self.threshold,
                "random_state": self.random_state,
                "max_iterations": self.max_iterations,
                "feature_library_terms": int(train_library.shape[1]),
                "normalized_design_rank": int(np.linalg.matrix_rank(normalized_library)),
                "normalized_design_condition_number": float(np.linalg.cond(normalized_library)),
                "coefficient_threshold_space": "L2-normalized feature columns",
            },
        )

        warnings = []
        if metrics.test_r2 < 0:
            warnings.append("Held-out R² is negative; the candidate predicts poorly.")
        if len(active) == len(terms):
            warnings.append("No sparsity was achieved; consider a stronger threshold.")
        if metrics.test_r2 > 0.999:
            warnings.append(
                "Near-perfect fit is not proof of a scientific law; check leakage, "
                "independent datasets, units, and experimental validity."
            )

        return DiscoveryResult(
            status="candidate",
            candidate=candidate,
            warnings=tuple(warnings),
            provenance={
                "algorithm": self.name,
                "algorithm_version": self.version,
                "train_indices": train_idx.tolist(),
                "test_indices": test_idx.tolist(),
            },
        )

    def _split(self, count: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        rng = np.random.default_rng(self.random_state)
        indices = rng.permutation(count)
        test_count = max(1, int(round(count * self.test_fraction)))
        test_idx = np.sort(indices[:test_count])
        train_idx = np.sort(indices[test_count:])
        return train_idx, test_idx



    @staticmethod
    def _validate_split_indices(
        split_indices: tuple[ArrayLike, ArrayLike], sample_count: int
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Validate caller-supplied disjoint train/test rows covering the dataset."""
        if not isinstance(split_indices, tuple) or len(split_indices) != 2:
            raise ValueError("split_indices must be a (train_indices, test_indices) tuple")
        train = np.asarray(split_indices[0], dtype=np.int64).reshape(-1)
        test = np.asarray(split_indices[1], dtype=np.int64).reshape(-1)
        if train.size < 2 or test.size < 1:
            raise ValueError("custom split requires at least two train rows and one test row")
        combined = np.concatenate((train, test))
        if np.any(combined < 0) or np.any(combined >= sample_count):
            raise ValueError("custom split indices are out of range")
        if np.unique(combined).size != combined.size:
            raise ValueError("custom split indices must be unique and disjoint")
        if combined.size != sample_count:
            raise ValueError("custom split must cover every observation exactly once")
        return np.sort(train), np.sort(test)

    def _build_library(
        self, features: NDArray[np.float64], names: Sequence[str]
    ) -> tuple[NDArray[np.float64], list[str]]:
        columns = [np.ones(features.shape[0], dtype=float)]
        terms = ["1"]
        for total_degree in range(1, self.degree + 1):
            for powers in combinations_with_replacement(range(features.shape[1]), total_degree):
                column = np.prod(features[:, powers], axis=1)
                counts = [powers.count(i) for i in range(features.shape[1])]
                term = "*".join(
                    name if power == 1 else f"{name}^{power}"
                    for name, power in zip(names, counts, strict=True)
                    if power
                )
                columns.append(column)
                terms.append(term)
        return np.column_stack(columns), terms

    def _fit_sparse(
        self, design: NDArray[np.float64], target: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Fit on a column-normalized design; threshold is scale-aware."""
        coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
        active = np.ones(coefficients.size, dtype=bool)

        for _ in range(self.max_iterations):
            updated = np.abs(coefficients) >= self.threshold
            if not updated.any():
                updated[np.argmax(np.abs(coefficients))] = True
            if np.array_equal(updated, active):
                break
            active = updated
            coefficients[:] = 0.0
            coefficients[active] = np.linalg.lstsq(
                design[:, active], target, rcond=None
            )[0]

        coefficients[np.abs(coefficients) < self.threshold] = 0.0
        return coefficients

    @staticmethod
    def _metrics(
        y_train: NDArray[np.float64],
        train_prediction: NDArray[np.float64],
        y_test: NDArray[np.float64],
        test_prediction: NDArray[np.float64],
    ) -> ModelMetrics:
        train_rmse = float(np.sqrt(np.mean((y_train - train_prediction) ** 2)))
        test_rmse = float(np.sqrt(np.mean((y_test - test_prediction) ** 2)))
        denominator = float(np.sum((y_test - np.mean(y_test)) ** 2))
        test_r2 = (
            1.0 - float(np.sum((y_test - test_prediction) ** 2)) / denominator
            if denominator > 0
            else float("nan")
        )
        return ModelMetrics(
            train_rmse=train_rmse,
            test_rmse=test_rmse,
            test_r2=test_r2,
            sample_count=int(y_train.size + y_test.size),
            train_count=int(y_train.size),
            test_count=int(y_test.size),
        )

    @staticmethod
    def _format_equation(
        terms: Sequence[str], coefficients: Sequence[float], names: Sequence[str]
    ) -> str:
        symbols = {name: sp.Symbol(name) for name in names}
        expression = sp.Integer(0)
        for term, coefficient in zip(terms, coefficients, strict=True):
            if term == "1":
                term_expression = sp.Integer(1)
            else:
                term_expression = sp.Integer(1)
                for factor in term.split("*"):
                    parts = factor.split("^", maxsplit=1)
                    symbol = symbols[parts[0]]
                    power = int(parts[1]) if len(parts) == 2 else 1
                    term_expression *= symbol**power
            expression += sp.Float(coefficient, 10) * term_expression
        return str(sp.simplify(expression))
