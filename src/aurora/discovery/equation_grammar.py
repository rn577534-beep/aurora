"""Bounded, allowlisted grammar and sparse mutation search for equations.

The grammar contains polynomial interactions plus sine/cosine terms. It never
evaluates generated source code: every feature is computed by a fixed NumPy
operation. Search thresholds act as deterministic sparsity mutations.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
from numpy.typing import NDArray

from aurora.constraints.dimensions import Dimension


@dataclass(frozen=True)
class FeatureTerm:
    kind: str
    indices: tuple[int, ...]

    @property
    def label(self) -> str:
        if self.kind == "constant":
            return "1"
        if self.kind in {"sin", "cos"}:
            return f"{self.kind}(state_{self.indices[0]})"
        return "*".join(f"state_{index}" for index in self.indices)


@dataclass(frozen=True)
class EquationCandidate:
    search_id: str
    parent_search_id: str | None
    mutation: str
    degree: int
    sparsity_threshold: float
    terms: tuple[FeatureTerm, ...]
    coefficients: NDArray[np.float64]
    training_rmse: float
    coefficient_dimensions: tuple[tuple[str, ...], ...] = ()


def build_feature_library(state_count: int, max_degree: int) -> tuple[FeatureTerm, ...]:
    """Build polynomial and trigonometric features from a fixed safe grammar."""
    if state_count < 1 or not 1 <= max_degree <= 3:
        raise ValueError("state_count must be positive and max_degree must be 1..3")
    terms: list[FeatureTerm] = [FeatureTerm("constant", ())]
    for degree in range(1, max_degree + 1):
        terms.extend(
            FeatureTerm("polynomial", tuple(indices))
            for indices in combinations_with_replacement(range(state_count), degree)
        )
    for index in range(state_count):
        terms.append(FeatureTerm("sin", (index,)))
        terms.append(FeatureTerm("cos", (index,)))
    return tuple(terms)


def evaluate_features(
    states: NDArray[np.float64], terms: Sequence[FeatureTerm]
) -> NDArray[np.float64]:
    """Evaluate only the allowlisted constant, polynomial, sine, and cosine terms."""
    columns: list[NDArray[np.float64]] = []
    for term in terms:
        if term.kind == "constant":
            column = np.ones(states.shape[0], dtype=float)
        elif term.kind == "polynomial":
            column = np.prod(states[:, term.indices], axis=1)
        elif term.kind == "sin":
            column = np.sin(states[:, term.indices[0]])
        elif term.kind == "cos":
            column = np.cos(states[:, term.indices[0]])
        else:
            raise ValueError(f"unsupported feature kind: {term.kind}")
        columns.append(np.asarray(column, dtype=float))
    return np.column_stack(columns)


def search_equation_candidates(
    states: NDArray[np.float64],
    derivatives: NDArray[np.float64],
    state_names: Sequence[str],
    *,
    max_degree: int = 3,
    thresholds: Sequence[float] = (1e-8, 1e-5, 1e-3, 1e-2),
    max_mutation_rounds: int = 8,
    state_dimensions: dict[str, Dimension] | None = None,
    time_dimension: Dimension | None = None,
) -> tuple[EquationCandidate, ...]:
    """Search bounded grammar variants using sequential thresholded least squares.

    Each higher threshold is a deterministic sparsity mutation of the previous
    candidate at the same polynomial degree. The returned lineage records this
    search relationship; it is not an evolutionary claim about scientific novelty.
    """
    if states.ndim != 2 or derivatives.ndim != 2:
        raise ValueError("states and derivatives must be two-dimensional")
    if states.shape[0] != derivatives.shape[0] or states.shape[1] != len(state_names):
        raise ValueError("state, derivative, and state-name shapes do not match")
    if not np.isfinite(states).all() or not np.isfinite(derivatives).all():
        raise ValueError("search data must be finite")
    if not 1 <= max_degree <= 3:
        raise ValueError("max_degree must be from 1 through 3")
    if not thresholds or len(thresholds) > 8 or max_mutation_rounds < 1:
        raise ValueError("search mutation budget is invalid")
    if any(not np.isfinite(value) or value < 0 or value >= 1 for value in thresholds):
        raise ValueError("thresholds must be finite values in [0, 1)")

    if state_dimensions is not None:
        if set(state_dimensions) != set(state_names):
            raise ValueError("state_dimensions must define every state name exactly")
        if any(not isinstance(value, Dimension) for value in state_dimensions.values()):
            raise TypeError("state_dimensions values must be Dimension instances")
        time_dimension = time_dimension or Dimension.base("time")
    elif time_dimension is not None:
        raise ValueError("time_dimension requires state_dimensions")

    def term_dimension(term: FeatureTerm) -> Dimension:
        if term.kind == "constant":
            return Dimension.dimensionless()
        if term.kind == "polynomial":
            result = Dimension.dimensionless()
            for index in term.indices:
                result = result * state_dimensions[state_names[index]]
            return result
        argument = state_dimensions[state_names[term.indices[0]]]
        if argument != Dimension.dimensionless():
            raise ValueError(
                f"{term.kind} argument {state_names[term.indices[0]]} must be dimensionless"
            )
        return Dimension.dimensionless()

    candidates: list[EquationCandidate] = []
    previous_by_degree: dict[int, str] = {}
    for degree in range(1, max_degree + 1):
        library = build_feature_library(len(state_names), degree)
        polynomial_terms = tuple(
            term for term in library
            if (term.kind != "polynomial" or len(term.indices) <= degree)
            and (
                state_dimensions is None
                or term.kind in {"constant", "polynomial"}
                or state_dimensions[state_names[term.indices[0]]] == Dimension.dimensionless()
            )
        )
        design = evaluate_features(states, polynomial_terms)
        norms = np.linalg.norm(design, axis=0)
        norms[norms == 0.0] = 1.0
        normalized = design / norms[None, :]
        initial = np.linalg.lstsq(normalized, derivatives, rcond=None)[0]
        scale = max(float(np.max(np.abs(initial))), 1e-15)
        for round_index, threshold in enumerate(thresholds[:max_mutation_rounds]):
            coefficients = initial.copy()
            active = np.ones(len(polynomial_terms), dtype=bool)
            for _ in range(8):
                row_strength = np.max(np.abs(coefficients), axis=1)
                proposed = row_strength >= threshold * scale
                if not np.any(proposed):
                    proposed[int(np.argmax(row_strength))] = True
                if np.array_equal(proposed, active):
                    break
                active = proposed
                compact = np.linalg.lstsq(
                    normalized[:, active], derivatives, rcond=None
                )[0]
                coefficients = np.zeros_like(initial)
                coefficients[active] = compact
            compact_design = design[:, active]
            compact_coefficients = np.linalg.lstsq(
                compact_design, derivatives, rcond=None
            )[0]
            residual = derivatives - compact_design @ compact_coefficients
            rmse = float(np.sqrt(np.mean(residual**2)))
            active_terms = tuple(
                term for term, keep in zip(polynomial_terms, active, strict=True) if keep
            )
            search_id = f"d{degree}-m{round_index}"
            parent = previous_by_degree.get(degree)
            coefficient_dimensions: tuple[tuple[str, ...], ...] = ()
            if state_dimensions is not None:
                coefficient_dimensions = tuple(
                    tuple(str(value) for value in (
                        (state_dimensions[output_name] / time_dimension)
                        / term_dimension(term)
                    ).exponents)
                    for output_name in state_names
                    for term in active_terms
                )
            candidates.append(EquationCandidate(
                search_id=search_id,
                parent_search_id=parent,
                mutation=f"sparsity_threshold:{threshold:g}",
                degree=degree,
                sparsity_threshold=float(threshold),
                terms=active_terms,
                coefficients=compact_coefficients,
                training_rmse=rmse,
                coefficient_dimensions=coefficient_dimensions,
            ))
            previous_by_degree[degree] = search_id
    return tuple(candidates)
