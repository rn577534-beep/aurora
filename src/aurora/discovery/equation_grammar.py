"""Bounded, allowlisted grammar and structural mutation search for equations.

Every feature is evaluated by fixed NumPy operations; generated source code is
never executed. The grammar combines polynomial interactions with bounded
dimensionless nonlinear transforms.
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
        if self.kind == "polynomial":
            return "*".join(f"state_{index}" for index in self.indices)
        if self.kind in {"sin_product", "tanh_product", "exp_neg_product_square"}:
            return f"{self.kind}(" + "*".join(
                f"state_{index}" for index in self.indices
            ) + ")"
        return f"{self.kind}(state_{self.indices[0]})"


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


_NONLINEAR_TRANSFORMS = (
    "sin", "cos", "tanh", "exp_neg_square", "log1p_square", "rational_saturating"
)


def build_feature_library(
    state_count: int,
    max_degree: int,
    *,
    include_nonlinear_transforms: bool = True,
) -> tuple[FeatureTerm, ...]:
    """Build polynomial and optional domain-safe nonlinear features."""
    if not 1 <= state_count <= 8 or not 1 <= max_degree <= 3:
        raise ValueError("state_count must be 1..8 and max_degree must be 1..3")
    terms: list[FeatureTerm] = [FeatureTerm("constant", ())]
    for degree in range(1, max_degree + 1):
        terms.extend(
            FeatureTerm("polynomial", tuple(indices))
            for indices in combinations_with_replacement(range(state_count), degree)
        )
    if include_nonlinear_transforms:
        terms.extend(
            FeatureTerm(kind, (index,))
            for index in range(state_count)
            for kind in _NONLINEAR_TRANSFORMS
        )
        # Compositional nonlinear features add a bounded second layer to the
        # grammar without permitting arbitrary executable expression trees.
        terms.extend(
            FeatureTerm(kind, pair)
            for pair in combinations_with_replacement(range(state_count), 2)
            for kind in ("sin_product", "tanh_product", "exp_neg_product_square")
        )
    return tuple(terms)


def evaluate_features(
    states: NDArray[np.float64], terms: Sequence[FeatureTerm]
) -> NDArray[np.float64]:
    """Evaluate only fixed, allowlisted mathematical feature operations."""
    if states.ndim != 2 or not np.isfinite(states).all():
        raise ValueError("states must be a finite two-dimensional array")
    columns: list[NDArray[np.float64]] = []
    for term in terms:
        if term.kind == "constant":
            column = np.ones(states.shape[0], dtype=float)
        elif term.kind == "polynomial":
            column = np.prod(states[:, term.indices], axis=1)
        else:
            x = states[:, term.indices[0]]
            if term.kind == "sin":
                column = np.sin(x)
            elif term.kind == "cos":
                column = np.cos(x)
            elif term.kind == "tanh":
                column = np.tanh(x)
            elif term.kind == "exp_neg_square":
                column = np.exp(-np.square(x))
            elif term.kind == "log1p_square":
                column = np.log1p(np.square(x))
            elif term.kind == "rational_saturating":
                column = x / (1.0 + np.square(x))
            elif term.kind == "sin_product":
                column = np.sin(states[:, term.indices[0]] * states[:, term.indices[1]])
            elif term.kind == "tanh_product":
                column = np.tanh(states[:, term.indices[0]] * states[:, term.indices[1]])
            elif term.kind == "exp_neg_product_square":
                product = states[:, term.indices[0]] * states[:, term.indices[1]]
                column = np.exp(-np.square(product))
            else:
                raise ValueError(f"unsupported feature kind: {term.kind}")
        columns.append(np.asarray(column, dtype=float))
    if not columns:
        raise ValueError("at least one feature term is required")
    result = np.column_stack(columns)
    if not np.isfinite(result).all():
        raise FloatingPointError("feature evaluation produced non-finite values")
    return result


def search_equation_candidates(
    states: NDArray[np.float64],
    derivatives: NDArray[np.float64],
    state_names: Sequence[str],
    *,
    max_degree: int = 3,
    thresholds: Sequence[float] = (1e-8, 1e-5, 1e-3, 1e-2),
    max_mutation_rounds: int = 8,
    structural_mutation_rounds: int = 2,
    state_dimensions: dict[str, Dimension] | None = None,
    time_dimension: Dimension | None = None,
    include_nonlinear_transforms: bool = True,
) -> tuple[EquationCandidate, ...]:
    """Search polynomial and nonlinear structures with sparsity mutations.

    Nonlinear transforms are only admitted for dimensionless states. Each
    threshold creates a deterministic sparse candidate with parent lineage.
    """
    if states.ndim != 2 or derivatives.ndim != 2:
        raise ValueError("states and derivatives must be two-dimensional")
    if states.shape[0] != derivatives.shape[0] or states.shape[1] != len(state_names):
        raise ValueError("state, derivative, and state-name shapes do not match")
    if derivatives.shape[1] != len(state_names):
        raise ValueError("one derivative column is required for each state")
    if not np.isfinite(states).all() or not np.isfinite(derivatives).all():
        raise ValueError("search data must be finite")
    if not 1 <= max_degree <= 3:
        raise ValueError("max_degree must be from 1 through 3")
    if (
        not thresholds or len(thresholds) > 8 or max_mutation_rounds < 1
        or structural_mutation_rounds < 0 or structural_mutation_rounds > 8
    ):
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
        argument = Dimension.dimensionless()
        for index in term.indices:
            argument = argument * state_dimensions[state_names[index]]
        if argument != Dimension.dimensionless():
            raise ValueError(
                f"{term.kind} argument must be dimensionless; got {argument.exponents}"
            )
        return Dimension.dimensionless()

    candidates: list[EquationCandidate] = []
    previous_by_degree: dict[int, str] = {}
    for degree in range(1, max_degree + 1):
        library = build_feature_library(
            len(state_names), degree,
            include_nonlinear_transforms=include_nonlinear_transforms,
        )
        allowed_terms = tuple(
            term for term in library
            if state_dimensions is None
            or term.kind in {"constant", "polynomial"}
            or term_dimension(term) == Dimension.dimensionless()
        )
        design = evaluate_features(states, allowed_terms)
        norms = np.linalg.norm(design, axis=0)
        norms[norms == 0.0] = 1.0
        normalized = design / norms[None, :]
        initial = np.linalg.lstsq(normalized, derivatives, rcond=None)[0]
        scale = max(float(np.max(np.abs(initial))), 1e-15)
        for round_index, threshold in enumerate(thresholds[:max_mutation_rounds]):
            coefficients = initial.copy()
            active = np.ones(len(allowed_terms), dtype=bool)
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
                term for term, keep in zip(allowed_terms, active, strict=True) if keep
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

            # Greedy structural mutation: propose adding or removing one
            # allowlisted term, refit every proposal, and retain the proposal
            # with the best BIC-like score. No generated code is executed.
            structural_active = list(np.flatnonzero(active))
            structural_parent = search_id
            structural_coefficients = compact_coefficients
            structural_terms = active_terms
            observation_count = derivatives.shape[0]
            output_count = derivatives.shape[1]

            def structural_score(
                selected: list[int],
                design_matrix: NDArray[np.float64] = design,
                observed_derivatives: NDArray[np.float64] = derivatives,
                n_observations: int = observation_count,
                n_outputs: int = output_count,
            ) -> tuple[float, NDArray[np.float64], float]:
                matrix = design_matrix[:, selected]
                fitted_coefficients = np.linalg.lstsq(
                    matrix, observed_derivatives, rcond=None
                )[0]
                errors = observed_derivatives - matrix @ fitted_coefficients
                rss = float(np.sum(np.square(errors)))
                rmse_value = float(np.sqrt(np.mean(np.square(errors))))
                parameter_count = len(selected) * n_outputs
                mean_square = max(rss / (n_observations * n_outputs), 1e-30)
                score = (
                    n_observations * n_outputs * np.log(mean_square)
                    + parameter_count * np.log(n_observations)
                )
                return score, fitted_coefficients, rmse_value

            current_score, _, _ = structural_score(structural_active)
            for structural_round in range(structural_mutation_rounds):
                proposals: list[tuple[float, str, list[int], NDArray[np.float64], float]] = []
                # Limit each round to two informed proposals to keep the
                # search cost linear in feature count rather than refitting
                # every possible neighboring structure.
                if len(structural_active) > 1:
                    strengths = np.max(np.abs(structural_coefficients), axis=1)
                    weakest_position = int(np.argmin(strengths))
                    removed_index = structural_active[weakest_position]
                    proposal = [
                        value for value in structural_active if value != removed_index
                    ]
                    score, fitted_coefficients, proposal_rmse = structural_score(proposal)
                    proposals.append((
                        score, f"remove:{allowed_terms[removed_index].label}",
                        proposal, fitted_coefficients, proposal_rmse,
                    ))
                residual = derivatives - (
                    design[:, structural_active] @ structural_coefficients
                )
                inactive = [
                    index for index in range(len(allowed_terms))
                    if index not in structural_active
                ]
                strongest_inactive: int | None = None
                if inactive:
                    normalized_correlation = np.abs(
                        (design[:, inactive] / norms[inactive][None, :]).T @ residual
                    )
                    strongest_position = int(np.argmax(np.max(
                        normalized_correlation, axis=1
                    )))
                    strongest_inactive = inactive[strongest_position]
                    proposal = sorted([*structural_active, strongest_inactive])
                    score, fitted_coefficients, proposal_rmse = structural_score(proposal)
                    proposals.append((
                        score, f"add:{allowed_terms[strongest_inactive].label}",
                        proposal, fitted_coefficients, proposal_rmse,
                    ))
                # Replace the weakest active term with the strongest
                # residual-correlated inactive term. This explores a new
                # structure without growing the model or enumerating all pairs.
                if structural_active and strongest_inactive is not None:
                    strengths = np.max(np.abs(structural_coefficients), axis=1)
                    weakest_position = int(np.argmin(strengths))
                    removed_index = structural_active[weakest_position]
                    proposal = sorted([
                        value for value in structural_active
                        if value != removed_index
                    ] + [strongest_inactive])
                    if proposal != structural_active:
                        score, fitted_coefficients, proposal_rmse = structural_score(proposal)
                        proposals.append((
                            score,
                            f"replace:{allowed_terms[removed_index].label}->"
                            f"{allowed_terms[strongest_inactive].label}",
                            proposal, fitted_coefficients, proposal_rmse,
                        ))
                if not proposals:
                    break
                best = min(proposals, key=lambda item: (item[0], item[1]))
                if best[0] >= current_score - 1e-10:
                    break
                current_score, mutation, structural_active, structural_coefficients, structural_rmse = best
                structural_terms = tuple(allowed_terms[index] for index in structural_active)
                structural_id = f"d{degree}-m{round_index}-s{structural_round}"
                structural_dimensions: tuple[tuple[str, ...], ...] = ()
                if state_dimensions is not None:
                    structural_dimensions = tuple(
                        tuple(str(value) for value in (
                            (state_dimensions[output_name] / time_dimension)
                            / term_dimension(term)
                        ).exponents)
                        for output_name in state_names
                        for term in structural_terms
                    )
                candidates.append(EquationCandidate(
                    search_id=structural_id,
                    parent_search_id=structural_parent,
                    mutation=mutation,
                    degree=degree,
                    sparsity_threshold=float(threshold),
                    terms=structural_terms,
                    coefficients=structural_coefficients,
                    training_rmse=structural_rmse,
                    coefficient_dimensions=structural_dimensions,
                ))
                structural_parent = structural_id
    return tuple(candidates)
