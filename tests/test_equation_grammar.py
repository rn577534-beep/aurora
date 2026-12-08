import numpy as np
import pytest

from aurora.constraints.dimensions import Dimension
from aurora.discovery.equation_grammar import (
    build_feature_library,
    evaluate_features,
    search_equation_candidates,
)


def test_feature_library_contains_polynomial_and_trigonometric_terms():
    terms = build_feature_library(2, 2)
    labels = {(term.kind, term.indices) for term in terms}
    assert ("constant", ()) in labels
    assert ("polynomial", (0, 1)) in labels
    assert ("sin", (0,)) in labels
    assert ("cos", (1,)) in labels
    assert ("sin_product", (0, 1)) in labels
    assert ("tanh_product", (1, 1)) in labels


def test_feature_evaluation_is_finite_and_matches_allowlisted_functions():
    states = np.array([[0.0, 1.0], [0.5, -0.5]])
    terms = build_feature_library(2, 1)
    matrix = evaluate_features(states, terms)
    assert matrix.shape == (2, len(terms))
    assert np.isfinite(matrix).all()


def test_sparse_search_records_parent_child_mutation_lineage():
    states = np.linspace(-1.0, 1.0, 50).reshape(-1, 1)
    derivatives = -0.8 * states
    candidates = search_equation_candidates(
        states, derivatives, ("x",), max_degree=2,
        thresholds=(1e-8, 1e-3, 1e-2),
    )
    assert len(candidates) == 6
    first_degree = [item for item in candidates if item.degree == 1]
    assert first_degree[0].parent_search_id is None
    assert first_degree[1].parent_search_id == first_degree[0].search_id
    assert first_degree[2].parent_search_id == first_degree[1].search_id
    assert all(np.isfinite(item.training_rmse) for item in candidates)


def test_si_constraints_exclude_trigonometric_terms_for_dimensioned_states():
    states = np.linspace(0.1, 1.0, 30).reshape(-1, 1)
    derivatives = -states
    candidates = search_equation_candidates(
        states,
        derivatives,
        ("position",),
        max_degree=1,
        state_dimensions={"position": Dimension.base("length")},
    )
    assert candidates
    assert all(
        term.kind not in {"sin", "cos"}
        for candidate in candidates
        for term in candidate.terms
    )


def test_si_constraints_record_coefficient_dimensions():
    states = np.linspace(0.1, 1.0, 30).reshape(-1, 1)
    derivatives = -2.0 * states
    candidates = search_equation_candidates(
        states,
        derivatives,
        ("position",),
        max_degree=1,
        thresholds=(1e-8,),
        state_dimensions={"position": Dimension.base("length")},
    )
    assert candidates
    assert candidates[0].coefficient_dimensions
    # For d(position)/dt = c * position, c has dimension 1/time.
    expected = tuple(str(value) for value in (
        Dimension.base("time") ** -1
    ).exponents)
    assert expected in candidates[0].coefficient_dimensions


@pytest.mark.parametrize(
    ("states", "derivatives", "names"),
    [
        (np.ones(3), np.ones((3, 1)), ("x",)),
        (np.ones((3, 1)), np.ones((2, 1)), ("x",)),
        (np.array([[np.nan], [0.0]]), np.ones((2, 1)), ("x",)),
    ],
)
def test_search_rejects_invalid_input_shapes_or_nonfinite_values(states, derivatives, names):
    with pytest.raises(ValueError):
        search_equation_candidates(states, derivatives, names)


def test_nonlinear_feature_library_is_bounded_and_evaluates_safely():
    states = np.array([[-2.0], [0.0], [2.0]])
    terms = build_feature_library(1, 1)
    kinds = {term.kind for term in terms}
    assert {"tanh", "exp_neg_square", "log1p_square", "rational_saturating"} <= kinds
    matrix = evaluate_features(states, terms)
    assert np.isfinite(matrix).all()
    tanh_columns = [i for i, term in enumerate(terms) if term.kind == "tanh"]
    assert np.all(np.abs(matrix[:, tanh_columns]) <= 1.0)


def test_si_constraints_exclude_all_nonlinear_transforms_for_dimensioned_states():
    states = np.linspace(0.1, 1.0, 30).reshape(-1, 1)
    candidates = search_equation_candidates(
        states, -states, ("position",), max_degree=1,
        state_dimensions={"position": Dimension.base("length")},
    )
    nonlinear = {
        "sin", "cos", "tanh", "exp_neg_square",
        "log1p_square", "rational_saturating",
    }
    assert all(term.kind not in nonlinear for item in candidates for term in item.terms)


def test_search_can_recover_a_non_polynomial_tanh_structure():
    states = np.linspace(-2.0, 2.0, 201).reshape(-1, 1)
    derivatives = 0.7 * np.tanh(states)
    candidates = search_equation_candidates(
        states, derivatives, ("phase",), max_degree=1,
        thresholds=(1e-8,),
    )
    tanh_candidates = [
        item for item in candidates
        if any(term.kind == "tanh" for term in item.terms)
    ]
    assert tanh_candidates
    assert min(item.training_rmse for item in tanh_candidates) < 1e-10


def test_structural_mutations_add_or_remove_terms_with_parent_lineage():
    states = np.linspace(-1.5, 1.5, 101).reshape(-1, 1)
    derivatives = -0.8 * states + 0.03 * states**3
    candidates = search_equation_candidates(
        states,
        derivatives,
        ("x",),
        max_degree=3,
        thresholds=(0.2,),
        structural_mutation_rounds=3,
    )
    structural = [item for item in candidates if item.mutation.startswith(("add:", "remove:"))]
    assert structural
    by_id = {item.search_id: item for item in candidates}
    assert all(item.parent_search_id in by_id for item in structural)
    assert all(np.isfinite(item.training_rmse) for item in structural)
    assert all(
        item.mutation.startswith(("add:", "remove:", "replace:"))
        for item in structural
    )
    replacements = [item for item in structural if item.mutation.startswith("replace:")]
    for item in replacements:
        before, after = item.mutation.removeprefix("replace:").split("->")
        assert before and after and before != after
    assert all(item.terms and item.coefficients.shape[0] == len(item.terms) for item in structural)


def test_structural_mutation_budget_is_bounded():
    states = np.linspace(-1.0, 1.0, 40).reshape(-1, 1)
    with pytest.raises(ValueError, match="mutation budget"):
        search_equation_candidates(
            states, -states, ("x",), structural_mutation_rounds=9
        )


def test_feature_library_enforces_state_dimension_budget():
    with pytest.raises(ValueError, match="state_count"):
        build_feature_library(9, 2)


def test_compositional_features_evaluate_pairwise_state_products():
    states = np.array([[0.5, 2.0], [-1.0, 0.25]])
    terms = build_feature_library(2, 1)
    matrix = evaluate_features(states, terms)
    position = next(
        index for index, term in enumerate(terms)
        if term.kind == "sin_product" and term.indices == (0, 1)
    )
    assert np.allclose(matrix[:, position], np.sin(states[:, 0] * states[:, 1]))


def test_si_constraints_admit_composite_transform_only_for_dimensionless_product():
    states = np.linspace(0.1, 1.0, 40).reshape(-1, 1)
    length = Dimension.base("length")
    inverse_length = length ** -1
    candidates = search_equation_candidates(
        states, -states, ("x",), max_degree=1,
        state_dimensions={"x": length},
    )
    assert all(
        term.kind not in {"sin_product", "tanh_product", "exp_neg_product_square"}
        for candidate in candidates for term in candidate.terms
    )
    # Two states whose dimensions cancel are tested in the 2D grammar.
    rng = np.random.default_rng(12)
    states_2d = rng.uniform(0.2, 1.2, size=(120, 2))
    product = states_2d[:, 0] * states_2d[:, 1]
    derivatives_2d = np.column_stack([np.sin(product), np.cos(product)])
    dimensions = {"x": length, "y": inverse_length}
    candidates_2d = search_equation_candidates(
        states_2d, derivatives_2d, ("x", "y"),
        max_degree=1, state_dimensions=dimensions,
    )
    admitted = {term.kind for item in candidates_2d for term in item.terms}
    assert "sin_product" in admitted
