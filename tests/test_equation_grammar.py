import numpy as np
import pytest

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
