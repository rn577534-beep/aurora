import numpy as np
import pytest

from aurora.constraints.dimensions import Dimension
from aurora.discovery.expression_tree import (
    Expression,
    evaluate_expression,
    fit_expression_constants,
    generate_expression_trees,
    infer_expression_dimension,
    search_expression_trees,
)


def test_expression_tree_evaluation_and_canonicalization():
    states = np.array([[1.0, 2.0], [2.0, 3.0]])
    tree = Expression(
        "sin",
        (Expression("multiply", (
            Expression("variable", index=0),
            Expression("variable", index=1),
        )),),
    )
    np.testing.assert_allclose(
        evaluate_expression(tree, states),
        np.sin(states[:, 0] * states[:, 1]),
    )
    assert tree.node_count == 4
    assert tree.depth == 3
    assert tree.canonical() == "sin((x0*x1))"


def test_tree_generation_is_bounded_and_deterministic():
    first = generate_expression_trees(2, max_depth=2, max_nodes=4)
    second = generate_expression_trees(2, max_depth=2, max_nodes=4)
    assert [item.canonical() for item in first] == [item.canonical() for item in second]
    assert all(item.depth <= 2 and item.node_count <= 4 for item in first)
    assert any(item.op == "sin" for item in first)


def test_dimension_inference_rejects_dimensioned_sine_argument():
    length = Dimension.base("length")
    x = Expression("variable", index=0)
    with pytest.raises(ValueError, match="dimensionless"):
        infer_expression_dimension(Expression("sin", (x,)), (length,))
    product = Expression("multiply", (x, x))
    assert infer_expression_dimension(product, (length,)) == length**2


def test_dimension_inference_checks_addition():
    length = Dimension.base("length")
    time = Dimension.base("time")
    tree = Expression("add", (
        Expression("variable", index=0),
        Expression("variable", index=1),
    ))
    with pytest.raises(ValueError, match="identical dimensions"):
        infer_expression_dimension(tree, (length, time))


def test_constant_optimizer_recovers_affine_parameters():
    states = np.linspace(-2.0, 2.0, 100).reshape(-1, 1)
    feature = Expression("sin", (Expression("variable", index=0),))
    target = 0.35 + 2.4 * np.sin(states[:, 0])
    fit = fit_expression_constants(feature, states, target)
    assert fit.training_rmse < 1e-7
    assert fit.intercept == pytest.approx(0.35, abs=1e-6)
    assert fit.scale == pytest.approx(2.4, abs=1e-6)
    assert fit.evaluations <= 256


def test_expression_search_ranks_candidate_trees():
    states = np.linspace(-2.0, 2.0, 80).reshape(-1, 1)
    target = -0.2 + 1.7 * np.tanh(states[:, 0])
    fits = search_expression_trees(states, target, max_candidates=32)
    assert fits
    assert fits[0].training_rmse < 0.1
    assert len(fits) <= 32


def test_expression_limits_and_invalid_variables_are_rejected():
    with pytest.raises(ValueError):
        generate_expression_trees(9)
    with pytest.raises(ValueError):
        generate_expression_trees(1, max_depth=5)
    with pytest.raises(ValueError):
        evaluate_expression(
            Expression("variable", index=2), np.ones((3, 1))
        )


def test_tree_discovery_uses_validation_for_selection_and_heldout_test():
    from aurora.discovery.expression_tree import discover_expression_tree

    train_x = np.linspace(-1.5, 1.5, 80).reshape(-1, 1)
    validation_x = np.linspace(-1.4, 1.4, 40).reshape(-1, 1)
    test_x = np.linspace(-1.3, 1.3, 30).reshape(-1, 1)
    def target(values):
        return 0.15 + 1.3 * np.sin(values[:, 0])
    report = discover_expression_tree(
        train_x, target(train_x),
        validation_x, target(validation_x),
        test_x, target(test_x),
        max_candidates=24,
    )
    assert report.trials
    assert report.trials[0].validation_rmse <= report.trials[-1].validation_rmse
    assert report.final_test_rmse < 1e-6
    assert "untouched test" in report.selection_rule


def test_tree_discovery_rejects_mismatched_split_schema():
    from aurora.discovery.expression_tree import discover_expression_tree

    with pytest.raises(ValueError, match="same state schema"):
        discover_expression_tree(
            np.ones((10, 1)), np.ones(10),
            np.ones((5, 2)), np.ones(5),
            np.ones((5, 1)), np.ones(5),
        )


def test_sparse_expression_basis_recovers_two_term_relationship():
    from aurora.discovery.expression_tree import discover_expression_basis

    train = np.linspace(-1.0, 1.0, 180).reshape(-1, 1)
    validation = np.linspace(-0.95, 0.95, 90).reshape(-1, 1)
    train_target = -0.4 * train[:, 0] + 0.7 * np.sin(train[:, 0])
    validation_target = -0.4 * validation[:, 0] + 0.7 * np.sin(validation[:, 0])
    fit = discover_expression_basis(
        train, train_target, validation, validation_target, max_terms=3
    )
    prediction = sum(
        coefficient * evaluate_expression(feature, validation)
        for feature, coefficient in zip(fit.features, fit.coefficients, strict=True)
    )
    assert fit.validation_rmse < 1e-6
    assert np.sqrt(np.mean((validation_target - prediction) ** 2)) < 1e-6
    assert len(fit.features) <= 3


def test_sparse_expression_basis_never_accepts_test_split():
    from aurora.discovery.expression_tree import discover_expression_basis

    train = np.linspace(-1.0, 1.0, 40).reshape(-1, 1)
    validation = np.linspace(-0.8, 0.8, 20).reshape(-1, 1)
    with pytest.raises(ValueError, match="schema-aligned"):
        discover_expression_basis(
            train, np.ones(40), validation, np.ones(19)
        )


def test_expression_basis_applies_recursive_si_filter_and_coefficient_units():
    from aurora.constraints.dimensions import Dimension
    from aurora.discovery.expression_tree import discover_expression_basis

    length = Dimension.base("length")
    time = Dimension.base("time")
    train = np.linspace(-1.0, 1.0, 120).reshape(-1, 1)
    validation = np.linspace(-0.9, 0.9, 60).reshape(-1, 1)
    train_target = -0.5 * train[:, 0]
    validation_target = -0.5 * validation[:, 0]
    fit = discover_expression_basis(
        train,
        train_target,
        validation,
        validation_target,
        max_terms=2,
        state_dimensions=(length,),
        target_dimension=length / time,
    )
    assert fit.feature_dimensions is not None
    assert fit.coefficient_dimensions is not None
    assert all(feature.op not in {"sin", "cos", "tanh", "exp_neg_square"} for feature in fit.features)
    assert all(
        coefficient_dimension * feature_dimension == length / time
        for coefficient_dimension, feature_dimension
        in zip(fit.coefficient_dimensions, fit.feature_dimensions, strict=True)
    )


def test_expression_basis_requires_both_si_dimension_arguments():
    from aurora.constraints.dimensions import Dimension
    from aurora.discovery.expression_tree import discover_expression_basis

    states = np.ones((20, 1))
    with pytest.raises(ValueError, match="supplied together"):
        discover_expression_basis(
            states, np.ones(20), states, np.ones(20),
            state_dimensions=(Dimension.base("length"),),
        )


def test_sparse_expression_basis_can_discover_nonzero_intercept():
    from aurora.discovery.expression_tree import discover_expression_basis

    train = np.linspace(-1.0, 1.0, 160).reshape(-1, 1)
    validation = np.linspace(-0.9, 0.9, 80).reshape(-1, 1)
    train_target = 0.4 + 0.7 * np.sin(train[:, 0])
    validation_target = 0.4 + 0.7 * np.sin(validation[:, 0])
    fit = discover_expression_basis(
        train, train_target, validation, validation_target, max_terms=3
    )
    prediction = sum(
        coefficient * evaluate_expression(feature, validation)
        for feature, coefficient in zip(fit.features, fit.coefficients, strict=True)
    )
    assert fit.validation_rmse < 1e-6
    assert np.sqrt(np.mean((validation_target - prediction) ** 2)) < 1e-6


def test_sparse_expression_basis_enforces_matrix_memory_budget():
    from aurora.discovery.expression_tree import discover_expression_basis

    train = np.ones((10_000, 1))
    validation = np.ones((10_000, 1))
    with pytest.raises(ValueError, match="matrix budget"):
        discover_expression_basis(
            train, np.ones(10_000), validation, np.ones(10_000),
            max_candidates=128,
        )


def test_coupled_expression_discovery_selects_shared_vector_field_support():
    from aurora.discovery.expression_tree import discover_coupled_expression_basis

    rng = np.random.default_rng(13)
    train = rng.uniform(-1.0, 1.0, size=(240, 2))
    validation = rng.uniform(-0.9, 0.9, size=(120, 2))
    train_targets = np.column_stack((
        0.15 - 0.5 * train[:, 0] + 0.7 * train[:, 1],
        -0.05 + 0.3 * train[:, 0] - 0.2 * train[:, 1],
    ))
    validation_targets = np.column_stack((
        0.15 - 0.5 * validation[:, 0] + 0.7 * validation[:, 1],
        -0.05 + 0.3 * validation[:, 0] - 0.2 * validation[:, 1],
    ))
    length = Dimension.base("length")
    target_dimension = length / Dimension.base("time")
    fit = discover_coupled_expression_basis(
        train, train_targets, validation, validation_targets,
        state_dimensions=(length, length),
        target_dimensions=(target_dimension, target_dimension),
        max_terms=3, max_candidates=32,
    )
    assert len(fit.coefficients) == 2
    assert fit.validation_rmse[0] < 1e-6
    assert fit.validation_rmse[1] < 1e-6
    assert fit.joint_validation_score < 1e-10
    assert {feature.canonical() for feature in fit.features} >= {"x0", "x1"}


def test_sparse_expression_basis_uses_uncertainty_weights():
    from aurora.discovery.expression_tree import discover_expression_basis

    train = np.linspace(-1.0, 1.0, 120).reshape(-1, 1)
    validation = np.linspace(-0.9, 0.9, 60).reshape(-1, 1)
    target = 2.0 * train[:, 0]
    target[0] += 100.0
    weights = np.ones(train.shape[0])
    weights[0] = 0.001
    fit = discover_expression_basis(
        train, target, validation, 2.0 * validation[:, 0],
        max_terms=2, train_weights=weights,
    )
    prediction = sum(
        coefficient * evaluate_expression(feature, validation)
        for feature, coefficient in zip(fit.features, fit.coefficients, strict=True)
    )
    assert np.sqrt(np.mean((prediction - 2.0 * validation[:, 0]) ** 2)) < 0.05
