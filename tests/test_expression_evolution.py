import random

import numpy as np

from aurora.discovery.expression_tree import Expression
from aurora.discovery.expression_evolution import (
    crossover_expression_trees,
    evolve_expression_trees,
    mutate_expression_tree,
)


def test_structural_mutation_is_bounded_and_reproducible():
    tree = Expression("variable", index=0)
    first = mutate_expression_tree(tree, 2, random.Random(4), max_depth=3, max_nodes=7)
    second = mutate_expression_tree(tree, 2, random.Random(4), max_depth=3, max_nodes=7)
    assert first == second
    assert first.depth <= 3
    assert first.node_count <= 7


def test_subtree_crossover_respects_limits():
    left = Expression("sin", (Expression("variable", index=0),))
    right = Expression("multiply", (Expression("variable", index=0), Expression("variable", index=1)))
    child = crossover_expression_trees(left, right, random.Random(9), max_depth=3, max_nodes=7)
    assert child.depth <= 3
    assert child.node_count <= 7


def test_evolution_is_deterministic_and_train_data_only():
    states = np.linspace(-1, 1, 80).reshape(-1, 1)
    target = -0.4 * states[:, 0] + 0.15 * np.sin(states[:, 0])
    seeds = (Expression("variable", index=0),)
    first = evolve_expression_trees(
        states, target, initial_trees=seeds, population_size=12,
        generations=3, max_candidates=20, random_state=12,
    )
    second = evolve_expression_trees(
        states, target, initial_trees=seeds, population_size=12,
        generations=3, max_candidates=20, random_state=12,
    )
    assert first == second
    assert first
    assert all(tree.depth <= 3 and tree.node_count <= 9 for tree in first)


def test_evolution_rejects_invalid_budget():
    states = np.ones((5, 1))
    with np.testing.assert_raises(ValueError):
        evolve_expression_trees(states, np.ones(5), population_size=100)


def test_evolution_fitness_penalizes_redundant_tree_complexity():
    from aurora.discovery.expression_evolution import _training_score

    states = np.linspace(-1, 1, 50).reshape(-1, 1)
    target = np.zeros(50)
    simple = Expression("variable", index=0)
    complex_tree = Expression("sin", (simple,))
    assert _training_score(simple, states, target) < _training_score(
        complex_tree, states, target
    )
