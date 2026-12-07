"""Bounded structural evolution for allowlisted symbolic expression trees.

Mutation and subtree crossover operate on immutable AST nodes. Candidate
fitness is computed only on the training split; validation is reserved for
downstream model selection. No generated source code is executed.
"""
from __future__ import annotations

import random
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from aurora.discovery.expression_tree import Expression, evaluate_expression, generate_expression_trees

_UNARY = ("sin", "cos", "tanh", "exp_neg_square")
_BINARY = ("add", "multiply")


def _paths(node: Expression, prefix: tuple[int, ...] = ()) -> tuple[tuple[int, ...], ...]:
    result = [prefix]
    for index, child in enumerate(node.children):
        result.extend(_paths(child, prefix + (index,)))
    return tuple(result)


def _at(node: Expression, path: tuple[int, ...]) -> Expression:
    for index in path:
        node = node.children[index]
    return node


def _replace(node: Expression, path: tuple[int, ...], replacement: Expression) -> Expression:
    if not path:
        return replacement
    index = path[0]
    children = list(node.children)
    children[index] = _replace(children[index], path[1:], replacement)
    return Expression(node.op, tuple(children), index=node.index, value=node.value)


def mutate_expression_tree(
    tree: Expression,
    state_count: int,
    rng: random.Random,
    *,
    max_depth: int = 3,
    max_nodes: int = 9,
) -> Expression:
    """Apply one bounded structural mutation; returns the input if none fit."""
    if not 1 <= state_count <= 8 or max_depth > 4 or max_nodes > 31:
        raise ValueError("unsupported state or tree bound")
    paths = list(_paths(tree))
    path = rng.choice(paths)
    target = _at(tree, path)
    choices: list[Expression] = []
    if target.op == "variable":
        choices.extend(Expression("variable", index=i) for i in range(state_count) if i != target.index)
        choices.extend(Expression(op, (target,)) for op in _UNARY)
    else:
        choices.extend(Expression(op, (target,)) for op in _UNARY if op != target.op)
        variable = Expression("variable", index=rng.randrange(state_count))
        choices.extend(Expression(op, (target, variable)) for op in _BINARY)
        if target.children:
            choices.extend(target.children)
    rng.shuffle(choices)
    for candidate in choices:
        result = _replace(tree, path, candidate)
        if result.depth <= max_depth and result.node_count <= max_nodes:
            return result
    return tree


def crossover_expression_trees(
    left: Expression,
    right: Expression,
    rng: random.Random,
    *,
    max_depth: int = 3,
    max_nodes: int = 9,
) -> Expression:
    """Exchange one subtree from the second parent into the first."""
    left_path = rng.choice(_paths(left))
    right_path = rng.choice(_paths(right))
    child = _replace(left, left_path, _at(right, right_path))
    return child if child.depth <= max_depth and child.node_count <= max_nodes else left


def _training_score(
    tree: Expression,
    states: NDArray[np.float64],
    target: NDArray[np.float64],
) -> float:
    values = evaluate_expression(tree, states)
    design = np.column_stack((np.ones(values.size), values))
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    residual = target - design @ coefficients
    mse = float(np.mean(np.square(residual)))
    # A BIC-like training-only objective discourages structurally large trees.
    # Node count is a complexity proxy, not a formal count of free parameters.
    return float(
        values.size * np.log(max(mse, np.finfo(float).tiny))
        + tree.node_count * np.log(max(values.size, 2))
    )


def evolve_expression_trees(
    states: NDArray[np.float64],
    target: NDArray[np.float64],
    *,
    initial_trees: Iterable[Expression] | None = None,
    max_depth: int = 3,
    max_nodes: int = 9,
    population_size: int = 32,
    generations: int = 2,
    max_candidates: int = 128,
    random_state: int = 42,
) -> tuple[Expression, ...]:
    """Evolve a deterministic bounded candidate population using train-only loss."""
    if (
        states.ndim != 2 or not np.isfinite(states).all()
        or target.shape != (states.shape[0],) or not np.isfinite(target).all()
    ):
        raise ValueError("states and target must be finite and aligned")
    if (
        not 1 <= population_size <= 64 or not 0 <= generations <= 8
        or not 1 <= max_candidates <= 256 or not 1 <= max_depth <= 4
        or not 1 <= max_nodes <= 31
    ):
        raise ValueError("evolution budget is outside supported limits")
    rng = random.Random(random_state)
    seed_trees = list(initial_trees or generate_expression_trees(
        states.shape[1], max_depth=max_depth, max_nodes=max_nodes
    ))
    population: dict[str, Expression] = {}
    for tree in seed_trees:
        if tree.depth <= max_depth and tree.node_count <= max_nodes:
            population.setdefault(tree.canonical(), tree)
    if not population:
        raise ValueError("initial expression population is empty")
    # Keep a diverse deterministic seed sample within the explicit budget.
    ordered = sorted(population.values(), key=lambda item: item.canonical())
    population = {item.canonical(): item for item in ordered[:population_size]}
    evaluated = dict(population)
    for _ in range(generations):
        ranked = sorted(
            population.values(),
            key=lambda item: (_training_score(item, states, target), item.canonical()),
        )
        parents = ranked[:max(2, min(len(ranked), population_size // 2))]
        proposals: dict[str, Expression] = {item.canonical(): item for item in parents}
        attempts = 0
        while len(proposals) < population_size and attempts < population_size * 12:
            attempts += 1
            first = rng.choice(parents)
            if rng.random() < 0.5:
                child = mutate_expression_tree(
                    first, states.shape[1], rng, max_depth=max_depth, max_nodes=max_nodes
                )
            else:
                second = rng.choice(parents)
                child = crossover_expression_trees(
                    first, second, rng, max_depth=max_depth, max_nodes=max_nodes
                )
                if child == first:
                    child = mutate_expression_tree(
                        first, states.shape[1], rng, max_depth=max_depth, max_nodes=max_nodes
                    )
            if child.depth <= max_depth and child.node_count <= max_nodes:
                proposals.setdefault(child.canonical(), child)
                evaluated.setdefault(child.canonical(), child)
        population = proposals
    ranked_all = sorted(
        evaluated.values(),
        key=lambda item: (_training_score(item, states, target), item.canonical()),
    )
    return tuple(ranked_all[:max_candidates])
