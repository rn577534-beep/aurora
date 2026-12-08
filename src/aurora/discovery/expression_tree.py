"""Bounded symbolic expression-tree generation and constant fitting.

Only immutable allowlisted nodes are evaluated; no Python source, eval, or
user-supplied callable is executed. Constant fitting uses training arrays only.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from aurora.constraints.dimensions import Dimension


@dataclass(frozen=True, slots=True)
class Expression:
    op: str
    children: tuple[Expression, ...] = ()
    index: int | None = None
    value: float | None = None

    def __post_init__(self) -> None:
        arity = {
            "variable": 0, "constant": 0, "add": 2, "multiply": 2,
            "sin": 1, "cos": 1, "tanh": 1, "exp_neg_square": 1,
        }
        if self.op not in arity or len(self.children) != arity[self.op]:
            raise ValueError("invalid expression operation or arity")
        if self.op == "variable" and (self.index is None or self.index < 0):
            raise ValueError("variable nodes require a non-negative index")
        if self.op == "constant" and (self.value is None or not isfinite(self.value)):
            raise ValueError("constant nodes require a finite value")
        if self.op not in {"variable", "constant"} and (self.index is not None or self.value is not None):
            raise ValueError("operator nodes cannot carry leaf data")

    @property
    def node_count(self) -> int:
        return 1 + sum(child.node_count for child in self.children)

    @property
    def depth(self) -> int:
        return 1 + max((child.depth for child in self.children), default=0)

    def canonical(self) -> str:
        if self.op == "variable":
            return f"x{self.index}"
        if self.op == "constant":
            return f"{self.value:.8g}"
        if self.op in {"sin", "cos", "tanh", "exp_neg_square"}:
            label = "exp(-x^2)" if self.op == "exp_neg_square" else self.op
            return f"{label}({self.children[0].canonical()})"
        symbol = "+" if self.op == "add" else "*"
        parts = (
            sorted(child.canonical() for child in self.children)
            if self.op in {"add", "multiply"}
            else [child.canonical() for child in self.children]
        )
        return f"({parts[0]}{symbol}{parts[1]})"


def evaluate_expression(
    expression: Expression, states: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Evaluate an allowlisted tree over a finite (observations, states) matrix."""
    if states.ndim != 2 or not np.isfinite(states).all():
        raise ValueError("states must be a finite two-dimensional array")

    def visit(node: Expression) -> NDArray[np.float64]:
        if node.op == "variable":
            if node.index is None or node.index >= states.shape[1]:
                raise ValueError("expression references an unavailable state variable")
            return states[:, node.index]
        if node.op == "constant":
            return np.full(states.shape[0], float(node.value), dtype=float)
        values = [visit(child) for child in node.children]
        if node.op == "add":
            result = values[0] + values[1]
        elif node.op == "multiply":
            result = values[0] * values[1]
        elif node.op == "sin":
            result = np.sin(values[0])
        elif node.op == "cos":
            result = np.cos(values[0])
        elif node.op == "tanh":
            result = np.tanh(values[0])
        else:
            result = np.exp(-np.square(values[0]))
        if not np.isfinite(result).all():
            raise FloatingPointError("expression evaluation became non-finite")
        return result

    return visit(expression)


def infer_expression_dimension(
    expression: Expression, state_dimensions: tuple[Dimension, ...]
) -> Dimension:
    """Infer SI dimensions recursively; reject invalid sums and transcendental inputs."""
    if expression.op == "variable":
        if expression.index is None or expression.index >= len(state_dimensions):
            raise ValueError("missing SI dimension for expression variable")
        return state_dimensions[expression.index]
    if expression.op == "constant":
        return Dimension.dimensionless()
    dimensions = [
        infer_expression_dimension(child, state_dimensions)
        for child in expression.children
    ]
    if expression.op == "add":
        if dimensions[0] != dimensions[1]:
            raise ValueError("addition requires identical dimensions")
        return dimensions[0]
    if expression.op == "multiply":
        return dimensions[0] * dimensions[1]
    if dimensions[0] != Dimension.dimensionless():
        raise ValueError(f"{expression.op} requires a dimensionless argument")
    return Dimension.dimensionless()


def generate_expression_trees(
    state_count: int, *, max_depth: int = 2, max_nodes: int = 4
) -> tuple[Expression, ...]:
    """Generate a deterministic finite grammar of shallow expression trees."""
    if not 1 <= state_count <= 8:
        raise ValueError("state_count must be from 1 through 8")
    if not 1 <= max_depth <= 4 or not 1 <= max_nodes <= 31:
        raise ValueError("tree bounds are outside the supported limits")
    variables = [Expression("variable", index=i) for i in range(state_count)]
    candidates: list[Expression] = list(variables)
    for variable in variables:
        candidates.extend(
            Expression(op, (variable,))
            for op in ("sin", "cos", "tanh", "exp_neg_square")
        )
    for left_index, left in enumerate(variables):
        for right in variables[left_index:]:
            product = Expression("multiply", (left, right))
            candidates.append(product)
            candidates.extend(
                Expression(op, (product,))
                for op in ("sin", "tanh", "exp_neg_square")
            )
    unique = {
        item.canonical(): item for item in candidates
        if item.depth <= max_depth and item.node_count <= max_nodes
    }
    return tuple(unique[key] for key in sorted(unique))


@dataclass(frozen=True, slots=True)
class TreeFit:
    feature: Expression
    fitted_expression: Expression
    intercept: float
    scale: float
    training_rmse: float
    evaluations: int


def fit_expression_constants(
    feature: Expression,
    states: NDArray[np.float64],
    target: NDArray[np.float64],
    *,
    max_evaluations: int = 256,
    bound: float = 100.0,
) -> TreeFit:
    """Fit intercept and scale by bounded deterministic coordinate search.

    This is a small, reproducible optimizer, not a global-optimum guarantee.
    The supplied target is assumed to be training data; callers must reserve
    validation/test observations for model selection and final assessment.
    """
    if target.ndim != 1 or target.shape[0] != states.shape[0] or not np.isfinite(target).all():
        raise ValueError("target must be a finite vector aligned with states")
    if not 4 <= max_evaluations <= 4096 or not isfinite(bound) or bound <= 0:
        raise ValueError("invalid constant-optimization budget or bound")
    values = evaluate_expression(feature, states)
    if not np.isfinite(values).all():
        raise FloatingPointError("feature values are non-finite")

    # Least-squares initialization for the two affine constants.
    design = np.column_stack((np.ones(values.size), values))
    initial = np.linalg.lstsq(design, target, rcond=None)[0]
    params = np.clip(initial, -bound, bound)
    evaluations = 1

    def loss(candidate: NDArray[np.float64]) -> float:
        residual = target - (candidate[0] + candidate[1] * values)
        return float(np.mean(np.square(residual)))

    best_loss = loss(params)
    step = max(1.0, float(np.max(np.abs(params))) * 0.25)
    while evaluations + 4 <= max_evaluations and step > 1e-5:
        improved = False
        for coordinate in range(2):
            for direction in (-1.0, 1.0):
                proposal = params.copy()
                proposal[coordinate] = np.clip(
                    proposal[coordinate] + direction * step, -bound, bound
                )
                score = loss(proposal)
                evaluations += 1
                if score + 1e-15 < best_loss:
                    params, best_loss = proposal, score
                    improved = True
        if not improved:
            step *= 0.5

    intercept, scale = (float(params[0]), float(params[1]))
    fitted = Expression(
        "add",
        (
            Expression("constant", value=intercept),
            Expression(
                "multiply",
                (Expression("constant", value=scale), feature),
            ),
        ),
    )
    return TreeFit(
        feature=feature,
        fitted_expression=fitted,
        intercept=intercept,
        scale=scale,
        training_rmse=float(np.sqrt(best_loss)),
        evaluations=evaluations,
    )


def search_expression_trees(
    states: NDArray[np.float64],
    target: NDArray[np.float64],
    *,
    max_depth: int = 2,
    max_nodes: int = 4,
    max_candidates: int = 64,
    max_evaluations_per_candidate: int = 128,
) -> tuple[TreeFit, ...]:
    """Generate and fit a bounded set of symbolic candidate trees."""
    if not 1 <= max_candidates <= 256:
        raise ValueError("max_candidates must be from 1 through 256")
    trees = generate_expression_trees(
        states.shape[1], max_depth=max_depth, max_nodes=max_nodes
    )[:max_candidates]
    fits = [
        fit_expression_constants(
            tree, states, target, max_evaluations=max_evaluations_per_candidate
        )
        for tree in trees
    ]
    return tuple(sorted(fits, key=lambda fit: (fit.training_rmse, fit.feature.canonical())))


@dataclass(frozen=True, slots=True)
class TreeTrial:
    fit: TreeFit
    validation_rmse: float


@dataclass(frozen=True, slots=True)
class TreeDiscoveryReport:
    selected: TreeFit
    trials: tuple[TreeTrial, ...]
    final_test_rmse: float
    selection_rule: str


def discover_expression_tree(
    train_states: NDArray[np.float64],
    train_target: NDArray[np.float64],
    validation_states: NDArray[np.float64],
    validation_target: NDArray[np.float64],
    test_states: NDArray[np.float64],
    test_target: NDArray[np.float64],
    *,
    max_depth: int = 2,
    max_nodes: int = 4,
    max_candidates: int = 64,
    max_evaluations_per_candidate: int = 128,
) -> TreeDiscoveryReport:
    """Fit on training data, select on validation, and test once at the end.

    The test arrays are never passed to the optimizer or validation ranking.
    All splits must use the same state-column schema.
    """
    arrays = (
        (train_states, train_target),
        (validation_states, validation_target),
        (test_states, test_target),
    )
    state_count = train_states.shape[1] if train_states.ndim == 2 else 0
    for states, target in arrays:
        if (
            states.ndim != 2 or states.shape[1] != state_count
            or target.ndim != 1 or target.shape[0] != states.shape[0]
            or not np.isfinite(states).all() or not np.isfinite(target).all()
        ):
            raise ValueError("all splits must be finite and share the same state schema")

    fits = search_expression_trees(
        train_states,
        train_target,
        max_depth=max_depth,
        max_nodes=max_nodes,
        max_candidates=max_candidates,
        max_evaluations_per_candidate=max_evaluations_per_candidate,
    )
    trials = []
    for fit in fits:
        prediction = evaluate_expression(fit.fitted_expression, validation_states)
        validation_rmse = float(np.sqrt(np.mean(np.square(validation_target - prediction))))
        trials.append(TreeTrial(fit=fit, validation_rmse=validation_rmse))
    trials.sort(key=lambda item: (
        item.validation_rmse,
        item.fit.fitted_expression.node_count,
        item.fit.feature.canonical(),
    ))
    selected = trials[0].fit
    test_prediction = evaluate_expression(selected.fitted_expression, test_states)
    final_test_rmse = float(np.sqrt(np.mean(np.square(test_target - test_prediction))))
    return TreeDiscoveryReport(
        selected=selected,
        trials=tuple(trials),
        final_test_rmse=final_test_rmse,
        selection_rule=(
            "fit constants on training only; select lowest validation RMSE; "
            "evaluate the selected tree once on untouched test observations"
        ),
    )


@dataclass(frozen=True, slots=True)
class ExpressionBasisFit:
    features: tuple[Expression, ...]
    coefficients: tuple[float, ...]
    training_rmse: float
    validation_rmse: float
    candidate_count: int
    feature_dimensions: tuple[Dimension, ...] | None = None
    coefficient_dimensions: tuple[Dimension, ...] | None = None


def discover_expression_basis(
    train_states: NDArray[np.float64],
    train_target: NDArray[np.float64],
    validation_states: NDArray[np.float64],
    validation_target: NDArray[np.float64],
    *,
    max_terms: int = 3,
    max_depth: int = 3,
    max_nodes: int = 4,
    max_candidates: int = 96,
    state_dimensions: tuple[Dimension, ...] | None = None,
    target_dimension: Dimension | None = None,
    priority_features: tuple[Expression, ...] = (),
    train_weights: NDArray[np.float64] | None = None,
    validation_weights: NDArray[np.float64] | None = None,
) -> ExpressionBasisFit:
    """Discover a sparse sum of expression trees using train/validation only.

    Greedy residual-correlation proposes basis terms. Coefficients are jointly
    refit by least squares on training data after each addition. Validation
    RMSE chooses the retained model size; no test observations are accepted.
    """
    if not 1 <= max_terms <= 8 or not 1 <= max_candidates <= 256:
        raise ValueError("basis search limits are outside supported bounds")
    if (
        train_states.ndim != 2 or validation_states.ndim != 2
        or train_states.shape[1] != validation_states.shape[1]
        or train_target.shape != (train_states.shape[0],)
        or validation_target.shape != (validation_states.shape[0],)
        or not all(np.isfinite(array).all() for array in (
            train_states, validation_states, train_target, validation_target
        ))
    ):
        raise ValueError("training and validation arrays must be finite and schema-aligned")

    if (train_states.shape[0] + validation_states.shape[0]) * max_candidates > 2_000_000:
        raise ValueError("expression-basis matrix budget exceeded (2,000,000 elements)")
    if train_weights is None:
        train_weights = np.ones(train_target.shape, dtype=float)
    if validation_weights is None:
        validation_weights = np.ones(validation_target.shape, dtype=float)
    if (
        train_weights.shape != train_target.shape
        or validation_weights.shape != validation_target.shape
        or not np.isfinite(train_weights).all()
        or not np.isfinite(validation_weights).all()
        or np.any(train_weights <= 0) or np.any(validation_weights <= 0)
    ):
        raise ValueError("sample weights must be finite, positive, and aligned with targets")
    train_weights = train_weights / np.mean(train_weights)
    validation_weights = validation_weights / np.mean(validation_weights)

    if (state_dimensions is None) != (target_dimension is None):
        raise ValueError("state_dimensions and target_dimension must be supplied together")
    if state_dimensions is not None and len(state_dimensions) != train_states.shape[1]:
        raise ValueError("state_dimensions must match the state-column count")

    if not isinstance(priority_features, tuple) or any(
        not isinstance(tree, Expression)
        or tree.depth > max_depth or tree.node_count > max_nodes
        for tree in priority_features
    ):
        raise ValueError("priority_features must be a tuple of bounded Expression trees")
    trees = list(generate_expression_trees(
        train_states.shape[1], max_depth=max_depth, max_nodes=max_nodes
    ))
    # Bounded structural evolution expands the initial grammar without running
    # generated code. Fitness uses training data only; validation remains for
    # final basis-size selection.
    from aurora.discovery.expression_evolution import evolve_expression_trees

    evolved = evolve_expression_trees(
        train_states,
        train_target,
        initial_trees=(*priority_features, *trees),
        max_depth=max_depth,
        max_nodes=max_nodes,
        population_size=min(32, max_candidates),
        generations=2,
        max_candidates=max_candidates,
        random_state=42,
    )
    seed_limit = max(1, max_candidates // 2)
    evolved_limit = max_candidates - seed_limit
    trees = list(priority_features) + trees[:seed_limit] + list(evolved[:evolved_limit])
    trees = list({tree.canonical(): tree for tree in trees}.values())
    trees.insert(0, Expression("constant", value=1.0))
    unique: dict[str, Expression] = {}
    for tree in trees:
        unique.setdefault(tree.canonical(), tree)
    trees = list(unique.values())
    feature_dimensions: dict[str, Dimension] = {}
    if state_dimensions is not None:
        dimensionally_valid = []
        for tree in trees:
            try:
                inferred = infer_expression_dimension(tree, state_dimensions)
            except ValueError:
                continue
            dimensionally_valid.append(tree)
            feature_dimensions[tree.canonical()] = inferred
        trees = dimensionally_valid
    trees = trees[:max_candidates]
    if not trees:
        raise ValueError("SI constraints rejected every expression-tree feature")

    train_matrix = np.column_stack([
        evaluate_expression(tree, train_states) for tree in trees
    ])
    validation_matrix = np.column_stack([
        evaluate_expression(tree, validation_states) for tree in trees
    ])
    # A bounded beam avoids committing to the single locally strongest
    # residual feature. This matters when the target is a sum of terms whose
    # individual correlations are weaker than a flexible surrogate feature.
    beam: list[tuple[int, ...]] = [()]
    best: tuple[float, float, tuple[int, ...], NDArray[np.float64]] | None = None
    beam_width = min(24, max(8, max_candidates // 3))
    expansion_width = min(12, len(trees))

    for _ in range(min(max_terms, len(trees))):
        expanded: dict[tuple[int, ...], tuple[float, float, NDArray[np.float64]]] = {}
        for selected in beam:
            residual = train_target.copy()
            if selected:
                current = train_matrix[:, selected]
                root_weights = np.sqrt(train_weights)
                current_coefficients = np.linalg.lstsq(
                    current * root_weights[:, None], train_target * root_weights, rcond=None
                )[0]
                residual -= current @ current_coefficients

            available = [index for index in range(len(trees)) if index not in selected]
            ranked: list[tuple[float, int]] = []
            for index in available:
                column = train_matrix[:, index]
                weighted_column = column * np.sqrt(train_weights)
                weighted_residual = residual * np.sqrt(train_weights)
                denominator = float(
                    np.linalg.norm(weighted_column) * np.linalg.norm(weighted_residual)
                )
                correlation = (
                    abs(float(weighted_column @ weighted_residual)) / denominator
                    if denominator > 1e-14 else 0.0
                )
                ranked.append((correlation, index))
            ranked.sort(key=lambda item: (-item[0], item[1]))
            for _, next_index in ranked[:expansion_width]:
                proposal = tuple(sorted((*selected, next_index)))
                design = train_matrix[:, proposal]
                root_weights = np.sqrt(train_weights)
                coefficients = np.linalg.lstsq(
                    design * root_weights[:, None], train_target * root_weights, rcond=None
                )[0]
                train_error = train_target - design @ coefficients
                validation_error = validation_target - validation_matrix[:, proposal] @ coefficients
                train_rmse = float(np.sqrt(np.average(np.square(train_error), weights=train_weights)))
                validation_rmse = float(np.sqrt(
                    np.average(np.square(validation_error), weights=validation_weights)
                ))
                expanded[proposal] = (validation_rmse, train_rmse, coefficients.copy())
                snapshot = (validation_rmse, train_rmse, proposal, coefficients.copy())
                if best is None or (snapshot[0], len(snapshot[2]), snapshot[2]) < (
                    best[0], len(best[2]), best[2]
                ):
                    best = snapshot
        if not expanded:
            break
        beam = [
            proposal for proposal, _ in sorted(
                expanded.items(),
                key=lambda item: (item[1][0], len(item[0]), item[0]),
            )[:beam_width]
        ]

    if best is None:
        raise ValueError("expression grammar produced no candidate features")
    return ExpressionBasisFit(
        features=tuple(trees[index] for index in best[2]),
        coefficients=tuple(float(value) for value in best[3]),
        training_rmse=best[1],
        validation_rmse=best[0],
        candidate_count=len(trees),
        feature_dimensions=(
            tuple(feature_dimensions[tree.canonical()] for tree in (trees[index] for index in best[2]))
            if state_dimensions is not None else None
        ),
        coefficient_dimensions=(
            tuple(
                target_dimension / feature_dimensions[trees[index].canonical()]
                for index in best[2]
            )
            if target_dimension is not None else None
        ),
    )


@dataclass(frozen=True, slots=True)
class CoupledExpressionBasisFit:
    """Shared symbolic support with a jointly scored multi-output coefficient matrix."""

    features: tuple[Expression, ...]
    coefficients: tuple[tuple[float, ...], ...]
    training_rmse: tuple[float, ...]
    validation_rmse: tuple[float, ...]
    joint_validation_score: float
    candidate_count: int
    feature_dimensions: tuple[Dimension, ...]
    coefficient_dimensions: tuple[tuple[Dimension, ...], ...]


def discover_coupled_expression_basis(
    train_states: NDArray[np.float64],
    train_targets: NDArray[np.float64],
    validation_states: NDArray[np.float64],
    validation_targets: NDArray[np.float64],
    *,
    state_dimensions: tuple[Dimension, ...],
    target_dimensions: tuple[Dimension, ...],
    train_weights: NDArray[np.float64] | None = None,
    validation_weights: NDArray[np.float64] | None = None,
    max_terms: int = 4,
    max_depth: int = 2,
    max_nodes: int = 4,
    max_candidates: int = 64,
    random_state: int = 42,
) -> CoupledExpressionBasisFit:
    """Discover a shared sparse feature support for a coupled vector field.

    All output equations are fitted together on one shared candidate library.
    Each output has its own uncertainty weights and coefficients; a single
    normalized multi-output validation objective selects the common support.
    No test data are accepted by this function.
    """
    if (
        train_states.ndim != 2 or validation_states.ndim != 2
        or train_states.shape[1] != validation_states.shape[1]
        or train_targets.ndim != 2 or validation_targets.ndim != 2
        or train_targets.shape[1] != validation_targets.shape[1]
        or train_targets.shape[0] != train_states.shape[0]
        or validation_targets.shape[0] != validation_states.shape[0]
        or train_targets.shape[1] != len(target_dimensions)
        or len(state_dimensions) != train_states.shape[1]
        or not all(np.isfinite(array).all() for array in (
            train_states, validation_states, train_targets, validation_targets
        ))
    ):
        raise ValueError("coupled state/target arrays and dimension schemas must align")
    if (
        not 1 <= max_terms <= 8 or not 1 <= max_candidates <= 256
        or not 1 <= max_depth <= 4 or not 1 <= max_nodes <= 31
    ):
        raise ValueError("coupled expression search limits are outside supported bounds")
    if (train_states.shape[0] + validation_states.shape[0]) * max_candidates > 2_000_000:
        raise ValueError("coupled expression matrix budget exceeded (2,000,000 elements)")
    if train_weights is None:
        train_weights = np.ones(train_targets.shape, dtype=float)
    if validation_weights is None:
        validation_weights = np.ones(validation_targets.shape, dtype=float)
    if (
        train_weights.shape != train_targets.shape
        or validation_weights.shape != validation_targets.shape
        or not np.isfinite(train_weights).all()
        or not np.isfinite(validation_weights).all()
        or np.any(train_weights <= 0) or np.any(validation_weights <= 0)
    ):
        raise ValueError("coupled sample weights must be finite, positive, and target-aligned")
    train_weights = train_weights / np.mean(train_weights, axis=0, keepdims=True)
    validation_weights = validation_weights / np.mean(validation_weights, axis=0, keepdims=True)

    # A common evolved candidate pool is seeded independently by each output.
    from aurora.discovery.expression_evolution import evolve_expression_trees

    constant = Expression("constant", value=1.0)
    candidate_map: dict[str, Expression] = {constant.canonical(): constant}
    candidate_map.update({
        tree.canonical(): tree for tree in generate_expression_trees(
            train_states.shape[1], max_depth=max_depth, max_nodes=max_nodes
        )
    })
    for output_index in range(train_targets.shape[1]):
        evolved = evolve_expression_trees(
            train_states,
            train_targets[:, output_index],
            initial_trees=tuple(candidate_map.values()),
            max_depth=max_depth,
            max_nodes=max_nodes,
            population_size=min(16, max_candidates),
            generations=1,
            max_candidates=max_candidates,
            random_state=random_state + output_index,
        )
        for tree in evolved:
            candidate_map.setdefault(tree.canonical(), tree)

    valid: list[Expression] = []
    dimensions: dict[str, Dimension] = {}
    for tree in sorted(candidate_map.values(), key=lambda item: item.canonical()):
        try:
            dimensions[tree.canonical()] = infer_expression_dimension(tree, state_dimensions)
        except ValueError:
            continue
        valid.append(tree)
    valid = valid[:max_candidates]
    if not valid:
        raise ValueError("SI constraints rejected every coupled expression feature")
    train_matrix = np.column_stack([evaluate_expression(tree, train_states) for tree in valid])
    validation_matrix = np.column_stack([
        evaluate_expression(tree, validation_states) for tree in valid
    ])

    target_scales = np.asarray([
        np.sqrt(np.average(
            np.square(
                validation_targets[:, output_index]
                - np.average(
                    validation_targets[:, output_index],
                    weights=validation_weights[:, output_index],
                )
            ),
            weights=validation_weights[:, output_index],
        ))
        for output_index in range(validation_targets.shape[1])
    ])
    target_scales = np.maximum(target_scales, 1e-12)

    def fit_support(support: tuple[int, ...]):
        coefficients = np.zeros((len(support), train_targets.shape[1]), dtype=float)
        train_errors = np.empty(train_targets.shape[1], dtype=float)
        validation_errors = np.empty(train_targets.shape[1], dtype=float)
        for output_index in range(train_targets.shape[1]):
            root = np.sqrt(train_weights[:, output_index])
            design = train_matrix[:, support]
            coefficients[:, output_index] = np.linalg.lstsq(
                design * root[:, None],
                train_targets[:, output_index] * root,
                rcond=None,
            )[0]
            train_residual = train_targets[:, output_index] - design @ coefficients[:, output_index]
            validation_residual = (
                validation_targets[:, output_index]
                - validation_matrix[:, support] @ coefficients[:, output_index]
            )
            train_errors[output_index] = np.sqrt(np.average(
                train_residual**2, weights=train_weights[:, output_index]
            ))
            validation_errors[output_index] = np.sqrt(np.average(
                validation_residual**2, weights=validation_weights[:, output_index]
            ))
        joint_score = float(np.mean(np.square(validation_errors / target_scales)))
        return coefficients, train_errors, validation_errors, joint_score

    beam: list[tuple[int, ...]] = [()]
    best = None
    beam_width = min(16, max(4, max_candidates // 4))
    expansion_width = min(12, len(valid))
    for _ in range(min(max_terms, len(valid))):
        expanded: dict[tuple[int, ...], tuple] = {}
        for support in beam:
            residuals = train_targets.copy()
            if support:
                coefficients, _, _, _ = fit_support(support)
                residuals -= train_matrix[:, support] @ coefficients
            ranked: list[tuple[float, int]] = []
            for feature_index in range(len(valid)):
                if feature_index in support:
                    continue
                column = train_matrix[:, feature_index]
                score = 0.0
                for output_index in range(train_targets.shape[1]):
                    root = np.sqrt(train_weights[:, output_index])
                    weighted_column = column * root
                    weighted_residual = residuals[:, output_index] * root
                    denominator = np.linalg.norm(weighted_column) * np.linalg.norm(weighted_residual)
                    correlation = (
                        abs(float(weighted_column @ weighted_residual)) / denominator
                        if denominator > 1e-14 else 0.0
                    )
                    score += correlation**2
                ranked.append((score, feature_index))
            ranked.sort(key=lambda item: (-item[0], item[1]))
            for _, feature_index in ranked[:expansion_width]:
                proposal = tuple(sorted((*support, feature_index)))
                fitted = fit_support(proposal)
                expanded[proposal] = fitted
                snapshot = (fitted[3], len(proposal), proposal, fitted)
                if best is None or snapshot[:2] < best[:2]:
                    best = snapshot
        if not expanded:
            break
        beam = [
            support for support, _ in sorted(
                expanded.items(), key=lambda item: (item[1][3], len(item[0]), item[0])
            )[:beam_width]
        ]
    if best is None:
        raise ValueError("coupled expression grammar produced no candidate support")
    support = best[2]
    coefficients, train_errors, validation_errors, joint_score = best[3]
    return CoupledExpressionBasisFit(
        features=tuple(valid[index] for index in support),
        coefficients=tuple(
            tuple(float(value) for value in coefficients[:, output_index])
            for output_index in range(train_targets.shape[1])
        ),
        training_rmse=tuple(float(value) for value in train_errors),
        validation_rmse=tuple(float(value) for value in validation_errors),
        joint_validation_score=joint_score,
        candidate_count=len(valid),
        feature_dimensions=tuple(dimensions[valid[index].canonical()] for index in support),
        coefficient_dimensions=tuple(
            tuple(
                target_dimensions[output_index] / dimensions[valid[index].canonical()]
                for index in support
            )
            for output_index in range(train_targets.shape[1])
        ),
    )
