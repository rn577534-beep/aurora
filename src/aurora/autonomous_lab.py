"""Bounded closed-loop equation discovery in isolated virtual experiments.

The lab generates synthetic trajectories, searches an allowlisted equation
grammar, applies each candidate by numerical integration, mutates sparsity,
and reports validation and untouched test scores. The hidden simulator is an
evaluation oracle, not evidence about nature.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import sympy as sp
from numpy.typing import NDArray

from aurora.constraints.dimensions import Dimension
from aurora.discovery.equation_grammar import (
    EquationCandidate,
    FeatureTerm,
    build_feature_library,
    evaluate_features,
    search_equation_candidates,
)
from aurora.discovery.noisy_data import add_measurement_noise, differentiate_trajectories
from aurora.discovery.expression_tree import (
    Expression,
    ExpressionBasisFit,
    discover_expression_basis,
    evaluate_expression,
)


def _conditional_bootstrap_interval(values: list[float]) -> tuple[float, float] | None:
    """Return a percentile interval only when conditional samples exist."""
    if not values:
        return None
    samples = np.asarray(values, dtype=float)
    if not np.isfinite(samples).all():
        raise ValueError("bootstrap coefficient samples must be finite")
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return float(lower), float(upper)


@dataclass(frozen=True)
class VirtualSystem:
    name: str
    state_names: tuple[str, ...]
    parameters: dict[str, float | str]
    rhs: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    initial_condition: Callable[[np.random.Generator], NDArray[np.float64]]


@dataclass(frozen=True)
class ModelTrial:
    search_id: str
    parent_search_id: str | None
    mutation: str
    degree: int
    sparsity_threshold: float
    equations: tuple[str, ...]
    active_terms: tuple[str, ...]
    active_term_count: int
    training_derivative_rmse: float
    validation_rollout_rmse: float
    coefficient_dimensions: tuple[tuple[str, ...], ...]
    generation: int = 0


@dataclass(frozen=True)
class AutonomousDiscoveryReport:
    environment: str
    seed: int
    state_names: tuple[str, ...]
    environment_parameters: dict[str, float | str]
    generated_trajectories: dict[str, int]
    candidate_trials: tuple[ModelTrial, ...]
    finalist_search_ids: tuple[str, ...]
    generations_completed: int
    generation_candidate_counts: tuple[int, ...]
    selected_degree: int
    selected_equations: tuple[str, ...]
    selected_active_terms: tuple[str, ...]
    final_test_rollout_rmse: float
    selected_coefficients: tuple[tuple[float, ...], ...]
    selected_term_specs: tuple[tuple[str, tuple[int, ...]], ...]
    integration_step: float
    integration_steps: int
    selection_rule: str
    measurement_noise_std: float
    derivative_estimation: str
    si_dimension_check: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _generate_virtual_system(seed: int) -> VirtualSystem:
    """Create a seeded two-state ODE from a bounded allowlisted AST grammar.

    Linear damping anchors each state; independently sampled cross-state
    nonlinear terms create a fresh, reproducible test environment. This is a
    finite grammar generator, not unrestricted equation synthesis.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7319]))
    damping_x = float(rng.uniform(0.35, 0.65))
    damping_y = float(rng.uniform(0.35, 0.65))
    x = Expression("variable", index=0)
    y = Expression("variable", index=1)
    xy = Expression("multiply", (x, y))
    operators = ("sin", "tanh", "exp_neg_square")
    selected = rng.choice(operators, size=2, replace=False)
    feature_x = Expression(str(selected[0]), (xy,))
    feature_y = Expression(str(selected[1]), (xy,))
    cross_x = float(rng.uniform(0.025, 0.075))
    cross_y = float(rng.uniform(0.025, 0.075))
    linear_xy = float(rng.uniform(-0.04, 0.04))
    linear_yx = float(rng.uniform(-0.04, 0.04))

    def rhs(state: NDArray[np.float64]) -> NDArray[np.float64]:
        row = state.reshape(1, -1)
        nonlinear_x = float(evaluate_expression(feature_x, row)[0])
        nonlinear_y = float(evaluate_expression(feature_y, row)[0])
        return np.asarray([
            -damping_x * state[0] + linear_xy * state[1] + cross_x * nonlinear_x,
            -damping_y * state[1] + linear_yx * state[0] + cross_y * nonlinear_y,
        ], dtype=float)

    parameters = {
        "damping_x": damping_x,
        "damping_y": damping_y,
        "linear_xy": linear_xy,
        "linear_yx": linear_yx,
        "nonlinear_x_amplitude": cross_x,
        "nonlinear_y_amplitude": cross_y,
        "nonlinear_x_operator": str(selected[0]),
        "nonlinear_y_operator": str(selected[1]),
        "nonlinear_argument": "(x*y)",
        "generator_seed": float(seed),
    }
    return VirtualSystem(
        name=f"evolved_generated_seed_{seed}",
        state_names=("x", "y"),
        parameters=parameters,
        rhs=rhs,
        initial_condition=lambda generator: np.asarray([
            generator.uniform(-0.8, 0.8), generator.uniform(-0.8, 0.8)
        ], dtype=float),
    )


def _system(name: str, *, seed: int = 42) -> VirtualSystem:
    if name == "evolved_generated":
        return _generate_virtual_system(seed)
    if name == "generated":
        rng = np.random.default_rng(seed)
        decay = float(rng.uniform(0.55, 1.0))
        cubic = float(rng.uniform(0.04, 0.16))
        sine_amplitude = float(rng.uniform(0.05, 0.35) * decay)
        return VirtualSystem(
            name=f"generated_seed_{seed}",
            state_names=("x",),
            parameters={
                "decay_rate": decay,
                "cubic_damping": cubic,
                "sine_amplitude": sine_amplitude,
            },
            rhs=lambda y: np.array([
                -decay * y[0] - cubic * y[0] ** 3 + sine_amplitude * np.sin(y[0])
            ], dtype=float),
            initial_condition=lambda generator: np.array([generator.uniform(-1.0, 1.0)]),
        )
    if name == "exponential_decay":
        return VirtualSystem(
            name=name,
            state_names=("x",),
            parameters={"decay_rate": 0.8},
            rhs=lambda y: np.array([-0.8 * y[0]], dtype=float),
            initial_condition=lambda rng: np.array([rng.uniform(0.4, 2.0)]),
        )
    if name == "logistic_growth":
        return VirtualSystem(
            name=name,
            state_names=("population",),
            parameters={"growth_rate": 1.2, "carrying_capacity": 1.5},
            rhs=lambda y: np.array([1.2 * y[0] * (1.0 - y[0] / 1.5)]),
            initial_condition=lambda rng: np.array([rng.uniform(0.12, 1.15)]),
        )
    if name == "damped_oscillator":
        return VirtualSystem(
            name=name,
            state_names=("position", "velocity"),
            parameters={"spring_rate": 1.5, "damping_rate": 0.25},
            rhs=lambda y: np.array([y[1], -1.5 * y[0] - 0.25 * y[1]]),
            initial_condition=lambda rng: np.array(
                [rng.uniform(-1.2, 1.2), rng.uniform(-0.8, 0.8)]
            ),
        )
    if name == "harmonic_oscillator":
        return VirtualSystem(
            name=name,
            state_names=("position", "momentum"),
            parameters={"mass": 1.0, "spring_constant": 1.0},
            rhs=lambda y: np.array([y[1], -y[0]], dtype=float),
            initial_condition=lambda rng: np.array(
                [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]
            ),
        )
    if name == "nonlinear_hamiltonian":
        return VirtualSystem(
            name=name,
            state_names=("position", "momentum"),
            parameters={"mass": 1.0, "quadratic_potential": 1.0, "quartic_potential": 0.2},
            rhs=lambda y: np.array([y[1], -y[0] - 0.2 * y[0] ** 3], dtype=float),
            initial_condition=lambda rng: np.array(
                [rng.uniform(-1.0, 1.0), rng.uniform(-0.9, 0.9)]
            ),
        )
    if name == "sinusoidal_dynamics":
        return VirtualSystem(
            name=name,
            state_names=("phase",),
            parameters={"amplitude": 0.7},
            rhs=lambda y: np.array([-0.7 * np.sin(y[0])], dtype=float),
            initial_condition=lambda rng: np.array([rng.uniform(-2.4, 2.4)]),
        )
    if name == "coupled_nonlinear":
        return VirtualSystem(
            name=name,
            state_names=("x", "y"),
            parameters={
                "x_damping": 0.35,
                "y_damping": 0.28,
                "x_coupling": 0.12,
                "y_coupling": 0.10,
            },
            rhs=lambda state: np.array([
                -0.35 * state[0] + 0.12 * np.tanh(state[0] * state[1]),
                -0.28 * state[1] + 0.10 * np.sin(state[0] * state[1]),
            ], dtype=float),
            initial_condition=lambda rng: np.array([
                rng.uniform(-1.0, 1.0), rng.uniform(-0.9, 0.9)
            ]),
        )
    if name == "coupled_nonlinear_shifted":
        return VirtualSystem(
            name=name,
            state_names=("x", "y"),
            parameters={
                "x_damping": 0.43,
                "y_damping": 0.22,
                "x_coupling": 0.08,
                "y_coupling": 0.14,
            },
            rhs=lambda state: np.array([
                -0.43 * state[0] + 0.08 * np.tanh(state[0] * state[1]),
                -0.22 * state[1] + 0.14 * np.sin(state[0] * state[1]),
            ], dtype=float),
            initial_condition=lambda rng: np.array([
                rng.uniform(-1.0, 1.0), rng.uniform(-0.9, 0.9)
            ]),
        )
    raise ValueError(
        "unknown virtual environment; choose evolved_generated, generated, harmonic_oscillator, "
        "exponential_decay, logistic_growth, damped_oscillator, "
        "sinusoidal_dynamics, coupled_nonlinear, or coupled_nonlinear_shifted"
    )


def _rk4(
    rhs: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    initial: NDArray[np.float64],
    dt: float,
    steps: int,
) -> NDArray[np.float64]:
    states = np.empty((steps + 1, initial.size), dtype=float)
    states[0] = initial
    for index in range(steps):
        current = states[index]
        k1 = rhs(current)
        k2 = rhs(current + 0.5 * dt * k1)
        k3 = rhs(current + 0.5 * dt * k2)
        k4 = rhs(current + dt * k3)
        states[index + 1] = current + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if (
            not np.isfinite(states[index + 1]).all()
            or np.max(np.abs(states[index + 1])) > 1e8
        ):
            raise FloatingPointError("virtual trajectory diverged or became non-finite")
    return states


def _feature_names(
    terms: Sequence[FeatureTerm], state_names: Sequence[str]
) -> tuple[str, ...]:
    names = []
    for term in terms:
        if term.kind == "constant":
            names.append("1")
        elif term.kind == "polynomial":
            counts = [term.indices.count(index) for index in range(len(state_names))]
            names.append("*".join(
                name if power == 1 else f"{name}^{power}"
                for name, power in zip(state_names, counts, strict=True) if power
            ))
        elif term.kind in {"sin_product", "tanh_product", "exp_neg_product_square"}:
            argument = "*".join(state_names[index] for index in term.indices)
            function = {
                "sin_product": "sin",
                "tanh_product": "tanh",
                "exp_neg_product_square": "exp_neg_square",
            }[term.kind]
            names.append(f"{function}({argument})")
        else:
            names.append(f"{term.kind}({state_names[term.indices[0]]})")
    return tuple(names)


def _make_rhs(
    coefficients: NDArray[np.float64],
    active_terms: Sequence[FeatureTerm],
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    def rhs(state: NDArray[np.float64]) -> NDArray[np.float64]:
        row = evaluate_features(state.reshape(1, -1), active_terms)
        return (row @ coefficients).reshape(-1)

    return rhs


def _equations(
    coefficients: NDArray[np.float64],
    active_terms: Sequence[FeatureTerm],
    state_names: Sequence[str],
) -> tuple[str, ...]:
    symbols = {name: sp.Symbol(name) for name in state_names}
    expressions = []
    for output_index, state_name in enumerate(state_names):
        expression = sp.Integer(0)
        for term_index, term in enumerate(active_terms):
            if term.kind == "constant":
                term_expr = sp.Integer(1)
            elif term.kind == "polynomial":
                term_expr = sp.prod(symbols[state_names[index]] for index in term.indices)
            elif term.kind == "sin":
                term_expr = sp.sin(symbols[state_names[term.indices[0]]])
            elif term.kind == "cos":
                term_expr = sp.cos(symbols[state_names[term.indices[0]]])
            elif term.kind == "tanh":
                term_expr = sp.tanh(symbols[state_names[term.indices[0]]])
            elif term.kind == "exp_neg_square":
                term_expr = sp.exp(-symbols[state_names[term.indices[0]]] ** 2)
            elif term.kind == "log1p_square":
                term_expr = sp.log(1 + symbols[state_names[term.indices[0]]] ** 2)
            elif term.kind == "rational_saturating":
                value = symbols[state_names[term.indices[0]]]
                term_expr = value / (1 + value**2)
            elif term.kind in {"sin_product", "tanh_product", "exp_neg_product_square"}:
                value = sp.prod(symbols[state_names[index]] for index in term.indices)
                if term.kind == "sin_product":
                    term_expr = sp.sin(value)
                elif term.kind == "tanh_product":
                    term_expr = sp.tanh(value)
                else:
                    term_expr = sp.exp(-(value**2))
            else:
                raise ValueError(f"unsupported equation term: {term.kind}")
            expression += (
                sp.Float(float(coefficients[term_index, output_index]), 10) * term_expr
            )
        expressions.append(f"d({state_name})/dt = {sp.simplify(expression)}")
    return tuple(expressions)


def _generate_split(
    system: VirtualSystem,
    *,
    rng: np.random.Generator,
    trajectory_count: int,
    dt: float,
    steps: int,
    measurement_noise_std: float = 0.0,
    derivative_window: int = 7,
    derivative_polynomial_degree: int = 3,
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[NDArray[np.float64], ...]]:
    trajectories = []
    for _ in range(trajectory_count):
        initial = system.initial_condition(rng)
        trajectories.append(_rk4(system.rhs, initial, dt, steps))
    if measurement_noise_std > 0:
        observed = tuple(
            add_measurement_noise(
                trajectory,
                standard_deviation=measurement_noise_std,
                rng=rng,
            )
            for trajectory in trajectories
        )
        states = np.vstack(observed)
        derivatives = differentiate_trajectories(
            observed,
            dt=dt,
            window=derivative_window,
            polynomial_degree=derivative_polynomial_degree,
        )
    else:
        states = np.vstack(trajectories)
        derivatives = np.vstack([system.rhs(state) for state in states])
    return states, derivatives, tuple(trajectories)


def _rollout_rmse(
    rhs: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    system: VirtualSystem,
    initial_conditions: Sequence[NDArray[np.float64]],
    *,
    dt: float,
    steps: int,
) -> float:
    errors = []
    for initial in initial_conditions:
        reference = _rk4(system.rhs, initial, dt, steps)
        predicted = _rk4(rhs, initial, dt, steps)
        errors.append((predicted - reference).reshape(-1))
    values = np.concatenate(errors)
    return float(np.sqrt(np.mean(values**2)))


def run_autonomous_discovery(
    environment: str,
    *,
    seed: int = 42,
    max_degree: int = 3,
    dt: float = 0.025,
    duration: float = 2.0,
    training_trajectories: int = 12,
    validation_trajectories: int = 4,
    test_trajectories: int = 4,
    measurement_noise_std: float = 0.0,
    derivative_window: int = 7,
    derivative_polynomial_degree: int = 3,
    state_dimensions: dict[str, Dimension] | None = None,
    time_dimension: Dimension | None = None,
    population_size: int = 24,
    evolution_generations: int = 3,
) -> AutonomousDiscoveryReport:
    """Create a virtual lab, search/mutate equations, and test model rollouts.

    Candidate structures and sparsity mutations are generated automatically.
    Validation trajectories select the model; independent synthetic test
    trajectories are held back until the final evaluation. Exact simulator
    derivatives remain the training labels in this controlled benchmark.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if (
        not isinstance(max_degree, int)
        or isinstance(max_degree, bool)
        or not 1 <= max_degree <= 3
    ):
        raise ValueError("max_degree must be an integer from 1 through 3")
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(duration) or duration <= 0:
        raise ValueError("dt and duration must be finite and positive")
    if not np.isfinite(measurement_noise_std) or measurement_noise_std < 0:
        raise ValueError("measurement_noise_std must be finite and non-negative")
    if (
        not isinstance(population_size, int) or isinstance(population_size, bool)
        or not 2 <= population_size <= 128
    ):
        raise ValueError("population_size must be an integer from 2 through 128")
    if (
        not isinstance(evolution_generations, int)
        or isinstance(evolution_generations, bool)
        or not 0 <= evolution_generations <= 10
    ):
        raise ValueError("evolution_generations must be an integer from 0 through 10")
    if any(
        not isinstance(count, int) or count < 2
        for count in (training_trajectories, validation_trajectories, test_trajectories)
    ):
        raise ValueError("each split requires at least two trajectories")
    steps_float = duration / dt
    steps = int(round(steps_float))
    if steps < 2 or not np.isclose(steps * dt, duration, rtol=1e-9, atol=1e-12):
        raise ValueError("duration must be an integer multiple of dt with at least two steps")
    if steps * (training_trajectories + validation_trajectories + test_trajectories) > 250_000:
        raise ValueError("virtual lab resource limit exceeded (250,000 integration steps)")

    system = _system(environment, seed=seed)
    ordered_state_dimensions: tuple[Dimension, ...] | None = None
    derivative_dimensions: tuple[Dimension, ...] | None = None
    if state_dimensions is not None:
        if set(state_dimensions) != set(system.state_names):
            raise ValueError("state_dimensions must define every state exactly once")
        if not all(isinstance(value, Dimension) for value in state_dimensions.values()):
            raise TypeError("state_dimensions values must be Dimension instances")
        ordered_state_dimensions = tuple(state_dimensions[name] for name in system.state_names)
        time_dimension = Dimension.base("time")
        derivative_dimensions = tuple(value / time_dimension for value in ordered_state_dimensions)
    seed_sequence = np.random.SeedSequence(seed)
    train_seed, validation_seed, test_seed = seed_sequence.spawn(3)
    train_rng = np.random.default_rng(train_seed)
    validation_rng = np.random.default_rng(validation_seed)
    test_rng = np.random.default_rng(test_seed)

    train_states, train_derivatives, _ = _generate_split(
        system,
        rng=train_rng,
        trajectory_count=training_trajectories,
        dt=dt,
        steps=steps,
        measurement_noise_std=measurement_noise_std,
        derivative_window=derivative_window,
        derivative_polynomial_degree=derivative_polynomial_degree,
    )
    if state_dimensions is not None and set(state_dimensions) != set(system.state_names):
        raise ValueError("state_dimensions must define every environment state exactly")
    validation_initial = tuple(
        system.initial_condition(validation_rng) for _ in range(validation_trajectories)
    )
    test_initial = tuple(
        system.initial_condition(test_rng) for _ in range(test_trajectories)
    )

    candidates: tuple[EquationCandidate, ...] = search_equation_candidates(
        train_states,
        train_derivatives,
        system.state_names,
        max_degree=max_degree,
        state_dimensions=state_dimensions,
        time_dimension=time_dimension,
    )
    trials = []
    fitted = []
    for candidate in candidates:
        candidate_rhs = _make_rhs(candidate.coefficients, candidate.terms)
        try:
            validation_rmse = _rollout_rmse(
                candidate_rhs, system, validation_initial, dt=dt, steps=steps
            )
        except (FloatingPointError, ValueError, OverflowError):
            validation_rmse = float("inf")
        trials.append(
            ModelTrial(
                search_id=candidate.search_id,
                parent_search_id=candidate.parent_search_id,
                mutation=candidate.mutation,
                degree=candidate.degree,
                sparsity_threshold=candidate.sparsity_threshold,
                equations=_equations(
                    candidate.coefficients, candidate.terms, system.state_names
                ),
                active_terms=_feature_names(candidate.terms, system.state_names),
                active_term_count=len(candidate.terms),
                training_derivative_rmse=candidate.training_rmse,
                validation_rollout_rmse=validation_rmse,
                coefficient_dimensions=candidate.coefficient_dimensions,
                generation=0,
            )
        )
        fitted.append((candidate.coefficients, candidate.terms, candidate_rhs))

    # Evolve candidate structures over bounded generations. Parents are
    # selected only from validation-ranked, structurally unique candidates.
    # Crossover combines feature sets; mutation adds, removes, or replaces a
    # feature from the fixed allowlisted grammar. Every child is refit on the
    # training observations and evaluated on validation trajectories.
    generation_counts: list[int] = [len(trials)]
    candidate_by_id: dict[str, EquationCandidate] = {
        item.search_id: item for item in candidates
    }
    full_terms = build_feature_library(
        len(system.state_names), max_degree, include_nonlinear_transforms=True
    )
    if state_dimensions is not None:
        def dimensionless_argument(term: FeatureTerm) -> bool:
            argument = Dimension.dimensionless()
            for index in term.indices:
                argument = argument * state_dimensions[system.state_names[index]]
            return argument == Dimension.dimensionless()

        full_terms = tuple(
            term for term in full_terms
            if term.kind in {"constant", "polynomial"} or dimensionless_argument(term)
        )
    evolution_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(4)[3])
    for generation in range(1, evolution_generations + 1):
        ranked = sorted(
            range(len(trials)),
            key=lambda index: (
                trials[index].validation_rollout_rmse,
                trials[index].active_term_count,
                trials[index].degree,
                trials[index].search_id,
            ),
        )
        parent_indices: list[int] = []
        seen_parent_structures: set[tuple[int, tuple[str, ...]]] = set()
        for index in ranked:
            signature = (trials[index].degree, tuple(sorted(trials[index].active_terms)))
            if signature not in seen_parent_structures and np.isfinite(
                trials[index].validation_rollout_rmse
            ):
                seen_parent_structures.add(signature)
                parent_indices.append(index)
            if len(parent_indices) >= population_size:
                break
        if len(parent_indices) < 2:
            generation_counts.append(0)
            continue
        new_count = 0
        offspring_budget = population_size
        for child_number in range(offspring_budget):
            left_index = parent_indices[child_number % len(parent_indices)]
            right_index = parent_indices[
                (child_number + 1 + child_number // len(parent_indices))
                % len(parent_indices)
            ]
            left = candidate_by_id[trials[left_index].search_id]
            right = candidate_by_id[trials[right_index].search_id]
            left_terms = set(left.terms)
            right_terms = set(right.terms)
            # Alternate intersection and union crossover to balance compact
            # inheritance with exploratory recombination.
            inherited = (
                left_terms & right_terms if child_number % 2 == 0
                else left_terms | right_terms
            )
            if not inherited:
                inherited = left_terms or right_terms
            child_terms = list(sorted(inherited, key=lambda term: (term.kind, term.indices)))
            inactive_terms = [term for term in full_terms if term not in inherited]
            mutation_kind = "crossover:intersection" if child_number % 2 == 0 else "crossover:union"
            if inactive_terms and child_number % 3 != 0:
                added = inactive_terms[int(evolution_rng.integers(len(inactive_terms)))]
                child_terms.append(added)
                mutation_kind += f"+add:{added.label}"
            elif len(child_terms) > 1:
                removed = child_terms.pop(int(evolution_rng.integers(len(child_terms))))
                mutation_kind += f"+remove:{removed.label}"
            child_terms = sorted(set(child_terms), key=lambda term: (term.kind, term.indices))
            # Bound matrix width to keep each generation predictable.
            if len(child_terms) > 32:
                inherited_order = sorted(
                    set(left.terms) | set(right.terms),
                    key=lambda term: (term.kind, term.indices),
                )
                preferred = [term for term in inherited_order if term in child_terms]
                remainder = [term for term in child_terms if term not in preferred]
                child_terms = (preferred + remainder)[:32]
            if not child_terms:
                continue
            child_design = evaluate_features(train_states, child_terms)
            child_coefficients = np.linalg.lstsq(child_design, train_derivatives, rcond=None)[0]
            child_residual = train_derivatives - child_design @ child_coefficients
            child_training_rmse = float(np.sqrt(np.mean(child_residual**2)))
            child_rhs = _make_rhs(child_coefficients, child_terms)
            try:
                child_validation_rmse = _rollout_rmse(
                    child_rhs, system, validation_initial, dt=dt, steps=steps
                )
            except (FloatingPointError, ValueError, OverflowError):
                child_validation_rmse = float("inf")
            child_id = f"g{generation}-c{child_number}"
            parent_id = left.search_id
            if right.search_id != left.search_id:
                mutation_kind += f"+cross:{right.search_id}"
            child_dimensions: tuple[tuple[str, ...], ...] = ()
            if state_dimensions is not None:
                def term_dimension(term: FeatureTerm) -> Dimension:
                    if term.kind == "constant":
                        return Dimension.dimensionless()
                    if term.kind == "polynomial":
                        result = Dimension.dimensionless()
                        for index in term.indices:
                            result = result * state_dimensions[system.state_names[index]]
                        return result
                    return Dimension.dimensionless()

                child_dimensions = tuple(
                    tuple(str(value) for value in (
                        (state_dimensions[output_name] / (time_dimension or Dimension.base("time")))
                        / term_dimension(term)
                    ).exponents)
                    for output_name in system.state_names
                    for term in child_terms
                )
            child_candidate = EquationCandidate(
                search_id=child_id,
                parent_search_id=left.search_id,
                mutation=mutation_kind,
                degree=max(
                    (
                        len(term.indices)
                        if term.kind in {
                            "polynomial", "sin_product", "tanh_product",
                            "exp_neg_product_square",
                        }
                        else 1
                        for term in child_terms
                    ),
                    default=1,
                ),
                sparsity_threshold=min(left.sparsity_threshold, right.sparsity_threshold),
                terms=tuple(child_terms),
                coefficients=child_coefficients,
                training_rmse=child_training_rmse,
            )
            candidate_by_id[child_id] = child_candidate
            trials.append(ModelTrial(
                search_id=child_id,
                parent_search_id=parent_id,
                mutation=mutation_kind,
                degree=child_candidate.degree,
                sparsity_threshold=child_candidate.sparsity_threshold,
                equations=_equations(child_coefficients, child_terms, system.state_names),
                active_terms=_feature_names(child_terms, system.state_names),
                active_term_count=len(child_terms),
                training_derivative_rmse=child_training_rmse,
                validation_rollout_rmse=child_validation_rmse,
                coefficient_dimensions=child_dimensions,
                generation=generation,
            ))
            fitted.append((child_coefficients, tuple(child_terms), child_rhs))
            new_count += 1
        generation_counts.append(new_count)

    # Build a structurally diverse finalist population. Candidates with
    # identical active-term signatures compete for one slot; the validation
    # score, not the training fit, decides which representative survives.
    # This prevents many threshold variants of the same equation from
    # monopolizing the final selection budget.
    representatives: dict[tuple[int, tuple[str, ...]], int] = {}
    for index, trial in enumerate(trials):
        signature = (trial.degree, tuple(sorted(trial.active_terms)))
        previous = representatives.get(signature)
        key = (
            trial.validation_rollout_rmse,
            trial.active_term_count,
            trial.degree,
            trial.sparsity_threshold,
            trial.search_id,
        )
        if previous is None:
            representatives[signature] = index
        else:
            previous_trial = trials[previous]
            previous_key = (
                previous_trial.validation_rollout_rmse,
                previous_trial.active_term_count,
                previous_trial.degree,
                previous_trial.sparsity_threshold,
                previous_trial.search_id,
            )
            if key < previous_key:
                representatives[signature] = index
    finalist_indices = sorted(
        representatives.values(),
        key=lambda index: (
            trials[index].validation_rollout_rmse,
            trials[index].active_term_count,
            trials[index].degree,
            trials[index].sparsity_threshold,
            trials[index].search_id,
        ),
    )[:population_size]
    if not finalist_indices or not np.isfinite(
        [trials[index].validation_rollout_rmse for index in finalist_indices]
    ).any():
        raise RuntimeError("all equation candidates failed validation rollouts")
    selected_index = finalist_indices[0]
    selected_coefficients, selected_terms, selected_rhs = fitted[selected_index]
    try:
        final_test_rmse = _rollout_rmse(
            selected_rhs, system, test_initial, dt=dt, steps=steps
        )
    except (FloatingPointError, ValueError, OverflowError):
        final_test_rmse = float("inf")

    return AutonomousDiscoveryReport(
        environment=system.name,
        seed=seed,
        state_names=system.state_names,
        environment_parameters=dict(system.parameters),
        generated_trajectories={
            "training": training_trajectories,
            "validation": validation_trajectories,
            "test": test_trajectories,
        },
        candidate_trials=tuple(trials),
        finalist_search_ids=tuple(trials[index].search_id for index in finalist_indices),
        generations_completed=evolution_generations,
        generation_candidate_counts=tuple(generation_counts),
        selected_degree=trials[selected_index].degree,
        selected_equations=trials[selected_index].equations,
        selected_active_terms=_feature_names(selected_terms, system.state_names),
        final_test_rollout_rmse=final_test_rmse,
        selected_coefficients=tuple(
            tuple(float(value) for value in row)
            for row in selected_coefficients.tolist()
        ),
        selected_term_specs=tuple(
            (term.kind, term.indices) for term in selected_terms
        ),
        integration_step=dt,
        integration_steps=steps,
        selection_rule=(
            f"deduplicate identical (degree, active-term) structures; retain at most "
            f"{population_size} structurally diverse finalists after {evolution_generations} "
            f"bounded crossover/mutation generations; select lowest validation "
            "rollout RMSE, with ties preferring fewer active terms, lower degree, "
            "lower sparsity threshold, then stable search ID"
        ),
        measurement_noise_std=measurement_noise_std,
        derivative_estimation=(
            "local polynomial least squares" if measurement_noise_std > 0
            else "exact simulator derivatives (noise-free reference mode)"
        ),
        si_dimension_check=(
            "enabled; trigonometric arguments dimension-checked and coefficient dimensions inferred"
            if state_dimensions is not None else "not supplied; SI checks not performed"
        ),
        limitations=(
            "The virtual environment is generated from a predefined reference system; this is controlled recovery, not open-ended discovery of nature.",
            "The grammar includes polynomial interactions, unary transforms, and a bounded second layer of nonlinear transforms over pairwise state products; it still does not search arbitrary expression trees or unrestricted symbolic programs.",
            "Nonlinear transforms require dimensionless state inputs when SI metadata is supplied; dimensioned states are excluded from those transforms.",
            "Evolution uses bounded feature-set crossover and add/remove mutation over an expanded allowlisted grammar. It does not yet evolve arbitrary syntax trees or optimize continuous constants with evolutionary operators.",
            "Noise-aware training uses local polynomial derivatives on noisy sampled trajectories; latent-state uncertainty is not yet modeled.",
            "SI checks require caller-supplied state dimensions; inferred coefficient dimensions do not prove the model is physically correct.",
            "A low held-out simulation error does not establish causal validity, physical truth, or scientific novelty.",
            "Final test trajectories are synthetic and independent by initial-condition split, not independent laboratory measurements.",
        ),
    )


def run_virtual_discovery_suite(*, seed: int = 42) -> tuple[AutonomousDiscoveryReport, ...]:
    """Run the three built-in virtual recovery experiments with distinct seeds."""
    names = (
        "exponential_decay",
        "logistic_growth",
        "damped_oscillator",
        "sinusoidal_dynamics",
        "generated",
    )
    return tuple(
        run_autonomous_discovery(name, seed=seed + index)
        for index, name in enumerate(names)
    )


@dataclass(frozen=True)
class TransferEvaluation:
    source_environment: str
    target_environment: str
    source_seed: int
    target_seed: int
    trajectories_evaluated: int
    rollout_rmse: float
    transferred_without_refitting: bool
    failure_reason: str | None


def evaluate_model_transfer(
    source_report: AutonomousDiscoveryReport,
    target_environment: str,
    *,
    target_seed: int,
    trajectories: int = 6,
    target_system: VirtualSystem | None = None,
) -> TransferEvaluation:
    """Evaluate a discovered equation in a separately generated environment.

    Coefficients and structures are copied unchanged: no fitting or tuning is
    performed on target trajectories. This is virtual parameter/environment
    transfer, not independent physical-world validation.
    """
    if not isinstance(target_seed, int) or isinstance(target_seed, bool):
        raise ValueError("target_seed must be an integer")
    if not isinstance(trajectories, int) or isinstance(trajectories, bool) or not 2 <= trajectories <= 64:
        raise ValueError("trajectories must be an integer from 2 through 64")
    target = target_system or _system(target_environment, seed=target_seed)
    if not isinstance(target, VirtualSystem):
        raise TypeError("target_system must be a VirtualSystem")
    if target.state_names != source_report.state_names:
        raise ValueError("source and target environments must have identical state schemas")
    terms = tuple(FeatureTerm(kind, indices) for kind, indices in source_report.selected_term_specs)
    coefficients = np.asarray(source_report.selected_coefficients, dtype=float)
    if coefficients.ndim != 2 or coefficients.shape != (len(terms), len(target.state_names)):
        raise ValueError("source report contains an invalid selected model representation")
    rhs = _make_rhs(coefficients, terms)
    rng = np.random.default_rng(np.random.SeedSequence(target_seed).spawn(1)[0])
    initials = tuple(target.initial_condition(rng) for _ in range(trajectories))
    try:
        score = _rollout_rmse(
            rhs,
            target,
            initials,
            dt=source_report.integration_step,
            steps=source_report.integration_steps,
        )
        reason = None
    except (FloatingPointError, ValueError, OverflowError) as error:
        score = float("inf")
        reason = str(error)
    return TransferEvaluation(
        source_environment=source_report.environment,
        target_environment=target.name,
        source_seed=source_report.seed,
        target_seed=target_seed,
        trajectories_evaluated=trajectories,
        rollout_rmse=score,
        transferred_without_refitting=True,
        failure_reason=reason,
    )


@dataclass(frozen=True)
class AutonomousTreeDiscoveryReport:
    environment: str
    seed: int
    state_names: tuple[str, ...]
    environment_parameters: dict[str, float | str]
    equations: tuple[str, ...]
    selected_terms: tuple[tuple[str, ...], ...]
    training_derivative_rmse: tuple[float, ...]
    validation_derivative_rmse: tuple[float, ...]
    validation_rollout_rmse: float
    final_test_rollout_rmse: float
    candidate_features_per_equation: tuple[int, ...]
    selected_features: tuple[tuple[Expression, ...], ...]
    selected_coefficients: tuple[tuple[float, ...], ...]
    coefficient_intervals: tuple[tuple[tuple[float, float] | None, ...], ...]
    selection_frequencies: tuple[tuple[tuple[str, float], ...], ...]
    uncertainty_method: str
    feature_dimensions: tuple[tuple[tuple[str, ...], ...], ...] | None
    coefficient_dimensions: tuple[tuple[tuple[str, ...], ...], ...] | None
    si_constraints_applied: bool
    integration_step: float
    integration_steps: int
    selection_rule: str
    limitations: tuple[str, ...]


def run_expression_tree_virtual_discovery(
    environment: str = "coupled_nonlinear",
    *,
    seed: int = 42,
    dt: float = 0.025,
    duration: float = 2.0,
    training_trajectories: int = 16,
    validation_trajectories: int = 6,
    test_trajectories: int = 6,
    max_terms_per_equation: int = 3,
    max_candidates: int = 96,
    bootstrap_repetitions: int = 50,
    state_dimensions: dict[str, Dimension] | None = None,
    priority_features_by_equation: tuple[tuple[Expression, ...], ...] | None = None,
) -> AutonomousTreeDiscoveryReport:
    """Discover multi-term expression-tree ODEs and test them in simulation.

    Each state derivative gets a sparse sum of allowlisted expression trees.
    Coefficients are jointly fitted on training observations; validation
    derivatives choose model size; validation rollouts audit the assembled
    vector field; untouched test trajectories are scored once at the end.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(duration) or duration <= 0:
        raise ValueError("dt and duration must be finite and positive")
    if any(
        not isinstance(count, int) or isinstance(count, bool) or count < 2
        for count in (training_trajectories, validation_trajectories, test_trajectories)
    ):
        raise ValueError("each split requires at least two trajectories")
    if not isinstance(max_terms_per_equation, int) or isinstance(max_terms_per_equation, bool) or not 1 <= max_terms_per_equation <= 8:
        raise ValueError("max_terms_per_equation must be from 1 through 8")
    if not isinstance(max_candidates, int) or isinstance(max_candidates, bool) or not 1 <= max_candidates <= 256:
        raise ValueError("max_candidates must be from 1 through 256")
    if not isinstance(bootstrap_repetitions, int) or isinstance(bootstrap_repetitions, bool) or not 50 <= bootstrap_repetitions <= 200:
        raise ValueError("bootstrap_repetitions must be from 50 through 200")
    steps_float = duration / dt
    steps = int(round(steps_float))
    if steps < 2 or not np.isclose(steps * dt, duration, rtol=1e-9, atol=1e-12):
        raise ValueError("duration must be an integer multiple of dt with at least two steps")
    total_steps = steps * (training_trajectories + validation_trajectories + test_trajectories)
    if total_steps > 250_000:
        raise ValueError("virtual lab resource limit exceeded (250,000 integration steps)")

    system = _system(environment, seed=seed)
    ordered_state_dimensions: tuple[Dimension, ...] | None = None
    derivative_dimensions: tuple[Dimension, ...] | None = None
    if state_dimensions is not None:
        if set(state_dimensions) != set(system.state_names):
            raise ValueError("state_dimensions must define every state exactly once")
        if not all(isinstance(value, Dimension) for value in state_dimensions.values()):
            raise TypeError("state_dimensions values must be Dimension instances")
        ordered_state_dimensions = tuple(state_dimensions[name] for name in system.state_names)
        time_dimension = Dimension.base("time")
        derivative_dimensions = tuple(
            value / time_dimension for value in ordered_state_dimensions
        )
    seed_sequence = np.random.SeedSequence(seed)
    train_seed, validation_seed, test_seed = seed_sequence.spawn(3)
    train_states, train_derivatives, _ = _generate_split(
        system, rng=np.random.default_rng(train_seed),
        trajectory_count=training_trajectories, dt=dt, steps=steps,
    )
    validation_states, validation_derivatives, validation_trajectories_data = _generate_split(
        system, rng=np.random.default_rng(validation_seed),
        trajectory_count=validation_trajectories, dt=dt, steps=steps,
    )
    _, _, test_trajectories_data = _generate_split(
        system, rng=np.random.default_rng(test_seed),
        trajectory_count=test_trajectories, dt=dt, steps=steps,
    )
    validation_initial = tuple(trajectory[0].copy() for trajectory in validation_trajectories_data)
    test_initial = tuple(trajectory[0].copy() for trajectory in test_trajectories_data)

    if priority_features_by_equation is not None and (
        not isinstance(priority_features_by_equation, tuple)
        or len(priority_features_by_equation) != len(system.state_names)
        or any(not isinstance(items, tuple) for items in priority_features_by_equation)
    ):
        raise ValueError("priority_features_by_equation must contain one feature tuple per state")
    priority_features = (
        priority_features_by_equation
        if priority_features_by_equation is not None
        else tuple(() for _ in system.state_names)
    )

    fits: list[ExpressionBasisFit] = []
    for output_index in range(len(system.state_names)):
        fits.append(discover_expression_basis(
            train_states,
            train_derivatives[:, output_index],
            validation_states,
            validation_derivatives[:, output_index],
            max_terms=max_terms_per_equation,
            max_depth=3,
            max_nodes=4,
            max_candidates=max_candidates,
            state_dimensions=ordered_state_dimensions,
            target_dimension=(
                derivative_dimensions[output_index]
                if derivative_dimensions is not None else None
            ),
            priority_features=priority_features[output_index],
        ))

    coefficient_intervals = []
    selection_frequencies = []
    trajectory_length = steps + 1
    expected_training_rows = training_trajectories * trajectory_length
    if train_states.shape[0] != expected_training_rows:
        raise RuntimeError("training trajectory boundaries do not match generated state rows")
    trajectory_row_indices = tuple(
        np.arange(index * trajectory_length, (index + 1) * trajectory_length)
        for index in range(training_trajectories)
    )
    for output_index, fit in enumerate(fits):
        selected_names = tuple(feature.canonical() for feature in fit.features)
        bootstrap_coefficients: dict[str, list[float]] = {
            name: [] for name in selected_names
        }
        selection_counts: dict[str, int] = {}
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, 6007, output_index])
        )
        for _ in range(bootstrap_repetitions):
            sampled_trajectories = rng.integers(
                0, training_trajectories, size=training_trajectories
            )
            row_indices = np.concatenate([
                trajectory_row_indices[int(index)] for index in sampled_trajectories
            ])
            bootstrap_fit = discover_expression_basis(
                train_states[row_indices],
                train_derivatives[row_indices, output_index],
                validation_states,
                validation_derivatives[:, output_index],
                max_terms=max_terms_per_equation,
                max_depth=3,
                max_nodes=4,
                max_candidates=max_candidates,
                state_dimensions=ordered_state_dimensions,
                target_dimension=(
                    derivative_dimensions[output_index]
                    if derivative_dimensions is not None else None
                ),
                priority_features=priority_features[output_index],
            )
            replicate = {
                feature.canonical(): coefficient
                for feature, coefficient in zip(
                    bootstrap_fit.features, bootstrap_fit.coefficients, strict=True
                )
            }
            for name, coefficient in replicate.items():
                selection_counts[name] = selection_counts.get(name, 0) + 1
                if name in bootstrap_coefficients:
                    bootstrap_coefficients[name].append(float(coefficient))
        intervals = []
        for name, base_coefficient in zip(
            selected_names, fit.coefficients, strict=True
        ):
            observed = bootstrap_coefficients[name]
            # Missing conditional samples are represented explicitly,
            # never replaced with a degenerate point-estimate interval.
            intervals.append(_conditional_bootstrap_interval(observed))
        frequencies = [
            (name, count / bootstrap_repetitions)
            for name, count in selection_counts.items()
        ]
        coefficient_intervals.append(tuple(intervals))
        selection_frequencies.append(tuple(sorted(frequencies)))

    def discovered_rhs(state: NDArray[np.float64]) -> NDArray[np.float64]:
        row = state.reshape(1, -1)
        values = []
        for fit in fits:
            values.append(sum(
                coefficient * float(evaluate_expression(feature, row)[0])
                for feature, coefficient in zip(fit.features, fit.coefficients, strict=True)
            ))
        return np.asarray(values, dtype=float)

    validation_rollout_rmse = _rollout_rmse(
        discovered_rhs, system, validation_initial, dt=dt, steps=steps
    )
    test_rollout_rmse = _rollout_rmse(
        discovered_rhs, system, test_initial, dt=dt, steps=steps
    )
    equations = tuple(
        f"d({state_name})/dt = " + " + ".join(
            f"{coefficient:.8g}*{feature.canonical()}"
            for feature, coefficient in zip(fit.features, fit.coefficients, strict=True)
        )
        for state_name, fit in zip(system.state_names, fits, strict=True)
    )
    return AutonomousTreeDiscoveryReport(
        environment=system.name,
        seed=seed,
        state_names=system.state_names,
        environment_parameters=dict(system.parameters),
        equations=equations,
        selected_terms=tuple(
            tuple(feature.canonical() for feature in fit.features) for fit in fits
        ),
        training_derivative_rmse=tuple(fit.training_rmse for fit in fits),
        validation_derivative_rmse=tuple(fit.validation_rmse for fit in fits),
        validation_rollout_rmse=validation_rollout_rmse,
        final_test_rollout_rmse=test_rollout_rmse,
        candidate_features_per_equation=tuple(fit.candidate_count for fit in fits),
        selected_features=tuple(tuple(fit.features) for fit in fits),
        selected_coefficients=tuple(tuple(float(value) for value in fit.coefficients) for fit in fits),
        coefficient_intervals=tuple(coefficient_intervals),
        selection_frequencies=tuple(selection_frequencies),
        uncertainty_method=(
            f"{bootstrap_repetitions}-replicate trajectory-cluster bootstrap with feature reselection; "
            "coefficient intervals are conditional on each reported term being selected; "
            "selection frequencies quantify structure instability; shared validation data, "
            "systematic error, and model misspecification remain unaccounted for"
        ),
        feature_dimensions=(
            tuple(
                tuple(
                    tuple(str(exponent) for exponent in dimension.exponents)
                    for dimension in fit.feature_dimensions
                )
                for fit in fits
            ) if ordered_state_dimensions is not None else None
        ),
        coefficient_dimensions=(
            tuple(
                tuple(
                    tuple(str(exponent) for exponent in dimension.exponents)
                    for dimension in fit.coefficient_dimensions
                )
                for fit in fits
            ) if derivative_dimensions is not None else None
        ),
        si_constraints_applied=ordered_state_dimensions is not None,
        integration_step=dt,
        integration_steps=steps,
        selection_rule=(
            "greedy residual-correlation basis growth on training data; "
            "choose each equation size by validation derivative RMSE; "
            "evaluate assembled dynamics on validation rollouts and untouched test rollouts"
        ),
        limitations=(
            "The expression grammar is finite, shallow, and allowlisted; it is not unrestricted symbolic program synthesis.",
            "The virtual environment supplies the reference dynamics; success is simulator recovery, not discovery of a natural law.",
            *(() if ordered_state_dimensions is not None else ("SI dimensions were not supplied; nonlinear dimensional constraints were not applied.",)),
            "Greedy basis selection can miss interactions and is not guaranteed to find a global optimum.",
        ),
    )


@dataclass(frozen=True)
class FailureCounterexample:
    """A reproducible initial condition where a discovered model performs poorly."""

    initial_state: tuple[float, ...]
    trajectory_rmse: float
    worst_time_index: int
    worst_time: float
    max_state_error: float
    worst_state_name: str


@dataclass(frozen=True)
class ModelFailureAnalysisReport:
    """Error localization and deterministic counterexamples for one model."""

    source_environment: str
    target_environment: str
    source_seed: int
    target_seed: int
    probe_trajectories: int
    successful_rollouts: int
    failed_rollouts: int
    aggregate_rollout_rmse: float
    worst_trajectory_rmse: float
    failure_classification: str
    per_state_rmse: tuple[tuple[str, float], ...]
    counterexamples: tuple[FailureCounterexample, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_model_failures(
    source_report: AutonomousTreeDiscoveryReport,
    target_environment: str = "evolved_generated",
    *,
    target_seed: int,
    probe_trajectories: int = 24,
    counterexamples: int = 5,
    target_system: VirtualSystem | None = None,
) -> ModelFailureAnalysisReport:
    """Stress-test a discovered equation on seeded trajectories and find failures.

    The source equations and coefficients are frozen. A seeded pool of target
    initial conditions is generated, every rollout is compared step-by-step
    with the virtual system, and the worst cases are returned as reproducible
    counterexamples. No target refitting or hidden-oracle data enters training.
    """
    if not isinstance(target_seed, int) or isinstance(target_seed, bool):
        raise ValueError("target_seed must be an integer")
    if (
        not isinstance(probe_trajectories, int) or isinstance(probe_trajectories, bool)
        or not 2 <= probe_trajectories <= 128
    ):
        raise ValueError("probe_trajectories must be from 2 through 128")
    if (
        not isinstance(counterexamples, int) or isinstance(counterexamples, bool)
        or not 1 <= counterexamples <= min(16, probe_trajectories)
    ):
        raise ValueError("counterexamples must be from 1 through min(16, probe_trajectories)")
    target = target_system or _system(target_environment, seed=target_seed)
    if not isinstance(target, VirtualSystem):
        raise TypeError("target_system must be a VirtualSystem")
    if target.state_names != source_report.state_names:
        raise ValueError("source and target environments must have identical state schemas")
    if (
        len(source_report.selected_features) != len(target.state_names)
        or len(source_report.selected_coefficients) != len(target.state_names)
    ):
        raise ValueError("source report does not contain a complete symbolic vector field")

    def model_rhs(state: NDArray[np.float64]) -> NDArray[np.float64]:
        row = state.reshape(1, -1)
        values = []
        for features, coefficients in zip(
            source_report.selected_features,
            source_report.selected_coefficients,
            strict=True,
        ):
            if len(features) != len(coefficients):
                raise ValueError("source equation feature/coefficient lengths differ")
            values.append(sum(
                coefficient * float(evaluate_expression(feature, row)[0])
                for feature, coefficient in zip(features, coefficients, strict=True)
            ))
        return np.asarray(values, dtype=float)

    def trace(
        rhs: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        initial: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], int | None]:
        states = np.empty((source_report.integration_steps + 1, initial.size), dtype=float)
        states[0] = initial
        for step_index in range(source_report.integration_steps):
            current = states[step_index]
            try:
                k1 = rhs(current)
                k2 = rhs(current + 0.5 * source_report.integration_step * k1)
                k3 = rhs(current + 0.5 * source_report.integration_step * k2)
                k4 = rhs(current + source_report.integration_step * k3)
                next_state = current + (source_report.integration_step / 6.0) * (
                    k1 + 2 * k2 + 2 * k3 + k4
                )
                if (
                    next_state.shape != initial.shape
                    or not np.isfinite(next_state).all()
                    or np.max(np.abs(next_state)) > 1e8
                ):
                    return states[: step_index + 1], step_index + 1
                states[step_index + 1] = next_state
            except (FloatingPointError, ValueError, OverflowError):
                return states[: step_index + 1], step_index + 1
        return states, None

    rng = np.random.default_rng(np.random.SeedSequence([target_seed, 88421]))
    records: list[tuple[float, FailureCounterexample, NDArray[np.float64]]] = []
    failed_rollouts = 0
    for _ in range(probe_trajectories):
        initial = target.initial_condition(rng)
        reference, reference_failure = trace(target.rhs, initial)
        predicted, prediction_failure = trace(model_rhs, initial)
        if reference_failure is not None:
            raise RuntimeError("reference virtual environment diverged during failure analysis")
        if prediction_failure is not None:
            failed_rollouts += 1
            error = float("inf")
            worst_index = prediction_failure
            max_error = float("inf")
            worst_state = target.state_names[0]
        else:
            difference = predicted - reference
            squared = np.square(difference)
            error = float(np.sqrt(np.mean(squared)))
            per_step = np.sqrt(np.mean(squared, axis=1))
            worst_index = int(np.argmax(per_step))
            max_error = float(np.max(np.abs(difference[worst_index])))
            worst_state = target.state_names[int(np.argmax(np.abs(difference[worst_index])))]
        record = FailureCounterexample(
            initial_state=tuple(float(value) for value in initial),
            trajectory_rmse=error,
            worst_time_index=worst_index,
            worst_time=worst_index * source_report.integration_step,
            max_state_error=max_error,
            worst_state_name=worst_state,
        )
        records.append((error, record, initial.copy()))

    ordered = sorted(records, key=lambda item: item[0], reverse=True)
    selected = tuple(item[1] for item in ordered[:counterexamples])
    successful = probe_trajectories - failed_rollouts
    if failed_rollouts:
        classification = "numerical_or_expression_divergence"
        aggregate = float("inf")
        per_state = tuple((name, float("inf")) for name in target.state_names)
    else:
        all_differences = []
        for _, _, initial in records:
            reference, _ = trace(target.rhs, initial)
            predicted, _ = trace(model_rhs, initial)
            all_differences.append(predicted - reference)
        matrix = np.concatenate(all_differences, axis=0)
        aggregate = float(np.sqrt(np.mean(np.square(matrix))))
        per_state = tuple(
            (name, float(np.sqrt(np.mean(np.square(matrix[:, index])))))
            for index, name in enumerate(target.state_names)
        )
        worst = ordered[0][0]
        if worst <= 1e-6:
            classification = "no_material_failure_detected_in_probe"
        elif worst > max(aggregate * 2.0, 1e-3):
            classification = "localized_high_error_region"
        else:
            classification = "distributed_prediction_drift"

    return ModelFailureAnalysisReport(
        source_environment=source_report.environment,
        target_environment=target.name,
        source_seed=source_report.seed,
        target_seed=target_seed,
        probe_trajectories=probe_trajectories,
        successful_rollouts=successful,
        failed_rollouts=failed_rollouts,
        aggregate_rollout_rmse=aggregate,
        worst_trajectory_rmse=float(ordered[0][0]),
        failure_classification=classification,
        per_state_rmse=per_state,
        counterexamples=selected,
        limitations=(
            "Counterexamples are sampled from the target virtual generator's initial-condition distribution.",
            "Failure labels are diagnostic heuristics, not causal explanations of model error.",
            "The target simulator is synthetic; these results do not establish real-world failure modes.",
            "The source model is evaluated without refitting; counterexamples are not used to alter it in this analysis stage.",
        ),
    )


@dataclass(frozen=True)
class DesignedEnvironmentTrial:
    """One reproducible, automatically parameterized virtual environment."""

    environment_name: str
    environment_seed: int
    initial_state_scale: float
    dynamics_scale: float
    aggregate_rollout_rmse: float
    worst_trajectory_rmse: float
    failure_classification: str
    per_state_rmse: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class EnvironmentDesignReport:
    """Evaluation of a frozen model across an automatically designed suite."""

    design_seed: int
    base_environment: str
    trials: tuple[DesignedEnvironmentTrial, ...]
    mean_environment_rmse: float
    worst_environment_rmse: float
    worst_environment_name: str
    design_policy: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_model_across_designed_environments(
    source_report: AutonomousTreeDiscoveryReport,
    *,
    design_seed: int,
    base_environment: str = "evolved_generated",
    environment_count: int = 6,
    probe_trajectories: int = 8,
    initial_state_scale_range: tuple[float, float] = (0.6, 1.4),
    dynamics_scale_range: tuple[float, float] = (0.75, 1.25),
) -> EnvironmentDesignReport:
    """Design a seeded suite of perturbed virtual worlds and stress-test a frozen model.

    The design engine samples bounded initial-condition and global dynamics
    scales, instantiates a fresh allowlisted two-state generated system for
    each scenario, and evaluates the unchanged source equations in each world.
    The simulator is used only as the virtual reference oracle; no refitting
    occurs and no scenario score changes the source model.
    """
    if not isinstance(design_seed, int) or isinstance(design_seed, bool):
        raise ValueError("design_seed must be an integer")
    if base_environment != "evolved_generated":
        raise ValueError("designed environment suite currently supports evolved_generated only")
    if (
        not isinstance(environment_count, int) or isinstance(environment_count, bool)
        or not 2 <= environment_count <= 16
    ):
        raise ValueError("environment_count must be from 2 through 16")
    if (
        not isinstance(probe_trajectories, int) or isinstance(probe_trajectories, bool)
        or not 2 <= probe_trajectories <= 128
    ):
        raise ValueError("probe_trajectories must be from 2 through 128")

    def validate_range(name: str, values: tuple[float, float]) -> tuple[float, float]:
        if (
            not isinstance(values, tuple) or len(values) != 2
            or any(
                not isinstance(value, (int, float)) or isinstance(value, bool)
                or not np.isfinite(value)
                for value in values
            )
            or values[0] <= 0 or values[1] < values[0]
            or values[1] / values[0] > 10
        ):
            raise ValueError(f"{name} must be a positive increasing pair with ratio <= 10")
        return float(values[0]), float(values[1])

    initial_low, initial_high = validate_range(
        "initial_state_scale_range", initial_state_scale_range
    )
    dynamics_low, dynamics_high = validate_range(
        "dynamics_scale_range", dynamics_scale_range
    )
    if source_report.state_names != ("x", "y"):
        raise ValueError("source model must have the two-state (x, y) schema")

    rng = np.random.default_rng(np.random.SeedSequence([design_seed, 99173]))
    trials: list[DesignedEnvironmentTrial] = []
    for index in range(environment_count):
        environment_seed = int(
            np.random.SeedSequence([design_seed, index, 44017]).generate_state(1)[0]
        )
        initial_scale = float(rng.uniform(initial_low, initial_high))
        dynamics_scale = float(rng.uniform(dynamics_low, dynamics_high))
        base = _generate_virtual_system(environment_seed)
        system = VirtualSystem(
            name=f"designed_evolved_generated_{environment_seed}",
            state_names=base.state_names,
            parameters={
                **base.parameters,
                "design_seed": float(design_seed),
                "initial_state_scale": initial_scale,
                "dynamics_scale": dynamics_scale,
            },
            rhs=lambda state, rhs=base.rhs, scale=dynamics_scale: scale * rhs(state),
            initial_condition=lambda generator, initial=base.initial_condition, scale=initial_scale: (
                scale * initial(generator)
            ),
        )
        failure = analyze_model_failures(
            source_report,
            system.name,
            target_seed=environment_seed,
            probe_trajectories=probe_trajectories,
            counterexamples=min(5, probe_trajectories),
            target_system=system,
        )
        trials.append(DesignedEnvironmentTrial(
            environment_name=system.name,
            environment_seed=environment_seed,
            initial_state_scale=initial_scale,
            dynamics_scale=dynamics_scale,
            aggregate_rollout_rmse=failure.aggregate_rollout_rmse,
            worst_trajectory_rmse=failure.worst_trajectory_rmse,
            failure_classification=failure.failure_classification,
            per_state_rmse=failure.per_state_rmse,
        ))

    ordered = sorted(trials, key=lambda item: item.aggregate_rollout_rmse, reverse=True)
    scores = np.asarray([item.aggregate_rollout_rmse for item in trials], dtype=float)
    return EnvironmentDesignReport(
        design_seed=design_seed,
        base_environment=base_environment,
        trials=tuple(trials),
        mean_environment_rmse=float(np.mean(scores)),
        worst_environment_rmse=float(ordered[0].aggregate_rollout_rmse),
        worst_environment_name=ordered[0].environment_name,
        design_policy=(
            "Each environment receives an independent generated-system seed and "
            "bounded initial-state/dynamics scales. The frozen source model is "
            "evaluated on all scenarios; no score is used for refitting or selection."
        ),
        limitations=(
            "Environment design currently varies only two bounded controls around the allowlisted two-state generator.",
            "The virtual simulator is the reference oracle; these tests do not establish real-world robustness.",
            "The sampled suite is a finite stress test, not exhaustive coverage of the environment space.",
            "Dynamics scaling changes the global time scale and is not a physically calibrated parameter intervention.",
        ),
    )


@dataclass(frozen=True)
class AdversarialEnvironmentSearchReport:
    """A bounded search for virtual environments that expose model weakness."""

    search_seed: int
    rounds_completed: int
    candidate_budget: int
    objective: str
    trials: tuple[DesignedEnvironmentTrial, ...]
    round_best_environment_names: tuple[str, ...]
    worst_environment: DesignedEnvironmentTrial
    independent_audit: DesignedEnvironmentTrial
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def search_adversarial_environments(
    source_report: AutonomousTreeDiscoveryReport,
    *,
    search_seed: int,
    candidates_per_round: int = 4,
    rounds: int = 3,
    probe_trajectories: int = 8,
    initial_state_scale_bounds: tuple[float, float] = (0.5, 1.8),
    dynamics_scale_bounds: tuple[float, float] = (0.6, 1.6),
) -> AdversarialEnvironmentSearchReport:
    """Search bounded virtual parameter space for scenarios maximizing model error.

    The first round explores broadly. Later rounds perturb the strongest
    counterexample's initial-state and dynamics scales, retaining bounded
    candidates and deterministic seeds. The selected adversarial scenario is
    then reconstructed with an independent generator seed for a separate
    confirmation audit; audit results do not alter the search winner.
    """
    if not isinstance(search_seed, int) or isinstance(search_seed, bool):
        raise ValueError("search_seed must be an integer")
    if source_report.state_names != ("x", "y"):
        raise ValueError("source model must have the two-state (x, y) schema")
    if (
        not isinstance(candidates_per_round, int) or isinstance(candidates_per_round, bool)
        or not 2 <= candidates_per_round <= 8
    ):
        raise ValueError("candidates_per_round must be from 2 through 8")
    if not isinstance(rounds, int) or isinstance(rounds, bool) or not 1 <= rounds <= 5:
        raise ValueError("rounds must be from 1 through 5")
    if (
        not isinstance(probe_trajectories, int) or isinstance(probe_trajectories, bool)
        or not 2 <= probe_trajectories <= 64
    ):
        raise ValueError("probe_trajectories must be from 2 through 64")

    def bounds(name: str, pair: tuple[float, float]) -> tuple[float, float]:
        if (
            not isinstance(pair, tuple) or len(pair) != 2
            or any(
                not isinstance(value, (int, float)) or isinstance(value, bool)
                or not np.isfinite(value)
                for value in pair
            )
            or pair[0] <= 0 or pair[1] <= pair[0] or pair[1] / pair[0] > 10
        ):
            raise ValueError(f"{name} must be a positive increasing pair with ratio <= 10")
        return float(pair[0]), float(pair[1])

    initial_bounds = bounds("initial_state_scale_bounds", initial_state_scale_bounds)
    dynamics_bounds = bounds("dynamics_scale_bounds", dynamics_scale_bounds)
    rng = np.random.default_rng(np.random.SeedSequence([search_seed, 77129]))
    trials: list[DesignedEnvironmentTrial] = []
    round_winners: list[str] = []
    incumbent: DesignedEnvironmentTrial | None = None

    def evaluate(index: int, round_index: int, initial_scale: float, dynamics_scale: float) -> DesignedEnvironmentTrial:
        environment_seed = int(
            np.random.SeedSequence([search_seed, round_index, index, 66013]).generate_state(1)[0]
        )
        base = _generate_virtual_system(environment_seed)
        system = VirtualSystem(
            name=f"adversarial_evolved_generated_{environment_seed}",
            state_names=base.state_names,
            parameters={
                **base.parameters,
                "search_seed": float(search_seed),
                "search_round": float(round_index),
                "initial_state_scale": initial_scale,
                "dynamics_scale": dynamics_scale,
            },
            rhs=lambda state, rhs=base.rhs, scale=dynamics_scale: scale * rhs(state),
            initial_condition=lambda generator, initial=base.initial_condition, scale=initial_scale: (
                scale * initial(generator)
            ),
        )
        failure = analyze_model_failures(
            source_report,
            system.name,
            target_seed=environment_seed,
            probe_trajectories=probe_trajectories,
            counterexamples=min(5, probe_trajectories),
            target_system=system,
        )
        return DesignedEnvironmentTrial(
            environment_name=system.name,
            environment_seed=environment_seed,
            initial_state_scale=initial_scale,
            dynamics_scale=dynamics_scale,
            aggregate_rollout_rmse=failure.aggregate_rollout_rmse,
            worst_trajectory_rmse=failure.worst_trajectory_rmse,
            failure_classification=failure.failure_classification,
            per_state_rmse=failure.per_state_rmse,
        )

    total = candidates_per_round * rounds
    for round_index in range(rounds):
        for candidate_index in range(candidates_per_round):
            if incumbent is None or round_index == 0:
                initial_scale = float(rng.uniform(*initial_bounds))
                dynamics_scale = float(rng.uniform(*dynamics_bounds))
            else:
                # Anneal perturbation radius while concentrating around the
                # current worst observed scenario.
                radius = 0.30 / (round_index ** 0.5)
                initial_scale = float(np.clip(
                    rng.normal(incumbent.initial_state_scale, radius),
                    *initial_bounds,
                ))
                dynamics_scale = float(np.clip(
                    rng.normal(incumbent.dynamics_scale, radius),
                    *dynamics_bounds,
                ))
            trial = evaluate(candidate_index, round_index, initial_scale, dynamics_scale)
            trials.append(trial)
            if incumbent is None or trial.worst_trajectory_rmse > incumbent.worst_trajectory_rmse:
                incumbent = trial
        round_trials = trials[round_index * candidates_per_round:(round_index + 1) * candidates_per_round]
        round_winners.append(max(
            round_trials, key=lambda item: item.worst_trajectory_rmse
        ).environment_name)

    assert incumbent is not None
    audit_seed = int(
        np.random.SeedSequence([search_seed, 99991]).generate_state(1)[0]
    )
    audit_base = _generate_virtual_system(audit_seed)
    audit_system = VirtualSystem(
        name=f"adversarial_audit_{audit_seed}",
        state_names=audit_base.state_names,
        parameters={
            **audit_base.parameters,
            "search_seed": float(search_seed),
            "initial_state_scale": incumbent.initial_state_scale,
            "dynamics_scale": incumbent.dynamics_scale,
            "independent_audit": "true",
        },
        rhs=lambda state, rhs=audit_base.rhs, scale=incumbent.dynamics_scale: scale * rhs(state),
        initial_condition=lambda generator, initial=audit_base.initial_condition, scale=incumbent.initial_state_scale: (
            scale * initial(generator)
        ),
    )
    audit_failure = analyze_model_failures(
        source_report,
        audit_system.name,
        target_seed=audit_seed,
        probe_trajectories=probe_trajectories,
        counterexamples=min(5, probe_trajectories),
        target_system=audit_system,
    )
    audit = DesignedEnvironmentTrial(
        environment_name=audit_system.name,
        environment_seed=audit_seed,
        initial_state_scale=incumbent.initial_state_scale,
        dynamics_scale=incumbent.dynamics_scale,
        aggregate_rollout_rmse=audit_failure.aggregate_rollout_rmse,
        worst_trajectory_rmse=audit_failure.worst_trajectory_rmse,
        failure_classification=audit_failure.failure_classification,
        per_state_rmse=audit_failure.per_state_rmse,
    )
    return AdversarialEnvironmentSearchReport(
        search_seed=search_seed,
        rounds_completed=rounds,
        candidate_budget=total,
        objective="maximize worst_trajectory_rmse on generated virtual probe trajectories",
        trials=tuple(trials),
        round_best_environment_names=tuple(round_winners),
        worst_environment=incumbent,
        independent_audit=audit,
        limitations=(
            "Search varies only initial-state scale and global dynamics scale around one allowlisted two-state generator.",
            "The search objective uses the simulator oracle and may overfit this finite synthetic generator family.",
            "The independent audit changes the generated equation seed but reuses the selected scales; it is a confirmation, not a fully independent physical experiment.",
            "A high-error scenario is a counterexample to this model within this virtual family, not proof that the model is universally invalid.",
        ),
    )


@dataclass(frozen=True)
class FailureDrivenEvolutionReport:
    """A failure-guided child model with validation selection and a separate audit."""

    parent_model_id: str
    child_model_id: str
    target_environment: str
    target_seed: int
    failure_analysis: ModelFailureAnalysisReport
    targeted_state: str
    mutation_reason: str
    proposed_features: tuple[str, ...]
    baseline_audit_rmse: float
    evolved_audit_rmse: float
    audit_improved: bool
    child_discovery: AutonomousTreeDiscoveryReport
    selection_policy: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["child_discovery"] = self.child_discovery.to_dict()
        return result


def run_failure_driven_evolution(
    source_report: AutonomousTreeDiscoveryReport,
    target_environment: str = "evolved_generated",
    *,
    target_seed: int,
    probe_trajectories: int = 24,
    counterexamples: int = 5,
    max_terms_per_equation: int = 4,
    max_candidates: int = 96,
    training_trajectories: int = 10,
    validation_trajectories: int = 4,
    test_trajectories: int = 4,
    bootstrap_repetitions: int = 50,
) -> FailureDrivenEvolutionReport:
    """Generate targeted symbolic mutations from failures, then validate a child.

    Failure probes nominate the state equation and mutation targets. Mutated
    features are injected into the bounded allowlisted grammar. The child is
    refit on fresh training trajectories, selected on fresh validation data,
    and scored on its own untouched test split. A further independently seeded
    audit compares frozen parent and child models on identical trajectories.
    """
    if not isinstance(target_seed, int) or isinstance(target_seed, bool):
        raise ValueError("target_seed must be an integer")
    if (
        not isinstance(max_terms_per_equation, int) or isinstance(max_terms_per_equation, bool)
        or not 1 <= max_terms_per_equation <= 8
    ):
        raise ValueError("max_terms_per_equation must be from 1 through 8")
    if (
        not isinstance(max_candidates, int) or isinstance(max_candidates, bool)
        or not 2 <= max_candidates <= 256
    ):
        raise ValueError("max_candidates must be from 2 through 256 for failure-guided evolution")

    failure = analyze_model_failures(
        source_report,
        target_environment,
        target_seed=target_seed,
        probe_trajectories=probe_trajectories,
        counterexamples=counterexamples,
    )
    target = _system(target_environment, seed=target_seed)
    state_error = dict(failure.per_state_rmse)
    if failure.failed_rollouts:
        targeted_state = failure.counterexamples[0].worst_state_name
    else:
        targeted_state = max(
            target.state_names,
            key=lambda name: (state_error.get(name, 0.0), name),
        )
    output_index = target.state_names.index(targeted_state)

    import random
    from aurora.discovery.expression_evolution import mutate_expression_tree

    rng = random.Random(target_seed ^ 0x5F3759DF)
    parent_features = source_report.selected_features[output_index]
    proposals: dict[str, Expression] = {}
    mutation_labels: list[str] = []
    for feature_index, feature in enumerate(parent_features):
        for attempt in range(4):
            mutated = mutate_expression_tree(
                feature,
                len(target.state_names),
                rng,
                max_depth=3,
                max_nodes=4,
            )
            if mutated != feature:
                proposals.setdefault(mutated.canonical(), mutated)
                mutation_labels.append(
                    f"{targeted_state}:{feature.canonical()} -> {mutated.canonical()}"
                )
    if not proposals:
        # A deterministic interaction proposal is a fallback when local AST
        # mutation cannot change any selected feature within the depth budget.
        for left in range(len(target.state_names)):
            for right in range(left, len(target.state_names)):
                product = Expression(
                    "multiply",
                    (Expression("variable", index=left), Expression("variable", index=right)),
                )
                proposals.setdefault(product.canonical(), product)
                mutation_labels.append(
                    f"{targeted_state}:fallback_interaction:{product.canonical()}"
                )
                if len(proposals) >= 4:
                    break
            if len(proposals) >= 4:
                break
    priority = tuple(
        proposals[key] for key in sorted(proposals)
    )[: max_candidates - 1]
    per_equation = tuple(
        priority if index == output_index else ()
        for index in range(len(target.state_names))
    )

    child = run_expression_tree_virtual_discovery(
        target_environment,
        seed=target_seed,
        duration=source_report.integration_step * source_report.integration_steps,
        dt=source_report.integration_step,
        training_trajectories=training_trajectories,
        validation_trajectories=validation_trajectories,
        test_trajectories=test_trajectories,
        max_terms_per_equation=max_terms_per_equation,
        max_candidates=max_candidates,
        bootstrap_repetitions=bootstrap_repetitions,
        priority_features_by_equation=per_equation,
    )

    # The final parent/child comparison uses an audit seed distinct from both
    # failure probes and child train/validation/test splits.
    audit_seed = target_seed + 1_000_003
    baseline_audit = analyze_model_failures(
        source_report,
        target_environment,
        target_seed=audit_seed,
        probe_trajectories=max(2, min(32, probe_trajectories)),
        counterexamples=1,
    )
    child_audit = analyze_model_failures(
        child,
        target_environment,
        target_seed=audit_seed,
        probe_trajectories=max(2, min(32, probe_trajectories)),
        counterexamples=1,
    )
    baseline_score = baseline_audit.aggregate_rollout_rmse
    child_score = child_audit.aggregate_rollout_rmse
    improved = bool(
        np.isfinite(child_score)
        and (
            not np.isfinite(baseline_score)
            or child_score < baseline_score - 1e-12
        )
    )
    return FailureDrivenEvolutionReport(
        parent_model_id=f"{source_report.environment}:seed-{source_report.seed}",
        child_model_id=f"{child.environment}:seed-{child.seed}:failure-guided",
        target_environment=child.environment,
        target_seed=target_seed,
        failure_analysis=failure,
        targeted_state=targeted_state,
        mutation_reason=(
            f"Prioritize the equation for {targeted_state}, the state with the "
            "largest observed failure error; inject bounded AST mutations of "
            "its parent features into the candidate grammar."
        ),
        proposed_features=tuple(item.canonical() for item in priority),
        baseline_audit_rmse=baseline_score,
        evolved_audit_rmse=child_score,
        audit_improved=improved,
        child_discovery=child,
        selection_policy=(
            "Child coefficients fit on fresh training trajectories; basis size is "
            "selected only by fresh validation rollout RMSE; child test split is "
            "untouched; parent-versus-child audit uses a separate shared seed and "
            "does not select or refit either model."
        ),
        limitations=(
            "Mutations are bounded allowlisted AST changes, not unrestricted equation invention.",
            "The virtual simulator provides oracle trajectories; success is synthetic recovery, not a natural law.",
            "The failure profile guides which equation receives priority but does not prove a causal mechanism.",
            "An audit improvement is conditional on this finite seeded probe distribution and does not guarantee generalization.",
            "If audit_improved is false, the child remains a recorded candidate and must not replace the parent automatically.",
        ),
    )


@dataclass(frozen=True)
class GeneratedExpressionEnsembleReport:
    """Replicated expression-tree recovery across independently generated ODEs."""

    base_seed: int
    reports: tuple[AutonomousTreeDiscoveryReport, ...]
    equation_structure_frequencies: tuple[tuple[tuple[str, int], ...], ...]
    median_test_rollout_rmse: float
    worst_test_rollout_rmse: float
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_generated_expression_ensemble(
    *,
    seed: int = 42,
    environments: int = 3,
    dt: float = 0.025,
    duration: float = 1.0,
    training_trajectories: int = 8,
    validation_trajectories: int = 3,
    test_trajectories: int = 3,
    max_terms_per_equation: int = 3,
    max_candidates: int = 48,
    bootstrap_repetitions: int = 50,
) -> GeneratedExpressionEnsembleReport:
    """Run independent structure discovery on multiple seeded generated ODEs.

    Every environment gets its own generator seed and independently sampled
    trajectories. Frequencies count exact canonical terms selected in each
    state equation; they measure recurrence in this finite ensemble, not
    scientific universality or truth.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not isinstance(environments, int) or isinstance(environments, bool) or not 2 <= environments <= 12:
        raise ValueError("environments must be from 2 through 12")
    reports = tuple(
        run_expression_tree_virtual_discovery(
            "evolved_generated",
            seed=seed + index,
            dt=dt,
            duration=duration,
            training_trajectories=training_trajectories,
            validation_trajectories=validation_trajectories,
            test_trajectories=test_trajectories,
            max_terms_per_equation=max_terms_per_equation,
            max_candidates=max_candidates,
            bootstrap_repetitions=bootstrap_repetitions,
        )
        for index in range(environments)
    )
    state_count = len(reports[0].state_names)
    if any(len(report.state_names) != state_count for report in reports):
        raise RuntimeError("generated ensemble contains incompatible state schemas")
    frequencies: list[tuple[tuple[str, int], ...]] = []
    for equation_index in range(state_count):
        counts: dict[str, int] = {}
        for report in reports:
            for term in set(report.selected_terms[equation_index]):
                counts[term] = counts.get(term, 0) + 1
        frequencies.append(tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))))
    scores = np.asarray([report.final_test_rollout_rmse for report in reports], dtype=float)
    if not np.isfinite(scores).all():
        raise FloatingPointError("generated ensemble produced a non-finite held-out score")
    return GeneratedExpressionEnsembleReport(
        base_seed=seed,
        reports=reports,
        equation_structure_frequencies=tuple(frequencies),
        median_test_rollout_rmse=float(np.median(scores)),
        worst_test_rollout_rmse=float(np.max(scores)),
        limitations=(
            "All environments are synthetic outputs of the same bounded two-state generator grammar.",
            "Structure frequencies measure recurrence within this finite seeded ensemble, not universal laws.",
            "Held-out test trajectories are synthetic and do not constitute independent laboratory validation.",
        ),
    )


@dataclass(frozen=True)
class ConstraintAuditReport:
    """Numerical symmetry and linear-invariant diagnostics for a frozen model."""

    environment: str
    seed: int
    probe_points: int
    central_inversion_equivariance_error: float
    central_inversion_equivariant: bool
    candidate_linear_invariant: tuple[float, ...] | None
    linear_invariant_relative_drift: float | None
    linear_invariant_detected: bool
    interpretation: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_discovered_model_constraints(
    report: AutonomousDiscoveryReport,
    *,
    seed: int = 731,
    probe_points: int = 128,
    symmetry_tolerance: float = 0.05,
    invariant_tolerance: float = 0.01,
) -> ConstraintAuditReport:
    """Audit a frozen discovered vector field for inversion symmetry and
    approximate linear conserved quantities on independent probe states.

    The audit does not refit coefficients. A linear invariant is a candidate
    c with c·f(x) approximately zero over the probe set. Both checks are
    numerical diagnostics, not proofs of a physical law.
    """
    if not isinstance(report, AutonomousDiscoveryReport):
        raise TypeError("report must be an AutonomousDiscoveryReport")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if (
        not isinstance(probe_points, int) or isinstance(probe_points, bool)
        or not 32 <= probe_points <= 2048
    ):
        raise ValueError("probe_points must be an integer from 32 through 2048")
    if (
        not np.isfinite(symmetry_tolerance) or not 0 < symmetry_tolerance <= 1
        or not np.isfinite(invariant_tolerance) or not 0 < invariant_tolerance <= 1
    ):
        raise ValueError("audit tolerances must be finite and in (0, 1]")
    if not report.selected_term_specs:
        raise ValueError("report does not contain selected term specifications")
    terms = tuple(FeatureTerm(kind, tuple(indices)) for kind, indices in report.selected_term_specs)
    coefficients = np.asarray(report.selected_coefficients, dtype=float)
    if coefficients.shape != (len(terms), len(report.state_names)) or not np.isfinite(coefficients).all():
        raise ValueError("report contains invalid selected coefficients")
    rhs = _make_rhs(coefficients, terms)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 9049]))
    states = rng.uniform(-0.8, 0.8, size=(probe_points, len(report.state_names)))
    forward = np.vstack([rhs(state) for state in states])
    reverse = np.vstack([rhs(-state) for state in states])
    denominator = max(float(np.sqrt(np.mean(forward**2))), 1e-12)
    symmetry_error = float(np.sqrt(np.mean((forward + reverse) ** 2)) / denominator)
    symmetry_ok = symmetry_error <= symmetry_tolerance

    _, _, right_vectors = np.linalg.svd(forward, full_matrices=False)
    if len(report.state_names) == 1:
        invariant_vector = np.asarray([1.0])
        invariant_residual = float(np.linalg.norm(forward @ invariant_vector) / max(np.linalg.norm(forward), 1e-12))
    else:
        invariant_vector = right_vectors[-1]
        pivot = int(np.argmax(np.abs(invariant_vector)))
        if invariant_vector[pivot] < 0:
            invariant_vector = -invariant_vector
        invariant_residual = float(
            np.linalg.norm(forward @ invariant_vector)
            / max(np.linalg.norm(forward), 1e-12)
        )
    # A one-dimensional state space has no nontrivial linear invariant unless
    # its vector field is identically zero; reject the trivial null solution.
    invariant_found = (
        invariant_residual <= invariant_tolerance
        and float(np.linalg.norm(forward)) > 1e-10
        and (len(report.state_names) > 1 or invariant_residual <= 1e-10)
    )
    interpretation = (
        "Central inversion test compares f(-x) with -f(x) on independent probe states; a small residual is numerical support, not proof of symmetry.",
        "Linear-invariant search estimates a direction c for which c·f(x) is near zero; it only searches linear conserved quantities and may miss nonlinear invariants.",
        "A failed invariant search does not prove that no conservation law exists; the candidate model and finite probe region may be inadequate.",
        "The audit uses a frozen fitted model and synthetic probe states; it is not a physical conservation-law measurement.",
    )
    return ConstraintAuditReport(
        environment=report.environment,
        seed=seed,
        probe_points=probe_points,
        central_inversion_equivariance_error=symmetry_error,
        central_inversion_equivariant=symmetry_ok,
        candidate_linear_invariant=(
            tuple(float(value) for value in invariant_vector)
            if invariant_found else None
        ),
        linear_invariant_relative_drift=invariant_residual,
        linear_invariant_detected=invariant_found,
        interpretation=interpretation,
    )


@dataclass(frozen=True)
class HamiltonianStructureAuditReport:
    """Finite-region diagnostics for canonical two-state Hamiltonian structure."""

    environment: str
    discovery_seed: int
    audit_seed: int
    discovery_points: int
    audit_points: int
    polynomial_degree: int
    candidate_hamiltonian_terms: tuple[tuple[int, int], ...]
    candidate_hamiltonian_coefficients: tuple[float, ...] | None
    discovery_relative_energy_drift: float
    audit_relative_energy_drift: float
    audit_max_relative_energy_drift: float
    mean_absolute_divergence: float
    divergence_free: bool
    energy_conserving: bool
    hamiltonian_structure_supported: bool
    interpretation: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_discovered_hamiltonian_structure(
    report: AutonomousDiscoveryReport,
    *,
    discovery_seed: int = 811,
    audit_seed: int = 812,
    discovery_points: int = 512,
    audit_points: int = 512,
    polynomial_degree: int = 4,
    divergence_tolerance: float = 0.05,
    energy_tolerance: float = 0.02,
) -> HamiltonianStructureAuditReport:
    """Search for a polynomial first integral and test 2D Hamiltonian diagnostics.

    A candidate H(q,p) is fitted only on discovery probes by minimizing
    grad(H)·f. Its energy drift and vector-field divergence are checked on
    independently seeded audit probes. This is a finite polynomial search,
    not unrestricted Hamiltonian or Noether-law discovery.
    """
    if not isinstance(report, AutonomousDiscoveryReport):
        raise TypeError("report must be an AutonomousDiscoveryReport")
    if any(not isinstance(value, int) or isinstance(value, bool)
           for value in (discovery_seed, audit_seed)):
        raise ValueError("discovery_seed and audit_seed must be integers")
    if discovery_seed == audit_seed:
        raise ValueError("discovery_seed and audit_seed must differ")
    for name, value in (("discovery_points", discovery_points), ("audit_points", audit_points)):
        if not isinstance(value, int) or isinstance(value, bool) or not 64 <= value <= 4096:
            raise ValueError(f"{name} must be an integer from 64 through 4096")
    if not isinstance(polynomial_degree, int) or isinstance(polynomial_degree, bool) or not 2 <= polynomial_degree <= 6:
        raise ValueError("polynomial_degree must be an integer from 2 through 6")
    if (not np.isfinite(divergence_tolerance) or not 0 < divergence_tolerance <= 1
            or not np.isfinite(energy_tolerance) or not 0 < energy_tolerance <= 1):
        raise ValueError("audit tolerances must be finite and in (0, 1]")
    if len(report.state_names) != 2:
        raise ValueError("Hamiltonian structure audit currently requires exactly two states")
    terms = tuple(FeatureTerm(kind, tuple(indices)) for kind, indices in report.selected_term_specs)
    coefficients = np.asarray(report.selected_coefficients, dtype=float)
    if not terms or coefficients.shape != (len(terms), 2) or not np.isfinite(coefficients).all():
        raise ValueError("report contains invalid selected model coefficients")
    rhs = _make_rhs(coefficients, terms)

    exponents = tuple(
        (i, total - i)
        for total in range(1, polynomial_degree + 1)
        for i in range(total, -1, -1)
    )
    def gradients(states: NDArray[np.float64]) -> NDArray[np.float64]:
        result = np.zeros((len(states), len(exponents), 2), dtype=float)
        for column, (a, b) in enumerate(exponents):
            if a:
                result[:, column, 0] = a * states[:, 0] ** (a - 1) * states[:, 1] ** b
            if b:
                result[:, column, 1] = b * states[:, 0] ** a * states[:, 1] ** (b - 1)
        return result

    discovery_rng = np.random.default_rng(np.random.SeedSequence([discovery_seed, 191]))
    audit_rng = np.random.default_rng(np.random.SeedSequence([audit_seed, 193]))
    discovery_states = discovery_rng.uniform(-1.0, 1.0, size=(discovery_points, 2))
    audit_states = audit_rng.uniform(-1.0, 1.0, size=(audit_points, 2))
    discovery_flow = np.vstack([rhs(state) for state in discovery_states])
    audit_flow = np.vstack([rhs(state) for state in audit_states])
    discovery_design = np.einsum("nkd,nd->nk", gradients(discovery_states), discovery_flow)
    _, _, right_vectors = np.linalg.svd(discovery_design, full_matrices=False)
    h_coefficients = right_vectors[-1].copy()
    pivot = int(np.argmax(np.abs(h_coefficients)))
    if h_coefficients[pivot] < 0:
        h_coefficients *= -1

    def energy(states: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.column_stack([
            states[:, 0] ** a * states[:, 1] ** b for a, b in exponents
        ]) @ h_coefficients

    def relative_drift(states: NDArray[np.float64], flow: NDArray[np.float64]) -> float:
        directional = np.einsum("nkd,k->nd", gradients(states), h_coefficients)
        rates = np.sum(directional * flow, axis=1)
        energy_values = energy(states)
        scale = max(float(np.std(energy_values)), 1e-12)
        return float(np.sqrt(np.mean(rates**2)) / scale)

    audit_energy = energy(audit_states)
    audit_scale = max(float(np.std(audit_energy)), 1e-12)
    audit_drift = relative_drift(audit_states, audit_flow)
    discovery_drift = relative_drift(discovery_states, discovery_flow)
    epsilon = 1e-5
    q_plus = audit_states.copy(); q_plus[:, 0] += epsilon
    q_minus = audit_states.copy(); q_minus[:, 0] -= epsilon
    p_plus = audit_states.copy(); p_plus[:, 1] += epsilon
    p_minus = audit_states.copy(); p_minus[:, 1] -= epsilon
    divergence = (
        (np.asarray([rhs(x)[0] for x in q_plus]) - np.asarray([rhs(x)[0] for x in q_minus])) / (2 * epsilon)
        + (np.asarray([rhs(x)[1] for x in p_plus]) - np.asarray([rhs(x)[1] for x in p_minus])) / (2 * epsilon)
    )
    mean_divergence = float(np.mean(np.abs(divergence)))
    divergence_ok = mean_divergence <= divergence_tolerance
    energy_ok = audit_drift <= energy_tolerance and audit_scale > 1e-10
    supported = divergence_ok and energy_ok
    return HamiltonianStructureAuditReport(
        environment=report.environment,
        discovery_seed=discovery_seed,
        audit_seed=audit_seed,
        discovery_points=discovery_points,
        audit_points=audit_points,
        polynomial_degree=polynomial_degree,
        candidate_hamiltonian_terms=exponents,
        candidate_hamiltonian_coefficients=tuple(float(v) for v in h_coefficients),
        discovery_relative_energy_drift=discovery_drift,
        audit_relative_energy_drift=audit_drift,
        audit_max_relative_energy_drift=float(np.max(np.abs(
            np.einsum("nkd,k->nd", gradients(audit_states), h_coefficients) * audit_flow
        ).sum(axis=1)) / audit_scale),
        mean_absolute_divergence=mean_divergence,
        divergence_free=divergence_ok,
        energy_conserving=energy_ok,
        hamiltonian_structure_supported=supported,
        interpretation=(
            "A polynomial candidate H was fitted on discovery probes by minimizing grad(H)·f; coefficients were not refitted on audit probes.",
            "The independent audit checks energy-rate residual and phase-space divergence. Both are necessary diagnostics for canonical two-state Hamiltonian flow.",
            "Finite polynomial degree, finite probe regions, and numerical thresholds can miss valid structures or admit approximate false positives.",
            "A two-dimensional divergence-free vector field has a local stream-function representation under regularity assumptions; this audit does not establish a global physical Hamiltonian or Noether symmetry.",
            "All results concern the frozen discovered model and synthetic numerical probes, not experimental measurements.",
        ),
    )


@dataclass(frozen=True)
class CanonicalSymmetryAuditReport:
    """Numerical search for polynomial canonical generators commuting with a 2D flow."""

    environment: str
    discovery_seed: int
    audit_seed: int
    generator_degree: int
    discovery_points: int
    audit_points: int
    generator_feature_count: int
    numerical_rank: int
    symmetry_nullity: int
    relative_singular_values: tuple[float, ...]
    generator_coefficients: tuple[tuple[float, ...], ...]
    audit_relative_commutator: tuple[float, ...]
    audit_relative_conservation_rate: tuple[float, ...]
    audit_mean_absolute_divergence: float
    symmetry_supported: tuple[bool, ...]
    noether_link_supported: tuple[bool, ...]
    interpretation: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_canonical_symmetry_space(
    report: AutonomousDiscoveryReport,
    *,
    discovery_seed: int = 941,
    audit_seed: int = 942,
    discovery_points: int = 768,
    audit_points: int = 768,
    generator_degree: int = 4,
    relative_rank_tolerance: float = 1e-6,
    symmetry_tolerance: float = 0.05,
    conservation_tolerance: float = 0.05,
    divergence_tolerance: float = 0.05,
) -> CanonicalSymmetryAuditReport:
    """Search polynomial canonical generators G whose vector fields commute with f.

    For each polynomial G(q,p), its canonical infinitesimal generator is
    X_G=(dG/dp, -dG/dq). The Lie-bracket condition [f, X_G]=0 is fit on
    discovery probes and checked on independent audit probes. A Noether-style
    link is reported only when the candidate also approximately conserves G
    and the frozen two-state flow is approximately divergence-free.
    """
    if not isinstance(report, AutonomousDiscoveryReport):
        raise TypeError("report must be an AutonomousDiscoveryReport")
    if any(not isinstance(value, int) or isinstance(value, bool)
           for value in (discovery_seed, audit_seed)):
        raise ValueError("discovery_seed and audit_seed must be integers")
    if discovery_seed == audit_seed:
        raise ValueError("discovery_seed and audit_seed must differ")
    for name, value in (("discovery_points", discovery_points), ("audit_points", audit_points)):
        if not isinstance(value, int) or isinstance(value, bool) or not 64 <= value <= 4096:
            raise ValueError(f"{name} must be an integer from 64 through 4096")
    if not isinstance(generator_degree, int) or isinstance(generator_degree, bool) or not 2 <= generator_degree <= 6:
        raise ValueError("generator_degree must be an integer from 2 through 6")
    if (not np.isfinite(relative_rank_tolerance)
            or not 1e-12 <= relative_rank_tolerance <= 1e-2):
        raise ValueError("relative_rank_tolerance must be finite and in [1e-12, 1e-2]")
    for name, value in (
        ("symmetry_tolerance", symmetry_tolerance),
        ("conservation_tolerance", conservation_tolerance),
        ("divergence_tolerance", divergence_tolerance),
    ):
        if not np.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be finite and in (0, 1]")
    if len(report.state_names) != 2:
        raise ValueError("canonical symmetry analysis currently requires exactly two states")
    terms = tuple(FeatureTerm(kind, tuple(indices)) for kind, indices in report.selected_term_specs)
    coefficients = np.asarray(report.selected_coefficients, dtype=float)
    if not terms or coefficients.shape != (len(terms), 2) or not np.isfinite(coefficients).all():
        raise ValueError("report contains invalid selected model coefficients")
    rhs = _make_rhs(coefficients, terms)
    exponents = tuple(
        (a, total - a)
        for total in range(1, generator_degree + 1)
        for a in range(total, -1, -1)
    )

    def generator_fields(states: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        n, m = len(states), len(exponents)
        fields = np.zeros((n, m, 2), dtype=float)
        jacobians = np.zeros((n, m, 2, 2), dtype=float)
        values = np.column_stack([
            states[:, 0] ** a * states[:, 1] ** b for a, b in exponents
        ])
        for k, (a, b) in enumerate(exponents):
            q, p = states[:, 0], states[:, 1]
            if b:
                fields[:, k, 0] = b * q ** a * p ** (b - 1)
            if a:
                fields[:, k, 1] = -a * q ** (a - 1) * p ** b
            if a and b:
                jacobians[:, k, 0, 0] = a * b * q ** (a - 1) * p ** (b - 1)
                jacobians[:, k, 1, 1] = -a * b * q ** (a - 1) * p ** (b - 1)
            if b >= 2:
                jacobians[:, k, 0, 1] = b * (b - 1) * q ** a * p ** (b - 2)
            if a >= 2:
                jacobians[:, k, 1, 0] = -a * (a - 1) * q ** (a - 2) * p ** b
        return fields, jacobians, values

    def flow_and_jacobian(states: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        flow = np.vstack([rhs(state) for state in states])
        epsilon = 1e-5
        jac = np.empty((len(states), 2, 2), dtype=float)
        for axis in range(2):
            plus, minus = states.copy(), states.copy()
            plus[:, axis] += epsilon
            minus[:, axis] -= epsilon
            fp = np.vstack([rhs(state) for state in plus])
            fm = np.vstack([rhs(state) for state in minus])
            jac[:, :, axis] = (fp - fm) / (2 * epsilon)
        return flow, jac

    def commutator_design(states: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        fields, field_jacobians, values = generator_fields(states)
        flow, flow_jacobians = flow_and_jacobian(states)
        first = np.einsum("nkij,nj->nki", field_jacobians, flow)
        second = np.einsum("nij,nkj->nki", flow_jacobians, fields)
        return (first - second).reshape(len(states) * 2, len(exponents)), fields, values, flow

    discovery_rng = np.random.default_rng(np.random.SeedSequence([discovery_seed, 233]))
    audit_rng = np.random.default_rng(np.random.SeedSequence([audit_seed, 239]))
    discovery_states = discovery_rng.uniform(-1.0, 1.0, size=(discovery_points, 2))
    audit_states = audit_rng.uniform(-1.0, 1.0, size=(audit_points, 2))
    design, _, _, _ = commutator_design(discovery_states)
    column_scales = np.linalg.norm(design, axis=0)
    safe_scales = np.maximum(column_scales, 1e-14)
    normalized_design = design / safe_scales
    _, singular_values, right_vectors = np.linalg.svd(normalized_design, full_matrices=True)
    largest = float(singular_values[0]) if len(singular_values) else 0.0
    threshold = relative_rank_tolerance * max(largest, 1e-15)
    numerical_rank = int(np.count_nonzero(singular_values > threshold))
    scaled_null = right_vectors[numerical_rank:, :]
    null_basis = scaled_null / safe_scales[None, :] if scaled_null.size else scaled_null
    if null_basis.size:
        norms = np.linalg.norm(null_basis, axis=1)
        null_basis = null_basis / np.maximum(norms[:, None], 1e-14)
        pivots = np.argmax(np.abs(null_basis), axis=1)
        signs = np.sign(null_basis[np.arange(len(null_basis)), pivots])
        signs[signs == 0] = 1.0
        null_basis *= signs[:, None]

    audit_bracket, audit_fields, audit_values, audit_flow = commutator_design(audit_states)
    _, audit_field_jacobians, _ = generator_fields(audit_states)
    audit_flow_jacobian = flow_and_jacobian(audit_states)[1]
    flow_jacobian_trace = np.trace(audit_flow_jacobian, axis1=1, axis2=2)
    mean_divergence = float(np.mean(np.abs(flow_jacobian_trace)))
    flow_scale = max(float(np.sqrt(np.mean(audit_flow ** 2))), 1e-12)
    commutator_residuals: list[float] = []
    conservation_residuals: list[float] = []
    symmetry_flags: list[bool] = []
    noether_flags: list[bool] = []
    for vector in null_basis:
        bracket = (audit_bracket @ vector).reshape(len(audit_states), 2)
        field = np.einsum("nkd,k->nd", audit_fields, vector)
        grad_g = np.column_stack([
            sum(vector[k] * (
                exponents[k][0] * audit_states[:, 0] ** (exponents[k][0] - 1) * audit_states[:, 1] ** exponents[k][1]
                if exponents[k][0] else np.zeros(len(audit_states))
            ) for k in range(len(exponents))),
            sum(vector[k] * (
                exponents[k][1] * audit_states[:, 0] ** exponents[k][0] * audit_states[:, 1] ** (exponents[k][1] - 1)
                if exponents[k][1] else np.zeros(len(audit_states))
            ) for k in range(len(exponents))),
        ])
        rates = np.sum(grad_g * audit_flow, axis=1)
        g_values = audit_values @ vector
        g_scale = max(float(np.std(g_values)), 1e-12)
        generator_jacobian = np.einsum("nkij,k->nij", audit_field_jacobians, vector)
        first_term = np.einsum("nij,nj->ni", generator_jacobian, audit_flow)
        second_term = np.einsum("nij,nj->ni", audit_flow_jacobian, field)
        comm_scale = max(
            float(np.sqrt(np.mean(first_term ** 2))),
            float(np.sqrt(np.mean(second_term ** 2))),
            1e-12,
        )
        comm_score = float(np.sqrt(np.mean(bracket ** 2)) / comm_scale)
        conservation_score = float(np.sqrt(np.mean(rates ** 2)) / (g_scale * flow_scale))
        commutator_residuals.append(comm_score)
        conservation_residuals.append(conservation_score)
        symmetry_ok = comm_score <= symmetry_tolerance
        noether_ok = symmetry_ok and conservation_score <= conservation_tolerance and mean_divergence <= divergence_tolerance
        symmetry_flags.append(symmetry_ok)
        noether_flags.append(noether_ok)

    return CanonicalSymmetryAuditReport(
        environment=report.environment,
        discovery_seed=discovery_seed,
        audit_seed=audit_seed,
        generator_degree=generator_degree,
        discovery_points=discovery_points,
        audit_points=audit_points,
        generator_feature_count=len(exponents),
        numerical_rank=numerical_rank,
        symmetry_nullity=int(len(null_basis)),
        relative_singular_values=tuple(float(value / max(largest, 1e-15)) for value in singular_values),
        generator_coefficients=tuple(tuple(float(value) for value in vector) for vector in null_basis),
        audit_relative_commutator=tuple(commutator_residuals),
        audit_relative_conservation_rate=tuple(conservation_residuals),
        audit_mean_absolute_divergence=mean_divergence,
        symmetry_supported=tuple(symmetry_flags),
        noether_link_supported=tuple(noether_flags),
        interpretation=(
            "Candidate generators are polynomial scalar functions G(q,p); their canonical vector fields are (dG/dp, -dG/dq).",
            "The search solves the infinitesimal commutator condition [f, X_G]=0 on discovery probes and freezes coefficients before independent audit.",
            "A Noether-style link is flagged only when the commutator, conservation-rate, and divergence diagnostics all pass; this is a numerical structural consistency check, not a proof of a global theorem.",
            "The candidate family is finite and polynomial, and finite differences, rank thresholds, probe regions, and approximate learned dynamics can affect the result.",
            "The result concerns the frozen discovered vector field and synthetic numerical probes, not experimental measurements or arbitrary continuous symmetries.",
        ),
    )


@dataclass(frozen=True)
class PolynomialInvariantSpaceReport:
    """Rank and independence diagnostics for a bounded polynomial first-integral space."""

    environment: str
    discovery_seed: int
    audit_seed: int
    polynomial_degree: int
    discovery_points: int
    audit_points: int
    feature_count: int
    numerical_rank: int
    coefficient_nullity: int
    functional_independence_rank: int
    relative_singular_values: tuple[float, ...]
    invariant_basis_coefficients: tuple[tuple[float, ...], ...]
    audit_relative_drift: tuple[float, ...]
    audit_max_absolute_rate: tuple[float, ...]
    interpretation: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_polynomial_invariant_space(
    report: AutonomousDiscoveryReport,
    *,
    discovery_seed: int = 921,
    audit_seed: int = 922,
    discovery_points: int = 1024,
    audit_points: int = 1024,
    polynomial_degree: int = 4,
    relative_rank_tolerance: float = 1e-7,
) -> PolynomialInvariantSpaceReport:
    """Estimate polynomial first-integral nullity and functional independence.

    The nullspace is found from grad(I)·f=0 on discovery probes. Candidate
    basis functions are then frozen and assessed on an independent audit set.
    Coefficient-space independence is distinguished from functional
    independence (for example, H and H² are coefficient-independent but
    functionally dependent).
    """
    if not isinstance(report, AutonomousDiscoveryReport):
        raise TypeError("report must be an AutonomousDiscoveryReport")
    if any(not isinstance(value, int) or isinstance(value, bool)
           for value in (discovery_seed, audit_seed)):
        raise ValueError("discovery_seed and audit_seed must be integers")
    if discovery_seed == audit_seed:
        raise ValueError("discovery_seed and audit_seed must differ")
    for name, value in (("discovery_points", discovery_points), ("audit_points", audit_points)):
        if not isinstance(value, int) or isinstance(value, bool) or not 64 <= value <= 4096:
            raise ValueError(f"{name} must be an integer from 64 through 4096")
    if not isinstance(polynomial_degree, int) or isinstance(polynomial_degree, bool) or not 2 <= polynomial_degree <= 6:
        raise ValueError("polynomial_degree must be an integer from 2 through 6")
    if (not np.isfinite(relative_rank_tolerance)
            or not 1e-12 <= relative_rank_tolerance <= 1e-2):
        raise ValueError("relative_rank_tolerance must be finite and in [1e-12, 1e-2]")
    if len(report.state_names) != 2:
        raise ValueError("polynomial invariant-space analysis currently requires exactly two states")
    terms = tuple(FeatureTerm(kind, tuple(indices)) for kind, indices in report.selected_term_specs)
    coefficients = np.asarray(report.selected_coefficients, dtype=float)
    if not terms or coefficients.shape != (len(terms), 2) or not np.isfinite(coefficients).all():
        raise ValueError("report contains invalid selected model coefficients")
    rhs = _make_rhs(coefficients, terms)
    exponents = tuple(
        (i, total - i)
        for total in range(1, polynomial_degree + 1)
        for i in range(total, -1, -1)
    )

    def gradient_tensor(states: NDArray[np.float64]) -> NDArray[np.float64]:
        result = np.zeros((len(states), len(exponents), 2), dtype=float)
        for column, (a, b) in enumerate(exponents):
            if a:
                result[:, column, 0] = a * states[:, 0] ** (a - 1) * states[:, 1] ** b
            if b:
                result[:, column, 1] = b * states[:, 0] ** a * states[:, 1] ** (b - 1)
        return result

    def monomial_matrix(states: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.column_stack([
            states[:, 0] ** a * states[:, 1] ** b for a, b in exponents
        ])

    discovery_rng = np.random.default_rng(np.random.SeedSequence([discovery_seed, 227]))
    audit_rng = np.random.default_rng(np.random.SeedSequence([audit_seed, 229]))
    discovery_states = discovery_rng.uniform(-1.0, 1.0, size=(discovery_points, 2))
    audit_states = audit_rng.uniform(-1.0, 1.0, size=(audit_points, 2))
    discovery_flow = np.vstack([rhs(state) for state in discovery_states])
    audit_flow = np.vstack([rhs(state) for state in audit_states])
    design = np.einsum("nkd,nd->nk", gradient_tensor(discovery_states), discovery_flow)
    _, singular_values, right_vectors = np.linalg.svd(design, full_matrices=True)
    largest = float(singular_values[0]) if len(singular_values) else 0.0
    threshold = relative_rank_tolerance * max(largest, 1e-15)
    numerical_rank = int(np.count_nonzero(singular_values > threshold))
    null_basis = right_vectors[numerical_rank:, :]
    if null_basis.size:
        pivot_indices = np.argmax(np.abs(null_basis), axis=1)
        signs = np.sign(null_basis[np.arange(len(null_basis)), pivot_indices])
        signs[signs == 0] = 1.0
        null_basis = null_basis * signs[:, None]

    audit_gradients = gradient_tensor(audit_states)
    audit_rates = np.einsum("nkd,nd->nk", audit_gradients, audit_flow)
    audit_monomials = monomial_matrix(audit_states)
    drifts: list[float] = []
    max_rates: list[float] = []
    for vector in null_basis:
        rates = audit_rates @ vector
        values = audit_monomials @ vector
        scale = max(float(np.std(values)), 1e-12)
        drifts.append(float(np.sqrt(np.mean(rates ** 2)) / scale))
        max_rates.append(float(np.max(np.abs(rates))))

    if len(null_basis) == 0:
        functional_rank = 0
    else:
        gradient_fields = np.einsum("nkd,bk->nbd", audit_gradients, null_basis)
        functional_rank = int(max(
            np.linalg.matrix_rank(gradient_fields[index], tol=relative_rank_tolerance)
            for index in range(len(audit_states))
        ))
    relative_singular_values = tuple(
        float(value / max(largest, 1e-15)) for value in singular_values
    )
    return PolynomialInvariantSpaceReport(
        environment=report.environment,
        discovery_seed=discovery_seed,
        audit_seed=audit_seed,
        polynomial_degree=polynomial_degree,
        discovery_points=discovery_points,
        audit_points=audit_points,
        feature_count=len(exponents),
        numerical_rank=numerical_rank,
        coefficient_nullity=int(len(null_basis)),
        functional_independence_rank=functional_rank,
        relative_singular_values=relative_singular_values,
        invariant_basis_coefficients=tuple(
            tuple(float(value) for value in vector) for vector in null_basis
        ),
        audit_relative_drift=tuple(drifts),
        audit_max_absolute_rate=tuple(max_rates),
        interpretation=(
            "Coefficient nullity counts polynomial coefficient directions whose directional derivative is below the discovery rank threshold.",
            "Functional independence is estimated from the rank of candidate gradients on independent audit points; it can be lower than coefficient nullity when candidates are functions of one another.",
            "For example, H and H² can occupy two independent coefficient directions while representing only one functionally independent scalar invariant.",
            "The finite polynomial basis, numerical rank threshold, and sampled state region can miss invariants or create approximate null directions.",
            "This analysis is limited to the frozen two-state discovered vector field and synthetic numerical probes; it does not prove global conservation or physical validity.",
        ),
    )


@dataclass(frozen=True)
class ModelFamilyTrial:
    """One distinct bounded equation-model family in a shared-data contest."""

    family_id: str
    family_name: str
    equations: tuple[str, ...]
    selected_terms: tuple[tuple[str, ...], ...]
    validation_rollout_rmse: float
    held_out_test_rollout_rmse: float
    validation_rank: int
    selected_by_validation: bool


@dataclass(frozen=True)
class ModelFamilyCompetitionReport:
    """Cross-family comparison with validation-only selection and held-out test."""

    environment: str
    seed: int
    trials: tuple[ModelFamilyTrial, ...]
    selected_family_id: str
    selected_validation_rollout_rmse: float
    selected_held_out_test_rollout_rmse: float
    shared_split_policy: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_model_family_competition(
    environment: str = "evolved_generated",
    *,
    seed: int = 42,
    dt: float = 0.025,
    duration: float = 1.0,
    training_trajectories: int = 10,
    validation_trajectories: int = 4,
    test_trajectories: int = 4,
    sparse_max_degree: int = 3,
    sparse_population_size: int = 12,
    sparse_evolution_generations: int = 2,
    tree_max_terms_per_equation: int = 4,
    tree_max_candidates: int = 64,
    bootstrap_repetitions: int = 50,
) -> ModelFamilyCompetitionReport:
    """Compare two distinct bounded equation-search families on common splits.

    The sparse feature-set evolutionary solver and expression-tree solver
    independently regenerate the same deterministic environment and seeded
    train/validation/test initial conditions. Validation rollout error alone
    selects the winner; held-out test errors are reported but never ranked.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    sparse = run_autonomous_discovery(
        environment,
        seed=seed,
        dt=dt,
        duration=duration,
        training_trajectories=training_trajectories,
        validation_trajectories=validation_trajectories,
        test_trajectories=test_trajectories,
        max_degree=sparse_max_degree,
        population_size=sparse_population_size,
        evolution_generations=sparse_evolution_generations,
    )
    tree = run_expression_tree_virtual_discovery(
        environment,
        seed=seed,
        dt=dt,
        duration=duration,
        training_trajectories=training_trajectories,
        validation_trajectories=validation_trajectories,
        test_trajectories=test_trajectories,
        max_terms_per_equation=tree_max_terms_per_equation,
        max_candidates=tree_max_candidates,
        bootstrap_repetitions=bootstrap_repetitions,
    )
    if sparse.environment != tree.environment or sparse.state_names != tree.state_names:
        raise RuntimeError("model-family contenders did not share the same environment schema")
    sparse_winner_id = sparse.finalist_search_ids[0]
    sparse_winner = next(
        (item for item in sparse.candidate_trials if item.search_id == sparse_winner_id),
        None,
    )
    if sparse_winner is None:
        raise RuntimeError("sparse family winner was not present in its candidate ledger")
    scores = (
        float(sparse_winner.validation_rollout_rmse),
        float(tree.validation_rollout_rmse),
    )
    test_scores = (
        float(sparse.final_test_rollout_rmse),
        float(tree.final_test_rollout_rmse),
    )
    if not np.isfinite(scores).all() or not np.isfinite(test_scores).all():
        raise FloatingPointError("model-family competition produced non-finite rollout scores")
    complexities = (
        len(sparse.selected_active_terms),
        sum(len(items) for items in tree.selected_terms),
    )
    order = sorted(range(2), key=lambda index: (scores[index], complexities[index], index))
    ranks = {index: rank + 1 for rank, index in enumerate(order)}
    winner_index = order[0]
    trials = (
        ModelFamilyTrial(
            family_id="sparse_feature_evolution",
            family_name="Sparse feature-set evolution",
            equations=sparse.selected_equations,
            selected_terms=(sparse.selected_active_terms,),
            validation_rollout_rmse=scores[0],
            held_out_test_rollout_rmse=test_scores[0],
            validation_rank=ranks[0],
            selected_by_validation=winner_index == 0,
        ),
        ModelFamilyTrial(
            family_id="expression_tree",
            family_name="Expression-tree symbolic search",
            equations=tree.equations,
            selected_terms=tree.selected_terms,
            validation_rollout_rmse=scores[1],
            held_out_test_rollout_rmse=test_scores[1],
            validation_rank=ranks[1],
            selected_by_validation=winner_index == 1,
        ),
    )
    winner = trials[winner_index]
    return ModelFamilyCompetitionReport(
        environment=sparse.environment,
        seed=seed,
        trials=trials,
        selected_family_id=winner.family_id,
        selected_validation_rollout_rmse=winner.validation_rollout_rmse,
        selected_held_out_test_rollout_rmse=winner.held_out_test_rollout_rmse,
        shared_split_policy=(
            "Both solvers regenerate the same seeded virtual system and use "
            "identical SeedSequence(seed).spawn(3) train, validation, and test "
            "initial-condition streams. Validation RMSE alone selects the "
            "family; held-out test scores are descriptive and excluded from selection."
        ),
        limitations=(
            "Only two bounded equation-search families currently compete; these are not unrestricted scientific theories.",
            "The families use overlapping allowlisted mathematical primitives, so structural independence is limited.",
            "The shared simulator is synthetic; the result measures prediction of that simulator, not physical truth or causality.",
            "The held-out test split is a synthetic initial-condition holdout, not independent laboratory replication.",
            "This comparison does not yet invent new observables, measurement processes, or experimental protocols.",
        ),
    )


@dataclass(frozen=True)
class ExpressionHypothesisTrial:
    """One competing model configuration evaluated on shared data splits."""

    hypothesis_id: str
    max_terms_per_equation: int
    max_candidates: int
    equations: tuple[str, ...]
    selected_terms: tuple[tuple[str, ...], ...]
    validation_rollout_rmse: float
    held_out_test_rollout_rmse: float
    validation_rank: int
    selected_by_validation: bool


@dataclass(frozen=True)
class ExpressionHypothesisCompetitionReport:
    """Validation-selected competition with an untouched final test audit."""

    environment: str
    seed: int
    trials: tuple[ExpressionHypothesisTrial, ...]
    selected_hypothesis_id: str
    selected_validation_rollout_rmse: float
    selected_held_out_test_rollout_rmse: float
    test_split_policy: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_expression_hypothesis_competition(
    environment: str = "evolved_generated",
    *,
    seed: int = 42,
    configurations: tuple[tuple[int, int], ...] = (
        (1, 24), (2, 48), (3, 96), (4, 128)
    ),
    dt: float = 0.025,
    duration: float = 1.0,
    training_trajectories: int = 10,
    validation_trajectories: int = 4,
    test_trajectories: int = 4,
    bootstrap_repetitions: int = 50,
) -> ExpressionHypothesisCompetitionReport:
    """Make bounded equation-search configurations compete on common splits.

    Every contender uses the same environment seed and therefore the same
    independently generated train, validation, and test trajectories. The
    winner is chosen exclusively by validation rollout RMSE. Test scores are
    reported as a final audit and are never used for ranking or selection.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not isinstance(configurations, tuple) or not 2 <= len(configurations) <= 8:
        raise ValueError("configurations must contain 2 through 8 entries")
    normalized: list[tuple[int, int]] = []
    for config in configurations:
        if (
            not isinstance(config, tuple) or len(config) != 2
            or any(not isinstance(value, int) or isinstance(value, bool) for value in config)
        ):
            raise ValueError("each configuration must be an integer (max_terms, max_candidates) pair")
        terms, candidates = config
        if not 1 <= terms <= 8 or not 1 <= candidates <= 256:
            raise ValueError("configuration limits exceed supported bounds")
        normalized.append((terms, candidates))
    if len(set(normalized)) != len(normalized):
        raise ValueError("competition configurations must be unique")

    reports = tuple(
        run_expression_tree_virtual_discovery(
            environment,
            seed=seed,
            dt=dt,
            duration=duration,
            training_trajectories=training_trajectories,
            validation_trajectories=validation_trajectories,
            test_trajectories=test_trajectories,
            max_terms_per_equation=terms,
            max_candidates=candidates,
            bootstrap_repetitions=bootstrap_repetitions,
        )
        for terms, candidates in normalized
    )
    if len({report.environment for report in reports}) != 1:
        raise RuntimeError("competition contenders did not share one environment")
    validation_scores = np.asarray(
        [report.validation_rollout_rmse for report in reports], dtype=float
    )
    test_scores = np.asarray(
        [report.final_test_rollout_rmse for report in reports], dtype=float
    )
    if not np.isfinite(validation_scores).all() or not np.isfinite(test_scores).all():
        raise FloatingPointError("hypothesis competition produced non-finite rollout scores")
    order = sorted(
        range(len(reports)),
        key=lambda index: (
            validation_scores[index],
            sum(len(terms) for terms in reports[index].selected_terms),
            normalized[index][1],
        ),
    )
    ranks = {index: rank + 1 for rank, index in enumerate(order)}
    winner_index = order[0]
    trials = tuple(
        ExpressionHypothesisTrial(
            hypothesis_id=f"H{index + 1:02d}",
            max_terms_per_equation=normalized[index][0],
            max_candidates=normalized[index][1],
            equations=report.equations,
            selected_terms=report.selected_terms,
            validation_rollout_rmse=float(validation_scores[index]),
            held_out_test_rollout_rmse=float(test_scores[index]),
            validation_rank=ranks[index],
            selected_by_validation=index == winner_index,
        )
        for index, report in enumerate(reports)
    )
    winner = trials[winner_index]
    return ExpressionHypothesisCompetitionReport(
        environment=reports[0].environment,
        seed=seed,
        trials=trials,
        selected_hypothesis_id=winner.hypothesis_id,
        selected_validation_rollout_rmse=winner.validation_rollout_rmse,
        selected_held_out_test_rollout_rmse=winner.held_out_test_rollout_rmse,
        test_split_policy=(
            "All contenders are scored on the same held-out test trajectories; "
            "test scores are descriptive only and are excluded from ranking. "
            "The winner is selected solely by validation rollout RMSE."
        ),
        limitations=(
            "Contenders vary bounded search budgets, not unrestricted scientific theories.",
            "The shared virtual simulator is a synthetic evaluation oracle, not nature.",
            "The held-out test score is a simulator audit, not independent experimental validation.",
            "The current competition does not automatically invent new physical observables or experimental protocols.",
        ),
    )


@dataclass(frozen=True)
class HypothesisRefinementRound:
    """One failure-guided proposal and its independent promotion decision."""

    round_index: int
    parent_seed: int
    child_seed: int
    targeted_state: str
    proposed_features: tuple[str, ...]
    parent_audit_rmse: float
    child_audit_rmse: float
    promoted: bool


@dataclass(frozen=True)
class IterativeHypothesisRefinementReport:
    """Bounded sequential refinement with a final untouched audit."""

    initial_model_seed: int
    selected_model_seed: int
    rounds: tuple[HypothesisRefinementRound, ...]
    selected_model: AutonomousTreeDiscoveryReport
    final_audit_seed: int
    initial_final_audit_rmse: float
    selected_final_audit_rmse: float
    final_audit_improved: bool
    promotion_policy: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["selected_model"] = asdict(self.selected_model)
        return result


def run_iterative_hypothesis_refinement(
    source_report: AutonomousTreeDiscoveryReport,
    *,
    refinement_seed: int,
    rounds: int = 2,
    probe_trajectories: int = 8,
    counterexamples: int = 3,
    max_terms_per_equation: int = 4,
    max_candidates: int = 48,
    training_trajectories: int = 6,
    validation_trajectories: int = 3,
    test_trajectories: int = 3,
    bootstrap_repetitions: int = 50,
) -> IterativeHypothesisRefinementReport:
    """Iteratively propose, test, and conditionally promote failure-driven models.

    Each round starts from the current incumbent, generates a targeted child,
    and compares parent/child on a round-specific audit seed. Only an audit
    improvement promotes the child. A final seed, not used in any round, audits
    the initial and selected models after the refinement loop.
    """
    if not isinstance(refinement_seed, int) or isinstance(refinement_seed, bool):
        raise ValueError("refinement_seed must be an integer")
    if not isinstance(rounds, int) or isinstance(rounds, bool) or not 1 <= rounds <= 3:
        raise ValueError("rounds must be from 1 through 3")
    if source_report.state_names != ("x", "y"):
        raise ValueError("iterative refinement currently requires the two-state (x, y) schema")
    if (
        not isinstance(max_terms_per_equation, int)
        or isinstance(max_terms_per_equation, bool)
        or not 1 <= max_terms_per_equation <= 8
    ):
        raise ValueError("max_terms_per_equation must be from 1 through 8")
    if (
        not isinstance(max_candidates, int)
        or isinstance(max_candidates, bool)
        or not 2 <= max_candidates <= 256
    ):
        raise ValueError("max_candidates must be from 2 through 256")

    incumbent = source_report
    history: list[HypothesisRefinementRound] = []
    used_seeds = {source_report.seed}
    for round_index in range(rounds):
        child_seed = refinement_seed + round_index * 1009 + 1
        audit_seed = refinement_seed + round_index * 1009 + 503
        if child_seed in used_seeds or audit_seed in used_seeds:
            raise ValueError("refinement_seed collides with an existing model or audit seed")
        used_seeds.update((child_seed, audit_seed))
        proposal = run_failure_driven_evolution(
            incumbent,
            "evolved_generated",
            target_seed=child_seed,
            probe_trajectories=probe_trajectories,
            counterexamples=counterexamples,
            max_terms_per_equation=max_terms_per_equation,
            max_candidates=max_candidates,
            training_trajectories=training_trajectories,
            validation_trajectories=validation_trajectories,
            test_trajectories=test_trajectories,
            bootstrap_repetitions=bootstrap_repetitions,
        )
        # Re-evaluate both frozen models on a round-specific seed. The
        # proposal's own audit is not reused for the promotion decision.
        parent_audit = analyze_model_failures(
            incumbent,
            "evolved_generated",
            target_seed=audit_seed,
            probe_trajectories=probe_trajectories,
            counterexamples=1,
        )
        child_audit = analyze_model_failures(
            proposal.child_discovery,
            "evolved_generated",
            target_seed=audit_seed,
            probe_trajectories=probe_trajectories,
            counterexamples=1,
        )
        parent_score = parent_audit.aggregate_rollout_rmse
        child_score = child_audit.aggregate_rollout_rmse
        promoted = bool(
            np.isfinite(child_score)
            and (not np.isfinite(parent_score) or child_score < parent_score - 1e-12)
        )
        history.append(HypothesisRefinementRound(
            round_index=round_index + 1,
            parent_seed=incumbent.seed,
            child_seed=proposal.child_discovery.seed,
            targeted_state=proposal.targeted_state,
            proposed_features=proposal.proposed_features,
            parent_audit_rmse=parent_score,
            child_audit_rmse=child_score,
            promoted=promoted,
        ))
        if promoted:
            incumbent = proposal.child_discovery

    final_audit_seed = refinement_seed + rounds * 1009 + 9001
    if final_audit_seed in used_seeds:
        raise ValueError("refinement_seed collides with the final audit seed")
    initial_audit = analyze_model_failures(
        source_report,
        "evolved_generated",
        target_seed=final_audit_seed,
        probe_trajectories=probe_trajectories,
        counterexamples=1,
    )
    selected_audit = analyze_model_failures(
        incumbent,
        "evolved_generated",
        target_seed=final_audit_seed,
        probe_trajectories=probe_trajectories,
        counterexamples=1,
    )
    initial_score = initial_audit.aggregate_rollout_rmse
    selected_score = selected_audit.aggregate_rollout_rmse
    final_improved = bool(
        np.isfinite(selected_score)
        and (not np.isfinite(initial_score) or selected_score < initial_score - 1e-12)
    )
    return IterativeHypothesisRefinementReport(
        initial_model_seed=source_report.seed,
        selected_model_seed=incumbent.seed,
        rounds=tuple(history),
        selected_model=incumbent,
        final_audit_seed=final_audit_seed,
        initial_final_audit_rmse=initial_score,
        selected_final_audit_rmse=selected_score,
        final_audit_improved=final_improved,
        promotion_policy=(
            "A child is promoted only when it lowers RMSE against its incumbent "
            "on a round-specific virtual audit seed. A separate final seed "
            "compares the original and selected models after all rounds; it "
            "does not affect promotion."
        ),
        limitations=(
            "Refinement remains inside the allowlisted two-state expression grammar.",
            "Sequential promotion audits are adaptive virtual checks, not independent physical experiments.",
            "The final audit is a fresh synthetic confirmation, not a proof of a natural law or causal mechanism.",
            "A failed promotion preserves the incumbent; the proposed child remains visible only through the round outcome and its diagnostics.",
        ),
    )


@dataclass(frozen=True)
class ExpressionTreeTransferReport:
    source_environment: str
    target_environment: str
    source_seed: int
    target_seed: int
    trajectories_evaluated: int
    rollout_rmse: float
    transferred_without_refitting: bool
    target_parameters: tuple[tuple[str, float], ...]
    failure_reason: str | None


def evaluate_expression_tree_transfer(
    source_report: AutonomousTreeDiscoveryReport,
    target_environment: str = "coupled_nonlinear_shifted",
    *,
    target_seed: int,
    trajectories: int = 6,
) -> ExpressionTreeTransferReport:
    """Apply the exact selected symbolic equations to another virtual regime.

    No coefficients or structures are changed. This deliberately exposes
    generalization failure under parameter shift rather than hiding it with
    target-domain refitting.
    """
    if not isinstance(target_seed, int) or isinstance(target_seed, bool):
        raise ValueError("target_seed must be an integer")
    if not isinstance(trajectories, int) or isinstance(trajectories, bool) or not 2 <= trajectories <= 64:
        raise ValueError("trajectories must be an integer from 2 through 64")
    target = _system(target_environment, seed=target_seed)
    if target.state_names != source_report.state_names:
        raise ValueError("source and target environments must have identical state schemas")
    if len(source_report.selected_features) != len(target.state_names):
        raise ValueError("source report does not contain a complete symbolic vector field")
    if len(source_report.selected_coefficients) != len(target.state_names):
        raise ValueError("source report does not contain a complete coefficient vector")

    def transferred_rhs(state: NDArray[np.float64]) -> NDArray[np.float64]:
        row = state.reshape(1, -1)
        outputs = []
        for features, coefficients in zip(
            source_report.selected_features,
            source_report.selected_coefficients,
            strict=True,
        ):
            if len(features) != len(coefficients):
                raise ValueError("source equation feature/coefficient lengths differ")
            outputs.append(sum(
                coefficient * float(evaluate_expression(feature, row)[0])
                for feature, coefficient in zip(features, coefficients, strict=True)
            ))
        return np.asarray(outputs, dtype=float)

    rng = np.random.default_rng(target_seed)
    initials = tuple(target.initial_condition(rng) for _ in range(trajectories))
    try:
        score = _rollout_rmse(
            transferred_rhs,
            target,
            initials,
            dt=source_report.integration_step,
            steps=source_report.integration_steps,
        )
        failure_reason = None
    except (FloatingPointError, ValueError, OverflowError) as error:
        score = float("inf")
        failure_reason = str(error)
    return ExpressionTreeTransferReport(
        source_environment=source_report.environment,
        target_environment=target.name,
        source_seed=source_report.seed,
        target_seed=target_seed,
        trajectories_evaluated=trajectories,
        rollout_rmse=score,
        transferred_without_refitting=True,
        target_parameters=tuple(sorted(
            (key, float(value)) for key, value in target.parameters.items()
        )),
        failure_reason=failure_reason,
    )
