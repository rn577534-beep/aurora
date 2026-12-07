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
    evaluate_features,
    search_equation_candidates,
)
from aurora.discovery.noisy_data import add_measurement_noise, differentiate_trajectories


@dataclass(frozen=True)
class VirtualSystem:
    name: str
    state_names: tuple[str, ...]
    parameters: dict[str, float]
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


@dataclass(frozen=True)
class AutonomousDiscoveryReport:
    environment: str
    seed: int
    state_names: tuple[str, ...]
    generated_trajectories: dict[str, int]
    candidate_trials: tuple[ModelTrial, ...]
    finalist_search_ids: tuple[str, ...]
    selected_degree: int
    selected_equations: tuple[str, ...]
    selected_active_terms: tuple[str, ...]
    final_test_rollout_rmse: float
    integration_step: float
    integration_steps: int
    selection_rule: str
    measurement_noise_std: float
    derivative_estimation: str
    si_dimension_check: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _system(name: str, *, seed: int = 42) -> VirtualSystem:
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
    if name == "sinusoidal_dynamics":
        return VirtualSystem(
            name=name,
            state_names=("phase",),
            parameters={"amplitude": 0.7},
            rhs=lambda y: np.array([-0.7 * np.sin(y[0])], dtype=float),
            initial_condition=lambda rng: np.array([rng.uniform(-2.4, 2.4)]),
        )
    raise ValueError(
        "unknown virtual environment; choose generated, exponential_decay, "
        "logistic_growth, damped_oscillator, or sinusoidal_dynamics"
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
            )
        )
        fitted.append((candidate.coefficients, candidate.terms, candidate_rhs))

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
        generated_trajectories={
            "training": training_trajectories,
            "validation": validation_trajectories,
            "test": test_trajectories,
        },
        candidate_trials=tuple(trials),
        finalist_search_ids=tuple(trials[index].search_id for index in finalist_indices),
        selected_degree=trials[selected_index].degree,
        selected_equations=trials[selected_index].equations,
        selected_active_terms=_feature_names(selected_terms, system.state_names),
        final_test_rollout_rmse=final_test_rmse,
        integration_step=dt,
        integration_steps=steps,
        selection_rule=(
            f"deduplicate identical (degree, active-term) structures; retain at most "
            f"{population_size} structurally diverse finalists; select lowest validation "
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
            "The allowlisted grammar includes polynomial interactions and a small set of bounded nonlinear transforms; it does not search arbitrary mathematical expressions, nested trees, or unrestricted symbolic programs.",
            "Nonlinear transforms require dimensionless state inputs when SI metadata is supplied; dimensioned states are excluded from those transforms.",
            "Structural mutations greedily add, remove, or replace one allowlisted feature using a BIC-like training score; finalist diversity is enforced by unique degree/term signatures, not a full multi-generation evolutionary algorithm.",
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
