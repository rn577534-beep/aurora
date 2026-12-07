"""Bounded closed-loop equation discovery in isolated virtual experiments.

The lab generates its own synthetic trajectories, fits candidate vector fields,
applies each candidate by numerical integration, selects on validation
trajectories, and reports a final untouched test score. The hidden simulator
is an evaluation oracle, not evidence about nature.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations_with_replacement
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class VirtualSystem:
    name: str
    state_names: tuple[str, ...]
    parameters: dict[str, float]
    rhs: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    initial_condition: Callable[[np.random.Generator], NDArray[np.float64]]


@dataclass(frozen=True)
class ModelTrial:
    degree: int
    equations: tuple[str, ...]
    active_terms: tuple[str, ...]
    active_term_count: int
    training_derivative_rmse: float
    validation_rollout_rmse: float


@dataclass(frozen=True)
class AutonomousDiscoveryReport:
    environment: str
    seed: int
    state_names: tuple[str, ...]
    generated_trajectories: dict[str, int]
    candidate_trials: tuple[ModelTrial, ...]
    selected_degree: int
    selected_equations: tuple[str, ...]
    selected_active_terms: tuple[str, ...]
    final_test_rollout_rmse: float
    integration_step: float
    integration_steps: int
    selection_rule: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _system(name: str) -> VirtualSystem:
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
    raise ValueError(
        "unknown virtual environment; choose exponential_decay, "
        "logistic_growth, or damped_oscillator"
    )


def _rk4(rhs: Callable[[NDArray[np.float64]], NDArray[np.float64]], initial: NDArray[np.float64], dt: float, steps: int) -> NDArray[np.float64]:
    states = np.empty((steps + 1, initial.size), dtype=float)
    states[0] = initial
    for index in range(steps):
        current = states[index]
        k1 = rhs(current)
        k2 = rhs(current + 0.5 * dt * k1)
        k3 = rhs(current + 0.5 * dt * k2)
        k4 = rhs(current + dt * k3)
        states[index + 1] = current + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        if not np.isfinite(states[index + 1]).all() or np.max(np.abs(states[index + 1])) > 1e8:
            raise FloatingPointError("virtual trajectory diverged or became non-finite")
    return states


def _terms(state_count: int, degree: int) -> tuple[tuple[int, ...], ...]:
    result: list[tuple[int, ...]] = [()]
    for order in range(1, degree + 1):
        result.extend(combinations_with_replacement(range(state_count), order))
    return tuple(result)


def _features(states: NDArray[np.float64], terms: Sequence[tuple[int, ...]]) -> NDArray[np.float64]:
    columns = [
        np.ones(states.shape[0], dtype=float) if not term
        else np.prod(states[:, term], axis=1)
        for term in terms
    ]
    return np.column_stack(columns)


def _term_names(terms: Sequence[tuple[int, ...]], state_names: Sequence[str]) -> tuple[str, ...]:
    names = []
    for term in terms:
        if not term:
            names.append("1")
            continue
        counts = [term.count(index) for index in range(len(state_names))]
        names.append("*".join(
            name if power == 1 else f"{name}^{power}"
            for name, power in zip(state_names, counts, strict=True) if power
        ))
    return tuple(names)


def _fit_candidate(
    states: NDArray[np.float64],
    derivatives: NDArray[np.float64],
    state_names: Sequence[str],
    degree: int,
) -> tuple[NDArray[np.float64], tuple[tuple[int, ...], ...], float]:
    terms = _terms(states.shape[1], degree)
    design = _features(states, terms)
    norms = np.linalg.norm(design, axis=0)
    norms[norms == 0.0] = 1.0
    normalized = design / norms
    scaled = np.linalg.lstsq(normalized, derivatives, rcond=None)[0]
    coefficients = scaled / norms[:, None]
    scale = max(float(np.max(np.abs(coefficients))), 1.0)
    active = np.any(np.abs(coefficients) > 1e-9 * scale, axis=1)
    if not np.any(active):
        raise ValueError("candidate search produced an empty equation")
    compact_coefficients = np.linalg.lstsq(design[:, active], derivatives, rcond=None)[0]
    prediction = design[:, active] @ compact_coefficients
    rmse = float(np.sqrt(np.mean((derivatives - prediction) ** 2)))
    return (
        compact_coefficients,
        tuple(term for term, keep in zip(terms, active, strict=True) if keep),
        rmse,
    )


def _make_rhs(
    coefficients: NDArray[np.float64],
    active_terms: Sequence[tuple[int, ...]],
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    def rhs(state: NDArray[np.float64]) -> NDArray[np.float64]:
        row = _features(state.reshape(1, -1), active_terms)
        return (row @ coefficients).reshape(-1)
    return rhs


def _equations(
    coefficients: NDArray[np.float64],
    active_terms: Sequence[tuple[int, ...]],
    state_names: Sequence[str],
) -> tuple[str, ...]:
    import sympy as sp

    symbols = {name: sp.Symbol(name) for name in state_names}
    labels = _term_names(active_terms, state_names)
    equations = []
    for output_index, state_name in enumerate(state_names):
        expression = sp.Integer(0)
        for term_index, label in enumerate(labels):
            term_expr = sp.Integer(1)
            if label != "1":
                for factor in label.split("*"):
                    parts = factor.split("^")
                    term_expr *= symbols[parts[0]] ** (int(parts[1]) if len(parts) == 2 else 1)
            expression += sp.Float(float(coefficients[term_index, output_index]), 10) * term_expr
        equations.append(f"d({state_name})/dt = {sp.simplify(expression)}")
    return tuple(equations)


def _generate_split(
    system: VirtualSystem,
    *,
    rng: np.random.Generator,
    trajectory_count: int,
    dt: float,
    steps: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[NDArray[np.float64], ...]]:
    trajectories = []
    for _ in range(trajectory_count):
        initial = system.initial_condition(rng)
        trajectories.append(_rk4(system.rhs, initial, dt, steps))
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
) -> AutonomousDiscoveryReport:
    """Create a virtual lab, discover candidate equations, and test rollouts.

    Candidate degree is selected on validation initial conditions. Final test
    initial conditions are generated independently and are not used for
    selection. The simulator's exact derivative is used as training supervision.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not isinstance(max_degree, int) or isinstance(max_degree, bool) or not 1 <= max_degree <= 3:
        raise ValueError("max_degree must be an integer from 1 through 3")
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(duration) or duration <= 0:
        raise ValueError("dt and duration must be finite and positive")
    if any(not isinstance(count, int) or count < 2 for count in (
        training_trajectories, validation_trajectories, test_trajectories
    )):
        raise ValueError("each split requires at least two trajectories")
    steps_float = duration / dt
    steps = int(round(steps_float))
    if steps < 2 or not np.isclose(steps * dt, duration, rtol=1e-9, atol=1e-12):
        raise ValueError("duration must be an integer multiple of dt with at least two steps")
    if steps * (training_trajectories + validation_trajectories + test_trajectories) > 250_000:
        raise ValueError("virtual lab resource limit exceeded (250,000 integration steps)")

    system = _system(environment)
    seed_sequence = np.random.SeedSequence(seed)
    train_seed, validation_seed, test_seed = seed_sequence.spawn(3)
    train_rng = np.random.default_rng(train_seed)
    validation_rng = np.random.default_rng(validation_seed)
    test_rng = np.random.default_rng(test_seed)

    train_states, train_derivatives, _ = _generate_split(
        system, rng=train_rng, trajectory_count=training_trajectories, dt=dt, steps=steps
    )
    validation_initial = tuple(system.initial_condition(validation_rng) for _ in range(validation_trajectories))
    test_initial = tuple(system.initial_condition(test_rng) for _ in range(test_trajectories))

    trials = []
    fitted = []
    for degree in range(1, max_degree + 1):
        coefficients, active_terms, derivative_rmse = _fit_candidate(
            train_states, train_derivatives, system.state_names, degree
        )
        candidate_rhs = _make_rhs(coefficients, active_terms)
        try:
            validation_rmse = _rollout_rmse(
                candidate_rhs, system, validation_initial, dt=dt, steps=steps
            )
        except FloatingPointError:
            validation_rmse = float("inf")
        trial = ModelTrial(
            degree=degree,
            equations=_equations(coefficients, active_terms, system.state_names),
            active_terms=_term_names(active_terms, system.state_names),
            active_term_count=len(active_terms),
            training_derivative_rmse=derivative_rmse,
            validation_rollout_rmse=validation_rmse,
        )
        trials.append(trial)
        fitted.append((coefficients, active_terms, candidate_rhs))

    selected_index = min(
        range(len(trials)),
        key=lambda index: (
            trials[index].validation_rollout_rmse,
            trials[index].active_term_count,
            trials[index].degree,
        ),
    )
    selected_coefficients, selected_terms, selected_rhs = fitted[selected_index]
    try:
        final_test_rmse = _rollout_rmse(
            selected_rhs, system, test_initial, dt=dt, steps=steps
        )
    except FloatingPointError:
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
        selected_degree=trials[selected_index].degree,
        selected_equations=trials[selected_index].equations,
        selected_active_terms=_term_names(selected_terms, system.state_names),
        final_test_rollout_rmse=final_test_rmse,
        integration_step=dt,
        integration_steps=steps,
        selection_rule="lowest validation rollout RMSE; ties prefer fewer active terms then lower degree",
        limitations=(
            "The virtual environment is generated from a predefined reference system; this is a controlled recovery benchmark, not open-ended discovery of nature.",
            "Exact simulator derivatives are supplied during training; real measurements usually require noisy derivative estimation or latent-state methods.",
            "The polynomial candidate library is limited to total degree 1 through max_degree (at most 3).",
            "A low held-out simulation error does not establish causal validity, physical truth, or scientific novelty.",
            "Final test trajectories are synthetic and independent by initial-condition split, not independent laboratory measurements.",
        ),
    )


def run_virtual_discovery_suite(*, seed: int = 42) -> tuple[AutonomousDiscoveryReport, ...]:
    """Run the three built-in virtual recovery experiments with distinct seeds."""
    names = ("exponential_decay", "logistic_growth", "damped_oscillator")
    return tuple(
        run_autonomous_discovery(name, seed=seed + index)
        for index, name in enumerate(names)
    )
