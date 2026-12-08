"""Provenance-aware symbolic vector-field discovery from sampled trajectories.

This first real-data adapter performs derivative-space discovery. It does not
claim trajectory-rollout validation; that remains a separate next milestone.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from aurora.datasets.manifest import verify_dataset_manifest
from aurora.datasets.splitting import split_rows_by_provenance
from aurora.discovery.expression_tree import TreeFit, evaluate_expression, search_expression_trees
from aurora.discovery.noisy_data import estimate_derivatives_with_uncertainty


@dataclass(frozen=True)
class StateEquationResult:
    state_quantity: str
    expression: str
    coefficient_intercept: float
    coefficient_scale: float
    validation_rmse: float
    test_rmse: float
    test_mae: float
    mean_test_derivative_se: float


@dataclass(frozen=True)
class TimeSeriesDiscoveryReport:
    dataset_id: str
    manifest_sha256: str
    data_sha256: str
    split_sha256: str
    time_quantity: str
    time_unit: str
    state_quantities: tuple[str, ...]
    trajectory_group_columns: tuple[str, ...]
    train_trajectories: int
    validation_trajectories: int
    test_trajectories: int
    test_rollout_trajectories: int
    test_rollout_rmse: float
    test_rollout_mae: float
    sample_interval: float
    derivative_method: str
    equations: tuple[StateEquationResult, ...]
    selection_rule: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _load_trajectory_table(
    manifest_path: str | Path, data_path: str | Path
) -> tuple[dict[str, object], list[dict[str, str]]]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    names = payload["column_names"]
    roles = payload.get("column_roles")
    quantities = payload.get("column_quantities", names)
    if (
        not isinstance(names, list) or not names
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("manifest column_names must be a non-empty unique string list")
    if not isinstance(roles, list) or len(roles) != len(names):
        raise ValueError("time-series discovery requires column_roles for every column")
    if not isinstance(quantities, list) or len(quantities) != len(names):
        raise ValueError("time-series column_quantities must align with column_names")
    if roles.count("time") != 1 or roles.count("feature") < 1:
        raise ValueError("manifest requires exactly one time column and at least one state feature")
    if roles.count("group") < 1:
        raise ValueError("time-series discovery requires at least one trajectory group column")
    units = payload.get("column_units")
    if not isinstance(units, list) or len(units) != len(names) or any(
        not isinstance(unit, str) or not unit.strip() for unit in units
    ):
        raise ValueError("manifest column_units must align with column_names")
    with Path(data_path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != names:
            raise ValueError("CSV header does not exactly match manifest column_names")
        rows = list(reader)
    if not rows:
        raise ValueError("time-series dataset contains no rows")
    return payload, rows


def _trajectory_key(row: dict[str, str], group_columns: tuple[str, ...]) -> tuple[str, ...]:
    values = tuple(row[column].strip() for column in group_columns)
    if any(not value for value in values):
        raise ValueError("trajectory group values must be non-empty")
    return values


def run_timeseries_ode_discovery(
    manifest_path: str | Path,
    data_path: str | Path,
    *,
    window: int = 7,
    polynomial_degree: int = 3,
    max_candidates: int = 64,
    max_depth: int = 2,
    max_nodes: int = 4,
    seed: int = 42,
) -> TimeSeriesDiscoveryReport:
    """Discover bounded state-derivative expressions using group-disjoint splits.

    All trajectories must share one uniform sample interval. Candidate
    coefficients are fitted on training trajectories; validation trajectories
    select candidates; test trajectories are evaluated only after selection.
    """
    integrity = verify_dataset_manifest(manifest_path, data_path)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not isinstance(window, int) or isinstance(window, bool) or window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer of at least 3")
    if (
        not isinstance(polynomial_degree, int) or isinstance(polynomial_degree, bool)
        or polynomial_degree < 1 or polynomial_degree >= window - 1
    ):
        raise ValueError("polynomial_degree must leave at least one residual degree of freedom")
    if not 1 <= max_candidates <= 256 or not 1 <= max_depth <= 4 or not 1 <= max_nodes <= 31:
        raise ValueError("expression search limits are outside supported bounds")
    if not integrity.verified:
        raise ValueError("dataset integrity verification failed: " + ", ".join(integrity.errors))
    manifest, rows = _load_trajectory_table(manifest_path, data_path)
    names = manifest["column_names"]
    roles = manifest["column_roles"]
    quantities = manifest.get("column_quantities", names)
    time_index = roles.index("time")
    time_column = names[time_index]
    time_quantity = quantities[time_index]
    time_unit = manifest["column_units"][time_index]
    state_indices = [i for i, role in enumerate(roles) if role == "feature"]
    state_columns = tuple(names[i] for i in state_indices)
    state_quantities = tuple(quantities[i] for i in state_indices)
    if len(set(state_quantities)) != len(state_quantities):
        raise ValueError("state quantities must be unique")
    group_columns = tuple(name for name, role in zip(names, roles, strict=True) if role == "group")

    groups: dict[tuple[str, ...], list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(_trajectory_key(row, group_columns), []).append(index)
    if len(groups) < 3:
        raise ValueError("at least three independent trajectory groups are required")

    trajectories: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    intervals: list[float] = []
    for key, indices in groups.items():
        ordered = sorted(indices, key=lambda index: float(rows[index][time_column]))
        times = np.asarray([float(rows[i][time_column]) for i in ordered], dtype=float)
        states = np.asarray(
            [[float(rows[i][column]) for column in state_columns] for i in ordered],
            dtype=float,
        )
        if len(times) < window or not np.isfinite(times).all() or not np.isfinite(states).all():
            raise ValueError("each trajectory must have enough finite time/state samples")
        steps = np.diff(times)
        if np.any(steps <= 0):
            raise ValueError("time values must be strictly increasing within each trajectory")
        intervals.extend(steps.tolist())
        trajectories[key] = (np.asarray(ordered, dtype=int), times, states)
    dt = float(np.median(intervals))
    if not np.allclose(intervals, dt, rtol=1e-6, atol=max(1e-12, abs(dt) * 1e-9)):
        raise ValueError("all trajectories must use one uniform sampling interval")

    split = split_rows_by_provenance(manifest_path, data_path, seed=seed)
    split_sets = {
        "train": set(split.train_indices),
        "validation": set(split.validation_indices),
        "test": set(split.test_indices),
    }
    trajectory_partition: dict[tuple[str, ...], str] = {}
    for key, (indices, _, _) in trajectories.items():
        memberships = {name for name, selected in split_sets.items() if int(indices[0]) in selected}
        if len(memberships) != 1 or any(
            any(int(index) not in split_sets[name] for index in indices)
            for name in memberships
        ):
            raise ValueError("a trajectory was split across partitions; group metadata is insufficient")
        trajectory_partition[key] = memberships.pop()

    prepared: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    trajectory_counts: dict[str, int] = {}
    for partition in ("train", "validation", "test"):
        state_parts, derivative_parts, uncertainty_parts = [], [], []
        count = 0
        for key, (_, _, states) in trajectories.items():
            if trajectory_partition[key] != partition:
                continue
            derivative, uncertainty = estimate_derivatives_with_uncertainty(
                states, dt=dt, window=window, polynomial_degree=polynomial_degree
            )
            state_parts.append(states)
            derivative_parts.append(derivative)
            uncertainty_parts.append(uncertainty)
            count += 1
        if not state_parts:
            raise ValueError(f"{partition} partition contains no complete trajectories")
        prepared[partition] = (
            np.vstack(state_parts), np.vstack(derivative_parts), np.vstack(uncertainty_parts)
        )
        trajectory_counts[partition] = count

    train_states, train_derivatives, _ = prepared["train"]
    validation_states, validation_derivatives, _ = prepared["validation"]
    test_states, test_derivatives, test_uncertainty = prepared["test"]
    results: list[StateEquationResult] = []
    selected_fits: list[TreeFit] = []
    for state_index, quantity in enumerate(state_quantities):
        fits = search_expression_trees(
            train_states,
            train_derivatives[:, state_index],
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_candidates=max_candidates,
        )
        scored: list[tuple[float, TreeFit]] = []
        for fit in fits:
            prediction = fit.intercept + fit.scale * evaluate_expression(
                fit.feature, validation_states
            )
            score = float(np.sqrt(np.mean((validation_derivatives[:, state_index] - prediction) ** 2)))
            scored.append((score, fit))
        validation_score, selected = min(
            scored, key=lambda item: (item[0], item[1].feature.canonical())
        )
        test_prediction = selected.intercept + selected.scale * evaluate_expression(
            selected.feature, test_states
        )
        residual = test_derivatives[:, state_index] - test_prediction
        selected_fits.append(selected)
        results.append(StateEquationResult(
            state_quantity=quantity,
            expression=f"{selected.intercept:.12g} + {selected.scale:.12g}*({selected.feature.canonical()})",
            coefficient_intercept=selected.intercept,
            coefficient_scale=selected.scale,
            validation_rmse=validation_score,
            test_rmse=float(np.sqrt(np.mean(residual**2))),
            test_mae=float(np.mean(np.abs(residual))),
            mean_test_derivative_se=float(np.mean(test_uncertainty[:, state_index])),
        ))

    # Integrate the frozen vector field with RK4. For each held-out trajectory,
    # only its first observed state initializes the solver; subsequent measured
    # states are used solely as evaluation targets, never as solver inputs.
    def vector_field(state: np.ndarray) -> np.ndarray:
        matrix = state.reshape(1, -1)
        values = np.asarray([
            fit.intercept + fit.scale * evaluate_expression(fit.feature, matrix)[0]
            for fit in selected_fits
        ], dtype=float)
        if not np.isfinite(values).all():
            raise FloatingPointError("discovered vector field became non-finite")
        return values

    def rk4_step(state: np.ndarray, step: float) -> np.ndarray:
        k1 = vector_field(state)
        k2 = vector_field(state + 0.5 * step * k1)
        k3 = vector_field(state + 0.5 * step * k2)
        k4 = vector_field(state + step * k3)
        result = state + (step / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        if not np.isfinite(result).all():
            raise FloatingPointError("RK4 rollout became non-finite")
        return result

    rollout_errors: list[np.ndarray] = []
    rollout_count = 0
    for key, (_, _, observed_states) in trajectories.items():
        if trajectory_partition[key] != "test":
            continue
        predicted_states = np.empty_like(observed_states)
        predicted_states[0] = observed_states[0]
        for sample_index in range(1, len(observed_states)):
            predicted_states[sample_index] = rk4_step(predicted_states[sample_index - 1], dt)
        rollout_errors.append(predicted_states[1:] - observed_states[1:])
        rollout_count += 1
    if not rollout_errors:
        raise ValueError("test partition contains no trajectories for rollout evaluation")
    rollout_residual = np.vstack(rollout_errors)
    rollout_rmse = float(np.sqrt(np.mean(np.square(rollout_residual))))
    rollout_mae = float(np.mean(np.abs(rollout_residual)))

    split_payload = {
        "train": list(split.train_indices), "validation": list(split.validation_indices),
        "test": list(split.test_indices), "seed": seed,
        "trajectory_membership": sorted(
            (list(key), trajectory_partition[key]) for key in trajectories
        ),
    }
    split_hash = hashlib.sha256(
        json.dumps(split_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return TimeSeriesDiscoveryReport(
        dataset_id=integrity.dataset_id,
        manifest_sha256=split.manifest_sha256,
        data_sha256=integrity.actual_sha256,
        split_sha256=split_hash,
        time_quantity=time_quantity,
        time_unit=time_unit,
        state_quantities=state_quantities,
        trajectory_group_columns=group_columns,
        train_trajectories=trajectory_counts["train"],
        validation_trajectories=trajectory_counts["validation"],
        test_trajectories=trajectory_counts["test"],
        test_rollout_trajectories=rollout_count,
        test_rollout_rmse=rollout_rmse,
        test_rollout_mae=rollout_mae,
        sample_interval=dt,
        derivative_method=f"local polynomial least squares (window={window}, degree={polynomial_degree})",
        equations=tuple(results),
        selection_rule="fit coefficients on training trajectories; select each state equation on validation trajectories; evaluate test trajectories once",
        limitations=(
            "Held-out rollout uses only each test trajectory's initial state as input; later samples are evaluation targets.",
            "RK4 rollout error is sensitive to sampling interval, derivative noise, and accumulated model error.",
            "Derivative standard errors are conditional local-regression estimates, not calibrated uncertainty intervals.",
            "Only the bounded expression grammar and optimizer in expression_tree.py are searched.",
            "Uniform sampling and a common time interval across trajectories are required.",
            "Group-disjoint splitting cannot prove independent data collection or laboratory replication.",
            "SI dimensional consistency is not yet enforced for discovered equations.",
        ),
    )
