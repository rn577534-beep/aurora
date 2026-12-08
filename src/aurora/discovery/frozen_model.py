"""Safe, versioned serialization and replay for discovered vector fields.

Frozen artifacts contain only JSON data and allowlisted expression AST nodes.
They are integrity-protected, not cryptographically signed or authenticated.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aurora.discovery.expression_tree import Expression, evaluate_expression

SCHEMA_VERSION = 1
MAX_ARTIFACT_BYTES = 2_000_000
MAX_STATES = 8
MAX_FEATURES = 8
MAX_AST_NODES = 64
_TOKEN = re.compile(
    r"exp\(-x\^2\)|x[0-9]+|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[A-Za-z_]+|[()+*]"
)


def _canonical_json(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _encode_expression(node: Expression) -> dict[str, Any]:
    result: dict[str, Any] = {"op": node.op}
    if node.op == "variable":
        result["index"] = node.index
    elif node.op == "constant":
        result["value"] = float(node.value)
    else:
        result["children"] = [_encode_expression(child) for child in node.children]
    return result


def _decode_expression(payload: Any, *, depth: int = 0, budget: list[int] | None = None) -> Expression:
    if budget is None:
        budget = [0]
    budget[0] += 1
    if depth > 16 or budget[0] > MAX_AST_NODES or not isinstance(payload, dict):
        raise ValueError("frozen expression exceeds structural limits")
    op = payload.get("op")
    if op == "variable":
        if set(payload) != {"op", "index"} or type(payload["index"]) is not int:
            raise ValueError("invalid frozen variable node")
        return Expression("variable", index=payload["index"])
    if op == "constant":
        if set(payload) != {"op", "value"} or type(payload["value"]) not in (int, float):
            raise ValueError("invalid frozen constant node")
        value = float(payload["value"])
        if not math.isfinite(value):
            raise ValueError("frozen constants must be finite")
        return Expression("constant", value=value)
    if op not in {"add", "multiply", "sin", "cos", "tanh", "exp_neg_square"}:
        raise ValueError("frozen artifact contains a non-allowlisted operation")
    if set(payload) != {"op", "children"} or not isinstance(payload["children"], list):
        raise ValueError("invalid frozen operator node")
    children = tuple(
        _decode_expression(child, depth=depth + 1, budget=budget)
        for child in payload["children"]
    )
    return Expression(op, children)


def _parse_canonical(source: str) -> Expression:
    """Parse the project's canonical expression notation without eval."""
    tokens = _TOKEN.findall(source)
    if "".join(tokens).replace(" ", "") != source.replace(" ", ""):
        raise ValueError("unsupported expression notation in discovery report")
    position = 0

    def take(expected: str | None = None) -> str:
        nonlocal position
        if position >= len(tokens):
            raise ValueError("unexpected end of expression")
        token = tokens[position]
        if expected is not None and token != expected:
            raise ValueError("malformed canonical expression")
        position += 1
        return token

    def parse() -> Expression:
        token = take()
        if token.startswith("x") and token[1:].isdigit():
            return Expression("variable", index=int(token[1:]))
        if token == "exp(-x^2)":
            take("(")
            child = parse()
            take(")")
            return Expression("exp_neg_square", (child,))
        if token in {"sin", "cos", "tanh"}:
            take("(")
            child = parse()
            take(")")
            return Expression(token, (child,))
        if token == "(":
            left = parse()
            operator = take()
            if operator not in {"+", "*"}:
                raise ValueError("unsupported canonical binary operator")
            right = parse()
            take(")")
            return Expression("add" if operator == "+" else "multiply", (left, right))
        try:
            value = float(token)
        except ValueError as error:
            raise ValueError("unsupported canonical expression token") from error
        return Expression("constant", value=value)

    expression = parse()
    if position != len(tokens):
        raise ValueError("trailing tokens in canonical expression")
    return expression


def _fingerprint(payload: dict[str, Any]) -> str:
    body = {key: value for key, value in payload.items() if key != "fingerprint"}
    return hashlib.sha256(_canonical_json(body)).hexdigest()


def freeze_timeseries_report(
    report: Any, *, algorithm_version: str = "aurora-timeseries-v1"
) -> dict[str, Any]:
    """Create a portable frozen artifact from a TimeSeriesDiscoveryReport."""
    if not isinstance(algorithm_version, str) or not algorithm_version.strip():
        raise ValueError("algorithm_version must be a non-empty string")
    equations = []
    for equation in report.equations:
        if len(equation.feature_expressions) != len(equation.coefficients):
            raise ValueError("equation features and coefficients are misaligned")
        equations.append({
            "state_quantity": equation.state_quantity,
            "features": [_encode_expression(_parse_canonical(item))
                         for item in equation.feature_expressions],
            "coefficients": [float(value) for value in equation.coefficients],
            "coefficient_dimensions": list(equation.coefficient_dimensions),
        })
    state_count = len(report.state_quantities)
    if not 1 <= state_count <= MAX_STATES or len(equations) != state_count:
        raise ValueError("discovery report has an unsupported state schema")
    if len(report.state_units) != state_count or len(report.state_dimensions) != state_count:
        raise ValueError("discovery report state metadata is misaligned")
    for digest in (report.manifest_sha256, report.data_sha256, report.split_sha256):
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("source and split hashes must be lowercase SHA-256 digests")
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "algorithm_version": algorithm_version,
        "source": {
            "dataset_id": report.dataset_id,
            "manifest_sha256": report.manifest_sha256,
            "data_sha256": report.data_sha256,
            "split_sha256": report.split_sha256,
        },
        "time": {"quantity": report.time_quantity, "unit": report.time_unit},
        "states": [{
            "quantity": quantity, "unit": unit, "dimension": dimension,
        } for quantity, unit, dimension in zip(
            report.state_quantities, report.state_units, report.state_dimensions, strict=True
        )],
        "equations": equations,
        "discovery": {
            "selection_rule": report.selection_rule,
            "joint_validation_score": float(report.joint_validation_score),
            "candidate_feature_count": int(report.candidate_feature_count),
            "derivative_method": report.derivative_method,
            "split_seed": int(report.split_seed),
            "search_configuration": dict(report.search_configuration),
        },
    }
    encoded = _canonical_json(payload)
    if len(encoded) > MAX_ARTIFACT_BYTES:
        raise ValueError("frozen model artifact exceeds size limit")
    payload["fingerprint"] = _fingerprint(payload)
    validate_frozen_model(payload)
    return payload


def validate_frozen_model(payload: Any) -> dict[str, Any]:
    """Validate schema, bounds, expression trees and artifact fingerprint."""
    if (not isinstance(payload, dict) or type(payload.get("schema_version")) is not int
            or payload.get("schema_version") != SCHEMA_VERSION):
        raise ValueError("unsupported frozen model schema")
    if len(_canonical_json(payload)) > MAX_ARTIFACT_BYTES + 256:
        raise ValueError("frozen model artifact exceeds size limit")
    if set(payload) != {
        "schema_version", "algorithm_version", "source", "time", "states",
        "equations", "discovery", "fingerprint",
    }:
        raise ValueError("frozen model has missing or unexpected top-level fields")
    if not isinstance(payload["fingerprint"], str) or not re.fullmatch(
        r"[0-9a-f]{64}", payload["fingerprint"]
    ) or _fingerprint(payload) != payload["fingerprint"]:
        raise ValueError("frozen model fingerprint mismatch (artifact modified or corrupted)")
    if not isinstance(payload["algorithm_version"], str) or not payload["algorithm_version"].strip():
        raise ValueError("invalid frozen model algorithm version")
    source = payload["source"]
    if not isinstance(source, dict) or set(source) != {
        "dataset_id", "manifest_sha256", "data_sha256", "split_sha256"
    }:
        raise ValueError("invalid frozen model source metadata")
    if not isinstance(source["dataset_id"], str) or not source["dataset_id"].strip():
        raise ValueError("invalid frozen model source dataset ID")
    for key in ("manifest_sha256", "data_sha256", "split_sha256"):
        if not isinstance(source[key], str) or not re.fullmatch(r"[0-9a-f]{64}", source[key]):
            raise ValueError("invalid frozen model source digest")
    time = payload["time"]
    if (not isinstance(time, dict) or set(time) != {"quantity", "unit"}
            or any(not isinstance(item, str) or not item for item in time.values())):
        raise ValueError("invalid frozen model time metadata")
    discovery = payload["discovery"]
    config = discovery.get("search_configuration") if isinstance(discovery, dict) else None
    if (not isinstance(discovery, dict) or set(discovery) != {
            "selection_rule", "joint_validation_score", "candidate_feature_count",
            "derivative_method", "split_seed", "search_configuration"
        } or not isinstance(discovery["selection_rule"], str)
        or not isinstance(discovery["derivative_method"], str)
        or type(discovery["candidate_feature_count"]) is not int
        or not 1 <= discovery["candidate_feature_count"] <= 256
        or type(discovery["split_seed"]) is not int
        or not isinstance(config, dict)
        or set(config) != {
            "window", "polynomial_degree", "max_candidates", "max_depth", "max_nodes"
        }
        or any(type(value) is not int for value in config.values())
        or not 3 <= config["window"] <= 101 or config["window"] % 2 == 0
        or not 1 <= config["polynomial_degree"] < config["window"] - 1
        or not 1 <= config["max_candidates"] <= 256
        or not 1 <= config["max_depth"] <= 4
        or not 1 <= config["max_nodes"] <= 31
        or type(discovery["joint_validation_score"]) not in (int, float)
        or not math.isfinite(discovery["joint_validation_score"])
        or discovery["joint_validation_score"] < 0):
        raise ValueError("invalid frozen model discovery metadata")
    states = payload["states"]
    equations = payload["equations"]
    if not isinstance(states, list) or not 1 <= len(states) <= MAX_STATES:
        raise ValueError("invalid frozen model state schema")
    if not isinstance(equations, list) or len(equations) != len(states):
        raise ValueError("frozen model equation count does not match state count")
    for state, equation in zip(states, equations, strict=True):
        if (not isinstance(state, dict) or set(state) != {"quantity", "unit", "dimension"}
                or any(not isinstance(item, str) or not item for item in state.values())):
            raise ValueError("invalid frozen state metadata")
        if (not isinstance(equation, dict) or set(equation) != {
            "state_quantity", "features", "coefficients", "coefficient_dimensions"
        } or equation["state_quantity"] != state["quantity"]):
            raise ValueError("invalid frozen equation schema")
        features, coefficients, dimensions = (
            equation["features"], equation["coefficients"], equation["coefficient_dimensions"]
        )
        if (not isinstance(features, list) or not 1 <= len(features) <= MAX_FEATURES
                or not isinstance(coefficients, list) or len(coefficients) != len(features)
                or not isinstance(dimensions, list) or len(dimensions) != len(features)):
            raise ValueError("frozen equation feature/coefficient schema is misaligned")
        for feature in features:
            tree = _decode_expression(feature)
            stack = [tree]
            while stack:
                node = stack.pop()
                if node.op == "variable" and (node.index is None or node.index >= len(states)):
                    raise ValueError("frozen expression references an unavailable state variable")
                stack.extend(node.children)
        if any(type(value) not in (int, float) or not math.isfinite(value)
               for value in coefficients):
            raise ValueError("frozen coefficients must be finite numbers")
        if any(not isinstance(item, str) for item in dimensions):
            raise ValueError("frozen coefficient dimensions must be strings")
    return payload


def write_frozen_model(path: str | Path, payload: dict[str, Any]) -> str:
    """Validate and write a canonical JSON artifact; return its fingerprint."""
    model = validate_frozen_model(payload)
    destination = Path(path)
    destination.write_bytes(_canonical_json(model) + b"\n")
    return model["fingerprint"]


def load_frozen_model(path: str | Path) -> dict[str, Any]:
    """Load a bounded JSON artifact and verify its fingerprint before use."""
    source = Path(path)
    if source.stat().st_size > MAX_ARTIFACT_BYTES + 128:
        raise ValueError("frozen model artifact exceeds size limit")
    payload = json.loads(source.read_text(encoding="utf-8"))
    return validate_frozen_model(payload)


def evaluate_frozen_model(
    payload: dict[str, Any], states: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Replay the frozen vector field without fitting or changing coefficients."""
    model = validate_frozen_model(payload)
    values = np.asarray(states, dtype=float)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != len(model["states"]):
        raise ValueError("replay states do not match the frozen model schema")
    if not np.isfinite(values).all():
        raise ValueError("replay states must be finite")
    columns = []
    for equation in model["equations"]:
        prediction = np.zeros(values.shape[0], dtype=float)
        for feature_payload, coefficient in zip(
            equation["features"], equation["coefficients"], strict=True
        ):
            feature = _decode_expression(feature_payload)
            prediction += float(coefficient) * evaluate_expression(feature, values)
        if not np.isfinite(prediction).all():
            raise FloatingPointError("frozen model replay became non-finite")
        columns.append(prediction)
    return np.column_stack(columns)


def audit_frozen_model_dataset_independence(
    payload: dict[str, Any],
    source_manifest_path: str | Path,
    source_csv_path: str | Path,
    target_manifest_path: str | Path,
    target_csv_path: str | Path,
):
    """Audit a candidate external dataset against the model's exact source files.

    A clean metadata audit is not proof of independent collection. The returned
    report deliberately preserves that uncertainty.
    """
    model = validate_frozen_model(payload)
    from aurora.datasets.independence import audit_dataset_independence
    from aurora.datasets.manifest import verify_dataset_manifest

    source_integrity = verify_dataset_manifest(source_manifest_path, source_csv_path)
    if not source_integrity.verified:
        raise ValueError("frozen model source files failed integrity verification")
    manifest_digest = hashlib.sha256(
        Path(source_manifest_path).read_bytes()
    ).hexdigest()
    if (manifest_digest != model["source"]["manifest_sha256"]
            or source_integrity.actual_sha256 != model["source"]["data_sha256"]):
        raise ValueError("provided source files do not match the frozen model provenance")
    return audit_dataset_independence(
        source_manifest_path, source_csv_path, target_manifest_path, target_csv_path
    )


def evaluate_frozen_model_on_independent_data(
    payload: dict[str, Any],
    source_manifest_path: str | Path,
    source_csv_path: str | Path,
    target_manifest_path: str | Path,
    target_csv_path: str | Path,
) -> dict[str, Any]:
    """Audit and score a frozen vector field directly from a new dataset.

    Target states and derivatives are read from the audited CSV itself, so the
    scored observations cannot accidentally be substituted from another file.
    Derivative estimates use the frozen model's recorded window configuration.
    """
    model = validate_frozen_model(payload)
    audit = audit_frozen_model_dataset_independence(
        model, source_manifest_path, source_csv_path, target_manifest_path, target_csv_path
    )
    if audit.status == "dependent_or_overlapping" or audit.reasons:
        raise ValueError("target dataset has blocking provenance or sample-overlap findings")

    from aurora.datasets.evidence import audit_experimental_evidence
    from aurora.datasets.manifest import verify_dataset_manifest
    from aurora.discovery.noisy_data import estimate_derivatives_with_uncertainty_at_times
    from aurora.discovery.timeseries import _load_trajectory_table
    from aurora.units import get_unit, normalize_to_si

    target_integrity = verify_dataset_manifest(target_manifest_path, target_csv_path)
    target_manifest_sha256 = hashlib.sha256(
        Path(target_manifest_path).read_bytes()
    ).hexdigest()
    source_evidence = audit_experimental_evidence(source_manifest_path, source_csv_path)
    target_evidence = audit_experimental_evidence(target_manifest_path, target_csv_path)
    manifest, rows = _load_trajectory_table(target_manifest_path, target_csv_path)
    names = manifest["column_names"]
    roles = manifest["column_roles"]
    quantities = manifest.get("column_quantities", names)
    units = manifest["column_units"]
    time_index = roles.index("time")
    if quantities[time_index] != model["time"]["quantity"]:
        raise ValueError("target time quantity does not match frozen model")
    if get_unit(units[time_index]).dimension != get_unit(model["time"]["unit"]).dimension:
        raise ValueError("target time dimension does not match frozen model")
    state_indices = [index for index, role in enumerate(roles) if role == "feature"]
    target_quantities = tuple(quantities[index] for index in state_indices)
    frozen_quantities = tuple(state["quantity"] for state in model["states"])
    if target_quantities != frozen_quantities:
        raise ValueError("target state quantities/order do not match frozen model")
    for index, state in zip(state_indices, model["states"], strict=True):
        if repr(get_unit(units[index]).dimension.exponents) != state["dimension"]:
            raise ValueError("target state dimension does not match frozen model")

    uncertainty_columns = manifest.get("measurement_uncertainty_columns", {})
    uncertainty_indices: list[int | None] = []
    for state_index, state in zip(state_indices, model["states"], strict=True):
        column_name = uncertainty_columns.get(state["quantity"])
        if column_name is None:
            uncertainty_indices.append(None)
            continue
        uncertainty_index = names.index(column_name)
        if get_unit(units[uncertainty_index]).dimension != get_unit(units[state_index]).dimension:
            raise ValueError("measurement uncertainty units must match their state quantity")
        uncertainty_indices.append(uncertainty_index)

    group_columns = tuple(
        name for name, role in zip(names, roles, strict=True) if role == "group"
    )
    if not group_columns:
        raise ValueError("independent replay requires declared trajectory group columns")
    groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        key = tuple(row[column].strip() for column in group_columns)
        if any(not value for value in key):
            raise ValueError("target trajectory group values must be non-empty")
        groups.setdefault(key, []).append(row)
    if not groups:
        raise ValueError("target dataset contains no trajectory groups")

    config = model["discovery"]["search_configuration"]
    state_parts: list[np.ndarray] = []
    derivative_parts: list[np.ndarray] = []
    rollout_trajectories: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for group_rows in groups.values():
        ordered = sorted(group_rows, key=lambda row: float(row[names[time_index]]))
        times = np.asarray(normalize_to_si(
            np.asarray([float(row[names[time_index]]) for row in ordered], dtype=float),
            unit=units[time_index],
        ), dtype=float)
        raw_states = np.asarray(
            [[float(row[names[index]]) for index in state_indices] for row in ordered],
            dtype=float,
        )
        states = np.column_stack([
            normalize_to_si(raw_states[:, column_index], unit=units[index])
            for column_index, index in enumerate(state_indices)
        ])
        if (len(times) < config["window"] or not np.isfinite(times).all()
                or not np.isfinite(states).all() or np.any(np.diff(times) <= 0)):
            raise ValueError("target trajectories need enough finite samples and increasing times")
        derivatives, _ = estimate_derivatives_with_uncertainty_at_times(
            states, times, window=config["window"],
            polynomial_degree=config["polynomial_degree"],
        )
        state_parts.append(states)
        derivative_parts.append(derivatives)
        sigma_columns = []
        for uncertainty_index in uncertainty_indices:
            if uncertainty_index is None:
                sigma_columns.append(np.full(len(ordered), np.nan))
                continue
            raw_sigma = np.asarray(
                [float(row[names[uncertainty_index]]) for row in ordered], dtype=float
            )
            sigma = np.asarray(
                normalize_to_si(raw_sigma, unit=units[uncertainty_index]), dtype=float
            )
            if not np.isfinite(sigma).all() or np.any(sigma <= 0):
                raise ValueError("measurement standard deviations must be finite and positive")
            sigma_columns.append(sigma)
        state_sigma = np.column_stack(sigma_columns)
        rollout_trajectories.append((times, states, state_sigma))

    target_states = np.vstack(state_parts)
    observed_derivatives = np.vstack(derivative_parts)
    predicted_derivatives = evaluate_frozen_model(model, target_states)
    residual = predicted_derivatives - observed_derivatives

    compiled_equations = [
        tuple(
            (_decode_expression(feature), float(coefficient))
            for feature, coefficient in zip(
                equation["features"], equation["coefficients"], strict=True
            )
        )
        for equation in model["equations"]
    ]

    def vector_field(state: np.ndarray) -> np.ndarray:
        matrix = state.reshape(1, -1)
        result = np.asarray([
            sum(coefficient * evaluate_expression(tree, matrix)[0]
                for tree, coefficient in equation)
            for equation in compiled_equations
        ], dtype=float)
        if not np.isfinite(result).all():
            raise FloatingPointError("frozen model external vector field became non-finite")
        return result

    rollout_errors = []
    rollout_sigma_parts = []
    for times, observed_states, state_sigma in rollout_trajectories:
        predicted_states = np.empty_like(observed_states)
        predicted_states[0] = observed_states[0]
        for sample_index in range(1, len(times)):
            step = float(times[sample_index] - times[sample_index - 1])
            current = predicted_states[sample_index - 1]
            k1 = vector_field(current)
            k2 = vector_field(current + 0.5 * step * k1)
            k3 = vector_field(current + 0.5 * step * k2)
            k4 = vector_field(current + step * k3)
            predicted_states[sample_index] = current + (step / 6.0) * (
                k1 + 2 * k2 + 2 * k3 + k4
            )
        if not np.isfinite(predicted_states).all():
            raise FloatingPointError("frozen model external RK4 rollout became non-finite")
        rollout_errors.append(predicted_states[1:] - observed_states[1:])
        rollout_sigma_parts.append(state_sigma[1:])
    rollout_residual = np.vstack(rollout_errors)
    measurement_standardized_rmse: dict[str, float] = {}
    measurement_coverage_95: dict[str, float] = {}
    if any(index is not None for index in uncertainty_indices):
        rollout_sigma = np.vstack(rollout_sigma_parts)
        for state_index, state in enumerate(model["states"]):
            sigma = rollout_sigma[:, state_index]
            if np.isfinite(sigma).all():
                standardized = rollout_residual[:, state_index] / sigma
                measurement_standardized_rmse[state["quantity"]] = float(
                    np.sqrt(np.mean(np.square(standardized)))
                )
                measurement_coverage_95[state["quantity"]] = float(
                    np.mean(np.abs(standardized) <= 1.96)
                )
    derivative_scales = np.maximum(
        np.std(observed_derivatives, axis=0), np.finfo(float).eps
    )
    state_scales = np.maximum(np.std(target_states, axis=0), np.finfo(float).eps)
    normalized_derivative_rmse = (
        np.sqrt(np.mean(np.square(residual), axis=0)) / derivative_scales
    )
    normalized_rollout_rmse = (
        np.sqrt(np.mean(np.square(rollout_residual), axis=0)) / state_scales
    )
    return {
        "model_fingerprint": model["fingerprint"],
        "source_dataset_id": model["source"]["dataset_id"],
        "target_dataset_id": audit.target_dataset_id,
        "target_manifest_sha256": target_manifest_sha256,
        "target_data_sha256": target_integrity.actual_sha256,
        "source_evidence_readiness": source_evidence.to_dict(),
        "target_evidence_readiness": target_evidence.to_dict(),
        "observations": int(target_states.shape[0]),
        "trajectories": len(groups),
        "rmse_by_state": np.sqrt(np.mean(np.square(residual), axis=0)).tolist(),
        "mae_by_state": np.mean(np.abs(residual), axis=0).tolist(),
        "normalized_derivative_rmse_by_state": normalized_derivative_rmse.tolist(),
        "rollout_rmse_by_state": np.sqrt(np.mean(np.square(rollout_residual), axis=0)).tolist(),
        "normalized_rollout_rmse_by_state": normalized_rollout_rmse.tolist(),
        "rollout_rmse": float(np.sqrt(np.mean(np.square(rollout_residual)))),
        "rollout_mae": float(np.mean(np.abs(rollout_residual))),
        "measurement_uncertainty_kind": (
            "standard_deviation" if any(index is not None for index in uncertainty_indices) else None
        ),
        "measurement_standardized_rollout_rmse_by_state": measurement_standardized_rmse,
        "rollout_residual_within_1_96_measurement_sigma_by_state": measurement_coverage_95,
        "model_uncertainty_estimated": False,
        "independence_audit_status": audit.status,
        "independent_holdout_verified": bool(audit.safe_for_independent_holdout),
        "independence_warnings": list(audit.warnings),
        "refitted": False,
    }
