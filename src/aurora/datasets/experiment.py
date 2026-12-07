"""End-to-end leakage-resistant train/validation/test baseline experiments."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from aurora.datasets.cross_dataset import _manifest, _read_numeric_csv
from aurora.datasets.manifest import verify_dataset_manifest
from aurora.datasets.splitting import split_rows_by_provenance


@dataclass(frozen=True)
class ValidationCandidate:
    alpha: float
    validation_rmse: float


@dataclass(frozen=True)
class ProvenanceLinearExperimentReport:
    experiment_id: str
    dataset_id: str
    manifest_sha256: str
    data_sha256: str
    split_sha256: str
    split_seed: int
    split_fractions: tuple[tuple[str, float], ...]
    group_columns: tuple[str, ...]
    feature_quantities: tuple[str, ...]
    target_quantity: str
    train_rows: int
    validation_rows: int
    test_rows: int
    train_groups: int
    validation_groups: int
    test_groups: int
    validation_candidates: tuple[ValidationCandidate, ...]
    selected_alpha: float
    coefficients: tuple[float, ...]
    intercept: float
    test_rmse: float
    test_mae: float
    test_r2: float | None
    test_evaluated_once_after_selection: bool
    refitted_on_validation: bool
    refitted_on_test: bool
    model_sha256: str
    experiment_sha256: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FrozenLinearModel:
    """Portable, hash-verified parameters for replaying a selected linear model."""

    schema_version: int
    feature_quantities: tuple[str, ...]
    target_quantity: str
    selected_alpha: float
    coefficients: tuple[float, ...]
    intercept: float
    model_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "feature_quantities": list(self.feature_quantities),
            "target_quantity": self.target_quantity,
            "selected_alpha": self.selected_alpha,
            "coefficients": list(self.coefficients),
            "intercept": self.intercept,
            "model_sha256": self.model_sha256,
        }


def _model_digest(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def frozen_model_from_report(
    report: ProvenanceLinearExperimentReport,
) -> FrozenLinearModel:
    """Create a replay artifact and verify it matches the report's model fingerprint."""
    payload: dict[str, object] = {
        "feature_quantities": list(report.feature_quantities),
        "target_quantity": report.target_quantity,
        "selected_alpha": report.selected_alpha,
        "coefficients": list(report.coefficients),
        "intercept": report.intercept,
    }
    digest = _model_digest(payload)
    if digest != report.model_sha256:
        raise ValueError("report model fingerprint does not match its parameters")
    if len(report.feature_quantities) != len(report.coefficients):
        raise ValueError("report feature and coefficient counts differ")
    return FrozenLinearModel(
        schema_version=1,
        feature_quantities=report.feature_quantities,
        target_quantity=report.target_quantity,
        selected_alpha=report.selected_alpha,
        coefficients=report.coefficients,
        intercept=report.intercept,
        model_sha256=digest,
    )


def _validated_model_payload(model: FrozenLinearModel) -> dict[str, object]:
    """Validate in-memory model objects before saving or executing predictions."""
    if (
        isinstance(model.schema_version, bool)
        or model.schema_version != 1
        or not model.feature_quantities
        or any(not isinstance(item, str) or not item for item in model.feature_quantities)
        or not isinstance(model.target_quantity, str)
        or not model.target_quantity
        or len(model.feature_quantities) != len(model.coefficients)
    ):
        raise ValueError("frozen model metadata or schema is invalid")
    numeric = [model.selected_alpha, model.intercept, *model.coefficients]
    if any(not math.isfinite(value) for value in numeric) or model.selected_alpha < 0:
        raise ValueError("frozen model contains invalid numeric parameters")
    payload = model.to_dict()
    digest_payload = {
        "feature_quantities": payload["feature_quantities"],
        "target_quantity": payload["target_quantity"],
        "selected_alpha": payload["selected_alpha"],
        "coefficients": payload["coefficients"],
        "intercept": payload["intercept"],
    }
    if _model_digest(digest_payload) != model.model_sha256:
        raise ValueError("frozen model fingerprint verification failed")
    return payload


def save_frozen_linear_model(
    model: FrozenLinearModel, path: str | Path
) -> Path:
    """Write a portable JSON artifact; no pickle or executable payload is used."""
    payload = _validated_model_payload(model)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + chr(10),
        encoding="utf-8",
    )
    return output


def load_frozen_linear_model(path: str | Path) -> FrozenLinearModel:
    """Load a JSON model only when its schema, values, and SHA-256 all verify."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {
        "schema_version", "feature_quantities", "target_quantity",
        "selected_alpha", "coefficients", "intercept", "model_sha256",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("frozen model artifact has an unexpected schema")
    if (
        isinstance(payload["schema_version"], bool)
        or not isinstance(payload["schema_version"], int)
        or payload["schema_version"] != 1
    ):
        raise ValueError("unsupported frozen model schema version")
    features = payload["feature_quantities"]
    coefficients = payload["coefficients"]
    if (
        not isinstance(features, list) or not features
        or any(not isinstance(item, str) or not item for item in features)
        or not isinstance(coefficients, list) or len(coefficients) != len(features)
        or not isinstance(payload["target_quantity"], str)
        or not payload["target_quantity"]
    ):
        raise ValueError("frozen model feature/target metadata is invalid")
    numeric = [payload["selected_alpha"], payload["intercept"], *coefficients]
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in numeric
    ) or payload["selected_alpha"] < 0:
        raise ValueError("frozen model contains invalid numeric parameters")
    if not isinstance(payload["model_sha256"], str) or len(payload["model_sha256"]) != 64:
        raise ValueError("frozen model fingerprint is malformed")
    digest_payload = {
        "feature_quantities": features,
        "target_quantity": payload["target_quantity"],
        "selected_alpha": payload["selected_alpha"],
        "coefficients": coefficients,
        "intercept": payload["intercept"],
    }
    if _model_digest(digest_payload) != payload["model_sha256"]:
        raise ValueError("frozen model fingerprint verification failed")
    return FrozenLinearModel(
        schema_version=1,
        feature_quantities=tuple(features),
        target_quantity=payload["target_quantity"],
        selected_alpha=float(payload["selected_alpha"]),
        coefficients=tuple(float(value) for value in coefficients),
        intercept=float(payload["intercept"]),
        model_sha256=payload["model_sha256"],
    )


def predict_frozen_linear_model(
    model: FrozenLinearModel, features: np.ndarray
) -> np.ndarray:
    """Replay a frozen model on finite rows in the declared feature order."""
    if (
        features.ndim != 2
        or features.shape[1] != len(model.coefficients)
        or not np.isfinite(features).all()
    ):
        raise ValueError("features must be a finite matrix with the declared column count")
    _validated_model_payload(model)
    return model.intercept + features @ np.asarray(model.coefficients, dtype=float)


def _fit_ridge(
    features: np.ndarray, targets: np.ndarray, alpha: float
) -> tuple[np.ndarray, float]:
    """Fit standardized ridge on training rows and return raw-unit coefficients."""
    means = np.mean(features, axis=0)
    scales = np.std(features, axis=0)
    scales[scales <= np.finfo(float).eps] = 1.0
    standardized = (features - means) / scales
    design = np.column_stack((np.ones(standardized.shape[0]), standardized))
    if alpha == 0.0:
        fitted, _, _, _ = np.linalg.lstsq(design, targets, rcond=None)
    else:
        penalty = np.eye(design.shape[1], dtype=float) * alpha
        penalty[0, 0] = 0.0
        lhs = design.T @ design + penalty
        rhs = design.T @ targets
        try:
            fitted = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            regularizer = np.sqrt(alpha) * np.diag(
                [0.0] + [1.0] * features.shape[1]
            )
            fitted, _, _, _ = np.linalg.lstsq(
                np.vstack((design, regularizer)),
                np.concatenate((targets, np.zeros(features.shape[1] + 1))),
                rcond=None,
            )
    coefficients = fitted[1:] / scales
    intercept = float(fitted[0] - means @ coefficients)
    return coefficients, intercept


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def run_provenance_linear_experiment(
    manifest_path: str | Path,
    data_path: str | Path,
    *,
    experiment_id: str,
    alpha_grid: tuple[float, ...] = (0.0, 0.001, 0.01, 0.1, 1.0, 10.0),
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> ProvenanceLinearExperimentReport:
    """Select ridge regularization on validation, then evaluate the frozen model once."""
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("experiment_id must be a non-empty string")
    if not isinstance(alpha_grid, tuple) or not alpha_grid:
        raise ValueError("alpha_grid must be a non-empty tuple")
    if any(
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or alpha < 0
        for alpha in alpha_grid
    ):
        raise ValueError("alpha_grid values must be finite non-negative numbers")
    if len(set(alpha_grid)) != len(alpha_grid):
        raise ValueError("alpha_grid values must be unique")

    integrity = verify_dataset_manifest(manifest_path, data_path)
    if not integrity.verified:
        raise ValueError(
            "dataset integrity verification failed: " + ", ".join(integrity.errors)
        )
    manifest = _manifest(manifest_path)
    names = manifest["column_names"]
    roles = manifest["column_roles"]
    quantities = manifest["column_quantities"]
    if not all(isinstance(value, list) for value in (names, roles, quantities)):
        raise ValueError("manifest must declare column_names, column_roles and column_quantities")
    target_quantities = [
        quantity for quantity, role in zip(quantities, roles, strict=True)
        if role == "target"
    ]
    if len(target_quantities) != 1:
        raise ValueError("experiment requires exactly one declared target quantity")

    split = split_rows_by_provenance(
        manifest_path,
        data_path,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    features, targets = _read_numeric_csv(data_path, names, roles, quantities)
    train_index = np.asarray(split.train_indices, dtype=int)
    validation_index = np.asarray(split.validation_indices, dtype=int)
    test_index = np.asarray(split.test_indices, dtype=int)
    if min(len(train_index), len(validation_index), len(test_index)) < 1:
        raise ValueError("all three partitions must contain at least one row")

    train_x, train_y = features[train_index], targets[train_index]
    validation_x, validation_y = features[validation_index], targets[validation_index]
    test_x, test_y = features[test_index], targets[test_index]

    candidates: list[ValidationCandidate] = []
    fitted_models: list[tuple[float, np.ndarray, float]] = []
    for alpha in sorted(alpha_grid):
        coefficients, intercept = _fit_ridge(train_x, train_y, float(alpha))
        validation_prediction = intercept + validation_x @ coefficients
        score = _rmse(validation_y, validation_prediction)
        candidates.append(ValidationCandidate(float(alpha), score))
        fitted_models.append((float(alpha), coefficients, intercept))

    selected_index = min(
        range(len(candidates)),
        key=lambda index: (candidates[index].validation_rmse, candidates[index].alpha),
    )
    selected_alpha, coefficients, intercept = fitted_models[selected_index]

    # The test arrays are first used here, after all model-selection decisions are frozen.
    test_prediction = intercept + test_x @ coefficients
    residual = test_y - test_prediction
    test_rmse = _rmse(test_y, test_prediction)
    test_mae = float(np.mean(np.abs(residual)))
    total = float(np.sum((test_y - np.mean(test_y)) ** 2))
    test_r2 = (
        None
        if total <= np.finfo(float).eps
        else float(1.0 - np.sum(residual ** 2) / total)
    )

    split_payload = {
        "train_indices": list(split.train_indices),
        "validation_indices": list(split.validation_indices),
        "test_indices": list(split.test_indices),
        "group_columns": list(split.group_columns),
        "seed": seed,
        "fractions": list(split.fractions),
    }
    split_sha256 = hashlib.sha256(
        json.dumps(split_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    feature_pairs = [
        (quantity, name)
        for name, role, quantity in zip(names, roles, quantities, strict=True)
        if role == "feature"
    ]
    feature_quantities = tuple(quantity for quantity, _ in sorted(feature_pairs))
    model_payload = {
        "feature_quantities": list(feature_quantities),
        "target_quantity": target_quantities[0],
        "selected_alpha": selected_alpha,
        "coefficients": [float(value) for value in coefficients],
        "intercept": intercept,
    }
    model_sha256 = hashlib.sha256(
        json.dumps(model_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    experiment_payload = {
        "experiment_id": experiment_id,
        "dataset_id": integrity.dataset_id,
        "manifest_sha256": split.manifest_sha256,
        "data_sha256": integrity.actual_sha256,
        "split_sha256": split_sha256,
        "split_seed": seed,
        "split_fractions": list(split.fractions),
        "group_columns": list(split.group_columns),
        "alpha_grid": sorted(float(alpha) for alpha in alpha_grid),
        "model_sha256": model_sha256,
    }
    experiment_sha256 = hashlib.sha256(
        json.dumps(experiment_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    group_counts = dict(split.group_counts)
    return ProvenanceLinearExperimentReport(
        experiment_id=experiment_id,
        dataset_id=integrity.dataset_id,
        manifest_sha256=split.manifest_sha256,
        data_sha256=split.data_sha256,
        split_sha256=split_sha256,
        split_seed=seed,
        split_fractions=split.fractions,
        group_columns=split.group_columns,
        feature_quantities=feature_quantities,
        target_quantity=target_quantities[0],
        train_rows=len(train_index),
        validation_rows=len(validation_index),
        test_rows=len(test_index),
        train_groups=group_counts["train"],
        validation_groups=group_counts["validation"],
        test_groups=group_counts["test"],
        validation_candidates=tuple(candidates),
        selected_alpha=selected_alpha,
        coefficients=tuple(float(value) for value in coefficients),
        intercept=intercept,
        test_rmse=test_rmse,
        test_mae=test_mae,
        test_r2=test_r2,
        test_evaluated_once_after_selection=True,
        refitted_on_validation=False,
        refitted_on_test=False,
        model_sha256=model_sha256,
        experiment_sha256=experiment_sha256,
        limitations=(
            "The model family is a linear/ridge baseline, not AURORA symbolic discovery.",
            "Only declared group/identifier metadata is enforced by the split.",
            "The held-out test is group-disjoint within this CSV, not proof of independent collection.",
            "The test partition must not be reused for further model or hyperparameter selection.",
        ),
    )
