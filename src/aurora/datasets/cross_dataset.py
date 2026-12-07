"""Frozen-model cross-dataset evaluation with no target refitting.

The first implementation is an auditable linear baseline. It is deliberately
separate from AURORA's symbolic discovery search until a stable model artifact
interface exists for all discovered model families.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from aurora.datasets.compatibility import compare_dataset_compatibility
from aurora.datasets.independence import audit_dataset_independence
from aurora.datasets.manifest import verify_dataset_manifest


@dataclass(frozen=True)
class FrozenCrossDatasetReport:
    source_dataset_id: str
    target_dataset_id: str
    source_sha256: str
    target_sha256: str
    feature_quantities: tuple[str, ...]
    target_quantity: str
    coefficients: tuple[float, ...]
    intercept: float
    source_rows: int
    target_rows: int
    target_rmse: float
    target_mae: float
    target_r2: float | None
    target_residual_mean: float
    target_residual_std: float
    refitted_on_target: bool
    compatibility: dict[str, object]
    independence_status: str
    independence_audit: dict[str, object]
    independent_holdout_verified: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _read_numeric_csv(path: str | Path, names: list[str], roles: list[str],
                      quantities: list[str]) -> tuple[np.ndarray, np.ndarray]:
    feature_pairs = [(quantity, name) for name, role, quantity
                     in zip(names, roles, quantities, strict=True) if role == "feature"]
    target_pairs = [(quantity, name) for name, role, quantity
                    in zip(names, roles, quantities, strict=True) if role == "target"]
    if len(target_pairs) != 1 or not feature_pairs:
        raise ValueError("dataset needs one target and at least one feature")
    feature_names = [name for _, name in sorted(feature_pairs)]
    target_name = target_pairs[0][1]
    features: list[list[float]] = []
    targets: list[float] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != names:
            raise ValueError("CSV header differs from manifest column_names")
        for row_number, row in enumerate(reader, start=2):
            try:
                x = [float(row[name]) for name in feature_names]
                y = float(row[target_name])
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"non-numeric or missing value at CSV row {row_number}") from exc
            if not np.isfinite(x).all() or not np.isfinite(y):
                raise ValueError(f"non-finite value at CSV row {row_number}")
            features.append(x)
            targets.append(y)
    if len(features) < 2:
        raise ValueError("each dataset needs at least two numeric observations")
    return np.asarray(features, dtype=float), np.asarray(targets, dtype=float)


def _manifest(path: str | Path) -> dict[str, object]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("manifest root must be an object")
    for field in ("column_names", "column_roles", "column_quantities"):
        if not isinstance(payload.get(field), list):
            raise ValueError(f"manifest must declare {field}")
    return payload


def run_frozen_linear_cross_dataset_evaluation(
    source_manifest: str | Path,
    source_csv: str | Path,
    target_manifest: str | Path,
    target_csv: str | Path,
) -> FrozenCrossDatasetReport:
    """Fit on source only; freeze coefficients; score target without refitting."""
    source_integrity = verify_dataset_manifest(source_manifest, source_csv)
    target_integrity = verify_dataset_manifest(target_manifest, target_csv)
    if not source_integrity.verified or not target_integrity.verified:
        raise ValueError("source and target manifests must both pass integrity verification")
    gate = compare_dataset_compatibility(source_manifest, target_manifest)
    if not gate.compatible:
        raise ValueError("cross-dataset compatibility rejected: " + "; ".join(gate.reasons))
    independence = audit_dataset_independence(
        source_manifest, source_csv, target_manifest, target_csv
    )
    if independence.reasons:
        raise ValueError("dataset independence audit rejected the pair: " + "; ".join(independence.reasons))

    source_meta = _manifest(source_manifest)
    target_meta = _manifest(target_manifest)
    source_names = source_meta["column_names"]
    target_names = target_meta["column_names"]
    source_roles = source_meta["column_roles"]
    target_roles = target_meta["column_roles"]
    source_quantities = source_meta["column_quantities"]
    target_quantities = target_meta["column_quantities"]
    assert isinstance(source_names, list) and isinstance(target_names, list)
    assert isinstance(source_roles, list) and isinstance(target_roles, list)
    assert isinstance(source_quantities, list) and isinstance(target_quantities, list)

    source_x, source_y = _read_numeric_csv(source_csv, source_names, source_roles, source_quantities)
    target_x, target_y = _read_numeric_csv(target_csv, target_names, target_roles, target_quantities)

    # Align feature columns by semantic quantity, not by their CSV position.
    source_feature_quantities = sorted(
        quantity for quantity, role in zip(source_quantities, source_roles, strict=True)
        if role == "feature"
    )
    target_feature_quantities = sorted(
        quantity for quantity, role in zip(target_quantities, target_roles, strict=True)
        if role == "feature"
    )
    if source_feature_quantities != target_feature_quantities:
        raise ValueError("feature quantity alignment failed after compatibility check")
    # _read_numeric_csv returns features sorted by quantity; convert target units.
    scales = dict(gate.target_to_source_scales)
    target_x = np.column_stack([
        target_x[:, index] * scales[quantity]
        for index, quantity in enumerate(target_feature_quantities)
    ])
    target_y = target_y * scales[gate.target_quantity or ""]

    design = np.column_stack((np.ones(source_x.shape[0]), source_x))
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("source design matrix is rank deficient; linear baseline is not identifiable")
    fitted, _, _, _ = np.linalg.lstsq(design, source_y, rcond=None)
    intercept = float(fitted[0])
    coefficients = fitted[1:].copy()  # frozen from this point onward

    target_prediction = intercept + target_x @ coefficients
    residual = target_y - target_prediction
    mse = float(np.mean(residual ** 2))
    total = float(np.sum((target_y - np.mean(target_y)) ** 2))
    r2 = None if total <= np.finfo(float).eps else float(1.0 - np.sum(residual ** 2) / total)
    source_hash = hashlib.sha256(Path(source_csv).read_bytes()).hexdigest()
    target_hash = hashlib.sha256(Path(target_csv).read_bytes()).hexdigest()
    return FrozenCrossDatasetReport(
        source_dataset_id=source_integrity.dataset_id,
        target_dataset_id=target_integrity.dataset_id,
        source_sha256=source_hash,
        target_sha256=target_hash,
        feature_quantities=tuple(source_feature_quantities),
        target_quantity=gate.target_quantity or "",
        coefficients=tuple(float(value) for value in coefficients),
        intercept=intercept,
        source_rows=int(source_x.shape[0]),
        target_rows=int(target_x.shape[0]),
        target_rmse=float(np.sqrt(mse)),
        target_mae=float(np.mean(np.abs(residual))),
        target_r2=r2,
        target_residual_mean=float(np.mean(residual)),
        target_residual_std=float(np.std(residual)),
        refitted_on_target=False,
        compatibility=gate.to_dict(),
        independence_status=independence.status,
        independence_audit=independence.to_dict(),
        independent_holdout_verified=independence.safe_for_independent_holdout,
    )
