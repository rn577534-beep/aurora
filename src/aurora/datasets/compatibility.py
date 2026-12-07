"""Conservative checks for whether two datasets can share a frozen model schema.

This module checks declared semantics and unit conversion only. It does not
establish experimental independence, identical distributions, or physical
equivalence.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

# Unit family plus scale to a canonical unit. Unknown units are never guessed.
_UNIT_SCALE: dict[str, tuple[str, float]] = {
    "Hz": ("frequency", 1.0), "kHz": ("frequency", 1_000.0),
    "m": ("length", 1.0), "cm": ("length", 0.01), "mm": ("length", 0.001),
    "s": ("time", 1.0), "ms": ("time", 0.001), "day": ("time", 86_400.0),
    "m/s": ("velocity", 1.0), "km/h": ("velocity", 1 / 3.6),
    "Pa": ("pressure", 1.0), "kPa": ("pressure", 1_000.0),
    "MPa": ("pressure", 1_000_000.0),
    "kg/m^3": ("density", 1.0),
    "deg": ("angle", 1.0), "rad": ("angle", 180.0 / 3.141592653589793),
    "dB": ("logarithmic_level", 1.0),
}


@dataclass(frozen=True)
class DatasetCompatibilityReport:
    """Auditable schema decision and target-to-source numeric conversions."""

    source_dataset_id: str
    target_dataset_id: str
    compatible: bool
    reasons: tuple[str, ...]
    target_quantity: str | None
    feature_quantities: tuple[str, ...]
    target_to_source_scales: tuple[tuple[str, float], ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def convert_target_values_to_source_units(self, quantity: str, values: object):
        """Convert target-dataset numeric values into the frozen model's units."""
        if not self.compatible:
            raise ValueError("cannot convert values for incompatible datasets")
        scales = dict(self.target_to_source_scales)
        if quantity not in scales:
            raise KeyError(f"quantity has no declared conversion: {quantity}")
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - NumPy is a core dependency
            raise RuntimeError("NumPy is required for unit conversion") from exc
        array = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(array)):
            raise ValueError("values must be finite")
        return array * scales[quantity]


def _load(path: str | Path) -> dict[str, object]:
    try:
        payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read dataset manifest: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("dataset manifest root must be an object")
    return payload


def _schema(payload: dict[str, object]) -> tuple[dict[str, tuple[str, str]], str, str]:
    names = payload.get("column_names")
    units = payload.get("column_units")
    roles = payload.get("column_roles")
    quantities = payload.get("column_quantities")
    phenomenon = payload.get("phenomenon")
    dataset_id = payload.get("dataset_id")
    if not all(isinstance(value, list) for value in (names, units, roles, quantities)):
        raise ValueError("both manifests must declare column_names, column_units, column_roles and column_quantities")
    assert isinstance(names, list) and isinstance(units, list)
    assert isinstance(roles, list) and isinstance(quantities, list)
    if not (len(names) == len(units) == len(roles) == len(quantities)):
        raise ValueError("manifest semantic column arrays must have identical lengths")
    if not isinstance(phenomenon, str) or not phenomenon.strip():
        raise ValueError("manifest must declare a non-empty phenomenon")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("manifest must declare a non-empty dataset_id")
    columns: dict[str, tuple[str, str]] = {}
    for name, unit, role, quantity in zip(names, units, roles, quantities, strict=True):
        if not all(isinstance(item, str) and item.strip() for item in (name, unit, role, quantity)):
            raise ValueError("semantic column entries must be non-empty strings")
        if role in {"feature", "target"}:
            if quantity in columns:
                raise ValueError(f"duplicate feature/target quantity: {quantity!r}")
            columns[quantity] = (role, unit)
    if sum(role == "target" for role, _ in columns.values()) != 1:
        raise ValueError("each dataset must declare exactly one target quantity")
    if not any(role == "feature" for role, _ in columns.values()):
        raise ValueError("each dataset must declare at least one feature quantity")
    return columns, phenomenon, dataset_id


def _conversion_scale(target_unit: str, source_unit: str) -> float | None:
    """Return multiplier converting target values to source-model units."""
    target = _UNIT_SCALE.get(target_unit)
    source = _UNIT_SCALE.get(source_unit)
    if target is None or source is None or target[0] != source[0]:
        return None
    return target[1] / source[1]


def compare_dataset_compatibility(
    source_manifest: str | Path,
    target_manifest: str | Path,
) -> DatasetCompatibilityReport:
    """Check whether target data can be evaluated by a frozen source model.

    Quantity names and phenomenon labels must match exactly. Target numeric
    values are converted to the source model's units using reported scales.
    Matching CSV hashes are rejected as copied data, even if IDs differ.
    """
    source_payload = _load(source_manifest)
    target_payload = _load(target_manifest)
    source, source_phenomenon, source_id = _schema(source_payload)
    target, target_phenomenon, target_id = _schema(target_payload)
    reasons: list[str] = []
    scales: dict[str, float] = {}
    if source_id == target_id:
        reasons.append("source and target refer to the same dataset_id")
    source_hash = source_payload.get("csv_sha256")
    target_hash = target_payload.get("csv_sha256")
    if isinstance(source_hash, str) and source_hash and source_hash == target_hash:
        reasons.append("source and target declare the same CSV SHA-256; copied data is not an independent holdout")
    if source_phenomenon != target_phenomenon:
        reasons.append(f"phenomenon mismatch: {source_phenomenon!r} vs {target_phenomenon!r}")

    source_targets = {key: unit for key, (role, unit) in source.items() if role == "target"}
    target_targets = {key: unit for key, (role, unit) in target.items() if role == "target"}
    target_quantity: str | None = None
    if len(source_targets) != 1 or len(target_targets) != 1:
        reasons.append("each dataset must declare exactly one target quantity")
    else:
        source_target, source_target_unit = next(iter(source_targets.items()))
        target_quantity, target_target_unit = next(iter(target_targets.items()))
        if source_target != target_quantity:
            reasons.append(f"target quantity mismatch: {source_target!r} vs {target_quantity!r}")
        else:
            scale = _conversion_scale(target_target_unit, source_target_unit)
            if scale is None:
                reasons.append(f"target units are not safely convertible: {source_target_unit!r} vs {target_target_unit!r}")
            else:
                scales[target_quantity] = scale

    source_features = {key: unit for key, (role, unit) in source.items() if role == "feature"}
    target_features = {key: unit for key, (role, unit) in target.items() if role == "feature"}
    if set(source_features) != set(target_features):
        reasons.append("feature quantity sets differ")
    else:
        for quantity in sorted(source_features):
            scale = _conversion_scale(target_features[quantity], source_features[quantity])
            if scale is None:
                reasons.append(
                    f"feature {quantity!r} units are not safely convertible: "
                    f"{source_features[quantity]!r} vs {target_features[quantity]!r}"
                )
            else:
                scales[quantity] = scale

    return DatasetCompatibilityReport(
        source_dataset_id=source_id,
        target_dataset_id=target_id,
        compatible=not reasons,
        reasons=tuple(reasons),
        target_quantity=target_quantity,
        feature_quantities=tuple(sorted(source_features)),
        target_to_source_scales=tuple(sorted(scales.items())) if not reasons else (),
    )
