"""Conservative checks for whether two datasets can share a model schema.

This module checks declared semantics and units only. It does not establish
that two experiments are independent, identically distributed, or physically
equivalent.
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
    """Auditable decision about using one dataset's schema against another."""

    source_dataset_id: str
    target_dataset_id: str
    compatible: bool
    reasons: tuple[str, ...]
    target_quantity: str | None
    feature_quantities: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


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
        raise ValueError("manifest must declare a dataset_id")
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


def _units_compatible(first: str, second: str) -> bool:
    left, right = _UNIT_SCALE.get(first), _UNIT_SCALE.get(second)
    return left is not None and right is not None and left[0] == right[0]


def compare_dataset_compatibility(
    source_manifest: str | Path,
    target_manifest: str | Path,
) -> DatasetCompatibilityReport:
    """Check if a frozen model schema can be applied without target refitting.

    Target quantities and all feature quantities must match exactly by their
    declared canonical names. Unit conversion is allowed only within a known
    unit family. Phenomena must also match; otherwise a shared equation would
    be an unjustified cross-domain transfer.
    """
    source, source_phenomenon, source_id = _schema(_load(source_manifest))
    target, target_phenomenon, target_id = _schema(_load(target_manifest))
    reasons: list[str] = []
    if source_id == target_id:
        reasons.append("source and target refer to the same dataset_id")
    if source_phenomenon != target_phenomenon:
        reasons.append(
            f"phenomenon mismatch: {source_phenomenon!r} vs {target_phenomenon!r}"
        )
    source_targets = {key: unit for key, (role, unit) in source.items() if role == "target"}
    target_targets = {key: unit for key, (role, unit) in target.items() if role == "target"}
    if len(source_targets) != 1 or len(target_targets) != 1:
        reasons.append("each dataset must declare exactly one target quantity")
        target_quantity = None
    else:
        source_target, source_target_unit = next(iter(source_targets.items()))
        target_quantity, target_target_unit = next(iter(target_targets.items()))
        if source_target != target_quantity:
            reasons.append(f"target quantity mismatch: {source_target!r} vs {target_quantity!r}")
        elif not _units_compatible(source_target_unit, target_target_unit):
            reasons.append(
                f"target units are not safely convertible: {source_target_unit!r} vs {target_target_unit!r}"
            )
    source_features = {key: unit for key, (role, unit) in source.items() if role == "feature"}
    target_features = {key: unit for key, (role, unit) in target.items() if role == "feature"}
    if set(source_features) != set(target_features):
        reasons.append("feature quantity sets differ")
    else:
        for quantity in sorted(source_features):
            if not _units_compatible(source_features[quantity], target_features[quantity]):
                reasons.append(
                    f"feature {quantity!r} units are not safely convertible: "
                    f"{source_features[quantity]!r} vs {target_features[quantity]!r}"
                )
    return DatasetCompatibilityReport(
        source_dataset_id=source_id,
        target_dataset_id=target_id,
        compatible=not reasons,
        reasons=tuple(reasons),
        target_quantity=target_quantity,
        feature_quantities=tuple(sorted(source_features)),
    )
