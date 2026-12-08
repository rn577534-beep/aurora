"""Conservative experimental-independence and sample-overlap auditing.

A negative overlap result is not proof of independence. The auditor reports
observable provenance conflicts, shared identifiers/groups, and normalized
row matches, while explicitly preserving unknowns.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from aurora.datasets.compatibility import _UNIT_SCALE, compare_dataset_compatibility
from aurora.datasets.manifest import verify_dataset_manifest
from aurora.units import get_unit


@dataclass(frozen=True)
class DatasetIndependenceReport:
    source_dataset_id: str
    target_dataset_id: str
    status: str
    safe_for_independent_holdout: bool
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    shared_upstream_source_ids: tuple[str, ...]
    shared_collection_ids: tuple[str, ...]
    shared_study_ids: tuple[str, ...]
    shared_laboratory_ids: tuple[str, ...]
    shared_batch_ids: tuple[str, ...]
    shared_group_ids: tuple[tuple[str, tuple[str, ...]], ...]
    shared_record_ids: tuple[tuple[str, tuple[str, ...]], ...]
    overlapping_row_count: int
    source_unique_rows: int
    target_unique_rows: int
    compared_semantic_quantities: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _load(path: str | Path) -> dict[str, object]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("dataset manifest root must be an object")
    return payload


def _strings(payload: dict[str, object], key: str) -> set[str]:
    value = payload.get(key, [])
    if value is None:
        return set()
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(f"manifest {key} must be a list of non-empty strings")
    return {item.strip() for item in value}


def _scalar(payload: dict[str, object], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"manifest {key} must be a non-empty string")
    return value.strip()


def _normalized_url(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = urlsplit(value.strip())
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), parsed.query, ""))


def _shared(left: dict[str, object], right: dict[str, object], key: str) -> tuple[str, ...]:
    return tuple(sorted(_strings(left, key) & _strings(right, key)))


def _column_maps(payload: dict[str, object]) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    names = payload.get("column_names")
    units = payload.get("column_units")
    roles = payload.get("column_roles")
    quantities = payload.get("column_quantities")
    if not all(isinstance(value, list) for value in (names, units, roles, quantities)):
        raise ValueError("independence audit requires semantic column metadata")
    assert isinstance(names, list) and isinstance(units, list)
    assert isinstance(roles, list) and isinstance(quantities, list)
    if not (len(names) == len(units) == len(roles) == len(quantities)):
        raise ValueError("manifest semantic column arrays must have identical lengths")
    semantic: dict[str, str] = {}
    groups: dict[str, str] = {}
    identifiers: dict[str, str] = {}
    for name, unit, role, quantity in zip(names, units, roles, quantities, strict=True):
        if not all(isinstance(item, str) and item.strip() for item in (name, unit, role, quantity)):
            raise ValueError("semantic column entries must be non-empty strings")
        if role in {"feature", "target"}:
            semantic[quantity] = name
        elif role == "group":
            groups[quantity] = name
        elif role == "identifier":
            identifiers[quantity] = name
    return semantic, groups, identifiers


def _read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("dataset CSV is empty")
        return [dict(row) for row in reader]


def _canonical_value(value: str, unit: str) -> str | None:
    value = value.strip()
    if not value:
        return None
    try:
        number = Decimal(value)
    except InvalidOperation:
        return value
    try:
        scale_to_si = get_unit(unit).scale_to_si
    except ValueError:
        unit_info = _UNIT_SCALE.get(unit)
        if unit_info is None:
            return format(number.normalize(), "f")
        scale_to_si = unit_info[1]
    return format((number * Decimal(str(scale_to_si))).normalize(), "f")


def _row_fingerprints(
    rows: list[dict[str, str]],
    names: dict[str, str],
    units: dict[str, str],
    quantities: tuple[str, ...],
) -> set[str]:
    fingerprints: set[str] = set()
    for row in rows:
        values = [_canonical_value(row.get(names[q], ""), units[q]) for q in quantities]
        if any(value is None for value in values):
            continue
        encoded = json.dumps(list(zip(quantities, values, strict=True)), separators=(",", ":"))
        fingerprints.add(hashlib.sha256(encoded.encode("utf-8")).hexdigest())
    return fingerprints


def _identifier_values(
    rows: list[dict[str, str]], columns: dict[str, str]
) -> dict[str, set[str]]:
    return {
        quantity: {row[column].strip() for row in rows if row.get(column, "").strip()}
        for quantity, column in columns.items()
    }


def _intersections(
    left: dict[str, set[str]], right: dict[str, set[str]]
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    result = []
    for quantity in sorted(set(left) & set(right)):
        overlap = tuple(sorted(left[quantity] & right[quantity]))
        if overlap:
            result.append((quantity, overlap[:100]))
    return tuple(result)


def audit_dataset_independence(
    source_manifest: str | Path,
    source_csv: str | Path,
    target_manifest: str | Path,
    target_csv: str | Path,
) -> DatasetIndependenceReport:
    """Audit provenance links and sample/group overlap between datasets.

    A clean result means only that no overlap was detected by declared fields;
    metadata alone can never prove independent sampling.
    """
    source_integrity = verify_dataset_manifest(source_manifest, source_csv)
    target_integrity = verify_dataset_manifest(target_manifest, target_csv)
    if not source_integrity.verified or not target_integrity.verified:
        raise ValueError("both datasets must pass manifest integrity verification")
    left, right = _load(source_manifest), _load(target_manifest)
    left_roles, right_roles = left.get("column_roles"), right.get("column_roles")
    time_series_pair = (
        isinstance(left_roles, list) and isinstance(right_roles, list)
        and "target" not in left_roles and "target" not in right_roles
        and "feature" in left_roles and "feature" in right_roles
    )
    if time_series_pair:
        # Vector-field datasets declare each state as a feature; they do not
        # have the single supervised-learning target required by the generic
        # compatibility checker. Compare their state schema directly instead.
        def state_schema(payload: dict[str, object]) -> tuple[dict[str, str], str]:
            names = payload.get("column_names")
            units = payload.get("column_units")
            roles = payload.get("column_roles")
            quantities = payload.get("column_quantities")
            phenomenon = payload.get("phenomenon")
            if not all(isinstance(value, list) for value in (names, units, roles, quantities)):
                raise ValueError("time-series independence audit requires semantic column metadata")
            if not isinstance(phenomenon, str) or not phenomenon.strip():
                raise ValueError("time-series manifests must declare phenomenon")
            states = {
                quantity: unit
                for role, quantity, unit in zip(roles, quantities, units, strict=True)
                if role == "feature"
            }
            if not states or len(states) != sum(role == "feature" for role in roles):
                raise ValueError("time-series state quantities must be non-empty and unique")
            return states, phenomenon

        left_states, left_phenomenon = state_schema(left)
        right_states, right_phenomenon = state_schema(right)
        if left_phenomenon != right_phenomenon or set(left_states) != set(right_states):
            raise ValueError("time-series datasets have incompatible phenomena or state quantities")
        for quantity in left_states:
            source_unit, target_unit = left_states[quantity], right_states[quantity]
            if source_unit == target_unit:
                continue
            try:
                source_dimension = get_unit(source_unit).dimension
                target_dimension = get_unit(target_unit).dimension
                compatible_units = source_dimension == target_dimension
            except ValueError:
                source_scale = _UNIT_SCALE.get(source_unit)
                target_scale = _UNIT_SCALE.get(target_unit)
                compatible_units = (
                    source_scale is not None and target_scale is not None
                    and source_scale[0] == target_scale[0]
                )
            if not compatible_units:
                raise ValueError(f"time-series state units are not safely comparable for {quantity!r}")
    else:
        compatibility = compare_dataset_compatibility(source_manifest, target_manifest)
        if not compatibility.compatible:
            raise ValueError("independence audit requires semantically compatible datasets: " + "; ".join(compatibility.reasons))

    reasons: list[str] = []
    warnings: list[str] = []
    shared_upstream = _shared(left, right, "upstream_source_ids")
    shared_collections = tuple(sorted(
        {v for v in [_scalar(left, "collection_id")] if v}
        & {v for v in [_scalar(right, "collection_id")] if v}
    ))
    shared_studies = tuple(sorted(
        {v for v in [_scalar(left, "study_id")] if v}
        & {v for v in [_scalar(right, "study_id")] if v}
    ))
    shared_labs = tuple(sorted(
        {v for v in [_scalar(left, "laboratory_id")] if v}
        & {v for v in [_scalar(right, "laboratory_id")] if v}
    ))
    shared_batches = tuple(sorted(
        {v for v in [_scalar(left, "batch_id")] if v}
        & {v for v in [_scalar(right, "batch_id")] if v}
    ))

    if shared_upstream:
        reasons.append("datasets declare shared upstream source IDs")
    if shared_collections:
        reasons.append("datasets declare the same collection_id")
    if shared_studies:
        reasons.append("datasets declare the same study_id")
    if shared_batches:
        reasons.append("datasets declare the same batch_id")

    source_archive_left = _normalized_url(_scalar(left, "source_archive"))
    source_archive_right = _normalized_url(_scalar(right, "source_archive"))
    if source_archive_left and source_archive_left == source_archive_right:
        reasons.append("datasets point to the same upstream source archive")
    source_page_left = _normalized_url(_scalar(left, "source_page"))
    source_page_right = _normalized_url(_scalar(right, "source_page"))
    if source_page_left and source_page_left == source_page_right:
        warnings.append("datasets cite the same source page; confirm whether it identifies one shared collection or a general landing page")

    shared_artifacts = []
    for key in ("archive_sha256", "workbook_sha256", "extracted_data_sha256"):
        a, b = _scalar(left, key), _scalar(right, key)
        if a and b and a == b:
            shared_artifacts.append(key)
    if shared_artifacts:
        reasons.append("datasets share upstream artifact hashes: " + ", ".join(shared_artifacts))
    if shared_labs:
        warnings.append("same laboratory is declared; this is a dependence risk, not proof of identical samples")

    left_semantic, left_groups, left_ids = _column_maps(left)
    right_semantic, right_groups, right_ids = _column_maps(right)
    common = tuple(sorted(set(left_semantic) & set(right_semantic)))
    left_units = dict(zip(left["column_quantities"], left["column_units"], strict=True))
    right_units = dict(zip(right["column_quantities"], right["column_units"], strict=True))
    source_rows, target_rows = _read_rows(source_csv), _read_rows(target_csv)
    left_fingerprints = _row_fingerprints(source_rows, left_semantic, left_units, common)
    right_fingerprints = _row_fingerprints(target_rows, right_semantic, right_units, common)
    row_overlap = len(left_fingerprints & right_fingerprints)
    if row_overlap:
        reasons.append(f"{row_overlap} normalized semantic row fingerprints overlap")

    group_overlap = _intersections(
        _identifier_values(source_rows, left_groups),
        _identifier_values(target_rows, right_groups),
    )
    record_overlap = _intersections(
        _identifier_values(source_rows, left_ids),
        _identifier_values(target_rows, right_ids),
    )
    if group_overlap:
        reasons.append("one or more declared experimental group IDs occur in both datasets")
    if record_overlap:
        reasons.append("one or more declared record/identifier IDs occur in both datasets")

    if not (left_groups and right_groups) and not (left_ids and right_ids):
        warnings.append("no comparable group or record identifiers were declared; subject/specimen overlap cannot be ruled out")
    if not left.get("upstream_source_ids") or not right.get("upstream_source_ids"):
        warnings.append("upstream_source_ids is missing from at least one manifest")
    for key in ("collection_id", "study_id", "laboratory_id"):
        if not left.get(key) or not right.get(key):
            warnings.append(f"{key} is missing from at least one manifest")

    if reasons:
        status = "dependent_or_overlapping"
    elif warnings:
        status = "independence_not_established"
    else:
        status = "no_declared_overlap_detected"

    # Even a clean metadata audit is not a proof of independent sampling.
    return DatasetIndependenceReport(
        source_dataset_id=source_integrity.dataset_id,
        target_dataset_id=target_integrity.dataset_id,
        status=status,
        safe_for_independent_holdout=False,
        reasons=tuple(reasons),
        warnings=tuple(warnings),
        shared_upstream_source_ids=shared_upstream,
        shared_collection_ids=shared_collections,
        shared_study_ids=shared_studies,
        shared_laboratory_ids=shared_labs,
        shared_batch_ids=shared_batches,
        shared_group_ids=group_overlap,
        shared_record_ids=record_overlap,
        overlapping_row_count=row_overlap,
        source_unique_rows=len(left_fingerprints),
        target_unique_rows=len(right_fingerprints),
        compared_semantic_quantities=common,
    )
