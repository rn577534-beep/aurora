"""Leakage-resistant splits using declared row and dataset provenance.

These helpers keep declared experimental groups and connected dataset-lineage
components intact. They cannot detect provenance that was never recorded.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from aurora.datasets.manifest import verify_dataset_manifest


@dataclass(frozen=True)
class ProvenanceSplit:
    dataset_id: str
    manifest_sha256: str
    data_sha256: str
    seed: int
    fractions: tuple[tuple[str, float], ...]
    group_columns: tuple[str, ...]
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    group_counts: tuple[tuple[str, int], ...]
    row_counts: tuple[tuple[str, int], ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetLineageSplit:
    dataset_hashes: tuple[tuple[str, str, str], ...]
    seed: int
    fractions: tuple[tuple[str, float], ...]
    train_dataset_ids: tuple[str, ...]
    validation_dataset_ids: tuple[str, ...]
    test_dataset_ids: tuple[str, ...]
    component_count: int
    component_assignments: tuple[tuple[str, str], ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _validate_fractions(
    train_fraction: float, validation_fraction: float, test_fraction: float
) -> tuple[tuple[str, float], ...]:
    values = (train_fraction, validation_fraction, test_fraction)
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in values):
        raise ValueError("split fractions must be numeric")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("split fractions must be finite")
    if any(value <= 0 or value >= 1 for value in values):
        raise ValueError("each split fraction must be between 0 and 1")
    if abs(sum(values) - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to 1")
    return (
        ("train", float(train_fraction)),
        ("validation", float(validation_fraction)),
        ("test", float(test_fraction)),
    )


def _assign_groups(
    groups: dict[str, list[int]],
    fractions: tuple[tuple[str, float], ...],
    seed: int,
) -> dict[str, list[int]]:
    if len(groups) < 3:
        raise ValueError("at least three independent provenance groups are required")
    rng = random.Random(seed)
    items = list(groups.items())
    rng.shuffle(items)
    items.sort(key=lambda item: len(item[1]), reverse=True)
    names = [name for name, _ in fractions]
    total_rows = sum(len(rows) for rows in groups.values())
    targets = {name: total_rows * fraction for name, fraction in fractions}
    assigned: dict[str, list[int]] = {name: [] for name in names}
    assigned_groups = {name: 0 for name in names}
    for _, rows in items:
        eligible = [name for name in names if assigned_groups[name] == 0]
        if eligible:
            destination = max(eligible, key=lambda name: targets[name])
        else:
            destination = max(
                names,
                key=lambda name: targets[name] - len(assigned[name]),
            )
        assigned[destination].extend(rows)
        assigned_groups[destination] += 1
    for rows in assigned.values():
        rows.sort()
    return assigned


def split_rows_by_provenance(
    manifest_path: str | Path,
    data_path: str | Path,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> ProvenanceSplit:
    """Split CSV rows without separating declared group/identifier values."""
    integrity = verify_dataset_manifest(manifest_path, data_path)
    if not integrity.verified:
        raise ValueError("dataset integrity verification failed: " + ", ".join(integrity.errors))
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    names = payload["column_names"]
    roles = payload.get("column_roles")
    if not isinstance(roles, list) or len(roles) != len(names):
        raise ValueError("provenance-aware row splitting requires column_roles metadata")
    group_columns = tuple(
        name for name, role in zip(names, roles, strict=True)
        if role in {"group", "identifier"}
    )
    if not group_columns:
        raise ValueError(
            "no group/identifier columns declared; refusing a potentially leaky random row split"
        )

    row_parents: list[int] = []
    key_owners: dict[tuple[str, str], int] = {}

    def find_row(index: int) -> int:
        while row_parents[index] != index:
            row_parents[index] = row_parents[row_parents[index]]
            index = row_parents[index]
        return index

    def union_rows(left: int, right: int) -> None:
        root_left, root_right = find_row(left), find_row(right)
        if root_left != root_right:
            row_parents[max(root_left, root_right)] = min(root_left, root_right)

    quantities = payload.get("column_quantities", names)
    if not isinstance(quantities, list) or len(quantities) != len(names):
        raise ValueError("column_quantities must align with column_names for group splitting")
    quantity_by_column = dict(zip(names, quantities, strict=True))
    with Path(data_path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row_index, row in enumerate(reader):
            row_parents.append(row_index)
            for column in group_columns:
                value = row.get(column, "").strip()
                if not value:
                    raise ValueError(
                        f"missing group/identifier value at data row {row_index}; "
                        "cannot guarantee group-disjoint partitions"
                    )
                key = (str(quantity_by_column[column]), value)
                if key in key_owners:
                    union_rows(row_index, key_owners[key])
                else:
                    key_owners[key] = row_index

    groups: dict[str, list[int]] = {}
    for row_index in range(len(row_parents)):
        groups.setdefault(str(find_row(row_index)), []).append(row_index)

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    fractions = _validate_fractions(train_fraction, validation_fraction, test_fraction)
    assigned = _assign_groups(groups, fractions, seed)
    group_assignment = {
        name: sum(
            1 for rows in groups.values()
            if rows and rows[0] in set(assigned[name])
        )
        for name in assigned
    }
    warnings = (
        "Only declared row-level group/identifier columns are enforced.",
        "Manifest-level upstream/study/laboratory lineage applies to the whole dataset; "
        "it cannot establish independent sampling within this one CSV.",
        "A clean split is not proof of independent experiments or representative sampling.",
    )
    return ProvenanceSplit(
        dataset_id=integrity.dataset_id,
        manifest_sha256=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        data_sha256=integrity.actual_sha256,
        seed=seed,
        fractions=fractions,
        group_columns=group_columns,
        train_indices=tuple(assigned["train"]),
        validation_indices=tuple(assigned["validation"]),
        test_indices=tuple(assigned["test"]),
        group_counts=tuple((name, group_assignment[name]) for name in assigned),
        row_counts=tuple((name, len(assigned[name])) for name in assigned),
        warnings=warnings,
    )


def split_datasets_by_lineage(
    manifest_paths: Iterable[str | Path],
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> DatasetLineageSplit:
    """Keep connected datasets in one split using declared lineage metadata."""
    paths = [Path(path).expanduser().resolve(strict=True) for path in manifest_paths]
    if not paths:
        raise ValueError("at least one provenance manifest is required")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    fractions = _validate_fractions(train_fraction, validation_fraction, test_fraction)
    records: dict[str, dict[str, object]] = {}
    dataset_hashes: dict[str, tuple[str, str]] = {}
    dataset_group_keys: dict[str, set[tuple[str, str]]] = {}
    for path in paths:
        data_path = path.with_name(path.name.removesuffix(".provenance.json") + ".csv")
        integrity = verify_dataset_manifest(path, data_path)
        if not integrity.verified:
            raise ValueError(
                f"dataset integrity verification failed for {path}: "
                + ", ".join(integrity.errors)
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        dataset_id = integrity.dataset_id
        if dataset_id in records:
            raise ValueError(f"duplicate dataset_id: {dataset_id}")
        records[dataset_id] = payload
        dataset_hashes[dataset_id] = (
            hashlib.sha256(path.read_bytes()).hexdigest(), integrity.actual_sha256
        )
        column_names = payload.get("column_names", [])
        column_roles = payload.get("column_roles", [])
        column_quantities = payload.get("column_quantities", column_names)
        if (
            isinstance(column_names, list)
            and isinstance(column_roles, list)
            and isinstance(column_quantities, list)
            and len(column_names) == len(column_roles) == len(column_quantities)
        ):
            selected = [
                (name, quantity)
                for name, role, quantity in zip(
                    column_names, column_roles, column_quantities, strict=True
                )
                if role == "group"
                and isinstance(name, str)
                and isinstance(quantity, str)
            ]
            keys: set[tuple[str, str]] = set()
            with data_path.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    for column_name, quantity in selected:
                        value = row.get(column_name, "").strip()
                        if not value:
                            raise ValueError(
                                f"missing group/identifier value in {data_path} "
                                f"for column {column_name!r}"
                            )
                        keys.add((quantity, value))
            dataset_group_keys[dataset_id] = keys
        else:
            dataset_group_keys[dataset_id] = set()

    parent = {dataset_id: dataset_id for dataset_id in records}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    lineage_fields = (
        "collection_id", "study_id", "laboratory_id", "batch_id",
        "archive_sha256", "workbook_sha256", "extracted_data_sha256",
        "source_archive",
    )
    owners: dict[tuple[str, str], str] = {}
    upstream_owners: dict[str, str] = {}
    group_value_owners: dict[tuple[str, str], str] = {}
    for dataset_id, payload in records.items():
        for group_key in dataset_group_keys.get(dataset_id, set()):
            if group_key in group_value_owners:
                union(dataset_id, group_value_owners[group_key])
            else:
                group_value_owners[group_key] = dataset_id
        for field in lineage_fields:
            value = payload.get(field)
            if isinstance(value, str) and value.strip():
                normalized = value.strip().lower() if field.endswith("sha256") else value.strip()
                token = (field, normalized)
                if token in owners:
                    union(dataset_id, owners[token])
                else:
                    owners[token] = dataset_id
        upstream = payload.get("upstream_source_ids", [])
        if isinstance(upstream, list):
            for source_id in upstream:
                if isinstance(source_id, str) and source_id.strip():
                    source_id = source_id.strip()
                    if source_id in records:
                        union(dataset_id, source_id)
                    elif source_id in upstream_owners:
                        union(dataset_id, upstream_owners[source_id])
                    else:
                        upstream_owners[source_id] = dataset_id

    components: dict[str, list[str]] = {}
    for dataset_id in sorted(records):
        components.setdefault(find(dataset_id), []).append(dataset_id)
    component_roots = sorted(components)
    group_rows = {root: [index] for index, root in enumerate(component_roots)}
    assigned = _assign_groups(group_rows, fractions, seed)
    split_ids: dict[str, list[str]] = {name: [] for name, _ in fractions}
    assignments: list[tuple[str, str]] = []
    for split_name, indices in assigned.items():
        for index in indices:
            root = component_roots[index]
            split_ids[split_name].extend(components[root])
            assignments.append((root, split_name))

    warnings = (
        "Dataset-level grouping uses only declared manifest lineage fields and row-level identifiers.",
        "Datasets without declared group columns cannot be linked by cross-file experimental-unit IDs.",
        "Shared laboratories are conservatively kept together; this may reduce "
        "the number of usable independent components.",
        "Unrecorded lineage and false or incomplete metadata cannot be detected.",
    )
    return DatasetLineageSplit(
        dataset_hashes=tuple(
            (dataset_id, hashes[0], hashes[1])
            for dataset_id, hashes in sorted(dataset_hashes.items())
        ),
        seed=seed,
        fractions=fractions,
        train_dataset_ids=tuple(sorted(split_ids["train"])),
        validation_dataset_ids=tuple(sorted(split_ids["validation"])),
        test_dataset_ids=tuple(sorted(split_ids["test"])),
        component_count=len(components),
        component_assignments=tuple(sorted(assignments)),
        warnings=warnings,
    )
