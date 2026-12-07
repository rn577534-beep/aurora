from __future__ import annotations

import hashlib
import json

import pytest

from aurora.datasets.splitting import split_datasets_by_lineage, split_rows_by_provenance


def _write_dataset(root, dataset_id, groups, *, study=None, upstream=()):
    rows = ["time_s,record_id,subject_id,value_m"]
    for index, group in enumerate(groups):
        rows.append(f"{index},record-{index},{group},{index * 2 + 1}")
    data = ("\n".join(rows) + "\n").encode()
    csv_path = root / f"{dataset_id}.csv"
    csv_path.write_bytes(data)
    payload = {
        "dataset_id": dataset_id,
        "title": dataset_id,
        "source_page": "https://example.org/data",
        "license": "CC BY 4.0",
        "retrieved_at_utc": "2026-12-07T12:00:00+00:00",
        "csv_sha256": hashlib.sha256(data).hexdigest(),
        "row_count": len(groups),
        "column_names": ["time_s", "record_id", "subject_id", "value_m"],
        "column_units": ["s", "1", "1", "m"],
        "column_roles": ["time", "identifier", "group", "target"],
        "column_quantities": ["time", "record", "subject", "position"],
        "upstream_source_ids": list(upstream),
    }
    if study:
        payload["study_id"] = study
    manifest = root / f"{dataset_id}.provenance.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    return manifest, csv_path


def test_row_split_keeps_each_subject_group_in_one_partition(tmp_path):
    manifest, csv_path = _write_dataset(
        tmp_path, "cohort", ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E", "F", "F"]
    )
    split = split_rows_by_provenance(manifest, csv_path, seed=17)
    partitions = {
        "train": set(split.train_indices),
        "validation": set(split.validation_indices),
        "test": set(split.test_indices),
    }
    assert set.union(*partitions.values()) == set(range(12))
    assert sum(map(len, partitions.values())) == 12
    row_groups = ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E", "F", "F"]
    group_partitions = {
        group: {
            name for name, indices in partitions.items()
            if any(row_groups[i] == group for i in indices)
        }
        for group in set(row_groups)
    }
    assert all(len(names) == 1 for names in group_partitions.values())
    assert len(split.manifest_sha256) == 64
    assert len(split.data_sha256) == 64
    assert split == split_rows_by_provenance(manifest, csv_path, seed=17)


def test_row_split_refuses_missing_group_identifiers(tmp_path):
    manifest, csv_path = _write_dataset(tmp_path, "missing", ["A", "", "B", "C"])
    with pytest.raises(ValueError, match="missing group/identifier"):
        split_rows_by_provenance(manifest, csv_path)


def test_row_split_refuses_to_randomly_split_without_group_columns(tmp_path):
    manifest, csv_path = _write_dataset(tmp_path, "no-group", ["A", "B", "C"])
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["column_roles"] = ["time", "metadata", "metadata", "target"]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="no group/identifier"):
        split_rows_by_provenance(manifest, csv_path)


def test_dataset_lineage_split_keeps_connected_studies_together(tmp_path):
    first, _ = _write_dataset(tmp_path, "dataset-a", ["A", "B"], study="study-1")
    second, _ = _write_dataset(tmp_path, "dataset-b", ["C", "D"], study="study-1")
    third, _ = _write_dataset(tmp_path, "dataset-c", ["E", "F"], study="study-2")
    fourth, _ = _write_dataset(tmp_path, "dataset-d", ["G", "H"], study="study-3")
    fifth, _ = _write_dataset(tmp_path, "dataset-e", ["I", "J"], study="study-4")
    sixth, _ = _write_dataset(tmp_path, "dataset-f", ["K", "L"], study="study-5")

    split = split_datasets_by_lineage(
        [first, second, third, fourth, fifth, sixth], seed=29
    )
    membership = {}
    for name in ("train", "validation", "test"):
        for dataset_id in getattr(split, f"{name}_dataset_ids"):
            membership[dataset_id] = name
    assert membership["dataset-a"] == membership["dataset-b"]
    assert len(split.dataset_hashes) == 6
    assert all(len(manifest_hash) == len(csv_hash) == 64 for _, manifest_hash, csv_hash in split.dataset_hashes)
    assert len(membership) == 6
    assert len(set(membership.values())) == 3


def test_dataset_lineage_split_rejects_corrupt_dataset(tmp_path):
    manifest, csv_path = _write_dataset(tmp_path, "bad", ["A", "B", "C"])
    csv_path.write_text("time_s,record_id,subject_id,value_m\n0,record-0,X,9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity verification failed"):
        split_datasets_by_lineage([manifest])


def test_splits_require_valid_fractions(tmp_path):
    manifest, csv_path = _write_dataset(tmp_path, "fraction", ["A", "B", "C"])
    with pytest.raises(ValueError, match="sum to 1"):
        split_rows_by_provenance(
            manifest, csv_path, train_fraction=0.8, validation_fraction=0.2, test_fraction=0.2
        )


def test_dataset_lineage_split_keeps_shared_subject_ids_together(tmp_path):
    first, _ = _write_dataset(tmp_path, "subject-a", ["shared-subject", "A"])
    second, _ = _write_dataset(tmp_path, "subject-b", ["shared-subject", "B"])
    third, _ = _write_dataset(tmp_path, "subject-c", ["C", "D"])
    fourth, _ = _write_dataset(tmp_path, "subject-d", ["E", "F"])
    fifth, _ = _write_dataset(tmp_path, "subject-e", ["G", "H"])

    split = split_datasets_by_lineage([first, second, third, fourth, fifth], seed=31)
    membership = {}
    for name in ("train", "validation", "test"):
        for dataset_id in getattr(split, f"{name}_dataset_ids"):
            membership[dataset_id] = name
    assert membership["subject-a"] == membership["subject-b"]


def test_dataset_lineage_split_refuses_fewer_than_three_independent_components(tmp_path):
    first, _ = _write_dataset(tmp_path, "linked-a", ["A", "B"], study="same-study")
    second, _ = _write_dataset(tmp_path, "linked-b", ["C", "D"], study="same-study")
    third, _ = _write_dataset(tmp_path, "linked-c", ["E", "F"], study="same-study")
    with pytest.raises(ValueError, match="at least three independent provenance groups"):
        split_datasets_by_lineage([first, second, third])


def test_splits_reject_non_finite_fractions_and_non_integer_seeds(tmp_path):
    manifest, csv_path = _write_dataset(tmp_path, "invalid-values", ["A", "B", "C"])
    with pytest.raises(ValueError, match="finite"):
        split_rows_by_provenance(
            manifest, csv_path, train_fraction=float("nan"),
            validation_fraction=0.15, test_fraction=0.15
        )
    with pytest.raises(ValueError, match="seed must be an integer"):
        split_rows_by_provenance(manifest, csv_path, seed=1.5)
