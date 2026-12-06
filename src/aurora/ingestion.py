"""Auditable numeric CSV ingestion with deterministic derived-table fingerprints."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aurora.audit import TransformationAuditTrail, TransformationRecord
from aurora.provenance import DatasetRecord, ExperimentRecord


def _numeric_content_digest(columns: Mapping[str, NDArray[np.float64]]) -> str:
    """Hash a canonical representation of derived numeric columns."""
    payload = {
        name: [float(value) for value in np.asarray(values, dtype=float)]
        for name, values in sorted(columns.items())
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class NumericTable:
    """Numeric columns, source provenance, and their declared transformation chain."""

    columns: dict[str, NDArray[np.float64]]
    row_count: int
    dataset: DatasetRecord
    audit_trail: TransformationAuditTrail

    def matrix(self, feature_names: Sequence[str]) -> NDArray[np.float64]:
        if not feature_names:
            raise ValueError("at least one feature column is required")
        missing = [name for name in feature_names if name not in self.columns]
        if missing:
            raise ValueError(f"unknown feature columns: {missing}")
        return np.column_stack([self.columns[name] for name in feature_names])

    def apply_declared_transformation(
        self,
        columns: Mapping[str, Sequence[float] | NDArray[np.float64]],
        *,
        operation: str,
        parameters: dict[str, Any] | None = None,
        code_reference: str = "",
        description: str = "",
    ) -> NumericTable:
        """Return a derived table and link its content digest to this table.

        The caller performs the actual transformation and supplies the resulting
        columns. AURORA fingerprints those values and records the declared operation;
        it does not execute or independently validate the transformation algorithm.
        """
        if set(columns) != set(self.columns):
            raise ValueError("transformation must preserve the selected column names")
        arrays = {name: np.asarray(values, dtype=float) for name, values in columns.items()}
        lengths = {len(values) for values in arrays.values()}
        if lengths != {self.row_count}:
            raise ValueError("transformed columns must preserve the row count")
        if any(not np.isfinite(values).all() for values in arrays.values()):
            raise ValueError("transformed columns must contain only finite values")
        output_digest = _numeric_content_digest(arrays)
        trail = TransformationAuditTrail(
            self.audit_trail.initial_sha256, list(self.audit_trail.records)
        )
        trail.append(TransformationRecord(
            operation=operation,
            input_sha256=self.audit_trail.current_sha256,
            output_sha256=output_digest,
            parameters=parameters or {},
            code_reference=code_reference,
            description=description,
        ))
        dataset = replace(
            self.dataset,
            sha256=output_digest,
            transformations=(*self.dataset.transformations, operation),
        )
        return NumericTable(arrays, self.row_count, dataset, trail)

    def create_experiment_record(
        self,
        *,
        experiment_id: str,
        engine_name: str,
        engine_version: str,
        configuration: dict[str, Any],
        random_seed: int | None = None,
        code_revision: str | None = None,
        notes: str = "",
    ) -> ExperimentRecord:
        """Create a run manifest bound to this table's current digest and audit chain."""
        self.audit_trail.verify()
        manifest_config = dict(configuration)
        if "aurora_data_provenance" in manifest_config:
            raise ValueError("configuration key 'aurora_data_provenance' is reserved")
        manifest_config["aurora_data_provenance"] = {
            "dataset_id": self.dataset.dataset_id,
            "source_sha256": self.audit_trail.initial_sha256,
            "current_sha256": self.audit_trail.current_sha256,
            "transformation_audit": self.audit_trail.to_dict(),
        }
        return ExperimentRecord(
            experiment_id=experiment_id,
            engine_name=engine_name,
            engine_version=engine_version,
            dataset_ids=(self.dataset.dataset_id,),
            configuration=manifest_config,
            random_seed=random_seed,
            code_revision=code_revision,
            notes=notes,
        )


def load_numeric_csv(
    path: str | Path,
    *,
    dataset_id: str,
    title: str,
    source_uri: str,
    license: str,
    retrieved_at: str,
    columns: Sequence[str] | None = None,
) -> NumericTable:
    """Load selected finite numeric CSV columns and hash the exact original bytes.

    This does not infer units, repair missing values, or transform data.
    """
    file_path = Path(path)
    raw = file_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must be UTF-8 encoded") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames:
        raise ValueError("CSV must include a header row")
    if len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("CSV header names must be unique")
    selected = list(columns) if columns is not None else list(reader.fieldnames)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("selected columns must be non-empty and unique")
    missing = [name for name in selected if name not in reader.fieldnames]
    if missing:
        raise ValueError(f"unknown CSV columns: {missing}")
    values: dict[str, list[float]] = {name: [] for name in selected}
    for row_number, row in enumerate(reader, start=2):
        for name in selected:
            try:
                value = float(row[name])  # type: ignore[arg-type]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"non-numeric value in column {name!r} at CSV row {row_number}"
                ) from exc
            if not np.isfinite(value):
                raise ValueError(
                    f"non-finite value in column {name!r} at CSV row {row_number}"
                )
            values[name].append(value)
    if not values or not next(iter(values.values()), []):
        raise ValueError("CSV must contain at least one data row")
    arrays = {name: np.asarray(items, dtype=float) for name, items in values.items()}
    row_count = len(next(iter(arrays.values())))
    record = DatasetRecord(
        dataset_id=dataset_id,
        title=title,
        source_uri=source_uri,
        license=license,
        retrieved_at=retrieved_at,
        sha256=digest,
        description=f"Numeric CSV ingested from local file {file_path.name}",
    )
    return NumericTable(arrays, row_count, record, TransformationAuditTrail(digest))
