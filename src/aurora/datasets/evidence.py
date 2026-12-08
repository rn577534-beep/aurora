"""Evidence-readiness checks for real experimental trajectory datasets.

These checks assess declared provenance and uncertainty metadata. They do not
authenticate institutions, verify a license externally, prove independence,
or establish that a scientific claim is true.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from aurora.datasets.manifest import verify_dataset_manifest
from aurora.units import get_unit


@dataclass(frozen=True)
class ExperimentalEvidenceAudit:
    """Explicit checklist for whether a dataset is documented well enough to audit."""

    dataset_id: str
    integrity_verified: bool
    metadata_complete: bool
    measurement_uncertainty_complete: bool
    measurement_uncertainty_values_valid: bool
    ready_for_uncertainty_aware_validation: bool
    independence_proven: bool
    scientific_validity_verified: bool
    state_quantities: tuple[str, ...]
    uncertainty_quantities: tuple[str, ...]
    checks: tuple[tuple[str, bool], ...]
    missing_requirements: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_experimental_evidence(
    manifest_path: str | Path,
    data_path: str | Path,
) -> ExperimentalEvidenceAudit:
    """Audit provenance completeness and measurement-uncertainty declarations.

    A passing report means the supplied metadata is sufficiently complete for
    a more meaningful external evaluation. It is not external source
    authentication, proof of independent sampling, or scientific validation.
    """
    integrity = verify_dataset_manifest(manifest_path, data_path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("dataset manifest root must be an object")

    names = manifest.get("column_names", [])
    roles = manifest.get("column_roles", [])
    quantities = manifest.get("column_quantities", [])
    semantic_ready = (
        isinstance(names, list) and isinstance(roles, list)
        and isinstance(quantities, list)
        and len(names) == len(roles) == len(quantities)
    )
    state_quantities = tuple(
        quantity for role, quantity in zip(roles, quantities, strict=True)
        if role == "feature"
    ) if semantic_ready else ()
    uncertainty_columns = manifest.get("measurement_uncertainty_columns", {})
    if not isinstance(uncertainty_columns, dict):
        uncertainty_columns = {}
    uncertainty_quantities = tuple(sorted(
        quantity for quantity in uncertainty_columns if quantity in state_quantities
    ))

    license_value = str(manifest.get("license", "")).strip().lower()
    source_declared = bool(manifest.get("source_page") or manifest.get("source_archive"))
    checks = (
        ("dataset_integrity_verified", integrity.verified),
        ("source_location_declared", source_declared),
        ("license_is_specific", license_value not in {"", "unknown", "unspecified", "n/a", "none"}),
        ("phenomenon_declared", bool(str(manifest.get("phenomenon", "")).strip())),
        ("experimental_unit_declared", bool(str(manifest.get("experimental_unit", "")).strip())),
        ("measurement_method_declared", bool(str(manifest.get("measurement_method", "")).strip())),
        ("collection_id_declared", bool(str(manifest.get("collection_id", "")).strip())),
        ("study_id_declared", bool(str(manifest.get("study_id", "")).strip())),
        ("laboratory_id_declared", bool(str(manifest.get("laboratory_id", "")).strip())),
        ("upstream_source_ids_declared", bool(manifest.get("upstream_source_ids"))),
        ("semantic_state_columns_declared", semantic_ready and bool(state_quantities)),
        ("trajectory_group_declared", semantic_ready and "group" in roles),
    )
    missing = tuple(name for name, passed in checks if not passed)
    metadata_complete = not missing
    uncertainty_complete = (
        bool(state_quantities)
        and manifest.get("measurement_uncertainty_kind") == "standard_deviation"
        and set(uncertainty_quantities) == set(state_quantities)
    )
    uncertainty_values_valid = False
    if uncertainty_complete and semantic_ready:
        state_columns = {
            quantity: name for name, role, quantity in zip(names, roles, quantities, strict=True)
            if role == "feature"
        }
        unit_by_name = dict(zip(names, manifest["column_units"], strict=True))
        try:
            for quantity, sigma_column in uncertainty_columns.items():
                if get_unit(unit_by_name[sigma_column]).dimension != get_unit(
                    unit_by_name[state_columns[quantity]]
                ).dimension:
                    raise ValueError("measurement uncertainty dimension mismatch")
            with Path(data_path).open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                uncertainty_values_valid = True
                for row in reader:
                    for sigma_column in uncertainty_columns.values():
                        sigma = float(row[sigma_column])
                        if not math.isfinite(sigma) or sigma <= 0:
                            uncertainty_values_valid = False
                            break
                    if not uncertainty_values_valid:
                        break
        except (KeyError, TypeError, ValueError, OSError):
            uncertainty_values_valid = False
    return ExperimentalEvidenceAudit(
        dataset_id=integrity.dataset_id,
        integrity_verified=integrity.verified,
        metadata_complete=metadata_complete,
        measurement_uncertainty_complete=uncertainty_complete,
        measurement_uncertainty_values_valid=uncertainty_values_valid,
        ready_for_uncertainty_aware_validation=(
            metadata_complete and uncertainty_complete and uncertainty_values_valid
        ),
        independence_proven=False,
        scientific_validity_verified=False,
        state_quantities=state_quantities,
        uncertainty_quantities=uncertainty_quantities,
        checks=checks + (
            ("all_state_measurement_uncertainties_declared", uncertainty_complete),
            ("measurement_uncertainty_values_valid", uncertainty_values_valid),
        ),
        missing_requirements=(
            missing
            + (() if uncertainty_complete else ("all_state_measurement_uncertainties_declared",))
            + (() if uncertainty_values_valid else ("measurement_uncertainty_values_valid",))
        ),
    )
