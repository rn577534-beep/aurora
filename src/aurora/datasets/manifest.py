"""Integrity checks for AURORA's JSON scientific-dataset manifests.

A manifest is a provenance claim supplied by a dataset fetcher. Verification
checks that claim against the local derivative; it does not authenticate the
publisher, license, scientific validity, or independence of observations.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

_ALLOWED_ROLES = {"feature", "target", "time", "group", "identifier", "metadata", "unknown"}


@dataclass(frozen=True)
class DatasetIntegrityReport:
    """Machine-readable comparison of a local CSV with its provenance manifest."""

    manifest_path: str
    data_path: str
    dataset_id: str
    expected_sha256: str
    actual_sha256: str
    expected_row_count: int
    actual_row_count: int
    expected_columns: tuple[str, ...]
    actual_columns: tuple[str, ...]
    checks: tuple[tuple[str, bool], ...]
    errors: tuple[str, ...]

    @property
    def data_sha256(self) -> str:
        """Compatibility alias for the verified CSV content digest."""
        return self.actual_sha256

    @property
    def verified(self) -> bool:
        return not self.errors and all(passed for _, passed in self.checks)

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["verified"] = self.verified
        return result


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _read_manifest(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read JSON manifest: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("manifest root must be a JSON object")

    required = (
        "dataset_id", "title", "license", "retrieved_at_utc",
        "csv_sha256", "row_count", "column_names", "column_units",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"manifest is missing required fields: {missing}")
    for key in ("dataset_id", "title", "license", "retrieved_at_utc"):
        if not isinstance(payload[key], str) or not payload[key].strip():
            raise ValueError(f"manifest field {key!r} must be a non-empty string")
    if not _is_sha256(payload["csv_sha256"]):
        raise ValueError("manifest csv_sha256 must be a 64-character hexadecimal digest")
    if isinstance(payload["row_count"], bool) or not isinstance(payload["row_count"], int):
        raise ValueError("manifest row_count must be an integer")
    if payload["row_count"] < 1:
        raise ValueError("manifest row_count must be positive")
    names, units = payload["column_names"], payload["column_units"]
    if (
        not isinstance(names, list) or not names
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("manifest column_names must be a non-empty unique string list")
    if (
        not isinstance(units, list) or len(units) != len(names)
        or any(not isinstance(unit, str) or not unit for unit in units)
    ):
        raise ValueError("manifest column_units must match column_names")

    # Optional semantic metadata is additive: older manifests remain verifiable.
    roles = payload.get("column_roles")
    quantities = payload.get("column_quantities")
    if roles is not None:
        if (
            not isinstance(roles, list) or len(roles) != len(names)
            or any(not isinstance(role, str) or role not in _ALLOWED_ROLES for role in roles)
        ):
            raise ValueError("manifest column_roles must match column_names and use supported roles")
    if quantities is not None:
        if (
            not isinstance(quantities, list) or len(quantities) != len(names)
            or any(not isinstance(quantity, str) or not quantity.strip() for quantity in quantities)
        ):
            raise ValueError("manifest column_quantities must match column_names with non-empty names")
    for key in ("phenomenon", "experimental_unit", "measurement_method", "collection_id", "study_id", "laboratory_id", "batch_id"):
        if key in payload and (
            not isinstance(payload[key], str) or not payload[key].strip()
        ):
            raise ValueError(f"manifest field {key!r} must be a non-empty string")
    if "upstream_source_ids" in payload:
        upstream_ids = payload["upstream_source_ids"]
        if (
            not isinstance(upstream_ids, list)
            or any(not isinstance(item, str) or not item.strip() for item in upstream_ids)
            or len(set(upstream_ids)) != len(upstream_ids)
        ):
            raise ValueError("manifest upstream_source_ids must be a unique list of non-empty strings")
    uncertainty_columns = payload.get("measurement_uncertainty_columns")
    if uncertainty_columns is not None:
        if (
            not isinstance(uncertainty_columns, dict) or not uncertainty_columns
            or any(
                not isinstance(quantity, str) or not quantity.strip()
                or not isinstance(column, str) or column not in names
                for quantity, column in uncertainty_columns.items()
            )
            or len(set(uncertainty_columns.values())) != len(uncertainty_columns)
        ):
            raise ValueError(
                "measurement_uncertainty_columns must map state quantities to distinct declared columns"
            )
        if payload.get("measurement_uncertainty_kind") != "standard_deviation":
            raise ValueError(
                "measurement_uncertainty_kind must be 'standard_deviation' when uncertainty columns are declared"
            )
        if quantities is None or roles is None:
            raise ValueError("measurement uncertainties require semantic column metadata")
        feature_quantities = {
            quantity for quantity, role in zip(quantities, roles, strict=True)
            if role == "feature"
        }
        if not set(uncertainty_columns).issubset(feature_quantities):
            raise ValueError("measurement uncertainty keys must refer to declared feature quantities")
        role_by_name = dict(zip(names, roles, strict=True))
        if any(
            role_by_name[column] not in {"metadata", "unknown"}
            for column in uncertainty_columns.values()
        ):
            raise ValueError("measurement uncertainty columns must use metadata or unknown roles")
    elif "measurement_uncertainty_kind" in payload:
        raise ValueError("measurement_uncertainty_kind requires measurement_uncertainty_columns")
    for key in ("archive_sha256", "workbook_sha256", "extracted_data_sha256"):
        if key in payload and not _is_sha256(payload[key]):
            raise ValueError(f"manifest {key} must be a 64-character hexadecimal digest")
    timestamp = payload["retrieved_at_utc"]
    try:
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("manifest retrieved_at_utc must be ISO-8601") from exc
    source_uri = payload.get("source_page") or payload.get("source_archive")
    if source_uri is not None:
        if not isinstance(source_uri, str) or urlparse(source_uri).scheme not in {"http", "https"}:
            raise ValueError("manifest source URL must use http or https")
    return payload


def verify_dataset_manifest(
    manifest_path: str | Path,
    data_path: str | Path,
) -> DatasetIntegrityReport:
    """Verify a normalized CSV against its companion JSON provenance manifest.

    The verifier hashes the exact CSV bytes, then independently checks its
    header and data-row count. It never rewrites either input.
    """
    manifest_file = Path(manifest_path).expanduser().resolve(strict=True)
    data_file = Path(data_path).expanduser().resolve(strict=True)
    if not manifest_file.is_file() or not data_file.is_file():
        raise ValueError("manifest_path and data_path must identify regular files")
    manifest = _read_manifest(manifest_file)

    digest_builder = hashlib.sha256()
    with data_file.open("rb") as binary_stream:
        for chunk in iter(lambda: binary_stream.read(1024 * 1024), b""):
            digest_builder.update(chunk)
    digest = digest_builder.hexdigest()

    row_width_valid = True
    with data_file.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError("dataset CSV is empty") from exc
        row_count = 0
        for row in reader:
            row_count += 1
            if len(row) != len(header):
                row_width_valid = False
    expected_columns = tuple(manifest["column_names"])  # type: ignore[arg-type]
    actual_columns = tuple(header)
    expected_hash = str(manifest["csv_sha256"])
    expected_rows = int(manifest["row_count"])

    checks = (
        ("sha256_matches", digest == expected_hash),
        ("row_count_matches", row_count == expected_rows),
        ("column_names_match", actual_columns == expected_columns),
        ("row_width_matches_header", row_width_valid),
        ("column_units_match_column_count", len(manifest["column_units"]) == len(expected_columns)),  # type: ignore[arg-type]
    )
    errors = tuple(name for name, passed in checks if not passed)
    return DatasetIntegrityReport(
        manifest_path=str(manifest_file),
        data_path=str(data_file),
        dataset_id=str(manifest["dataset_id"]),
        expected_sha256=expected_hash,
        actual_sha256=digest,
        expected_row_count=expected_rows,
        actual_row_count=row_count,
        expected_columns=expected_columns,
        actual_columns=actual_columns,
        checks=checks,
        errors=errors,
    )
