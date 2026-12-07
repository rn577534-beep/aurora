"""SQLite-backed index for verified local scientific datasets."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from aurora.datasets.manifest import DatasetIntegrityReport, verify_dataset_manifest


@dataclass(frozen=True)
class CatalogDataset:
    """Searchable metadata for one locally registered dataset."""

    dataset_id: str
    title: str
    manifest_path: str
    data_path: str
    source_url: str
    license: str
    retrieved_at_utc: str
    sha256: str
    row_count: int
    columns: tuple[tuple[str, str], ...]
    description: str

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "title": self.title,
            "manifest_path": self.manifest_path,
            "data_path": self.data_path,
            "source_url": self.source_url,
            "license": self.license,
            "retrieved_at_utc": self.retrieved_at_utc,
            "sha256": self.sha256,
            "row_count": self.row_count,
            "columns": self.columns,
            "description": self.description,
        }


class DatasetCatalog:
    """A local SQLite catalog; registration requires a verified manifest.

    Search is metadata-only for speed. Call get(..., verify=True) before
    loading a dataset into an experiment to recheck current file contents.
    The catalog stores paths and metadata, not copies of research data.
    """

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path).expanduser()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.database_path)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                dataset_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                manifest_path TEXT NOT NULL,
                data_path TEXT NOT NULL,
                source_url TEXT NOT NULL,
                license TEXT NOT NULL,
                retrieved_at_utc TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                row_count INTEGER NOT NULL CHECK (row_count > 0),
                columns_json TEXT NOT NULL,
                units_json TEXT NOT NULL,
                description TEXT NOT NULL,
                indexed_at_utc TEXT NOT NULL
            )
            """
        )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_datasets_title ON datasets(title)"
        )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_datasets_license ON datasets(license)"
        )
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> DatasetCatalog:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def register(
        self, manifest_path: str | Path, data_path: str | Path
    ) -> tuple[CatalogDataset, DatasetIntegrityReport]:
        """Verify and index a CSV; repeated dataset IDs update the catalog row."""
        report = verify_dataset_manifest(manifest_path, data_path)
        if not report.verified:
            raise ValueError(
                "dataset manifest verification failed: " + ", ".join(report.errors)
            )
        payload = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))
        names = tuple(payload["column_names"])
        units = tuple(payload["column_units"])
        columns = tuple(zip(names, units, strict=True))
        source_url = str(payload.get("source_page") or payload.get("source_archive") or "")
        description = str(payload.get("measurement_origin") or payload.get("description") or "")
        record = CatalogDataset(
            dataset_id=report.dataset_id,
            title=str(payload["title"]),
            manifest_path=report.manifest_path,
            data_path=report.data_path,
            source_url=source_url,
            license=str(payload["license"]),
            retrieved_at_utc=str(payload["retrieved_at_utc"]),
            sha256=report.actual_sha256,
            row_count=report.actual_row_count,
            columns=columns,
            description=description,
        )
        self._connection.execute(
            """
            INSERT INTO datasets (
                dataset_id, title, manifest_path, data_path, source_url, license,
                retrieved_at_utc, sha256, row_count, columns_json, units_json,
                description, indexed_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(dataset_id) DO UPDATE SET
                title=excluded.title,
                manifest_path=excluded.manifest_path,
                data_path=excluded.data_path,
                source_url=excluded.source_url,
                license=excluded.license,
                retrieved_at_utc=excluded.retrieved_at_utc,
                sha256=excluded.sha256,
                row_count=excluded.row_count,
                columns_json=excluded.columns_json,
                units_json=excluded.units_json,
                description=excluded.description,
                indexed_at_utc=excluded.indexed_at_utc
            """,
            (
                record.dataset_id, record.title, record.manifest_path, record.data_path,
                record.source_url, record.license, record.retrieved_at_utc, record.sha256,
                record.row_count, json.dumps(names), json.dumps(units), record.description,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self._connection.commit()
        return record, report

    @staticmethod
    def _record(row: sqlite3.Row) -> CatalogDataset:
        names = json.loads(row["columns_json"])
        units = json.loads(row["units_json"])
        return CatalogDataset(
            dataset_id=row["dataset_id"],
            title=row["title"],
            manifest_path=row["manifest_path"],
            data_path=row["data_path"],
            source_url=row["source_url"],
            license=row["license"],
            retrieved_at_utc=row["retrieved_at_utc"],
            sha256=row["sha256"],
            row_count=int(row["row_count"]),
            columns=tuple(zip(names, units, strict=True)),
            description=row["description"],
        )

    def search(
        self, query: str = "", *, license: str | None = None, limit: int = 50
    ) -> tuple[CatalogDataset, ...]:
        """Search indexed metadata; this does not reread large CSV files."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(limit, bool) or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        statement = "SELECT * FROM datasets WHERE 1=1"
        parameters: list[object] = []
        if query.strip():
            statement += (
                " AND (instr(lower(title), ?) > 0 OR instr(lower(dataset_id), ?) > 0 "
                "OR instr(lower(description), ?) > 0 OR instr(lower(columns_json), ?) > 0)"
            )
            parameters.extend([query.strip().lower()] * 4)
        if license is not None:
            statement += " AND license = ?"
            parameters.append(license)
        statement += " ORDER BY title COLLATE NOCASE, dataset_id LIMIT ?"
        parameters.append(limit)
        rows = self._connection.execute(statement, parameters).fetchall()
        return tuple(self._record(row) for row in rows)

    def get(self, dataset_id: str, *, verify: bool = True) -> CatalogDataset:
        """Retrieve an indexed dataset and, by default, reverify its current bytes."""
        row = self._connection.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"dataset is not registered: {dataset_id}")
        record = self._record(row)
        if verify:
            report = verify_dataset_manifest(record.manifest_path, record.data_path)
            if not report.verified or report.actual_sha256 != record.sha256:
                raise ValueError("registered dataset has changed since it was indexed")
        return record



@dataclass(frozen=True)
class CatalogBatchReport:
    """Outcome of registering every provenance manifest below a directory."""

    root: str
    registered: tuple[str, ...]
    failed: tuple[tuple[str, str], ...]

    @property
    def successful(self) -> bool:
        return not self.failed

    def to_dict(self) -> dict[str, object]:
        return {
            "root": self.root,
            "registered": list(self.registered),
            "failed": [{"manifest": path, "error": error} for path, error in self.failed],
            "registered_count": len(self.registered),
            "failed_count": len(self.failed),
            "successful": self.successful,
        }


def register_dataset_directory(
    catalog: DatasetCatalog, root: str | Path
) -> CatalogBatchReport:
    """Register all provenance manifests below root, without hiding failures.

    Each manifest is paired with a CSV of the same basename (the
    .provenance.json suffix is replaced by .csv). Invalid or missing
    pairs are reported and do not prevent later manifests from being checked.
    """
    directory = Path(root).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("root must be an existing directory")
    manifests = sorted(directory.rglob("*.provenance.json"))
    registered: list[str] = []
    failed: list[tuple[str, str]] = []
    for manifest in manifests:
        data = manifest.with_name(
            manifest.name.removesuffix(".provenance.json") + ".csv"
        )
        try:
            if not data.is_file():
                raise ValueError(f"matching CSV not found: {data}")
            record, _ = catalog.register(manifest, data)
            registered.append(record.dataset_id)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failed.append((str(manifest), str(exc)))
    return CatalogBatchReport(
        root=str(directory),
        registered=tuple(registered),
        failed=tuple(failed),
    )
