"""Minimal provenance records for datasets and reproducible experiments.

These records describe where data came from and how a run was configured.
They do not independently verify that a source is truthful or legally reusable.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse


@dataclass(frozen=True)
class DatasetRecord:
    """Traceable description of a dataset used in a research run."""

    dataset_id: str
    title: str
    source_uri: str
    license: str
    retrieved_at: str
    sha256: str
    description: str = ""
    version: str | None = None
    citation: str | None = None
    transformations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("dataset_id", "title", "source_uri", "license", "retrieved_at", "sha256"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be empty")
        parsed = urlparse(self.source_uri)
        if parsed.scheme not in {"https", "http", "doi"}:
            raise ValueError("source_uri must be an http(s) or doi URI")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256.lower()):
            raise ValueError("sha256 must be a 64-character hexadecimal digest")
        try:
            datetime.fromisoformat(self.retrieved_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("retrieved_at must be an ISO-8601 timestamp") from exc

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentRecord:
    """Immutable run manifest with a content hash of its configuration."""

    experiment_id: str
    engine_name: str
    engine_version: str
    dataset_ids: tuple[str, ...]
    configuration: dict[str, Any]
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    random_seed: int | None = None
    code_revision: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        for field_name in ("experiment_id", "engine_name", "engine_version"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be empty")
        if not self.dataset_ids:
            raise ValueError("at least one dataset_id is required")
        if len(set(self.dataset_ids)) != len(self.dataset_ids):
            raise ValueError("dataset_ids must be unique")
        try:
            datetime.fromisoformat(self.started_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("started_at must be an ISO-8601 timestamp") from exc
        # Fail early if configuration cannot be represented deterministically as JSON.
        _ = self.configuration_hash

    @property
    def configuration_hash(self) -> str:
        canonical = json.dumps(
            self.configuration, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["configuration_hash"] = self.configuration_hash
        return result
