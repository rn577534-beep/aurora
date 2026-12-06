"""Append-only transformation audit records for reproducible data preparation.

The audit trail records declared operations and content digests. It cannot prove that
an operator actually performed the stated transformation or that its code is correct.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def _digest(value: str) -> str:
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value.lower()):
        raise ValueError("content digests must be 64-character hexadecimal SHA-256 values")
    return value.lower()


@dataclass(frozen=True)
class TransformationRecord:
    """One declared transformation connecting exact input and output content."""

    operation: str
    input_sha256: str
    output_sha256: str
    parameters: dict[str, Any] = field(default_factory=dict)
    code_reference: str = ""
    description: str = ""
    recorded_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if not self.operation.strip():
            raise ValueError("operation must not be empty")
        _digest(self.input_sha256)
        _digest(self.output_sha256)
        try:
            datetime.fromisoformat(self.recorded_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("recorded_at must be an ISO-8601 timestamp") from exc
        json.dumps(self.parameters, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TransformationAuditTrail:
    """A sequential chain of transformations over content-addressed datasets."""

    initial_sha256: str
    records: list[TransformationRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.initial_sha256 = _digest(self.initial_sha256)
        self.verify()

    @property
    def current_sha256(self) -> str:
        return self.records[-1].output_sha256 if self.records else self.initial_sha256

    def append(self, record: TransformationRecord) -> None:
        if record.input_sha256 != self.current_sha256:
            raise ValueError("transformation input digest does not match current audit state")
        self.records.append(record)

    def verify(self) -> bool:
        expected = self.initial_sha256
        for record in self.records:
            if record.input_sha256 != expected:
                raise ValueError("broken transformation audit chain")
            expected = record.output_sha256
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_sha256": self.initial_sha256,
            "current_sha256": self.current_sha256,
            "records": [record.to_dict() for record in self.records],
            "verified_chain": self.verify(),
        }
