"""Stable contracts for scientific engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class ScientificEngine(ABC, Generic[InputT, OutputT]):
    """Base contract for a deterministic or stochastic scientific engine."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable engine identifier."""

    @property
    @abstractmethod
    def version(self) -> str:
        """Engine version."""

    @abstractmethod
    def validate_input(self, payload: InputT) -> None:
        """Raise ValueError when the input is invalid."""

    @abstractmethod
    def run(self, payload: InputT) -> OutputT:
        """Execute the engine and return a structured result."""

    def describe(self) -> dict[str, Any]:
        """Return basic engine metadata."""
        return {"name": self.name, "version": self.version}
