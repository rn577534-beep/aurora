"""Small registry for independently developed scientific engines."""

from __future__ import annotations

from aurora.engines.base import ScientificEngine


class EngineRegistry:
    """Register and retrieve engines by their stable name."""

    def __init__(self) -> None:
        self._engines: dict[str, ScientificEngine] = {}

    def register(self, engine: ScientificEngine) -> None:
        if engine.name in self._engines:
            raise ValueError(f"engine already registered: {engine.name}")
        self._engines[engine.name] = engine

    def get(self, name: str) -> ScientificEngine:
        try:
            return self._engines[name]
        except KeyError as exc:
            raise KeyError(f"unknown scientific engine: {name}") from exc

    def list_engines(self) -> list[dict[str, str]]:
        return [
            {"name": engine.name, "version": engine.version}
            for engine in sorted(self._engines.values(), key=lambda item: item.name)
        ]
