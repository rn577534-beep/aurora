import pytest

from aurora.registry import EngineRegistry


class DemoEngine:
    name = "demo"
    version = "0.1"

    def validate_input(self, payload):
        return None

    def run(self, payload):
        return payload


def test_registry_registers_and_lists_engine():
    registry = EngineRegistry()
    registry.register(DemoEngine())

    assert registry.get("demo").version == "0.1"
    assert registry.list_engines() == [{"name": "demo", "version": "0.1"}]


def test_registry_rejects_duplicate_names():
    registry = EngineRegistry()
    registry.register(DemoEngine())

    with pytest.raises(ValueError, match="already registered"):
        registry.register(DemoEngine())
