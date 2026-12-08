"""Bounded generation of competing frozen candidates from one source dataset."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from aurora.discovery.frozen_model import freeze_timeseries_report
from aurora.discovery.timeseries import run_timeseries_ode_discovery


DEFAULT_SEARCH_CONFIGURATIONS = (
    {"max_candidates": 32, "max_depth": 2, "max_nodes": 4},
    {"max_candidates": 64, "max_depth": 2, "max_nodes": 4},
    {"max_candidates": 64, "max_depth": 3, "max_nodes": 7},
    {"max_candidates": 128, "max_depth": 3, "max_nodes": 7},
)


def generate_frozen_model_candidates(
    manifest_path: str | Path,
    csv_path: str | Path,
    *,
    seed: int = 42,
    window: int = 7,
    polynomial_degree: int = 3,
    configurations: Sequence[dict[str, int]] = DEFAULT_SEARCH_CONFIGURATIONS,
) -> list[dict[str, Any]]:
    """Run reproducible bounded search variants against identical source/splits."""
    if not configurations or len(configurations) < 2:
        raise ValueError("candidate generation requires at least two search configurations")
    candidates = []
    fingerprints: set[str] = set()
    source_identity = None
    split_identity = None
    for config in configurations:
        if not isinstance(config, dict) or set(config) != {
            "max_candidates", "max_depth", "max_nodes"
        } or any(type(value) is not int for value in config.values()):
            raise ValueError("each candidate configuration must declare integer search bounds")
        if not 1 <= config["max_candidates"] <= 256:
            raise ValueError("max_candidates must be between 1 and 256")
        if not 1 <= config["max_depth"] <= 4 or not 1 <= config["max_nodes"] <= 31:
            raise ValueError("candidate tree bounds are outside supported limits")
        report = run_timeseries_ode_discovery(
            manifest_path,
            csv_path,
            seed=seed,
            window=window,
            polynomial_degree=polynomial_degree,
            **config,
        )
        model = freeze_timeseries_report(report)
        identity = model["source"]
        split = model["source"]["split_sha256"]
        if source_identity is None:
            source_identity, split_identity = identity, split
        elif identity != source_identity or split != split_identity:
            raise RuntimeError("candidate generation changed source provenance or trajectory split")
        if model["fingerprint"] in fingerprints:
            continue
        fingerprints.add(model["fingerprint"])
        candidates.append(model)
    if len(candidates) < 2:
        raise ValueError("search configurations did not produce distinct frozen candidates")
    return candidates
