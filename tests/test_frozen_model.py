import copy
import json

import numpy as np
import pytest

from aurora.discovery.frozen_model import (
    evaluate_frozen_model,
    freeze_timeseries_report,
    load_frozen_model,
    validate_frozen_model,
    write_frozen_model,
)
from aurora.discovery.timeseries import run_timeseries_ode_discovery


def _discovered_model(tmp_path):
    from tests.test_timeseries_discovery import _write_fixture

    manifest, data = _write_fixture(tmp_path)
    report = run_timeseries_ode_discovery(
        manifest, data, seed=7, window=7, polynomial_degree=3, max_candidates=32
    )
    return report, freeze_timeseries_report(report)


def test_frozen_model_round_trip_and_replay_without_refitting(tmp_path):
    report, model = _discovered_model(tmp_path)
    states = np.asarray([[0.7], [1.1], [1.8]])
    expected = np.column_stack([
        sum(
            coefficient * __import__(
                "aurora.discovery.expression_tree", fromlist=["evaluate_expression"]
            ).evaluate_expression(
                __import__(
                    "aurora.discovery.frozen_model", fromlist=["_decode_expression"]
                )._decode_expression(feature), states
            )
            for feature, coefficient in zip(
                equation["features"], equation["coefficients"], strict=True
            )
        )
        for equation in model["equations"]
    ])
    path = tmp_path / "frozen-model.json"
    fingerprint = write_frozen_model(path, model)
    loaded = load_frozen_model(path)
    assert loaded["fingerprint"] == fingerprint
    np.testing.assert_allclose(evaluate_frozen_model(loaded, states), expected)
    assert loaded["source"]["data_sha256"] == report.data_sha256


def test_frozen_model_rejects_tampering(tmp_path):
    _, model = _discovered_model(tmp_path)
    altered = copy.deepcopy(model)
    altered["equations"][0]["coefficients"][0] += 1.0
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_frozen_model(altered)


def test_frozen_model_rejects_unallowlisted_expression_even_with_new_hash(tmp_path):
    _, model = _discovered_model(tmp_path)
    altered = copy.deepcopy(model)
    altered["equations"][0]["features"][0] = {"op": "python", "source": "__import__('os')"}
    from aurora.discovery.frozen_model import _fingerprint
    altered["fingerprint"] = _fingerprint(altered)
    with pytest.raises(ValueError, match="non-allowlisted"):
        validate_frozen_model(altered)


def test_frozen_model_replay_rejects_wrong_state_schema(tmp_path):
    _, model = _discovered_model(tmp_path)
    with pytest.raises(ValueError, match="schema"):
        evaluate_frozen_model(model, np.ones((4, 2)))
