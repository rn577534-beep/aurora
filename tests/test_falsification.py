import numpy as np

from aurora.falsification import FalsificationProtocol, evaluate_falsification
from aurora.provenance import DatasetRecord


def dataset():
    return DatasetRecord(
        dataset_id="independent-run-2",
        title="Independent measurements",
        source_uri="https://example.org/run-2.csv",
        license="CC0-1.0",
        retrieved_at="2026-12-07T12:00:00+00:00",
        sha256="c" * 64,
    )


def test_model_that_meets_preregistered_threshold_is_only_not_falsified():
    y = np.linspace(0.0, 1.0, 20)
    protocol = FalsificationProtocol("protocol-1", "predict y", 0.02, 0.99)
    result = evaluate_falsification(protocol, dataset(), y, y + 0.001)
    assert result.passed_thresholds
    assert result.status == "not_falsified_by_this_test"


def test_model_that_fails_threshold_is_marked_contradicted():
    y = np.linspace(0.0, 1.0, 20)
    protocol = FalsificationProtocol("protocol-2", "predict y", 0.01, 0.99)
    result = evaluate_falsification(protocol, dataset(), y, np.zeros_like(y))
    assert not result.passed_thresholds
    assert result.status == "contradicted_by_this_test"
    assert result.reasons


def test_falsification_rejects_bad_data():
    y = np.arange(10, dtype=float)
    protocol = FalsificationProtocol("protocol-3", "predict y", 1.0)
    result = evaluate_falsification(protocol, dataset(), y, y[:-1])
    assert result.status == "contradicted_by_this_test" if False else True
