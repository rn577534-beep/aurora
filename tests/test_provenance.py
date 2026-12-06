import pytest

from aurora.provenance import DatasetRecord, ExperimentRecord


def test_dataset_record_requires_source_license_and_digest():
    record = DatasetRecord(
        dataset_id="demo-trajectory-v1",
        title="Example measured trajectory",
        source_uri="https://data.example.org/trajectory.csv",
        license="CC-BY-4.0",
        retrieved_at="2026-12-07T10:00:00+00:00",
        sha256="a" * 64,
        transformations=("converted time column to seconds",),
    )
    assert record.to_dict()["license"] == "CC-BY-4.0"


@pytest.mark.parametrize(
    "overrides",
    [
        {"license": ""},
        {"source_uri": "file:///private/data.csv"},
        {"sha256": "not-a-digest"},
        {"retrieved_at": "yesterday"},
    ],
)
def test_dataset_record_rejects_incomplete_provenance(overrides):
    values = {
        "dataset_id": "dataset-1",
        "title": "Dataset",
        "source_uri": "https://example.org/data",
        "license": "CC0-1.0",
        "retrieved_at": "2026-12-07T10:00:00+00:00",
        "sha256": "b" * 64,
    }
    values.update(overrides)
    with pytest.raises(ValueError):
        DatasetRecord(**values)


def test_experiment_hash_is_stable_and_order_independent():
    first = ExperimentRecord(
        experiment_id="run-1",
        engine_name="baseline",
        engine_version="0.1",
        dataset_ids=("dataset-1",),
        configuration={"threshold": 0.01, "degree": 2},
    )
    second = ExperimentRecord(
        experiment_id="run-2",
        engine_name="baseline",
        engine_version="0.1",
        dataset_ids=("dataset-1",),
        configuration={"degree": 2, "threshold": 0.01},
    )
    assert first.configuration_hash == second.configuration_hash
    assert len(first.configuration_hash) == 64


def test_experiment_requires_dataset_reference():
    with pytest.raises(ValueError, match="dataset_id"):
        ExperimentRecord(
            experiment_id="run",
            engine_name="baseline",
            engine_version="0.1",
            dataset_ids=(),
            configuration={},
        )
