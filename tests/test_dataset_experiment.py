from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from aurora.datasets.experiment import (
    frozen_model_from_report,
    load_frozen_linear_model,
    predict_frozen_linear_model,
    run_provenance_linear_experiment,
    save_frozen_linear_model,
)


def _write_grouped_dataset(root, dataset_id="motion"):
    rows = ["time_s,subject_id,position_m"]
    for subject in range(24):
        for time_value in (0.0, 1.0, 2.0, 3.0):
            rows.append(f"{time_value},{subject},{1.5 + 2.25 * time_value}")
    data = ("\n".join(rows) + "\n").encode()
    csv_path = root / f"{dataset_id}.csv"
    csv_path.write_bytes(data)
    payload = {
        "dataset_id": dataset_id,
        "title": dataset_id,
        "source_page": "https://example.org/motion",
        "license": "CC BY 4.0",
        "retrieved_at_utc": "2026-12-07T12:00:00+00:00",
        "csv_sha256": hashlib.sha256(data).hexdigest(),
        "row_count": 96,
        "column_names": ["time_s", "subject_id", "position_m"],
        "column_units": ["s", "1", "m"],
        "column_roles": ["feature", "group", "target"],
        "column_quantities": ["time", "subject", "position"],
        "phenomenon": "uniform_motion",
    }
    manifest_path = root / f"{dataset_id}.provenance.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return manifest_path, csv_path


def test_end_to_end_experiment_uses_group_disjoint_partitions_and_validation_selection(tmp_path):
    manifest, csv_path = _write_grouped_dataset(tmp_path)
    report = run_provenance_linear_experiment(
        manifest, csv_path, experiment_id="grouped-motion-baseline", seed=23
    )
    assert report.train_rows + report.validation_rows + report.test_rows == 96
    assert report.train_groups + report.validation_groups + report.test_groups == 24
    assert min(report.train_groups, report.validation_groups, report.test_groups) >= 1
    assert report.coefficients[0] == pytest.approx(2.25, abs=1e-8)
    assert report.test_rmse < 1e-8
    assert report.selected_alpha == 0.0
    assert len(report.validation_candidates) == 6
    assert report.test_evaluated_once_after_selection is True
    assert report.refitted_on_validation is False
    assert report.refitted_on_test is False
    assert len(report.model_sha256) == 64
    assert len(report.experiment_sha256) == 64
    assert len(report.split_sha256) == 64
    assert len(report.data_sha256) == 64
    assert len(report.manifest_sha256) == 64
    assert report == run_provenance_linear_experiment(
        manifest, csv_path, experiment_id="grouped-motion-baseline", seed=23
    )


def test_experiment_rejects_invalid_regularization_grid(tmp_path):
    manifest, csv_path = _write_grouped_dataset(tmp_path)
    with pytest.raises(ValueError, match="finite non-negative"):
        run_provenance_linear_experiment(
            manifest, csv_path, experiment_id="bad-grid", alpha_grid=(0.0, float("nan"))
        )


def test_experiment_rejects_dataset_without_group_columns(tmp_path):
    manifest, csv_path = _write_grouped_dataset(tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["column_roles"] = ["feature", "metadata", "target"]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    payload["csv_sha256"] = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="no group/identifier columns"):
        run_provenance_linear_experiment(
            manifest, csv_path, experiment_id="no-groups"
        )


def test_frozen_model_artifact_round_trip_replays_predictions_and_detects_tampering(tmp_path):
    manifest, csv_path = _write_grouped_dataset(tmp_path)
    report = run_provenance_linear_experiment(
        manifest, csv_path, experiment_id="replay-motion", seed=23
    )
    model = frozen_model_from_report(report)
    artifact_path = save_frozen_linear_model(model, tmp_path / "models" / "motion.json")
    loaded = load_frozen_linear_model(artifact_path)

    probe = np.asarray([[0.0], [1.5], [3.0]])
    predictions = predict_frozen_linear_model(loaded, probe)
    assert predictions == pytest.approx([1.5, 4.875, 8.25])
    assert loaded.model_sha256 == report.model_sha256
    assert loaded.feature_quantities == ("time",)
    assert loaded.target_quantity == "position"

    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    payload["intercept"] += 1.0
    artifact_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint verification failed"):
        load_frozen_linear_model(artifact_path)


def test_frozen_model_rejects_wrong_feature_shape_and_non_finite_values(tmp_path):
    manifest, csv_path = _write_grouped_dataset(tmp_path)
    report = run_provenance_linear_experiment(
        manifest, csv_path, experiment_id="shape-motion", seed=23
    )
    model = frozen_model_from_report(report)
    with pytest.raises(ValueError, match="declared column count"):
        predict_frozen_linear_model(model, np.ones((2, 2)))
    with pytest.raises(ValueError, match="finite matrix"):
        predict_frozen_linear_model(model, np.asarray([[float("nan")]]))



def test_frozen_artifact_preserves_sorted_feature_quantity_order(tmp_path):
    rows = ["z_value,subject_id,a_value,target"]
    for subject in range(24):
        for time_value in (0.0, 1.0, 2.0, 3.0):
            target = 1.0 + 2.0 * time_value + 3.0 * subject
            rows.append(f"{subject},{subject},{time_value},{target}")
    data = ("\n".join(rows) + "\n").encode()
    csv_path = tmp_path / "two-features.csv"
    csv_path.write_bytes(data)
    manifest = {
        "dataset_id": "two-features",
        "title": "two-features",
        "source_page": "https://example.org/two-features",
        "license": "CC BY 4.0",
        "retrieved_at_utc": "2026-12-07T12:00:00+00:00",
        "csv_sha256": hashlib.sha256(data).hexdigest(),
        "row_count": 96,
        "column_names": ["z_value", "subject_id", "a_value", "target"],
        "column_units": ["1", "1", "s", "1"],
        "column_roles": ["feature", "group", "feature", "target"],
        "column_quantities": ["zeta", "subject", "alpha", "result"],
        "phenomenon": "synthetic_software_fixture",
    }
    manifest_path = tmp_path / "two-features.provenance.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = run_provenance_linear_experiment(
        manifest_path, csv_path, experiment_id="two-feature-order", seed=23
    )
    assert report.feature_quantities == ("alpha", "zeta")
    assert report.coefficients == pytest.approx((2.0, 3.0), abs=1e-8)
    model = load_frozen_linear_model(
        save_frozen_linear_model(
            frozen_model_from_report(report), tmp_path / "two-feature-model.json"
        )
    )
    assert model.feature_quantities == ("alpha", "zeta")
    assert predict_frozen_linear_model(model, np.asarray([[2.0, 4.0]]))[0] == pytest.approx(17.0)


def _write_symbolic_grouped_dataset(root):
    rows = ["input_x,subject_id,response"]
    for subject in range(24):
        for x_value in (-1.0, -0.5, 0.0, 0.5, 1.0):
            response = 0.4 + 0.7 * np.sin(x_value)
            rows.append(f"{x_value},{subject},{response}")
    data = ("\n".join(rows) + "\n").encode()
    csv_path = root / "symbolic.csv"
    csv_path.write_bytes(data)
    manifest = {
        "dataset_id": "symbolic-motion",
        "title": "symbolic-motion",
        "source_page": "https://example.org/symbolic-motion",
        "license": "CC BY 4.0",
        "retrieved_at_utc": "2026-12-07T12:00:00+00:00",
        "csv_sha256": hashlib.sha256(data).hexdigest(),
        "row_count": 120,
        "column_names": ["input_x", "subject_id", "response"],
        "column_units": ["1", "1", "1"],
        "column_roles": ["feature", "group", "target"],
        "column_quantities": ["input", "subject", "response"],
        "phenomenon": "synthetic_software_fixture",
    }
    manifest_path = root / "symbolic.provenance.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, csv_path


def test_provenance_symbolic_discovery_freezes_and_replays_model(tmp_path):
    from aurora.datasets.experiment import (
        load_frozen_symbolic_model,
        predict_frozen_symbolic_model,
        run_provenance_symbolic_experiment,
        save_frozen_symbolic_model,
    )

    manifest, csv_path = _write_symbolic_grouped_dataset(tmp_path)
    report, model = run_provenance_symbolic_experiment(
        manifest,
        csv_path,
        experiment_id="symbolic-sine-v1",
        seed=19,
        max_terms=3,
        max_candidates=48,
    )
    assert report.train_rows + report.validation_rows + report.test_rows == 120
    assert report.train_groups + report.validation_groups + report.test_groups == 24
    assert min(report.train_groups, report.validation_groups, report.test_groups) >= 1
    assert report.candidate_count > 0
    assert len(report.selected_terms) == len(report.coefficients)
    assert report.test_evaluated_once_after_selection is True
    assert report.refitted_on_validation is False
    assert report.refitted_on_test is False
    assert len(report.model_sha256) == 64
    assert len(report.experiment_sha256) == 64

    artifact = save_frozen_symbolic_model(model, tmp_path / "models" / "sine.json")
    loaded = load_frozen_symbolic_model(artifact)
    probe = np.asarray([[-0.75], [0.25], [0.8]])
    predictions = predict_frozen_symbolic_model(loaded, probe)
    assert predictions.shape == (3,)
    assert np.isfinite(predictions).all()
    assert loaded.model_sha256 == report.model_sha256
    assert loaded.feature_quantities == ("input",)
    assert loaded.target_quantity == "response"


def test_frozen_symbolic_artifact_detects_tampering_and_invalid_ast(tmp_path):
    from aurora.datasets.experiment import (
        load_frozen_symbolic_model,
        run_provenance_symbolic_experiment,
        save_frozen_symbolic_model,
    )

    manifest, csv_path = _write_symbolic_grouped_dataset(tmp_path)
    _, model = run_provenance_symbolic_experiment(
        manifest, csv_path, experiment_id="symbolic-tamper-v1",
        seed=19, max_candidates=32,
    )
    artifact = save_frozen_symbolic_model(model, tmp_path / "symbolic.json")
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    payload["coefficients"][0] += 0.5
    artifact.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint verification failed"):
        load_frozen_symbolic_model(artifact)

    payload["coefficients"][0] -= 0.5
    payload["features"][0]["op"] = "execute_python"
    artifact.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_frozen_symbolic_model(artifact)



def test_frozen_symbolic_artifact_rejects_out_of_range_variable_index(tmp_path):
    from aurora.datasets.experiment import (
        load_frozen_symbolic_model,
        run_provenance_symbolic_experiment,
        save_frozen_symbolic_model,
    )

    manifest, csv_path = _write_symbolic_grouped_dataset(tmp_path)
    _, model = run_provenance_symbolic_experiment(
        manifest, csv_path, experiment_id="symbolic-index-v1",
        seed=19, max_candidates=32,
    )
    artifact = save_frozen_symbolic_model(model, tmp_path / "index.json")
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    variable = next(
        (
            node
            for feature in payload["features"]
            for node in _walk_json_nodes(feature)
            if node["op"] == "variable"
        ),
        None,
    )
    if variable is None:
        pytest.skip("the bounded selected model contains no variable node")
    variable["index"] = 5
    artifact.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid"):
        load_frozen_symbolic_model(artifact)


def _walk_json_nodes(node):
    yield node
    for child in node["children"]:
        yield from _walk_json_nodes(child)
