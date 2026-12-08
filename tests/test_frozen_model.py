import copy
import csv
import hashlib
import json

import numpy as np
import pytest

from aurora.discovery.candidate_generation import generate_frozen_model_candidates
from aurora.discovery.frozen_model import (
    evaluate_frozen_model,
    evaluate_frozen_model_on_independent_data,
    freeze_timeseries_report,
    load_frozen_model,
    validate_frozen_model,
    write_frozen_model,
)
from aurora.discovery.model_competition import compare_frozen_model_family
from aurora.discovery.timeseries import run_timeseries_ode_discovery


def _discovered_model(tmp_path, *, max_candidates=32):
    path = tmp_path / "decay.csv"
    rows = []
    for trajectory in range(9):
        initial = 0.5 + 0.1 * trajectory
        for time in np.linspace(0.0, 2.0, 21):
            rows.append({
                "trajectory": f"traj-{trajectory}",
                "time": f"{time:.12g}",
                "state": f"{initial * np.exp(-0.4 * time):.16g}",
                "state_sigma": f"{0.02 * initial * np.exp(-0.4 * time):.16g}",
            })
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["trajectory", "time", "state", "state_sigma"])
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "dataset_id": "synthetic-time-series-software-fixture",
        "title": "Synthetic exponential-decay software fixture",
        "license": "CC0-1.0",
        "retrieved_at_utc": "2026-12-08T00:00:00Z",
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "row_count": len(rows),
        "column_names": ["trajectory", "time", "state", "state_sigma"],
        "column_units": ["1", "s", "1", "1"],
        "column_roles": ["group", "time", "feature", "metadata"],
        "column_quantities": ["trajectory_id", "time", "dimensionless_state", "dimensionless_state_sigma"],
        "measurement_uncertainty_columns": {"dimensionless_state": "state_sigma"},
        "measurement_uncertainty_kind": "standard_deviation",
        "phenomenon": "synthetic software fixture",
        "experimental_unit": "synthetic trajectory",
    }
    manifest_path = tmp_path / "decay.provenance.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report = run_timeseries_ode_discovery(
        manifest_path, path, seed=7, window=7, polynomial_degree=3, max_candidates=max_candidates
    )
    return report, freeze_timeseries_report(report)


def test_frozen_model_round_trip_and_replay_without_refitting(tmp_path):
    report, model = _discovered_model(tmp_path)
    states = np.asarray([[0.7], [1.1], [1.8]])
    expected = evaluate_frozen_model(model, states)
    path = tmp_path / "frozen-model.json"
    fingerprint = write_frozen_model(path, model)
    loaded = load_frozen_model(path)
    assert loaded["fingerprint"] == fingerprint
    np.testing.assert_allclose(evaluate_frozen_model(loaded, states), expected)
    assert loaded["source"]["data_sha256"] == report.data_sha256
    assert loaded["discovery"]["split_seed"] == report.split_seed
    assert loaded["discovery"]["search_configuration"]["window"] == 7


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



def _write_shifted_fixture(tmp_path, name, trajectory_offset):
    path = tmp_path / f"{name}.csv"
    rows = []
    for trajectory in range(9):
        initial = 0.5 + 0.1 * (trajectory + trajectory_offset)
        for time in np.linspace(0.0, 2.0, 21):
            state = initial * np.exp(-0.4 * time)
            rows.append({
                "trajectory": f"traj-{trajectory + trajectory_offset}",
                "time": f"{time:.12g}",
                "state": f"{state:.16g}",
                "state_sigma": f"{0.02 * state:.16g}",
            })
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["trajectory", "time", "state", "state_sigma"]
        )
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "dataset_id": f"{name}-dataset",
        "title": f"{name} synthetic software fixture",
        "license": "CC0-1.0",
        "retrieved_at_utc": "2026-12-08T00:00:00Z",
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "row_count": len(rows),
        "column_names": ["trajectory", "time", "state", "state_sigma"],
        "column_units": ["1", "s", "1", "1"],
        "column_roles": ["group", "time", "feature", "metadata"],
        "column_quantities": [
            "trajectory_id", "time", "dimensionless_state", "dimensionless_state_sigma"
        ],
        "measurement_uncertainty_columns": {"dimensionless_state": "state_sigma"},
        "measurement_uncertainty_kind": "standard_deviation",
        "phenomenon": "synthetic software fixture",
        "experimental_unit": "synthetic trajectory",
    }
    manifest_path = tmp_path / f"{name}.provenance.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, path


def test_frozen_model_audits_and_scores_new_dataset_without_refitting(tmp_path):
    _, model = _discovered_model(tmp_path)
    source_manifest, source_csv = tmp_path / "decay.provenance.json", tmp_path / "decay.csv"
    target_manifest, target_csv = _write_shifted_fixture(tmp_path, "shifted", 100)
    result = evaluate_frozen_model_on_independent_data(
        model, source_manifest, source_csv, target_manifest, target_csv
    )
    assert result["refitted"] is False
    assert result["target_dataset_id"] == "shifted-dataset"
    assert len(result["target_manifest_sha256"]) == 64
    assert len(result["target_data_sha256"]) == 64
    assert result["independent_holdout_verified"] is False
    assert result["independence_audit_status"] == "independence_not_established"
    assert result["observations"] > 0
    assert result["trajectories"] == 9
    assert np.isfinite(result["rmse_by_state"]).all()
    assert np.isfinite(result["normalized_derivative_rmse_by_state"]).all()
    assert np.isfinite(result["normalized_rollout_rmse_by_state"]).all()
    assert np.isfinite(result["rollout_rmse_by_state"]).all()
    assert np.isfinite([result["rollout_rmse"], result["rollout_mae"]]).all()
    assert result["measurement_uncertainty_kind"] == "standard_deviation"
    assert np.isfinite(result["measurement_standardized_rollout_rmse_by_state"]["dimensionless_state"])
    assert 0.0 <= result["rollout_residual_within_1_96_measurement_sigma_by_state"]["dimensionless_state"] <= 1.0
    assert result["model_uncertainty_estimated"] is False
    assert result["source_evidence_readiness"]["independence_proven"] is False
    assert result["target_evidence_readiness"]["metadata_complete"] is False
    assert result["target_evidence_readiness"]["ready_for_uncertainty_aware_validation"] is False


def test_frozen_model_external_evaluation_rejects_overlap(tmp_path):
    _, model = _discovered_model(tmp_path)
    manifest, data = tmp_path / "decay.provenance.json", tmp_path / "decay.csv"
    with pytest.raises(ValueError, match="blocking provenance"):
        evaluate_frozen_model_on_independent_data(
            model, manifest, data, manifest, data
        )


def test_frozen_model_external_evaluation_rejects_invalid_measurement_sigma(tmp_path):
    _, model = _discovered_model(tmp_path)
    manifest_path, csv_path = _write_shifted_fixture(tmp_path, "shifted", 100)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    rows[0]["state_sigma"] = "0"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["csv_sha256"] = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    source_manifest, source_csv = tmp_path / "decay.provenance.json", tmp_path / "decay.csv"
    with pytest.raises(ValueError, match="finite and positive"):
        evaluate_frozen_model_on_independent_data(
            model, source_manifest, source_csv, manifest_path, csv_path
        )


def test_frozen_model_external_evaluation_rejects_uncertainty_unit_mismatch(tmp_path):
    _, model = _discovered_model(tmp_path)
    manifest_path, csv_path = _write_shifted_fixture(tmp_path, "shifted", 100)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["column_units"][3] = "s"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    source_manifest, source_csv = tmp_path / "decay.provenance.json", tmp_path / "decay.csv"
    with pytest.raises(ValueError, match="uncertainty units"):
        evaluate_frozen_model_on_independent_data(
            model, source_manifest, source_csv, manifest_path, csv_path
        )


def test_frozen_model_competition_selects_on_validation_then_audits_once(tmp_path):
    _, candidate_a = _discovered_model(tmp_path, max_candidates=16)
    _, candidate_b = _discovered_model(tmp_path, max_candidates=32)
    source_manifest, source_csv = tmp_path / "decay.provenance.json", tmp_path / "decay.csv"
    validation_manifest, validation_csv = _write_shifted_fixture(tmp_path, "validation", 100)
    audit_manifest, audit_csv = _write_shifted_fixture(tmp_path, "untouched-audit", 200)

    result = compare_frozen_model_family(
        [candidate_a, candidate_b],
        source_manifest, source_csv,
        validation_manifest, validation_csv,
        audit_manifest, audit_csv,
    )
    assert result["candidate_count"] == 2
    assert len(result["validation_ranking"]) == 2
    assert result["selected_model_fingerprint"] == result["validation_ranking"][0]["fingerprint"]
    assert result["audit_used_for_selection"] is False
    assert result["independent_holdout_verified"] is False
    assert result["audit_dataset_id"] == "untouched-audit-dataset"
    assert result["audit_result"]["refitted"] is False
    assert result["disagreement_is_calibrated_uncertainty"] is False
    assert len(result["candidate_prediction_disagreement_rms_by_state"]) == 1


def test_frozen_model_competition_requires_distinct_candidates(tmp_path):
    _, candidate = _discovered_model(tmp_path)
    source_manifest, source_csv = tmp_path / "decay.provenance.json", tmp_path / "decay.csv"
    validation_manifest, validation_csv = _write_shifted_fixture(tmp_path, "validation", 100)
    audit_manifest, audit_csv = _write_shifted_fixture(tmp_path, "untouched-audit", 200)
    with pytest.raises(ValueError, match="unique fingerprints"):
        compare_frozen_model_family(
            [candidate, candidate],
            source_manifest, source_csv,
            validation_manifest, validation_csv,
            audit_manifest, audit_csv,
        )


def test_candidate_generation_keeps_source_and_split_fixed(tmp_path):
    manifest_path, csv_path = tmp_path / "decay.provenance.json", tmp_path / "decay.csv"
    _discovered_model(tmp_path)
    candidates = generate_frozen_model_candidates(
        manifest_path,
        csv_path,
        seed=7,
        window=7,
        polynomial_degree=3,
        configurations=[
            {"max_candidates": 16, "max_depth": 2, "max_nodes": 4},
            {"max_candidates": 32, "max_depth": 2, "max_nodes": 4},
        ],
    )
    assert len(candidates) == 2
    assert len({item["fingerprint"] for item in candidates}) == 2
    assert len({item["source"]["manifest_sha256"] for item in candidates}) == 1
    assert len({item["source"]["data_sha256"] for item in candidates}) == 1
    assert len({item["source"]["split_sha256"] for item in candidates}) == 1


def test_candidate_generation_rejects_single_configuration(tmp_path):
    manifest_path, csv_path = tmp_path / "decay.provenance.json", tmp_path / "decay.csv"
    _discovered_model(tmp_path)
    with pytest.raises(ValueError, match="at least two"):
        generate_frozen_model_candidates(
            manifest_path,
            csv_path,
            configurations=[{"max_candidates": 16, "max_depth": 2, "max_nodes": 4}],
        )
