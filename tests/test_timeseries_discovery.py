import csv
import hashlib
import json

import numpy as np
import pytest

from aurora.discovery.timeseries import run_timeseries_ode_discovery


def _write_fixture(tmp_path):
    path = tmp_path / "decay.csv"
    rows = []
    for trajectory in range(9):
        initial = 0.5 + 0.1 * trajectory
        for index, time in enumerate(np.linspace(0.0, 2.0, 21)):
            rows.append({
                "trajectory": f"traj-{trajectory}",
                "time": f"{time:.12g}",
                "state": f"{initial * np.exp(-0.4 * time):.16g}",
            })
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["trajectory", "time", "state"])
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "dataset_id": "synthetic-time-series-software-fixture",
        "title": "Synthetic exponential-decay software fixture",
        "license": "CC0-1.0",
        "retrieved_at_utc": "2026-12-08T00:00:00Z",
        "csv_sha256": digest,
        "row_count": len(rows),
        "column_names": ["trajectory", "time", "state"],
        "column_units": ["1", "s", "1"],
        "column_roles": ["group", "time", "feature"],
        "column_quantities": ["trajectory_id", "time", "dimensionless_state"],
        "phenomenon": "synthetic software fixture",
        "experimental_unit": "synthetic trajectory",
    }
    manifest_path = tmp_path / "decay.provenance.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, path


def test_timeseries_discovery_uses_group_disjoint_trajectories(tmp_path):
    manifest, data = _write_fixture(tmp_path)
    report = run_timeseries_ode_discovery(
        manifest, data, seed=7, window=7, polynomial_degree=3,
        max_candidates=32,
    )
    assert report.train_trajectories + report.validation_trajectories + report.test_trajectories == 9
    assert min(report.train_trajectories, report.validation_trajectories, report.test_trajectories) >= 1
    assert report.time_quantity == "time"
    assert report.sample_interval == pytest.approx(0.1)
    assert len(report.equations) == 1
    assert report.test_rollout_trajectories == report.test_trajectories
    assert np.isfinite([report.test_rollout_rmse, report.test_rollout_mae]).all()
    equation = report.equations[0]
    assert np.isfinite([equation.validation_weighted_rmse, equation.test_rmse,
                        equation.test_mae, equation.mean_test_derivative_se]).all()
    assert "training trajectories" in report.selection_rule
    assert any("initial state as input" in limitation for limitation in report.limitations)


def test_timeseries_discovery_rejects_missing_trajectory_groups(tmp_path):
    manifest, data = _write_fixture(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["column_roles"][0] = "identifier"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="trajectory group"):
        run_timeseries_ode_discovery(manifest, data)


def test_timeseries_discovery_rejects_manifest_header_mismatch(tmp_path):
    manifest, data = _write_fixture(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["column_names"][2] = "renamed_state"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    # Integrity verification must reject the altered manifest before parsing.
    with pytest.raises(ValueError, match="integrity verification failed"):
        run_timeseries_ode_discovery(manifest, data)


def test_timeseries_discovery_filters_dimensionally_invalid_features(tmp_path):
    manifest, data = _write_fixture(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["column_units"][2] = "m"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    report = run_timeseries_ode_discovery(
        manifest, data, seed=7, window=7, polynomial_degree=3,
        max_candidates=32,
    )
    equation = report.equations[0]
    assert "sin(x0)" not in equation.feature_expressions
    assert equation.coefficient_dimensions
    assert report.state_units == ("m",)


def test_timeseries_discovery_rejects_unknown_units(tmp_path):
    manifest, data = _write_fixture(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["column_units"][1] = "fortnight"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported unit"):
        run_timeseries_ode_discovery(manifest, data)


def test_timeseries_discovery_normalizes_declared_units_to_si(tmp_path):
    manifest, data = _write_fixture(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["column_units"][1] = "min"
    payload["column_units"][2] = "cm"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    report = run_timeseries_ode_discovery(
        manifest, data, seed=7, window=7, polynomial_degree=3,
        max_candidates=32,
    )
    assert report.time_unit == "s"
    assert report.state_units == ("m",)
    assert report.sample_interval == pytest.approx(6.0)



def test_timeseries_discovery_supports_irregular_timestamps(tmp_path):
    manifest, data = _write_fixture(tmp_path)
    rows = []
    with data.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        index = int(round(float(row["time"]) * 10))
        time = index * 0.1 + 0.001 * index**2
        trajectory = int(row["trajectory"].split("-")[1])
        initial = 0.5 + 0.1 * trajectory
        row["time"] = f"{time:.12g}"
        row["state"] = f"{initial * np.exp(-0.4 * time):.16g}"
    with data.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["trajectory", "time", "state"])
        writer.writeheader()
        writer.writerows(rows)
    payload = json.loads(manifest.read_text())
    payload["csv_sha256"] = hashlib.sha256(data.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    report = run_timeseries_ode_discovery(
        manifest, data, seed=7, window=7, polynomial_degree=3,
        max_candidates=32,
    )
    assert not report.sampling_uniform
    assert report.sample_interval_min < report.sample_interval_max
    assert report.test_rollout_trajectories == report.test_trajectories
