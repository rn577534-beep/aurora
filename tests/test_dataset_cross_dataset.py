from __future__ import annotations

import hashlib
import json

import pytest

from aurora.datasets.cross_dataset import run_frozen_linear_cross_dataset_evaluation


def _write_dataset(root, dataset_id, *, feature_unit, target_unit, feature_values, target_values):
    csv_path = root / f"{dataset_id}.csv"
    lines = ["time,position"]
    lines.extend(f"{x},{y}" for x, y in zip(feature_values, target_values, strict=True))
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {
        "dataset_id": dataset_id,
        "title": dataset_id,
        "license": "CC BY 4.0",
        "retrieved_at_utc": "2026-12-07T12:00:00+00:00",
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "row_count": len(feature_values),
        "column_names": ["time", "position"],
        "column_units": [feature_unit, target_unit],
        "column_roles": ["feature", "target"],
        "column_quantities": ["time", "position"],
        "phenomenon": "uniform_motion",
    }
    manifest_path = root / f"{dataset_id}.provenance.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return manifest_path, csv_path


def test_frozen_linear_model_generalizes_across_convertible_dataset_units(tmp_path):
    source_manifest, source_csv = _write_dataset(
        tmp_path, "source-motion", feature_unit="s", target_unit="m",
        feature_values=[0, 1, 2, 3], target_values=[2, 5, 8, 11],
    )
    target_manifest, target_csv = _write_dataset(
        tmp_path, "target-motion", feature_unit="ms", target_unit="cm",
        feature_values=[4000, 5000, 6000], target_values=[1400, 1700, 2000],
    )
    report = run_frozen_linear_cross_dataset_evaluation(
        source_manifest, source_csv, target_manifest, target_csv
    )
    assert report.source_rows == 4
    assert report.target_rows == 3
    assert report.coefficients == pytest.approx((3.0,))
    assert report.intercept == pytest.approx(2.0)
    assert report.target_rmse == pytest.approx(0.0, abs=1e-10)
    assert report.target_mae == pytest.approx(0.0, abs=1e-10)
    assert report.refitted_on_target is False


def test_frozen_evaluator_rejects_incompatible_target(tmp_path):
    source_manifest, source_csv = _write_dataset(
        tmp_path, "source", feature_unit="s", target_unit="m",
        feature_values=[0, 1, 2], target_values=[1, 3, 5],
    )
    target_manifest, target_csv = _write_dataset(
        tmp_path, "target", feature_unit="s", target_unit="m",
        feature_values=[0, 1, 2], target_values=[1, 3, 5],
    )
    # A byte-identical target is not an independent holdout.
    target_manifest_payload = json.loads(target_manifest.read_text(encoding="utf-8"))
    source_payload = json.loads(source_manifest.read_text(encoding="utf-8"))
    target_manifest_payload["csv_sha256"] = source_payload["csv_sha256"]
    target_manifest.write_text(json.dumps(target_manifest_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="compatibility rejected"):
        run_frozen_linear_cross_dataset_evaluation(
            source_manifest, source_csv, target_manifest, target_csv
        )


def test_frozen_evaluator_rejects_rank_deficient_source(tmp_path):
    source_manifest, source_csv = _write_dataset(
        tmp_path, "rank-source", feature_unit="s", target_unit="m",
        feature_values=[1, 1, 1], target_values=[2, 3, 4],
    )
    target_manifest, target_csv = _write_dataset(
        tmp_path, "rank-target", feature_unit="s", target_unit="m",
        feature_values=[4, 5], target_values=[8, 10],
    )
    with pytest.raises(ValueError, match="rank deficient"):
        run_frozen_linear_cross_dataset_evaluation(
            source_manifest, source_csv, target_manifest, target_csv
        )


def test_frozen_evaluator_rejects_exact_row_overlap_with_different_file_hashes(tmp_path):
    source_manifest, source_csv = _write_dataset(
        tmp_path, "overlap-source", feature_unit="s", target_unit="m",
        feature_values=[0, 1, 2], target_values=[1, 3, 5],
    )
    target_manifest, target_csv = _write_dataset(
        tmp_path, "overlap-target", feature_unit="s", target_unit="m",
        feature_values=[0, 3, 4], target_values=[1, 7, 9],
    )
    with pytest.raises(ValueError, match="independence audit rejected"):
        run_frozen_linear_cross_dataset_evaluation(
            source_manifest, source_csv, target_manifest, target_csv
        )
