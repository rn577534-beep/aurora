from __future__ import annotations

import hashlib
import json

import pytest

from aurora.datasets.symbolic_cross_dataset import (
    FrozenSymbolicEquation,
    run_frozen_symbolic_cross_dataset_evaluation,
)
from aurora.discovery.expression_tree import Expression


def test_frozen_symbolic_equation_transfers_across_units_without_refitting(tmp_path):
    def _write_dataset(root, dataset_id, *, feature_unit, target_unit, feature_values, target_values):
        csv_path = root / f"{dataset_id}.csv"
        csv_path.write_text("time,position\\n" + "".join(f"{x},{y}\\n" for x, y in zip(feature_values, target_values, strict=True)), encoding="utf-8")
        payload = {"dataset_id": dataset_id, "title": dataset_id, "license": "CC BY 4.0", "retrieved_at_utc": "2026-12-07T12:00:00+00:00", "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(), "row_count": len(feature_values), "column_names": ["time", "position"], "column_units": [feature_unit, target_unit], "column_roles": ["feature", "target"], "column_quantities": ["time", "position"], "phenomenon": "uniform_motion"}
        manifest_path = root / f"{dataset_id}.provenance.json"
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")
        return manifest_path, csv_path

    source_manifest, source_csv = _write_dataset(
        tmp_path, "symbolic-source", feature_unit="s", target_unit="m",
        feature_values=[0, 1, 2, 3], target_values=[0, 2, 4, 6],
    )
    target_manifest, target_csv = _write_dataset(
        tmp_path, "symbolic-target", feature_unit="ms", target_unit="cm",
        feature_values=[4000, 5000, 6000], target_values=[800, 1000, 1200],
    )
    equation = FrozenSymbolicEquation(
        model_id="linear-motion-tree-v1",
        state_quantities=("time",),
        target_quantity="position",
        features=(Expression("variable", index=0),),
        coefficients=(2.0,),
    )
    report = run_frozen_symbolic_cross_dataset_evaluation(
        equation, source_manifest, source_csv, target_manifest, target_csv
    )
    assert report.source_rmse == pytest.approx(0.0, abs=1e-10)
    assert report.target_rmse == pytest.approx(0.0, abs=1e-10)
    assert report.target_mae == pytest.approx(0.0, abs=1e-10)
    assert report.refitted_on_source is False
    assert report.refitted_on_target is False
    assert report.equation["model_id"] == "linear-motion-tree-v1"


def test_frozen_symbolic_equation_rejects_out_of_range_variable():
    with pytest.raises(ValueError, match="outside state_quantities"):
        FrozenSymbolicEquation(
            model_id="bad",
            state_quantities=("time",),
            target_quantity="position",
            features=(Expression("variable", index=2),),
            coefficients=(1.0,),
        )


def test_frozen_symbolic_evaluator_rejects_wrong_feature_schema(tmp_path):
    def _write_dataset(root, dataset_id, *, feature_unit, target_unit, feature_values, target_values):
        csv_path = root / f"{dataset_id}.csv"
        csv_path.write_text("time,position\\n" + "".join(f"{x},{y}\\n" for x, y in zip(feature_values, target_values, strict=True)), encoding="utf-8")
        payload = {"dataset_id": dataset_id, "title": dataset_id, "license": "CC BY 4.0", "retrieved_at_utc": "2026-12-07T12:00:00+00:00", "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(), "row_count": len(feature_values), "column_names": ["time", "position"], "column_units": [feature_unit, target_unit], "column_roles": ["feature", "target"], "column_quantities": ["time", "position"], "phenomenon": "uniform_motion"}
        manifest_path = root / f"{dataset_id}.provenance.json"
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")
        return manifest_path, csv_path

    source_manifest, source_csv = _write_dataset(
        tmp_path, "wrong-schema-source", feature_unit="s", target_unit="m",
        feature_values=[0, 1, 2], target_values=[0, 2, 4],
    )
    target_manifest, target_csv = _write_dataset(
        tmp_path, "wrong-schema-target", feature_unit="s", target_unit="m",
        feature_values=[3, 4, 5], target_values=[6, 8, 10],
    )
    equation = FrozenSymbolicEquation(
        model_id="wrong-schema",
        state_quantities=("velocity",),
        target_quantity="position",
        features=(Expression("variable", index=0),),
        coefficients=(2.0,),
    )
    with pytest.raises(ValueError, match="feature quantities"):
        run_frozen_symbolic_cross_dataset_evaluation(
            equation, source_manifest, source_csv, target_manifest, target_csv
        )
