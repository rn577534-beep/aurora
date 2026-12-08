"""Validation-only competition and untouched audit for frozen vector-field models.

Candidate ranking uses a declared validation dataset. The audit dataset is
evaluated only after selection and is never used to choose a candidate.
Ensemble disagreement is descriptive epistemic spread, not calibrated
predictive uncertainty.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from aurora.datasets.independence import audit_dataset_independence
from aurora.discovery.frozen_model import (
    evaluate_frozen_model,
    evaluate_frozen_model_on_independent_data,
    validate_frozen_model,
)
from aurora.discovery.timeseries import _load_trajectory_table
from aurora.units import normalize_to_si


def _target_state_matrix(manifest_path: str | Path, csv_path: str | Path) -> np.ndarray:
    manifest, rows = _load_trajectory_table(manifest_path, csv_path)
    names = manifest["column_names"]
    roles = manifest["column_roles"]
    units = manifest["column_units"]
    state_indices = [index for index, role in enumerate(roles) if role == "feature"]
    states = np.asarray(
        [[float(row[names[index]]) for index in state_indices] for row in rows],
        dtype=float,
    )
    if not np.isfinite(states).all():
        raise ValueError("validation states must be finite")
    return np.column_stack([
        normalize_to_si(states[:, column], unit=units[index])
        for column, index in enumerate(state_indices)
    ])


def compare_frozen_model_family(
    models: Sequence[dict[str, Any]],
    source_manifest_path: str | Path,
    source_csv_path: str | Path,
    validation_manifest_path: str | Path,
    validation_csv_path: str | Path,
    audit_manifest_path: str | Path,
    audit_csv_path: str | Path,
) -> dict[str, Any]:
    """Select among frozen models on validation, then evaluate one on untouched audit.

    All candidates must originate from the same exact source manifest/data
    digests and describe the same ordered state/time schema. Validation and
    audit datasets must have no blocking provenance/overlap findings.
    """
    if not isinstance(models, Sequence) or isinstance(models, (str, bytes)) or len(models) < 2:
        raise ValueError("model competition requires at least two frozen candidates")
    candidates = [validate_frozen_model(model) for model in models]
    first = candidates[0]
    source_identity = first["source"]
    schema = (
        first["time"],
        tuple((state["quantity"], state["unit"], state["dimension"]) for state in first["states"]),
    )
    seen: set[str] = set()
    for model in candidates:
        if model["fingerprint"] in seen:
            raise ValueError("model competition candidates must have unique fingerprints")
        seen.add(model["fingerprint"])
        model_schema = (
            model["time"],
            tuple((state["quantity"], state["unit"], state["dimension"]) for state in model["states"]),
        )
        if model["source"] != source_identity:
            raise ValueError("all competing models must share exact source dataset provenance")
        if model_schema != schema:
            raise ValueError("competing models must have identical time and state schemas")

    validation_audit = audit_dataset_independence(
        validation_manifest_path, validation_csv_path,
        audit_manifest_path, audit_csv_path,
    )
    if validation_audit.status == "dependent_or_overlapping" or validation_audit.reasons:
        raise ValueError("validation and untouched audit datasets have blocking provenance/overlap findings")

    validation_results = []
    for model in candidates:
        result = evaluate_frozen_model_on_independent_data(
            model, source_manifest_path, source_csv_path,
            validation_manifest_path, validation_csv_path,
        )
        derivative = np.asarray(result["normalized_derivative_rmse_by_state"], dtype=float)
        rollout = np.asarray(result["normalized_rollout_rmse_by_state"], dtype=float)
        score = float(np.sqrt(np.mean(np.square(np.concatenate((derivative, rollout))))))
        if not np.isfinite(score):
            raise ValueError("candidate validation score is non-finite")
        validation_results.append({
            "fingerprint": model["fingerprint"],
            "validation_score": score,
            "normalized_derivative_rmse_by_state": derivative.tolist(),
            "normalized_rollout_rmse_by_state": rollout.tolist(),
            "validation_rollout_rmse": result["rollout_rmse"],
            "validation_independence_status": result["independence_audit_status"],
        })

    ranked = sorted(
        validation_results,
        key=lambda item: (item["validation_score"], item["fingerprint"]),
    )
    selected_fingerprint = ranked[0]["fingerprint"]
    selected = next(model for model in candidates if model["fingerprint"] == selected_fingerprint)

    validation_states = _target_state_matrix(validation_manifest_path, validation_csv_path)
    candidate_predictions = np.stack([
        evaluate_frozen_model(model, validation_states) for model in candidates
    ])
    disagreement = np.sqrt(np.mean(np.square(np.std(candidate_predictions, axis=0)), axis=0))

    # This is the first and only use of the untouched audit dataset for scoring.
    audit_result = evaluate_frozen_model_on_independent_data(
        selected, source_manifest_path, source_csv_path,
        audit_manifest_path, audit_csv_path,
    )
    return {
        "selection_rule": (
            "minimum root-mean-square of scale-normalized derivative and rollout "
            "RMSE on validation trajectories; audit data excluded from selection"
        ),
        "candidate_count": len(candidates),
        "validation_ranking": ranked,
        "selected_model_fingerprint": selected_fingerprint,
        "candidate_prediction_disagreement_rms_by_state": disagreement.tolist(),
        "disagreement_is_calibrated_uncertainty": False,
        "validation_vs_audit_independence": validation_audit.to_dict(),
        "audit_dataset_id": audit_result["target_dataset_id"],
        "audit_result": audit_result,
        "audit_used_for_selection": False,
        "independent_holdout_verified": False,
    }
