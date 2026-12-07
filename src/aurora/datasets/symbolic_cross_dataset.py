"""Apply a frozen AURORA expression-tree equation across compatible datasets.

The evaluator consumes an already-discovered equation and never optimizes or
refits coefficients on either evaluation dataset.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from aurora.datasets.compatibility import compare_dataset_compatibility
from aurora.datasets.cross_dataset import _manifest, _read_numeric_csv
from aurora.datasets.independence import audit_dataset_independence
from aurora.datasets.manifest import verify_dataset_manifest
from aurora.discovery.expression_tree import Expression, evaluate_expression


@dataclass(frozen=True)
class FrozenSymbolicEquation:
    """A serializable single-output equation in a declared state-variable order."""

    model_id: str
    state_quantities: tuple[str, ...]
    target_quantity: str
    features: tuple[Expression, ...]
    coefficients: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.model_id.strip() or not self.target_quantity.strip():
            raise ValueError("model_id and target_quantity must be non-empty")
        if not self.state_quantities or len(set(self.state_quantities)) != len(self.state_quantities):
            raise ValueError("state_quantities must be non-empty and unique")
        if not self.features or len(self.features) != len(self.coefficients):
            raise ValueError("features and coefficients must be non-empty and aligned")
        if any(not isinstance(feature, Expression) for feature in self.features):
            raise TypeError("features must be allowlisted Expression trees")
        if any(feature.depth > 6 or feature.node_count > 63 for feature in self.features):
            raise ValueError("symbolic equation exceeds AST depth/node safety limits")
        if any(not np.isfinite(value) for value in self.coefficients):
            raise ValueError("equation coefficients must be finite")
        for feature in self.features:
            self._validate_variable_indices(feature)

    def _validate_variable_indices(self, node: Expression) -> None:
        if node.op == "variable" and (node.index is None or node.index >= len(self.state_quantities)):
            raise ValueError("equation references a state outside state_quantities")
        for child in node.children:
            self._validate_variable_indices(child)

    def to_dict(self) -> dict[str, object]:
        def encode(node: Expression) -> dict[str, object]:
            return {
                "op": node.op,
                "index": node.index,
                "value": node.value,
                "children": [encode(child) for child in node.children],
            }

        return {
            "model_id": self.model_id,
            "state_quantities": list(self.state_quantities),
            "target_quantity": self.target_quantity,
            "terms": [
                {"coefficient": coefficient, "expression": encode(feature)}
                for feature, coefficient in zip(self.features, self.coefficients, strict=True)
            ],
        }


def freeze_discovered_equation(
    discovery_report: object,
    *,
    output_index: int,
    state_quantities: tuple[str, ...],
    target_quantity: str,
    model_id: str,
) -> FrozenSymbolicEquation:
    """Freeze one output equation from an AURORA tree-discovery report.

    The caller explicitly maps report state names to manifest quantity names;
    no implicit name/unit assumptions are made.
    """
    if not isinstance(output_index, int) or isinstance(output_index, bool) or output_index < 0:
        raise ValueError("output_index must be a non-negative integer")
    selected_features = getattr(discovery_report, "selected_features", None)
    selected_coefficients = getattr(discovery_report, "selected_coefficients", None)
    state_names = getattr(discovery_report, "state_names", None)
    if not isinstance(selected_features, tuple) or not isinstance(selected_coefficients, tuple):
        raise TypeError("discovery_report must expose selected_features and selected_coefficients tuples")
    if not isinstance(state_names, tuple) or len(state_names) != len(state_quantities):
        raise ValueError("state_quantities must explicitly map every discovery state")
    if output_index >= len(selected_features) or output_index >= len(selected_coefficients):
        raise IndexError("output_index is outside the discovery report equations")
    return FrozenSymbolicEquation(
        model_id=model_id,
        state_quantities=state_quantities,
        target_quantity=target_quantity,
        features=selected_features[output_index],
        coefficients=selected_coefficients[output_index],
    )


@dataclass(frozen=True)
class FrozenSymbolicCrossDatasetReport:
    model_id: str
    source_dataset_id: str
    target_dataset_id: str
    source_sha256: str
    target_sha256: str
    source_rows: int
    target_rows: int
    state_quantities: tuple[str, ...]
    target_quantity: str
    source_rmse: float
    target_rmse: float
    target_mae: float
    target_r2: float | None
    refitted_on_source: bool
    refitted_on_target: bool
    equation: dict[str, object]
    compatibility: dict[str, object]
    independence_status: str
    independence_audit: dict[str, object]
    independent_holdout_verified: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _predict(equation: FrozenSymbolicEquation, states: np.ndarray) -> np.ndarray:
    prediction = np.zeros(states.shape[0], dtype=float)
    for feature, coefficient in zip(equation.features, equation.coefficients, strict=True):
        prediction += coefficient * evaluate_expression(feature, states)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("frozen symbolic equation produced non-finite predictions")
    return prediction


def run_frozen_symbolic_cross_dataset_evaluation(
    equation: FrozenSymbolicEquation,
    source_manifest: str | Path,
    source_csv: str | Path,
    target_manifest: str | Path,
    target_csv: str | Path,
) -> FrozenSymbolicCrossDatasetReport:
    """Evaluate one frozen symbolic equation on source and target without refitting."""
    if not isinstance(equation, FrozenSymbolicEquation):
        raise TypeError("equation must be a FrozenSymbolicEquation")
    source_integrity = verify_dataset_manifest(source_manifest, source_csv)
    target_integrity = verify_dataset_manifest(target_manifest, target_csv)
    if not source_integrity.verified or not target_integrity.verified:
        raise ValueError("source and target manifests must both pass integrity verification")
    gate = compare_dataset_compatibility(source_manifest, target_manifest)
    if not gate.compatible:
        raise ValueError("cross-dataset compatibility rejected: " + "; ".join(gate.reasons))
    independence = audit_dataset_independence(
        source_manifest, source_csv, target_manifest, target_csv
    )
    if independence.reasons:
        raise ValueError("dataset independence audit rejected the pair: " + "; ".join(independence.reasons))

    source_meta, target_meta = _manifest(source_manifest), _manifest(target_manifest)
    source_names, target_names = source_meta["column_names"], target_meta["column_names"]
    source_roles, target_roles = source_meta["column_roles"], target_meta["column_roles"]
    source_quantities, target_quantities = source_meta["column_quantities"], target_meta["column_quantities"]
    assert isinstance(source_names, list) and isinstance(target_names, list)
    assert isinstance(source_roles, list) and isinstance(target_roles, list)
    assert isinstance(source_quantities, list) and isinstance(target_quantities, list)

    source_x_sorted, source_y = _read_numeric_csv(source_csv, source_names, source_roles, source_quantities)
    target_x_sorted, target_y = _read_numeric_csv(target_csv, target_names, target_roles, target_quantities)
    source_order = sorted(q for q, role in zip(source_quantities, source_roles, strict=True) if role == "feature")
    target_order = sorted(q for q, role in zip(target_quantities, target_roles, strict=True) if role == "feature")
    if set(source_order) != set(equation.state_quantities) or set(target_order) != set(equation.state_quantities):
        raise ValueError("dataset feature quantities must exactly match equation state_quantities")
    if gate.target_quantity != equation.target_quantity:
        raise ValueError("dataset target quantity does not match the frozen equation output")

    source_columns = {quantity: source_x_sorted[:, index] for index, quantity in enumerate(source_order)}
    target_columns = {quantity: target_x_sorted[:, index] for index, quantity in enumerate(target_order)}
    scales = dict(gate.target_to_source_scales)
    source_x = np.column_stack([source_columns[q] for q in equation.state_quantities])
    target_x = np.column_stack([target_columns[q] * scales[q] for q in equation.state_quantities])
    target_y = target_y * scales[equation.target_quantity]

    source_prediction = _predict(equation, source_x)
    target_prediction = _predict(equation, target_x)
    source_residual = source_y - source_prediction
    target_residual = target_y - target_prediction
    total = float(np.sum((target_y - np.mean(target_y)) ** 2))
    r2 = None if total <= np.finfo(float).eps else float(1.0 - np.sum(target_residual ** 2) / total)
    return FrozenSymbolicCrossDatasetReport(
        model_id=equation.model_id,
        source_dataset_id=source_integrity.dataset_id,
        target_dataset_id=target_integrity.dataset_id,
        source_sha256=hashlib.sha256(Path(source_csv).read_bytes()).hexdigest(),
        target_sha256=hashlib.sha256(Path(target_csv).read_bytes()).hexdigest(),
        source_rows=int(source_x.shape[0]),
        target_rows=int(target_x.shape[0]),
        state_quantities=equation.state_quantities,
        target_quantity=equation.target_quantity,
        source_rmse=float(np.sqrt(np.mean(source_residual ** 2))),
        target_rmse=float(np.sqrt(np.mean(target_residual ** 2))),
        target_mae=float(np.mean(np.abs(target_residual))),
        target_r2=r2,
        refitted_on_source=False,
        refitted_on_target=False,
        equation=equation.to_dict(),
        compatibility=gate.to_dict(),
        independence_status=independence.status,
        independence_audit=independence.to_dict(),
        independent_holdout_verified=independence.safe_for_independent_holdout,
    )
