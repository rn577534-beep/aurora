"""Scientific model-discovery algorithms."""

from aurora.discovery.candidate_generation import generate_frozen_model_candidates
from aurora.discovery.expression_tree import (
    CoupledExpressionBasisFit,
    Expression,
    ExpressionBasisFit,
    TreeDiscoveryReport,
    TreeFit,
    TreeTrial,
    discover_coupled_expression_basis,
    discover_expression_basis,
    discover_expression_tree,
    evaluate_expression,
    fit_expression_constants,
    generate_expression_trees,
    infer_expression_dimension,
    search_expression_trees,
)
from aurora.discovery.frozen_model import (
    audit_frozen_model_dataset_independence,
    evaluate_frozen_model,
    evaluate_frozen_model_on_independent_data,
    freeze_timeseries_report,
    load_frozen_model,
    validate_frozen_model,
    write_frozen_model,
)
from aurora.discovery.model_competition import compare_frozen_model_family
from aurora.discovery.polynomial import SparsePolynomialDiscovery
from aurora.discovery.pysindy import PySINDyDiscovery
from aurora.discovery.pysr import PySRDiscovery
from aurora.discovery.timeseries import TimeSeriesDiscoveryReport, run_timeseries_ode_discovery

__all__ = [
    "Expression",
    "ExpressionBasisFit",
    "CoupledExpressionBasisFit",
    "SparsePolynomialDiscovery",
    "PySINDyDiscovery",
    "PySRDiscovery",
    "TreeDiscoveryReport",
    "TreeFit",
    "TreeTrial",
    "TimeSeriesDiscoveryReport",
    "audit_frozen_model_dataset_independence",
    "compare_frozen_model_family",
    "generate_frozen_model_candidates",
    "evaluate_frozen_model",
    "evaluate_frozen_model_on_independent_data",
    "freeze_timeseries_report",
    "load_frozen_model",
    "validate_frozen_model",
    "write_frozen_model",
    "run_timeseries_ode_discovery",
    "discover_expression_basis",
    "discover_coupled_expression_basis",
    "discover_expression_tree",
    "evaluate_expression",
    "fit_expression_constants",
    "generate_expression_trees",
    "infer_expression_dimension",
    "search_expression_trees",
]
