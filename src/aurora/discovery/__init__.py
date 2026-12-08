"""Scientific model-discovery algorithms."""

from aurora.discovery.expression_tree import (
    Expression,
    ExpressionBasisFit,
    CoupledExpressionBasisFit,
    TreeDiscoveryReport,
    TreeFit,
    TreeTrial,
    discover_expression_basis,
    discover_coupled_expression_basis,
    discover_expression_tree,
    evaluate_expression,
    fit_expression_constants,
    generate_expression_trees,
    infer_expression_dimension,
    search_expression_trees,
)
from aurora.discovery.timeseries import TimeSeriesDiscoveryReport, run_timeseries_ode_discovery
from aurora.discovery.polynomial import SparsePolynomialDiscovery
from aurora.discovery.pysindy import PySINDyDiscovery
from aurora.discovery.pysr import PySRDiscovery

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
