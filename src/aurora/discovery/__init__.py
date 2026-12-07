"""Scientific model-discovery algorithms."""

from aurora.discovery.expression_tree import (
    Expression,
    TreeDiscoveryReport,
    TreeFit,
    TreeTrial,
    discover_expression_tree,
    evaluate_expression,
    fit_expression_constants,
    generate_expression_trees,
    infer_expression_dimension,
    search_expression_trees,
)
from aurora.discovery.polynomial import SparsePolynomialDiscovery
from aurora.discovery.pysindy import PySINDyDiscovery
from aurora.discovery.pysr import PySRDiscovery

__all__ = [
    "Expression",
    "SparsePolynomialDiscovery",
    "PySINDyDiscovery",
    "PySRDiscovery",
    "TreeDiscoveryReport",
    "TreeFit",
    "TreeTrial",
    "discover_expression_tree",
    "evaluate_expression",
    "fit_expression_constants",
    "generate_expression_trees",
    "infer_expression_dimension",
    "search_expression_trees",
]
