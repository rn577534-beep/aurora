"""Scientific model-discovery algorithms."""

from aurora.discovery.polynomial import SparsePolynomialDiscovery
from aurora.discovery.pysindy import PySINDyDiscovery
from aurora.discovery.pysr import PySRDiscovery

__all__ = ["SparsePolynomialDiscovery", "PySINDyDiscovery", "PySRDiscovery"]
