import sys
from types import ModuleType

import numpy as np
import sympy as sp

from aurora.discovery.pysr import PySRDiscovery


class FakePySRRegressor:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, x, y, variable_names):
        self.expression = 2 * sp.Symbol(variable_names[0]) + 1
        return self

    def sympy(self):
        return self.expression

    def predict(self, x):
        values = np.asarray(x)
        return 2 * values[:, 0] + 1


def test_pysr_adapter_builds_candidate_and_heldout_metrics(monkeypatch):
    module = ModuleType("pysr")
    module.PySRRegressor = FakePySRRegressor
    monkeypatch.setitem(sys.modules, "pysr", module)

    x = np.linspace(-2.0, 2.0, 100)
    y = 2.0 * x + 1.0
    result = PySRDiscovery(niterations=3).discover(x, y, feature_names=["position"])

    assert result.status == "candidate"
    assert result.candidate.method == "pysr-symbolic-regression"
    assert "position" in result.candidate.equation
    assert result.candidate.metrics is not None
    assert result.candidate.metrics.test_rmse < 1e-10
    assert result.provenance["algorithm"] == "pysr-symbolic-regression"
