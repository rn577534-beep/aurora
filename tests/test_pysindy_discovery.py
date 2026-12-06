import sys
from types import ModuleType

import numpy as np
import pytest

from aurora.discovery.pysindy import PySINDyDiscovery


class FakeModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._fit = False

    def fit(self, x, t):
        self._fit = True
        self.training = np.asarray(x)
        self.dt = t
        return self

    def predict(self, x):
        values = np.asarray(x)
        return np.column_stack([-values[:, 0]]) if values.shape[1] == 1 else -values

    def equations(self):
        return ["-1.0 x0"]

    def coefficients(self):
        return np.array([[-1.0, 0.0]])


def fake_module():
    module = ModuleType("pysindy")
    module.PolynomialLibrary = lambda **kwargs: kwargs
    module.STLSQ = lambda **kwargs: kwargs
    module.SINDy = FakeModel
    return module


def test_pysindy_adapter_uses_forward_time_holdout(monkeypatch):
    monkeypatch.setitem(sys.modules, "pysindy", fake_module())
    t = np.arange(100) * 0.02
    trajectory = np.exp(-t)

    result = PySINDyDiscovery(dt=0.02, feature_names=["decay"]).discover(trajectory)

    assert result.status == "candidate"
    assert result.candidate.method == "pysindy-dynamical-system-discovery"
    assert result.candidate.metadata["split_strategy"] == "forward_chaining_time_holdout"
    assert result.provenance["test_indices"][0] == 80
    assert result.candidate.metrics is not None
    assert np.isfinite(result.candidate.metrics.test_rmse)


@pytest.mark.parametrize("dt", [0, -1, float("nan")])
def test_pysindy_rejects_invalid_sampling_interval(dt):
    with pytest.raises(ValueError, match="dt"):
        PySINDyDiscovery(dt=dt)


def test_pysindy_rejects_non_finite_trajectory(monkeypatch):
    monkeypatch.setitem(sys.modules, "pysindy", fake_module())
    trajectory = np.ones(40)
    trajectory[10] = np.nan

    with pytest.raises(ValueError, match="finite"):
        PySINDyDiscovery(dt=0.1).discover(trajectory)


def test_pysindy_rejects_short_trajectory(monkeypatch):
    monkeypatch.setitem(sys.modules, "pysindy", fake_module())
    with pytest.raises(ValueError, match="20"):
        PySINDyDiscovery(dt=0.1).discover(np.ones(10))
