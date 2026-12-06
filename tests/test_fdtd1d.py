import numpy as np
import pytest

from aurora.electromagnetics import FDTD1DConfig, simulate_fdtd_1d


def _config(**overrides):
    values = dict(
        cells=101,
        steps=120,
        dx=1e-3,
        dt=2e-12,
        source_index=25,
        source_amplitude=1.0,
        source_center_time=30e-12,
        source_width=8e-12,
    )
    values.update(overrides)
    return FDTD1DConfig(**values)


def test_fdtd_grid_shapes_staggering_and_pec_boundaries():
    result = simulate_fdtd_1d(_config())
    assert result.electric_field.shape == (121, 101)
    assert result.magnetic_field.shape == (120, 100)
    assert result.time_magnetic[0] == pytest.approx(1e-12)
    assert np.all(result.electric_field[:, 0] == 0)
    assert np.all(result.electric_field[:, -1] == 0)
    assert result.courant_number <= 1


def test_fdtd_propagates_nonzero_fields_and_reports_finite_energy():
    result = simulate_fdtd_1d(_config())
    assert np.max(np.abs(result.electric_field)) > 0
    assert np.max(np.abs(result.magnetic_field)) > 0
    assert np.isfinite(result.discrete_energy).all()
    assert result.impedance == pytest.approx(376.730313, rel=2e-5)


def test_fdtd_rejects_unstable_grid_and_invalid_source_location():
    with pytest.raises(ValueError, match="Courant"):
        _config(dt=2e-9)
    with pytest.raises(ValueError, match="interior"):
        _config(source_index=0)
