import numpy as np
import pytest

from aurora.electromagnetics.fdtd2d import FDTD2DTMzConfig, simulate_fdtd_2d_tmz


def _config(**overrides):
    values = dict(
        nx=31, ny=27, steps=40, dx=1e-3, dy=1.2e-3, dt=1e-12,
        source_i=15, source_j=13, source_amplitude=1.0,
        source_center_time=10e-12, source_width=4e-12,
    )
    values.update(overrides)
    return FDTD2DTMzConfig(**values)


def test_tmz_shapes_staggering_pec_walls_and_finite_fields():
    result = simulate_fdtd_2d_tmz(_config())
    assert result.electric_z.shape == (41, 31, 27)
    assert result.magnetic_x.shape == (40, 31, 26)
    assert result.magnetic_y.shape == (40, 30, 27)
    assert result.time_magnetic[0] == pytest.approx(0.5e-12)
    assert np.all(result.electric_z[:, 0, :] == 0)
    assert np.all(result.electric_z[:, -1, :] == 0)
    assert np.all(result.electric_z[:, :, 0] == 0)
    assert np.all(result.electric_z[:, :, -1] == 0)
    assert np.isfinite(result.discrete_energy).all()
    assert np.max(np.abs(result.electric_z)) > 0
    assert np.max(np.abs(result.magnetic_x)) > 0
    assert np.max(np.abs(result.magnetic_y)) > 0


def test_tmz_courant_condition_uses_both_spatial_axes():
    config = _config()
    assert config.courant_number <= 1
    with pytest.raises(ValueError, match="Courant"):
        _config(dt=2e-9)


def test_tmz_rejects_invalid_grid_and_source_locations():
    with pytest.raises(ValueError, match="nx and ny"):
        _config(nx=3)
    with pytest.raises(ValueError, match="source_i"):
        _config(source_i=0)
    with pytest.raises(ValueError, match="source_j"):
        _config(source_j=26)


def test_tmz_obeys_step_and_memory_budgets():
    from aurora.engines.runtime import ExecutionBudget, ResourceLimitExceeded

    result = simulate_fdtd_2d_tmz(_config(steps=4), execution_budget=ExecutionBudget(max_steps=4))
    assert result.execution_usage.steps_completed == 4
    with pytest.raises(ResourceLimitExceeded, match="step budget"):
        simulate_fdtd_2d_tmz(_config(steps=4), execution_budget=ExecutionBudget(max_steps=2))
    with pytest.raises(ResourceLimitExceeded, match="memory"):
        simulate_fdtd_2d_tmz(_config(), execution_budget=ExecutionBudget(max_memory_bytes=10))
