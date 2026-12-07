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


def test_tmz_mur1_absorbing_edges_remain_finite_and_are_not_pec_clamped():
    result = simulate_fdtd_2d_tmz(
        _config(nx=61, ny=55, steps=100, boundary_condition="mur1",
                source_i=30, source_j=27, source_center_time=10e-12,
                source_width=4e-12)
    )
    assert np.isfinite(result.electric_z).all()
    boundary = np.concatenate((
        result.electric_z[-1, 0, :],
        result.electric_z[-1, -1, :],
        result.electric_z[-1, :, 0],
        result.electric_z[-1, :, -1],
    ))
    assert np.any(np.abs(boundary) > 0.0)


def test_tmz_rejects_unknown_boundary_condition():
    with pytest.raises(ValueError, match="boundary_condition"):
        _config(boundary_condition="pml")


def test_tmz_validates_initial_field_shapes_and_pec_constraints():
    config = _config(steps=2)
    with pytest.raises(ValueError, match="initial_electric_field"):
        simulate_fdtd_2d_tmz(config, initial_electric_field=np.zeros((3, 3)))
    invalid = np.zeros((config.nx, config.ny))
    invalid[0, 2] = 1.0
    with pytest.raises(ValueError, match="PEC boundaries"):
        simulate_fdtd_2d_tmz(config, initial_electric_field=invalid)


def test_tmz_source_free_plane_wave_matches_analytic_translation():
    from aurora.electromagnetics.fdtd1d import EPSILON_0, MU_0

    nx = ny = 121
    dx = dy = 1e-3
    speed = 299_792_458.0
    dt = 0.5 * dx / speed
    steps = 30
    x = np.arange(nx) * dx
    y = np.arange(ny) * dy
    xx, yy = np.meshgrid(x, y, indexing="ij")
    direction = 1.0 / np.sqrt(2.0)
    center_projection = (0.03 + 0.03) * direction
    width = 0.01
    initial_projection = (xx + yy) * direction
    initial_e = np.exp(
        -0.5 * ((initial_projection - center_projection) / width) ** 2
    )
    x_h = (np.arange(nx) - 0.5) * dx
    y_h = (np.arange(ny - 1) + 0.5) * dy
    xx_hx, yy_hx = np.meshgrid(x, y_h, indexing="ij")
    hx_projection = (xx_hx + yy_hx) * direction + speed * dt / 2
    eta = np.sqrt(MU_0 / EPSILON_0)
    initial_hx = direction * np.exp(
        -0.5 * ((hx_projection - center_projection) / width) ** 2
    ) / eta
    x_hy = (np.arange(nx - 1) + 0.5) * dx
    yy_hy, xx_hy = np.meshgrid(y, x_hy, indexing="ij")
    hy_projection = (xx_hy + yy_hy) * direction + speed * dt / 2
    initial_hy = -direction * np.exp(
        -0.5 * ((hy_projection - center_projection) / width) ** 2
    ) / eta
    config = FDTD2DTMzConfig(
        nx=nx, ny=ny, steps=steps, dx=dx, dy=dy, dt=dt,
        source_i=nx // 2, source_j=ny // 2, source_amplitude=0.0,
        source_center_time=0.0, source_width=dt * 2,
        boundary_condition="mur1",
    )
    result = simulate_fdtd_2d_tmz(
        config,
        initial_electric_field=initial_e,
        initial_magnetic_x=initial_hx,
        initial_magnetic_y=initial_hy,
    )
    exact_projection = (
        initial_projection - speed * steps * dt
    )
    exact = np.exp(
        -0.5 * ((exact_projection - center_projection) / width) ** 2
    )
    observed = result.electric_z[-1]
    interior = (slice(10, -10), slice(10, -10))
    relative_rmse = (
        np.sqrt(np.mean((observed[interior] - exact[interior]) ** 2))
        / np.max(exact)
    )
    assert relative_rmse < 0.05
