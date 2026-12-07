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
    center = 0.03
    width = 0.01
    initial_profile = np.exp(-0.5 * ((x - center) / width) ** 2)
    initial_e = np.repeat(initial_profile[:, None], ny, axis=1)
    x_h = (np.arange(nx - 1) + 0.5) * dx
    eta = np.sqrt(MU_0 / EPSILON_0)
    initial_hy_profile = -np.exp(
        -0.5 * ((x_h + speed * dt / 2 - center) / width) ** 2
    ) / eta
    initial_hy = np.repeat(initial_hy_profile[:, None], ny, axis=1)
    config = FDTD2DTMzConfig(
        nx=nx, ny=ny, steps=steps, dx=dx, dy=dy, dt=dt,
        source_i=nx // 2, source_j=ny // 2, source_amplitude=0.0,
        source_center_time=0.0, source_width=dt * 2,
        boundary_condition="mur1",
    )
    result = simulate_fdtd_2d_tmz(
        config,
        initial_electric_field=initial_e,
        initial_magnetic_y=initial_hy,
    )
    exact = np.exp(
        -0.5 * ((x - center - speed * steps * dt) / width) ** 2
    )
    observed = result.electric_z[-1, :, ny // 2]
    # Exclude the left Mur boundary's finite-speed startup transient.
    interior = slice(30, -10)
    relative_rmse = (
        np.sqrt(np.mean((observed[interior] - exact[interior]) ** 2))
        / np.max(exact)
    )
    assert relative_rmse < 0.03



def test_tmz_source_free_yee_modified_energy_is_conserved_with_pec_walls():
    nx = ny = 61
    dx = dy = 1e-3
    speed = 299_792_458.0
    dt = 0.35 * dx / speed
    steps = 30
    x = np.arange(nx) * dx
    center = 0.03
    width = 0.008
    initial_profile = np.exp(-0.5 * ((x - center) / width) ** 2)
    initial_profile[[0, -1]] = 0.0
    y_profile = np.sin(np.pi * np.arange(ny) / (ny - 1))
    y_profile[[0, -1]] = 0.0
    initial_e = initial_profile[:, None] * y_profile[None, :]
    initial_hy = np.zeros((nx - 1, ny), dtype=float)
    config = FDTD2DTMzConfig(
        nx=nx, ny=ny, steps=steps, dx=dx, dy=dy, dt=dt,
        source_i=nx // 2, source_j=ny // 2, source_amplitude=0.0,
        source_center_time=0.0, source_width=2 * dt,
    )
    result = simulate_fdtd_2d_tmz(
        config,
        initial_electric_field=initial_e,
        initial_magnetic_y=initial_hy,
    )
    invariant = result.yee_modified_energy
    assert np.isfinite(invariant).all()
    assert np.max(invariant) > 0
    assert np.ptp(invariant) / np.mean(np.abs(invariant)) < 1e-10


def _plane_wave_translation_error(dx):
    nx = int(round(0.12 / dx)) + 1
    ny = nx
    speed = 299_792_458.0
    dy = dx
    dt = 0.35 * dx / speed
    travel_time = 0.04 / speed
    steps = int(round(travel_time / dt))
    x = np.arange(nx) * dx
    center = 0.03
    width = 0.008
    profile = np.exp(-0.5 * ((x - center) / width) ** 2)
    initial_e = np.repeat(profile[:, None], ny, axis=1)
    x_h = (np.arange(nx - 1) + 0.5) * dx
    eta = np.sqrt(1.25663706212e-6 / 8.8541878128e-12)
    hy_profile = -np.exp(
        -0.5 * ((x_h + speed * dt / 2 - center) / width) ** 2
    ) / eta
    initial_hy = np.repeat(hy_profile[:, None], ny, axis=1)
    config = FDTD2DTMzConfig(
        nx=nx, ny=ny, steps=steps, dx=dx, dy=dy, dt=dt,
        source_i=nx // 2, source_j=ny // 2, source_amplitude=0.0,
        source_center_time=0.0, source_width=2 * dt,
        boundary_condition="mur1",
    )
    result = simulate_fdtd_2d_tmz(
        config, initial_electric_field=initial_e, initial_magnetic_y=initial_hy
    )
    exact = np.exp(
        -0.5 * ((x - center - speed * steps * dt) / width) ** 2
    )
    observed = result.electric_z[-1, :, ny // 2]
    mask = (x >= 0.012) & (x <= 0.105)
    return float(np.sqrt(np.mean((observed[mask] - exact[mask]) ** 2)))


def test_tmz_plane_wave_error_decreases_under_grid_refinement():
    coarse = _plane_wave_translation_error(2e-3)
    medium = _plane_wave_translation_error(1e-3)
    fine = _plane_wave_translation_error(5e-4)
    assert medium < coarse
    assert fine < medium

def _normal_incidence_reflection_ratio(boundary_condition):
    """Measure the returned pulse at a probe for a source-free 1D-in-2D case."""
    from aurora.electromagnetics.fdtd1d import EPSILON_0, MU_0

    dx = dy = 1e-3
    speed = 299_792_458.0
    dt = 0.35 * dx / speed
    nx, ny = 161, 9
    center_x = 0.04
    probe_i = 110
    probe_j = ny // 2
    width = 0.008
    boundary_x = (nx - 1) * dx
    probe_x = probe_i * dx
    incident_time = (probe_x - center_x) / speed
    reflected_time = (2 * boundary_x - center_x - probe_x) / speed
    half_window = 2.0 * width / speed
    end_time = reflected_time + half_window
    steps = int(np.ceil(end_time / dt)) + 2

    x = np.arange(nx) * dx
    initial_profile = np.exp(-0.5 * ((x - center_x) / width) ** 2)
    initial_profile[[0, -1]] = 0.0  # PEC-compatible endpoint values
    y_profile = np.sin(np.pi * np.arange(ny) / (ny - 1))
    y_profile[[0, -1]] = 0.0  # Exact PEC-compatible transverse endpoints
    initial_e = initial_profile[:, None] * y_profile[None, :]
    x_h = (np.arange(nx - 1) + 0.5) * dx
    impedance = np.sqrt(MU_0 / EPSILON_0)
    hy_profile = -np.exp(
        -0.5 * ((x_h + speed * dt / 2 - center_x) / width) ** 2
    ) / impedance
    initial_hy = hy_profile[:, None] * y_profile[None, :]

    config = FDTD2DTMzConfig(
        nx=nx, ny=ny, steps=steps, dx=dx, dy=dy, dt=dt,
        source_i=nx // 2, source_j=probe_j, source_amplitude=0.0,
        source_center_time=0.0, source_width=2 * dt,
        boundary_condition=boundary_condition,
    )
    result = simulate_fdtd_2d_tmz(
        config, initial_electric_field=initial_e, initial_magnetic_y=initial_hy
    )
    signal = result.electric_z[:, probe_i, probe_j]
    times = result.time_electric
    incident = np.abs(signal[np.abs(times - incident_time) <= half_window])
    reflected = np.abs(signal[np.abs(times - reflected_time) <= half_window])
    assert incident.size and reflected.size
    return float(np.max(reflected) / np.max(incident))


def test_tmz_normal_incidence_mur1_reflects_less_than_pec():
    mur_ratio = _normal_incidence_reflection_ratio("mur1")
    pec_ratio = _normal_incidence_reflection_ratio("pec")
    assert np.isfinite(mur_ratio)
    assert np.isfinite(pec_ratio)
    assert mur_ratio < pec_ratio
    assert pec_ratio > 0.5

