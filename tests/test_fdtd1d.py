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


def test_fdtd_numerical_phase_velocity_matches_yee_dispersion_relation():
    from aurora.electromagnetics import fdtd1d_numerical_phase_velocity

    speed = 299_792_458.0
    dx = 1e-3
    courant = 0.8
    dt = courant * dx / speed
    wavenumber = 2 * np.pi / 0.1
    measured = fdtd1d_numerical_phase_velocity(
        wave_speed=speed, dx=dx, dt=dt, wavenumber=wavenumber
    )
    assert 0 < measured < speed
    assert fdtd1d_numerical_phase_velocity(
        wave_speed=speed, dx=dx, dt=dt, wavenumber=0.0
    ) == pytest.approx(speed)


def test_fdtd_phase_velocity_error_decreases_under_grid_refinement():
    from aurora.electromagnetics import fdtd1d_numerical_phase_velocity

    speed = 299_792_458.0
    wavenumber = 2 * np.pi / 0.1
    errors = []
    for dx in (1e-2, 5e-3, 2.5e-3):
        dt = 0.8 * dx / speed
        velocity = fdtd1d_numerical_phase_velocity(
            wave_speed=speed, dx=dx, dt=dt, wavenumber=wavenumber
        )
        errors.append(abs(velocity - speed))
    assert errors[2] < errors[1] < errors[0]


def test_fdtd_phase_velocity_rejects_invalid_resolution_and_courant():
    from aurora.electromagnetics import fdtd1d_numerical_phase_velocity

    with pytest.raises(ValueError, match="Nyquist"):
        fdtd1d_numerical_phase_velocity(
            wave_speed=1.0, dx=1.0, dt=0.5, wavenumber=4.0
        )
    with pytest.raises(ValueError, match="Courant"):
        fdtd1d_numerical_phase_velocity(
            wave_speed=1.0, dx=1.0, dt=1.1, wavenumber=0.5
        )


def _pulse_arrival_error(dx):
    speed = 1.0 / np.sqrt(8.8541878128e-12 * 1.25663706212e-6)
    courant = 0.5
    dt = courant * dx / speed
    source_position = 0.03
    probe_position = 0.07
    cells = round(0.20 / dx) + 1
    steps = round(300e-12 / dt)
    config = FDTD1DConfig(
        cells=cells,
        steps=steps,
        dx=dx,
        dt=dt,
        source_index=round(source_position / dx),
        source_amplitude=1.0,
        source_center_time=50e-12,
        source_width=8e-12,
    )
    result = simulate_fdtd_1d(config)
    probe_index = round(probe_position / dx)
    start = int(100e-12 / dt)
    peak_index = start + int(
        np.argmax(np.abs(result.electric_field[start:, probe_index]))
    )
    measured_arrival = result.time_electric[peak_index]
    expected_arrival = config.source_center_time + (
        probe_position - source_position
    ) / config.wave_speed
    return abs(measured_arrival - expected_arrival)


def test_fdtd_pulse_arrival_matches_homogeneous_wave_travel_time():
    error = _pulse_arrival_error(1e-3)
    assert error < 2e-12


def test_fdtd_pulse_arrival_error_decreases_with_grid_refinement():
    errors = [_pulse_arrival_error(dx) for dx in (2e-3, 1e-3, 5e-4)]
    assert errors[2] < errors[1] < errors[0]


def test_fdtd_source_free_yee_modified_energy_is_conserved():
    cells = 121
    dx = 1e-3
    speed = 1.0 / np.sqrt(8.8541878128e-12 * 1.25663706212e-6)
    dt = 0.8 * dx / speed
    x = np.arange(cells) * dx
    initial_e = np.exp(-((x - 0.06) / 0.012) ** 2)
    initial_e[[0, -1]] = 0.0
    config = _config(
        cells=cells, steps=500, dx=dx, dt=dt,
        source_index=60, source_amplitude=0.0,
        source_center_time=0.0, source_width=1e-12,
    )
    result = simulate_fdtd_1d(config, initial_electric_field=initial_e)
    invariant = result.yee_modified_energy
    assert np.isfinite(invariant).all()
    assert np.all(invariant > 0)
    relative_drift = (np.max(invariant) - np.min(invariant)) / abs(invariant[0])
    assert relative_drift < 1e-11


def test_fdtd_rejects_invalid_initial_field_shapes_and_pec_values():
    config = _config()
    with pytest.raises(ValueError, match="shape"):
        simulate_fdtd_1d(config, initial_electric_field=np.zeros(4))
    invalid_e = np.zeros(config.cells)
    invalid_e[0] = 1.0
    with pytest.raises(ValueError, match="PEC"):
        simulate_fdtd_1d(config, initial_electric_field=invalid_e)
    with pytest.raises(ValueError, match="shape"):
        simulate_fdtd_1d(config, initial_magnetic_field=np.zeros(3))


def test_fdtd_source_free_initial_magnetic_field_is_supported():
    config = _config(steps=80, source_amplitude=0.0)
    initial_h = np.exp(-((np.arange(config.cells - 1) - 50) / 8) ** 2)
    result = simulate_fdtd_1d(config, initial_magnetic_field=initial_h)
    assert np.max(np.abs(result.magnetic_field)) > 0
    assert np.max(np.abs(result.electric_field)) > 0
    invariant = result.yee_modified_energy
    relative_drift = (np.max(invariant) - np.min(invariant)) / abs(invariant[0])
    assert relative_drift < 1e-10


def test_fdtd_numerical_group_velocity_limits_and_grid_refinement():
    from aurora.electromagnetics import fdtd1d_numerical_group_velocity

    speed = 299_792_458.0
    dx = 1e-3
    dt = 0.8 * dx / speed
    wavenumber = 2 * np.pi / 0.1
    coarse = fdtd1d_numerical_group_velocity(
        wave_speed=speed, dx=dx, dt=dt, wavenumber=wavenumber
    )
    fine = fdtd1d_numerical_group_velocity(
        wave_speed=speed, dx=dx / 2, dt=dt / 2, wavenumber=wavenumber
    )
    assert abs(fine - speed) < abs(coarse - speed)
    assert fdtd1d_numerical_group_velocity(
        wave_speed=speed, dx=dx, dt=dt, wavenumber=0.0
    ) == pytest.approx(speed)
    assert fdtd1d_numerical_group_velocity(
        wave_speed=speed, dx=dx, dt=dt, wavenumber=np.pi / dx
    ) == pytest.approx(0.0, abs=5e-8)


def test_fdtd_group_velocity_is_exact_at_unit_courant_including_nyquist():
    from aurora.electromagnetics import fdtd1d_numerical_group_velocity

    speed = 2.0
    dx = 0.1
    dt = dx / speed
    assert fdtd1d_numerical_group_velocity(
        wave_speed=speed, dx=dx, dt=dt, wavenumber=np.pi / dx
    ) == pytest.approx(speed)


def test_fdtd_execution_budget_reports_steps_and_estimated_memory():
    from aurora.engines.runtime import ExecutionBudget, ResourceLimitExceeded

    config = _config(steps=5)
    budget = ExecutionBudget(max_steps=5, max_memory_bytes=10_000_000)
    result = simulate_fdtd_1d(config, execution_budget=budget)
    assert result.execution_usage.steps_completed == 5
    assert result.execution_usage.estimated_peak_memory_bytes > 0

    limited = ExecutionBudget(max_steps=2)
    with pytest.raises(ResourceLimitExceeded, match="step budget"):
        simulate_fdtd_1d(config, execution_budget=limited)
    assert limited.usage().steps_completed == 2


def test_fdtd_rejects_memory_budget_before_allocating_field_history():
    from aurora.engines.runtime import ExecutionBudget, ResourceLimitExceeded

    with pytest.raises(ResourceLimitExceeded, match="memory"):
        simulate_fdtd_1d(_config(), execution_budget=ExecutionBudget(max_memory_bytes=100))

def test_fdtd_cancellation_is_checked_before_first_timestep():
    from aurora.engines.runtime import CancellationToken, ExecutionBudget, SimulationCancelled

    token = CancellationToken()
    token.cancel()
    with pytest.raises(SimulationCancelled, match="cancelled"):
        simulate_fdtd_1d(
            _config(), execution_budget=ExecutionBudget(cancellation_token=token)
        )
