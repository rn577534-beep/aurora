"""One-dimensional Yee-grid FDTD solver for a homogeneous, lossless medium.

This is a teaching/research baseline for 1D transverse fields with PEC end walls.
It is not a 2D/3D Maxwell solver and omits material interfaces, conductivity,
absorbing boundaries, dispersion, and polarization coupling beyond the 1D mode.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from aurora.engines.runtime import ExecutionBudget, ExecutionUsage

EPSILON_0 = 8.8541878128e-12
MU_0 = 1.25663706212e-6
C_0 = 1.0 / np.sqrt(EPSILON_0 * MU_0)


@dataclass(frozen=True)
class FDTD1DConfig:
    """Numerical grid, medium, and soft Gaussian current-source settings (SI units)."""

    cells: int
    steps: int
    dx: float
    dt: float
    source_index: int
    source_amplitude: float
    source_center_time: float
    source_width: float
    epsilon_r: float = 1.0
    mu_r: float = 1.0

    def __post_init__(self) -> None:
        if self.cells < 5 or self.steps < 1:
            raise ValueError("cells must be >= 5 and steps must be >= 1")
        positive = ("dx", "dt", "source_width", "epsilon_r", "mu_r")
        for name in positive:
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.source_amplitude):
            raise ValueError("source_amplitude must be finite")
        if not np.isfinite(self.source_center_time) or self.source_center_time < 0:
            raise ValueError("source_center_time must be finite and non-negative")
        if not 1 <= self.source_index <= self.cells - 2:
            raise ValueError("source_index must be an interior electric-field cell")
        if self.courant_number > 1.0:
            raise ValueError("unstable 1D FDTD grid: Courant number must be <= 1")

    @property
    def wave_speed(self) -> float:
        return C_0 / np.sqrt(self.epsilon_r * self.mu_r)

    @property
    def courant_number(self) -> float:
        return self.wave_speed * self.dt / self.dx

    @property
    def impedance(self) -> float:
        return np.sqrt(MU_0 * self.mu_r / (EPSILON_0 * self.epsilon_r))


@dataclass(frozen=True)
class FDTD1DResult:
    """Yee-grid fields and diagnostic arrays.

    Electric samples are at integer time steps and grid nodes. Magnetic samples
    are at half time steps and spatial midpoints; their array shapes therefore differ.
    `discrete_energy` is a same-step diagnostic. `yee_modified_energy` is the
    cross-time leapfrog invariant for source-free evolution; it is not expected
    to remain constant while the soft source is injecting energy.
    """

    x_electric: NDArray[np.float64]
    x_magnetic: NDArray[np.float64]
    time_electric: NDArray[np.float64]
    time_magnetic: NDArray[np.float64]
    electric_field: NDArray[np.float64]
    magnetic_field: NDArray[np.float64]
    discrete_energy: NDArray[np.float64]
    yee_modified_energy: NDArray[np.float64]
    courant_number: float
    wave_speed: float
    impedance: float
    execution_usage: ExecutionUsage | None = None


def simulate_fdtd_1d(
    config: FDTD1DConfig,
    *,
    initial_electric_field: NDArray[np.float64] | None = None,
    initial_magnetic_field: NDArray[np.float64] | None = None,
    execution_budget: ExecutionBudget | None = None,
) -> FDTD1DResult:
    """Run a 1D lossless Yee FDTD simulation with PEC endpoints and a soft pulse.

    Optional initial fields are sampled at t=0 (electric nodes) and t=-dt/2
    (magnetic midpoints), respectively. Supplying zero source amplitude gives
    a source-free evolution suitable for conservation diagnostics. The returned
    `yee_modified_energy` is the leapfrog cross-time invariant, not the naive
    same-time sum of squared field magnitudes.
    """
    eps = EPSILON_0 * config.epsilon_r
    mu = MU_0 * config.mu_r
    x_e = np.arange(config.cells, dtype=float) * config.dx
    x_h = x_e[:-1] + 0.5 * config.dx
    t_e = np.arange(config.steps + 1, dtype=float) * config.dt
    t_h = (np.arange(config.steps, dtype=float) + 0.5) * config.dt

    estimated_bytes = 8 * (
        (config.steps + 1) * config.cells
        + config.steps * (config.cells - 1)
        + 2 * (config.steps + 1)
        + config.steps
    )
    if execution_budget is not None:
        execution_budget.check(estimated_memory_bytes=estimated_bytes)
    electric = np.zeros((config.steps + 1, config.cells), dtype=float)
    magnetic = np.zeros((config.steps, config.cells - 1), dtype=float)
    energy = np.zeros(config.steps + 1, dtype=float)
    modified_energy = np.zeros(config.steps, dtype=float)
    if initial_electric_field is not None:
        initial_e = np.asarray(initial_electric_field, dtype=float)
        if initial_e.shape != (config.cells,) or not np.isfinite(initial_e).all():
            raise ValueError("initial_electric_field must be finite with shape (cells,)")
        if initial_e[0] != 0.0 or initial_e[-1] != 0.0:
            raise ValueError("initial electric field must satisfy PEC endpoint values of zero")
        electric[0] = initial_e
    if initial_magnetic_field is not None:
        initial_h = np.asarray(initial_magnetic_field, dtype=float)
        if initial_h.shape != (config.cells - 1,) or not np.isfinite(initial_h).all():
            raise ValueError("initial_magnetic_field must be finite with shape (cells - 1,)")
        magnetic[0] = initial_h
    for step in range(config.steps):
        if execution_budget is not None:
            execution_budget.check_step_available()
        if step:
            magnetic[step] = magnetic[step - 1]
        magnetic[step] -= (config.dt / (mu * config.dx)) * (
            electric[step, 1:] - electric[step, :-1]
        )
        electric[step + 1, 1:-1] = electric[step, 1:-1] - (
            config.dt / (eps * config.dx)
        ) * (magnetic[step, 1:] - magnetic[step, :-1])
        pulse_time = (step + 1) * config.dt
        normalized = (pulse_time - config.source_center_time) / config.source_width
        electric[step + 1, config.source_index] += (
            config.source_amplitude * np.exp(-0.5 * normalized**2)
        )
        # PEC end walls: tangential electric field is exactly zero.
        electric[step + 1, 0] = 0.0
        electric[step + 1, -1] = 0.0
        energy[step + 1] = 0.5 * config.dx * (
            eps * np.sum(electric[step + 1] ** 2)
            + mu * np.sum(magnetic[step] ** 2)
        )
        # Exact invariant of the source-free leapfrog Yee update (cross-time E term).
        modified_energy[step] = 0.5 * config.dx * (
            eps * np.dot(electric[step, 1:-1], electric[step + 1, 1:-1])
            + mu * np.dot(magnetic[step], magnetic[step])
        )
        if execution_budget is not None:
            execution_budget.consume_step()

    return FDTD1DResult(
        x_electric=x_e,
        x_magnetic=x_h,
        time_electric=t_e,
        time_magnetic=t_h,
        electric_field=electric,
        magnetic_field=magnetic,
        discrete_energy=energy,
        yee_modified_energy=modified_energy,
        courant_number=config.courant_number,
        wave_speed=config.wave_speed,
        impedance=config.impedance,
        execution_usage=execution_budget.usage() if execution_budget is not None else None,
    )


def fdtd1d_numerical_phase_velocity(
    *, wave_speed: float, dx: float, dt: float, wavenumber: float
) -> float:
    """Return the Yee scheme's 1D numerical phase velocity from its dispersion relation.

    For a homogeneous lossless medium, sin(omega*dt/2) = S*sin(k*dx/2),
    where S = wave_speed*dt/dx. The spatial Nyquist limit is k*dx <= pi.
    This is a grid-dispersion diagnostic, not a measured solver error estimate.
    """
    values = (wave_speed, dx, dt, wavenumber)
    if any(not np.isfinite(value) for value in values):
        raise ValueError("wave_speed, dx, dt, and wavenumber must be finite")
    if wave_speed <= 0 or dx <= 0 or dt <= 0 or wavenumber < 0:
        raise ValueError("wave_speed, dx, and dt must be positive; wavenumber non-negative")
    courant = wave_speed * dt / dx
    if courant > 1.0:
        raise ValueError("1D Courant number must be <= 1")
    if wavenumber * dx > np.pi:
        raise ValueError("wavenumber exceeds the spatial Nyquist limit")
    if wavenumber == 0:
        return wave_speed
    argument = courant * np.sin(0.5 * wavenumber * dx)
    omega = (2.0 / dt) * np.arcsin(np.clip(argument, -1.0, 1.0))
    return float(omega / wavenumber)


def fdtd1d_numerical_group_velocity(
    *, wave_speed: float, dx: float, dt: float, wavenumber: float
) -> float:
    """Return d(omega)/d(k) for the 1D Yee scheme's numerical dispersion relation."""
    values = (wave_speed, dx, dt, wavenumber)
    if any(not np.isfinite(value) for value in values):
        raise ValueError("wave_speed, dx, dt, and wavenumber must be finite")
    if wave_speed <= 0 or dx <= 0 or dt <= 0 or wavenumber < 0:
        raise ValueError("wave_speed, dx, and dt must be positive; wavenumber non-negative")
    courant = wave_speed * dt / dx
    if courant > 1.0:
        raise ValueError("1D Courant number must be <= 1")
    if wavenumber * dx > np.pi:
        raise ValueError("wavenumber exceeds the spatial Nyquist limit")
    # At the 1D limiting Courant number S=1, the Yee dispersion is exact
    # throughout the resolvable band; handle the Nyquist endpoint's 0/0 limit.
    if np.isclose(courant, 1.0, rtol=0.0, atol=8 * np.finfo(float).eps):
        return float(wave_speed)
    phase = 0.5 * wavenumber * dx
    denominator = np.sqrt(1.0 - (courant * np.sin(phase)) ** 2)
    return float(wave_speed * np.cos(phase) / denominator)
