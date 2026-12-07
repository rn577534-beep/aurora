"""Two-dimensional TMz Yee-grid FDTD baseline for homogeneous lossless media.

Ez is sampled at integer time and cell nodes; Hx/Hy are staggered in space
and half a time step. PEC or first-order Mur absorbing boundaries are available.
Mur is an approximate, frequency/angle-dependent absorber, not a PML.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from aurora.electromagnetics.fdtd1d import C_0, EPSILON_0, MU_0
from aurora.engines.runtime import ExecutionBudget, ExecutionUsage


@dataclass(frozen=True)
class FDTD2DTMzConfig:
    """TMz grid and soft Gaussian Ez source; lengths and times are SI."""

    nx: int
    ny: int
    steps: int
    dx: float
    dy: float
    dt: float
    source_i: int
    source_j: int
    source_amplitude: float
    source_center_time: float
    source_width: float
    epsilon_r: float = 1.0
    mu_r: float = 1.0
    boundary_condition: str = "pec"

    def __post_init__(self) -> None:
        if self.nx < 4 or self.ny < 4 or self.steps < 1:
            raise ValueError("nx and ny must be >= 4 and steps must be >= 1")
        for name in ("dx", "dy", "dt", "source_width", "epsilon_r", "mu_r"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.source_amplitude):
            raise ValueError("source_amplitude must be finite")
        if not np.isfinite(self.source_center_time) or self.source_center_time < 0:
            raise ValueError("source_center_time must be finite and non-negative")
        if not 1 <= self.source_i <= self.nx - 2:
            raise ValueError("source_i must be an interior Ez index")
        if not 1 <= self.source_j <= self.ny - 2:
            raise ValueError("source_j must be an interior Ez index")
        if self.courant_number > 1.0:
            raise ValueError("unstable 2D FDTD grid: Courant number must be <= 1")
        if self.boundary_condition not in {"pec", "mur1"}:
            raise ValueError("boundary_condition must be 'pec' or 'mur1'")

    @property
    def wave_speed(self) -> float:
        return C_0 / np.sqrt(self.epsilon_r * self.mu_r)

    @property
    def courant_number(self) -> float:
        return self.wave_speed * self.dt * np.sqrt(self.dx**-2 + self.dy**-2)

    @property
    def impedance(self) -> float:
        return np.sqrt(MU_0 * self.mu_r / (EPSILON_0 * self.epsilon_r))


@dataclass(frozen=True)
class FDTD2DTMzResult:
    """TMz fields and basic diagnostic metadata."""

    x_electric: NDArray[np.float64]
    y_electric: NDArray[np.float64]
    time_electric: NDArray[np.float64]
    time_magnetic: NDArray[np.float64]
    electric_z: NDArray[np.float64]
    magnetic_x: NDArray[np.float64]
    magnetic_y: NDArray[np.float64]
    discrete_energy: NDArray[np.float64]
    yee_modified_energy: NDArray[np.float64]
    courant_number: float
    wave_speed: float
    impedance: float
    execution_usage: ExecutionUsage | None = None


def simulate_fdtd_2d_tmz(
    config: FDTD2DTMzConfig,
    *,
    initial_electric_field: NDArray[np.float64] | None = None,
    initial_magnetic_x: NDArray[np.float64] | None = None,
    initial_magnetic_y: NDArray[np.float64] | None = None,
    execution_budget: ExecutionBudget | None = None,
) -> FDTD2DTMzResult:
    """Run a 2D TMz Yee simulation with PEC or first-order Mur boundaries.

    Mur-1 edge updates use the previous boundary and adjacent interior samples.
    Corner values average the two edge estimates; this simple corner treatment
    is approximate. The complete field history is retained in memory.
    """
    eps = EPSILON_0 * config.epsilon_r
    mu = MU_0 * config.mu_r
    x = np.arange(config.nx, dtype=float) * config.dx
    y = np.arange(config.ny, dtype=float) * config.dy
    te = np.arange(config.steps + 1, dtype=float) * config.dt
    th = (np.arange(config.steps, dtype=float) + 0.5) * config.dt
    estimated_bytes = 8 * (
        (config.steps + 1) * config.nx * config.ny
        + config.steps * config.nx * (config.ny - 1)
        + config.steps * (config.nx - 1) * config.ny
        + config.steps + 1
    )
    if execution_budget is not None:
        execution_budget.check(estimated_memory_bytes=estimated_bytes)

    ez = np.zeros((config.steps + 1, config.nx, config.ny), dtype=float)
    hx = np.zeros((config.steps, config.nx, config.ny - 1), dtype=float)
    hy = np.zeros((config.steps, config.nx - 1, config.ny), dtype=float)
    energy = np.zeros(config.steps + 1, dtype=float)
    modified_energy = np.zeros(config.steps, dtype=float)
    if initial_electric_field is not None:
        initial_e = np.asarray(initial_electric_field, dtype=float)
        if initial_e.shape != (config.nx, config.ny) or not np.isfinite(initial_e).all():
            raise ValueError("initial_electric_field must be finite with shape (nx, ny)")
        if config.boundary_condition == "pec" and (
            np.any(initial_e[0, :] != 0.0) or np.any(initial_e[-1, :] != 0.0)
            or np.any(initial_e[:, 0] != 0.0) or np.any(initial_e[:, -1] != 0.0)
        ):
            raise ValueError("initial electric field must be zero on PEC boundaries")
        ez[0] = initial_e
    for name, values, shape in (
        ("initial_magnetic_x", initial_magnetic_x, (config.nx, config.ny - 1)),
        ("initial_magnetic_y", initial_magnetic_y, (config.nx - 1, config.ny)),
    ):
        if values is not None:
            initial_h = np.asarray(values, dtype=float)
            if initial_h.shape != shape or not np.isfinite(initial_h).all():
                raise ValueError(f"{name} must be finite with shape {shape}")
            if name == "initial_magnetic_x":
                hx[0] = initial_h
            else:
                hy[0] = initial_h

    for step in range(config.steps):
        if execution_budget is not None:
            execution_budget.check_step_available()
        if step:
            hx[step] = hx[step - 1]
            hy[step] = hy[step - 1]
        hx[step] -= (config.dt / (mu * config.dy)) * (
            ez[step, :, 1:] - ez[step, :, :-1]
        )
        hy[step] += (config.dt / (mu * config.dx)) * (
            ez[step, 1:, :] - ez[step, :-1, :]
        )
        ez[step + 1, 1:-1, 1:-1] = ez[step, 1:-1, 1:-1] + (
            config.dt / eps
        ) * (
            (hy[step, 1:, 1:-1] - hy[step, :-1, 1:-1]) / config.dx
            - (hx[step, 1:-1, 1:] - hx[step, 1:-1, :-1]) / config.dy
        )
        pulse_time = (step + 1) * config.dt
        normalized = (pulse_time - config.source_center_time) / config.source_width
        ez[step + 1, config.source_i, config.source_j] += (
            config.source_amplitude * np.exp(-0.5 * normalized**2)
        )
        if config.boundary_condition == "pec":
            # PEC walls enforce zero tangential electric field at the outer boundary.
            ez[step + 1, 0, :] = 0.0
            ez[step + 1, -1, :] = 0.0
            ez[step + 1, :, 0] = 0.0
            ez[step + 1, :, -1] = 0.0
        else:
            # First-order Mur: c*dt/dn reflection coefficient for each axis.
            rx = (config.wave_speed * config.dt - config.dx) / (
                config.wave_speed * config.dt + config.dx
            )
            ry = (config.wave_speed * config.dt - config.dy) / (
                config.wave_speed * config.dt + config.dy
            )
            old = ez[step]
            new = ez[step + 1]
            left = old[1, 1:-1] + rx * (new[1, 1:-1] - old[0, 1:-1])
            right = old[-2, 1:-1] + rx * (new[-2, 1:-1] - old[-1, 1:-1])
            bottom = old[1:-1, 1] + ry * (new[1:-1, 1] - old[1:-1, 0])
            top = old[1:-1, -2] + ry * (new[1:-1, -2] - old[1:-1, -1])
            new[0, 1:-1] = left
            new[-1, 1:-1] = right
            new[1:-1, 0] = bottom
            new[1:-1, -1] = top
            new[0, 0] = 0.5 * (
                old[1, 0] + rx * (new[1, 0] - old[0, 0])
                + old[0, 1] + ry * (new[0, 1] - old[0, 0])
            )
            new[0, -1] = 0.5 * (
                old[1, -1] + rx * (new[1, -1] - old[0, -1])
                + old[0, -2] + ry * (new[0, -2] - old[0, -1])
            )
            new[-1, 0] = 0.5 * (
                old[-2, 0] + rx * (new[-2, 0] - old[-1, 0])
                + old[-1, 1] + ry * (new[-1, 1] - old[-1, 0])
            )
            new[-1, -1] = 0.5 * (
                old[-2, -1] + rx * (new[-2, -1] - old[-1, -1])
                + old[-1, -2] + ry * (new[-1, -2] - old[-1, -1])
            )
        energy[step + 1] = 0.5 * config.dx * config.dy * (
            eps * np.sum(ez[step + 1] ** 2)
            + mu * (np.sum(hx[step] ** 2) + np.sum(hy[step] ** 2))
        )
        # Cross-time leapfrog invariant for source-free PEC evolution.
        # Mur boundaries or an active soft source exchange energy with the domain.
        modified_energy[step] = 0.5 * config.dx * config.dy * (
            eps * np.sum(ez[step, 1:-1, 1:-1] * ez[step + 1, 1:-1, 1:-1])
            + mu * (np.sum(hx[step] ** 2) + np.sum(hy[step] ** 2))
        )
        if execution_budget is not None:
            execution_budget.consume_step()

    return FDTD2DTMzResult(
        x_electric=x,
        y_electric=y,
        time_electric=te,
        time_magnetic=th,
        electric_z=ez,
        magnetic_x=hx,
        magnetic_y=hy,
        discrete_energy=energy,
        yee_modified_energy=modified_energy,
        courant_number=config.courant_number,
        wave_speed=config.wave_speed,
        impedance=config.impedance,
        execution_usage=execution_budget.usage() if execution_budget is not None else None,
    )
