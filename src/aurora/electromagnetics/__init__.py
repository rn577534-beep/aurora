"""Electromagnetic simulation adapters."""

from aurora.electromagnetics.fdtd1d import (
    FDTD1DConfig,
    FDTD1DResult,
    fdtd1d_numerical_group_velocity,
    fdtd1d_numerical_phase_velocity,
    simulate_fdtd_1d,
)

__all__ = [
    "FDTD1DConfig",
    "FDTD1DResult",
    "fdtd1d_numerical_group_velocity",
    "fdtd1d_numerical_phase_velocity",
    "simulate_fdtd_1d",
]
