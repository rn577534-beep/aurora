"""Electromagnetic simulation adapters."""

from aurora.electromagnetics.fdtd1d import (
    FDTD1DConfig,
    FDTD1DResult,
    fdtd1d_numerical_group_velocity,
    fdtd1d_numerical_phase_velocity,
    simulate_fdtd_1d,
)
from aurora.electromagnetics.fdtd2d import (
    FDTD2DTMzConfig,
    FDTD2DTMzResult,
    simulate_fdtd_2d_tmz,
)

__all__ = [
    "FDTD1DConfig",
    "FDTD1DResult",
    "FDTD2DTMzConfig",
    "FDTD2DTMzResult",
    "fdtd1d_numerical_group_velocity",
    "fdtd1d_numerical_phase_velocity",
    "simulate_fdtd_1d",
    "simulate_fdtd_2d_tmz",
]
