"""Noise-aware state differentiation for sampled experimental trajectories.

A local polynomial is fitted around each sample using only NumPy. This is a
bounded, transparent alternative to differentiating noisy measurements with
raw finite differences. It assumes uniformly spaced samples and does not
remove measurement bias or hidden-state uncertainty.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def add_measurement_noise(
    values: NDArray[np.float64],
    *,
    standard_deviation: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Add seeded, zero-mean Gaussian measurement noise to a finite array."""
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("values must be a finite two-dimensional array")
    if not np.isfinite(standard_deviation) or standard_deviation < 0:
        raise ValueError("standard_deviation must be finite and non-negative")
    return values + rng.normal(0.0, standard_deviation, size=values.shape)


def estimate_derivatives(
    values: NDArray[np.float64],
    *,
    dt: float,
    window: int = 7,
    polynomial_degree: int = 3,
) -> NDArray[np.float64]:
    """Estimate derivatives by local polynomial least squares on each channel.

    The window is centered where possible and shifted at boundaries. The
    derivative is the fitted polynomial's first-order coefficient in physical
    time units. A window must contain more points than the polynomial degree.
    """
    if values.ndim != 2 or values.shape[0] < 3:
        raise ValueError("values must be a 2D array with at least three samples")
    if not np.isfinite(values).all():
        raise ValueError("values must contain only finite values")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if (
        not isinstance(window, int) or isinstance(window, bool)
        or window < 3 or window % 2 == 0 or window > values.shape[0]
    ):
        raise ValueError("window must be an odd integer between 3 and sample count")
    if (
        not isinstance(polynomial_degree, int)
        or isinstance(polynomial_degree, bool)
        or not 1 <= polynomial_degree < window
    ):
        raise ValueError("polynomial_degree must be from 1 to window - 1")

    half = window // 2
    result = np.empty_like(values, dtype=float)
    for index in range(values.shape[0]):
        start = min(max(index - half, 0), values.shape[0] - window)
        stop = start + window
        offsets = (np.arange(start, stop, dtype=float) - index) * dt
        design = np.vander(offsets, N=polynomial_degree + 1, increasing=True)
        coefficients = np.linalg.lstsq(design, values[start:stop], rcond=None)[0]
        result[index] = coefficients[1]
    return result


def differentiate_trajectories(
    trajectories: tuple[NDArray[np.float64], ...],
    *,
    dt: float,
    window: int = 7,
    polynomial_degree: int = 3,
) -> NDArray[np.float64]:
    """Differentiate trajectories independently and concatenate their samples."""
    if not trajectories:
        raise ValueError("at least one trajectory is required")
    return np.vstack([
        estimate_derivatives(
            trajectory, dt=dt, window=window, polynomial_degree=polynomial_degree
        )
        for trajectory in trajectories
    ])
