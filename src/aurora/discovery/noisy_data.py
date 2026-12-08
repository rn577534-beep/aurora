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


def estimate_derivatives_with_uncertainty(
    values: NDArray[np.float64],
    *,
    dt: float,
    window: int = 7,
    polynomial_degree: int = 3,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Estimate local-polynomial derivatives and conditional standard errors.

    Standard errors come from the local least-squares residual variance and
    coefficient covariance. They are conditional on the chosen window,
    polynomial degree, uniform sampling, and independent homoscedastic errors;
    they do not include model-selection, smoothing-bias, or hidden-state
    uncertainty. At least one residual degree of freedom is required.
    """
    if values.ndim != 2 or values.shape[0] < 3 or not np.isfinite(values).all():
        raise ValueError("values must be a finite 2D array with at least three samples")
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
        or polynomial_degree < 1
        or polynomial_degree >= window - 1
    ):
        raise ValueError("polynomial_degree must leave at least one residual degree of freedom")

    half = window // 2
    derivatives = np.empty_like(values, dtype=float)
    standard_errors = np.empty_like(values, dtype=float)
    for index in range(values.shape[0]):
        start = min(max(index - half, 0), values.shape[0] - window)
        stop = start + window
        offsets = (np.arange(start, stop, dtype=float) - index) * dt
        design = np.vander(offsets, N=polynomial_degree + 1, increasing=True)
        observations = values[start:stop]
        coefficients, _, rank, _ = np.linalg.lstsq(design, observations, rcond=None)
        if rank != polynomial_degree + 1:
            raise ValueError("local polynomial design matrix is rank deficient")
        residual = observations - design @ coefficients
        degrees_of_freedom = window - (polynomial_degree + 1)
        residual_variance = np.sum(residual**2, axis=0) / degrees_of_freedom
        covariance_factor = np.linalg.inv(design.T @ design)[1, 1]
        derivatives[index] = coefficients[1]
        standard_errors[index] = np.sqrt(
            np.maximum(0.0, residual_variance * covariance_factor)
        )
    if not np.isfinite(derivatives).all() or not np.isfinite(standard_errors).all():
        raise FloatingPointError("derivative estimate or uncertainty became non-finite")
    return derivatives, standard_errors


def differentiate_trajectories_with_uncertainty(
    trajectories: tuple[NDArray[np.float64], ...],
    *,
    dt: float,
    window: int = 7,
    polynomial_degree: int = 3,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Differentiate independent trajectories without crossing their boundaries."""
    if not trajectories:
        raise ValueError("at least one trajectory is required")
    results = [
        estimate_derivatives_with_uncertainty(
            trajectory, dt=dt, window=window, polynomial_degree=polynomial_degree
        )
        for trajectory in trajectories
    ]
    return np.vstack([item[0] for item in results]), np.vstack([item[1] for item in results])


def estimate_derivatives_with_uncertainty_at_times(
    values: NDArray[np.float64],
    times: NDArray[np.float64],
    *,
    window: int = 7,
    polynomial_degree: int = 3,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Estimate derivatives on irregular timestamps using local polynomial fits.

    Each window uses its actual time offsets, not an assumed global sample
    interval. Standard errors retain the same conditional homoscedastic-noise
    assumptions as the uniform-grid estimator.
    """
    if (
        values.ndim != 2 or values.shape[0] < 3 or not np.isfinite(values).all()
        or times.ndim != 1 or times.shape[0] != values.shape[0]
        or not np.isfinite(times).all()
    ):
        raise ValueError("values and times must be finite and row-aligned")
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing")
    if (
        not isinstance(window, int) or isinstance(window, bool)
        or window < 3 or window % 2 == 0 or window > values.shape[0]
    ):
        raise ValueError("window must be an odd integer between 3 and sample count")
    if (
        not isinstance(polynomial_degree, int) or isinstance(polynomial_degree, bool)
        or polynomial_degree < 1 or polynomial_degree >= window - 1
    ):
        raise ValueError("polynomial_degree must leave at least one residual degree of freedom")

    half = window // 2
    derivatives = np.empty_like(values, dtype=float)
    standard_errors = np.empty_like(values, dtype=float)
    for index in range(values.shape[0]):
        start = min(max(index - half, 0), values.shape[0] - window)
        stop = start + window
        offsets = times[start:stop] - times[index]
        time_scale = float(np.max(np.abs(offsets)))
        if not np.isfinite(time_scale) or time_scale <= 0:
            raise ValueError("local timestamp window has zero or invalid span")
        normalized_offsets = offsets / time_scale
        design = np.vander(normalized_offsets, N=polynomial_degree + 1, increasing=True)
        observations = values[start:stop]
        coefficients, _, rank, _ = np.linalg.lstsq(design, observations, rcond=None)
        if rank != polynomial_degree + 1:
            raise ValueError("local polynomial design matrix is rank deficient")
        residual = observations - design @ coefficients
        degrees_of_freedom = window - (polynomial_degree + 1)
        residual_variance = np.sum(residual**2, axis=0) / degrees_of_freedom
        covariance_factor = np.linalg.inv(design.T @ design)[1, 1] / (time_scale**2)
        derivatives[index] = coefficients[1] / time_scale
        standard_errors[index] = np.sqrt(
            np.maximum(0.0, residual_variance * covariance_factor)
        )
    if not np.isfinite(derivatives).all() or not np.isfinite(standard_errors).all():
        raise FloatingPointError("irregular-grid derivative or uncertainty became non-finite")
    return derivatives, standard_errors
