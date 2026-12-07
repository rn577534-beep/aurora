import numpy as np
import pytest

from aurora.discovery.noisy_data import (
    add_measurement_noise,
    differentiate_trajectories,
    estimate_derivatives,
)


def test_local_polynomial_derivative_recovers_cubic_derivative():
    time = np.linspace(-1.0, 1.0, 101)
    values = (time**3 + 2.0 * time**2 - time).reshape(-1, 1)
    estimated = estimate_derivatives(values, dt=float(time[1] - time[0]), window=9, polynomial_degree=3)
    expected = 3.0 * time**2 + 4.0 * time - 1.0
    assert np.max(np.abs(estimated[:, 0] - expected)) < 1e-9



def test_noise_is_seeded_and_reproducible():
    values = np.ones((20, 2))
    first = add_measurement_noise(values, standard_deviation=0.02, rng=np.random.default_rng(3))
    second = add_measurement_noise(values, standard_deviation=0.02, rng=np.random.default_rng(3))
    assert np.array_equal(first, second)
    assert not np.array_equal(first, values)


def test_trajectory_differentiation_does_not_mix_trajectory_boundaries():
    first = np.linspace(0.0, 1.0, 21).reshape(-1, 1)
    second = (10.0 + 2.0 * np.linspace(0.0, 1.0, 21)).reshape(-1, 1)
    derivatives = differentiate_trajectories((first, second), dt=0.05, window=7)
    assert np.allclose(derivatives[:21], 1.0, atol=1e-10)
    assert np.allclose(derivatives[21:], 2.0, atol=1e-10)


@pytest.mark.parametrize(
    ("window", "degree"),
    [(2, 1), (6, 2), (7, 7), (101, 2)],
)
def test_invalid_derivative_estimator_settings_are_rejected(window, degree):
    with pytest.raises(ValueError):
        estimate_derivatives(np.ones((20, 1)), dt=0.1, window=window, polynomial_degree=degree)
