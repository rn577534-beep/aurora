import numpy as np
import pytest

from aurora.autonomous_lab import run_autonomous_discovery, run_virtual_discovery_suite


@pytest.mark.parametrize(
    ("environment", "expected_terms"),
    [
        ("exponential_decay", {"x"}),
        ("logistic_growth", {"population", "population^2"}),
        ("damped_oscillator", {"position", "velocity"}),
        ("sinusoidal_dynamics", {"sin(phase)"}),
    ],
)
def test_virtual_lab_recovers_expected_structure(environment, expected_terms):
    report = run_autonomous_discovery(environment, seed=11)
    assert report.generated_trajectories == {"training": 12, "validation": 4, "test": 4}
    assert len(report.candidate_trials) >= 12
    assert len({trial.search_id for trial in report.candidate_trials}) == len(report.candidate_trials)
    assert all(trial.search_id for trial in report.candidate_trials)
    assert report.finalist_search_ids
    assert len(report.finalist_search_ids) <= 24
    finalists = [
        trial for trial in report.candidate_trials
        if trial.search_id in report.finalist_search_ids
    ]
    signatures = [(trial.degree, tuple(sorted(trial.active_terms))) for trial in finalists]
    assert len(signatures) == len(set(signatures))
    assert report.finalist_search_ids[0] in {
        trial.search_id for trial in finalists
    }
    assert all(
        trial.mutation.startswith(("sparsity_threshold:", "add:", "remove:"))
        for trial in report.candidate_trials
    )
    assert expected_terms.issubset(set(report.selected_active_terms))
    assert np.isfinite(report.final_test_rollout_rmse)
    assert report.final_test_rollout_rmse < 1e-5
    assert all(trial.validation_rollout_rmse >= 0 for trial in report.candidate_trials)


def test_suite_is_reproducible():
    first = run_virtual_discovery_suite(seed=7)
    second = run_virtual_discovery_suite(seed=7)
    assert [item.selected_equations for item in first] == [item.selected_equations for item in second]
    assert [item.final_test_rollout_rmse for item in first] == [item.final_test_rollout_rmse for item in second]


@pytest.mark.parametrize("environment", ["unknown", "", "heat_equation"])
def test_unknown_virtual_environment_is_rejected(environment):
    with pytest.raises(ValueError, match="unknown virtual environment"):
        run_autonomous_discovery(environment)


@pytest.mark.parametrize("degree", [0, 4, True])
def test_degree_is_bounded(degree):
    with pytest.raises(ValueError, match="max_degree"):
        run_autonomous_discovery("exponential_decay", max_degree=degree)


def test_virtual_lab_enforces_step_budget():
    with pytest.raises(ValueError, match="resource limit"):
        run_autonomous_discovery(
            "exponential_decay", duration=10, dt=0.001,
            training_trajectories=12, validation_trajectories=8, test_trajectories=8,
        )


def test_virtual_lab_can_train_from_noisy_measurements():
    report = run_autonomous_discovery(
        "exponential_decay", seed=23, measurement_noise_std=0.005
    )
    assert report.measurement_noise_std == 0.005
    assert report.derivative_estimation == "local polynomial least squares"
    assert np.isfinite(report.final_test_rollout_rmse)


def test_virtual_lab_reports_si_dimension_validation():
    from aurora.constraints.dimensions import Dimension

    report = run_autonomous_discovery(
        "exponential_decay",
        seed=29,
        state_dimensions={"x": Dimension.base("length")},
    )
    assert report.si_dimension_check.startswith("enabled")
    assert all(trial.coefficient_dimensions for trial in report.candidate_trials)


def test_seeded_environment_generator_is_reproducible_and_searchable():
    first = run_autonomous_discovery("generated", seed=101)
    repeated = run_autonomous_discovery("generated", seed=101)
    other = run_autonomous_discovery("generated", seed=102)
    assert first.environment == "generated_seed_101"
    assert first.selected_equations == repeated.selected_equations
    assert first.selected_equations != other.selected_equations
    assert np.isfinite(first.final_test_rollout_rmse)


def test_virtual_lab_population_size_is_bounded_and_configurable():
    report = run_autonomous_discovery(
        "exponential_decay", seed=31, population_size=5
    )
    assert 1 <= len(report.finalist_search_ids) <= 5
    with pytest.raises(ValueError, match="population_size"):
        run_autonomous_discovery("exponential_decay", population_size=1)
