import numpy as np
import pytest

from aurora.autonomous_lab import run_autonomous_discovery, run_virtual_discovery_suite
from aurora.constraints.dimensions import Dimension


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
    assert report.generations_completed == 3
    assert len(report.generation_candidate_counts) == 4
    assert all(count >= 0 for count in report.generation_candidate_counts)
    evolved = [trial for trial in report.candidate_trials if trial.generation > 0]
    assert evolved
    assert all(trial.mutation.startswith("crossover:") for trial in evolved)
    trial_ids = {trial.search_id for trial in report.candidate_trials}
    assert all(trial.parent_search_id in trial_ids for trial in evolved)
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
        trial.mutation.startswith(("sparsity_threshold:", "add:", "remove:", "replace:", "crossover:"))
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
    evolved = [trial for trial in report.candidate_trials if trial.generation > 0]
    assert evolved
    assert all(trial.coefficient_dimensions for trial in evolved)
    assert report.generations_completed == 3
    assert len(report.generation_candidate_counts) == 4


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


def test_evolution_generation_budget_is_configurable_and_bounded():
    report = run_autonomous_discovery(
        "exponential_decay", seed=37, evolution_generations=1, population_size=6
    )
    assert report.generations_completed == 1
    assert len(report.generation_candidate_counts) == 2
    assert report.generation_candidate_counts[1] <= 6
    with pytest.raises(ValueError, match="evolution_generations"):
        run_autonomous_discovery("exponential_decay", evolution_generations=11)


def test_evolutionary_search_is_reproducible():
    first = run_autonomous_discovery(
        "generated", seed=43, evolution_generations=2, population_size=8
    )
    second = run_autonomous_discovery(
        "generated", seed=43, evolution_generations=2, population_size=8
    )
    assert first.selected_equations == second.selected_equations
    assert first.generation_candidate_counts == second.generation_candidate_counts
    assert [item.mutation for item in first.candidate_trials] == [
        item.mutation for item in second.candidate_trials
    ]


def test_model_transfer_reuses_equation_without_refitting():
    from aurora.autonomous_lab import evaluate_model_transfer

    source = run_autonomous_discovery("exponential_decay", seed=71)
    transfer = evaluate_model_transfer(
        source, "exponential_decay", target_seed=72, trajectories=5
    )
    assert transfer.transferred_without_refitting
    assert transfer.source_seed == 71
    assert transfer.target_seed == 72
    assert transfer.trajectories_evaluated == 5
    assert transfer.rollout_rmse < 1e-5
    assert transfer.failure_reason is None


def test_model_transfer_rejects_incompatible_state_schema():
    from aurora.autonomous_lab import evaluate_model_transfer

    source = run_autonomous_discovery("exponential_decay", seed=73)
    with pytest.raises(ValueError, match="identical state schemas"):
        evaluate_model_transfer(source, "damped_oscillator", target_seed=74)


def test_expression_tree_virtual_lab_discovers_and_simulates_coupled_dynamics():
    from aurora.autonomous_lab import run_expression_tree_virtual_discovery

    report = run_expression_tree_virtual_discovery(
        "coupled_nonlinear",
        seed=211,
        training_trajectories=12,
        validation_trajectories=4,
        test_trajectories=4,
        max_terms_per_equation=3,
        state_dimensions={
            "x": Dimension.dimensionless(),
            "y": Dimension.dimensionless(),
        },
    )
    assert report.environment == "coupled_nonlinear"
    assert len(report.equations) == 2
    assert all(count > 0 for count in report.candidate_features_per_equation)
    assert np.isfinite(report.validation_rollout_rmse)
    assert np.isfinite(report.final_test_rollout_rmse)
    assert report.validation_rollout_rmse >= 0
    assert report.final_test_rollout_rmse >= 0
    assert all(report.selected_terms)
    assert report.si_constraints_applied
    assert report.feature_dimensions is not None
    assert report.coefficient_dimensions is not None
    assert "untouched test rollouts" in report.selection_rule


def test_expression_tree_virtual_lab_is_reproducible():
    from aurora.autonomous_lab import run_expression_tree_virtual_discovery

    first = run_expression_tree_virtual_discovery(
        "coupled_nonlinear", seed=212, max_candidates=48
    )
    second = run_expression_tree_virtual_discovery(
        "coupled_nonlinear", seed=212, max_candidates=48
    )
    assert first.equations == second.equations
    assert first.final_test_rollout_rmse == second.final_test_rollout_rmse


def test_expression_tree_virtual_lab_rejects_invalid_budget():
    from aurora.autonomous_lab import run_expression_tree_virtual_discovery

    with pytest.raises(ValueError, match="max_terms_per_equation"):
        run_expression_tree_virtual_discovery(max_terms_per_equation=0)
    with pytest.raises(ValueError, match="resource limit"):
        run_expression_tree_virtual_discovery(
            duration=10, dt=0.001,
            training_trajectories=16, validation_trajectories=6, test_trajectories=6,
        )


def test_expression_tree_virtual_lab_requires_complete_state_dimensions():
    from aurora.autonomous_lab import run_expression_tree_virtual_discovery

    with pytest.raises(ValueError, match="every state exactly once"):
        run_expression_tree_virtual_discovery(
            state_dimensions={"x": Dimension.dimensionless()}
        )


## No-refit symbolic transfer under parameter shift

The symbolic discovery report retains its selected expression trees and
coefficients. `evaluate_expression_tree_transfer` applies that exact vector
field to `coupled_nonlinear_shifted`, a second system with the same state
schema but changed damping and coupling parameters. No target fitting or
coefficient adjustment occurs. The transfer report includes the target
parameters and rollout RMSE. A poor score is an informative generalization
failure, not a reason to refit silently. This remains a simulator-to-simulator
stress test rather than independent experimental validation.


## Coefficient uncertainty and transfer failure diagnosis

The expression-tree discovery report now includes percentile intervals from a
row bootstrap of the training design matrix for each selected coefficient.
The bootstrap is conditional on the already-selected feature set. It does not
account for feature-selection uncertainty, correlated trajectory samples,
measurement-system bias, or model misspecification; the intervals are
diagnostic rather than a complete physical uncertainty budget.

The no-refit transfer evaluator now records an explicit failure reason when
the target rollout diverges, becomes non-finite, or otherwise fails. A failed
rollout is reported with infinite RMSE rather than being silently omitted.


## Structural expression-tree evolution

Expression-basis discovery now augments its finite initial grammar with a bounded
structural evolutionary search. Mutations can replace variable leaves, wrap
subtrees in allowlisted unary operations, construct addition/multiplication
nodes, or simplify by selecting a child. Crossover exchanges subtrees between
parents. Every candidate is checked against maximum depth/node limits and is
interpreted by the existing allowlisted evaluator; generated source is never
executed. The seeded population and train-only one-feature least-squares loss
make the search reproducible. Validation observations are reserved for the
subsequent sparse-basis size selection. This is bounded grammar search, not
unrestricted symbolic program synthesis, and train-only fitness can still
favor overfit structures; untouched test data remains necessary.
