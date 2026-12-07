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


def test_symbolic_tree_transfer_is_no_refit_under_parameter_shift():
    from aurora.autonomous_lab import (
        evaluate_expression_tree_transfer,
        run_expression_tree_virtual_discovery,
    )

    source = run_expression_tree_virtual_discovery(
        "coupled_nonlinear",
        seed=311,
        training_trajectories=12,
        validation_trajectories=4,
        test_trajectories=4,
        max_candidates=64,
        state_dimensions={
            "x": Dimension.dimensionless(),
            "y": Dimension.dimensionless(),
        },
    )
    transfer = evaluate_expression_tree_transfer(
        source,
        "coupled_nonlinear_shifted",
        target_seed=312,
        trajectories=4,
    )
    assert transfer.source_environment == "coupled_nonlinear"
    assert transfer.target_environment == "coupled_nonlinear_shifted"
    assert transfer.transferred_without_refitting
    assert transfer.trajectories_evaluated == 4
    assert np.isfinite(transfer.rollout_rmse)
    assert transfer.rollout_rmse >= 0
    assert transfer.target_parameters
    assert transfer.failure_reason is None


def test_symbolic_tree_transfer_rejects_different_state_schema():
    from aurora.autonomous_lab import (
        evaluate_expression_tree_transfer,
        run_expression_tree_virtual_discovery,
    )

    source = run_expression_tree_virtual_discovery(
        "coupled_nonlinear", seed=313, max_candidates=32
    )
    with pytest.raises(ValueError, match="identical state schemas"):
        evaluate_expression_tree_transfer(
            source, "exponential_decay", target_seed=314
        )


def test_expression_tree_reports_conditional_bootstrap_coefficient_intervals():
    from aurora.autonomous_lab import run_expression_tree_virtual_discovery

    report = run_expression_tree_virtual_discovery(
        "coupled_nonlinear",
        seed=411,
        training_trajectories=10,
        validation_trajectories=4,
        test_trajectories=4,
        max_candidates=48,
        bootstrap_repetitions=60,
    )
    assert len(report.coefficient_intervals) == len(report.equations)
    assert len(report.selected_coefficients) == len(report.coefficient_intervals)
    for coefficients, intervals in zip(
        report.selected_coefficients, report.coefficient_intervals, strict=True
    ):
        assert len(coefficients) == len(intervals)
        for coefficient, interval in zip(coefficients, intervals, strict=True):
            assert np.isfinite(coefficient)
            if interval is None:
                continue
            lower, upper = interval
            assert np.isfinite([lower, upper]).all()
            assert lower <= upper
    assert "trajectory-cluster bootstrap" in report.uncertainty_method
    assert "feature reselection" in report.uncertainty_method
    assert len(report.selection_frequencies) == len(report.equations)
    for selected_terms, frequencies in zip(
        report.selected_terms, report.selection_frequencies, strict=True
    ):
        frequency_names = [name for name, _ in frequencies]
        assert set(selected_terms).issubset(set(frequency_names))
        assert len(frequency_names) == len(set(frequency_names))
        assert all(0.0 <= frequency <= 1.0 for _, frequency in frequencies)


def test_expression_tree_bootstrap_budget_is_validated():
    from aurora.autonomous_lab import run_expression_tree_virtual_discovery

    with pytest.raises(ValueError, match="bootstrap_repetitions"):
        run_expression_tree_virtual_discovery(bootstrap_repetitions=10)


def test_conditional_bootstrap_interval_marks_missing_samples_unavailable():
    from aurora.autonomous_lab import _conditional_bootstrap_interval

    assert _conditional_bootstrap_interval([]) is None
    interval = _conditional_bootstrap_interval([1.0, 2.0, 3.0, 4.0])
    assert interval is not None
    assert len(interval) == 2
    assert np.isfinite(interval).all()
    assert interval[0] <= interval[1]
    with pytest.raises(ValueError, match="must be finite"):
        _conditional_bootstrap_interval([1.0, float("nan")])


def test_seeded_ast_environment_generator_is_reproducible_and_bounded():
    from aurora.autonomous_lab import _system

    first = _system("evolved_generated", seed=901)
    repeated = _system("evolved_generated", seed=901)
    changed = _system("evolved_generated", seed=902)
    assert first.name == repeated.name
    assert first.parameters == repeated.parameters
    assert first.parameters != changed.parameters
    assert first.state_names == ("x", "y")
    assert first.parameters["nonlinear_x_operator"] in {"sin", "tanh", "exp_neg_square"}
    assert first.parameters["nonlinear_y_operator"] in {"sin", "tanh", "exp_neg_square"}
    assert first.parameters["nonlinear_x_operator"] != first.parameters["nonlinear_y_operator"]
    assert 0.35 <= first.parameters["damping_x"] <= 0.65
    assert 0.35 <= first.parameters["damping_y"] <= 0.65
    assert 0.025 <= first.parameters["nonlinear_x_amplitude"] <= 0.075
    assert 0.025 <= first.parameters["nonlinear_y_amplitude"] <= 0.075
    state = np.asarray([0.3, -0.2])
    assert np.allclose(first.rhs(state), repeated.rhs(state))
    assert np.isfinite(first.rhs(state)).all()
    initial = first.initial_condition(np.random.default_rng(903))
    assert initial.shape == (2,)
    assert np.all(np.abs(initial) <= 0.8)


def test_autonomous_discovery_runs_on_generated_ast_environment():
    report = run_autonomous_discovery(
        "evolved_generated",
        seed=904,
        duration=1.0,
        training_trajectories=8,
        validation_trajectories=3,
        test_trajectories=3,
        population_size=8,
        evolution_generations=1,
    )
    assert report.environment == "evolved_generated_seed_904"
    assert report.state_names == ("x", "y")
    assert report.environment_parameters["generator_seed"] == 904.0
    assert report.environment_parameters["nonlinear_argument"] == "(x*y)"
    assert report.selected_equations
    assert np.isfinite(report.final_test_rollout_rmse)
    assert report.final_test_rollout_rmse >= 0


def test_generated_expression_ensemble_compares_independent_system_structures():
    from aurora.autonomous_lab import run_generated_expression_ensemble

    report = run_generated_expression_ensemble(
        seed=1200,
        environments=2,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_terms_per_equation=2,
        max_candidates=16,
        bootstrap_repetitions=50,
    )
    assert len(report.reports) == 2
    assert [item.seed for item in report.reports] == [1200, 1201]
    assert report.reports[0].environment != report.reports[1].environment
    assert report.reports[0].environment_parameters["generator_seed"] == 1200.0
    assert report.reports[1].environment_parameters["generator_seed"] == 1201.0
    assert len(report.equation_structure_frequencies) == 2
    assert all(
        count in {1, 2}
        for equation in report.equation_structure_frequencies
        for _, count in equation
    )
    assert np.isfinite(report.median_test_rollout_rmse)
    assert np.isfinite(report.worst_test_rollout_rmse)
    assert report.worst_test_rollout_rmse >= report.median_test_rollout_rmse
    assert any("synthetic" in item for item in report.limitations)


def test_generated_expression_ensemble_rejects_unbounded_requests():
    from aurora.autonomous_lab import run_generated_expression_ensemble

    with pytest.raises(ValueError, match="environments"):
        run_generated_expression_ensemble(environments=13)


def test_expression_hypothesis_competition_selects_only_on_validation():
    from aurora.autonomous_lab import run_expression_hypothesis_competition

    report = run_expression_hypothesis_competition(
        "evolved_generated",
        seed=1301,
        configurations=((1, 12), (2, 20)),
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        bootstrap_repetitions=50,
    )
    assert len(report.trials) == 2
    assert report.selected_hypothesis_id in {trial.hypothesis_id for trial in report.trials}
    winner = next(
        trial for trial in report.trials
        if trial.hypothesis_id == report.selected_hypothesis_id
    )
    assert winner.selected_by_validation
    assert winner.validation_rank == 1
    assert winner.validation_rollout_rmse == min(
        trial.validation_rollout_rmse for trial in report.trials
    )
    assert report.selected_validation_rollout_rmse == winner.validation_rollout_rmse
    assert report.selected_held_out_test_rollout_rmse == winner.held_out_test_rollout_rmse
    assert all(trial.held_out_test_rollout_rmse >= 0 for trial in report.trials)
    assert "excluded from ranking" in report.test_split_policy
    assert sum(trial.selected_by_validation for trial in report.trials) == 1


def test_expression_hypothesis_competition_rejects_duplicate_or_invalid_configs():
    from aurora.autonomous_lab import run_expression_hypothesis_competition

    with pytest.raises(ValueError, match="unique"):
        run_expression_hypothesis_competition(configurations=((1, 16), (1, 16)))
    with pytest.raises(ValueError, match="2 through 8"):
        run_expression_hypothesis_competition(configurations=((1, 16),))


def test_failure_analysis_generates_reproducible_counterexamples():
    from aurora.autonomous_lab import (
        analyze_model_failures,
        run_expression_tree_virtual_discovery,
    )

    source = run_expression_tree_virtual_discovery(
        "evolved_generated",
        seed=1700,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_terms_per_equation=2,
        max_candidates=16,
        bootstrap_repetitions=50,
    )
    first = analyze_model_failures(
        source,
        "evolved_generated",
        target_seed=1701,
        probe_trajectories=6,
        counterexamples=3,
    )
    repeated = analyze_model_failures(
        source,
        "evolved_generated",
        target_seed=1701,
        probe_trajectories=6,
        counterexamples=3,
    )
    assert first.target_seed == 1701
    assert first.probe_trajectories == 6
    assert first.successful_rollouts + first.failed_rollouts == 6
    assert len(first.counterexamples) == 3
    assert first.counterexamples == repeated.counterexamples
    assert first.failure_classification in {
        "numerical_or_expression_divergence",
        "localized_high_error_region",
        "distributed_prediction_drift",
        "no_material_failure_detected_in_probe",
    }
    assert all(item.worst_time_index >= 0 for item in first.counterexamples)
    assert all(item.worst_time >= 0 for item in first.counterexamples)
    assert any("synthetic" in item for item in first.limitations)


def test_failure_analysis_rejects_incompatible_state_schema_and_bad_budgets():
    from aurora.autonomous_lab import (
        analyze_model_failures,
        run_expression_tree_virtual_discovery,
    )

    source = run_expression_tree_virtual_discovery(
        "evolved_generated",
        seed=1710,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_terms_per_equation=2,
        max_candidates=16,
        bootstrap_repetitions=50,
    )
    with pytest.raises(ValueError, match="probe_trajectories"):
        analyze_model_failures(source, target_seed=1711, probe_trajectories=1)
    with pytest.raises(ValueError, match="counterexamples"):
        analyze_model_failures(source, target_seed=1711, counterexamples=17)
    with pytest.raises(ValueError, match="state schemas"):
        analyze_model_failures(source, "exponential_decay", target_seed=1711)


def test_failure_driven_evolution_records_targeted_child_and_independent_audit():
    from aurora.autonomous_lab import (
        run_expression_tree_virtual_discovery,
        run_failure_driven_evolution,
    )

    parent = run_expression_tree_virtual_discovery(
        "evolved_generated",
        seed=1800,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_terms_per_equation=2,
        max_candidates=16,
        bootstrap_repetitions=50,
    )
    report = run_failure_driven_evolution(
        parent,
        "evolved_generated",
        target_seed=1801,
        probe_trajectories=4,
        counterexamples=2,
        max_terms_per_equation=2,
        max_candidates=16,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        bootstrap_repetitions=50,
    )
    assert report.parent_model_id == "evolved_generated_seed_1800:seed-1800"
    assert report.child_discovery.seed == 1801
    assert report.targeted_state in parent.state_names
    assert report.proposed_features
    assert report.failure_analysis.target_seed == 1801
    assert report.failure_analysis.probe_trajectories == 4
    assert report.selection_policy.find("fresh validation") >= 0
    assert report.selection_policy.find("does not select") >= 0
    assert report.baseline_audit_rmse >= 0
    assert report.evolved_audit_rmse >= 0
    assert isinstance(report.audit_improved, bool)
    assert any("not a natural law" in item for item in report.limitations)


def test_failure_driven_evolution_rejects_invalid_search_budget():
    from aurora.autonomous_lab import (
        run_expression_tree_virtual_discovery,
        run_failure_driven_evolution,
    )

    parent = run_expression_tree_virtual_discovery(
        "evolved_generated",
        seed=1810,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_terms_per_equation=2,
        max_candidates=16,
        bootstrap_repetitions=50,
    )
    with pytest.raises(ValueError, match="max_candidates"):
        run_failure_driven_evolution(
            parent, target_seed=1811, max_candidates=257
        )


def test_designed_environment_suite_is_reproducible_and_reports_worst_case():
    from aurora.autonomous_lab import (
        evaluate_model_across_designed_environments,
        run_expression_tree_virtual_discovery,
    )

    source = run_expression_tree_virtual_discovery(
        "evolved_generated",
        seed=1900,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_terms_per_equation=2,
        max_candidates=16,
        bootstrap_repetitions=50,
    )
    first = evaluate_model_across_designed_environments(
        source,
        design_seed=1901,
        environment_count=3,
        probe_trajectories=3,
    )
    repeated = evaluate_model_across_designed_environments(
        source,
        design_seed=1901,
        environment_count=3,
        probe_trajectories=3,
    )
    assert len(first.trials) == 3
    assert first.trials == repeated.trials
    assert first.mean_environment_rmse >= 0
    assert first.worst_environment_rmse >= first.mean_environment_rmse
    assert first.worst_environment_name in {
        trial.environment_name for trial in first.trials
    }
    assert all(0.6 <= trial.initial_state_scale <= 1.4 for trial in first.trials)
    assert all(0.75 <= trial.dynamics_scale <= 1.25 for trial in first.trials)
    assert any("finite stress test" in item for item in first.limitations)


def test_designed_environment_suite_rejects_unsupported_schema_and_bounds():
    from aurora.autonomous_lab import (
        evaluate_model_across_designed_environments,
        run_expression_tree_virtual_discovery,
    )

    source = run_expression_tree_virtual_discovery(
        "exponential_decay",
        seed=1910,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_terms_per_equation=2,
        max_candidates=16,
        bootstrap_repetitions=50,
    )
    with pytest.raises(ValueError, match="two-state"):
        evaluate_model_across_designed_environments(source, design_seed=1911)
    coupled = run_expression_tree_virtual_discovery(
        "evolved_generated",
        seed=1912,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_terms_per_equation=2,
        max_candidates=16,
        bootstrap_repetitions=50,
    )
    with pytest.raises(ValueError, match="environment_count"):
        evaluate_model_across_designed_environments(
            coupled, design_seed=1913, environment_count=17
        )
    with pytest.raises(ValueError, match="dynamics_scale_range"):
        evaluate_model_across_designed_environments(
            coupled, design_seed=1913, dynamics_scale_range=(0.0, 1.0)
        )


def test_adversarial_environment_search_is_deterministic_and_audits_winner():
    from aurora.autonomous_lab import (
        run_expression_tree_virtual_discovery,
        search_adversarial_environments,
    )

    source = run_expression_tree_virtual_discovery(
        "evolved_generated",
        seed=2020,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_terms_per_equation=2,
        max_candidates=16,
        bootstrap_repetitions=50,
    )
    first = search_adversarial_environments(
        source,
        search_seed=2021,
        candidates_per_round=2,
        rounds=2,
        probe_trajectories=3,
    )
    repeated = search_adversarial_environments(
        source,
        search_seed=2021,
        candidates_per_round=2,
        rounds=2,
        probe_trajectories=3,
    )
    assert first.trials == repeated.trials
    assert first.independent_audit == repeated.independent_audit
    assert len(first.trials) == 4
    assert first.candidate_budget == 4
    assert len(first.round_best_environment_names) == 2
    assert first.worst_environment == max(
        first.trials, key=lambda item: item.worst_trajectory_rmse
    )
    assert first.independent_audit.environment_seed not in {
        item.environment_seed for item in first.trials
    }
    assert first.objective.startswith("maximize worst_trajectory_rmse")


def test_adversarial_environment_search_enforces_budgets_and_bounds():
    from aurora.autonomous_lab import (
        run_expression_tree_virtual_discovery,
        search_adversarial_environments,
    )

    source = run_expression_tree_virtual_discovery(
        "evolved_generated",
        seed=2030,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_terms_per_equation=2,
        max_candidates=16,
        bootstrap_repetitions=50,
    )
    with pytest.raises(ValueError, match="candidates_per_round"):
        search_adversarial_environments(
            source, search_seed=2031, candidates_per_round=9
        )
    with pytest.raises(ValueError, match="rounds"):
        search_adversarial_environments(source, search_seed=2031, rounds=6)
    with pytest.raises(ValueError, match="dynamics_scale_bounds"):
        search_adversarial_environments(
            source, search_seed=2031, dynamics_scale_bounds=(0.0, 1.0)
        )


def test_iterative_hypothesis_refinement_is_deterministic_and_audits_final_model():
    from aurora.autonomous_lab import (
        run_expression_tree_virtual_discovery,
        run_iterative_hypothesis_refinement,
    )

    source = run_expression_tree_virtual_discovery(
        "evolved_generated",
        seed=2110,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_terms_per_equation=2,
        max_candidates=16,
        bootstrap_repetitions=50,
    )
    kwargs = dict(
        refinement_seed=2111,
        rounds=1,
        probe_trajectories=3,
        counterexamples=2,
        max_terms_per_equation=2,
        max_candidates=16,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        bootstrap_repetitions=50,
    )
    first = run_iterative_hypothesis_refinement(source, **kwargs)
    repeated = run_iterative_hypothesis_refinement(source, **kwargs)
    assert first == repeated
    assert len(first.rounds) == 1
    assert first.rounds[0].child_seed != first.rounds[0].parent_seed
    assert first.final_audit_seed not in {
        source.seed, first.rounds[0].child_seed,
        2111 + 503,
    }
    assert first.selected_model.seed in {source.seed, first.rounds[0].child_seed}
    assert first.initial_final_audit_rmse >= 0
    assert first.selected_final_audit_rmse >= 0
    assert isinstance(first.final_audit_improved, bool)


def test_iterative_hypothesis_refinement_enforces_round_and_schema_limits():
    from aurora.autonomous_lab import (
        run_expression_tree_virtual_discovery,
        run_iterative_hypothesis_refinement,
    )

    source = run_expression_tree_virtual_discovery(
        "exponential_decay",
        seed=2120,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_terms_per_equation=2,
        max_candidates=16,
        bootstrap_repetitions=50,
    )
    with pytest.raises(ValueError, match="rounds"):
        run_iterative_hypothesis_refinement(source, refinement_seed=2121, rounds=4)
    with pytest.raises(ValueError, match="two-state"):
        run_iterative_hypothesis_refinement(source, refinement_seed=2121)


def test_model_family_competition_is_deterministic_and_selects_on_validation_only():
    from aurora.autonomous_lab import run_model_family_competition

    kwargs = dict(
        seed=2201,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        sparse_max_degree=2,
        sparse_population_size=4,
        sparse_evolution_generations=0,
        tree_max_terms_per_equation=2,
        tree_max_candidates=16,
        bootstrap_repetitions=50,
    )
    first = run_model_family_competition(**kwargs)
    repeated = run_model_family_competition(**kwargs)
    assert first == repeated
    assert {trial.family_id for trial in first.trials} == {
        "sparse_feature_evolution", "expression_tree"
    }
    assert sum(trial.selected_by_validation for trial in first.trials) == 1
    assert first.selected_family_id == next(
        trial.family_id for trial in first.trials if trial.selected_by_validation
    )
    assert first.selected_validation_rollout_rmse == min(
        trial.validation_rollout_rmse for trial in first.trials
    )
    assert all(trial.held_out_test_rollout_rmse >= 0 for trial in first.trials)
    assert "excluded from selection" in first.shared_split_policy


def test_model_family_competition_rejects_invalid_seed_and_propagates_solver_limits():
    from aurora.autonomous_lab import run_model_family_competition

    with pytest.raises(ValueError, match="seed"):
        run_model_family_competition(seed=True)
    with pytest.raises(ValueError, match="max_degree"):
        run_model_family_competition(sparse_max_degree=4)


def test_constraint_audit_is_deterministic_and_does_not_mutate_model():
    from aurora.autonomous_lab import (
        audit_discovered_model_constraints,
        run_autonomous_discovery,
    )

    report = run_autonomous_discovery(
        "evolved_generated",
        seed=741,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_degree=2,
        population_size=4,
        evolution_generations=0,
    )
    before = report.selected_coefficients
    first = audit_discovered_model_constraints(report, seed=742, probe_points=64)
    repeated = audit_discovered_model_constraints(report, seed=742, probe_points=64)
    assert first == repeated
    assert first.environment == report.environment
    assert first.central_inversion_equivariance_error >= 0
    assert first.linear_invariant_relative_drift is not None
    assert report.selected_coefficients == before
    assert len(first.interpretation) >= 3


def test_constraint_audit_rejects_invalid_budget_and_tolerance():
    from aurora.autonomous_lab import (
        audit_discovered_model_constraints,
        run_autonomous_discovery,
    )

    report = run_autonomous_discovery(
        "exponential_decay",
        seed=751,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_degree=2,
        population_size=4,
        evolution_generations=0,
    )
    with pytest.raises(ValueError, match="probe_points"):
        audit_discovered_model_constraints(report, probe_points=8)
    with pytest.raises(ValueError, match="tolerances"):
        audit_discovered_model_constraints(report, symmetry_tolerance=0)



def test_hamiltonian_structure_audit_recovers_oscillator_invariant():
    from aurora.autonomous_lab import (
        audit_discovered_hamiltonian_structure,
        run_autonomous_discovery,
    )

    discovered = run_autonomous_discovery(
        "harmonic_oscillator",
        seed=3101,
        duration=1.0,
        training_trajectories=8,
        validation_trajectories=4,
        test_trajectories=4,
        max_degree=2,
        population_size=6,
        evolution_generations=0,
    )
    audit = audit_discovered_hamiltonian_structure(
        discovered,
        discovery_seed=3102,
        audit_seed=3103,
        discovery_points=128,
        audit_points=128,
        polynomial_degree=4,
    )
    assert audit.environment == "harmonic_oscillator"
    assert audit.discovery_seed != audit.audit_seed
    assert audit.audit_relative_energy_drift < 1e-5
    assert audit.mean_absolute_divergence < 1e-5
    assert audit.divergence_free
    assert audit.energy_conserving
    assert audit.hamiltonian_structure_supported

    dissipative = run_autonomous_discovery(
        "damped_oscillator",
        seed=3104,
        duration=1.0,
        training_trajectories=8,
        validation_trajectories=4,
        test_trajectories=4,
        max_degree=2,
        population_size=6,
        evolution_generations=0,
    )
    negative_control = audit_discovered_hamiltonian_structure(
        dissipative,
        discovery_seed=3105,
        audit_seed=3106,
        discovery_points=128,
        audit_points=128,
    )
    assert not negative_control.divergence_free
    assert not negative_control.hamiltonian_structure_supported


def test_hamiltonian_audit_rejects_invalid_dimensions_and_budgets():
    from aurora.autonomous_lab import (
        audit_discovered_hamiltonian_structure,
        run_autonomous_discovery,
    )

    one_state = run_autonomous_discovery(
        "exponential_decay",
        seed=3111,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_degree=2,
        population_size=4,
        evolution_generations=0,
    )
    with pytest.raises(ValueError, match="exactly two states"):
        audit_discovered_hamiltonian_structure(one_state)
    two_state = run_autonomous_discovery(
        "damped_oscillator",
        seed=3112,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_degree=2,
        population_size=4,
        evolution_generations=0,
    )
    with pytest.raises(ValueError, match="audit_seed"):
        audit_discovered_hamiltonian_structure(
            two_state, discovery_seed=7, audit_seed=7
        )
    with pytest.raises(ValueError, match="audit_points"):
        audit_discovered_hamiltonian_structure(two_state, audit_points=32)



def test_nonlinear_hamiltonian_discovery_recovers_quartic_energy():
    from aurora.autonomous_lab import (
        audit_discovered_hamiltonian_structure,
        run_autonomous_discovery,
    )

    discovered = run_autonomous_discovery(
        "nonlinear_hamiltonian",
        seed=3201,
        duration=1.2,
        training_trajectories=12,
        validation_trajectories=5,
        test_trajectories=5,
        max_degree=3,
        population_size=8,
        evolution_generations=1,
    )
    audit = audit_discovered_hamiltonian_structure(
        discovered,
        discovery_seed=3202,
        audit_seed=3203,
        discovery_points=256,
        audit_points=256,
        polynomial_degree=4,
    )
    assert audit.environment == "nonlinear_hamiltonian"
    assert audit.audit_relative_energy_drift < 0.03
    assert audit.mean_absolute_divergence < 0.03
    assert audit.divergence_free
    assert audit.energy_conserving
    assert audit.hamiltonian_structure_supported



def test_polynomial_invariant_space_reports_nullity_and_functional_rank():
    from aurora.autonomous_lab import (
        analyze_polynomial_invariant_space,
        run_autonomous_discovery,
    )

    discovered = run_autonomous_discovery(
        "harmonic_oscillator",
        seed=3301,
        duration=1.0,
        training_trajectories=10,
        validation_trajectories=4,
        test_trajectories=4,
        max_degree=2,
        population_size=6,
        evolution_generations=0,
    )
    result = analyze_polynomial_invariant_space(
        discovered,
        discovery_seed=3302,
        audit_seed=3303,
        discovery_points=256,
        audit_points=256,
        polynomial_degree=4,
        relative_rank_tolerance=1e-3,
    )
    repeated = analyze_polynomial_invariant_space(
        discovered,
        discovery_seed=3302,
        audit_seed=3303,
        discovery_points=256,
        audit_points=256,
        polynomial_degree=4,
        relative_rank_tolerance=1e-3,
    )
    assert result == repeated
    assert result.coefficient_nullity >= 1
    assert result.functional_independence_rank == 1
    assert len(result.invariant_basis_coefficients) == result.coefficient_nullity
    assert len(result.audit_relative_drift) == result.coefficient_nullity
    assert all(np.isfinite(value) for value in result.audit_relative_drift)


def test_polynomial_invariant_space_rejects_invalid_dimension_and_tolerance():
    from aurora.autonomous_lab import (
        analyze_polynomial_invariant_space,
        run_autonomous_discovery,
    )

    scalar = run_autonomous_discovery(
        "exponential_decay",
        seed=3311,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_degree=2,
        population_size=4,
        evolution_generations=0,
    )
    with pytest.raises(ValueError, match="exactly two states"):
        analyze_polynomial_invariant_space(scalar)
    oscillator = run_autonomous_discovery(
        "harmonic_oscillator",
        seed=3312,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_degree=2,
        population_size=4,
        evolution_generations=0,
    )
    with pytest.raises(ValueError, match="relative_rank_tolerance"):
        analyze_polynomial_invariant_space(oscillator, relative_rank_tolerance=0.5)



def test_canonical_symmetry_search_recovers_noether_link_for_harmonic_oscillator():
    from aurora.autonomous_lab import (
        analyze_canonical_symmetry_space,
        run_autonomous_discovery,
    )

    discovered = run_autonomous_discovery(
        "harmonic_oscillator",
        seed=3401,
        duration=1.0,
        training_trajectories=12,
        validation_trajectories=5,
        test_trajectories=5,
        max_degree=2,
        population_size=8,
        evolution_generations=1,
    )
    result = analyze_canonical_symmetry_space(
        discovered,
        discovery_seed=3402,
        audit_seed=3403,
        discovery_points=256,
        audit_points=256,
        generator_degree=4,
        relative_rank_tolerance=1e-4,
        symmetry_tolerance=0.15,
        conservation_tolerance=0.15,
        divergence_tolerance=0.15,
    )
    repeated = analyze_canonical_symmetry_space(
        discovered,
        discovery_seed=3402,
        audit_seed=3403,
        discovery_points=256,
        audit_points=256,
        generator_degree=4,
        relative_rank_tolerance=1e-4,
        symmetry_tolerance=0.15,
        conservation_tolerance=0.15,
        divergence_tolerance=0.15,
    )
    assert result == repeated
    assert result.generator_feature_count == 14
    assert result.symmetry_nullity >= 1
    assert len(result.generator_coefficients) == result.symmetry_nullity
    assert len(result.audit_relative_commutator) == result.symmetry_nullity
    assert all(np.isfinite(value) for value in result.audit_relative_commutator)
    assert any(result.symmetry_supported)
    assert any(result.noether_link_supported)


def test_canonical_symmetry_search_does_not_claim_noether_link_for_damped_flow():
    from aurora.autonomous_lab import (
        analyze_canonical_symmetry_space,
        run_autonomous_discovery,
    )

    discovered = run_autonomous_discovery(
        "damped_oscillator",
        seed=3411,
        duration=1.0,
        training_trajectories=10,
        validation_trajectories=4,
        test_trajectories=4,
        max_degree=2,
        population_size=6,
        evolution_generations=0,
    )
    result = analyze_canonical_symmetry_space(
        discovered,
        discovery_seed=3412,
        audit_seed=3413,
        discovery_points=256,
        audit_points=256,
        generator_degree=2,
        relative_rank_tolerance=1e-4,
        symmetry_tolerance=0.15,
        conservation_tolerance=0.15,
        divergence_tolerance=0.05,
    )
    assert result.audit_mean_absolute_divergence > 0.05
    assert not any(result.noether_link_supported)


def test_canonical_symmetry_search_rejects_invalid_inputs():
    from aurora.autonomous_lab import (
        analyze_canonical_symmetry_space,
        run_autonomous_discovery,
    )

    discovered = run_autonomous_discovery(
        "harmonic_oscillator",
        seed=3421,
        duration=0.5,
        training_trajectories=4,
        validation_trajectories=2,
        test_trajectories=2,
        max_degree=2,
        population_size=4,
        evolution_generations=0,
    )
    with pytest.raises(ValueError, match="audit_seed"):
        analyze_canonical_symmetry_space(
            discovered, discovery_seed=9, audit_seed=9
        )
    with pytest.raises(ValueError, match="generator_degree"):
        analyze_canonical_symmetry_space(discovered, generator_degree=7)
