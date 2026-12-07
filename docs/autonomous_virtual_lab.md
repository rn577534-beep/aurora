# Autonomous virtual discovery loop

`aurora.autonomous_lab.run_autonomous_discovery` implements a bounded,
closed-loop discovery experiment rather than merely evaluating equations
provided by a caller.

## What it does

1. Creates one of four allowlisted virtual environments:
   exponential decay, logistic growth, a damped oscillator, or nonlinear sine dynamics.
2. Generates separate training, validation, and final test trajectories from
   independently sampled initial conditions.
3. Builds an allowlisted equation grammar containing constants, polynomial
   interactions through degree three, and sine/cosine transforms of state
   variables.
4. Fits candidate vector fields with sequential thresholded least squares.
5. Mutates candidate sparsity by trying a bounded sequence of thresholds.
   Each candidate records a search ID, its parent candidate, and the mutation.
6. Applies every candidate equation as an ODE right-hand side and numerically
   integrates it with RK4 in the virtual environment.
7. Selects using validation rollout error, preferring simpler candidates on
   ties, then evaluates the selected candidate on untouched test trajectories.

The default search evaluates up to 12 candidates per environment (three polynomial degree
settings multiplied by four sparsity thresholds). The fourth environment provides a
held-out recovery check for a genuinely trigonometric right-hand side. The grammar and mutation
budget are bounded; generated source code is never executed.

Example:

    from aurora.autonomous_lab import run_virtual_discovery_suite

    for report in run_virtual_discovery_suite(seed=42):
        print(report.environment)
        print(report.selected_equations)
        print(report.final_test_rollout_rmse)
        for trial in report.candidate_trials:
            print(trial.search_id, trial.parent_search_id, trial.mutation)

## Important scientific boundaries

This is a controlled equation-recovery benchmark. The virtual environments
have predefined reference dynamics so that software can measure whether the
discovery loop recovers them. It does not establish discovery of a previously
unknown law of nature. Training uses exact derivatives from the simulator;
real experimental data generally has measurement noise and may not expose
derivatives or all state variables.

The candidate grammar currently includes polynomial interactions, sine, and
cosine terms only. It does not search arbitrary expressions, rational
functions, partial differential equations, or unrestricted symbolic programs.
Threshold variants provide deterministic sparsity refinement, not a general
evolutionary or reinforcement-learning researcher.

The test trajectories are generated separately from training and validation,
but they are still synthetic. Passing these tests verifies the implementation
on these controlled cases, not scientific validity in the real world.
Independent laboratory validation, SI-unit constraints, uncertainty analysis,
and provenance review remain separate requirements.

The virtual environment is an allowlist, not an arbitrary Python execution
sandbox. A per-run integration-step budget limits computational work.
