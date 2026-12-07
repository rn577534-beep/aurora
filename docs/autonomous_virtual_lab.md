# Autonomous virtual discovery loop

`aurora.autonomous_lab.run_autonomous_discovery` implements a bounded,
closed-loop discovery experiment rather than merely evaluating equations
provided by a caller.

## What it does

1. Creates one of three allowlisted virtual environments:
   exponential decay, logistic growth, or a damped oscillator.
2. Generates separate training, validation, and final test trajectories from
   independently sampled initial conditions.
3. Builds polynomial vector-field candidates (total degree 1 through 3) from
   the generated training states and exact simulator derivatives.
4. Fits each candidate equation using least squares and removes numerically
   negligible terms.
5. Applies every candidate equation as an ODE right-hand side and numerically
   integrates it with RK4 in the virtual environment.
6. Selects a model using validation rollout error, with simpler candidates
   preferred on exact ties.
7. Runs the selected model once on untouched test initial conditions and
   reports the final trajectory RMSE.

Example:

    from aurora.autonomous_lab import run_virtual_discovery_suite

    for report in run_virtual_discovery_suite(seed=42):
        print(report.environment)
        print(report.selected_equations)
        print(report.final_test_rollout_rmse)

## Important scientific boundaries

This is a controlled equation-recovery benchmark. The virtual environments
have predefined reference dynamics so that software can measure whether the
discovery loop recovers them. It does not establish discovery of a previously
unknown law of nature. Training uses exact derivatives from the simulator;
real experimental data generally has measurement noise and may not expose
derivatives or all state variables. The candidate grammar is limited to
polynomials of degree at most three. Independent laboratory validation,
physical-unit checks, uncertainty analysis, and provenance review remain
separate requirements.

The test trajectories are generated separately from training and validation,
but they are still synthetic. Passing these tests verifies the implementation
on these controlled cases, not scientific validity in the real world.

The virtual environment is an allowlist, not an arbitrary Python execution
sandbox. A per-run integration-step budget limits computational work.
