# Autonomous virtual discovery loop

`aurora.autonomous_lab.run_autonomous_discovery` implements a bounded,
closed-loop discovery experiment rather than merely evaluating equations
provided by a caller.

## What it does

1. Creates one of five fixed virtual environments (including the two-state coupled nonlinear system) or a seeded generated environment:
   exponential decay, logistic growth, a damped oscillator, or nonlinear sine dynamics, or a newly generated scalar system with randomized stable coefficients.
2. Generates separate training, validation, and final test trajectories from
   independently sampled initial conditions.
3. Builds an allowlisted equation grammar containing constants, polynomial
   interactions through degree three, and six state transforms: sine, cosine,
   hyperbolic tangent, Gaussian-shaped exponential, log-one-plus-square, and
   a saturating rational transform.
4. Fits candidate vector fields with sequential thresholded least squares.
5. Mutates candidate sparsity by trying a bounded sequence of thresholds.
6. Performs greedy structural mutations: proposes adding or removing one
   allowlisted feature, refits each proposal, and keeps the best improvement
   under a BIC-like training score. Every child records its parent and exact
   mutation, making the search lineage auditable.
7. Applies every candidate equation as an ODE right-hand side and numerically
   integrates it with RK4 in the virtual environment.
8. Groups candidates by their degree and active-term signature, retaining the
   best validation representative from each structure.
9. Evolves a bounded population for up to three generations by intersecting or
   uniting parent feature sets, then applying one-feature add/remove mutations.
   Each offspring is refit on training data and evaluated on validation rollouts.
10. Builds a bounded finalist population (default 24, configurable from 2 to 128)
    from distinct structures, selects by validation rollout error, and evaluates
    the winner on untouched test trajectories.

The default search starts with up to 12 sparse candidates per environment
(three polynomial degree settings multiplied by four sparsity thresholds),
then adds up to two structural mutations per sparse candidate when a proposal
improves the BIC-like training score. Each round evaluates at most two informed
proposals (remove the weakest fitted term or add the strongest residual-correlated
term), keeping the search cheaper than exhaustive neighbor enumeration. The
actual candidate count varies with the data and is bounded by the mutation
budget. The grammar currently accepts at most eight state variables. The fourth environment provides a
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

## Generated environments, noisy measurements, and SI dimensions

Pass `environment="generated"` to create a new seeded virtual system. Its
hidden coefficients are sampled from bounded ranges and its dynamics combine
linear damping, cubic damping, and a sine term. The generated equation is not
provided to the search routine; it is used only by the simulator to generate
observations and score validation/test rollouts. Repeating a seed reproduces
the same environment.

Pass `measurement_noise_std` above zero to corrupt sampled training states
with seeded Gaussian measurement noise. A local polynomial least-squares
derivative estimator then estimates derivatives separately within each
trajectory, avoiding raw finite-difference amplification and trajectory-boundary
mixing. Validation and test scoring still use clean simulator trajectories.
This is a controlled noise experiment, not a claim that Gaussian noise models
every real instrument.

Pass a `state_dimensions` mapping of state name to `Dimension` to enable SI
constraints. Trigonometric features are excluded for dimensioned state
variables because their arguments must be dimensionless. The report records
inferred coefficient dimensions for each output/active-term pair, so a
coefficient can carry units needed to make each equation term dimensionally
consistent. This does not verify the correctness of the supplied units or
establish physical validity.

## Important scientific boundaries

This is a controlled equation-recovery benchmark. The virtual environments
have predefined reference dynamics so that software can measure whether the
discovery loop recovers them. It does not establish discovery of a previously
unknown law of nature. The default noise-free mode uses exact simulator derivatives. The optional
noisy mode estimates derivatives from corrupted samples; real experimental
data may also have unknown calibration, correlated noise, missing variables,
and latent states.

The candidate grammar includes polynomial interactions, unary transforms
(`sin`, `cos`, `tanh`, `exp(-x²)`, `log(1+x²)`, and `x/(1+x²)`), plus
a bounded compositional layer over pairwise state products
(`sin(x*y)`, `tanh(x*y)`, and `exp(-(x*y)²)`). Pair-product transforms are
admitted under SI constraints only when the product is dimensionless. This
expands the search space but remains a finite, allowlisted grammar rather than
arbitrary nested expression trees. It does not search general rational functions,
partial differential equations, or unrestricted symbolic programs. With SI
metadata supplied, transforms are admitted only for dimensionless state inputs.
Threshold variants and one-term add/remove/replace mutations provide deterministic,
local structure refinement. Replacement is a greedy proposal and may be skipped
when no inactive feature is available or when its BIC-like score does not improve.
A diversity-controlled finalist population then collapses identical
(degree, active-term) structures and keeps the best validation representative.
The evolutionary stage is a deliberately bounded genetic-style search over a
finite feature grammar. It combines parent feature sets and applies add/remove
mutations, with a maximum of 32 features per offspring. It propagates inferred
SI coefficient dimensions to evolved offspring and filters nonlinear terms
whose function arguments are not dimensionless. It does not yet evolve
arbitrary syntax trees or optimize continuous constants through genetic
operators. The BIC-like score is a search heuristic, not a
probability that a model is true; this is not an unrestricted evolutionary or
reinforcement-learning researcher.

The test trajectories are generated separately from training and validation,
but they are still synthetic. Passing these tests verifies the implementation
on these controlled cases, not scientific validity in the real world.
Independent laboratory validation, calibrated SI metadata, uncertainty analysis,
and provenance review remain separate requirements.

The virtual environment is an allowlist, not an arbitrary Python execution
sandbox. A per-run integration-step budget limits computational work.


## Bounded symbolic expression-tree module

The experimental `aurora.discovery.expression_tree` module adds a second,
tree-shaped representation alongside the existing feature-vector search.
It builds deterministic trees from variables, pairwise products, and
allowlisted unary functions. Every tree is bounded by depth and node count;
evaluation dispatches only on fixed operations and never executes generated
source code.

`search_expression_trees` wraps each feature tree in an affine expression
and fits its intercept and scale using a bounded deterministic coordinate
search initialized by least squares. The returned training RMSE is a fitting
diagnostic only. A caller must use separate validation observations for
candidate selection and a final untouched test set for reporting.

The module now also exposes `discover_expression_tree`, which fits constants on training data, ranks trees on a separate validation split, and evaluates only the selected tree on an untouched test split. It records per-candidate validation error and the final held-out test error. Split schemas and finite values are checked before the search begins. The module also infers SI dimensions recursively: addition requires equal
dimensions, multiplication composes dimensions, and trigonometric/hyperbolic
and exponential transforms require dimensionless arguments. This module is
currently an experimental discovery primitive; the main autonomous virtual
lab still selects its integrated candidates using the existing feature-grammar
and rollout-evaluation path. The expression-tree primitive is not yet an
end-to-end replacement for that loop, and its coordinate search does not
guarantee a global optimum.


## No-refit transfer between virtual environments

The discovery report now retains the selected feature specification and
coefficient matrix. `evaluate_model_transfer` can apply that exact equation
to a separately seeded virtual environment with the same state schema.
Target coefficients are not refitted or tuned. The report records target seed,
trajectory count, rollout RMSE, and any divergence/non-finite failure reason.
A changed parameter seed is a useful robustness check, but it remains a
simulator-to-simulator experiment; it is not laboratory replication or proof
of physical generalization.


## Integrated multi-term expression-tree virtual discovery

`run_expression_tree_virtual_discovery` now connects the symbolic tree
grammar to the autonomous virtual experiment loop. The new
`coupled_nonlinear` environment has two interacting state variables and
nonlinear cross-state terms. AURORA generates its own train, validation, and
test trajectories, searches a sparse multi-term expression basis separately
for each state derivative, fits coefficients on training data, chooses basis
size using validation derivative error, assembles the discovered vector
field, and runs that field through RK4. Validation and untouched test rollout
errors are both reported.

The basis search uses greedy residual-correlation to add terms and jointly
refits coefficients by least squares. This is a practical bounded symbolic
regression strategy, not exhaustive search. The integrated tree path now accepts an explicit mapping of state names to SI dimensions. When supplied, it recursively filters candidate features: sums require equal dimensions, products compose exponents, and nonlinear functions require dimensionless arguments. It infers each derivative target dimension as state-dimension per second and records the implied coefficient dimensions for every selected term. The mapping must define every state exactly once. When no mapping is supplied, the report explicitly marks SI filtering as unapplied; the system does not guess physical units.
