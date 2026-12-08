# AURORA Autonomous Virtual Lab

## Purpose and evidence boundary

The virtual lab generates controlled synthetic dynamical systems, samples
independent initial conditions, proposes candidate equations, fits them,
selects models on validation trajectories, and evaluates the selected model
on untouched test trajectories. This measures recovery of a known simulator.
It does **not** establish that a recovered equation is a law of nature, causal,
novel, or experimentally validated.

## Current discovery paths

### Feature-grammar evolution

The original autonomous discovery path searches a bounded polynomial and
allowlisted transform grammar. It uses deterministic seeded candidate
generation, sparsity mutations, feature-set crossover, validation rollout
ranking, and a held-out synthetic test split. Candidate generation and
integration are subject to explicit state, generation, and step budgets.

### Structural expression-tree evolution

The expression-tree path now augments its finite initial grammar with bounded
syntax-tree mutations and subtree crossover. Mutations can replace variable
leaves, wrap subtrees in allowlisted unary operators, construct addition or
multiplication nodes, and simplify a subtree by selecting a child. Crossover
exchanges a subtree between two parents.

Every candidate is constrained by maximum tree depth, node count, population,
generation, and candidate limits. Evaluation uses immutable allowlisted
expression nodes; it does not execute generated Python or arbitrary user code.
The seeded search is reproducible. Training observations fit candidate
coefficients and rank the evolutionary population with a BIC-like objective:
training residual loss plus a tree-node complexity penalty. Node count is only
a complexity proxy, so this is a regularization heuristic rather than formal
BIC or a calibrated model probability. Validation observations choose the
sparse basis size; untouched test observations are reserved for final
assessment. This is bounded symbolic grammar evolution, not unrestricted
program synthesis or a guarantee of a global optimum.

### Seeded AST environment generation

The `evolved_generated` environment is constructed for each seed from a
bounded, allowlisted expression grammar. A seeded generator independently
chooses two distinct nonlinear operators from `sin`, `tanh`, and
`exp(-x^2)`, applies them to the cross-state product `x*y`, and samples
bounded amplitudes, cross-couplings, and positive linear damping rates. The
result is a two-state ODE with a fresh parameterized vector field and
independent initial conditions. The discovery report includes generated
parameter values and operator choices for reproducibility. Identical seeds
reproduce the same equations and parameters; different seeds create different
parameterized systems.

The generated ASTs are evaluated only by AURORA's allowlisted expression
interpreter. No generated source code, `eval`, shell command, or arbitrary
callable is executed. The damping-dominated coefficient ranges are intended
to keep the benchmark trajectories bounded over the configured short
horizon; the integrator still rejects divergence and non-finite values.

This is a meaningful step beyond selecting only named hand-written systems,
but it remains a constrained two-state generator over a small grammar. It
does not yet invent arbitrary state counts, discover new operator families,
or establish that generated equations describe physical systems.

### Replicated discovery across generated environments

`run_generated_expression_ensemble` runs the structural expression-tree
discovery path independently on 2–12 seeded `evolved_generated` systems.
Each system has a distinct generator seed and separately sampled training,
validation, and held-out test trajectories. The ensemble report preserves each run's generator parameters and
summarizes median and worst held-out rollout RMSE, plus how often exact
canonical terms recur in each state equation.

These recurrence counts are descriptive stability evidence within the
generator's bounded grammar. They are not probabilities that a term is true,
proof of a universal law, or evidence of transfer to nature. All systems
share the same two-state generator family, so the ensemble does not test
arbitrary physical regimes. The report preserves each run separately so
successful and poor recoveries remain visible rather than being hidden by
the median.

### Failure analysis and counterexample generation

`analyze_model_failures` freezes a previously discovered expression-tree
model and evaluates it on a deterministic, independently seeded pool of
initial conditions in a target virtual environment. It compares reference and
predicted trajectories step by step, reports aggregate and per-state RMSE,
counts numerical/expression divergences, and classifies observed error
patterns using explicit diagnostic heuristics.

The report returns the highest-error initial conditions as reproducible
counterexamples, including each trajectory's RMSE, worst-error time index,
elapsed simulation time, maximum state error, and most affected state. The
probe budget is bounded (2–128 trajectories) and the returned counterexample
set is bounded (1–16). Repeating the call with the same source report and
target seed reproduces the same probe set and ranking.

This stage diagnoses and exposes failures; it does not yet mutate or refit the
source model. Counterexamples are sampled from the target virtual generator's
initial-condition distribution, not discovered from real experiments. Error
labels are heuristics rather than causal explanations, and a clean probe does
not prove general validity.

### Adversarial environment search

`search_adversarial_environments` adds a bounded search loop on top of the
scenario generator. The first round explores the configured initial-state and
dynamics-scale ranges. Later rounds concentrate deterministic perturbations
around the strongest observed counterexample, while remaining inside the
caller-supplied bounds. The objective is explicitly the largest per-trajectory
rollout RMSE, not a probability that a model is false.

After selecting the hardest scenario, the search reconstructs a new generated
equation family member with an independent generator seed and repeats the
stress test at the selected scales. This confirmation audit is reported
separately and does not change the search winner. Search is bounded to 2–8
candidates per round, 1–5 rounds, and 2–64 probe trajectories.

This is adversarial testing within one synthetic two-state family, not
unrestricted environment invention or a physical experiment. The finite
search may overfit its simulator family; the independent audit is useful
confirmation but cannot establish real-world robustness.

### Autonomous virtual environment design

`evaluate_model_across_designed_environments` creates a reproducible suite
of fresh two-state virtual systems from the allowlisted generated ODE family.
For each scenario, a deterministic environment seed creates new equation
parameters, while the design engine samples bounded initial-state and global
dynamics scales. It then evaluates the frozen source model against each
scenario's simulator trajectories and reports per-environment and per-state
errors, failure classifications, the mean error, and the worst environment.

The suite is deliberately a stress-test generator, not a general-purpose
physical-world builder. It currently varies two controls around one
two-state generator; dynamics scaling changes the global time scale. No
scenario is used to refit or select the source model, and repeating a design
seed reproduces the same suite. Results describe only the finite synthetic
scenario set and are not evidence of real-world robustness.

### Failure-driven targeted equation evolution

`run_failure_driven_evolution` connects failure diagnostics to a bounded
structural search. It first probes a frozen parent model in a seeded virtual
environment, identifies the state equation associated with the largest
observed error, and applies deterministic allowlisted AST mutations to that
equation's selected features. These mutated features are injected as priority
candidates into the expression-basis search; ordinary grammar candidates
remain available as competitors.

The child model is fitted on newly generated training trajectories and its
basis size is selected only on newly generated validation trajectories. The
child's own test trajectories remain untouched. A separate audit seed then
evaluates the frozen parent and child on identical initial conditions; neither
audit score is used to refit or select the child. The report preserves parent
and child identifiers, targeted state, mutation rationale, proposed features,
both audit scores, and whether the child improved on that finite audit.

A child that does not improve is retained as an experimental result, not
promoted automatically. An audit improvement is conditional on the tested
virtual distribution and does not establish a physical law or guarantee
generalization. The grammar remains finite, allowlisted, and resource-bounded.

### Competing equation hypotheses

`run_expression_hypothesis_competition` evaluates 2–8 distinct search
configurations against the same seeded environment and the same train,
validation, and held-out test trajectories. Configurations vary the maximum
number of terms per equation and the bounded candidate budget, creating
competing sparse equation hypotheses with different search capacities.

The winner is selected **only** by validation rollout RMSE. A tie is resolved
deterministically by fewer selected terms, then by the smaller candidate
budget. Each contender's held-out test score is reported for transparency,
but test scores do not affect ranking or winner selection. This preserves the
test split as a final audit of the validation-selected model.

This is controlled competition among bounded grammar-search settings, not a
competition among unrestricted scientific theories. It does not yet generate
new observables or laboratory protocols. A lower error means better
prediction of this virtual simulator, not a truer explanation of nature.

## Trajectory-cluster bootstrap and structure stability

The expression-tree report supports a trajectory-level bootstrap. Instead of
resampling individual time rows as if they were independent, each replicate
samples complete training trajectories with replacement, preserving the
within-trajectory time sequence. For every replicate, AURORA reruns expression
basis selection and coefficient fitting.

For every canonical term selected in at least one bootstrap replicate,
including alternatives absent from the final point-estimate model, the report
includes:

- **Selection frequency:** the fraction of bootstrap replicates that selected
  that same canonical expression term. Low frequency indicates structural
  instability under trajectory resampling.
- **Coefficient interval:** the 2.5th and 97.5th percentiles of coefficients
  from replicates in which that term was selected. This is conditional on
  selection, not an unconditional confidence interval over all possible
  models. If a point-estimate term is never selected in any replicate, its
  interval is reported as `None`; the point estimate is never substituted
  for an unestimable interval.

The same validation split is reused to choose basis size in each replicate.
Consequently, these frequencies are stability diagnostics, not calibrated
posterior probabilities or formal confidence levels. They do not account for
systematic measurement error, model misspecification, uncertainty in the
simulator, or dependence between distinct experimental trajectories. The
bootstrap repetition count is bounded to control compute cost.

## SI dimensions and transfer checks

When state dimensions are supplied, expression features are filtered using
recursive SI dimension rules. Addition requires matching dimensions;
multiplication combines dimensions; transcendental operations require
dimensionless inputs. Coefficient dimensions are inferred from the target
derivative dimension and feature dimension. Caller-supplied dimensions are
assumptions, not independently verified measurements.

The transfer evaluator applies a discovered expression model unchanged to a
separately generated virtual regime. It does not refit on target data and
records a failure reason if rollout evaluation fails. This is a virtual
parameter-shift stress test, not independent laboratory validation.

## Known limitations and next scientific gates

1. The virtual environment is still selected from a finite set of reference
   systems; it is not an open-ended environment generator.
2. The expression grammar is finite and shallow. New operator families and
   deeper compositional structures require explicit implementation and tests.
3. A trajectory bootstrap cannot replace independent laboratories, instruments,
   specimens, or replication campaigns.
4. The Concrete dataset's recipe grouping is not proof of independent lab
   validation because specimen, batch, and laboratory identifiers are absent.
5. Predictive fit, low residuals, and stable feature selection do not prove
   mechanism, causality, or physical truth.

A scientific claim should therefore progress through distinct gates:
synthetic recovery, leakage-safe predictive validation, independent external
dataset replication, dimension/constraint checks, and finally a preregistered
physical experiment with calibrated uncertainty and provenance.


### Iterative failure-guided hypothesis refinement

`run_iterative_hypothesis_refinement` closes a bounded propose-test-promote
loop around the targeted mutation engine. Each round starts from the current
incumbent, diagnoses its errors, creates a targeted child equation, fits the
child on fresh train/validation/test splits, and then compares frozen parent
and child on a separate round-specific virtual audit seed. A child is promoted
only when its audit RMSE is lower; otherwise the incumbent is retained.

After all rounds, a new final audit seed compares the original model with the
selected model. This final audit is not used for promotion, so it provides a
post-loop check rather than another selection signal. The loop is bounded to
1–3 rounds, two-state systems, and the existing candidate/trajectory budgets.

The round audits are sequential and adaptive because later proposals depend
on earlier promotion decisions. They are therefore engineering gates within
the synthetic generator, not independent scientific replication. The final
audit is also synthetic. The engine still searches a finite allowlisted AST
grammar and cannot yet invent arbitrary physical variables, operator
families, measurement instruments, or laboratory protocols.


### Cross-family equation-model competition

`run_model_family_competition` compares two genuinely different search
representations over the same deterministic virtual system and seeded data
splits: (1) sparse feature-set evolution over a structured feature library,
and (2) bounded symbolic expression-tree search. Both independently regenerate
the same environment and use the same `SeedSequence(seed).spawn(3)` streams
for training, validation, and test initial conditions.

The family winner is selected only by validation rollout RMSE. A deterministic
tie-break prefers fewer selected terms and then the stable family order.
Held-out test rollout errors for both families are reported for transparency,
but they do not affect selection. This makes the comparison leakage-aware
within the synthetic benchmark and allows a user to see when a different
search representation predicts the same simulator better.

This is an initial cross-family contest, not a broad theory tournament. The
two families still share mathematical primitives and the same two-state
environment generator. They do not yet compete using learned latent-state
models, conservation-law-constrained models, stochastic differential
equations, causal graphical models, or models with different observable
variables. A family win is predictive evidence only for this simulator and
split; it is not proof that its equation is the true physical mechanism.


### Numerical symmetry and conservation-constraint audit

`audit_discovered_model_constraints` examines a frozen discovered model
without refitting it. It performs two bounded numerical diagnostics on seeded
independent probe states:

- **Central inversion equivariance:** compares the learned vector field
  (f(-x)) with (-f(x)). The normalized residual measures how closely the
  model respects this particular symmetry.
- **Candidate linear invariant:** uses an SVD of sampled vector-field values
  to search for a nonzero coefficient vector (c) with (c^T f(x)\approx 0).
  Such a direction is a candidate conserved linear combination of states.

The default audit uses 128 probe points; the budget is bounded to 32–2048.
Tolerances are explicit numerical thresholds, not confidence levels. The
search only tests central inversion and linear invariants. It does not discover
arbitrary Lie symmetries, nonlinear conserved quantities, Hamiltonian
structure, or Noether currents. A negative result means no candidate was
found under this finite test, not that no symmetry or conservation law exists.
These diagnostics operate on the fitted model and synthetic state probes;
they do not establish a physical law.


### Polynomial Hamiltonian-structure audit

The harmonic_oscillator virtual environment provides a known canonical two-state benchmark with position/momentum coordinates and vector field dq/dt = p, dp/dt = -q. It can be passed through the normal autonomous discovery pipeline, so AURORA must infer the equations from generated trajectories rather than receiving the hidden equation as the fitted model.

The audit_discovered_hamiltonian_structure function searches a bounded polynomial family for a candidate scalar invariant H(q,p). It fits the coefficients on one seeded discovery-probe set by minimizing the directional derivative (grad H)·f. A second, independently seeded probe set is held out to evaluate relative energy-rate drift. The audit also estimates phase-space divergence with central finite differences. It reports the candidate polynomial, discovery and audit residuals, divergence, and separate pass/fail diagnostics.

The search is limited to two-state models and polynomial degree 2–6. The default degree is four; probe counts are bounded from 64 to 4096. The candidate is selected on discovery probes only; audit probes do not refit it. Both low energy drift and low divergence are required before the report marks Hamiltonian structure as supported. A damped oscillator is an important negative-control example because dissipation produces nonzero phase-space divergence and energy decay.

This is a numerical structural audit, not a proof of a global Hamiltonian, not unrestricted nonlinear invariant discovery, and not a Noether theorem implementation. The fitted H is a polynomial candidate in the supplied coordinates; finite-region success does not establish that those coordinates are physically canonical. Synthetic oscillator recovery is a software benchmark, not a real-world experiment.


### Nonlinear quartic Hamiltonian benchmark

The `nonlinear_hamiltonian` environment extends the harmonic oscillator with a quartic potential. Its hidden dynamics are dq/dt = p and dp/dt = -q - 0.2q^3, corresponding to H(q,p) = p²/2 + q²/2 + 0.05q⁴. AURORA receives only generated trajectories during discovery; the known potential is retained as benchmark ground truth for the test, not supplied to the fitting routine.

The regression test runs sparse autonomous discovery with polynomial vector-field terms through degree three, then fits a polynomial first integral through degree four on discovery probes and evaluates it on independently seeded audit probes. This checks whether the system can recover a nonlinear energy invariant rather than only the quadratic harmonic-oscillator case. The tolerance is intentionally numerical and finite-sample; passing is evidence of recovery on this synthetic benchmark, not proof of a general nonlinear discovery capability.


### Polynomial invariant-space independence analysis

The `analyze_polynomial_invariant_space` routine extends single-invariant discovery by building a bounded polynomial basis (degree 2–6) and estimating the nullspace of the directional-derivative design matrix grad(I)·f. It reports numerical rank, coefficient-space nullity, singular-value ratios, a deterministic coefficient basis, and independent audit residuals. It separately estimates functional independence from the rank of candidate gradients across held-out probe points.

This distinction matters: H and H² are different coefficient vectors but are functionally dependent because one is a function of the other. For a two-state system, the functional independence rank cannot exceed two. The audit uses distinct seeded discovery and audit point sets, and never refits on the audit set. The rank threshold is user-configurable within a strict bounded range because approximate learned vector fields do not generally produce exact algebraic nullspaces.

The result is a numerical estimate for the frozen discovered vector field, not a proof that all invariants have been found. A finite polynomial basis can miss non-polynomial, rational, piecewise, or higher-degree invariants; numerical rank depends on the probe region and threshold. Synthetic tests validate deterministic behavior and schema constraints, not physical laws.


### Canonical symmetry discovery and Noether-style audit

The `analyze_canonical_symmetry_space` routine searches a bounded polynomial family of scalar generators G(q,p). Each generator defines a canonical infinitesimal vector field X_G = (dG/dp, -dG/dq). AURORA fits the Lie-bracket condition [f, X_G] = 0 on discovery probes, estimates the nullspace using a column-normalized SVD, and freezes each candidate before checking it on independent audit probes.

The audit reports the relative commutator residual, the conservation-rate residual dG/dt = grad(G)·f, and phase-space divergence. It marks a Noether-style link only when all three diagnostics meet their separate tolerances. A harmonic oscillator is the positive synthetic benchmark; a damped oscillator is a negative control because its nonzero divergence prevents the Noether-link flag even if a candidate happens to look approximately symmetric.

This is deliberately called a Noether-style numerical consistency check, not a general Noether theorem prover. The routine assumes two canonical coordinates, searches only polynomial generators of bounded degree, uses finite-difference Jacobians for the learned vector field, and tests a finite region. A passing result is not proof of a global symmetry, a unique conserved quantity, or a real-world physical law.


### Derivative uncertainty for sampled trajectories

The `aurora.discovery.noisy_data.estimate_derivatives_with_uncertainty` helper estimates each state derivative with a local polynomial least-squares fit and returns a conditional standard error for every sample and state channel. `differentiate_trajectories_with_uncertainty` applies the estimator independently to each trajectory before concatenation, so a local window never crosses an experimental-trajectory boundary.

The uncertainty is computed from the local residual variance and the derivative-coefficient covariance of the least-squares design. At least one residual degree of freedom is required. The uniform-grid estimator is conditional on a fixed sampling interval; `estimate_derivatives_with_uncertainty_at_times` instead uses each window's actual timestamps for irregular grids. Both retain independent homoscedastic measurement-error assumptions and do not account for smoothing bias, hyperparameter selection, correlated noise, hidden states, or uncertainty in the physical measurement process. Treat them as diagnostic estimates, not calibrated confidence intervals.

This is a derivative-estimation primitive; it is not yet an end-to-end real-data ODE discovery workflow. Real time-series discovery still requires explicit time/state/group metadata, group-disjoint trajectory splits, unit checks, validation-only model selection, and final held-out trajectory rollout evaluation.


### Provenance-aware time-series ODE discovery adapter

The `aurora.discovery.run_timeseries_ode_discovery` API and `scripts/run_timeseries_ode_discovery.py` CLI provide a first end-to-end adapter for measured trajectory tables. A valid manifest must declare one `time` column, one or more `feature` state columns, and at least one `group` column identifying complete trajectories. State quantities must be unique. The adapter verifies the manifest and CSV hashes, normalizes supported values to SI, sorts samples within each trajectory, requires strictly increasing timestamps, and creates train/validation/test partitions using the existing provenance-aware group splitter. Derivatives use actual local timestamps, and RK4 rollout uses each trajectory's variable step sizes; the report records median, minimum, maximum, and uniformity of observed intervals.

Each trajectory is differentiated independently with the local-polynomial estimator and its conditional derivative standard errors. Bounded symbolic expression candidates are fit using training trajectories, selected using validation derivative RMSE, and evaluated once on held-out test derivative targets. The frozen vector field is then integrated with RK4 over each held-out test trajectory. Only that trajectory's first observed state initializes the rollout; all later observed states are evaluation targets and are never fed back into the solver. The report includes data and split hashes, trajectory-membership-aware split hash, group counts, selected equations, derivative errors, mean test derivative standard errors, and held-out rollout RMSE/MAE.

Example:

```bash
python scripts/run_timeseries_ode_discovery.py \
  --manifest data/experiment.provenance.json \
  --csv data/experiment.csv \
  --output artifacts/time-series-discovery.json \
  --frozen-model-output artifacts/frozen-vector-field.json
```

The adapter includes an RK4 held-out rollout and normalizes supported input units to coherent SI values before differentiation and fitting. Candidate features are filtered by SI dimensions. The new `discover_coupled_expression_basis` routine builds one shared symbolic feature library for all state derivatives, fits an output-specific coefficient vector for every state, and selects the common support using a normalized joint validation objective. This allows cross-state coupling while avoiding unrelated feature supports being selected independently. Conditional derivative standard errors produce clipped inverse-variance sample weights for training and validation; raw and weighted held-out derivative errors are both reported. This remains a bounded grammar and optimizer, not unrestricted scientific discovery or a guarantee of a global optimum. The unit registry is explicit: unsupported units are rejected rather than guessed. Shared-support selection can still omit a feature family outside the grammar, and uncertainty weights cannot correct smoothing bias or correlated errors. Rollout errors accumulate integration and model error and can be sensitive to the sample interval. Group-disjoint partitions cannot establish independent laboratory replication. A synthetic fixture in `tests/test_timeseries_discovery.py` tests software behavior only and is not scientific evidence. A non-finite rollout is rejected rather than silently scored.


### Frozen model artifacts and external replay

The optional CLI flag --frozen-model-output writes a replayable model alongside the report. The aurora.discovery.freeze_timeseries_report API converts a completed time-series discovery report into a versioned JSON artifact. The artifact stores allowlisted expression trees, fitted coefficients, coefficient dimensions, state quantities and SI units, algorithm identifier, exact search configuration and random seed, source manifest/data SHA-256 hashes, and group-split hash. write_frozen_model and load_frozen_model validate the schema and a deterministic SHA-256 fingerprint. The loader enforces artifact-size, AST-depth, node-count, state-count, and operation allowlists; it never deserializes Python objects or evaluates source code.

The evaluate_frozen_model API replays the stored vector field without fitting. For a candidate new dataset, audit_frozen_model_dataset_independence first checks that the supplied original files match the artifact's recorded source hashes, then invokes the existing provenance and sample-overlap auditor. evaluate_frozen_model_on_independent_data reads the audited target CSV itself, checks state quantities and SI dimensions, estimates derivatives using the frozen estimator configuration, and scores both derivative predictions and variable-step RK4 trajectory rollouts without refitting. The result records the target manifest/data hashes and the unresolved independence warnings. This binds evaluation to the dataset whose hashes and overlap were audited.

Important interpretation: the fingerprint detects modification only when the expected fingerprint is trusted; it is not a digital signature and does not authenticate who created the artifact. Likewise, no_declared_overlap_detected means only that the available metadata audit found no overlap. The dataset auditor intentionally does not certify independent sampling, so the frozen replay result preserves independent_holdout_verified=false unless a future evidence process can establish stronger independence. Software tests use synthetic fixtures and do not establish scientific validity.


### Experimental evidence readiness and measurement uncertainty

The dataset evidence audit (`aurora.datasets.audit_experimental_evidence`) checks CSV/manifest integrity, source locator, specific license declaration, phenomenon, experimental unit, measurement method, collection/study/laboratory identifiers, upstream source IDs, semantic state columns, trajectory groups, and declared per-state measurement standard deviations. It also checks that each sigma column has the same physical dimension as its state and that every recorded sigma is finite and positive. It reports missing requirements rather than guessing them. Its `ready_for_uncertainty_aware_validation` flag means only that these metadata requirements are present; it does not authenticate the source, prove independent sampling, or validate a scientific claim.

Frozen external replay now includes source and target evidence-readiness reports. If the target manifest declares a `measurement_uncertainty_columns` mapping from every state quantity to a metadata column, with `measurement_uncertainty_kind` set to `standard_deviation`, the replay checks matching physical dimensions and positive finite sigma values. It reports the standardized trajectory residual relative to measurement sigma and the fraction within 1.96 measurement standard deviations. This is a measurement-only residual diagnostic, not a predictive interval or a calibrated 95% coverage claim: model uncertainty is not estimated. If uncertainty columns are absent, these metrics are omitted/empty and the evidence-readiness report explains the gap.

An external replay can be run with:

```bash
python scripts/evaluate_frozen_model.py --model artifacts/frozen-vector-field.json --source-manifest data/source.provenance.json --source-csv data/source.csv --target-manifest data/new-experiment.provenance.json --target-csv data/new-experiment.csv --output artifacts/external-replay.json
```


## Competing frozen hypotheses: validation selection and untouched audit

AURORA can now compare at least two frozen vector-field candidates that share the exact source manifest/data provenance and the same ordered state/time schema. Each candidate is replayed without refitting on a declared validation trajectory dataset. Candidate ranking uses the root-mean-square of its scale-normalized derivative RMSE and scale-normalized rollout RMSE across states. This reduces domination by a state variable with a numerically large unit scale; it does not make different experiments interchangeable.

The selected fingerprint is then evaluated once on a separate audit dataset. The audit dataset is not used to rank candidates. A metadata/sample-overlap audit is also run between validation and audit datasets, and blocking overlap findings stop the competition. A clean result still does not prove independent collection: independent_holdout_verified deliberately remains false unless there is stronger external evidence than manifest metadata.

Candidate prediction disagreement is reported on validation inputs as an ensemble-spread diagnostic. It is not calibrated epistemic or predictive uncertainty. The untouched audit score is a final evaluation, not a reason to switch to the runner-up. If the selected model fails, the workflow should record that result and design a new hypothesis round using new validation and audit data rather than repeatedly tuning against the same audit set.

Run a competition with:

```bash
python scripts/compare_frozen_models.py \
  --model artifacts/candidate-a.json \
  --model artifacts/candidate-b.json \
  --source-manifest data/source.provenance.json \
  --source-csv data/source.csv \
  --validation-manifest data/validation.provenance.json \
  --validation-csv data/validation.csv \
  --audit-manifest data/untouched-audit.provenance.json \
  --audit-csv data/untouched-audit.csv \
  --output artifacts/model-competition.json
```

The comparison is still bounded to frozen candidates generated by existing discovery runs. It is not yet an autonomous experimental-design engine and does not estimate calibrated model uncertainty.


Generate reproducible candidate artifacts from the same source dataset and the same group-aware split before comparing them:

```bash
python scripts/generate_model_candidates.py \
  --manifest data/source.provenance.json \
  --csv data/source.csv \
  --output-dir artifacts/candidates \
  --seed 42
```

The generator varies only bounded search settings (candidate budget and expression-tree depth/node limits). It records each fingerprint and the common source/split hashes in candidate-family.json. Then pass the generated candidate JSON files to compare_frozen_models.py together with separate validation and untouched audit datasets. Do not use the audit dataset to tune search settings or select a runner-up.
