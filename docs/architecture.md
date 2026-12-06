# AURORA architecture — initial technical specification

## System boundary

AURORA is a research orchestration platform, not a universal simulator implemented as one monolithic model. Domain solvers remain independently testable tools. AURORA coordinates data, model proposals, solver execution, evidence, and validation.

## Core components

1. Research coordinator — decomposes a research question into explicit tasks and routes work to tools.
2. Knowledge and provenance — stores sources, datasets, licenses, assumptions, derivation links, and sequential content-digest transformation records.
3. Discovery core — proposes candidate equations and mechanisms from observations.
4. Mathematical constraints — checks units, algebraic structure, and domain-specific invariants where applicable.
5. Simulation adapters — expose external numerical solvers through a stable interface.
6. Experiment manager — records inputs, environment, versions, random seeds, outputs, and metrics.
7. Verification and falsification — evaluates held-out predictions, uncertainty, robustness, counterexamples, and separate per-dataset performance.
8. Research interface — exposes reports, plots, model comparisons, and human approval gates.

## Candidate-model lifecycle

observations -> data audit -> candidate generation -> constraint checks -> model selection -> held-out prediction -> falsification -> expert review -> experimental validation

A model must retain its status. Suggested statuses are candidate, numerically_verified, empirically_supported, contradicted, and unverified. These statuses must never be collapsed into a single confidence score.

## Discovery methods

The initial discovery adapters are sparse polynomial regression, optional PySR symbolic regression, and optional PySINDy ODE identification. Planned additions include:

- Bayesian model comparison for uncertainty-aware candidate ranking.
- Causal discovery methods only when assumptions and intervention limitations are explicit.
- Neural differential-equation methods for cases where interpretable closed-form equations are not adequate.

The system should compare methods rather than assume one algorithm is best for every domain.

## Implemented domain adapter: paraxial optics

The first optics adapter composes 2x2 ABCD matrices for ideal free-space sections and thin lenses, transforms Gaussian-beam q parameters, and reports its paraxial assumptions. A separate 1D Yee-grid FDTD adapter models a transverse wave in a homogeneous, lossless medium with PEC end walls and a CFL stability check. It is not a general 2D/3D Maxwell solver; absorbing boundaries, material interfaces, conductivity, dispersion, and general polarization coupling remain outside scope.

## Scientific safeguards

- Keep discovery and evaluation data separate.
- Record data lineage and dataset license.
- Preserve transformation steps as a digest-linked audit chain; bind the original CSV digest, derived numeric-content digest, and declared transformation chain into the experiment configuration hash. Distinguish declared records from independently verified execution.
- Report per-dataset metrics and worst-case behavior rather than relying only on pooled scores.
- Treat independence-group labels as declarations, not verified independence.
- Represent derivation links and declared source-independence groups; do not infer independence from different publication titles.
- Preserve pre-registered acceptance thresholds and contradicted outcomes.
- Preserve failed and contradicted candidates.
- Check dimensions before interpreting physical equations.
- Apply conservation laws and symmetries only when justified by the system and regime.
- Compare against known models and literature before making novelty claims.
- Require domain-expert review and real-world validation for scientific claims.
- Execute untrusted plugins in isolated workers with resource limits and no ambient secrets.

## Initial implementation boundary

Milestone 0.1 implements a small Python package, a sparse polynomial discovery baseline, a plugin contract, and an SI dimensional checker. It does not yet implement autonomous agents, external solver execution, a web application, a database, or universal domain coverage.
