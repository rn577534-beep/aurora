# AURORA implementation roadmap

## M0.1 — Scientific foundation
- [x] Python package metadata and test configuration
- [x] Candidate-model and metrics records
- [x] Scientific engine contract and registry
- [x] Sparse polynomial discovery baseline
- [x] Deterministic held-out evaluation
- [x] SI dimensional-analysis utility
- [x] Initial unit tests

## M0.2 — Discovery quality
- [x] Exact/noisy synthetic equation-recovery tests and repeatable benchmark harness
- [x] Feature-column normalization and design rank/condition diagnostics
- [x] Forward-chaining time holdout for dynamical-system discovery
- [x] General random and forward train/validation/test split utility
- [x] Optional PySR symbolic-regression adapter
- [x] Optional PySINDy adapter for dynamical systems
- [x] Selected-term complexity and percentile benchmark intervals
- [x] Residual bias, spread, lag-1 correlation and outlier diagnostics
- [x] Candidate comparison using RMSE and AICc heuristic
- [x] Conditional percentile bootstrap intervals for fixed linear designs
- [x] First reproducible real-data predictive baseline executed on UCI Airfoil Self-Noise (10 grouped holdouts; not scientific-law validation)
- [x] Same-split Airfoil comparison executed: training-mean, standardized linear least squares, and sparse polynomial (10 grouped repeats; predictive-only)
- [x] Second real dataset acquired and benchmarked: UCI Concrete Compressive Strength (10 ingredient-recipe grouped holdouts; predictive-only)
- [ ] Calibration across multiple independently sourced experimental datasets and domain-specific physical baselines
- [x] UCI Airfoil Self-Noise source/license metadata, parser, SHA-256 acquisition pipeline, and grouped-holdout benchmark script (executed successfully in GitHub Actions; benchmark report archived)
- [x] UCI Concrete Compressive Strength workbook parser, optional XLS reader, SHA-256 acquisition pipeline, and recipe-group benchmark (executed successfully in GitHub Actions; combined report archived)
- [ ] Feature-selection/model-form uncertainty and coverage calibration
- [ ] Literature-based duplicate/novelty review workflow

## M0.3 — Evidence and experiment records
- [x] Dataset provenance record with source, license, timestamp, and SHA-256
- [x] Experiment manifest with deterministic configuration hash
- [x] Source independence and derivation graph (declared metadata only)
- [x] Sequential transformation audit trail with content-digest continuity checks
- [x] Per-dataset evaluation with macro and worst-case reporting
- [x] Paired per-split RMSE comparison and directional stability summary (descriptive; no inferential confidence claims)
- [ ] Automated benchmark report generation
- [ ] Verified source/license validation
- [x] Numeric CSV ingestion with exact-file SHA-256 fingerprint
- [x] Integration of transformations with ingestion and experiment manifests

## M0.4 — Simulation adapters
- [x] Solver plugin manifests and compatibility checks for implemented FDTD and paraxial optics models
- [x] JSON-only allowlisted subprocess worker with timeout and optional POSIX memory limit (not a hardened sandbox)
- [x] First paraxial Gaussian-beam optics adapter (ABCD matrices)
- [x] Gaussian-beam propagation benchmark against analytical Rayleigh-range relations
- [x] One-dimensional Yee-grid FDTD solver for a homogeneous, lossless medium (CFL checked)
- [x] Analytical Yee dispersion relation diagnostic and grid-refinement tests
- [x] Gaussian-pulse travel-time benchmark against homogeneous-medium propagation speed
- [x] Source-free modified-energy conservation check for the leapfrog Yee update
- [x] Analytical group-velocity diagnostic and grid-refinement tests
- [x] Initial 2D TMz Yee-grid FDTD solver foundation (homogeneous, lossless, PEC)
- [x] Corrected leapfrog Ez update to retain the previous electric field at each time step
- [x] Optional first-order Mur-1 absorbing edges and source-free initial-field support (approximate; not PML)
- [x] 2D source-free plane-wave propagation check against analytic translation (numerical tolerance test)
- [x] 2D source-free PEC cross-time Yee modified-energy conservation diagnostic and regression test
- [x] 2D Gaussian plane-wave grid-refinement convergence regression test (three resolutions)
- [x] Normally incident Gaussian-pulse regression: Mur-1 returned peak is lower than PEC under identical conditions (relative comparison only; not calibrated reflection coefficient)\n- [ ] Quantified Mur reflection coefficient versus frequency, incidence angle, and grid refinement
- [ ] Full-wave optics/electromagnetics solver adapter
- [x] Explicit SI unit declarations in solver manifests
- [x] Explicit conversion/normalization for registered SI and derived units
- [x] Cooperative step/time/estimated-memory accounting and cancellation for 1D/2D FDTD loops

## M0.5 — Research orchestration
- [ ] Research task graph
- [ ] Tool selection and planning
- [ ] Human approval gates
- [x] Pre-registered held-out falsification threshold workflow
- [ ] Robust falsification and experiment-design workflow
- [ ] Report generation with evidence traceability

## M1.0 — Research platform
- [ ] API and user interface
- [ ] Persistent project and experiment storage
- [ ] Distributed compute integration
- [ ] Domain-specific validation suites
- [ ] Security, access control, and operational monitoring

Milestones are gated by tests and documented evidence. No milestone is complete merely because files or interfaces exist. Synthetic unit tests verify software behavior, not scientific accuracy.
