# AURORA implementation roadmap

## M0.1 — Scientific foundation
- [x] Python package metadata and test configuration
- [x] Candidate-model and metrics records
- [x] Scientific engine contract and registry
- [x] Sparse polynomial discovery baseline
- [x] Deterministic held-out evaluation
- [x] SI dimensional-analysis utility
- [x] Initial unit tests
- [x] Execute CI and record baseline results (14 tests and Ruff passed on validated commit)

## M0.2 — Discovery quality
- [x] Add exact/noisy synthetic equation-recovery tests and a repeatable benchmark harness
- [x] Add feature-column normalization and design rank/condition diagnostics
- [x] Add forward-chaining time holdout for dynamical-system discovery
- [ ] Add general train/validation/test strategies for static regression
- [x] Add optional PySR symbolic-regression adapter
- [x] Add optional PySINDy adapter for dynamical systems
- [x] Report selected-term complexity and percentile benchmark intervals across repeated seeds
- [ ] Add calibrated coefficient/model uncertainty
- [ ] Add literature-based duplicate/novelty review workflow

## M0.3 — Evidence and experiment records
- [x] Dataset provenance record with source, license, timestamp, and SHA-256
- [x] Experiment manifest with deterministic configuration hash
- [ ] Source independence and derivation graph
- [x] Initial reproducible experiment manifest
- [ ] Benchmark report generation

## M0.4 — Simulation adapters
- [ ] Solver plugin manifest and compatibility checks
- [ ] Sandboxed worker execution
- [ ] First optics/electromagnetics adapter
- [ ] Solver input/output normalization and unit conventions
- [ ] Resource accounting and cancellation

## M0.5 — Research orchestration
- [ ] Research task graph
- [ ] Tool selection and planning
- [ ] Human approval gates
- [ ] Falsification and experiment-design workflow
- [ ] Report generation with evidence traceability

## M1.0 — Research platform
- [ ] API and user interface
- [ ] Persistent project and experiment storage
- [ ] Distributed compute integration
- [ ] Domain-specific validation suites
- [ ] Security, access control, and operational monitoring

Milestones are gated by tests and documented evidence. No milestone is complete merely because files or interfaces exist.
