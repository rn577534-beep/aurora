# AURORA — AI Research & Simulation Laboratory

AURORA is an open, modular foundation for AI-assisted scientific research. Its first implementation focuses on **auditable equation discovery**, mathematical model evaluation, and reproducible experiments.

> AURORA proposes candidate models; it does not declare scientific laws. A discovered equation is a hypothesis until independently tested against new observations and, where appropriate, physical experiments.

## Current status

**Current stage — Discovery, validation and early simulation infrastructure (M0.2–M0.4)**

- [x] Python package and development configuration
- [x] Explicit model/result data structures
- [x] Pluggable scientific-engine contract and registry
- [x] Solver capability manifests, unit declarations, compatibility checks, and solver catalog
- [x] Baseline sparse polynomial equation-discovery method
- [x] Train/test evaluation and reproducible random splitting
- [x] Three-way train/validation/test splitting (random and forward-ordered)
- [x] Residual diagnostics and transparent AICc/RMSE candidate comparison
- [x] Conditional bootstrap coefficient intervals for fixed linear designs
- [x] Initial SI dimensional-analysis utility
- [x] Scale-normalized sparse fitting with conditioning diagnostics
- [x] Synthetic benchmark harness and benchmark interpretation guide
- [x] Optional PySR symbolic-regression adapter
- [x] Optional PySINDy time-series ODE adapter with forward holdout
- [x] Dataset provenance records and immutable experiment manifests
- [x] JSON dataset-manifest integrity verification (CSV hash, row count, schema, units metadata)
- [x] Persistent SQLite catalog for verified local scientific datasets
- [x] Numeric CSV ingestion with SHA-256 source-file fingerprinting
- [x] Evidence derivation graph with declared source-independence groups
- [x] Pre-registered held-out falsification checks
- [x] First paraxial Gaussian-beam optics engine (ABCD matrices)
- [x] Gaussian-beam radius and wavefront curvature checks against Rayleigh-range theory
- [x] Sequential transformation audit trail with content-digest chaining
- [x] Per-dataset evaluation with macro and worst-case reporting
- [x] One-dimensional Yee-grid FDTD electromagnetic wave solver with CFL stability check
- [x] Analytical Yee dispersion diagnostic and grid-refinement tests
- [x] Gaussian-pulse travel-time benchmark against homogeneous-medium wave speed
- [x] Source-free Yee modified-energy conservation diagnostic with initial-field support
- [x] Analytical Yee numerical group-velocity diagnostic and convergence tests
- [x] Solver plugin manifests and compatibility checks for 1D FDTD, 2D TMz FDTD, and paraxial optics
- [x] Explicit unit conversion and normalization for supported SI units
- [x] Cooperative step/time/memory budgeting and cancellation hooks
- [x] JSON-only allowlisted subprocess worker with timeout and optional POSIX address-space limit (not a hardened sandbox)
- [x] 2D TMz Yee-grid FDTD solver with 2D CFL condition, PEC/Mur-1 boundary options, and source-free initial fields
- [x] Source-free 2D plane-wave translation check against the analytic profile (automated numerical tolerance test)
- [x] Reproducible UCI Airfoil Self-Noise and Concrete Compressive Strength acquisition pipelines with source hashes, citations, licenses and declared units
- [x] Two-domain real-data benchmark executed: UCI Airfoil Self-Noise and UCI Concrete Compressive Strength (10 grouped holdouts each; predictive-only)
- [ ] Multi-dataset calibration and comparison with domain-specific physical baselines

The latest CI result must be checked on the GitHub Actions page before being reported. Software tests do not mean the methods have been calibrated against real experimental datasets. The PySR/PySINDy adapter tests use mocks unless an optional runtime integration test is explicitly run.

### Explicit SI unit conversion

```python
from aurora.units import convert_value, normalize_to_si

length_m = convert_value(12.5, from_unit="cm", to_unit="m")
angle_rad = normalize_to_si(45.0, unit="deg")
velocity_m_s = normalize_to_si(72.0, unit="km/h")  # only registered units are accepted
```

AURORA never guesses units. Only explicitly registered units can be converted; incompatible dimensions and non-finite values are rejected. The supported unit table is intentionally limited and must be extended deliberately. Decibel values are logarithmic and are not treated as linearly scalable SI quantities.

### Simulation resource budgets and cancellation

```python
from aurora.engines.runtime import CancellationToken, ExecutionBudget
from aurora.electromagnetics import FDTD1DConfig, simulate_fdtd_1d

cancel = CancellationToken()
budget = ExecutionBudget(
    max_steps=1000,
    max_runtime_seconds=10,
    max_memory_bytes=64_000_000,
    cancellation_token=cancel,
)
result = simulate_fdtd_1d(config, execution_budget=budget)
print(result.execution_usage)
```

Budgets are cooperative: solvers check them at iteration boundaries. Memory is an estimate of solver-owned arrays, not process-wide resident memory. Time limits cannot interrupt a blocked native call.

### Isolated solver worker

```python
from aurora.engines.worker import run_isolated_solver

worker_result = run_isolated_solver(
    "fdtd1d_summary",
    {
        "cells": 101, "steps": 100, "dx": 1e-3, "dt": 2e-12,
        "source_index": 25, "source_amplitude": 1.0,
        "source_center_time": 30e-12, "source_width": 8e-12,
    },
    timeout_seconds=20,
    memory_limit_bytes=2_000_000_000,
)
print(worker_result.summary)
```

The worker accepts only JSON configuration and fixed allowlisted task names; it does not load arbitrary Python code. It provides process separation, timeout, and optional POSIX address-space limits, but it is **not a hardened security sandbox** and does not isolate network, filesystem, or kernel access.

### Two-dimensional TMz electromagnetics

`FDTD2DTMzConfig` and `simulate_fdtd_2d_tmz` implement a 2D TMz Yee-grid baseline with staggered Ez/Hx/Hy fields, a soft Gaussian Ez source, the 2D Courant condition, and caller-supplied source-free initial fields. The default boundary is PEC; `boundary_condition="mur1"` selects approximate first-order Mur absorbing edges. Mur-1 is frequency/angle dependent, its corners use an averaged edge estimate, and it is not a PML or reflection-free. The solver has an automated source-free plane-wave translation check against an analytic Gaussian profile. The model remains homogeneous and lossless; it does not include material interfaces, conductivity, dispersive materials, TEz mode, PML, or 3D fields. It retains complete field history, so memory grows with time steps and grid area.

### Optional large-dataset analytics

For larger CSV/Parquet research files, install the optional DuckDB + Polars
adapter without adding these packages to AURORA's core dependencies:

```bash
pip install "aurora-research[analytics]"
```

```python
from aurora.datasets.analytics import profile_dataset, convert_dataset_to_parquet

profile = profile_dataset("data/measurements.csv")
artifact = convert_dataset_to_parquet(
    "data/measurements.csv", "data/measurements.parquet"
)
print(profile.row_count, profile.null_counts)
print(artifact.source_sha256, artifact.destination_sha256)
```

DuckDB performs schema/row/null aggregation inside its query engine; Polars
converts files with lazy execution. The original source is retained and hashed.
These utilities do not infer units or establish experimental independence.
See [benchmarking.md](docs/benchmarking.md#optional-duckdb-and-polars-analytics)
for details.

### Real experimental dataset pathway

AURORA now includes reproducible fetchers for two public UCI experimental datasets: Airfoil Self-Noise (NASA wind-tunnel acoustics) and Concrete Compressive Strength (laboratory concrete mixture/strength measurements). Both pipelines record archive and source-file hashes, normalized CSV hashes, declared CC BY 4.0 license, citation, retrieval timestamp, units, and row count. Airfoil evaluation holds out complete recorded wind-tunnel conditions; concrete evaluation holds out identical ingredient recipes. Neither split proves statistical independence; the concrete source has no specimen, batch, or laboratory identifiers.

```bash
python scripts/fetch_airfoil_dataset.py
python scripts/benchmark_airfoil_real_data.py --repeats 5
```

The completed 10-repeat workflow compares a training-mean predictor, standardized ordinary least squares, and AURORA sparse polynomial discovery on identical grouped holdouts in both domains. Airfoil median RMSE/R²: 6.9215 dB/-0.0049 (mean), 4.8984 dB/0.4977 (linear), and 4.3100 dB/0.6184 (sparse polynomial). Concrete median RMSE/R²: 16.2769 MPa/-0.0151 (mean), 10.3519 MPa/0.6047 (linear), and 7.8619 MPa/0.7742 (sparse polynomial). These are predictive comparisons only, not validated physical laws, independent-laboratory generalization, or structural-safety evidence. See [benchmarking.md](docs/benchmarking.md) for methods and limitations, and the [combined benchmark artifact](https://github.com/rn577534-beep/aurora/actions/runs/47745298186/artifacts/16027552520).

## Design principles

1. **Evidence before claims:** distinguish observed data, assumptions, candidate models, and validated results.
2. **Reproducibility:** record method settings, data split, metrics, and software versions.
3. **Independent evaluation:** do not score a model only on the data used to discover it.
4. **Scientific constraints:** add units, symmetries, conservation laws, and boundary conditions only when justified for the domain and system.
5. **Modularity:** scientific solvers are adapters behind a stable interface; no single solver is expected to model every discipline.
6. **Human oversight:** high-impact interpretations and real-world experiments require qualified review.

## Quick start

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -e ".[dev]"
pytest
```

### Discover a simple equation

```python
import numpy as np
from aurora.discovery import SparsePolynomialDiscovery

x = np.linspace(-2, 2, 300).reshape(-1, 1)
y = 3.0 + 2.0 * x[:, 0] - 0.5 * x[:, 0] ** 2

engine = SparsePolynomialDiscovery(degree=2, threshold=1e-8)
result = engine.discover(x, y, feature_names=["x"])
print(result.candidate.equation)
print(result.candidate.metrics)
```

### Split data without mixing future observations into training

```python
from aurora.validation import make_split

split = make_split(
    sample_count=1000,
    strategy="forward",  # rows must already be time-ordered
    validation_fraction=0.15,
    test_fraction=0.15,
)
train_rows = split.train
validation_rows = split.validation
final_test_rows = split.test
```

Use validation data for model/setting selection and keep the test set untouched until final evaluation. For repeated measurements, subjects, devices, sites, or experiments, ordinary row splitting may leak information: create group-aware splits appropriate to the experimental design. The forward splitter only preserves row order; it cannot infer timestamps or prevent leakage from preprocessing.

### Inspect residuals and compare candidates

```python
from aurora.evaluation import residual_diagnostics, compare_candidates

diagnostics = residual_diagnostics(observed, predicted)
ranking = compare_candidates(
    observed,
    [("model_a", prediction_a, 3), ("model_b", prediction_b, 5)],
)
```

Residual checks are descriptive. AICc uses an independent Gaussian-error likelihood approximation and should not be used uncritically for correlated, heteroscedastic, non-Gaussian, or otherwise structured errors. Candidate rankings are not proof of physical validity.

### Evaluate across separate datasets

```python
from aurora.multi_dataset import DatasetEvaluation, evaluate_across_datasets

report = evaluate_across_datasets([
    DatasetEvaluation("lab-a", observed_a, predicted_a, independence_group="study-a"),
    DatasetEvaluation("lab-b", observed_b, predicted_b, independence_group="study-b"),
])
print(report.to_dict())
```

Each dataset is scored separately; the report includes equal-weight macro RMSE, the worst-performing dataset, per-dataset sample counts, and declared independence groups. It does not pool rows. Independence labels are user-supplied metadata, not verified facts.

### Audit transformations and bind experiment manifests

```python
from aurora.ingestion import load_numeric_csv

table = load_numeric_csv(
    "measurements.csv", dataset_id="run-data", title="Measurements",
    source_uri="https://example.org/measurements.csv", license="CC0-1.0",
    retrieved_at="2026-12-07T12:00:00+00:00",
)

# Apply the operation yourself, then pass the resulting columns to AURORA.
derived = table.apply_declared_transformation(
    {"time": table.columns["time"], "value": table.columns["value"] * 1000},
    operation="scale_value", parameters={"column": "value", "factor": 1000},
    code_reference="analysis.scale:v1",
)
manifest = derived.create_experiment_record(
    experiment_id="experiment-001", engine_name="sparse-polynomial",
    engine_version="0.1.0", configuration={"degree": 2}, random_seed=42,
)
```

AURORA fingerprints the derived numeric columns, chains the digest to the original CSV bytes, and embeds both initial/current digests and the full declared audit trail in the experiment configuration hash. The caller still performs the transformation; the audit record does not prove that the operation was executed correctly.

### Conditional coefficient uncertainty

```python
from aurora.evaluation import bootstrap_linear_coefficient_intervals

intervals = bootstrap_linear_coefficient_intervals(
    design_matrix, target, repetitions=1000, confidence=0.95
)
```

These percentile intervals condition on the exact design matrix and row-resampling scheme. They do not include feature-selection uncertainty, model-form uncertainty, systematic measurement error, or dependence between observations. Choose a block/cluster/bootstrap design when the data require it.

## Package layout

```text
src/aurora/
  models.py                 # candidate model and evaluation records
  validation.py             # train/validation/test split strategies
  evaluation.py             # residual checks, candidate ranking, bootstrap intervals
  multi_dataset.py          # separate per-dataset evaluation summaries
  audit.py                  # content-digest transformation audit trail
  registry.py               # plugin registration and lookup
  units.py                  # explicit SI conversion and normalization
  engines/
    base.py                 # common scientific-engine contract
    manifest.py             # solver capability declarations and compatibility catalog
    runtime.py              # cooperative resource budgets and cancellation
    worker.py               # allowlisted JSON subprocess worker
  datasets/
    airfoil.py              # UCI Airfoil parser and grouped holdout utilities
  discovery/
    polynomial.py           # sparse polynomial equation discovery
    pysr.py                 # optional symbolic-regression adapter
    pysindy.py              # optional dynamical-system discovery
  provenance.py             # dataset records and experiment manifests
  evidence.py               # source lineage and declared independence graph
  ingestion.py              # numeric CSV ingestion, transformations, experiment binding
  falsification.py          # pre-registered held-out acceptance checks
  optics/
    paraxial.py             # ABCD ray and Gaussian-beam optics
  electromagnetics/
    fdtd1d.py               # 1D Yee-grid FDTD solver
    fdtd2d.py               # 2D TMz Yee-grid FDTD solver
  constraints/
    dimensions.py           # SI dimensional consistency checks
```

### Inspect solver capabilities before selecting a simulation engine

```python
from aurora.engines import SolverCatalog, SolverRequest, fdtd1d_manifest, paraxial_optics_manifest

catalog = SolverCatalog()
catalog.register(fdtd1d_manifest())
catalog.register(paraxial_optics_manifest())
request = SolverRequest(
    domain="electromagnetics",
    geometry="1D_transverse",
    required_features=("homogeneous_medium", "pec_boundaries"),
    required_inputs=("cells", "steps", "dx", "dt"),
    input_units=(("dx", "m"), ("dt", "s")),
)
for solver_name, report in catalog.compatible_solvers(request):
    print(solver_name, report.compatible, report.errors)
```

Compatibility is based only on declared capabilities and exact unit labels. It prevents obvious scope mismatches, but it does not validate solver accuracy, convert units, or establish physical suitability beyond the manifest.

### Optional PySINDy dynamical-system discovery

PySINDy accepts a uniformly sampled state trajectory. Install the discovery extra, then:

```python
import numpy as np
from aurora.discovery import PySINDyDiscovery

t = np.arange(1000) * 0.01
states = np.exp(-t)  # synthetic API example only
result = PySINDyDiscovery(dt=0.01, degree=2).discover(states)
print(result.candidate.equation)
```

Finite-difference derivative estimates can be noisy; use measured derivatives or a documented smoothing/derivative method when appropriate.

### Numeric CSV ingestion and evidence lineage

`load_numeric_csv` reads selected finite numeric columns, computes SHA-256 over the exact original file bytes, and returns a `NumericTable` with a `DatasetRecord`. It does not infer units, impute missing values, or certify the declared source/license. The `EvidenceGraph` records derived-from relationships and declared independence groups so multiple reports derived from one underlying source are not automatically counted as independent. Its independence report is only as reliable as the supplied lineage metadata.

### Pre-registered falsification checks

`FalsificationProtocol` freezes RMSE and optional R² acceptance thresholds before evaluation. `evaluate_falsification` reports `contradicted_by_this_test` when a threshold fails and `not_falsified_by_this_test` when it passes. Passing is not proof; the caller must ensure the evaluation dataset is genuinely independent and representative.

### First optics engine: paraxial Gaussian beams

`ParaxialOpticsEngine` composes ideal free-space and thin-lens ABCD matrices and transforms Gaussian-beam q parameters. All lengths and wavelengths are in metres. It is a real, tested first-order optics model under explicit scalar paraxial assumptions—not a full Maxwell/FDTD solver. It omits apertures, aberrations, polarization, dispersion, and non-paraxial effects.

### One-dimensional FDTD electromagnetics

`simulate_fdtd_1d` implements a 1D Yee staggered-grid update for transverse fields in a homogeneous, lossless medium with perfect-electric-conductor end walls and a soft Gaussian pulse source. The configuration rejects Courant numbers above 1. Electric and magnetic arrays are staggered in both space and time. This is a narrow 1D numerical solver, not a general 2D/3D Maxwell engine; absorbing boundaries, material interfaces, conductivity, and dispersive media are not implemented. `fdtd1d_numerical_phase_velocity` and `fdtd1d_numerical_group_velocity` evaluate the Yee scheme's analytical phase- and group-dispersion relations and are tested for the expected convergence toward the physical wave speed as the grid is refined. This validates the dispersion formula, pulse travel time in a homogeneous medium, the resolution trend, and the source-free discrete Yee energy invariant; it is not an independent experimental validation of the full solver.

### Dataset and experiment provenance

`DatasetRecord` requires a source URI, declared license, retrieval timestamp, and SHA-256 digest. `ExperimentRecord` stores engine/version, dataset identifiers, run configuration, and a stable configuration hash. These records improve traceability but do not independently verify a source's authenticity or license.

### Optional PySR symbolic search

Install the optional discovery dependencies with `pip install -e ".[discovery]"`. Then use `from aurora.discovery import PySRDiscovery` and call its `discover(x, y, feature_names=...)` method. PySR may initialize a Julia runtime on first use. See the [PySR documentation](https://astroautomata.com/PySR/) for runtime requirements.

### Run the controlled benchmark

`python scripts/benchmark_discovery.py --samples 2000 --repeats 5`

This benchmark uses generated mathematical fixtures only; it is not evidence from real experiments. See [benchmarking.md](docs/benchmarking.md).

## Scientific limitations

- The baseline assumes numeric, finite, tabular observations.
- It searches polynomial terms up to a user-selected degree.
- It is sensitive to scaling, noise, sample coverage, and feature selection.
- A good held-out fit does not prove a model is physically correct or novel.
- The current implementation does not infer units from raw data, causal direction, hidden variables, or governing PDEs.
- Dimensional checks support a limited set of symbolic expression types and require the researcher to supply correct variable dimensions.
- Bootstrap intervals depend on the resampling scheme and are conditional on a fixed feature/model specification.
- Multi-dataset independence groups and transformation declarations are only as trustworthy as their supplied metadata.
- Do not use outputs as a substitute for domain-expert review or experimental validation.

## Real-data and simulation scripts\n\n- `scripts/fetch_airfoil_dataset.py` downloads and validates the official UCI archive.\n- `scripts/benchmark_airfoil_real_data.py` runs repeated grouped holdouts on that dataset.\n- `scripts/benchmark_discovery.py` remains a separate synthetic benchmark.\n\n## Roadmap

1. Model provenance, dataset schemas, and benchmark fixtures.
2. Expand dimensional and domain-specific constraint checking.
3. SINDy and PySR adapters behind the same discovery interface.
4. Independent validation, uncertainty and falsification workflows.
5. Multiphysics orchestration and solver plugins.
6. Research-agent orchestration with approval gates.

## License

MIT. Third-party solver adapters will retain their upstream licenses and attribution requirements.


### Verify a dataset's provenance manifest

The real-data fetchers create a normalized CSV and a JSON provenance manifest.
Verify that the local file still matches the declared digest, row count, column
order, and unit metadata:

```bash
python scripts/verify_dataset_manifest.py \
  artifacts/real-data/airfoil-self-noise/airfoil_self_noise.provenance.json \
  artifacts/real-data/airfoil-self-noise/airfoil_self_noise.csv
```

The command exits non-zero if the local CSV and manifest disagree. It checks
internal consistency, not source authenticity or scientific validity.


### Index verified datasets locally

AURORA can maintain a persistent SQLite catalog of CSV datasets whose JSON
provenance manifests pass the integrity checks:

```python
from aurora.datasets.catalog import DatasetCatalog

with DatasetCatalog("artifacts/scientific-data/catalog.sqlite") as catalog:
    record, integrity = catalog.register("dataset.provenance.json", "dataset.csv")
    print(integrity.verified)
    print(catalog.search("frequency"))
    print(catalog.get(record.dataset_id, verify=True))
```

The index stores metadata and paths, not copies of the source data. Metadata
search is fast and does not reread CSV files; get() verifies the current file
before use by default.


### Build a catalog from the real-data pipeline

After fetching the UCI datasets, index every valid CSV/manifest pair under
the real-data directory:

```bash
python scripts/catalog_real_datasets.py \
  --root artifacts/real-data \
  --database artifacts/scientific-data/catalog.sqlite
```

The command emits a JSON summary of successful registrations and failures.
The real-data GitHub Actions workflow now runs this automatically and uploads
the SQLite catalog with the original data, provenance manifests, and benchmark
reports.


### Semantic dataset schemas and conservative cross-dataset checks

New real-data manifests record the physical phenomenon, per-column roles
(`feature` or `target`), canonical quantity names, experimental unit, and
measurement method. Older manifests remain valid for provenance checks, but
cannot pass semantic compatibility checks until these fields are supplied.

Use `aurora.datasets.compatibility.compare_dataset_compatibility(source, target)`
to check whether a frozen model's input and target quantities align across two
datasets. It requires the same declared phenomenon and target quantity, the
same feature-quantity set, and known-convertible units. Unknown units are
rejected rather than guessed. This is a schema gate only; it does not prove
independent experiments or external validity. Airfoil and Concrete are
intentionally rejected as a cross-dataset pair because they measure different
phenomena and targets.
