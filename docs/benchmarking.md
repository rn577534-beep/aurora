# Benchmarking the discovery baseline

## Synthetic software benchmark

Run:

```bash
pip install -e ".[dev]"
python scripts/benchmark_discovery.py --samples 2000 --repeats 5
```

This harness generates controlled mathematical observations. They are software
fixtures, not real measurements or evidence for a physical law.

## Real experimental data: UCI Airfoil Self-Noise

AURORA provides a reproducible fetcher for the UCI Airfoil Self-Noise dataset:
1,503 NASA wind-tunnel acoustic measurements, five inputs and one sound-pressure
level target. The dataset is distributed under CC BY 4.0. Cite Brooks, Pope,
and Marcolini (1989), DOI [10.24432/C5VW2C](https://doi.org/10.24432/C5VW2C).

```bash
python scripts/fetch_airfoil_dataset.py
python scripts/benchmark_airfoil_real_data.py --repeats 10
```

The split holds out complete recorded conditions (angle, chord, flow speed,
displacement thickness), keeping each frequency sweep together. Grouping does
not prove statistical independence.

### Fair baseline comparison

Each repeat uses exactly the same training and held-out rows for three models:

1. **Training-mean baseline:** predicts the mean target value from training rows.
2. **Linear least squares:** ordinary least squares with inputs standardized
   using training statistics only, plus an intercept.
3. **AURORA sparse polynomial:** degree 2, threshold 1e-7.

The report gives median/minimum/maximum held-out RMSE and median R² for each
model. The linear model is a generic statistical reference, not a specialist
aeroacoustic equation. No hyperparameter tuning is performed on held-out groups.

### First real-data run (2026-12-07)

The initial AURORA-only run completed 10 grouped holdouts on the official UCI
archive: median RMSE **4.3100 dB**, median R² **0.6184**. It is archived in
[GitHub Actions run 47743214400](https://github.com/rn577534-beep/aurora/actions/runs/47743214400).
That historical run predates the three-model comparison and must not be treated
as the result of the new comparison.

The updated workflow will publish a new artifact containing the raw normalized
CSV, provenance manifest, per-repeat metrics, and three-model summary.


### Three-model comparison executed (2026-12-07)

GitHub Actions [run 47743768017](https://github.com/rn577534-beep/aurora/actions/runs/47743768017)
completed successfully. On the same ten repeated grouped splits, observed median
scores were:

| Model | Median held-out RMSE | Median held-out R² |
|---|---:|---:|
| Training-mean baseline | 6.9215 dB | -0.0049 |
| Standardized linear least squares | 4.8984 dB | 0.4977 |
| AURORA sparse polynomial | 4.3100 dB | 0.6184 |

In this run, the sparse polynomial had about 12.0% lower median RMSE than the
generic linear baseline. This is evidence of better prediction under this
particular dataset and split protocol only. It does not establish that the
selected polynomial terms are physical mechanisms, nor that the model will
generalize to another facility or measurement campaign. The linear baseline is
not a domain-expert physical model.

The workflow ran 124 automated tests and Ruff successfully, fetched and
validated the official UCI data, executed all 10 comparisons, and uploaded the
[three-model benchmark artifact](https://github.com/rn577534-beep/aurora/actions/runs/47743768017/artifacts/16026519913)
(CSV, provenance manifest, and JSON report; 30-day retention).



## Second real experimental dataset: UCI Concrete Compressive Strength

AURORA now acquires the official UCI Concrete Compressive Strength workbook
(dataset 165), containing 1,030 observations, eight quantitative inputs and
compressive-strength target in MPa. The input units are kg/m³ for seven mixture
ingredients and days for age. UCI declares CC BY 4.0 and cites Yeh (1998),
DOI [10.24432/C5PK67](https://doi.org/10.24432/C5PK67). See the
[official UCI dataset record](https://archive.ics.uci.edu/dataset/165/concrete-compressive-strength).

Install the optional XLS reader and run:

```bash
pip install -e ".[datasets]"
python scripts/fetch_concrete_dataset.py
python scripts/benchmark_concrete_real_data.py --repeats 10
```

The fetcher records archive, workbook and normalized-CSV SHA-256 hashes,
retrieval timestamp, citation, declared license, columns and units. The split
holds out complete identical ingredient recipes, so multiple ages for an
identical recipe stay together. The source does not provide specimen, batch or
laboratory IDs; recipe grouping cannot establish independent specimens or
independent laboratories.

### Two-domain benchmark executed (2026-12-07)

GitHub Actions [run 47745298186](https://github.com/rn577534-beep/aurora/actions/runs/47745298186)
successfully downloaded, validated and evaluated both datasets. Ten repeated
grouped holdouts compared the training-mean predictor, standardized ordinary
least squares, and AURORA degree-2 sparse polynomial discovery.

| Dataset / model | Median held-out RMSE | Median held-out R² |
|---|---:|---:|
| Airfoil — training mean | 6.9215 dB | -0.0049 |
| Airfoil — linear least squares | 4.8984 dB | 0.4977 |
| Airfoil — AURORA sparse polynomial | 4.3100 dB | 0.6184 |
| Concrete — training mean | 16.2769 MPa | -0.0151 |
| Concrete — linear least squares | 10.3519 MPa | 0.6047 |
| Concrete — AURORA sparse polynomial | 7.8619 MPa | 0.7742 |

For this concrete dataset and split protocol, AURORA's median RMSE was about
24.1% lower than the generic linear baseline. This is a predictive comparison,
not proof that the selected polynomial terms are concrete constitutive laws.
No domain-expert concrete constitutive baseline is included, and this dataset
must not be used to certify mixture suitability or structural safety.

The combined artifact includes both normalized CSV files, provenance
manifests, per-repeat scores and JSON reports:
[download benchmark artifact](https://github.com/rn577534-beep/aurora/actions/runs/47745298186/artifacts/16027552520).
The workflow ran 130 automated tests and Ruff successfully before the real-data
runs.

## 2D TMz solver verification

The 2D solver supports an optional first-order Mur absorbing boundary
(`boundary_condition="mur1"`) in addition to its default PEC boundary. The
Mur-1 update is approximate and frequency/angle dependent; corner values use
an averaged edge estimate. It is not a PML and should not be described as
reflection-free.

The solver also accepts caller-supplied initial (E_z), (H_x), and (H_y)
fields, with shape/finite-value checks. This enables source-free verification
problems. The test suite includes a uniform-in-(y), right-going Gaussian plane
pulse initialized with its staggered magnetic field and compares the computed
electric field against the analytically translated Gaussian profile. This is
a numerical consistency test for a special homogeneous-medium case, not a
complete validation across angles, frequencies, materials, or boundaries.

Further work remains: quantify reflection versus frequency and incidence
angle, compare grid refinements, and validate against independent reference
solutions before using the solver for quantitative engineering predictions.

**Scientific limits:** prediction accuracy on one dataset is not a validated
aeroacoustic law, causal explanation, proof of group independence, or evidence
of cross-facility generalization. The dB target remains logarithmic and is not
treated as a linear SI quantity. Independent datasets and domain-expert
baselines are still needed.


## Paired split-wise comparison (new)

The Airfoil and Concrete benchmark reports now include
`paired_comparison_vs_linear`. For each repeat, the AURORA sparse-polynomial
RMSE is compared with the linear-baseline RMSE on the exact same held-out rows.
The report records the median and range of absolute/relative RMSE reduction and
counts how many generated splits favor each model or tie.

This is a descriptive stability summary, not a confidence interval or
significance test. The repeated seeded holdouts overlap in their source data,
so they must not be treated as independent experimental replications. The
comparison does not correct for dataset shift, missing laboratory/specimen
metadata, or model-selection uncertainty.


### 2D TMz energy and grid-refinement diagnostics

The 2D result now exposes `yee_modified_energy`, the cross-time energy
quantity associated with the leapfrog Yee update. For a source-free run with
PEC boundaries this is the relevant conservation diagnostic; the ordinary
same-time `discrete_energy` is retained as a separate descriptive quantity.
The modified quantity is not expected to be conserved when a soft source injects
energy or when Mur boundaries allow energy to leave the domain.

Automated checks now test source-free PEC conservation and verify that the
error of a translated Gaussian plane wave decreases across three successively
refined grids. These are numerical consistency and convergence checks for a
homogeneous, lossless, normally propagating special case. They do not establish
accuracy for oblique incidence, material interfaces, dispersive media, or
arbitrary electromagnetic fields.

Mur-1 reflection is still not characterized across a frequency/angle sweep.
The current boundary implementation remains approximate; no reflection-free
or PML-equivalent claim is made.

### Normal-incidence Mur-1 boundary regression

A source-free, transversely tapered Gaussian pulse is initialized with its staggered magnetic
field and propagated toward the right boundary. A fixed interior probe records
the incident and returned pulse in separate time windows. The regression
compares the returned-to-incident peak-amplitude ratio for Mur-1 and PEC under
the same grid and initial condition. This checks that Mur-1 reduces reflection
relative to a deliberately reflecting PEC wall in this one normally incident,
homogeneous case. It is not an absolute reflection-coefficient calibration,
frequency sweep, oblique-incidence test, or PML validation; the finite pulse
bandwidth and time-window measurement also limit interpretation.

## Solver runtime and memory scaling

Run the reproducible FDTD performance harness with:

```bash
python scripts/benchmark_solver_performance.py --repeats 3
```

The harness measures median/minimum/maximum wall time for three 1D and three
2D TMz grid/step sizes. It reports cell-updates per second and analytically
estimated solver-owned NumPy history-array bytes. It deliberately does not
label that estimate as process RSS: Python, NumPy allocator overhead, temporary
arrays, and operating-system memory are not included. Results are specific to
the runner CPU, Python and NumPy versions and should only be compared on a
controlled machine/environment. 1D and 2D cell-updates/s are workload
normalizers, not equivalent floating-point operation counts.

A GitHub Actions workflow runs the harness and archives its JSON report as
`fdtd-performance-report`. This measures implementation throughput and
memory scaling; it does not measure physical accuracy or validate Maxwell's
equations against laboratory measurements.


## Integrated scientific candidate review

`aurora.scientific_review.review_candidate_predictions` combines
held-out RMSE/MAE/R², improvement over a caller-supplied baseline, normalized
error, residual diagnostics, and optional design-matrix rank/conditioning into
one structured report. Example:

```python
from aurora.scientific_review import review_candidate_predictions

report = review_candidate_predictions(
    observed=y_test,
    predicted=candidate_predictions,
    baseline_predicted=training_mean_predictions,
    parameter_count=number_of_fitted_parameters,
    design_matrix=test_design_matrix,
)
print(report.to_dict())
```

The baseline predictions must be produced without using held-out target values.
For unordered observations, lag-1 residual correlation is not interpreted as
temporal structure. Rank deficiency and severe conditioning are flagged because
they undermine coefficient identifiability or stability. The assessment labels
are deliberately limited to performance on the supplied holdout. Every report
warns that a predictive result does not prove causality, a mechanism, a physical
law, or generalization to other experiments. This is a reusable analytical
review layer, not an autonomous scientist and not a substitute for domain
expertise, dimensional constraints, independent replication, or falsification.


## Comparing competing scientific hypotheses

AURORA provides an AICc comparison for at least two candidate prediction sets
on the exact same observed rows. The report includes RMSE, small-sample
corrected Akaike information criterion (AICc), delta-AICc, and relative Akaike
weights. It also preserves caller-supplied dimensional consistency,
falsification status, and independent replication counts as separate evidence
axes.

```python
from aurora.hypotheses import HypothesisCandidate, compare_hypotheses

comparison = compare_hypotheses(
    observed=y_test,
    candidates=[
        HypothesisCandidate("model_A", prediction_a, parameter_count=3),
        HypothesisCandidate(
            "model_B", prediction_b, parameter_count=5,
            dimensionally_consistent=True,
            independent_replications=2,
        ),
    ],
)
print(comparison.to_dict())
```

AICc is a relative model-selection criterion under the supplied likelihood
assumptions; candidates must use identical observations and a comparable
error model. Akaike weights are not probabilities that a model is true.
Falsification and dimensional status are not inferred from prediction arrays:
they must come from separate tests and are shown explicitly. The comparison
does not establish causality, mechanism, physical law, or external validity.

## Expression-tree discovery on independent public datasets

The real-data workflow now includes AURORA's sparse multi-term expression-tree
search on both Airfoil Self-Noise and Concrete Compressive Strength. Each repeat
uses a three-way group-disjoint split: training groups fit coefficients,
validation groups select basis size, and untouched test groups provide the
reported final score. The train-mean, standardized linear, and sparse
polynomial baselines use the same training and test rows. The expression-tree
path standardizes inputs using training statistics only and reports equations
in those normalized coordinates; these are predictive representations, not
dimensionally validated physical laws.

For Airfoil, complete recorded condition groups are held together. For
Concrete, identical ingredient recipes remain in one partition. The Concrete
source still lacks specimen, laboratory and batch identifiers, so the split
cannot establish experimental independence. Results will be published only
after the real-data GitHub Actions workflow completes; no expression-tree
performance numbers are claimed before that run.


## Optional DuckDB and Polars analytics

The optional `analytics` extra adds DuckDB and Polars without increasing the
core NumPy/SymPy installation footprint:

```bash
pip install "aurora-research[analytics]"
```

`aurora.datasets.analytics.profile_dataset(path)` uses DuckDB to inspect CSV
or Parquet schema, row count, and per-column null counts inside the query
engine. It streams a SHA-256 digest of the exact source file and returns only
the schema and aggregate results to Python; it does not load the full table
into a Python DataFrame.

`convert_dataset_to_parquet(source, destination)` uses Polars lazy scanning
and Parquet sinking to create a columnar analysis copy. It refuses to overwrite
an existing destination and records both source and output hashes. CSV parsing
can normalize formatting and inferred types, so the Parquet copy is an
analysis artifact, not a byte-preserving replacement for the original source.

Example:

```python
from aurora.datasets.analytics import profile_dataset, convert_dataset_to_parquet

profile = profile_dataset("data/airfoil.csv")
artifact = convert_dataset_to_parquet(
    "data/airfoil.csv",
    "data/airfoil.parquet",
)
print(profile.row_count, profile.columns, profile.null_counts)
print(artifact.source_sha256, artifact.destination_sha256)
```

The analytics adapter does not assign units, establish source independence,
or validate scientific meaning. Keep original source files and their existing
dataset manifests; use hashes to connect derived artifacts to exact inputs.
The optional CI job installs both packages and exercises CSV profiling,
lazy conversion, Parquet profiling, and no-overwrite behavior.


## Dataset provenance manifest verification

The Airfoil and Concrete fetchers write normalized CSV files beside JSON
provenance manifests. AURORA now verifies the manifest's declared CSV SHA-256,
row count, exact column order, and unit-metadata alignment without modifying
either file:

```bash
python scripts/verify_dataset_manifest.py \
  artifacts/real-data/airfoil-self-noise/airfoil_self_noise.provenance.json \
  artifacts/real-data/airfoil-self-noise/airfoil_self_noise.csv
```

The command exits with status 0 only when every check passes and prints a
machine-readable JSON report. It rejects malformed manifests (including
invalid hashes, timestamps, column metadata, and non-HTTP source URLs) and
reports content mismatches rather than silently repairing them. The check
establishes consistency between the local CSV and its manifest; it does not
authenticate UCI, independently validate a license, or prove measurement
quality, experimental independence, or scientific validity. The archive and
extracted-workbook hashes remain provenance fields: this verifier does not
redownload the upstream archive to authenticate them.


## Local scientific dataset catalog

Verified CSV datasets can now be indexed in a small persistent SQLite catalog.
The catalog stores metadata and file paths rather than copying or modifying
research data. Registration first runs the provenance verifier:

```python
from aurora.datasets.catalog import DatasetCatalog

with DatasetCatalog("artifacts/scientific-data/catalog.sqlite") as catalog:
    record, integrity = catalog.register(
        "artifacts/real-data/airfoil-self-noise/airfoil_self_noise.provenance.json",
        "artifacts/real-data/airfoil-self-noise/airfoil_self_noise.csv",
    )
    print(integrity.verified, record.columns)
    for item in catalog.search("frequency", license="CC BY 4.0"):
        print(item.dataset_id, item.title, item.row_count)
    selected = catalog.get(record.dataset_id, verify=True)
```

Search is metadata-only and does not reread large data files. Before using a
record in an experiment, get it with verification enabled (the default); this
rechecks the manifest and current CSV digest against the indexed digest.
Repeated registration of the same dataset ID updates its catalog metadata.
The catalog is a local index, not a remote crawler, automatic downloader,
license validator, or scientific-quality assessor.


## Automated real-data catalog build

The multi-domain real-data workflow now fetches and benchmarks the official
Airfoil Self-Noise and Concrete Compressive Strength datasets, then recursively
discovers every provenance manifest under artifacts/real-data and registers
each verified CSV in one persistent SQLite catalog:

```bash
python scripts/catalog_real_datasets.py \
  --root artifacts/real-data \
  --database artifacts/scientific-data/catalog.sqlite
```

The command prints a JSON summary listing registered dataset IDs and every
failed manifest. It exits non-zero if any manifest fails or if no dataset is
registered. The GitHub Actions workflow runs this step after both benchmark
scripts and uploads the catalog together with the original dataset files,
manifests, and benchmark reports. The SQLite index is a derived artifact;
original CSVs and provenance manifests remain the auditable source records.


## Semantic dataset schemas and conservative cross-dataset compatibility

New dataset manifests may declare four optional semantic fields:

- `phenomenon`: a controlled name for the physical phenomenon being measured.
- `column_roles`: one role per CSV column (`feature`, `target`, `time`,
  `group`, `identifier`, `metadata`, or `unknown`).
- `column_quantities`: one canonical quantity name per CSV column.
- `experimental_unit` and `measurement_method`: short descriptions of the
  observational unit and measurement process.

Older manifests remain valid, but cannot participate in semantic compatibility
checks until these fields are supplied. The Airfoil and Concrete fetchers now
write the semantic fields explicitly.

`aurora.datasets.compatibility.compare_dataset_compatibility(source, target)`
checks that two manifests describe the same declared phenomenon, one matching
target quantity, the same feature-quantity set, and known-convertible units.
It rejects unknown units, same-dataset comparisons, and cross-phenomenon
transfers. Unit families currently supported include length, time, frequency,
velocity, pressure, density, angle, and identical dB units. It returns reasons
rather than guessing how to align columns.

This is a schema gate, not a complete transfer-learning benchmark. A positive
result does not prove identical experimental conditions, independent samples,
matching measurement protocols, causal equivalence, or external validity.
Before a frozen-model cross-dataset score is meaningful, row/group overlap and
experimental provenance must also be checked. The existing Airfoil and Concrete
datasets intentionally fail this gate: they measure different phenomena and
different target quantities, so they must not be presented as a cross-dataset
generalization experiment.


## Frozen-model cross-dataset compatibility gate

Before evaluating a frozen equation on a second dataset, compare the two
provenance manifests:

```python
from aurora.datasets.compatibility import compare_dataset_compatibility

gate = compare_dataset_compatibility(
    "artifacts/source.provenance.json",
    "artifacts/target.provenance.json",
)
if not gate.compatible:
    raise ValueError("; ".join(gate.reasons))

# Convert target measurements into the units used by the source-trained model.
target_time_in_source_units = gate.convert_target_values_to_source_units(
    "time", target_time_values
)
```

The gate requires exact declared phenomenon and quantity-name matches, known
convertible units, a different dataset ID, and different declared CSV SHA-256
hashes. It reports target-to-source unit multipliers so a future evaluator can
apply conversions before passing target features to a frozen model. Unknown
units are rejected rather than guessed.

This is a **schema and byte-identity gate**, not a completed cross-dataset
experiment. Different hashes do not prove independent collection: copied rows,
overlapping subjects, shared laboratories, or common upstream sources can still
exist. A real frozen-model benchmark still needs compatible independent
measurements, group/provenance overlap checks, a model adapter, and evaluation
without target refitting. The current Airfoil and Concrete datasets remain
incompatible and must not be compared as one physical task.


## Frozen cross-dataset evaluation (linear baseline)

AURORA now has an executable first end-to-end evaluator that fits a small,
interpretable linear baseline on a source dataset and evaluates the frozen
coefficients on a compatible target dataset. It verifies both manifests and
CSV hashes, applies the compatibility gate, aligns feature columns by semantic
quantity, converts target features **and target labels** into source units,
and never fits or tunes on target observations.

Run it with:

```bash
python scripts/run_frozen_cross_dataset.py \\
  --source-manifest artifacts/source.provenance.json \\
  --source-csv artifacts/source.csv \\
  --target-manifest artifacts/target.provenance.json \\
  --target-csv artifacts/target.csv \\
  --output artifacts/frozen-cross-dataset-report.json
```

The JSON report records source/target IDs and hashes, frozen coefficients,
row counts, RMSE, MAE, R² (when defined), and residual statistics. This is a
baseline evaluator, not yet an adapter for AURORA's evolved symbolic equation
objects. The repository's current Airfoil and Concrete datasets are not
compatible, so this command must not be run across them as if they measured
the same physical task. A successful synthetic regression test validates
software behavior only; a real scientific generalization result requires
independently collected, semantically compatible measurements.


## Frozen symbolic-equation cross-dataset evaluation

The linear baseline is now complemented by
`aurora.datasets.symbolic_cross_dataset`. It accepts an immutable
`FrozenSymbolicEquation` containing allowlisted AURORA expression trees,
coefficients, the exact semantic state-quantity order, and one target quantity.
It verifies both dataset manifests, applies the same conservative compatibility
gate, converts target features and labels into source units, and evaluates the
identical frozen equation on both datasets. It never fits on either dataset;
the equation is expected to have been discovered and frozen in an earlier
training workflow.

Example:

```python
from aurora.discovery.expression_tree import Expression
from aurora.datasets.symbolic_cross_dataset import (
    FrozenSymbolicEquation,
    run_frozen_symbolic_cross_dataset_evaluation,
)

equation = FrozenSymbolicEquation(
    model_id="discovery-run-001-equation-0",
    state_quantities=("time",),
    target_quantity="position",
    features=(Expression("variable", index=0),),
    coefficients=(2.0,),
)
report = run_frozen_symbolic_cross_dataset_evaluation(
    equation,
    "artifacts/source.provenance.json",
    "artifacts/source.csv",
    "artifacts/target.provenance.json",
    "artifacts/target.csv",
)
print(report.to_dict())
```

Use `freeze_discovered_equation(report, output_index=...,
state_quantities=(...), target_quantity=..., model_id=...)` to freeze one
output equation directly from an `AutonomousTreeDiscoveryReport`. Callers must
explicitly map the report's state names to manifest quantity names and select
one output equation; units are checked through the dataset manifests.
AST evaluation uses only AURORA's allowlisted expression evaluator—never
`eval` or generated Python. A passing software test is not evidence of
scientific generalization. Distinct file hashes still do not establish
independent sampling or eliminate row/group overlap.


## Dataset independence and sample-overlap audit

Before interpreting a cross-dataset score as an independent holdout, run
`audit_dataset_independence(source_manifest, source_csv, target_manifest, target_csv)`
from `aurora.datasets.independence`. It first verifies both CSV/manifest pairs
and requires semantic compatibility. It then checks:

- shared declared upstream source IDs, source URLs and archive/workbook hashes;
- shared collection, study and batch identifiers;
- shared laboratory identifiers (reported as a risk, not automatically proof
  that the observations are duplicated);
- intersections of columns marked `group` or `identifier`;
- exact normalized fingerprints of shared semantic feature/target rows,
  including conversion to canonical units before comparing values.

Manifests can declare `upstream_source_ids` (a unique string list) and the
scalar provenance fields `collection_id`, `study_id`, `laboratory_id`,
and `batch_id`. Columns containing subject, specimen, site, batch, or record
keys should be explicitly marked with the appropriate `group` or
`identifier` role and a stable `column_quantities` name. Do not put private
personal identifiers in public manifests; use stable pseudonymous IDs.

The report distinguishes observed overlap/dependency from missing evidence.
A shared study, collection, batch, upstream source, matching group/record key,
or matching normalized row is a reason to reject an independent-holdout claim.
A shared laboratory is a warning because it can imply common protocols or
sampling, but is not by itself proof of duplicated observations.

**Critical limitation:** even when no overlap is detected,
`safe_for_independent_holdout` remains false. Missing or incomplete metadata,
unrecorded sample lineage, hidden duplicated measurements, and common
measurement pipelines cannot be ruled out by a CSV comparison. The audit is
a conservative leakage detector, not a proof of independence. A human review
of source documentation and experimental design is still required.


Run the audit from the command line and save its JSON report:

```bash
python scripts/audit_dataset_independence.py \
  --source-manifest artifacts/source.provenance.json \
  --source-csv artifacts/source.csv \
  --target-manifest artifacts/target.provenance.json \
  --target-csv artifacts/target.csv \
  --output artifacts/dataset-independence-report.json
```

Exit code 2 indicates observed overlap/dependency, 1 indicates incomplete or
ambiguous provenance, and 0 means no overlap was detected among the declared
fields checked. Exit code 0 does **not** certify independent sampling;
the report always keeps safe_for_independent_holdout false pending independent
experimental-design review.


### Independence audit is enforced by frozen evaluators

Both frozen cross-dataset evaluators now run the independence auditor before
fitting/scoring. If it finds shared upstream provenance, matching collection,
study or batch identifiers, shared group/record IDs, or normalized row overlap,
the evaluation is rejected. If the audit finds no direct conflict but provenance
is incomplete (for example, missing group IDs or shared-laboratory ambiguity),
the evaluator may produce a score but embeds the full warning report and sets
independent_holdout_verified to false. A score under that condition is only a
cross-file transfer diagnostic, not evidence from a verified independent
holdout. The system never upgrades a clean metadata scan into a proof of
independent sampling.



## Dataset provenance lineage graph

A verified local dataset directory can be converted into a machine-readable
lineage graph with:

```bash
python scripts/build_dataset_lineage_graph.py \
  --root artifacts/real-data \
  --output artifacts/real-data-lineage.json
```

The graph includes only manifest-declared relationships. It creates dataset
nodes and connects them to declared upstream source IDs, shared collection,
study, laboratory and batch identifiers, upstream archive/workbook/extracted
artifact hashes, and declared source-archive URLs. If an upstream source ID
matches another verified dataset ID in the scanned directory, the graph
resolves it to a directed parent-dataset to derived-dataset edge.

Every manifest/CSV pair is integrity-verified before it enters the graph.
Invalid pairs are excluded and listed in failed_manifests; the scan continues
so one broken entry does not hide the remaining verified datasets. Output is
deterministically sorted for stable diffs and reproducible review.

**Interpretation limit:** edges mean that the manifest declares a relationship.
They do not authenticate the publisher, prove that the metadata is truthful,
or establish that samples are independent. Missing lineage declarations
remain invisible. Use this graph alongside the row/group overlap auditor and
human review of original source documentation. The graph does not currently
infer hidden parentage from similar values or claim scientific causality.



## Provenance-aware train/validation/test splitting

AURORA now provides two leakage-resistant split operations in
aurora.datasets.splitting.

For one CSV, split_rows_by_provenance verifies the manifest and keeps rows
that share any value in a column marked group or identifier in the same
partition. Overlapping keys are joined transitively, so a unique record ID
does not separate rows that belong to the same subject group. It refuses to split if no such columns are declared, if
any group key is missing, or if fewer than three distinct groups are available.
The split is deterministic for a fixed seed and returns zero-based data-row
indices (the CSV header is not counted).

~~~bash
python scripts/split_dataset_by_provenance.py \
  --manifest artifacts/cohort.provenance.json \
  --csv artifacts/cohort.csv \
  --output artifacts/cohort-split.json \
  --seed 42 \
  --train-fraction 0.70 \
  --validation-fraction 0.15 \
  --test-fraction 0.15
~~~

For a collection of CSV/manifest pairs,
split_datasets_by_lineage(manifest_paths, ...) first verifies every pair,
then connects datasets sharing declared upstream source IDs, collection,
study, laboratory, batch, archive/workbook/extracted-data hashes, or source
archive URL. It also reads columns marked group and links files that share a
value under the same semantic column quantity (for example, a subject or
specimen key). Identifier columns are used within a CSV, but are not compared
across files because record IDs are often only locally unique. Each connected component is assigned wholly to
train, validation, or test. This prevents derived copies, shared subjects, and
datasets from the same declared experiment from leaking across partitions.

The row-level and dataset-level operations solve different problems:
row-level splitting requires stable experimental-unit identifiers inside the
CSV; dataset-level splitting groups entire dataset files by manifest lineage.
A manifest-level study ID cannot identify which individual rows belong to
which study when multiple studies are mixed in one CSV.

The splitter deliberately does not fall back to random row splitting when
provenance keys are absent. If fewer than three independent groups/components
exist, it refuses the three-way split rather than manufacturing an invalid
partition. Shared-laboratory grouping is conservative and may make a useful
split impossible; callers should review whether the lab identifier truly
defines the intended generalization boundary.

Limitations: only declared metadata can be enforced. Hidden duplicate
subjects, undocumented specimen reuse, inaccurate source IDs, and missing
lineage remain undetectable. A group-disjoint split is a leakage-control
measure, not proof of independent experiments, representative sampling, or
external validity. Both split reports retain SHA-256 hashes for the exact source
CSVs and manifests. Keep the split report, seed, and source documentation with
each benchmark for reproducibility.


Run the dataset-collection split directly against a directory of verified
manifest/CSV pairs:

~~~bash
python scripts/split_datasets_by_lineage.py \
  --root artifacts/real-data \
  --output artifacts/real-data-split.json \
  --seed 42
~~~

The collection splitter also compares row-level group/identifier values across
files using their semantic quantity names. If two CSV files contain the same
subject or specimen group value, their datasets are joined into one indivisible
lineage component even when their study IDs differ. Within a single CSV,
sharing any declared group/identifier value joins the corresponding rows
transitively; a unique record ID therefore does not break apart rows belonging
to the same subject group.



## End-to-end provenance-aware baseline experiment

aurora.datasets.experiment.run_provenance_linear_experiment connects the
verified manifest, group-disjoint row splitter, train-only fitting,
validation-only regularization selection, and one final frozen test evaluation.

The current experiment is deliberately a transparent linear/ridge baseline,
not a replacement for AURORA's autonomous symbolic equation discovery. It
requires one declared numeric target, one or more numeric feature columns,
and group/identifier columns. The row splitter refuses to proceed when
experimental-unit metadata is absent or incomplete.

Run the complete pipeline:

~~~bash
python scripts/run_provenance_experiment.py \
  --manifest artifacts/cohort.provenance.json \
  --csv artifacts/cohort.csv \
  --experiment-id cohort-linear-baseline-v1 \
  --output artifacts/cohort-experiment-report.json \
  --model-output artifacts/cohort-linear-model.json \
  --seed 42 \
  --alpha-grid 0 0.001 0.01 0.1 1 10
~~~

The pipeline performs these stages in order:

1. Verify the exact CSV bytes, manifest schema, header and row count.
2. Build a deterministic group-disjoint train/validation/test split.
3. Fit each candidate ridge model using training rows only; feature scaling is
   also learned from training rows only.
4. Select the regularization strength using validation RMSE only.
5. Freeze the selected coefficients and intercept.
6. Evaluate the frozen model on test rows once, after selection.
7. Emit source CSV/manifest hashes, a SHA-256 fingerprint of the exact split,
   selected model parameters, every validation candidate score, final test
   metrics, group counts, and explicit no-refit flags.

The test partition is not used for model selection or tuning. Do not rerun
selection after inspecting the test score; a changed model requires a new
experiment with a newly defined and documented evaluation protocol. The
reported test score is a held-out result within the supplied dataset, not
proof of independent collection or external validity. Hidden group overlap
and undocumented sample lineage remain possible.

The first implementation uses a fixed, interpretable linear/ridge model family
and a caller-specified alpha grid. It does not yet search AURORA's symbolic
expression trees, infer physical laws, or compare arbitrary model families.
The resulting report is a reproducible baseline and an integration boundary
for later frozen symbolic-model adapters.


The optional `--model-output` flag also writes a portable JSON artifact for
the selected model. Load it with `load_frozen_linear_model` and replay it with
`predict_frozen_linear_model`. The artifact contains the exact feature order,
target quantity, regularization value, coefficients, intercept, schema version,
and model SHA-256. Loading verifies the fingerprint and rejects altered
parameters; prediction rejects non-finite inputs and incorrect feature counts.
This is a parameter-replay artifact, not a complete environment/container lock
or a guarantee that the original dataset remains available.


## Provenance-aware symbolic equation experiments

AURORA can now run the bounded symbolic expression-basis search directly on a
manifested dataset with provenance-group-disjoint train/validation/test rows:

```bash
python scripts/run_provenance_symbolic_experiment.py \
  --manifest artifacts/cohort.provenance.json \
  --csv artifacts/cohort.csv \
  --experiment-id cohort-symbolic-v1 \
  --output artifacts/cohort-symbolic-report.json \
  --model-output artifacts/cohort-symbolic-model.json \
  --seed 42 \
  --max-terms 3 \
  --max-candidates 96
```

The discovery and structural-evolution functions receive training rows only.
The basis-size selector sees validation rows, and the frozen selected model is
evaluated on the test partition only after selection. The JSON model artifact
stores allowlisted expression AST nodes and fitted coefficients, not Python
code or pickle data; its SHA-256 fingerprint is checked on load and replay.

This adapter is a bounded sparse expression-basis discovery system, not a
general physical-law or ODE discovery engine. The grammar supports a finite
set of operations and a limited number of terms/candidates. The current dataset
adapter treats declared numeric features as state variables; it does not infer
derivatives from static observations or automatically infer SI units from
unit strings. A good held-out score is predictive evidence for this dataset,
not proof of a physical law or independent laboratory replication.
Datasets without usable provenance group columns are rejected rather than
silently falling back to random row splitting.
