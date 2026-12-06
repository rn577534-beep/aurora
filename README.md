# AURORA — AI Research & Simulation Laboratory

AURORA is an open, modular foundation for AI-assisted scientific research. Its first implementation focuses on **auditable equation discovery**, mathematical model evaluation, and reproducible experiments.

> AURORA proposes candidate models; it does not declare scientific laws. A discovered equation is a hypothesis until independently tested against new observations and, where appropriate, physical experiments.

## Current status

**Current stage — Discovery and reproducibility foundation (M0.2–M0.3)**

- [x] Python package and development configuration
- [x] Explicit model/result data structures
- [x] Pluggable scientific-engine contract and registry
- [x] Baseline sparse polynomial equation-discovery method
- [x] Train/test evaluation and reproducible random splitting
- [x] Initial SI dimensional-analysis utility
- [x] Initial unit tests written
- [x] Scale-normalized sparse fitting with conditioning diagnostics
- [x] Synthetic benchmark harness and benchmark interpretation guide
- [x] Optional PySR symbolic-regression adapter
- [x] Optional PySINDy time-series ODE adapter with forward holdout
- [x] Execute CI: 28 tests passed and Ruff passed on the latest validated commit
- [x] Dataset provenance records and immutable experiment manifests
- [ ] Independent real-data benchmarks with verified provenance

The checked items describe repository implementation, not scientific validation across all domains.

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
source .venv/bin/activate  # Windows: .venv\Scripts\activate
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

The baseline searches a bounded polynomial feature library. It is intentionally not a universal symbolic-regression system and cannot infer arbitrary mechanisms or establish causality.

## Package layout

```text
src/aurora/
  models.py                 # candidate model and evaluation records
  registry.py               # plugin registration and lookup
  engines/
    base.py                 # common scientific-engine contract
  discovery/
    polynomial.py           # sparse polynomial equation discovery
    pysr.py                 # optional symbolic-regression adapter
    pysindy.py              # optional dynamical-system discovery
  provenance.py             # dataset records and experiment manifests
  constraints/
    dimensions.py            # SI dimensional consistency checks
tests/
  test_polynomial_discovery.py
  test_pysindy_discovery.py
  test_provenance.py
  test_dimensions.py
  test_registry.py
docs/
  architecture.md
  roadmap.md
```

### Optional PySINDy dynamical-system discovery

PySINDy accepts a uniformly sampled state trajectory. Install the discovery extra, then:

```python
import numpy as np
from aurora.discovery import PySINDyDiscovery

t = np.arange(1000) * 0.01
states = np.exp(-t)  # example signal for API demonstration only
result = PySINDyDiscovery(dt=0.01, degree=2).discover(states)
print(result.candidate.equation)
```

This uses a forward-in-time holdout. Finite-difference derivative estimates can be noisy; use measured derivatives or a documented smoothing/derivative method when appropriate. This example is synthetic, not empirical evidence.

### Dataset and experiment provenance

`DatasetRecord` requires a source URI, declared license, retrieval timestamp, and SHA-256 digest. `ExperimentRecord` stores engine/version, dataset identifiers, run configuration, and a stable configuration hash. These records improve traceability but do not independently verify a source's authenticity or license.

### Optional PySR symbolic search

Install the optional discovery dependencies with `pip install -e ".[discovery]"`.
Then use `from aurora.discovery import PySRDiscovery` and call its `discover(x, y, feature_names=...)` method. PySR may initialize a Julia runtime on first use. See the [PySR documentation](https://astroautomata.com/PySR/) for runtime requirements.

### Run the controlled benchmark

`python scripts/benchmark_discovery.py --samples 2000 --repeats 5`

This benchmark uses generated mathematical fixtures only; it is not evidence from
real experiments. See [benchmarking.md](docs/benchmarking.md).

## Scientific limitations

- The baseline assumes numeric, finite, tabular observations.
- It searches polynomial terms up to a user-selected degree.
- It is sensitive to scaling, noise, sample coverage, and feature selection.
- A good held-out fit does not prove a model is physically correct or novel.
- The current implementation does not infer units from raw data, causal direction, hidden variables, or governing PDEs.
- Dimensional checks support a limited set of symbolic expression types and require the researcher to supply correct variable dimensions.
- Do not use outputs as a substitute for domain-expert review or experimental validation.

## Roadmap

1. Model provenance, dataset schemas, and benchmark fixtures.
2. Expand dimensional and domain-specific constraint checking.
3. SINDy and PySR adapters behind the same discovery interface.
4. Independent validation, uncertainty and falsification workflows.
5. Multiphysics orchestration and solver plugins.
6. Research-agent orchestration with approval gates.

## License

MIT. Third-party solver adapters will retain their upstream licenses and attribution requirements.
