# Benchmarking the discovery baseline

## Purpose

AURORA includes a repeatable benchmark for its current sparse-polynomial discovery
baseline. The benchmark measures runtime, held-out RMSE, held-out R², and selected
term count across several controlled noise levels.

## Run

Install the package and development dependencies, then run:

```bash
pip install -e ".[dev]"
python scripts/benchmark_discovery.py --samples 2000 --repeats 5
```

The script writes `benchmark-results.json` by default. Use `--output` to choose
another path.

## Data status and interpretation

The benchmark generates synthetic mathematical observations from a known equation.
They are controlled software test fixtures, **not real-world measurements,
published scientific data, or evidence for a new physical law**.

Compare runs only when sample count, seed, software versions, and hardware are
recorded. The current script is a baseline measurement, not a comparison against
PySR, PySINDy, or other discovery algorithms. A strong score on generated data
does not demonstrate causal validity, generalization to a new experiment, or
scientific novelty.

## Next benchmark requirements

Before using AURORA for research claims, add independent real datasets with
documented provenance and licenses, grouped/time-aware splits where appropriate,
uncertainty intervals across seeds (the harness now reports percentile ranges), unit-aware evaluation, baseline comparisons,
and expert-reviewed falsification tests.
