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


## First real-data benchmark: UCI Airfoil Self-Noise

A reproducible acquisition and evaluation path is provided for the UCI Airfoil
Self-Noise dataset (NASA wind-tunnel acoustic measurements, 1,503 observations,
five inputs and one target). The dataset is distributed under CC BY 4.0; cite
Brooks, Pope, and Marcolini (1989), DOI
[10.24432/C5VW2C](https://doi.org/10.24432/C5VW2C).

Run:

```bash
python scripts/fetch_airfoil_dataset.py
python scripts/benchmark_airfoil_real_data.py --repeats 5
```

The benchmark groups rows by recorded angle, chord length, flow velocity, and
suction-side displacement thickness, so all frequency observations for a
recorded condition stay in the same partition. This is more conservative than
a random row split but cannot establish independence between condition groups.
The acquisition script records archive, extracted-file, and normalized-CSV
SHA-256 fingerprints. The dB target remains logarithmic and is not subjected to
linear SI scaling.

**Execution status:** the pipeline and parser are committed and unit-tested;
the official archive download and full benchmark still need to be run in an
environment with network access. Do not quote a model score until the generated
report exists and its provenance hashes have been checked.


## First executed real-data run (2026-12-07)

GitHub Actions run [#1](https://github.com/rn577534-beep/aurora/actions/runs/47743214400)
successfully downloaded the official UCI archive, parsed the declared 1,503
measurements, and completed 10 repeated group-held-out evaluations. The
observed median metrics were:

- **Median held-out RMSE:** 4.3100 dB
- **Median held-out R²:** 0.6184
- **Data:** UCI Airfoil Self-Noise; 1,503 rows; five input columns and one dB target
- **Split:** complete groups of angle of attack, chord length, free-stream velocity,
  and suction-side displacement thickness were held out together
- **Model:** AURORA sparse polynomial discovery, degree 2, threshold 1e-7

The workflow uploaded the CSV, provenance manifest, and JSON benchmark report as
the artifact
[`aurora-airfoil-real-data-benchmark`](https://github.com/rn577534-beep/aurora/actions/runs/47743214400/artifacts/16026831945)
(retained by GitHub for 30 days from upload).

**Interpretation:** this is a first reproducible predictive baseline on one
published wind-tunnel dataset. It is not a validated aeroacoustic law, proof of
causality, proof of independence among condition groups, or evidence that the
model generalizes to other airfoils or facilities. No comparison to domain
expert baselines has yet been completed. The reported metrics must not be
presented as scientific discovery.
