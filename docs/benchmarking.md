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

**Scientific limits:** prediction accuracy on one dataset is not a validated
aeroacoustic law, causal explanation, proof of group independence, or evidence
of cross-facility generalization. The dB target remains logarithmic and is not
treated as a linear SI quantity. Independent datasets and domain-expert
baselines are still needed.
