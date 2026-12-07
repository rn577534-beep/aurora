## Integrated scientific reasoning case pipeline

The aurora.scientific_pipeline.run_scientific_case function coordinates
candidate comparison and held-out review into one auditable case report. It
accepts a research question, supplied subquestions/assumptions/open questions,
observed holdout values, a training-only baseline, and at least two candidate
prediction sets.

The pipeline compares candidates on identical observations, reviews the
leading non-falsified candidate against the baseline, records missing
dimensional/replication/assumption checks, and can rank proposed conditions by
pairwise model-prediction separation relative to measurement noise.

Example:

    from aurora.hypotheses import HypothesisCandidate
    from aurora.scientific_pipeline import run_scientific_case

    report = run_scientific_case(
        question="Does output depend linearly on input?",
        observed=y_test,
        baseline_predicted=training_mean_predictions,
        candidates=[
            HypothesisCandidate("linear", linear_predictions, parameter_count=2,
                                dimensionally_consistent=True),
            HypothesisCandidate("quadratic", quadratic_predictions, parameter_count=3),
        ],
        assumptions=["Predictions were frozen before holdout evaluation."],
    )
    print(report.to_dict())

For experiment screening, pass a separate matrix whose rows are candidate
conditions and columns follow candidate order, with measurement_noise_std.
The score is a simple discrimination heuristic, not Bayesian expected
information gain, not a feasibility assessment, and not a substitute for
safety/ethics review or a preregistered experimental protocol.

The pipeline deliberately does not invent subquestions, hypotheses, sources,
or physical constraints. Dimensional status and replication are only reported
when explicitly supplied. It does not verify source authenticity or infer that
multiple sources are independent. Synthetic tests establish software behavior
only. Predictive fit does not establish causality, mechanism, or a law of nature.
