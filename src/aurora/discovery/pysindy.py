"""Optional PySINDy adapter for sparse dynamical-system identification.

Input is a uniformly sampled multivariate state trajectory X(t). The adapter
fits derivatives on the initial training segment and evaluates derivative
predictions on a later, held-out segment. It proposes ODEs; it does not validate
the underlying physical theory.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from aurora.models import CandidateModel, DiscoveryResult, ModelMetrics


class PySINDyDiscovery:
    """Identify sparse ODEs from a uniformly sampled state trajectory."""

    def __init__(
        self,
        dt: float,
        degree: int = 2,
        threshold: float = 0.1,
        test_fraction: float = 0.2,
        feature_names: Sequence[str] | None = None,
    ) -> None:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a positive finite sampling interval")
        if degree < 1:
            raise ValueError("degree must be at least 1")
        if threshold < 0 or not np.isfinite(threshold):
            raise ValueError("threshold must be finite and non-negative")
        if not 0.0 < test_fraction < 0.5:
            raise ValueError("test_fraction must be between 0 and 0.5")
        self.dt = float(dt)
        self.degree = degree
        self.threshold = float(threshold)
        self.test_fraction = float(test_fraction)
        self.feature_names = tuple(feature_names) if feature_names is not None else None

    @property
    def name(self) -> str:
        return "pysindy-dynamical-system-discovery"

    def discover(self, trajectory: ArrayLike) -> DiscoveryResult:
        """Fit ODEs on an early time segment; score derivative predictions later."""
        try:
            import pysindy as ps
        except ImportError as exc:
            raise ImportError(
                "PySINDy is optional. Install aurora-research with the discovery extra."
            ) from exc

        states = np.asarray(trajectory, dtype=float)
        if states.ndim == 1:
            states = states.reshape(-1, 1)
        if states.ndim != 2 or states.shape[1] < 1:
            raise ValueError("trajectory must be a 2D array with at least one state")
        if states.shape[0] < 20:
            raise ValueError("at least 20 time samples are required")
        if not np.isfinite(states).all():
            raise ValueError("trajectory must contain only finite values")

        names = self.feature_names or tuple(f"x{i}" for i in range(states.shape[1]))
        if len(names) != states.shape[1] or len(set(names)) != len(names):
            raise ValueError("feature_names must be unique and match state columns")
        if any(not isinstance(name, str) or not name.isidentifier() or name.startswith("_")
               for name in names):
            raise ValueError("feature_names must be safe symbolic identifiers")

        test_count = max(2, int(round(states.shape[0] * self.test_fraction)))
        split_at = states.shape[0] - test_count
        if split_at < 10:
            raise ValueError("not enough training samples after the time-aware split")
        train_states = states[:split_at]
        test_states = states[split_at:]
        measured_derivatives = np.gradient(states, self.dt, axis=0, edge_order=2)
        test_derivatives = measured_derivatives[split_at:]

        library = ps.PolynomialLibrary(degree=self.degree, include_bias=True)
        optimizer = ps.STLSQ(threshold=self.threshold)
        model = ps.SINDy(
            feature_library=library,
            optimizer=optimizer,
            feature_names=list(names),
        )
        model.fit(train_states, t=self.dt)
        predicted_derivatives = np.asarray(model.predict(test_states), dtype=float)
        if predicted_derivatives.shape != test_derivatives.shape:
            raise ValueError("PySINDy returned derivative predictions with an unexpected shape")

        residual = test_derivatives - predicted_derivatives
        train_prediction = np.asarray(model.predict(train_states), dtype=float)
        train_derivatives = measured_derivatives[:split_at]
        train_rmse = float(np.sqrt(np.mean((train_derivatives - train_prediction) ** 2)))
        test_rmse = float(np.sqrt(np.mean(residual**2)))
        denominator = float(np.sum((test_derivatives - np.mean(test_derivatives, axis=0)) ** 2))
        test_r2 = (
            1.0 - float(np.sum(residual**2)) / denominator
            if denominator > 0 else float("nan")
        )

        equations = tuple(str(eq) for eq in model.equations())
        if len(equations) != states.shape[1]:
            raise ValueError("PySINDy equation count does not match the state dimension")
        coefficient_matrix = np.asarray(model.coefficients(), dtype=float)
        coefficients = tuple(float(value) for value in coefficient_matrix.ravel())
        terms = tuple(
            f"d({name})/dt = {equation}"
            for name, equation in zip(names, equations, strict=True)
        )
        candidate = CandidateModel(
            equation="\n".join(terms),
            feature_names=tuple(names),
            coefficients=coefficients,
            terms=terms,
            method=self.name,
            assumptions=(
                "The observed trajectory is generated by an autonomous ODE over the fitted interval.",
                "The sampling interval is uniform and correctly specified.",
                "The selected polynomial library is expressive enough for the dynamics.",
            ),
            limitations=(
                "Finite-difference derivative estimates can amplify measurement noise.",
                "The polynomial feature library cannot represent arbitrary dynamics.",
                "A time-ordered holdout tests later trajectory derivatives, not independent systems.",
                "A good fit does not establish causality, physical validity, or scientific novelty.",
            ),
            metrics=ModelMetrics(
                train_rmse=train_rmse,
                test_rmse=test_rmse,
                test_r2=test_r2,
                sample_count=int(states.shape[0]),
                train_count=int(split_at),
                test_count=int(test_count),
            ),
            metadata={
                "dt": self.dt,
                "degree": self.degree,
                "threshold": self.threshold,
                "split_strategy": "forward_chaining_time_holdout",
                "selected_term_count": int(np.count_nonzero(coefficient_matrix)),
                "coefficient_shape": list(coefficient_matrix.shape),
            },
        )
        warnings = [
            "Derivative estimates use finite differences; smooth or denoise data only with documented methods.",
            "Validate candidate ODEs against independent trajectories, conservation laws, units, and experiments.",
        ]
        if test_r2 < 0:
            warnings.insert(0, "Held-out derivative R² is negative; the candidate predicts poorly.")
        return DiscoveryResult(
            status="candidate",
            candidate=candidate,
            warnings=tuple(warnings),
            provenance={
                "algorithm": self.name,
                "time_split_index": int(split_at),
                "train_indices": [0, split_at],
                "test_indices": [split_at, int(states.shape[0])],
            },
        )
