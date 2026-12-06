"""Optional symbolic-regression adapter backed by PySR.

PySR is imported lazily so the core package remains lightweight.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike

from aurora.models import CandidateModel, DiscoveryResult, ModelMetrics


class PySRDiscovery:
    """Discover a symbolic candidate using PySR evolutionary search.

    PySR may require a Julia runtime on first use. Install with
    pip install "aurora-research[discovery]" and consult PySR setup documentation.
    """

    def __init__(self, niterations: int = 100, test_fraction: float = 0.2,
                 random_state: int = 42,
                 binary_operators: Sequence[str] = ("+", "-", "*", "/"),
                 unary_operators: Sequence[str] = (),
                 model_selection: str = "best") -> None:
        if niterations < 1:
            raise ValueError("niterations must be positive")
        if not 0.0 < test_fraction < 1.0:
            raise ValueError("test_fraction must be between 0 and 1")
        if model_selection not in {"best", "accuracy"}:
            raise ValueError("model_selection must be best or accuracy")
        self.niterations = niterations
        self.test_fraction = test_fraction
        self.random_state = random_state
        self.binary_operators = list(binary_operators)
        self.unary_operators = list(unary_operators)
        self.model_selection = model_selection

    @property
    def name(self) -> str:
        return "pysr-symbolic-regression"

    def discover(self, x: ArrayLike, y: ArrayLike,
                 feature_names: Sequence[str] | None = None) -> DiscoveryResult:
        """Fit on a deterministic training partition and evaluate held-out rows."""
        try:
            from pysr import PySRRegressor
        except ImportError as exc:
            raise ImportError(
                "PySR is optional. Install aurora-research with the discovery extra."
            ) from exc

        features = np.asarray(x, dtype=float)
        target = np.asarray(y, dtype=float).reshape(-1)
        if features.ndim == 1:
            features = features.reshape(-1, 1)
        if features.ndim != 2 or features.shape[1] == 0:
            raise ValueError("x must be a non-empty one- or two-dimensional array")
        if features.shape[0] != target.size or target.size < 10:
            raise ValueError("x and y need matching rows and at least 10 observations")
        if not np.isfinite(features).all() or not np.isfinite(target).all():
            raise ValueError("x and y must contain only finite values")

        names = tuple(feature_names or [f"x{i}" for i in range(features.shape[1])])
        if len(names) != features.shape[1] or len(set(names)) != len(names):
            raise ValueError("feature_names must be unique and match x columns")
        for name in names:
            if (not isinstance(name, str) or not name.isidentifier()
                    or name.startswith("_") or name in {"N", "E", "I", "S"}):
                raise ValueError("feature_names must be safe symbolic identifiers")

        rng = np.random.default_rng(self.random_state)
        indices = rng.permutation(target.size)
        test_count = max(1, int(round(target.size * self.test_fraction)))
        test_idx = np.sort(indices[:test_count])
        train_idx = np.sort(indices[test_count:])
        x_train, x_test = features[train_idx], features[test_idx]
        y_train, y_test = target[train_idx], target[test_idx]

        model = PySRRegressor(
            niterations=self.niterations, random_state=self.random_state,
            binary_operators=self.binary_operators, unary_operators=self.unary_operators,
            model_selection=self.model_selection, progress=False, verbosity=0,
        )
        model.fit(x_train, y_train, variable_names=list(names))
        expression = model.sympy()
        if isinstance(expression, (list, tuple)):
            if len(expression) != 1:
                raise ValueError("AURORA currently supports one PySR target at a time")
            expression = expression[0]
        if not isinstance(expression, sp.Basic):
            expression = sp.sympify(str(expression))

        train_prediction = np.asarray(model.predict(x_train), dtype=float).reshape(-1)
        test_prediction = np.asarray(model.predict(x_test), dtype=float).reshape(-1)
        train_rmse = float(np.sqrt(np.mean((y_train - train_prediction) ** 2)))
        test_rmse = float(np.sqrt(np.mean((y_test - test_prediction) ** 2)))
        denominator = float(np.sum((y_test - np.mean(y_test)) ** 2))
        test_r2 = (1.0 - float(np.sum((y_test - test_prediction) ** 2)) / denominator
                   if denominator > 0 else float("nan"))
        metrics = ModelMetrics(train_rmse, test_rmse, test_r2, int(target.size),
                               int(train_idx.size), int(test_idx.size))

        try:
            coefficients = tuple(float(value) for value in sp.Poly(expression).coeffs())
        except sp.PolynomialError:
            coefficients = tuple(float(value) for value in expression.atoms(sp.Number)
                                 if value.is_real)
        candidate = CandidateModel(
            equation=str(expression), feature_names=names, coefficients=coefficients,
            terms=tuple(str(term) for term in sp.Add.make_args(expression)),
            method=self.name,
            assumptions=("The searched expression is drawn from the configured operator set.",
                          "The random held-out partition is representative of the intended domain."),
            limitations=("Evolutionary symbolic search can be stochastic and computationally expensive.",
                         "The selected expression depends on operators, complexity settings, and data coverage.",
                         "Predictive performance does not establish causality, physical validity, or novelty."),
            metrics=metrics,
            metadata={"niterations": self.niterations, "model_selection": self.model_selection,
                      "binary_operators": self.binary_operators,
                      "unary_operators": self.unary_operators},
        )
        warnings = []
        if test_r2 < 0:
            warnings.append("Held-out R² is negative; the candidate predicts poorly.")
        warnings.append("Treat the symbolic expression as a hypothesis; validate units, independent experiments, uncertainty, and competing explanations.")
        return DiscoveryResult(
            status="candidate", candidate=candidate, warnings=tuple(warnings),
            provenance={"algorithm": self.name, "train_indices": train_idx.tolist(),
                        "test_indices": test_idx.tolist()},
        )
