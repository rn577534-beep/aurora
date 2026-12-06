import pytest
import sympy as sp

from aurora.constraints.dimensions import (
    Dimension,
    check_equation_dimensions,
    infer_dimensions,
)


def test_velocity_has_length_per_time_dimension():
    x, t = sp.symbols("x t")
    dimensions = {"x": Dimension.base("length"), "t": Dimension.base("time")}
    result = infer_dimensions(x / t, dimensions)
    assert result == Dimension.base("length") / Dimension.base("time")


def test_rejects_adding_length_and_time():
    x, t = sp.symbols("x t")
    dimensions = {"x": Dimension.base("length"), "t": Dimension.base("time")}
    with pytest.raises(ValueError, match="addition"):
        infer_dimensions(x + t, dimensions)


def test_checks_equation_sides():
    m, a, f = sp.symbols("m a f")
    dimensions = {
        "m": Dimension.base("mass"),
        "a": Dimension.base("length") / (Dimension.base("time") ** 2),
        "f": Dimension.base("mass")
        * Dimension.base("length")
        / (Dimension.base("time") ** 2),
    }
    assert check_equation_dimensions(f, m * a, dimensions)


def test_trigonometric_functions_require_dimensionless_arguments():
    x = sp.Symbol("x")
    with pytest.raises(ValueError, match="dimensionless"):
        infer_dimensions(sp.sin(x), {"x": Dimension.base("length")})


def test_fractional_powers_are_supported():
    x = sp.Symbol("x")
    result = infer_dimensions(sp.sqrt(x), {"x": Dimension.base("length") ** 2})
    assert result == Dimension.base("length")
