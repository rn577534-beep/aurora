"""SI dimensional analysis for SymPy expressions.

The checker catches dimensionally inconsistent expressions. Passing this check
is necessary for many physical equations, but is never sufficient to establish
that an equation describes nature.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

import sympy as sp

SI_BASES = ("mass", "length", "time", "current", "temperature", "amount", "luminosity")
ZERO_EXPONENTS = (Fraction(0),) * len(SI_BASES)


@dataclass(frozen=True)
class Dimension:
    """Exponents of the seven SI base dimensions."""

    exponents: tuple[Fraction, ...] = ZERO_EXPONENTS

    def __post_init__(self) -> None:
        if len(self.exponents) != len(SI_BASES):
            raise ValueError(f"dimensions must contain {len(SI_BASES)} SI exponents")
        object.__setattr__(self, "exponents", tuple(Fraction(v) for v in self.exponents))

    def __mul__(self, other: Dimension) -> Dimension:
        return Dimension(tuple(a + b for a, b in zip(self.exponents, other.exponents, strict=True)))

    def __truediv__(self, other: Dimension) -> Dimension:
        return Dimension(tuple(a - b for a, b in zip(self.exponents, other.exponents, strict=True)))

    def __pow__(self, power: Fraction | int) -> Dimension:
        factor = Fraction(power)
        return Dimension(tuple(v * factor for v in self.exponents))

    @classmethod
    def base(cls, name: str) -> Dimension:
        """Construct one of the seven SI base dimensions."""
        if name not in SI_BASES:
            raise ValueError(f"unknown SI base dimension: {name}")
        values = list(ZERO_EXPONENTS)
        values[SI_BASES.index(name)] = Fraction(1)
        return cls(tuple(values))

    @classmethod
    def dimensionless(cls) -> Dimension:
        return cls()


def infer_dimensions(
    expression: sp.Expr, symbol_dimensions: Mapping[str | sp.Symbol, Dimension]
) -> Dimension:
    """Infer an expression's dimensions or raise ValueError if inconsistent."""
    normalized = {
        key if isinstance(key, sp.Symbol) else sp.Symbol(key): value
        for key, value in symbol_dimensions.items()
    }

    if isinstance(expression, sp.Symbol):
        if expression not in normalized:
            raise ValueError(f"missing dimensions for symbol: {expression}")
        return normalized[expression]

    if expression.is_number:
        return Dimension.dimensionless()

    if isinstance(expression, sp.Add):
        dimensions = [infer_dimensions(arg, normalized) for arg in expression.args]
        if any(item != dimensions[0] for item in dimensions[1:]):
            raise ValueError("addition requires all terms to have identical dimensions")
        return dimensions[0]

    if isinstance(expression, sp.Mul):
        result = Dimension.dimensionless()
        for arg in expression.args:
            result = result * infer_dimensions(arg, normalized)
        return result

    if isinstance(expression, sp.Pow):
        base, exponent = expression.args
        if not exponent.is_number or not exponent.is_rational:
            raise ValueError("dimensioned expressions require a numeric rational exponent")
        power = Fraction(int(exponent.p), int(exponent.q))
        return infer_dimensions(base, normalized) ** power

    if expression.func in (sp.sin, sp.cos, sp.tan, sp.exp, sp.log):
        argument_dimension = infer_dimensions(expression.args[0], normalized)
        if argument_dimension != Dimension.dimensionless():
            raise ValueError(f"{expression.func.__name__} requires a dimensionless argument")
        return Dimension.dimensionless()

    raise ValueError(f"unsupported expression type: {type(expression).__name__}")


def check_equation_dimensions(
    lhs: sp.Expr,
    rhs: sp.Expr,
    symbol_dimensions: Mapping[str | sp.Symbol, Dimension],
) -> bool:
    """Return True when both sides have identical dimensions; otherwise raise."""
    left = infer_dimensions(lhs, symbol_dimensions)
    right = infer_dimensions(rhs, symbol_dimensions)
    if left != right:
        raise ValueError("equation sides have different dimensions")
    return True
