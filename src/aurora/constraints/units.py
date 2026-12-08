"""Strict parser for a documented subset of SI unit symbols.

Only dimensional exponents are returned; numeric scale factors are intentionally
not applied because dataset values remain expressed in their declared units.
Unknown or ambiguous unit spellings are rejected rather than guessed.
"""
from __future__ import annotations

import re
from fractions import Fraction

from aurora.constraints.dimensions import Dimension

_BASE = {
    "1": Dimension.dimensionless(), "dimensionless": Dimension.dimensionless(),
    "kg": Dimension.base("mass"), "g": Dimension.base("mass"),
    "m": Dimension.base("length"), "km": Dimension.base("length"),
    "cm": Dimension.base("length"), "mm": Dimension.base("length"),
    "um": Dimension.base("length"), "nm": Dimension.base("length"),
    "s": Dimension.base("time"), "ms": Dimension.base("time"),
    "us": Dimension.base("time"), "min": Dimension.base("time"),
    "h": Dimension.base("time"), "A": Dimension.base("current"),
    "K": Dimension.base("temperature"), "mol": Dimension.base("amount"),
    "cd": Dimension.base("luminosity"),
}
_M = Dimension.base("mass")
_L = Dimension.base("length")
_T = Dimension.base("time")
_I = Dimension.base("current")
_TEMP = Dimension.base("temperature")
_N = Dimension.base("amount")
_J = Dimension.base("luminosity")
_BASE.update({
    "Hz": Dimension.dimensionless() / _T,
    "N": _M * _L / (_T ** 2),
    "J": _M * (_L ** 2) / (_T ** 2),
    "W": _M * (_L ** 2) / (_T ** 3),
    "Pa": _M / _L / (_T ** 2),
    "C": _I * _T,
    "V": _M * (_L ** 2) / (_T ** 3) / _I,
    "ohm": _M * (_L ** 2) / (_T ** 3) / (_I ** 2),
    "F": (_I ** 2) * (_T ** 4) / _M / (_L ** 2),
    "T": _M / (_T ** 2) / _I,
    "Wb": _M * (_L ** 2) / (_T ** 2) / _I,
    "lm": _J,
    "lx": _J / (_L ** 2),
})
_TOKEN = re.compile(r"([A-Za-z]+|1)(?:\\^?(-?\\d+))?")


def parse_unit_dimension(unit: str) -> Dimension:
    """Parse products/quotients such as 'kg*m/s^2'; reject unknown syntax."""
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit must be a non-empty string")
    source = unit.strip().replace("·", "*").replace(" ", "")
    if source in _BASE:
        return _BASE[source]
    position = 0
    result = Dimension.dimensionless()
    operation = 1
    expect_unit = True
    while position < len(source):
        if expect_unit:
            match = _TOKEN.match(source, position)
            if match is None:
                raise ValueError(f"unsupported SI unit syntax: {unit!r}")
            symbol, exponent_text = match.groups()
            if symbol not in _BASE:
                raise ValueError(f"unsupported SI unit symbol: {symbol!r}")
            exponent = int(exponent_text or "1") * operation
            result = result * (_BASE[symbol] ** Fraction(exponent))
            position = match.end()
            expect_unit = False
        else:
            operator = source[position]
            if operator == "*":
                operation = 1
            elif operator == "/":
                operation = -1
            else:
                raise ValueError(f"unsupported SI unit syntax: {unit!r}")
            position += 1
            expect_unit = True
    if expect_unit:
        raise ValueError(f"incomplete SI unit expression: {unit!r}")
    return result
