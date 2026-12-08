"""Explicit SI unit conversion for supported scalar and NumPy quantities.

Only listed units are accepted. Conversion is numerical and never guesses a
unit from a value; callers must provide the source unit explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from aurora.constraints.dimensions import Dimension


@dataclass(frozen=True)
class Unit:
    """A supported unit represented by its SI scale and physical dimension."""

    symbol: str
    scale_to_si: float
    dimension: Dimension


def _dim(**powers: int) -> Dimension:
    from fractions import Fraction

    names = ("mass", "length", "time", "current", "temperature", "amount", "luminosity")
    return Dimension(tuple(Fraction(powers.get(name, 0)) for name in names))


_DIMENSIONLESS = Dimension.dimensionless()
_UNITS = {
    "1": Unit("1", 1.0, _DIMENSIONLESS),
    "m": Unit("m", 1.0, _dim(length=1)),
    "m/s": Unit("m/s", 1.0, _dim(length=1, time=-1)),
    "km/h": Unit("km/h", 1.0 / 3.6, _dim(length=1, time=-1)),
    "cm": Unit("cm", 1e-2, _dim(length=1)),
    "mm": Unit("mm", 1e-3, _dim(length=1)),
    "um": Unit("um", 1e-6, _dim(length=1)),
    "nm": Unit("nm", 1e-9, _dim(length=1)),
    "km": Unit("km", 1e3, _dim(length=1)),
    "s": Unit("s", 1.0, _dim(time=1)),
    "ms": Unit("ms", 1e-3, _dim(time=1)),
    "us": Unit("us", 1e-6, _dim(time=1)),
    "ns": Unit("ns", 1e-9, _dim(time=1)),
    "min": Unit("min", 60.0, _dim(time=1)),
    "h": Unit("h", 3600.0, _dim(time=1)),
    "kg": Unit("kg", 1.0, _dim(mass=1)),
    "g": Unit("g", 1e-3, _dim(mass=1)),
    "K": Unit("K", 1.0, _dim(temperature=1)),
    "mol": Unit("mol", 1.0, _dim(amount=1)),
    "cd": Unit("cd", 1.0, _dim(luminosity=1)),
    "A": Unit("A", 1.0, _dim(current=1)),
    "mA": Unit("mA", 1e-3, _dim(current=1)),
    "Hz": Unit("Hz", 1.0, _dim(time=-1)),
    "kHz": Unit("kHz", 1e3, _dim(time=-1)),
    "MHz": Unit("MHz", 1e6, _dim(time=-1)),
    "GHz": Unit("GHz", 1e9, _dim(time=-1)),
    "rad": Unit("rad", 1.0, _DIMENSIONLESS),
    "deg": Unit("deg", np.pi / 180.0, _DIMENSIONLESS),
    "V": Unit("V", 1.0, _dim(mass=1, length=2, time=-3, current=-1)),
    "mV": Unit("mV", 1e-3, _dim(mass=1, length=2, time=-3, current=-1)),
    "V/m": Unit("V/m", 1.0, _dim(mass=1, length=1, time=-3, current=-1)),
    "A/m": Unit("A/m", 1.0, _dim(current=1, length=-1)),
    "J": Unit("J", 1.0, _dim(mass=1, length=2, time=-2)),
    "W": Unit("W", 1.0, _dim(mass=1, length=2, time=-3)),
}


def get_unit(symbol: str) -> Unit:
    """Return a supported unit or raise ValueError for unknown/ambiguous symbols."""
    try:
        return _UNITS[symbol]
    except KeyError as exc:
        raise ValueError(f"unsupported unit: {symbol}") from exc


def convert_value(
    value: float | NDArray[np.float64],
    *,
    from_unit: str,
    to_unit: str = "1",
) -> float | NDArray[np.float64]:
    """Convert finite values between compatible units without mutating the input."""
    source = get_unit(from_unit)
    target = get_unit(to_unit)
    if source.dimension != target.dimension:
        raise ValueError(
            f"incompatible dimensions: {from_unit} cannot be converted to {to_unit}"
        )
    values = np.asarray(value, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")
    converted = values * (source.scale_to_si / target.scale_to_si)
    if converted.ndim == 0:
        return float(converted)
    return np.asarray(converted, dtype=float)


def normalize_to_si(
    value: float | NDArray[np.float64], *, unit: str
) -> float | NDArray[np.float64]:
    """Normalize a supported quantity to its coherent SI unit."""
    source = get_unit(unit)
    if unit in {"deg", "rad"}:
        return convert_value(value, from_unit=unit, to_unit="rad")
    si_symbol = {
        _dim(length=1): "m",
        _dim(time=1): "s",
        _dim(length=1, time=-1): "m/s",
        _dim(mass=1): "kg",
        _dim(current=1): "A",
        _dim(temperature=1): "K",
        _dim(amount=1): "mol",
        _dim(luminosity=1): "cd",
        _dim(time=-1): "Hz",
        _dim(mass=1, length=2, time=-3, current=-1): "V",
        _dim(mass=1, length=1, time=-3, current=-1): "V/m",
        _dim(current=1, length=-1): "A/m",
        _dim(mass=1, length=2, time=-2): "J",
        _dim(mass=1, length=2, time=-3): "W",
        _DIMENSIONLESS: "1",
    }.get(source.dimension)
    if si_symbol is None:
        raise ValueError(f"no coherent SI normalization target registered for {unit}")
    return convert_value(value, from_unit=unit, to_unit=si_symbol)
