"""Optics models with explicit paraxial-regime assumptions."""

from aurora.optics.paraxial import (
    ABCDMatrix,
    GaussianBeamState,
    ParaxialOpticsEngine,
    free_space,
    thin_lens,
)

__all__ = [
    "ABCDMatrix",
    "GaussianBeamState",
    "ParaxialOpticsEngine",
    "free_space",
    "thin_lens",
]
