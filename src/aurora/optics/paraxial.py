"""First-order paraxial ray and Gaussian-beam optics.

This module implements ABCD-matrix propagation in homogeneous media. It is not
a full-wave Maxwell solver and is not valid for strongly non-paraxial systems.
All lengths and wavelength values use metres.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from aurora.engines.base import ScientificEngine


@dataclass(frozen=True)
class ABCDMatrix:
    """Real 2x2 ray-transfer matrix for a first-order optical element."""

    a: float
    b: float
    c: float
    d: float

    def __post_init__(self) -> None:
        values = np.asarray([self.a, self.b, self.c, self.d], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("ABCD matrix entries must be finite")
        if not np.isclose(self.a * self.d - self.b * self.c, 1.0, rtol=1e-7, atol=1e-9):
            raise ValueError("ABCD matrix must have determinant 1 for this model")

    def __matmul__(self, other: "ABCDMatrix") -> "ABCDMatrix":
        """Compose systems: (self @ other) applies other first, then self."""
        left = np.array([[self.a, self.b], [self.c, self.d]], dtype=float)
        right = np.array([[other.a, other.b], [other.c, other.d]], dtype=float)
        result = left @ right
        return ABCDMatrix(*result.reshape(-1).tolist())

    def propagate_ray(self, height: float, angle: float) -> tuple[float, float]:
        state = np.array([height, angle], dtype=float)
        if not np.isfinite(state).all():
            raise ValueError("ray height and angle must be finite")
        result = np.array([[self.a, self.b], [self.c, self.d]]) @ state
        return float(result[0]), float(result[1])

    def transform_q(self, q: complex) -> complex:
        """Transform Gaussian-beam q parameter using q'=(Aq+B)/(Cq+D)."""
        if not np.isfinite([q.real, q.imag]).all() or q.imag <= 0:
            raise ValueError("Gaussian q must be finite with positive imaginary part")
        denominator = self.c * q + self.d
        if abs(denominator) < np.finfo(float).eps:
            raise ValueError("ABCD transform has a singular q denominator")
        result = (self.a * q + self.b) / denominator
        if not np.isfinite([result.real, result.imag]).all() or result.imag <= 0:
            raise ValueError("transformed q is not a physical Gaussian-beam state")
        return complex(result)


def free_space(distance: float) -> ABCDMatrix:
    """ABCD matrix for propagation through a homogeneous medium in air."""
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("free-space distance must be finite and non-negative")
    return ABCDMatrix(1.0, float(distance), 0.0, 1.0)


def thin_lens(focal_length: float) -> ABCDMatrix:
    """ABCD matrix for an ideal thin lens with focal length in metres."""
    if not np.isfinite(focal_length) or focal_length == 0:
        raise ValueError("focal length must be finite and non-zero")
    return ABCDMatrix(1.0, 0.0, -1.0 / float(focal_length), 1.0)


@dataclass(frozen=True)
class GaussianBeamState:
    """Gaussian beam state in air, with q and wavelength in SI metres."""

    q: complex
    wavelength: float

    def __post_init__(self) -> None:
        if not np.isfinite([self.q.real, self.q.imag]).all() or self.q.imag <= 0:
            raise ValueError("q must be finite and have positive imaginary part")
        if not np.isfinite(self.wavelength) or self.wavelength <= 0:
            raise ValueError("wavelength must be finite and positive")

    @property
    def waist_radius(self) -> float:
        """Beam radius at the current plane, in metres."""
        inverse_imaginary = (1.0 / self.q).imag
        return float(np.sqrt(-self.wavelength / (np.pi * inverse_imaginary)))

    @property
    def wavefront_radius(self) -> float:
        """Wavefront radius in metres; infinity at a waist plane."""
        inverse_real = (1.0 / self.q).real
        return float("inf") if abs(inverse_real) < 1e-15 else float(1.0 / inverse_real)

    def through(self, matrix: ABCDMatrix) -> "GaussianBeamState":
        return GaussianBeamState(matrix.transform_q(self.q), self.wavelength)


@dataclass(frozen=True)
class ParaxialOpticsInput:
    """Ordered ABCD elements and an initial Gaussian beam."""

    beam: GaussianBeamState
    elements: tuple[ABCDMatrix, ...]


@dataclass(frozen=True)
class ParaxialOpticsResult:
    """Final beam state and composed first-order system matrix."""

    beam: GaussianBeamState
    system: ABCDMatrix
    element_count: int
    assumptions: tuple[str, ...]


class ParaxialOpticsEngine(ScientificEngine[ParaxialOpticsInput, ParaxialOpticsResult]):
    """Gaussian-beam propagation through ideal paraxial optical elements."""

    @property
    def name(self) -> str:
        return "paraxial-gaussian-optics"

    @property
    def version(self) -> str:
        return "0.1.0"

    def validate_input(self, payload: ParaxialOpticsInput) -> None:
        if not isinstance(payload.beam, GaussianBeamState):
            raise ValueError("beam must be a GaussianBeamState")
        if not isinstance(payload.elements, tuple):
            raise ValueError("elements must be an ordered tuple of ABCDMatrix values")
        if any(not isinstance(item, ABCDMatrix) for item in payload.elements):
            raise ValueError("all optical elements must be ABCDMatrix instances")

    def run(self, payload: ParaxialOpticsInput) -> ParaxialOpticsResult:
        self.validate_input(payload)
        system = ABCDMatrix(1.0, 0.0, 0.0, 1.0)
        for element in payload.elements:
            system = element @ system
        output = payload.beam.through(system)
        return ParaxialOpticsResult(
            beam=output,
            system=system,
            element_count=len(payload.elements),
            assumptions=(
                "Scalar paraxial approximation; small ray angles.",
                "Ideal thin lenses and homogeneous free-space propagation.",
                "Gaussian beam in air; wavelength is vacuum wavelength.",
                "No apertures, aberrations, polarization, gain, or material dispersion.",
            ),
        )
