"""Contracts and declarative metadata for pluggable AURORA engines."""

from aurora.engines.manifest import (
    CompatibilityReport,
    SolverCatalog,
    SolverManifest,
    SolverRequest,
    check_solver_compatibility,
    fdtd1d_manifest,
    fdtd2d_tmz_manifest,
    paraxial_optics_manifest,
)

__all__ = [
    "CompatibilityReport",
    "SolverCatalog",
    "SolverManifest",
    "SolverRequest",
    "check_solver_compatibility",
    "fdtd1d_manifest",
    "fdtd2d_tmz_manifest",
    "paraxial_optics_manifest",
]
