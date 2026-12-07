"""Declarative solver capabilities and compatibility checks.

Manifests describe implemented solver scope; they do not certify numerical
accuracy, physical validity, or external software provenance.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SolverManifest:
    """Machine-readable description of a solver's declared operating envelope."""

    name: str
    version: str
    domain: str
    geometry: str
    required_inputs: tuple[str, ...]
    supported_features: tuple[str, ...]
    unsupported_features: tuple[str, ...]
    input_units: tuple[tuple[str, str], ...]
    output_units: tuple[tuple[str, str], ...]
    assumptions: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.version.strip() or not self.domain.strip():
            raise ValueError("solver name, version, and domain must be non-empty")
        if not self.geometry.strip():
            raise ValueError("solver geometry must be non-empty")
        for label, pairs in (("input_units", self.input_units), ("output_units", self.output_units)):
            keys = [key for key, _ in pairs]
            if len(keys) != len(set(keys)) or any(not key or not unit for key, unit in pairs):
                raise ValueError(f"{label} must contain unique non-empty names and units")
        if len(set(self.supported_features)) != len(self.supported_features):
            raise ValueError("supported_features must not contain duplicates")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable manifest without losing unit declarations."""
        return {
            "name": self.name,
            "version": self.version,
            "domain": self.domain,
            "geometry": self.geometry,
            "required_inputs": list(self.required_inputs),
            "supported_features": list(self.supported_features),
            "unsupported_features": list(self.unsupported_features),
            "input_units": dict(self.input_units),
            "output_units": dict(self.output_units),
            "assumptions": list(self.assumptions),
        }


@dataclass(frozen=True)
class SolverRequest:
    """A task's minimum domain, geometry, features, inputs, and unit expectations."""

    domain: str
    geometry: str
    required_features: tuple[str, ...] = ()
    required_inputs: tuple[str, ...] = ()
    input_units: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class CompatibilityReport:
    """Explicit reasons a solver can or cannot satisfy a declared request."""

    compatible: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


def check_solver_compatibility(
    manifest: SolverManifest, request: SolverRequest
) -> CompatibilityReport:
    """Check declared requirements only; never infer unlisted solver capabilities."""
    errors: list[str] = []
    warnings: list[str] = []
    if request.domain != manifest.domain:
        errors.append(f"domain mismatch: solver={manifest.domain}, request={request.domain}")
    if request.geometry != manifest.geometry:
        errors.append(
            f"geometry mismatch: solver={manifest.geometry}, request={request.geometry}"
        )

    available_features = set(manifest.supported_features)
    missing_features = sorted(set(request.required_features) - available_features)
    for feature in missing_features:
        if feature in manifest.unsupported_features:
            errors.append(f"required feature is explicitly unsupported: {feature}")
        else:
            errors.append(f"required feature is not declared as supported: {feature}")

    missing_inputs = sorted(set(request.required_inputs) - set(manifest.required_inputs))
    if missing_inputs:
        errors.append(f"required inputs are not declared by solver: {', '.join(missing_inputs)}")

    declared_units = dict(manifest.input_units)
    for field, unit in request.input_units:
        if field not in declared_units:
            errors.append(f"no unit declared by solver for input: {field}")
        elif declared_units[field] != unit:
            errors.append(
                f"unit mismatch for {field}: solver={declared_units[field]}, request={unit}"
            )

    if manifest.unsupported_features:
        warnings.append(
            "solver has explicit scope limitations: " + ", ".join(manifest.unsupported_features)
        )
    return CompatibilityReport(not errors, tuple(errors), tuple(warnings))


def fdtd1d_manifest() -> SolverManifest:
    """Manifest for the implemented homogeneous, lossless 1D Yee solver."""
    return SolverManifest(
        name="fdtd1d-yee",
        version="0.1.0",
        domain="electromagnetics",
        geometry="1D_transverse",
        required_inputs=("cells", "steps", "dx", "dt", "source_index", "source_amplitude",
                         "source_center_time", "source_width"),
        supported_features=("homogeneous_medium", "lossless_medium", "pec_boundaries",
                            "soft_gaussian_source", "source_free_initial_fields"),
        unsupported_features=("2D_or_3D_fields", "absorbing_boundaries", "material_interfaces",
                              "conductivity", "dispersive_materials"),
        input_units=(("dx", "m"), ("dt", "s"), ("source_center_time", "s"),
                     ("source_width", "s"), ("source_amplitude", "V/m"),
                     ("epsilon_r", "1"), ("mu_r", "1")),
        output_units=(("electric_field", "V/m"), ("magnetic_field", "A/m"),
                      ("discrete_energy", "J/m^2")),
        assumptions=("Homogeneous isotropic lossless medium.",
                     "Perfect-electric-conductor end walls.",
                     "One-dimensional transverse-field Yee discretization."),
    )


def paraxial_optics_manifest() -> SolverManifest:
    """Manifest for the implemented ideal ABCD Gaussian-beam optics engine."""
    return SolverManifest(
        name="paraxial-gaussian-optics",
        version="0.1.0",
        domain="optics",
        geometry="paraxial_ray",
        required_inputs=("q", "wavelength", "elements"),
        supported_features=("gaussian_beam", "paraxial_approximation", "ideal_thin_lens",
                            "homogeneous_free_space"),
        unsupported_features=("full_wave_maxwell", "aberrations", "apertures",
                              "polarization", "material_dispersion", "nonparaxial_fields"),
        input_units=(("q", "m"), ("wavelength", "m"), ("focal_length", "m"),
                     ("distance", "m"), ("ray_height", "m"), ("ray_angle", "rad")),
        output_units=(("waist_radius", "m"), ("wavefront_radius", "m"),
                      ("ray_height", "m"), ("ray_angle", "rad")),
        assumptions=("Scalar paraxial approximation.",
                     "Ideal thin lenses and homogeneous free-space propagation.",
                     "Gaussian beam in air; wavelength is vacuum wavelength."),
    )


class SolverCatalog:
    """Registry of solver manifests with duplicate-safe lookup and task matching."""

    def __init__(self) -> None:
        self._manifests: dict[str, SolverManifest] = {}

    def register(self, manifest: SolverManifest) -> None:
        if manifest.name in self._manifests:
            raise ValueError(f"solver manifest already registered: {manifest.name}")
        self._manifests[manifest.name] = manifest

    def get(self, name: str) -> SolverManifest:
        try:
            return self._manifests[name]
        except KeyError as exc:
            raise KeyError(f"unknown solver manifest: {name}") from exc

    def list_solvers(self) -> list[dict[str, str]]:
        return [
            {"name": item.name, "version": item.version, "domain": item.domain}
            for item in sorted(self._manifests.values(), key=lambda item: item.name)
        ]

    def compatible_solvers(self, request: SolverRequest) -> list[tuple[str, CompatibilityReport]]:
        """Return every registered solver's report, including incompatible results."""
        return [
            (manifest.name, check_solver_compatibility(manifest, request))
            for manifest in sorted(self._manifests.values(), key=lambda item: item.name)
        ]


def fdtd2d_tmz_manifest() -> SolverManifest:
    """Manifest for the homogeneous, lossless 2D TMz Yee solver."""
    return SolverManifest(
        name="fdtd2d-tmz-yee",
        version="0.1.0",
        domain="electromagnetics",
        geometry="2D_TM_z",
        required_inputs=("nx", "ny", "steps", "dx", "dy", "dt", "source_i", "source_j",
                         "source_amplitude", "source_center_time", "source_width"),
        supported_features=("homogeneous_medium", "lossless_medium", "pec_boundaries",
                            "mur1_approximate_absorbing_boundaries", "soft_gaussian_ez_source",
                            "source_free_initial_fields", "tmz_polarization"),
        unsupported_features=("3D_fields", "pml_absorbing_boundaries", "material_interfaces",
                              "conductivity", "dispersive_materials", "other_polarizations"),
        input_units=(("dx", "m"), ("dy", "m"), ("dt", "s"),
                     ("source_center_time", "s"), ("source_width", "s"),
                     ("source_amplitude", "V/m"), ("epsilon_r", "1"), ("mu_r", "1")),
        output_units=(("electric_z", "V/m"), ("magnetic_x", "A/m"),
                      ("magnetic_y", "A/m"), ("discrete_energy", "J/m")),
        assumptions=("Homogeneous isotropic lossless medium.",
                     "TMz polarization on a 2D Yee grid.",
                     "Boundary is either PEC or approximate first-order Mur-1; Mur corners are averaged.",
                     "Mur-1 is not a perfectly matched layer and may reflect oblique or broadband waves."),
    )
