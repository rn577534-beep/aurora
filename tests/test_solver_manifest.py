import pytest

from aurora.engines.manifest import (
    SolverManifest,
    SolverRequest,
    check_solver_compatibility,
    fdtd1d_manifest,
    paraxial_optics_manifest,
)


def test_fdtd_manifest_accepts_supported_homogeneous_1d_request():
    report = check_solver_compatibility(
        fdtd1d_manifest(),
        SolverRequest(
            domain="electromagnetics",
            geometry="1D_transverse",
            required_features=("homogeneous_medium", "pec_boundaries"),
            required_inputs=("cells", "steps", "dx", "dt"),
            input_units=(("dx", "m"), ("dt", "s")),
        ),
    )
    assert report.compatible
    assert not report.errors
    assert report.warnings


def test_fdtd_manifest_rejects_3d_absorbing_boundary_request():
    report = check_solver_compatibility(
        fdtd1d_manifest(),
        SolverRequest(
            domain="electromagnetics",
            geometry="3D",
            required_features=("absorbing_boundaries",),
        ),
    )
    assert not report.compatible
    assert any("geometry mismatch" in item for item in report.errors)
    assert any("explicitly unsupported" in item for item in report.errors)


def test_optics_manifest_checks_domain_features_and_si_units():
    report = check_solver_compatibility(
        paraxial_optics_manifest(),
        SolverRequest(
            domain="optics",
            geometry="paraxial_ray",
            required_features=("gaussian_beam", "ideal_thin_lens"),
            required_inputs=("q", "wavelength"),
            input_units=(("q", "m"), ("wavelength", "nm")),
        ),
    )
    assert not report.compatible
    assert any("unit mismatch for wavelength" in item for item in report.errors)


def test_manifest_serialization_preserves_declared_units_and_limits():
    data = fdtd1d_manifest().to_dict()
    assert data["input_units"]["dx"] == "m"
    assert "absorbing_boundaries" in data["unsupported_features"]


def test_manifest_rejects_duplicate_unit_keys_and_empty_identity():
    with pytest.raises(ValueError, match="unique"):
        SolverManifest(
            name="x", version="1", domain="d", geometry="g",
            required_inputs=(), supported_features=(), unsupported_features=(),
            input_units=(("dx", "m"), ("dx", "cm")), output_units=(), assumptions=(),
        )
    with pytest.raises(ValueError, match="non-empty"):
        SolverManifest(
            name="", version="1", domain="d", geometry="g",
            required_inputs=(), supported_features=(), unsupported_features=(),
            input_units=(), output_units=(), assumptions=(),
        )


def test_unknown_required_feature_is_not_assumed_to_be_supported():
    report = check_solver_compatibility(
        fdtd1d_manifest(),
        SolverRequest(
            domain="electromagnetics", geometry="1D_transverse",
            required_features=("perfect_mirrors",),
        ),
    )
    assert not report.compatible
    assert any("not declared as supported" in item for item in report.errors)


def test_solver_catalog_registers_lists_and_matches_requests():
    from aurora.engines import SolverCatalog

    catalog = SolverCatalog()
    catalog.register(fdtd1d_manifest())
    catalog.register(paraxial_optics_manifest())
    assert [item["name"] for item in catalog.list_solvers()] == [
        "fdtd1d-yee", "paraxial-gaussian-optics"
    ]
    request = SolverRequest(
        domain="optics", geometry="paraxial_ray",
        required_features=("gaussian_beam",),
    )
    reports = catalog.compatible_solvers(request)
    compatible = [name for name, report in reports if report.compatible]
    assert compatible == ["paraxial-gaussian-optics"]


def test_solver_catalog_rejects_duplicates_and_unknown_names():
    from aurora.engines import SolverCatalog

    catalog = SolverCatalog()
    catalog.register(fdtd1d_manifest())
    with pytest.raises(ValueError, match="already registered"):
        catalog.register(fdtd1d_manifest())
    with pytest.raises(KeyError, match="unknown solver"):
        catalog.get("missing")

def test_2d_tmz_manifest_declares_only_its_supported_scope():
    from aurora.engines import fdtd2d_tmz_manifest

    manifest = fdtd2d_tmz_manifest()
    assert manifest.geometry == "2D_TM_z"
    report = check_solver_compatibility(
        manifest,
        SolverRequest(
            domain="electromagnetics",
            geometry="2D_TM_z",
            required_features=("tmz_polarization", "pec_boundaries"),
            input_units=(("dx", "m"), ("dy", "m"), ("dt", "s")),
        ),
    )
    assert report.compatible
    unsupported = check_solver_compatibility(
        manifest,
        SolverRequest(
            domain="electromagnetics",
            geometry="3D",
            required_features=("3D_fields",),
        ),
    )
    assert not unsupported.compatible
