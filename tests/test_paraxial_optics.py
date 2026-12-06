import pytest

from aurora.optics import (
    ABCDMatrix,
    GaussianBeamState,
    ParaxialOpticsEngine,
    ParaxialOpticsInput,
    free_space,
    thin_lens,
)


def test_free_space_propagates_ray_and_gaussian_beam():
    matrix = free_space(0.5)
    assert matrix.propagate_ray(0.01, 0.02) == pytest.approx((0.02, 0.02))
    beam = GaussianBeamState(1j * 0.2, 1064e-9)
    output = beam.through(matrix)
    assert output.q.real == pytest.approx(0.5)
    assert output.q.imag == pytest.approx(0.2)
    assert output.waist_radius > 0


def test_thin_lens_transforms_collimated_ray_and_beam():
    lens = thin_lens(0.1)
    assert lens.propagate_ray(0.01, 0.0) == pytest.approx((0.01, -0.1))
    beam = GaussianBeamState(1j * 0.01, 532e-9)
    transformed = beam.through(lens)
    assert transformed.q.imag > 0


def test_engine_composes_elements_in_traversal_order():
    engine = ParaxialOpticsEngine()
    beam = GaussianBeamState(1j * 0.03, 633e-9)
    payload = ParaxialOpticsInput(beam, (free_space(0.2), thin_lens(0.1)))
    result = engine.run(payload)
    expected = thin_lens(0.1) @ free_space(0.2)
    assert result.system == expected
    assert result.element_count == 2
    assert result.beam.q == pytest.approx(expected.transform_q(beam.q))
    assert "paraxial" in " ".join(result.assumptions).lower()


@pytest.mark.parametrize(
    "factory,value",
    [(free_space, -1.0), (thin_lens, 0.0)],
)
def test_invalid_optical_element_parameters_rejected(factory, value):
    with pytest.raises(ValueError):
        factory(value)


def test_invalid_abcd_matrix_and_nonphysical_q_rejected():
    with pytest.raises(ValueError, match="determinant"):
        ABCDMatrix(1, 2, 3, 4)
    with pytest.raises(ValueError, match="positive imaginary"):
        GaussianBeamState(1 + 0j, 500e-9)


def test_engine_rejects_untyped_element_sequence():
    engine = ParaxialOpticsEngine()
    payload = ParaxialOpticsInput(GaussianBeamState(1j, 500e-9), (object(),))
    with pytest.raises(ValueError, match="ABCDMatrix"):
        engine.run(payload)


def test_gaussian_beam_radius_matches_rayleigh_range_formula():
    import numpy as np

    wavelength = 1064e-9
    rayleigh_range = 0.025
    waist_radius = np.sqrt(wavelength * rayleigh_range / np.pi)
    beam = GaussianBeamState(1j * rayleigh_range, wavelength)
    assert beam.waist_radius == pytest.approx(waist_radius)
    distance = 0.04
    propagated = beam.through(free_space(distance))
    expected_radius = waist_radius * np.sqrt(
        1.0 + (distance / rayleigh_range) ** 2
    )
    assert propagated.waist_radius == pytest.approx(expected_radius)
    expected_curvature = distance * (
        1.0 + (rayleigh_range / distance) ** 2
    )
    assert propagated.wavefront_radius == pytest.approx(expected_curvature)


def test_abcd_composition_preserves_unit_determinant():
    system = thin_lens(0.08) @ free_space(0.12) @ thin_lens(-0.2)
    determinant = system.a * system.d - system.b * system.c
    assert determinant == pytest.approx(1.0, abs=1e-12)
