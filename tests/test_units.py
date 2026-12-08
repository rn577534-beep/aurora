import numpy as np
import pytest

from aurora.units import convert_value, get_unit, normalize_to_si


def test_converts_common_length_time_and_frequency_units_to_si():
    assert convert_value(12.5, from_unit="cm", to_unit="m") == pytest.approx(0.125)
    assert convert_value(3, from_unit="ms", to_unit="s") == pytest.approx(0.003)
    assert convert_value(2.4, from_unit="GHz", to_unit="Hz") == pytest.approx(2.4e9)


def test_normalizes_array_to_si_without_mutating_input():
    original = np.array([10.0, 20.0])
    result = normalize_to_si(original, unit="cm")
    np.testing.assert_allclose(result, [0.1, 0.2])
    np.testing.assert_array_equal(original, [10.0, 20.0])


def test_converts_compound_units_and_checks_dimensions():
    assert convert_value(2.0, from_unit="mV", to_unit="V") == pytest.approx(0.002)
    assert convert_value(4.0, from_unit="km", to_unit="m") == pytest.approx(4000.0)
    with pytest.raises(ValueError, match="incompatible"):
        convert_value(1.0, from_unit="m", to_unit="s")


def test_rejects_unknown_units_and_nonfinite_values():
    with pytest.raises(ValueError, match="unsupported"):
        get_unit("parsec")
    with pytest.raises(ValueError, match="finite"):
        convert_value(np.array([1.0, np.nan]), from_unit="m", to_unit="cm")


def test_normalization_of_compound_quantity_uses_coherent_si():
    assert normalize_to_si(25.0, unit="mV") == pytest.approx(0.025)
    assert normalize_to_si(2.0, unit="kHz") == pytest.approx(2000.0)

def test_converts_degrees_and_normalizes_velocity_to_si():
    assert convert_value(180.0, from_unit="deg", to_unit="rad") == pytest.approx(np.pi)
    assert normalize_to_si(72.0, unit="km") == pytest.approx(72000.0)
    assert normalize_to_si(12.0, unit="m/s") == pytest.approx(12.0)
    assert normalize_to_si(180.0, unit="deg") == pytest.approx(np.pi)

def test_converts_kilometres_per_hour_to_metres_per_second():
    assert convert_value(72.0, from_unit="km/h", to_unit="m/s") == pytest.approx(20.0)
    assert normalize_to_si(72.0, unit="km/h") == pytest.approx(20.0)


def test_all_seven_si_base_dimensions_are_supported():
    from aurora.constraints.dimensions import Dimension
    from aurora.units import get_unit, normalize_to_si

    assert get_unit("K").dimension == Dimension.base("temperature")
    assert get_unit("mol").dimension == Dimension.base("amount")
    assert get_unit("cd").dimension == Dimension.base("luminosity")
    assert normalize_to_si(298.15, unit="K") == pytest.approx(298.15)
    assert normalize_to_si(1.0, unit="mol") == pytest.approx(1.0)
    assert normalize_to_si(1.0, unit="cd") == pytest.approx(1.0)
