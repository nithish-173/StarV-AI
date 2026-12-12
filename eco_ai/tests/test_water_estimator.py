import pytest

from eco_ai.water_estimator import estimate_water_footprint


def test_unknown_cooling_remains_unknown():
    result = estimate_water_footprint()

    assert result["direct_cooling_water"]["litres"] is None
    assert result["total_operational_water_litres"] is None


def test_confirmed_air_cooling_has_zero_direct_water():
    result = estimate_water_footprint(
        cooling_type="air_cooled_confirmed"
    )

    assert result["direct_cooling_water"]["litres"] == 0.0
    assert result["direct_cooling_water"]["status"] == (
        "zero_direct_cooling_water"
    )


def test_indirect_water_calculation():
    result = estimate_water_footprint(
        electricity_kwh=0.5,
        electricity_water_intensity_l_per_kwh=1.5,
        cooling_type="air_cooled_confirmed",
        electricity_scope="whole_device",
    )

    assert result["indirect_electricity_water"]["litres"] == 0.75
    assert result["total_operational_water_litres"] == 0.75


def test_cpu_package_energy_is_not_whole_device_energy():
    result = estimate_water_footprint(
        electricity_kwh=0.01,
        electricity_water_intensity_l_per_kwh=1.5,
        cooling_type="air_cooled_confirmed",
        electricity_scope="cpu_package",
    )

    assert result["indirect_electricity_water"]["litres"] is None
    assert result["total_operational_water_litres"] is None


def test_water_cooled_system_without_measurement():
    result = estimate_water_footprint(
        cooling_type="water_cooled_confirmed"
    )

    assert result["direct_cooling_water"]["litres"] is None
    assert result["direct_cooling_water"]["status"] == (
        "unavailable_missing_water_measurement"
    )


def test_manufacturing_water_is_not_included():
    result = estimate_water_footprint()

    assert result["manufacturing_water"]["litres"] is None
    assert result["manufacturing_water"]["status"] == "not_included"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"electricity_kwh": -1},
        {"electricity_water_intensity_l_per_kwh": -1},
        {"direct_cooling_water_l": -1},
        {"cooling_type": "unknown_type"},
    ],
)
def test_invalid_inputs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        estimate_water_footprint(**kwargs)

@pytest.mark.parametrize(
    "field,value",
    [
        ("electricity_kwh", float("nan")),
        ("electricity_kwh", float("inf")),
        ("electricity_kwh", float("-inf")),
        ("electricity_kwh", True),
        ("electricity_kwh", False),
        ("electricity_kwh", "0.5"),
        ("electricity_kwh", 1 + 2j),
        ("electricity_water_intensity_l_per_kwh", float("nan")),
        ("electricity_water_intensity_l_per_kwh", float("inf")),
        ("electricity_water_intensity_l_per_kwh", True),
        ("electricity_water_intensity_l_per_kwh", "1.5"),
        ("direct_cooling_water_l", float("nan")),
        ("direct_cooling_water_l", float("inf")),
        ("direct_cooling_water_l", False),
        ("direct_cooling_water_l", "2.0"),
    ],
)
def test_non_finite_and_non_numeric_values_are_rejected(field, value):
    with pytest.raises(ValueError):
        estimate_water_footprint(**{field: value})


@pytest.mark.parametrize(
    "scope",
    [
        "battery_side",
        "cpu",
        "",
        None,
        True,
    ],
)
def test_invalid_electricity_scope_is_rejected(scope):
    with pytest.raises(ValueError):
        estimate_water_footprint(electricity_scope=scope)


@pytest.mark.parametrize(
    "cooling_type",
    [
        "",
        None,
        True,
        "liquid",
    ],
)
def test_invalid_cooling_type_values_are_rejected(cooling_type):
    with pytest.raises(ValueError):
        estimate_water_footprint(cooling_type=cooling_type)



@pytest.mark.parametrize(
    "provenance",
    ["measured", "estimated", "unspecified"],
)
def test_direct_water_provenance_is_reported(provenance):
    result = estimate_water_footprint(
        direct_cooling_water_l=2.5,
        direct_cooling_water_provenance=provenance,
    )

    assert result["direct_cooling_water"]["litres"] == 2.5
    assert result["direct_cooling_water"]["provenance"] == provenance
    assert result["direct_cooling_water"]["status"] == (
        "provided_measurement_or_estimate"
    )


def test_confirmed_air_cooling_provenance_is_derived():
    result = estimate_water_footprint(
        cooling_type="air_cooled_confirmed"
    )

    assert result["direct_cooling_water"]["provenance"] == (
        "derived_from_confirmed_air_cooling"
    )


@pytest.mark.parametrize(
    "cooling_type,expected_provenance",
    [
        ("unknown", "unavailable"),
        ("water_cooled_confirmed", "unavailable"),
    ],
)
def test_missing_direct_water_has_unavailable_provenance(
    cooling_type,
    expected_provenance,
):
    result = estimate_water_footprint(cooling_type=cooling_type)

    assert result["direct_cooling_water"]["litres"] is None
    assert result["direct_cooling_water"]["provenance"] == (
        expected_provenance
    )


@pytest.mark.parametrize(
    "provenance",
    ["", None, True, "measured_or_guessed", "calculated"],
)
def test_invalid_direct_water_provenance_is_rejected(provenance):
    with pytest.raises(ValueError):
        estimate_water_footprint(
            direct_cooling_water_provenance=provenance
        )


@pytest.mark.parametrize("provenance", ["measured", "estimated"])
def test_provenance_requires_direct_water_value(provenance):
    with pytest.raises(ValueError):
        estimate_water_footprint(
            direct_cooling_water_provenance=provenance
        )
