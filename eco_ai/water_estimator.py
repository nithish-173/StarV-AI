"""Eco-AI operational water-footprint estimation.

Direct cooling water and indirect electricity-related water
are intentionally reported as separate quantities.
"""

import math
from datetime import datetime, timezone
from numbers import Real


VALID_COOLING_TYPES = {
    "unknown",
    "air_cooled_confirmed",
    "water_cooled_confirmed",
}

VALID_ELECTRICITY_SCOPES = {
    "unknown",
    "whole_device",
    "cpu_package",
}

VALID_DIRECT_WATER_PROVENANCE = {
    "measured",
    "estimated",
    "unspecified",
}


def _validate_optional_non_negative_number(value, name):
    """Reject invalid, non-finite, or negative numeric inputs."""
    if value is None:
        return

    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite, non-negative number.")

    try:
        valid = math.isfinite(value) and value >= 0
    except (TypeError, ValueError, OverflowError):
        valid = False

    if not valid:
        raise ValueError(f"{name} must be a finite, non-negative number.")


def estimate_water_footprint(
    electricity_kwh=None,
    electricity_water_intensity_l_per_kwh=None,
    cooling_type="unknown",
    direct_cooling_water_l=None,
    electricity_scope="unknown",
    direct_cooling_water_provenance="unspecified",
):
    """Estimate operational water footprint without inventing data."""

    if (
        not isinstance(cooling_type, str)
        or cooling_type not in VALID_COOLING_TYPES
    ):
        raise ValueError("Unsupported cooling_type.")

    if (
        not isinstance(electricity_scope, str)
        or electricity_scope not in VALID_ELECTRICITY_SCOPES
    ):
        raise ValueError("Unsupported electricity_scope.")

    if (
        not isinstance(direct_cooling_water_provenance, str)
        or direct_cooling_water_provenance
        not in VALID_DIRECT_WATER_PROVENANCE
    ):
        raise ValueError("Unsupported direct cooling water provenance.")

    _validate_optional_non_negative_number(
        electricity_kwh, "electricity_kwh"
    )
    _validate_optional_non_negative_number(
        electricity_water_intensity_l_per_kwh,
        "electricity_water_intensity_l_per_kwh",
    )
    _validate_optional_non_negative_number(
        direct_cooling_water_l, "direct_cooling_water_l"
    )

    if (
        direct_cooling_water_l is None
        and direct_cooling_water_provenance != "unspecified"
    ):
        raise ValueError(
            "Direct water provenance requires a water value."
        )

    if (
        electricity_kwh is not None
        and electricity_scope != "whole_device"
    ):
        indirect_water = None
        indirect_status = "unavailable_scope_not_whole_device"
    elif (
        electricity_kwh is not None
        and electricity_water_intensity_l_per_kwh is not None
    ):
        indirect_water = (
            electricity_kwh * electricity_water_intensity_l_per_kwh
        )
        indirect_status = "estimated"
    else:
        indirect_water = None
        indirect_status = "unavailable_missing_input"

    if direct_cooling_water_l is not None:
        direct_water = direct_cooling_water_l
        direct_status = "provided_measurement_or_estimate"
        direct_provenance = direct_cooling_water_provenance
    elif cooling_type == "air_cooled_confirmed":
        direct_water = 0.0
        direct_status = "zero_direct_cooling_water"
        direct_provenance = "derived_from_confirmed_air_cooling"
    elif cooling_type == "water_cooled_confirmed":
        direct_water = None
        direct_status = "unavailable_missing_water_measurement"
        direct_provenance = "unavailable"
    else:
        direct_water = None
        direct_status = "unknown_cooling_type"
        direct_provenance = "unavailable"

    total_water = (
        direct_water + indirect_water
        if direct_water is not None and indirect_water is not None
        else None
    )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "electricity": {
            "consumption_kwh": electricity_kwh,
            "scope": electricity_scope,
        },
        "direct_cooling_water": {
            "litres": direct_water,
            "status": direct_status,
            "cooling_type": cooling_type,
            "provenance": direct_provenance,
        },
        "indirect_electricity_water": {
            "litres": (
                round(indirect_water, 8)
                if indirect_water is not None else None
            ),
            "status": indirect_status,
            "intensity_l_per_kwh": electricity_water_intensity_l_per_kwh,
        },
        "total_operational_water_litres": (
            round(total_water, 8) if total_water is not None else None
        ),
        "manufacturing_water": {
            "status": "not_included",
            "litres": None,
        },
        "estimator_status": "success",
    }
