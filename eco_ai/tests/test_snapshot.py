from unittest.mock import patch

import pytest

from eco_ai import snapshot


BATTERY_SUCCESS = {
    "monitor_status": "success",
    "battery_percent": 93,
    "capacity_retention_percent": 85.95,
}


def mock_recommendations():
    return {
        "status": "success",
        "recommendation_mode": "monitor_and_recommend",
        "recommendation_count": 0,
        "recommendations": [],
        "system_actions_executed": False,
    }


def setup_successful_collectors():
    return (
        patch(
            "eco_ai.snapshot.collect_system",
            return_value={"monitor_status": "success"},
        ),
        patch(
            "eco_ai.snapshot.collect_gpu_snapshot",
            return_value={"monitor_status": "success"},
        ),
        patch(
            "eco_ai.snapshot.collect_energy_snapshot",
            return_value={"monitor_status": "success"},
        ),
        patch(
            "eco_ai.snapshot.collect_battery_snapshot",
            return_value=BATTERY_SUCCESS.copy(),
        ),
        patch(
            "eco_ai.snapshot.estimate_water_footprint",
            return_value={"estimator_status": "success"},
        ),
        patch(
            "eco_ai.snapshot.generate_recommendations",
            return_value=mock_recommendations(),
        ),
    )


def test_complete_snapshot_success():
    patches = setup_successful_collectors()

    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        result = snapshot.collect_eco_snapshot()

    assert result["eco_ai_status"] == "success"
    assert all(
        status == "success"
        for status in result["integration_status"].values()
    )
    assert result["recommendation_report"]["system_actions_executed"] is False
    assert result["battery"]["battery_percent"] == 93
    assert result["integration_status"]["battery"] == "success"


def test_battery_collector_failure_is_isolated():
    patches = setup_successful_collectors()

    with (
        patches[0],
        patches[1],
        patches[2],
        patch(
            "eco_ai.snapshot.collect_battery_snapshot",
            side_effect=RuntimeError("Simulated battery failure"),
        ),
        patches[4],
        patches[5],
    ):
        result = snapshot.collect_eco_snapshot()

    assert result["eco_ai_status"] == "partial"
    assert result["battery"]["monitor_status"] == "error"
    assert result["integration_status"]["battery"] == "error"
    assert result["integration_status"]["system"] == "success"
    assert result["integration_status"]["gpu"] == "success"
    assert result["integration_status"]["energy"] == "success"
    assert result["integration_status"]["water"] == "success"
    assert result["integration_status"]["recommendations"] == "success"


def test_system_collector_failure_does_not_stop_other_collectors():
    patches = setup_successful_collectors()

    with (
        patch(
            "eco_ai.snapshot.collect_system",
            side_effect=RuntimeError("Simulated system failure"),
        ),
        patches[1],
        patches[2],
        patches[3],
        patches[4],
        patches[5],
    ):
        result = snapshot.collect_eco_snapshot()

    assert result["eco_ai_status"] == "partial"
    assert result["system"]["monitor_status"] == "error"
    assert result["integration_status"]["system"] == "error"
    assert result["integration_status"]["gpu"] == "success"
    assert result["integration_status"]["energy"] == "success"


def test_water_estimator_failure_is_isolated():
    patches = setup_successful_collectors()

    with (
        patches[0],
        patches[1],
        patches[2],
        patches[3],
        patch(
            "eco_ai.snapshot.estimate_water_footprint",
            side_effect=RuntimeError("Simulated water failure"),
        ),
        patches[5],
    ):
        result = snapshot.collect_eco_snapshot()

    assert result["eco_ai_status"] == "partial"
    assert result["water"]["estimator_status"] == "error"
    assert result["integration_status"]["water"] == "error"


def test_recommendation_failure_is_isolated():
    patches = setup_successful_collectors()

    with (
        patches[0],
        patches[1],
        patches[2],
        patches[3],
        patch(
            "eco_ai.snapshot.generate_recommendations",
            side_effect=RuntimeError("Simulated recommendation failure"),
        ),
    ):
        result = snapshot.collect_eco_snapshot()

    assert result["eco_ai_status"] == "partial"
    assert result["recommendation_report"]["status"] == "error"
    assert result["recommendation_report"]["system_actions_executed"] is False
    assert result["integration_status"]["recommendations"] == "error"


def test_snapshot_never_reports_automatic_actions():
    patches = setup_successful_collectors()

    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        result = snapshot.collect_eco_snapshot()

    assert result["recommendation_report"]["system_actions_executed"] is False

def test_successful_integrations_can_have_partial_measurement_completeness():
    patches = setup_successful_collectors()

    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        result = snapshot.collect_eco_snapshot()

    assert result["eco_ai_status"] == "success"
    assert result["measurement_completeness"]["status"] == "unavailable"

    assert "whole_device_energy" in (
        result["measurement_completeness"]["unavailable"]
    )
    assert "cpu_gpu_temperature" in (
        result["measurement_completeness"]["unavailable"]
    )


def test_measurement_completeness_detects_available_nested_cpu_and_ram():
    report = {
        "system": {
            "cpu": {"usage_percent": 25.0},
            "memory": {"usage_percent": 60.0},
        },
        "gpu": {
            "active_engine_count": 0,
            "total_gpu_utilization_available": False,
        },
        "energy": {
            "measurement_scope": "CPU package only",
            "average_package_power_w": 4.5,
            "total_laptop_energy_measured": False,
        },
        "battery": {
            "remaining_capacity_mwh": 25000,
            "charge_rate_w": None,
            "discharge_rate_w": 8.5,
            "discharge_rate_confidence": "calculated_from_assumed_unit",
        },
        "water": {
            "direct_cooling_water": {"litres": None},
            "indirect_electricity_water": {"litres": None},
        },
    }

    result = snapshot._measurement_completeness(report)

    assert result["status"] == "partial"
    assert "cpu_and_ram_telemetry" in result["available"]
    assert "gpu_engine_telemetry" in result["available"]
    assert "cpu_package_energy" in result["available"]
    assert "battery_remaining_capacity" in result["available"]
    assert "battery_discharge_rate" in result["available"]

    assert "whole_device_energy" in result["unavailable"]
    assert "cpu_gpu_temperature" in result["unavailable"]
    assert "direct_cooling_water" in result["unavailable"]
    assert "indirect_electricity_water" in result["unavailable"]

    assert any("assumed, unverified mW unit" in item for item in result["limitations"])


def test_measurement_completeness_reports_unavailable_when_no_readings_exist():
    report = {
        "system": {},
        "gpu": {},
        "energy": {},
        "battery": {},
        "water": {},
    }

    result = snapshot._measurement_completeness(report)

    assert result["status"] == "unavailable"
    assert result["available"] == []
    assert len(result["unavailable"]) > 0


def test_zero_gpu_engine_count_is_valid_measurement():
    report = {
        "system": {
            "cpu": {"usage_percent": 10.0},
            "memory": {"usage_percent": 50.0},
        },
        "gpu": {
            "active_engine_count": 0,
            "total_gpu_utilization_available": False,
        },
        "energy": {},
        "battery": {},
        "water": {},
    }

    result = snapshot._measurement_completeness(report)

    assert "gpu_engine_telemetry" in result["available"]
    assert "gpu_engine_telemetry" not in result["unavailable"]
