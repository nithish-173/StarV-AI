import json
import subprocess
from unittest.mock import Mock, patch

import pytest

from eco_ai import battery_monitor


def make_battery_data(**overrides):
    data = {
        "battery_active": True,
        "power_online": True,
        "charging": True,
        "discharging": False,
        "critical": False,
        "remaining_capacity_mwh": 30520,
        "charge_rate_mw": 5607,
        "discharge_rate_mw": 0,
        "voltage_mv": 8680,
        "full_charge_capacity_mwh": 32660,
        "cycle_count": 508,
        "battery_percent": 93,
    }
    data.update(overrides)
    return json.dumps(data)


def mock_process(output, returncode=0, stderr=""):
    return Mock(
        stdout=output,
        stderr=stderr,
        returncode=returncode,
    )


@patch("eco_ai.battery_monitor.subprocess.run")
@patch("eco_ai.battery_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.battery_monitor.platform.system", return_value="Windows")
def test_battery_snapshot_calculates_capacity_and_power(
    mock_platform, mock_which, mock_run
):
    mock_run.return_value = mock_process(make_battery_data())

    result = battery_monitor.collect_battery_snapshot(
        design_capacity_mwh=38000
    )

    assert result["monitor_status"] == "success"
    assert result["battery_percent"] == 93
    assert result["remaining_capacity_mwh"] == 30520
    assert result["full_charge_capacity_mwh"] == 32660
    assert result["cycle_count"] == 508
    assert result["capacity_retention_percent"] == 85.95
    assert result["remaining_capacity_percent_of_full_charge"] == 93.45
    assert result["charge_rate_w"] == 5.607
    assert result["power_measurement_scope"] == "battery side only"
    assert result["whole_device_power_measured"] is False


@patch("eco_ai.battery_monitor.platform.system", return_value="Linux")
def test_non_windows_platform_returns_unavailable(mock_platform):
    result = battery_monitor.collect_battery_snapshot()

    assert result["monitor_status"] == "unavailable"
    assert result["whole_device_power_measured"] is False


@patch("eco_ai.battery_monitor.platform.system", return_value="Windows")
@patch("eco_ai.battery_monitor.shutil.which", return_value=None)
def test_missing_powershell_returns_unavailable(mock_which, mock_platform):
    result = battery_monitor.collect_battery_snapshot()

    assert result["monitor_status"] == "unavailable"


@patch("eco_ai.battery_monitor.subprocess.run")
@patch("eco_ai.battery_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.battery_monitor.platform.system", return_value="Windows")
def test_wmi_failure_returns_error(mock_platform, mock_which, mock_run):
    mock_run.return_value = mock_process(
        "",
        returncode=1,
        stderr="WMI query failed",
    )

    result = battery_monitor.collect_battery_snapshot()

    assert result["monitor_status"] == "error"
    assert "WMI query failed" in result["reason"]


@patch("eco_ai.battery_monitor.subprocess.run")
@patch("eco_ai.battery_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.battery_monitor.platform.system", return_value="Windows")
def test_timeout_returns_error(mock_platform, mock_which, mock_run):
    mock_run.side_effect = subprocess.TimeoutExpired(
        cmd="powershell.exe",
        timeout=8,
    )

    result = battery_monitor.collect_battery_snapshot()

    assert result["monitor_status"] == "error"
    assert "timed out" in result["reason"]


@patch("eco_ai.battery_monitor.subprocess.run")
@patch("eco_ai.battery_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.battery_monitor.platform.system", return_value="Windows")
def test_malformed_json_returns_error(mock_platform, mock_which, mock_run):
    mock_run.return_value = mock_process("{invalid json")

    result = battery_monitor.collect_battery_snapshot()

    assert result["monitor_status"] == "error"


@patch("eco_ai.battery_monitor.subprocess.run")
@patch("eco_ai.battery_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.battery_monitor.platform.system", return_value="Windows")
def test_empty_output_returns_error(mock_platform, mock_which, mock_run):
    mock_run.return_value = mock_process("")

    result = battery_monitor.collect_battery_snapshot()

    assert result["monitor_status"] == "error"
    assert "empty output" in result["reason"]


@patch("eco_ai.battery_monitor.platform.system", return_value="Windows")
def test_invalid_timeout_is_rejected(mock_platform):
    with pytest.raises(ValueError):
        battery_monitor.collect_battery_snapshot(timeout=0)


@pytest.mark.parametrize("value", [-1, 0, True, float("inf"), "38000"])
def test_invalid_design_capacity_is_rejected(value):
    with pytest.raises(ValueError):
        battery_monitor.collect_battery_snapshot(
            design_capacity_mwh=value
        )


@patch("eco_ai.battery_monitor.subprocess.run")
@patch("eco_ai.battery_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.battery_monitor.platform.system", return_value="Windows")
def test_missing_optional_telemetry_returns_partial(
    mock_platform, mock_which, mock_run
):
    mock_run.return_value = mock_process(
        make_battery_data(
            full_charge_capacity_mwh=None,
            cycle_count=None,
        )
    )

    result = battery_monitor.collect_battery_snapshot(
        design_capacity_mwh=38000
    )

    assert result["monitor_status"] == "partial"
    assert result["capacity_retention_percent"] is None
    assert result["cycle_count_confidence"] == "unavailable"
    assert result["full_charge_capacity_confidence"] == "unavailable"
    assert result["whole_device_power_measured"] is False


@patch("eco_ai.battery_monitor.subprocess.run")
@patch("eco_ai.battery_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.battery_monitor.platform.system", return_value="Windows")
def test_design_capacity_is_optional(
    mock_platform, mock_which, mock_run
):
    mock_run.return_value = mock_process(make_battery_data())

    result = battery_monitor.collect_battery_snapshot()

    assert result["monitor_status"] == "success"
    assert result["design_capacity_mwh"] is None
    assert result["capacity_retention_percent"] is None
    assert result["capacity_retention_confidence"] == "unavailable"


@patch("eco_ai.battery_monitor.subprocess.run")
@patch("eco_ai.battery_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.battery_monitor.platform.system", return_value="Windows")
def test_battery_rate_metadata_discloses_assumed_units(
    mock_platform, mock_which, mock_run
):
    mock_run.return_value = mock_process(make_battery_data())

    result = battery_monitor.collect_battery_snapshot()

    assert result["charge_rate_source"] == "Windows WMI BatteryStatus"
    assert result["charge_rate_raw_unit"] == "mW (assumed, unverified)"
    assert result["charge_rate_confidence"] == "calculated_from_assumed_unit"

    assert result["discharge_rate_source"] == "Windows WMI BatteryStatus"
    assert result["discharge_rate_raw_unit"] == "mW (assumed, unverified)"
    assert result["discharge_rate_confidence"] == "calculated_from_assumed_unit"


@patch("eco_ai.battery_monitor.subprocess.run")
@patch("eco_ai.battery_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.battery_monitor.platform.system", return_value="Windows")
def test_unavailable_battery_rates_have_unavailable_confidence(
    mock_platform, mock_which, mock_run
):
    mock_run.return_value = mock_process(
        make_battery_data(
            charge_rate_mw=None,
            discharge_rate_mw=None,
        )
    )

    result = battery_monitor.collect_battery_snapshot()

    assert result["charge_rate_w"] is None
    assert result["discharge_rate_w"] is None
    assert result["charge_rate_confidence"] == "unavailable"
    assert result["discharge_rate_confidence"] == "unavailable"


@patch("eco_ai.battery_monitor.subprocess.run")
@patch("eco_ai.battery_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.battery_monitor.platform.system", return_value="Windows")
def test_cumulative_battery_energy_estimation_remains_disabled(
    mock_platform, mock_which, mock_run
):
    mock_run.return_value = mock_process(make_battery_data())

    result = battery_monitor.collect_battery_snapshot()

    assert result["cumulative_battery_energy_estimation"] == "disabled"
    assert "did not consistently agree" in (
        result["cumulative_battery_energy_reason"]
    )
    assert result["whole_device_power_measured"] is False
    assert result["power_measurement_scope"] == "battery side only"
