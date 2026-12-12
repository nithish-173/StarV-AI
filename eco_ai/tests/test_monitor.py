from types import SimpleNamespace
from unittest.mock import patch

import pytest

from eco_ai import monitor


@patch("eco_ai.monitor.psutil.sensors_battery", return_value=None)
@patch("eco_ai.monitor.psutil.virtual_memory")
@patch("eco_ai.monitor.psutil.cpu_count", return_value=8)
@patch("eco_ai.monitor.psutil.cpu_percent", return_value=35.5)
def test_system_snapshot_without_battery(
    mock_cpu, mock_cores, mock_memory, mock_battery
):
    mock_memory.return_value = SimpleNamespace(
        total=8_000_000_000,
        available=2_000_000_000,
        used=6_000_000_000,
        percent=75.0,
    )

    result = monitor.collect_snapshot(cpu_interval=0)

    assert result["monitor_status"] == "success"
    assert result["cpu"]["usage_percent"] == 35.5
    assert result["cpu"]["logical_cores"] == 8
    assert result["memory"]["usage_percent"] == 75.0
    assert result["battery"] is None


@patch("eco_ai.monitor.psutil.sensors_battery")
@patch("eco_ai.monitor.psutil.virtual_memory")
@patch("eco_ai.monitor.psutil.cpu_count", return_value=8)
@patch("eco_ai.monitor.psutil.cpu_percent", return_value=20.0)
def test_system_snapshot_with_battery(
    mock_cpu, mock_cores, mock_memory, mock_battery
):
    mock_memory.return_value = SimpleNamespace(
        total=8_000_000_000,
        available=4_000_000_000,
        used=4_000_000_000,
        percent=50.0,
    )

    mock_battery.return_value = SimpleNamespace(
        percent=80,
        power_plugged=True,
        secsleft=-1,
    )

    result = monitor.collect_snapshot(cpu_interval=0)

    assert result["battery"]["percent"] == 80
    assert result["battery"]["plugged_in"] is True
    assert result["battery"]["seconds_remaining"] is None


@patch("eco_ai.monitor.psutil.sensors_battery", return_value=None)
@patch("eco_ai.monitor.psutil.virtual_memory")
@patch("eco_ai.monitor.psutil.cpu_count", return_value=8)
@patch("eco_ai.monitor.psutil.cpu_percent", return_value=10.0)
def test_memory_fields_are_preserved(
    mock_cpu, mock_cores, mock_memory, mock_battery
):
    mock_memory.return_value = SimpleNamespace(
        total=1000,
        available=400,
        used=600,
        percent=60.0,
    )

    result = monitor.collect_snapshot(cpu_interval=0)

    assert result["memory"]["total_bytes"] == 1000
    assert result["memory"]["available_bytes"] == 400
    assert result["memory"]["used_bytes"] == 600
    assert result["memory"]["usage_percent"] == 60.0


def test_negative_cpu_interval_is_rejected():
    with pytest.raises(ValueError):
        monitor.collect_snapshot(cpu_interval=-1)


@patch("eco_ai.monitor.psutil.sensors_battery", return_value=None)
@patch("eco_ai.monitor.psutil.virtual_memory")
@patch("eco_ai.monitor.psutil.cpu_count", return_value=8)
@patch("eco_ai.monitor.psutil.cpu_percent", return_value=0.0)
def test_zero_cpu_interval_is_allowed(
    mock_cpu, mock_cores, mock_memory, mock_battery
):
    mock_memory.return_value = SimpleNamespace(
        total=1000,
        available=500,
        used=500,
        percent=50.0,
    )

    result = monitor.collect_snapshot(cpu_interval=0)

    assert result["monitor_status"] == "success"