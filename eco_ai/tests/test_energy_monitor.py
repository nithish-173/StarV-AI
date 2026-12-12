import json
import subprocess
from unittest.mock import patch, Mock

import pytest

from eco_ai import energy_monitor


def make_energy_samples(first_energy=100000000000,
                        last_energy=200000000000,
                        first_time="2026-11-12T07:00:00+00:00",
                        last_time="2026-11-12T07:00:05+00:00"):
    return json.dumps([
        {
            "timestamp_utc": first_time,
            "energy_pwh": first_energy,
            "power_raw_mw": 7000,
        },
        {
            "timestamp_utc": last_time,
            "energy_pwh": last_energy,
            "power_raw_mw": 7000,
        },
    ])


def mock_process(output, returncode=0, stderr=""):
    return Mock(
        stdout=output,
        stderr=stderr,
        returncode=returncode,
    )


@patch("eco_ai.energy_monitor.subprocess.run")
@patch("eco_ai.energy_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.energy_monitor.platform.system", return_value="Windows")
def test_energy_samples_are_calculated(mock_platform, mock_which, mock_run):
    mock_run.return_value = mock_process(make_energy_samples())

    result = energy_monitor.collect_energy_snapshot()

    assert result["monitor_status"] == "success"
    assert result["measurement_source"] == "Intel RAPL"
    assert result["measurement_scope"] == "CPU package only"
    assert result["total_laptop_energy_measured"] is False
    assert result["energy_consumed_joules"] == 360.0


@patch("eco_ai.energy_monitor.platform.system", return_value="Linux")
def test_non_windows_platform_returns_unavailable(mock_platform):
    result = energy_monitor.collect_energy_snapshot()

    assert result["monitor_status"] == "unavailable"


@patch("eco_ai.energy_monitor.platform.system", return_value="Windows")
def test_invalid_timeout_is_rejected(mock_platform):
    with pytest.raises(ValueError):
        energy_monitor.collect_energy_snapshot(timeout=0)


@patch("eco_ai.energy_monitor.platform.system", return_value="Windows")
@patch("eco_ai.energy_monitor.shutil.which", return_value=None)
def test_missing_powershell_returns_unavailable(mock_which, mock_platform):
    result = energy_monitor.collect_energy_snapshot()

    assert result["monitor_status"] == "unavailable"


@patch("eco_ai.energy_monitor.subprocess.run")
@patch("eco_ai.energy_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.energy_monitor.platform.system", return_value="Windows")
def test_counter_failure_returns_error(mock_platform, mock_which, mock_run):
    mock_run.return_value = mock_process(
        "",
        returncode=1,
        stderr="Counter unavailable",
    )

    result = energy_monitor.collect_energy_snapshot()

    assert result["monitor_status"] == "error"
    assert "Counter unavailable" in result["reason"]


@patch("eco_ai.energy_monitor.subprocess.run")
@patch("eco_ai.energy_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.energy_monitor.platform.system", return_value="Windows")
def test_timeout_returns_error(mock_platform, mock_which, mock_run):
    mock_run.side_effect = subprocess.TimeoutExpired(
        cmd="powershell.exe",
        timeout=8,
    )

    result = energy_monitor.collect_energy_snapshot()

    assert result["monitor_status"] == "error"
    assert "timed out" in result["reason"]


@patch("eco_ai.energy_monitor.subprocess.run")
@patch("eco_ai.energy_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.energy_monitor.platform.system", return_value="Windows")
def test_energy_counter_decrease_returns_error(
    mock_platform, mock_which, mock_run
):
    mock_run.return_value = mock_process(
        make_energy_samples(
            first_energy=200000000000,
            last_energy=100000000000,
        )
    )

    result = energy_monitor.collect_energy_snapshot()

    assert result["monitor_status"] == "error"
    assert "counter decreased" in result["reason"]


@patch("eco_ai.energy_monitor.subprocess.run")
@patch("eco_ai.energy_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.energy_monitor.platform.system", return_value="Windows")
def test_invalid_sampling_interval_returns_error(
    mock_platform, mock_which, mock_run
):
    mock_run.return_value = mock_process(
        make_energy_samples(
            first_time="2026-11-12T07:00:05+00:00",
            last_time="2026-11-12T07:00:05+00:00",
        )
    )

    result = energy_monitor.collect_energy_snapshot()

    assert result["monitor_status"] == "error"
    assert "Invalid sampling interval" in result["reason"]


@patch("eco_ai.energy_monitor.subprocess.run")
@patch("eco_ai.energy_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.energy_monitor.platform.system", return_value="Windows")
def test_wrong_sample_count_returns_error(
    mock_platform, mock_which, mock_run
):
    mock_run.return_value = mock_process(json.dumps([
        {
            "timestamp_utc": "2026-11-12T07:00:00+00:00",
            "energy_pwh": 100000000000,
            "power_raw_mw": 7000,
        }
    ]))

    result = energy_monitor.collect_energy_snapshot()

    assert result["monitor_status"] == "error"
    assert "Exactly two" in result["reason"]


@patch("eco_ai.energy_monitor.subprocess.run")
@patch("eco_ai.energy_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.energy_monitor.platform.system", return_value="Windows")
def test_malformed_json_returns_error(
    mock_platform, mock_which, mock_run
):
    mock_run.return_value = mock_process("{invalid json")

    result = energy_monitor.collect_energy_snapshot()

    assert result["monitor_status"] == "error"