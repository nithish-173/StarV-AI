import json
import subprocess
from unittest.mock import patch, Mock

import pytest

from eco_ai import gpu_monitor


def mock_gpu_process(output, returncode=0):
    return Mock(
        stdout=output,
        stderr="",
        returncode=returncode,
    )


@patch("eco_ai.gpu_monitor.subprocess.run")
@patch("eco_ai.gpu_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.gpu_monitor.platform.system", return_value="Windows")
def test_gpu_samples_are_parsed(mock_platform, mock_which, mock_run):
    mock_run.return_value = mock_gpu_process(json.dumps([
        {"instance_name": "gpu_0_3d", "utilization_percent": 25.5},
        {"instance_name": "gpu_0_copy", "utilization_percent": 10.0},
    ]))

    result = gpu_monitor.collect_gpu_snapshot()

    assert result["monitor_status"] == "success"
    assert result["active_engine_count"] == 2
    assert result["highest_engine_utilization_percent"] == 25.5
    assert result["total_gpu_utilization_available"] is False


@patch("eco_ai.gpu_monitor.subprocess.run")
@patch("eco_ai.gpu_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.gpu_monitor.platform.system", return_value="Windows")
def test_empty_gpu_samples(mock_platform, mock_which, mock_run):
    mock_run.return_value = mock_gpu_process("")

    result = gpu_monitor.collect_gpu_snapshot()

    assert result["active_engine_count"] == 0
    assert result["highest_engine_utilization_percent"] is None


@patch("eco_ai.gpu_monitor.platform.system", return_value="Linux")
def test_non_windows_platform_is_rejected(mock_platform):
    with pytest.raises(RuntimeError):
        gpu_monitor.collect_gpu_snapshot()


@patch("eco_ai.gpu_monitor.platform.system", return_value="Windows")
def test_invalid_timeout_is_rejected(mock_platform):
    with pytest.raises(ValueError):
        gpu_monitor.collect_gpu_snapshot(timeout=0)


@patch("eco_ai.gpu_monitor.platform.system", return_value="Windows")
@patch("eco_ai.gpu_monitor.shutil.which", return_value=None)
def test_missing_powershell_is_rejected(mock_which, mock_platform):
    with pytest.raises(RuntimeError):
        gpu_monitor.collect_gpu_snapshot()


@patch("eco_ai.gpu_monitor.subprocess.run")
@patch("eco_ai.gpu_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.gpu_monitor.platform.system", return_value="Windows")
def test_gpu_counter_failure_is_rejected(mock_platform, mock_which, mock_run):
    mock_run.return_value = mock_gpu_process(
        "",
        returncode=1,
    )
    mock_run.return_value.stderr = "Counter unavailable"

    with pytest.raises(RuntimeError, match="GPU counter query failed"):
        gpu_monitor.collect_gpu_snapshot()


@patch("eco_ai.gpu_monitor.subprocess.run")
@patch("eco_ai.gpu_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.gpu_monitor.platform.system", return_value="Windows")
def test_gpu_timeout_is_propagated(mock_platform, mock_which, mock_run):
    mock_run.side_effect = subprocess.TimeoutExpired(
        cmd="powershell.exe",
        timeout=8,
    )

    with pytest.raises(subprocess.TimeoutExpired):
        gpu_monitor.collect_gpu_snapshot()


@patch("eco_ai.gpu_monitor.subprocess.run")
@patch("eco_ai.gpu_monitor.shutil.which", return_value="powershell.exe")
@patch("eco_ai.gpu_monitor.platform.system", return_value="Windows")
def test_invalid_json_is_rejected(mock_platform, mock_which, mock_run):
    mock_run.return_value = mock_gpu_process("{invalid json")

    with pytest.raises(json.JSONDecodeError):
        gpu_monitor.collect_gpu_snapshot()