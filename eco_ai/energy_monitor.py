"""Read-only Intel RAPL CPU package energy monitoring for Windows."""

import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone


POWERSHELL_SCRIPT = r"""
$paths = @(
    '\Energy Meter(rapl_package0_pkg)\Energy',
    '\Energy Meter(rapl_package0_pkg)\Power'
)

$samples = Get-Counter -Counter $paths `
    -SampleInterval 1 `
    -MaxSamples 2 `
    -ErrorAction Stop

$rows = @(
    foreach ($sample in $samples) {
        $energy = $sample.CounterSamples |
            Where-Object { $_.Path -match '\\Energy$' } |
            Select-Object -First 1

        $power = $sample.CounterSamples |
            Where-Object { $_.Path -match '\\Power$' } |
            Select-Object -First 1

        if ($null -eq $energy -or $null -eq $power) {
            throw "Required RAPL counters were not returned."
        }

        [PSCustomObject]@{
            timestamp_utc = $sample.Timestamp.ToUniversalTime().ToString("o")
            energy_pwh = [double]$energy.CookedValue
            power_raw_mw = [double]$power.CookedValue
        }
    }
)

ConvertTo-Json -InputObject $rows -Compress
"""


def collect_energy_snapshot(timeout=8):
    """Measure CPU package energy over a short sampling interval."""

    if platform.system() != "Windows":
        return {
            "monitor_status": "unavailable",
            "reason": "Windows RAPL monitoring is required.",
        }

    if timeout <= 0:
        raise ValueError("timeout must be greater than zero")

    powershell = shutil.which("powershell.exe")

    if powershell is None:
        return {
            "monitor_status": "unavailable",
            "reason": "PowerShell executable not found.",
        }

    try:
        result = subprocess.run(
            [
                powershell,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                POWERSHELL_SCRIPT,
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip()[:500])

        parsed = json.loads(result.stdout.strip())
        samples = parsed if isinstance(parsed, list) else [parsed]

        if len(samples) != 2:
            raise RuntimeError("Exactly two energy samples are required.")

        first, last = samples

        start = datetime.fromisoformat(first["timestamp_utc"])
        end = datetime.fromisoformat(last["timestamp_utc"])

        elapsed_seconds = (end - start).total_seconds()

        if elapsed_seconds <= 0:
            raise RuntimeError("Invalid sampling interval.")

        energy_delta_pwh = (
            last["energy_pwh"] - first["energy_pwh"]
        )

        if energy_delta_pwh < 0:
            raise RuntimeError(
                "Energy counter decreased; possible reset or rollover."
            )

        # 1 pWh = 3.6e-9 joules.
        energy_joules = energy_delta_pwh * 3.6e-9

        # 1 pWh = 1e-12 Wh.
        energy_wh = energy_delta_pwh * 1e-12

        average_power_w = energy_joules / elapsed_seconds

        # The observed Windows RAPL Power counter is in milliwatts.
        reported_power_w = last["power_raw_mw"] / 1000.0

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "measurement_source": "Intel RAPL",
            "measurement_scope": "CPU package only",
            "interval_seconds": round(elapsed_seconds, 3),
            "energy_delta_pwh": energy_delta_pwh,
            "energy_consumed_joules": round(energy_joules, 6),
            "energy_consumed_wh": round(energy_wh, 12),
            "average_package_power_w": round(average_power_w, 4),
            "reported_package_power_w": round(reported_power_w, 4),
            "power_counter_unit": "mW converted to W",
            "energy_counter_unit": "pWh",
            "monitor_status": "success",
            "total_laptop_energy_measured": False,
        }

    except subprocess.TimeoutExpired:
        return {
            "monitor_status": "error",
            "reason": "Energy counter query timed out.",
        }
    except (RuntimeError, ValueError, KeyError, TypeError,
            json.JSONDecodeError) as exc:
        return {
            "monitor_status": "error",
            "reason": str(exc),
        }


if __name__ == "__main__":
    print(json.dumps(collect_energy_snapshot(), indent=4))