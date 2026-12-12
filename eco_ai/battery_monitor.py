"""Read-only Windows battery telemetry for Eco-AI."""

import json
import math
import platform
import shutil
import subprocess


def collect_battery_snapshot(timeout=8, design_capacity_mwh=None):
    """Collect live battery telemetry without changing system settings.

    Design capacity is optional because Windows WMI does not reliably expose
    it on every laptop. Supply a verified reference value when available.
    """

    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("timeout must be a positive number")

    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive number")

    if design_capacity_mwh is not None:
        if (
            isinstance(design_capacity_mwh, bool)
            or not isinstance(design_capacity_mwh, (int, float))
            or not math.isfinite(design_capacity_mwh)
            or design_capacity_mwh <= 0
        ):
            raise ValueError("design_capacity_mwh must be a positive number")

    if platform.system() != "Windows":
        return {
            "monitor_status": "unavailable",
            "measurement_source": "Windows WMI",
            "reason": "Battery WMI monitoring is supported only on Windows.",
            "whole_device_power_measured": False,
        }

    powershell = shutil.which("powershell.exe") or shutil.which("powershell")

    if not powershell:
        return {
            "monitor_status": "unavailable",
            "measurement_source": "Windows WMI",
            "reason": "PowerShell was not found.",
            "whole_device_power_measured": False,
        }

    script = r"""
$ErrorActionPreference = 'Stop'

$status = $null
$full = $null
$cycle = $null
$win32 = $null

try {
    $status = Get-CimInstance -Namespace root/wmi `
        -ClassName BatteryStatus |
        Where-Object { $_.Active -eq $true } |
        Select-Object -First 1
} catch {}

try {
    $full = Get-CimInstance -Namespace root/wmi `
        -ClassName BatteryFullChargedCapacity |
        Where-Object { $_.Active -eq $true } |
        Select-Object -First 1
} catch {}

try {
    $cycle = Get-CimInstance -Namespace root/wmi `
        -ClassName BatteryCycleCount |
        Where-Object { $_.Active -eq $true } |
        Select-Object -First 1
} catch {}

try {
    $win32 = Get-CimInstance -ClassName Win32_Battery |
        Select-Object -First 1
} catch {}

$result = [PSCustomObject]@{
    battery_active = if ($status) { [bool]$status.Active } else { $null }
    power_online = if ($status) { [bool]$status.PowerOnline } else { $null }
    charging = if ($status) { [bool]$status.Charging } else { $null }
    discharging = if ($status) { [bool]$status.Discharging } else { $null }
    critical = if ($status) { [bool]$status.Critical } else { $null }
    remaining_capacity_mwh = if ($status) { [double]$status.RemainingCapacity } else { $null }
    charge_rate_mw = if ($status) { [double]$status.ChargeRate } else { $null }
    discharge_rate_mw = if ($status) { [double]$status.DischargeRate } else { $null }
    voltage_mv = if ($status) { [double]$status.Voltage } else { $null }
    full_charge_capacity_mwh = if ($full) { [double]$full.FullChargedCapacity } else { $null }
    cycle_count = if ($cycle) { [int]$cycle.CycleCount } else { $null }
    battery_percent = if ($win32) { [double]$win32.EstimatedChargeRemaining } else { $null }
}

ConvertTo-Json -InputObject $result -Compress -Depth 3
"""

    try:
        process = subprocess.run(
            [
                powershell,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                script,
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

        if process.returncode != 0:
            return {
                "monitor_status": "error",
                "measurement_source": "Windows WMI",
                "reason": (process.stderr or "Battery WMI query failed")[:300],
                "whole_device_power_measured": False,
            }

        output = process.stdout.strip()

        if not output:
            return {
                "monitor_status": "error",
                "measurement_source": "Windows WMI",
                "reason": "Battery WMI returned empty output.",
                "whole_device_power_measured": False,
            }

        data = json.loads(output)

    except subprocess.TimeoutExpired:
        return {
            "monitor_status": "error",
            "measurement_source": "Windows WMI",
            "reason": "Battery WMI query timed out.",
            "whole_device_power_measured": False,
        }
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        return {
            "monitor_status": "error",
            "measurement_source": "Windows WMI",
            "reason": str(exc)[:300],
            "whole_device_power_measured": False,
        }

    full_capacity = data.get("full_charge_capacity_mwh")
    remaining_capacity = data.get("remaining_capacity_mwh")

    retention = None
    if design_capacity_mwh is not None and full_capacity is not None:
        retention = round(
            full_capacity / design_capacity_mwh * 100,
            2,
        )

    remaining_percent = None
    if (
        remaining_capacity is not None
        and full_capacity is not None
        and full_capacity > 0
    ):
        remaining_percent = round(
            remaining_capacity / full_capacity * 100,
            2,
        )

    charge_rate = data.get("charge_rate_mw")
    discharge_rate = data.get("discharge_rate_mw")

    data.update({
        "monitor_status": (
            "success"
            if data.get("battery_active") is not None
            and full_capacity is not None
            else "partial"
        ),
        "measurement_source": "Windows WMI",
        "remaining_capacity_confidence": "reported",
        "full_charge_capacity_confidence": (
            "reported" if full_capacity is not None else "unavailable"
        ),
        "cycle_count_confidence": (
            "reported" if data.get("cycle_count") is not None else "unavailable"
        ),
        "design_capacity_mwh": design_capacity_mwh,
        "design_capacity_confidence": (
            "provided_reference"
            if design_capacity_mwh is not None
            else "unavailable"
        ),
        "capacity_retention_percent": retention,
        "capacity_retention_confidence": (
            "calculated" if retention is not None else "unavailable"
        ),
        "remaining_capacity_percent_of_full_charge": remaining_percent,
        "charge_rate_w": (
            round(charge_rate / 1000, 3)
            if charge_rate is not None else None
        ),
        "charge_rate_source": "Windows WMI BatteryStatus",
        "charge_rate_raw_unit": "mW (assumed, unverified)",
        "charge_rate_confidence": (
            "calculated_from_assumed_unit"
            if charge_rate is not None else "unavailable"
        ),
        "discharge_rate_w": (
            round(discharge_rate / 1000, 3)
            if discharge_rate is not None else None
        ),
        "discharge_rate_source": "Windows WMI BatteryStatus",
        "discharge_rate_raw_unit": "mW (assumed, unverified)",
        "discharge_rate_confidence": (
            "calculated_from_assumed_unit"
            if discharge_rate is not None else "unavailable"
        ),
        "cumulative_battery_energy_estimation": "disabled",
        "cumulative_battery_energy_reason": (
            "Battery rate integration did not consistently agree "
            "with remaining-capacity changes during validation."
        ),
        "power_measurement_scope": "battery side only",
        "whole_device_power_measured": False,
    })

    return data

