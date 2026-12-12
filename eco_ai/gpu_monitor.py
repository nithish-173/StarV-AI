"""Read-only Windows GPU Engine performance monitoring."""

import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone


POWERSHELL_SCRIPT = r"""
$result = Get-Counter `
    -Counter '\GPU Engine(*)\Utilization Percentage' `
    -MaxSamples 1 `
    -ErrorAction Stop

$items = @(
    $result.CounterSamples |
    Where-Object { $_.CookedValue -gt 0 } |
    ForEach-Object {
        [PSCustomObject]@{
            instance_name = $_.InstanceName
            utilization_percent = [math]::Round($_.CookedValue, 2)
        }
    }
)

ConvertTo-Json -InputObject $items -Compress -Depth 3
"""


def collect_gpu_snapshot(timeout=8):
    """Collect active GPU engine samples using Windows counters."""

    if platform.system() != "Windows":
        raise RuntimeError("GPU Engine monitoring currently supports Windows only.")

    if timeout <= 0:
        raise ValueError("timeout must be greater than zero")

    powershell = shutil.which("powershell.exe")

    if powershell is None:
        raise RuntimeError("Windows PowerShell executable was not found.")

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
        raise RuntimeError(
            "GPU counter query failed: "
            + result.stderr.strip()[:500]
        )

    output = result.stdout.strip()

    if not output:
        samples = []
    else:
        parsed = json.loads(output)
        samples = parsed if isinstance(parsed, list) else [parsed]

    values = [
        item["utilization_percent"]
        for item in samples
        if isinstance(item, dict)
        and isinstance(item.get("utilization_percent"), (int, float))
    ]

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": "Windows",
        "gpu_engine_samples": samples,
        "active_engine_count": len(values),
        "highest_engine_utilization_percent": (
            max(values) if values else None
        ),
        "total_gpu_utilization_available": False,
        "monitor_status": "success",
    }


if __name__ == "__main__":
    print(json.dumps(collect_gpu_snapshot(), indent=4))