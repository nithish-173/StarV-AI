"""Lightweight, read-only CPU, RAM and battery monitoring."""

from datetime import datetime, timezone
import platform

import psutil


def collect_snapshot(cpu_interval=0.5):
    """
    Collect a lightweight hardware snapshot.

    This function only reads system information.
    It does not modify system settings or start AI models.
    """

    if cpu_interval < 0:
        raise ValueError("cpu_interval cannot be negative")

    cpu_percent = psutil.cpu_percent(interval=cpu_interval)
    memory = psutil.virtual_memory()
    battery = psutil.sensors_battery()

    battery_data = None

    if battery is not None:
        battery_data = {
            "percent": battery.percent,
            "plugged_in": battery.power_plugged,
            "seconds_remaining": (
                battery.secsleft
                if battery.secsleft >= 0
                else None
            ),
        }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.system(),
        "cpu": {
            "usage_percent": round(cpu_percent, 2),
            "logical_cores": psutil.cpu_count(logical=True),
        },
        "memory": {
            "total_bytes": memory.total,
            "available_bytes": memory.available,
            "used_bytes": memory.used,
            "usage_percent": round(memory.percent, 2),
        },
        "battery": battery_data,
        "monitor_status": "success",
    }


if __name__ == "__main__":
    import json

    snapshot = collect_snapshot()

    print(json.dumps(snapshot, indent=4))