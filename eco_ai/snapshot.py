"""Central on-demand Eco-AI monitoring snapshot."""

from datetime import datetime, timezone

from .monitor import collect_snapshot as collect_system
from .gpu_monitor import collect_gpu_snapshot
from .energy_monitor import collect_energy_snapshot
from .battery_monitor import collect_battery_snapshot
from .water_estimator import estimate_water_footprint
from .recommendations import generate_recommendations


def _measurement_completeness(report):
    """Assess measurement availability separately from integration health."""

    available = []
    unavailable = []
    limitations = []

    system = report.get("system") or {}
    gpu = report.get("gpu") or {}
    energy = report.get("energy") or {}
    battery = report.get("battery") or {}
    water = report.get("water") or {}

    # CPU and RAM: use the actual nested system-monitor schema.
    cpu = system.get("cpu") or {}
    memory = system.get("memory") or {}

    if (
        cpu.get("usage_percent") is not None
        and memory.get("usage_percent") is not None
    ):
        available.append("cpu_and_ram_telemetry")
    else:
        unavailable.append("cpu_or_ram_telemetry")

    # GPU engine counter. A zero active count is a valid observed result.
    if gpu.get("active_engine_count") is not None:
        available.append("gpu_engine_telemetry")

        if gpu.get("total_gpu_utilization_available") is False:
            limitations.append(
                "GPU engine telemetry is not equivalent to total GPU utilization."
            )
    else:
        unavailable.append("gpu_engine_telemetry")

    # CPU package energy.
    if (
        energy.get("measurement_scope") == "CPU package only"
        and energy.get("average_package_power_w") is not None
    ):
        available.append("cpu_package_energy")
        limitations.append(
            "CPU package energy does not represent whole-device energy."
        )
    else:
        unavailable.append("cpu_package_energy")

    # Whole-device energy.
    if energy.get("total_laptop_energy_measured") is True:
        available.append("whole_device_energy")
    else:
        unavailable.append("whole_device_energy")

    # Battery remaining capacity.
    if battery.get("remaining_capacity_mwh") is not None:
        available.append("battery_remaining_capacity")
    else:
        unavailable.append("battery_remaining_capacity")

    # Battery-side rate measurements and their unit assumptions.
    if battery.get("charge_rate_w") is not None:
        available.append("battery_charge_rate")

        if battery.get("charge_rate_confidence") == (
            "calculated_from_assumed_unit"
        ):
            limitations.append(
                "Battery charge-rate conversion uses an assumed, unverified mW unit."
            )

    if battery.get("discharge_rate_w") is not None:
        available.append("battery_discharge_rate")

        if battery.get("discharge_rate_confidence") == (
            "calculated_from_assumed_unit"
        ):
            limitations.append(
                "Battery discharge-rate conversion uses an assumed, unverified mW unit."
            )

    # Temperature sensors were not available in the hardware investigation.
    unavailable.append("cpu_gpu_temperature")

    # Water measurements.
    direct = water.get("direct_cooling_water") or {}
    indirect = water.get("indirect_electricity_water") or {}

    if direct.get("litres") is not None:
        available.append("direct_cooling_water")
    else:
        unavailable.append("direct_cooling_water")

    if indirect.get("litres") is not None:
        available.append("indirect_electricity_water")
    else:
        unavailable.append("indirect_electricity_water")

    if not unavailable:
        status = "complete"
    elif available:
        status = "partial"
    else:
        status = "unavailable"

    return {
        "status": status,
        "available": available,
        "unavailable": unavailable,
        "limitations": limitations,
    }

def collect_eco_snapshot(design_capacity_mwh=None):
    """Collect hardware readings and generate advisory recommendations."""

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "eco_ai_status": "running",
        "system": None,
        "gpu": None,
        "energy": None,
        "battery": None,
        "water": None,
        "recommendation_report": None,
        "integration_status": {},
        "measurement_completeness": None,
    }

    collectors = {
        "system": collect_system,
        "gpu": collect_gpu_snapshot,
        "energy": collect_energy_snapshot,
        "battery": lambda: collect_battery_snapshot(
            design_capacity_mwh=design_capacity_mwh
        ),
    }

    for name, collector in collectors.items():
        try:
            report[name] = collector()
            report["integration_status"][name] = (
                report[name].get("monitor_status", "unknown")
            )
        except Exception as exc:
            report[name] = {
                "monitor_status": "error",
                "reason": str(exc)[:300],
            }
            report["integration_status"][name] = "error"

    try:
        report["water"] = estimate_water_footprint(
            cooling_type="unknown",
            electricity_scope="unknown",
        )
        report["integration_status"]["water"] = "success"
    except Exception as exc:
        report["water"] = {
            "estimator_status": "error",
            "reason": str(exc)[:300],
        }
        report["integration_status"]["water"] = "error"

    try:
        report["recommendation_report"] = generate_recommendations(report)
        report["integration_status"]["recommendations"] = (
            report["recommendation_report"].get("status", "unknown")
        )
    except Exception as exc:
        report["recommendation_report"] = {
            "status": "error",
            "reason": str(exc)[:300],
            "system_actions_executed": False,
        }
        report["integration_status"]["recommendations"] = "error"

    report["eco_ai_status"] = (
        "success"
        if all(
            status == "success"
            for status in report["integration_status"].values()
        )
        else "partial"
    )

    report["measurement_completeness"] = _measurement_completeness(report)

    return report


if __name__ == "__main__":
    import json

    print(json.dumps(collect_eco_snapshot(), indent=4))

