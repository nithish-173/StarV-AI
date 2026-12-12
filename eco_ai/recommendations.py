"""Read-only Eco-AI recommendation engine."""

from datetime import datetime, timezone


def generate_recommendations(
    snapshot,
    ram_high_percent=85.0,
    cpu_high_percent=80.0,
    gpu_engine_high_percent=80.0,
):
    """Analyse an Eco-AI snapshot and return advisory recommendations.

    This function never executes system actions.
    Thresholds are configurable heuristic warning levels.
    """

    thresholds = {
        "ram": ram_high_percent,
        "cpu": cpu_high_percent,
        "gpu_engine": gpu_engine_high_percent,
    }

    for name, value in thresholds.items():
        if not isinstance(value, (int, float)) or not 0 <= value <= 100:
            raise ValueError(f"Invalid {name} threshold.")

    if not isinstance(snapshot, dict):
        raise TypeError("snapshot must be a dictionary.")

    recommendations = []

    def add(category, severity, message, suggestion):
        recommendations.append({
            "category": category,
            "severity": severity,
            "message": message,
            "suggestion": suggestion,
            "automatic_action": False,
        })

    system = snapshot.get("system") or {}
    cpu = system.get("cpu") or {}
    memory = system.get("memory") or {}

    cpu_usage = cpu.get("usage_percent")
    ram_usage = memory.get("usage_percent")

    if isinstance(ram_usage, (int, float)):
        if ram_usage >= ram_high_percent:
            add(
                "memory",
                "warning",
                f"High RAM usage detected: {ram_usage:.1f}%.",
                "Inspect memory-heavy applications and consider closing "
                "unnecessary applications manually."
            )

    if isinstance(cpu_usage, (int, float)):
        if cpu_usage >= cpu_high_percent:
            add(
                "cpu",
                "warning",
                f"High CPU usage detected: {cpu_usage:.1f}%.",
                "Inspect CPU-intensive processes and check whether "
                "the workload is necessary."
            )

    gpu = snapshot.get("gpu") or {}
    gpu_samples = gpu.get("gpu_engine_samples") or []

    for sample in gpu_samples:
        if not isinstance(sample, dict):
            continue

        utilization = sample.get("utilization_percent")

        if (
            isinstance(utilization, (int, float))
            and utilization >= gpu_engine_high_percent
        ):
            add(
                "gpu",
                "warning",
                f"High GPU engine activity detected: {utilization:.1f}%.",
                "Inspect the application using this GPU engine. "
                "This is an individual engine reading, not total GPU usage."
            )
            break

    energy = snapshot.get("energy") or {}

    if energy.get("monitor_status") == "success":
        if energy.get("measurement_scope") == "CPU package only":
            add(
                "energy",
                "info",
                "CPU package energy is available, but whole-device "
                "electricity consumption is not measured.",
                "Use a supported whole-device energy meter before "
                "calculating total laptop energy or indirect water usage."
            )

    else:
        add(
            "energy",
            "info",
            "Reliable CPU package energy telemetry is unavailable.",
            "Check energy counter availability before making energy estimates."
        )

    temperature_available = False

    if temperature_available is False:
        add(
            "temperature",
            "info",
            "Temperature telemetry is currently unavailable.",
            "Do not assume a temperature value. Investigate a reliable "
            "hardware sensor interface."
        )

    water = snapshot.get("water") or {}
    direct_water = water.get("direct_cooling_water") or {}

    if direct_water.get("status") == "unknown_cooling_type":
        add(
            "water",
            "info",
            "Cooling type has not been verified.",
            "Verify the cooling system before reporting direct cooling-water "
            "consumption."
        )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "recommendation_mode": "monitor_and_recommend",
        "thresholds": thresholds,
        "recommendation_count": len(recommendations),
        "recommendations": recommendations,
        "system_actions_executed": False,
        "status": "success",
    }