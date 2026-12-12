import pytest

from eco_ai.recommendations import generate_recommendations


def make_snapshot(cpu=20, ram=50, gpu=10):
    return {
        "system": {
            "cpu": {"usage_percent": cpu},
            "memory": {"usage_percent": ram},
        },
        "gpu": {
            "highest_engine_utilization_percent": gpu,
        },
        "energy": {
            "measurement_scope": "CPU package only",
        },
        "water": {
            "direct_cooling_water": {"litres": None},
            "cooling_type": "unknown",
        },
    }


def test_high_ram_generates_advisory():
    result = generate_recommendations(make_snapshot(ram=90))

    assert result["recommendation_count"] > 0
    assert any(
        "RAM" in item["message"].upper()
        for item in result["recommendations"]
    )


def test_high_cpu_generates_advisory():
    result = generate_recommendations(make_snapshot(cpu=95))

    assert result["recommendation_count"] > 0


def test_high_gpu_engine_generates_advisory():
    result = generate_recommendations(make_snapshot(gpu=95))

    assert result["recommendation_count"] > 0


def test_normal_usage_does_not_trigger_usage_warnings():
    result = generate_recommendations(make_snapshot())

    assert not any(
        item.get("category") in ("cpu", "ram", "gpu")
        for item in result["recommendations"]
    )


def test_missing_snapshot_is_handled():
    result = generate_recommendations({})

    assert result["status"] == "success"
    assert result["system_actions_executed"] is False


def test_recommendation_mode_is_read_only():
    result = generate_recommendations(make_snapshot())

    assert result["recommendation_mode"] == "monitor_and_recommend"
    assert result["system_actions_executed"] is False


@pytest.mark.parametrize("threshold", [-1, 101, "invalid"])
def test_invalid_threshold_is_rejected(threshold):
    with pytest.raises(ValueError):
        generate_recommendations(
            make_snapshot(),
            ram_high_percent=threshold,
        )