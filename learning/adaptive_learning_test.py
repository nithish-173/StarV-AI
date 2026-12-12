from learning.adaptive_learning import AdaptiveLearning


def main():
    engine = AdaptiveLearning()

    excellent = engine.decide({
        "percentage": 95.0,
        "performance": "excellent",
    })

    good = engine.decide({
        "percentage": 85.0,
        "performance": "mastered",
    })

    developing = engine.decide({
        "percentage": 65.0,
        "performance": "developing",
    })

    weak = engine.decide({
        "percentage": 40.0,
        "performance": "needs_improvement",
    })

    print("Excellent:", excellent["next_action"])
    print("Good:", good["next_action"])
    print("Developing:", developing["next_action"])
    print("Weak:", weak["next_action"])

    checks = [
        excellent["next_action"]["action"] == "ADVANCE",
        good["next_action"]["action"] == "PRACTICE",
        developing["next_action"]["action"] == "REVIEW",
        weak["next_action"]["action"] == "RELEARN",
    ]

    if all(checks):
        print("\nAdaptive Learning Test: PASS")
    else:
        raise SystemExit(
            "\nAdaptive Learning Test: FAIL"
        )


if __name__ == "__main__":
    main()