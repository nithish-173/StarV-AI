from learning.self_improvement import SelfImprovement


def main():
    engine = SelfImprovement()

    engine.record_result(
        task="Python Variables Test",
        success=True,
        score=92,
        feedback=["Strong understanding"],
    )

    engine.record_result(
        task="Python Functions Test",
        success=False,
        score=58,
        feedback=["Needs more practice"],
    )

    engine.record_result(
        task="Python Loops Test",
        success=True,
        score=88,
        feedback=["Good progress"],
    )

    performance = engine.analyze_performance()
    failures = engine.identify_failures()
    suggestions = engine.suggest_improvements()

    comparison = engine.compare_periods(
        previous_success_rate=60.0,
        current_success_rate=66.67,
    )

    print("Performance:", performance)
    print("Failures:", len(failures))
    print("Suggestions:", suggestions)
    print("Comparison:", comparison)

    checks = [
        performance["total"] == 3,
        performance["successful"] == 2,
        performance["failed"] == 1,
        performance["success_rate"] == 66.67,
        len(failures) == 1,
        len(suggestions) >= 1,
        comparison["improvement"] == 6.67,
        comparison["trend"] == "IMPROVING",
    ]

    if all(checks):
        print("\nSelf-Improvement Test: PASS")
    else:
        raise SystemExit(
            "\nSelf-Improvement Test: FAIL"
        )


if __name__ == "__main__":
    main()