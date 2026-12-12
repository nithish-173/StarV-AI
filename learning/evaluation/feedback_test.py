from learning.evaluation.feedback_engine import FeedbackEngine


def main():
    engine = FeedbackEngine()

    developing = {
        "percentage": 65.0,
        "performance": "developing",
    }

    excellent = {
        "percentage": 95.0,
        "performance": "excellent",
    }

    feedback_1 = engine.generate(developing)
    feedback_2 = engine.generate(excellent)

    comparison = {
        "improvement": 20.0,
    }

    trend_feedback = engine.generate_from_comparison(
        comparison,
        excellent,
    )

    print("Developing feedback:", feedback_1)
    print("Excellent feedback:", feedback_2)
    print("Trend feedback:", trend_feedback)

    checks = [
        feedback_1["recommended_action"] == "REVIEW_AND_RETEST",
        feedback_2["recommended_action"] == "ADVANCE",
        feedback_1["performance"] == "developing",
        feedback_2["performance"] == "excellent",
        trend_feedback["trend"] == "IMPROVING",
        trend_feedback["improvement"] == 20.0,
    ]

    if all(checks):
        print("\nFeedback Engine Test: PASS")
    else:
        raise SystemExit(
            "\nFeedback Engine Test: FAIL"
        )


if __name__ == "__main__":
    main()