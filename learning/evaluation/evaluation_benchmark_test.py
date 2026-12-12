from learning.evaluation.evaluation_benchmark import EvaluationBenchmark


def main():
    engine = EvaluationBenchmark()

    first = engine.evaluate(
        subject="Python",
        level="T2",
        score=72,
        total_questions=100,
    )

    second = engine.evaluate(
        subject="Python",
        level="T2",
        score=91,
        total_questions=100,
    )

    comparison = engine.compare(
        first,
        second,
    )

    best = engine.best_result("Python")

    print("First evaluation:", first)
    print("Second evaluation:", second)
    print("Comparison:", comparison)
    print("Best result:", best)

    checks = [
        "evaluation" in first,
        "benchmark" in first,
        "evaluation" in second,
        "benchmark" in second,
        comparison["improvement"] == 19.0,
        comparison["improved"] is True,
        best["percentage"] == 91.0,
        len(engine.all_results()) == 2,
    ]

    if all(checks):
        print("\nEvaluation + Benchmark Integration: PASS")
    else:
        raise SystemExit(
            "\nEvaluation + Benchmark Integration: FAIL"
        )


if __name__ == "__main__":
    main()