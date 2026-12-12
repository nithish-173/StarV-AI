from learning.evaluation.benchmark_engine import BenchmarkEngine


def main():
    benchmark = BenchmarkEngine()

    first = benchmark.evaluate(
        subject="Python",
        level="T2",
        score=72,
        total_questions=100,
        duration_seconds=120,
    )

    second = benchmark.evaluate(
        subject="Python",
        level="T2",
        score=91,
        total_questions=100,
        duration_seconds=110,
    )

    comparison = benchmark.compare(
        first,
        second,
    )

    best = benchmark.get_best_result("Python")

    print("First:", first)
    print("Second:", second)
    print("Improvement:", comparison)
    print("Best:", best)

    checks = [
        first["percentage"] == 72.0,
        second["percentage"] == 91.0,
        comparison["improvement"] == 19.0,
        comparison["improved"] is True,
        best["percentage"] == 91.0,
        len(benchmark.get_results()) == 2,
    ]

    if all(checks):
        print("\nBenchmark Engine Test: PASS")
    else:
        raise SystemExit(
            "\nBenchmark Engine Test: FAIL"
        )


if __name__ == "__main__":
    main()