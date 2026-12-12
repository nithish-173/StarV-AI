from learning.evaluation.evaluation_engine import EvaluationEngine
from learning.evaluation.benchmark_engine import BenchmarkEngine


class EvaluationBenchmark:

    def __init__(self):
        self.evaluation = EvaluationEngine()
        self.benchmark = BenchmarkEngine()

    def evaluate(
        self,
        subject,
        level,
        score,
        total_questions,
        duration_seconds=None,
    ):
        percentage = (
            (score / total_questions) * 100
            if total_questions > 0
            else 0
        )

        evaluation_result = self.evaluation.evaluate(
            score=percentage
        )

        benchmark_result = self.benchmark.evaluate(
            subject=subject,
            level=level,
            score=score,
            total_questions=total_questions,
            duration_seconds=duration_seconds,
        )

        return {
            "evaluation": evaluation_result,
            "benchmark": benchmark_result,
        }

    def compare(self, previous, current):
        return self.benchmark.compare(
            previous["benchmark"],
            current["benchmark"],
        )

    def best_result(self, subject=None):
        return self.benchmark.get_best_result(subject)

    def all_results(self):
        return self.benchmark.get_results()