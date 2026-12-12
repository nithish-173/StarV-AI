from learning.learning_engine import LearningEngine
from learning.evaluation.evaluation_benchmark import EvaluationBenchmark
from learning.adaptive_learning import AdaptiveLearning
from learning.learning_memory import LearningMemory


class LearningOrchestrator:

    def __init__(
        self,
        owner_id,
        agent_id,
        memory_integration=None,
    ):
        self.learning = LearningEngine()
        self.evaluation = EvaluationBenchmark()
        self.adaptive = AdaptiveLearning()

        self.memory = LearningMemory(
            owner_id=owner_id,
            agent_id=agent_id,
            memory_integration=memory_integration,
        )

    def run_evaluation(
        self,
        lesson_name,
        subject,
        level,
        score,
        total_questions,
        duration_seconds=None,
    ):
        result = self.evaluation.evaluate(
            subject=subject,
            level=level,
            score=score,
            total_questions=total_questions,
            duration_seconds=duration_seconds,
        )

        benchmark = result["benchmark"]

        decision = self.adaptive.decide(benchmark)

        passed = benchmark["percentage"] >= 80

        self.memory.record_learning_attempt(
            lesson_name=lesson_name,
            score=benchmark["percentage"],
            passed=passed,
        )

        if passed:
            self.memory.record_mastery(
                lesson_name=lesson_name,
                score=benchmark["percentage"],
            )

        return {
            "lesson": lesson_name,
            "evaluation": result["evaluation"],
            "benchmark": benchmark,
            "adaptive_decision": decision,
            "passed": passed,
        }
