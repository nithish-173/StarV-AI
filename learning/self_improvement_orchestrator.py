from learning.self_improvement import SelfImprovement
from learning.evaluation.feedback_engine import FeedbackEngine
from agent.memory_integration import MemoryIntegration


class SelfImprovementOrchestrator:

    def __init__(
        self,
        owner_id,
        agent_id,
        memory_integration=None,
    ):
        if (
            not isinstance(owner_id, int)
            or isinstance(owner_id, bool)
            or owner_id <= 0
        ):
            raise ValueError("A valid owner_id is required.")

        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("A valid agent_id is required.")

        self.owner_id = owner_id
        self.agent_id = agent_id.strip()

        self.improvement = SelfImprovement()
        self.feedback = FeedbackEngine()

        self.memory = (
            memory_integration
            if memory_integration is not None
            else MemoryIntegration()
        )

    def process_result(
        self,
        task,
        success,
        score=None,
        benchmark_result=None,
    ):
        feedback_result = None

        if benchmark_result is not None:
            feedback_result = self.feedback.generate(
                benchmark_result
            )

        result = self.improvement.record_result(
            task=task,
            success=success,
            score=score,
            feedback=(
                feedback_result["feedback"]
                if feedback_result
                else []
            ),
        )

        # Store experience through owner-scoped integration.
        self.memory.record_episode(
            request={
                "task": task,
                "type": "self_improvement",
            },
            result={
                "success": success,
                "score": score,
                "feedback": feedback_result,
            },
            owner_id=self.owner_id,
            agent_id=self.agent_id,
        )

        # Store stable successful knowledge.
        if success and score is not None:
            self.memory.store_fact(
                fact={
                    "task": task,
                    "score": score,
                },
                owner_id=self.owner_id,
                agent_id=self.agent_id,
            )

        return {
            "result": result,
            "feedback": feedback_result,
            "performance": (
                self.improvement.analyze_performance()
            ),
            "suggestions": (
                self.improvement.suggest_improvements()
            ),
        }

    def performance(self):
        return self.improvement.analyze_performance()

    def failures(self):
        return self.improvement.identify_failures()

    def suggestions(self):
        return self.improvement.suggest_improvements()
