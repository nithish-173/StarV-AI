from learning.evaluation.feedback_engine import FeedbackEngine


class AdaptiveLearning:

    def __init__(self):
        self.feedback_engine = FeedbackEngine()

    def decide(self, benchmark_result):
        feedback = self.feedback_engine.generate(
            benchmark_result
        )

        action = feedback["recommended_action"]

        if action == "ADVANCE":
            next_action = {
                "action": "ADVANCE",
                "reason": "Strong performance detected.",
            }

        elif action == "MAINTAIN":
            next_action = {
                "action": "PRACTICE",
                "reason": "Maintain current mastery.",
            }

        elif action == "REVIEW_AND_RETEST":
            next_action = {
                "action": "REVIEW",
                "reason": "Additional practice is required.",
            }

        else:
            next_action = {
                "action": "RELEARN",
                "reason": "Fundamentals need reinforcement.",
            }

        return {
            "feedback": feedback,
            "next_action": next_action,
        }