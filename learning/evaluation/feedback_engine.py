class FeedbackEngine:

    def generate(self, benchmark_result):
        percentage = benchmark_result["percentage"]
        performance = benchmark_result["performance"]

        if percentage >= 90:
            feedback = [
                "Excellent performance.",
                "Current knowledge appears strong.",
                "Continue with advanced material.",
            ]
            action = "ADVANCE"

        elif percentage >= 80:
            feedback = [
                "Good performance.",
                "Core knowledge is sufficiently strong.",
                "Continue practicing to maintain mastery.",
            ]
            action = "MAINTAIN"

        elif percentage >= 60:
            feedback = [
                "Developing performance detected.",
                "Review the current topic.",
                "Complete additional practice before retesting.",
            ]
            action = "REVIEW_AND_RETEST"

        else:
            feedback = [
                "Performance needs improvement.",
                "Revisit the fundamentals.",
                "Practice the topic again before retesting.",
            ]
            action = "RELEARN_AND_RETEST"

        return {
            "percentage": percentage,
            "performance": performance,
            "feedback": feedback,
            "recommended_action": action,
        }

    def generate_from_comparison(
        self,
        comparison,
        current_result,
    ):
        improvement = comparison["improvement"]

        feedback = self.generate(current_result)

        feedback["improvement"] = improvement

        if improvement > 0:
            feedback["trend"] = "IMPROVING"
        elif improvement < 0:
            feedback["trend"] = "DECLINING"
        else:
            feedback["trend"] = "STABLE"

        return feedback