class EvaluationEngine:
    def __init__(self, passing_score=80):
        self.passing_score = passing_score

    def evaluate(self, score):
        if score < 0 or score > 100:
            raise ValueError("Score must be between 0 and 100.")

        if score >= self.passing_score:
            return {
                "score": score,
                "passed": True,
                "next_stage": "MASTER"
            }

        return {
            "score": score,
            "passed": False,
            "next_stage": "CORRECT"
        }

    def calculate_score(self, correct_answers, total_questions):
        if total_questions <= 0:
            raise ValueError("Total questions must be greater than zero.")

        if correct_answers < 0 or correct_answers > total_questions:
            raise ValueError(
                "Correct answers must be between 0 and total questions."
            )

        return (correct_answers / total_questions) * 100


if __name__ == "__main__":
    evaluator = EvaluationEngine(passing_score=80)

    print("=== PERSONAL AI EVALUATION ENGINE ===")

    score = evaluator.calculate_score(
        correct_answers=4,
        total_questions=5
    )

    result = evaluator.evaluate(score)

    print(f"\nScore: {score:.1f}%")
    print(f"Passed: {result['passed']}")
    print(f"Next Stage: {result['next_stage']}")

    print("\nEVALUATION ENGINE: WORKING")