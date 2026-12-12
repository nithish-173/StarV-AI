from learning_engine import LearningEngine
from evaluation.evaluation_engine import EvaluationEngine
from evaluation.progress_tracker import ProgressTracker


class LearningSession:
    def __init__(self):
        self.learning_engine = LearningEngine()
        self.evaluation_engine = EvaluationEngine()
        self.progress_tracker = ProgressTracker()

    def start(self, track, level_id, subject, lesson_file):
        status = self.learning_engine.start_learning(
            track=track,
            level_id=level_id,
            subject=subject,
            lesson_file=lesson_file
        )

        lesson = self.learning_engine.current_lesson["lesson"]

        return {
            "status": status,
            "lesson_id": lesson["id"],
            "title": lesson["title"],
            "objectives": lesson["learning_objectives"]
        }

    def evaluate_test(self, lesson_id, correct_answers, total_questions):
        score = self.evaluation_engine.calculate_score(
            correct_answers,
            total_questions
        )

        result = self.evaluation_engine.evaluate(score)

        self.progress_tracker.record_attempt(
            lesson_id=lesson_id,
            score=score,
            stage="TEST",
            passed=result["passed"]
        )

        if result["passed"]:
            self.learning_engine.current_stage = "MASTER"
        else:
            self.learning_engine.current_stage = "CORRECT"

        return {
            "score": score,
            "passed": result["passed"],
            "next_stage": result["next_stage"],
            "progress": self.progress_tracker.get_progress(lesson_id)
        }


if __name__ == "__main__":
    session = LearningSession()

    print("=== STARV LEARNING SESSION ===")

    lesson = session.start(
        track="technology",
        level_id="T0",
        subject="Computer Components",
        lesson_file="T0_01_computer_components.json"
    )

    print("\nLesson Loaded:")
    print(lesson["title"])

    print("\nLearning Objectives:")
    for objective in lesson["objectives"]:
        print(f"- {objective}")

    print("\nSimulating Test...")

    result = session.evaluate_test(
        lesson_id=lesson["lesson_id"],
        correct_answers=4,
        total_questions=5
    )

    print(f"\nScore: {result['score']:.1f}%")
    print(f"Passed: {result['passed']}")
    print(f"Next Stage: {result['next_stage']}")

    print("\nLEARNING SESSION: WORKING")