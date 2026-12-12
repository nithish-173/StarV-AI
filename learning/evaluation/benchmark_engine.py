from datetime import datetime, timezone


class BenchmarkEngine:

    def __init__(self):
        self.results = []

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

        if percentage >= 90:
            performance = "excellent"
        elif percentage >= 80:
            performance = "mastered"
        elif percentage >= 60:
            performance = "developing"
        else:
            performance = "needs_improvement"

        result = {
            "subject": subject,
            "level": level,
            "score": score,
            "total_questions": total_questions,
            "percentage": round(percentage, 2),
            "performance": performance,
            "duration_seconds": duration_seconds,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        self.results.append(result)

        return result

    def compare(self, previous, current):
        improvement = (
            current["percentage"]
            - previous["percentage"]
        )

        return {
            "previous": previous["percentage"],
            "current": current["percentage"],
            "improvement": round(improvement, 2),
            "improved": improvement > 0,
        }

    def get_best_result(self, subject=None):
        results = self.results

        if subject:
            results = [
                result
                for result in results
                if result["subject"].lower()
                == subject.lower()
            ]

        if not results:
            return None

        return max(
            results,
            key=lambda result: result["percentage"]
        )

    def get_results(self):
        return list(self.results)