class LessonTestEngine:

    def extract_test(self, lesson):
        lesson_data = lesson.get("lesson", lesson)

        test_data = lesson_data.get("test", {})

        return {
            "passing_score": test_data.get("passing_score", 80),
            "questions": test_data.get("questions", [])
        }

    def get_questions(self, lesson):
        test_data = self.extract_test(lesson)
        return test_data["questions"]

    def calculate_score(self, lesson, correct_answers):
        test_data = self.extract_test(lesson)

        questions = test_data["questions"]
        total_questions = len(questions)

        if total_questions == 0:
            return {
                "score": 0,
                "total_questions": 0,
                "percentage": 0,
                "passed": False
            }

        correct = min(correct_answers, total_questions)

        percentage = (correct / total_questions) * 100
        passing_score = test_data["passing_score"]

        return {
            "score": correct,
            "total_questions": total_questions,
            "percentage": percentage,
            "passing_score": passing_score,
            "passed": percentage >= passing_score
        }

    def evaluate_answers(self, lesson, answers):
        questions = self.get_questions(lesson)

        correct = 0
        details = []

        for index, question_data in enumerate(questions):
            expected = str(
                question_data.get("answer", "")
            ).strip().lower()

            actual = ""

            if index < len(answers):
                actual = str(answers[index]).strip().lower()

            is_correct = actual == expected

            if is_correct:
                correct += 1

            details.append({
                "question": question_data.get("question", ""),
                "expected_answer": question_data.get("answer", ""),
                "provided_answer": answers[index] if index < len(answers) else "",
                "correct": is_correct
            })

        result = self.calculate_score(
            lesson,
            correct
        )

        result["details"] = details

        return result