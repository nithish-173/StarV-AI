from learning.curriculum.curriculum_engine import CurriculumEngine
from learning.dataset.dataset_loader import DatasetLoader

class LearningEngine:
    def __init__(self):
        self.curriculum = CurriculumEngine()
        self.dataset = DatasetLoader()

        self.stages = [
            "LEARN",
            "UNDERSTAND",
            "PRACTICE",
            "TEST",
            "EVALUATE",
            "CORRECT",
            "RETEST",
            "MASTER"
        ]

        self.current_stage = "LEARN"
        self.current_track = None
        self.current_level = None
        self.current_subject = None
        self.current_lesson = None

    def start_learning(self, track, level_id, subject, lesson_file):
        self.current_track = track
        self.current_level = level_id
        self.current_subject = subject

        self.current_lesson = self.dataset.load_lesson(lesson_file)

        self.current_stage = "LEARN"

        return self.get_status()

    def move_to_next_stage(self):
        current_index = self.stages.index(self.current_stage)

        if current_index < len(self.stages) - 1:
            self.current_stage = self.stages[current_index + 1]

        return self.get_status()

    def reset_learning(self):
        self.current_stage = "LEARN"

    def get_status(self):
        return {
            "track": self.current_track,
            "level": self.current_level,
            "subject": self.current_subject,
            "stage": self.current_stage,
            "lesson_loaded": self.current_lesson is not None
        }


if __name__ == "__main__":
    engine = LearningEngine()

    engine.start_learning(
        track="technology",
        level_id="T0",
        subject="Computer Components",
        lesson_file="T0_01_computer_components.json"
    )

    print("=== STARV LEARNING ENGINE ===")

    print("\nLearning Status:")
    print(engine.get_status())

    print("\nLesson:")
    print(engine.current_lesson["lesson"]["title"])

    print("\nLearning Progress:")

    for _ in range(7):
        engine.move_to_next_stage()
        print(engine.current_stage)

    print("\nLEARNING ENGINE: WORKING")