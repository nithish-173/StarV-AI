import json
from pathlib import Path


class DatasetLoader:
    def __init__(self):
        self.lessons_path = Path(__file__).parent / "lessons"

    def load_lesson(self, filename):
        file_path = self.lessons_path / filename

        if not file_path.exists():
            raise FileNotFoundError(f"Lesson not found: {filename}")

        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)

    def list_lessons(self):
        return sorted(
            file.name
            for file in self.lessons_path.glob("*.json")
        )


if __name__ == "__main__":
    loader = DatasetLoader()

    print("=== PERSONAL AI DATASET LOADER ===")

    lessons = loader.list_lessons()

    print("\nAvailable Lessons:")

    for lesson in lessons:
        print(f"- {lesson}")

    print("\nDATASET LOADER: WORKING")
    