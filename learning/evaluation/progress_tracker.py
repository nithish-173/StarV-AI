import json
from pathlib import Path
from datetime import datetime


class ProgressTracker:
    def __init__(self):
        self.progress_file = (
            Path(__file__).parent.parent / "dataset" / "progress.json"
        )

        self.progress_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.progress = self._load_progress()

    def _load_progress(self):
        if not self.progress_file.exists():
            return {}

        with open(self.progress_file, "r", encoding="utf-8") as file:
            return json.load(file)

    def _save_progress(self):
        with open(
            self.progress_file,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                self.progress,
                file,
                indent=2
            )

    def record_attempt(
        self,
        lesson_id,
        score,
        stage,
        passed
    ):
        if lesson_id not in self.progress:
            self.progress[lesson_id] = {
                "attempts": 0,
                "scores": [],
                "mastered": False,
                "last_stage": None,
                "last_updated": None
            }

        lesson = self.progress[lesson_id]

        lesson["attempts"] += 1
        lesson["scores"].append(score)
        lesson["last_stage"] = stage
        lesson["mastered"] = passed
        lesson["last_updated"] = datetime.now().isoformat()

        self._save_progress()

    def get_progress(self, lesson_id):
        return self.progress.get(
            lesson_id,
            {
                "attempts": 0,
                "scores": [],
                "mastered": False,
                "last_stage": None,
                "last_updated": None
            }
        )


if __name__ == "__main__":
    tracker = ProgressTracker()

    tracker.record_attempt(
        lesson_id="T0_01",
        score=80,
        stage="TEST",
        passed=True
    )

    print("=== PERSONAL AI PROGRESS TRACKER ===")

    print("\nLesson Progress:")
    print(tracker.get_progress("T0_01"))

    print("\nPROGRESS TRACKER: WORKING")