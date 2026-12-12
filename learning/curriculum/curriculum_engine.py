import json
from pathlib import Path


class CurriculumEngine:
    def __init__(self):
        self.base_path = Path(__file__).parent

        self.general_file = self.base_path / "general" / "General.txt"
        self.technology_file = self.base_path / "technology" / "technology.txt"

        self.general_curriculum = self._load_curriculum(self.general_file)
        self.technology_curriculum = self._load_curriculum(self.technology_file)

    def _load_curriculum(self, file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)

    def get_levels(self, track):
        if track == "general":
            return self.general_curriculum["curriculum"]["levels"]

        if track == "technology":
            return self.technology_curriculum["curriculum"]["levels"]

        raise ValueError("Unknown curriculum track")

    def get_level(self, track, level_id):
        levels = self.get_levels(track)

        for level in levels:
            if level["id"] == level_id:
                return level

        return None

    def get_subjects(self, track, level_id):
        level = self.get_level(track, level_id)

        if level is None:
            return []

        return level["subjects"]


if __name__ == "__main__":
    engine = CurriculumEngine()

    print("=== PERSONAL AI CURRICULUM ENGINE ===")

    print("\nGeneral Levels:")
    for level in engine.get_levels("general"):
        print(f"{level['id']} - {level['name']}")

    print("\nTechnology Levels:")
    for level in engine.get_levels("technology"):
        print(f"{level['id']} - {level['name']}")

    print("\nT0 Subjects:")
    for subject in engine.get_subjects("technology", "T0"):
        print(f"- {subject}")

    print("\nCURRICULUM ENGINE: WORKING")