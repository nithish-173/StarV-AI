import json
from pathlib import Path


class KnowledgeBase:
    def __init__(self):
        self.knowledge = {}

    def add_concept(
        self,
        concept_name,
        description,
        examples=None,
        prerequisites=None
    ):
        self.knowledge[concept_name] = {
            "description": description,
            "examples": examples or [],
            "prerequisites": prerequisites or [],
            "understanding_level": 0
        }

    def get_concept(self, concept_name):
        return self.knowledge.get(concept_name)

    def update_understanding(self, concept_name, level):
        if concept_name not in self.knowledge:
            raise ValueError(
                f"Concept not found: {concept_name}"
            )

        if level < 0 or level > 100:
            raise ValueError(
                "Understanding level must be between 0 and 100."
            )

        self.knowledge[concept_name]["understanding_level"] = level

    def save(self, file_path):
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                self.knowledge,
                file,
                indent=2
            )

    def load(self, file_path):
        path = Path(file_path)

        if not path.exists():
            return

        with open(path, "r", encoding="utf-8") as file:
            self.knowledge = json.load(file)


if __name__ == "__main__":
    knowledge_base = KnowledgeBase()

    knowledge_base.add_concept(
        concept_name="CPU",
        description=(
            "The CPU processes instructions "
            "and performs calculations."
        ),
        examples=[
            "Intel Core",
            "AMD Ryzen"
        ]
    )

    knowledge_base.update_understanding(
        "CPU",
        50
    )

    print("=== STARV KNOWLEDGE BASE ===")

    print("\nCPU Knowledge:")
    print(knowledge_base.get_concept("CPU"))

    knowledge_base.save(
        "knowledge/knowledge.json"
    )

    print("\nKNOWLEDGE BASE: WORKING")