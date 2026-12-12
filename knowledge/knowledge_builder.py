import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LESSONS_DIR = PROJECT_ROOT / "learning" / "dataset" / "lessons"
KNOWLEDGE_FILE = PROJECT_ROOT / "knowledge" / "knowledge.json"


def build_knowledge():

    knowledge = {}

    for lesson_file in LESSONS_DIR.glob("*.json"):

        with open(lesson_file, "r", encoding="utf-8") as file:
            lesson = json.load(file)

        concepts = lesson.get("lesson", {}).get("concepts", [])

        for concept in concepts:

            if isinstance(concept, str):
                name = concept
                description = ""
                examples = []

            else:
                name = concept.get(
                    "name",
                    concept.get("concept", "")
                )

                description = concept.get(
                    "description",
                    ""
                )

                examples = concept.get(
                    "examples",
                    []
                )

            if name:
                knowledge[name] = {
                    "description": description,
                    "examples": examples
                }

    KNOWLEDGE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        KNOWLEDGE_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            knowledge,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Knowledge base created successfully.")
    print(f"Concepts stored: {len(knowledge)}")
    print(f"File: {KNOWLEDGE_FILE}")


if __name__ == "__main__":
    build_knowledge()