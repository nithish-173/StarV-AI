import json
import os
import sys


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


INPUT_PATH = os.path.join(
    PROJECT_ROOT,
    "learning",
    "dataset",
    "semantic_relations_v6.jsonl",
)

OUTPUT_PATH = os.path.join(
    PROJECT_ROOT,
    "learning",
    "dataset",
    "semantic_relation_representations_v6.jsonl",
)


REQUIRED_FIELDS = [
    "subject",
    "relation",
    "object",
    "text",
    "concept",
]


def normalize(value):
    return value.strip().lower()


def create_representation(item):
    subject = normalize(item["subject"])
    relation = normalize(item["relation"])
    object_value = normalize(item["object"])
    concept = normalize(item["concept"])
    text = item["text"].strip()

    return {
        "text": text,
        "subject": subject,
        "relation": relation,
        "object": object_value,
        "concept": concept,
        "representation": (
            f"subject={subject}; "
            f"relation={relation}; "
            f"object={object_value}; "
            f"concept={concept}"
        ),
    }


def load_records():
    records = []

    with open(
        INPUT_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            item = json.loads(line)

            missing = [
                field
                for field in REQUIRED_FIELDS
                if field not in item
            ]

            if missing:
                raise ValueError(
                    f"Line {line_number}: "
                    f"missing fields {missing}"
                )

            records.append(item)

    return records


def save_representations(representations):
    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        for representation in representations:
            file.write(
                json.dumps(
                    representation,
                    ensure_ascii=False,
                )
                + "\n"
            )


def main():
    print("==========================================")
    print("V6 SEMANTIC RELATION REPRESENTATION")
    print("==========================================")
    print()

    records = load_records()

    print(
        f"Records loaded : {len(records)}"
    )

    representations = [
        create_representation(item)
        for item in records
    ]

    save_representations(
        representations
    )

    print(
        f"Representations created : "
        f"{len(representations)}"
    )

    print()
    print("Example representations")
    print("-----------------------")

    for item in representations[:5]:

        print(
            f"TEXT        : {item['text']}"
        )

        print(
            f"SUBJECT     : {item['subject']}"
        )

        print(
            f"RELATION    : {item['relation']}"
        )

        print(
            f"OBJECT      : {item['object']}"
        )

        print(
            f"CONCEPT     : {item['concept']}"
        )

        print(
            f"REPRESENTATION: "
            f"{item['representation']}"
        )

        print()

    print(
        f"Saved to: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()