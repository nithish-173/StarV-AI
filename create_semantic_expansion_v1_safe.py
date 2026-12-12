
import json
from pathlib import Path
from itertools import combinations
from collections import Counter

ROOT = Path.cwd()
DATASET_DIR = ROOT / "learning" / "dataset"
OUTPUT = DATASET_DIR / "semantic_expansion_v1_generated.jsonl"

SOURCE_FILES = [
    "semantic_pairs.jsonl",
    "paraphrase_pairs.jsonl",
    "semantic_targeted_v3_pairs.jsonl",
    "semantic_positive_augmentation_v7_1.jsonl",
    "semantic_targeted_v7_2_pairs.jsonl",
    "semantic_entity_generalization_v7_4.jsonl",
    "semantic_relation_equivalence_v7_5.jsonl",
]

# Each group describes one fact using different equivalent sentences.
FACTS = [
    ("CPU", [
        "The CPU executes program instructions.",
        "The processor carries out program instructions.",
        "Program instructions are executed by the processor.",
        "The central processing unit runs program instructions.",
    ]),
    ("CPU", [
        "The CPU performs arithmetic calculations.",
        "The processor carries out mathematical computations.",
        "Arithmetic operations are handled by the CPU.",
        "The central processing unit performs calculations.",
    ]),
    ("CPU", [
        "The CPU coordinates instruction execution.",
        "The processor controls the execution of instructions.",
        "Instruction execution is coordinated by the CPU.",
        "The central processing unit manages instruction processing.",
    ]),
    ("Display", [
        "The display presents visual information.",
        "The screen shows visual content to the user.",
        "Visual information is presented on the display.",
        "The monitor displays images and text.",
    ]),
    ("Display", [
        "Display resolution determines the number of pixels shown.",
        "Screen resolution specifies the pixel dimensions of an image.",
        "The number of displayed pixels is determined by resolution.",
        "Resolution defines the pixel dimensions of a display.",
    ]),
    ("Display", [
        "The refresh rate specifies how often the display updates.",
        "A monitor's refresh rate measures screen updates per second.",
        "The display refresh rate indicates how frequently its image updates.",
        "Refresh rate describes the frequency of display updates.",
    ]),
    ("RAM", [
        "RAM temporarily stores data used by running programs.",
        "Working memory holds data for active applications.",
        "Running programs use RAM for temporary data storage.",
        "Random access memory stores data needed by active programs.",
    ]),
    ("RAM", [
        "RAM loses its stored data when power is removed.",
        "Volatile memory does not retain data without power.",
        "Data in RAM is not preserved after power is lost.",
        "RAM requires power to retain its contents.",
    ]),
    ("RAM", [
        "More available RAM can help a computer run multiple applications.",
        "Additional memory can support more simultaneous programs.",
        "Available RAM affects how many applications run comfortably.",
        "Increasing memory capacity can help with multitasking.",
    ]),
    ("Keyboard", [
        "A keyboard sends user input to the computer.",
        "The computer receives typed input through the keyboard.",
        "Users enter text and commands with a keyboard.",
        "A keyboard provides text and command input.",
    ]),
    ("Keyboard", [
        "A keyboard contains keys for entering characters.",
        "Character input is provided by keyboard keys.",
        "Users type characters by pressing keyboard keys.",
        "Keyboard keys allow users to enter letters and symbols.",
    ]),
    ("SSD", [
        "An SSD stores data using flash memory.",
        "Solid-state drives use flash memory to store information.",
        "Flash memory is used by an SSD for data storage.",
        "An SSD keeps data on flash-memory chips.",
    ]),
    ("SSD", [
        "An SSD provides persistent data storage.",
        "A solid-state drive retains files when the computer is turned off.",
        "An SSD stores files persistently.",
        "Data remains stored on an SSD without continuous power.",
    ]),
    ("Operating System", [
        "The operating system manages computer hardware resources.",
        "System software coordinates the use of hardware resources.",
        "Hardware resources are managed by the operating system.",
        "The OS manages the computer's hardware resources.",
    ]),
    ("Operating System", [
        "The operating system manages files and directories.",
        "The OS organizes files and folders.",
        "File and directory management is an operating-system function.",
        "The operating system provides file-management services.",
    ]),
    ("Operating System", [
        "The operating system schedules processes for execution.",
        "The OS determines when processes receive CPU time.",
        "Process scheduling is handled by the operating system.",
        "The operating system allocates processor time to processes.",
    ]),
    ("Network", [
        "A router forwards packets between networks.",
        "Routers direct network packets toward their destinations.",
        "Packet forwarding between networks is performed by a router.",
        "A router sends packets between different networks.",
    ]),
    ("Network", [
        "DNS translates domain names into IP addresses.",
        "The Domain Name System resolves names to IP addresses.",
        "Domain-name resolution is provided by DNS.",
        "DNS helps computers find IP addresses for domain names.",
    ]),
    ("GPU", [
        "A GPU processes graphics-related workloads.",
        "Graphics processing is performed by the graphics processing unit.",
        "The graphics processor handles visual computation tasks.",
        "A graphics processing unit accelerates graphics operations.",
    ]),
    ("Storage", [
        "A file system organizes data into files and directories.",
        "File systems arrange stored information into files and folders.",
        "Files and directories are organized by a file system.",
        "A file system provides a structure for locating files.",
    ]),
]

def normalize_label(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    if isinstance(value, str):
        value = value.strip().upper()
        if value in ("1", "SAME"):
            return 1
        if value in ("0", "DIFFERENT"):
            return 0
    return None

def normalize_text(text):
    return " ".join(text.casefold().split())

def pair_key(a, b):
    return tuple(sorted((normalize_text(a), normalize_text(b))))

def load_existing_pairs():
    existing = set()

    for filename in SOURCE_FILES:
        path = DATASET_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required dataset missing: {path}")

        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, 1):
                if not line.strip():
                    continue

                item = json.loads(line)
                a = item.get("text_a", item.get("sentence_a"))
                b = item.get("text_b", item.get("sentence_b"))
                label = normalize_label(item.get("label"))

                if not isinstance(a, str) or not isinstance(b, str):
                    raise ValueError(
                        f"Sentence fields invalid: {filename}:{line_number}"
                    )
                if label is None:
                    raise ValueError(
                        f"Label invalid: {filename}:{line_number}"
                    )

                existing.add(pair_key(a, b))

    return existing

def make_candidates():
    same = []
    different = []

    # SAME: different phrasings from the same fact group.
    for category, sentences in FACTS:
        for a, b in combinations(sentences, 2):
            same.append({
                "text_a": a,
                "text_b": b,
                "label": 1,
                "category": category,
                "factor": "PARAPHRASE",
            })

    # DIFFERENT: sentences expressing separate facts in the same domain.
    # These candidates require semantic review before training.
    for (category_a, sentences_a), (category_b, sentences_b) in combinations(FACTS, 2):
        if category_a != category_b:
            continue

        for a in sentences_a:
            for b in sentences_b:
                different.append({
                    "text_a": a,
                    "text_b": b,
                    "label": 0,
                    "category": category_a,
                    "factor": "DIFFERENT_FACT",
                })

    return same, different

def main():
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_DIR}")

    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT.name} already exists. It will not be overwritten."
        )

    existing = load_existing_pairs()
    same_candidates, different_candidates = make_candidates()

    selected = []
    seen = set(existing)

    for label, candidates in (
        (1, same_candidates),
        (0, different_candidates),
    ):
        added = 0

        for item in candidates:
            key = pair_key(item["text_a"], item["text_b"])

            if key in seen:
                continue

            seen.add(key)
            selected.append(item)
            added += 1

            if added == 100:
                break

        print(f"Label {label}: selected {added}/100")

    counts = Counter(item["label"] for item in selected)

    if counts[1] != 100 or counts[0] != 100:
        print("\nSTOP: Not enough unique candidates.")
        print("SAME available:", counts[1])
        print("DIFFERENT available:", counts[0])
        print("No output file created.")
        return

    # Write only to a new file, never to existing datasets.
    with OUTPUT.open("x", encoding="utf-8") as file:
        for index, item in enumerate(selected, 1):
            record = {
                "id": f"exp_v1_{index:03d}",
                **item,
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Verify the output file.
    with OUTPUT.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    keys = [pair_key(item["text_a"], item["text_b"]) for item in records]
    output_counts = Counter(item["label"] for item in records)

    print("\nExpansion file:", OUTPUT)
    print("Total records:", len(records))
    print("SAME:", output_counts[1])
    print("DIFFERENT:", output_counts[0])
    print("Unique pairs:", len(set(keys)))
    print("Internal duplicate pairs:", len(keys) - len(set(keys)))
    print("Existing datasets were not modified.")
    print("Review DIFFERENT labels before using this data for training.")

if __name__ == "__main__":
    main()

