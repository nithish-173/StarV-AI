import json
import importlib.util
from pathlib import Path


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AI_CORE_PATH = PROJECT_ROOT / "ai_core"

DATASET_PATH = PROJECT_ROOT / "learning" / "dataset"

TRAINING_DATA_FILE = DATASET_PATH / "training_data.jsonl"

TOKENIZED_DATA_FILE = DATASET_PATH / "tokenized_data.jsonl"

VOCABULARY_FILE = AI_CORE_PATH / "vocabulary.json"


# --------------------------------------------------
# Load tokenizer directly from ai-core/tokenizer.py
# --------------------------------------------------

TOKENIZER_PATH = AI_CORE_PATH / "tokenizer.py"

tokenizer_spec = importlib.util.spec_from_file_location(
    "personal_ai_tokenizer",
    TOKENIZER_PATH
)

tokenizer_module = importlib.util.module_from_spec(
    tokenizer_spec
)

tokenizer_spec.loader.exec_module(
    tokenizer_module
)

SimpleTokenizer = tokenizer_module.SimpleTokenizer


# --------------------------------------------------
# Dataset Tokenizer
# --------------------------------------------------

class DatasetTokenizer:

    def __init__(self):

        self.dataset_file = TRAINING_DATA_FILE

        self.output_file = TOKENIZED_DATA_FILE

        self.vocabulary_file = VOCABULARY_FILE


    # --------------------------------------------------
    # Load training records
    # --------------------------------------------------

    def load_records(self):

        if not self.dataset_file.exists():

            raise FileNotFoundError(
                f"Training dataset not found:\n"
                f"{self.dataset_file}"
            )

        records = []

        with open(
            self.dataset_file,
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                line = line.strip()

                if line:

                    records.append(
                        json.loads(line)
                    )

        if not records:

            raise ValueError(
                "training_data.jsonl is empty."
            )

        return records


    # --------------------------------------------------
    # Build vocabulary
    # --------------------------------------------------

    def build_tokenizer(self, records):

        tokenizer = SimpleTokenizer()

        texts = [
            record["text"]
            for record in records
        ]

        tokenizer.build_vocabulary(texts)

        return tokenizer


    # --------------------------------------------------
    # Tokenize dataset
    # --------------------------------------------------

    def tokenize(self):

        print("Loading training dataset...")

        records = self.load_records()

        print(
            f"Training records found: {len(records)}"
        )

        tokenizer = self.build_tokenizer(records)

        print(
            f"Vocabulary created: "
            f"{len(tokenizer.vocab)} tokens"
        )

        self.output_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        tokenized_count = 0

        with open(
            self.output_file,
            "w",
            encoding="utf-8"
        ) as file:

            for record in records:

                token_ids = tokenizer.encode(
                    record["text"]
                )

                tokenized_record = {
                    "type": record["type"],
                    "lesson_id": record["lesson_id"],
                    "token_ids": token_ids
                }

                file.write(
                    json.dumps(
                        tokenized_record
                    ) + "\n"
                )

                tokenized_count += 1

        tokenizer.save(
            self.vocabulary_file
        )

        return (
            tokenized_count,
            len(tokenizer.vocab)
        )


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    print(
        "=== PERSONAL AI DATASET TOKENIZER ==="
    )

    tokenizer = DatasetTokenizer()

    record_count, vocab_size = (
        tokenizer.tokenize()
    )

    print(
        f"\nRecords tokenized: {record_count}"
    )

    print(
        f"Vocabulary size: {vocab_size}"
    )

    print(
        "\nTokenized dataset created at:"
    )

    print(
        TOKENIZED_DATA_FILE
    )

    print(
        "\nDATASET TOKENIZATION: WORKING"
    )