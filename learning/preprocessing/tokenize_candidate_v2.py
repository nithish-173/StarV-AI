import json
import importlib.util
import os
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATASET = (
    PROJECT_ROOT / "learning" / "dataset"
    / "training_data_candidate_v2.jsonl"
)

VOCABULARY_FILE = (
    PROJECT_ROOT / "ai_core" / "vocabulary_candidate_v2.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "learning" / "dataset"
    / "tokenized_data_candidate_v4.jsonl"
)

TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "tokenizer.py"


def load_tokenizer():
    spec = importlib.util.spec_from_file_location(
        "candidate_tokenizer",
        TOKENIZER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    tokenizer = module.SimpleTokenizer()
    tokenizer.load(VOCABULARY_FILE)

    return tokenizer


def validate_vocabulary(vocab):
    required = {
        "<PAD>": 0,
        "<UNK>": 1,
        "<BOS>": 2,
        "<EOS>": 3
    }

    if any(vocab.get(k) != v for k, v in required.items()):
        raise ValueError("Special token IDs are incorrect.")

    ids = list(vocab.values())

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate vocabulary IDs detected.")

    if sorted(ids) != list(range(len(ids))):
        raise ValueError("Vocabulary IDs are not contiguous.")


def main():
    for path in (RAW_DATASET, VOCABULARY_FILE, TOKENIZER_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Preserving existing output: {OUTPUT_FILE}"
        )

    with RAW_DATASET.open("r", encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not records:
        raise ValueError("Raw candidate dataset is empty.")

    tokenizer = load_tokenizer()
    vocabulary = tokenizer.vocab
    validate_vocabulary(vocabulary)

    tokenized_records = []
    total_tokens = 0
    unknown_tokens = 0

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Invalid record at index {index}")

        text = record.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Invalid text at index {index}")

        if not record.get("type") or not record.get("lesson_id"):
            raise ValueError(f"Missing metadata at index {index}")

        token_ids = tokenizer.encode(text)

        if len(token_ids) < 2:
            raise ValueError(f"Sequence too short at index {index}")

        if any(
            not isinstance(token_id, int)
            or token_id < 0
            or token_id >= len(vocabulary)
            for token_id in token_ids
        ):
            raise ValueError(f"Invalid token ID at index {index}")

        unknown_tokens += token_ids.count(vocabulary["<UNK>"])
        total_tokens += len(token_ids)

        tokenized_record = {
            key: value
            for key, value in record.items()
            if key != "text"
        }
        tokenized_record["token_ids"] = token_ids

        tokenized_records.append(tokenized_record)

    if len(tokenized_records) != len(records):
        raise ValueError("Record count mismatch.")

    fd, temp_name = tempfile.mkstemp(
        prefix="candidate_v4_",
        suffix=".tmp",
        dir=OUTPUT_FILE.parent
    )
    os.close(fd)
    temp_path = Path(temp_name)

    try:
        with temp_path.open("w", encoding="utf-8") as file:
            for record in tokenized_records:
                file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

        with temp_path.open("r", encoding="utf-8") as file:
            verified = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        if len(verified) != len(records):
            raise ValueError("Written record count mismatch.")

        for original, generated in zip(records, verified):
            for key, value in original.items():
                if key != "text" and generated.get(key) != value:
                    raise ValueError(
                        f"Metadata mismatch: {key}"
                    )

            if "token_ids" not in generated:
                raise ValueError("Missing token_ids in output.")

        # Rename fails rather than replacing an existing destination.
        temp_path.rename(OUTPUT_FILE)

    finally:
        if temp_path.exists():
            temp_path.unlink()

    print("\n=== CANDIDATE V2 TOKENIZATION SUMMARY ===")
    print("Raw records:", len(records))
    print("Tokenized records:", len(verified))
    print("Vocabulary size:", len(vocabulary))
    print("Total tokens:", total_tokens)
    print("Unknown tokens:", unknown_tokens)
    print(
        "Token coverage:",
        f"{(1 - unknown_tokens / total_tokens) * 100:.2f}%"
    )
    print("Metadata preservation: PASSED")
    print("Token ID validation: PASSED")
    print("Output:", OUTPUT_FILE.name)
    print("TOKENIZATION: SUCCESS")


if __name__ == "__main__":
    main()
