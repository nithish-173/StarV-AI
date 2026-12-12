import json
from pathlib import Path
from datetime import datetime

from learning.dataset.semantic_tokenizer_v2 import SemanticTokenizerV2


class VocabularyRebuildSystem:
    """
    Rebuilds the Personal-AI vocabulary from approved datasets.

    Responsibilities:
    1. Collect text from approved datasets
    2. Build a deterministic vocabulary
    3. Validate vocabulary integrity
    4. Save the rebuilt vocabulary
    5. Generate rebuild metadata
    """

    def __init__(
        self,
        dataset_paths,
        output_path="ai_core/semantic_vocabulary_rebuilt.json",
        metadata_path="ai_core/semantic_vocabulary_rebuilt_metadata.json"
    ):
        self.dataset_paths = [
            Path(path)
            for path in dataset_paths
        ]

        self.output_path = Path(output_path)
        self.metadata_path = Path(metadata_path)

        self.tokenizer = SemanticTokenizerV2()

        self.texts = []
        self.dataset_statistics = {}

    # ==========================================================
    # LOAD DATASETS
    # ==========================================================

    def load_datasets(self):
        self.texts = []
        self.dataset_statistics = {}

        for dataset_path in self.dataset_paths:

            if not dataset_path.exists():
                raise FileNotFoundError(
                    f"Dataset not found: {dataset_path}"
                )

            count = 0

            with open(
                dataset_path,
                "r",
                encoding="utf-8"
            ) as file:

                for line_number, line in enumerate(
                    file,
                    start=1
                ):

                    line = line.strip()

                    if not line:
                        continue

                    try:
                        item = json.loads(line)

                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"Invalid JSON in "
                            f"{dataset_path} "
                            f"line {line_number}: {error}"
                        )

                    text_a = item.get(
                        "text_a",
                        ""
                    )

                    text_b = item.get(
                        "text_b",
                        ""
                    )

                    if text_a:
                        self.texts.append(
                            str(text_a)
                        )
                        count += 1

                    if text_b:
                        self.texts.append(
                            str(text_b)
                        )
                        count += 1

            self.dataset_statistics[
                str(dataset_path)
            ] = {
                "texts_loaded": count
            }

        return self.texts

    # ==========================================================
    # REBUILD VOCABULARY
    # ==========================================================

    def rebuild(self):

        if not self.texts:
            self.load_datasets()

        self.tokenizer.build_vocabulary(
            self.texts
        )

        return self.tokenizer.vocab

    # ==========================================================
    # VALIDATE VOCABULARY
    # ==========================================================

    def validate(self):

        vocab = self.tokenizer.vocab

        errors = []

        # ------------------------------------------------------
        # Required special tokens
        # ------------------------------------------------------

        required_tokens = [
            SemanticTokenizerV2.PAD_TOKEN,
            SemanticTokenizerV2.UNK_TOKEN,
            SemanticTokenizerV2.BOS_TOKEN,
            SemanticTokenizerV2.EOS_TOKEN
        ]

        for token in required_tokens:

            if token not in vocab:
                errors.append(
                    f"Missing special token: {token}"
                )

        # ------------------------------------------------------
        # Token IDs
        # ------------------------------------------------------

        ids = list(vocab.values())

        if len(ids) != len(set(ids)):
            errors.append(
                "Duplicate token IDs detected."
            )

        # ------------------------------------------------------
        # ID continuity
        # ------------------------------------------------------

        expected_ids = set(
            range(len(vocab))
        )

        actual_ids = set(
            int(index)
            for index in ids
        )

        if actual_ids != expected_ids:
            errors.append(
                "Vocabulary IDs are not continuous."
            )

        # ------------------------------------------------------
        # Reverse mapping
        # ------------------------------------------------------

        for token, index in vocab.items():

            reverse_token = (
                self.tokenizer.id_to_token.get(
                    int(index)
                )
            )

            if reverse_token != token:

                errors.append(
                    f"Reverse mapping mismatch: "
                    f"{token} -> {index}"
                )

        # ------------------------------------------------------
        # Unknown token
        # ------------------------------------------------------

        if vocab.get(
            SemanticTokenizerV2.UNK_TOKEN
        ) != 1:

            errors.append(
                "UNK token does not use expected ID 1."
            )

        # ------------------------------------------------------
        # Result
        # ------------------------------------------------------

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "vocabulary_size": len(vocab)
        }

    # ==========================================================
    # SAVE VOCABULARY
    # ==========================================================

    def save(self):

        validation = self.validate()

        if not validation["valid"]:

            raise ValueError(
                "Vocabulary validation failed:\n"
                + "\n".join(
                    validation["errors"]
                )
            )

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.tokenizer.save(
            self.output_path
        )

        metadata = {
            "version": "1.0",
            "created_at": datetime.now().isoformat(),
            "vocabulary_size": len(
                self.tokenizer.vocab
            ),
            "datasets": self.dataset_statistics,
            "special_tokens": (
                SemanticTokenizerV2.SPECIAL_TOKENS
            )
        }

        self.metadata_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            self.metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=2,
                ensure_ascii=False
            )

        return {
            "vocabulary_path": str(
                self.output_path
            ),
            "metadata_path": str(
                self.metadata_path
            ),
            "vocabulary_size": len(
                self.tokenizer.vocab
            )
        }

    # ==========================================================
    # FULL REBUILD PIPELINE
    # ==========================================================

    def run(self):

        print(
            "================================"
        )
        print(
            "VOCABULARY REBUILD SYSTEM"
        )
        print(
            "================================"
        )

        print(
            "\n[1] Loading datasets..."
        )

        self.load_datasets()

        print(
            f"Texts loaded: {len(self.texts)}"
        )

        print(
            "\n[2] Rebuilding vocabulary..."
        )

        self.rebuild()

        print(
            f"Vocabulary size: "
            f"{len(self.tokenizer.vocab)}"
        )

        print(
            "\n[3] Validating vocabulary..."
        )

        validation = self.validate()

        if validation["valid"]:

            print(
                "Validation: PASS"
            )

        else:

            print(
                "Validation: FAIL"
            )

            for error in validation["errors"]:
                print(
                    f" - {error}"
                )

            raise ValueError(
                "Vocabulary validation failed."
            )

        print(
            "\n[4] Saving vocabulary..."
        )

        result = self.save()

        print(
            f"Vocabulary saved: "
            f"{result['vocabulary_path']}"
        )

        print(
            f"Metadata saved: "
            f"{result['metadata_path']}"
        )

        print(
            "\n================================"
        )
        print(
            "VOCABULARY REBUILD COMPLETE"
        )
        print(
            "================================"
        )

        return result


if __name__ == "__main__":

    system = VocabularyRebuildSystem(
        dataset_paths=[
            "learning/dataset/semantic_pairs.jsonl",
            "learning/dataset/paraphrase_pairs.jsonl"
        ]
    )

    system.run()