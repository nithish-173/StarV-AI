import json
from pathlib import Path

import torch


class VocabularyModelCompatibilityV2:

    def __init__(self):

        self.root = Path(__file__).parents[2]

        self.vocabulary_file = (
            self.root
            / "ai_core"
            / "semantic_transformer_paraphrase_v2_vocabulary.json"
        )

        self.model_file = (
            self.root
            / "ai_core"
            / "semantic_transformer_paraphrase_v2.pt"
        )

        self.vocabulary = None
        self.model_vocab_size = None
        self.errors = []

    def load_vocabulary(self):

        if not self.vocabulary_file.exists():

            self.errors.append(
                f"Vocabulary file not found: "
                f"{self.vocabulary_file}"
            )

            return False

        with open(
            self.vocabulary_file,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if "vocabulary" in data:

            self.vocabulary = data["vocabulary"]

        else:

            self.vocabulary = data

        return True

    def load_model(self):

        if not self.model_file.exists():

            self.errors.append(
                f"Model file not found: "
                f"{self.model_file}"
            )

            return False

        checkpoint = torch.load(
            self.model_file,
            map_location="cpu"
        )

        if "model_state_dict" in checkpoint:

            state_dict = checkpoint["model_state_dict"]

        else:

            state_dict = checkpoint

        self.model_vocab_size = checkpoint.get(
            "vocab_size"
        )

        if self.model_vocab_size is None:

            embedding = (
                state_dict["token_embedding.weight"]
            )

            self.model_vocab_size = (
                embedding.shape[0]
            )

        return True

    def validate_vocabulary(self):

        if self.vocabulary is None:
            return False

        token_ids = list(
            self.vocabulary.values()
        )

        # Check unique IDs
        if len(token_ids) != len(set(token_ids)):

            self.errors.append(
                "Vocabulary contains duplicate token IDs."
            )

        # Check continuous IDs
        expected_ids = list(
            range(len(token_ids))
        )

        if sorted(token_ids) != expected_ids:

            self.errors.append(
                "Vocabulary IDs are not continuous."
            )

        # Required special tokens
        required_tokens = {
            "<PAD>": 0,
            "<UNK>": 1,
            "<BOS>": 2,
            "<EOS>": 3
        }

        for token, expected_id in (
            required_tokens.items()
        ):

            actual_id = self.vocabulary.get(token)

            if actual_id != expected_id:

                self.errors.append(
                    f"Special token mismatch: "
                    f"{token}="
                    f"{actual_id}, "
                    f"expected={expected_id}"
                )

        return True

    def check_size(self):

        if self.vocabulary is None:
            return False

        tokenizer_size = len(
            self.vocabulary
        )

        if tokenizer_size != self.model_vocab_size:

            self.errors.append(
                "Vocabulary size mismatch: "
                f"tokenizer={tokenizer_size}, "
                f"model={self.model_vocab_size}"
            )

            return False

        return True

    def run(self):

        print("================================")
        print("V2 VOCABULARY-MODEL COMPATIBILITY")
        print("================================")

        print(
            "\n[1] Loading V2 vocabulary..."
        )

        vocabulary_loaded = (
            self.load_vocabulary()
        )

        if not vocabulary_loaded:

            self.report()
            return False

        print(
            f"Tokenizer vocabulary: "
            f"{len(self.vocabulary)}"
        )

        print(
            "\n[2] Loading V2 model..."
        )

        model_loaded = self.load_model()

        if not model_loaded:

            self.report()
            return False

        print(
            f"Model vocabulary: "
            f"{self.model_vocab_size}"
        )

        print(
            "\n[3] Validating vocabulary..."
        )

        self.validate_vocabulary()

        print(
            "\n[4] Checking vocabulary-model size..."
        )

        self.check_size()

        return self.report()

    def report(self):

        print(
            "\n================================"
        )

        if self.errors:

            print(
                "Compatibility: FAIL"
            )

            print(
                "\nErrors:"
            )

            for error in self.errors:

                print(
                    f" - {error}"
                )

            print(
                "\n================================"
            )

            return False

        print(
            "Compatibility: PASS"
        )

        print(
            "\nVocabulary and model are compatible."
        )

        print(
            "\n================================"
        )

        return True


if __name__ == "__main__":

    checker = (
        VocabularyModelCompatibilityV2()
    )

    success = checker.run()

    if not success:

        raise SystemExit(1)