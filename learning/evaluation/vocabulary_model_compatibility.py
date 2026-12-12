import json
from pathlib import Path

import torch


class VocabularyModelCompatibility:
    """
    Verifies that a tokenizer vocabulary and a model checkpoint
    are compatible before evaluation or inference.
    """

    def __init__(
        self,
        vocabulary_path,
        model_path
    ):
        self.vocabulary_path = Path(
            vocabulary_path
        )

        self.model_path = Path(
            model_path
        )

    # ==========================================================
    # LOAD VOCABULARY
    # ==========================================================

    def load_vocabulary(self):

        if not self.vocabulary_path.exists():
            raise FileNotFoundError(
                f"Vocabulary file not found: "
                f"{self.vocabulary_path}"
            )

        with open(
            self.vocabulary_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if "vocabulary" in data:

            vocabulary = data["vocabulary"]

        else:

            vocabulary = data

        return {
            str(token): int(index)
            for token, index
            in vocabulary.items()
        }

    # ==========================================================
    # LOAD MODEL CHECKPOINT
    # ==========================================================

    def load_checkpoint(self):

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: "
                f"{self.model_path}"
            )

        checkpoint = torch.load(
            self.model_path,
            map_location="cpu"
        )

        return checkpoint

    # ==========================================================
    # GET MODEL VOCABULARY SIZE
    # ==========================================================

    def get_model_vocabulary_size(
        self,
        checkpoint
    ):

        # ------------------------------------------------------
        # Standard checkpoint format
        # ------------------------------------------------------

        if isinstance(
            checkpoint,
            dict
        ):

            if "vocab_size" in checkpoint:

                return int(
                    checkpoint["vocab_size"]
                )

            # --------------------------------------------------
            # Try to infer from model state dictionary
            # --------------------------------------------------

            state_dict = checkpoint.get(
                "model_state_dict"
            )

            if state_dict:

                for name, tensor in state_dict.items():

                    if (
                        "token_embedding.weight"
                        in name
                    ):

                        return int(
                            tensor.shape[0]
                        )

        raise ValueError(
            "Unable to determine model vocabulary size."
        )

    # ==========================================================
    # VALIDATE
    # ==========================================================

    def validate(self):

        vocabulary = self.load_vocabulary()

        checkpoint = self.load_checkpoint()

        tokenizer_vocab_size = len(
            vocabulary
        )

        model_vocab_size = (
            self.get_model_vocabulary_size(
                checkpoint
            )
        )

        errors = []

        # ------------------------------------------------------
        # Vocabulary size
        # ------------------------------------------------------

        if (
            tokenizer_vocab_size
            != model_vocab_size
        ):

            errors.append(
                "Vocabulary size mismatch: "
                f"tokenizer={tokenizer_vocab_size}, "
                f"model={model_vocab_size}"
            )

        # ------------------------------------------------------
        # Vocabulary IDs
        # ------------------------------------------------------

        ids = list(
            vocabulary.values()
        )

        if len(ids) != len(set(ids)):

            errors.append(
                "Vocabulary contains duplicate IDs."
            )

        expected_ids = set(
            range(
                tokenizer_vocab_size
            )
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
        # Required special tokens
        # ------------------------------------------------------

        required_tokens = {
            "<PAD>": 0,
            "<UNK>": 1,
            "<BOS>": 2,
            "<EOS>": 3
        }

        for token, expected_id in (
            required_tokens.items()
        ):

            if token not in vocabulary:

                errors.append(
                    f"Missing special token: {token}"
                )

            elif vocabulary[token] != expected_id:

                errors.append(
                    f"Incorrect ID for {token}: "
                    f"expected={expected_id}, "
                    f"actual={vocabulary[token]}"
                )

        # ------------------------------------------------------
        # Result
        # ------------------------------------------------------

        return {
            "compatible": len(errors) == 0,
            "tokenizer_vocab_size":
                tokenizer_vocab_size,
            "model_vocab_size":
                model_vocab_size,
            "errors": errors
        }

    # ==========================================================
    # REPORT
    # ==========================================================

    def report(self):

        result = self.validate()

        print(
            "================================"
        )
        print(
            "VOCABULARY-MODEL COMPATIBILITY"
        )
        print(
            "================================"
        )

        print(
            f"\nTokenizer vocabulary: "
            f"{result['tokenizer_vocab_size']}"
        )

        print(
            f"Model vocabulary: "
            f"{result['model_vocab_size']}"
        )

        if result["compatible"]:

            print(
                "\nCompatibility: PASS"
            )

        else:

            print(
                "\nCompatibility: FAIL"
            )

            print(
                "\nErrors:"
            )

            for error in result["errors"]:

                print(
                    f" - {error}"
                )

        print(
            "\n================================"
        )

        return result


if __name__ == "__main__":

    checker = VocabularyModelCompatibility(
        vocabulary_path=(
            "ai_core/"
            "semantic_vocabulary_rebuilt.json"
        ),
        model_path=(
            "ai_core/"
            "semantic_transformer_paraphrase.pt"
        )
    )

    result = checker.report()

    if not result["compatible"]:

        raise SystemExit(
            1
        )