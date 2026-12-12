import json
import re
from pathlib import Path


class SemanticTokenizer:

    UNK_TOKEN = "<UNK>"
    PAD_TOKEN = "<PAD>"

    def __init__(self, vocabulary_file=None):

        if vocabulary_file is None:
            vocabulary_file = (
                Path(__file__).parents[2]
                / "ai_core"
                / "semantic_vocabulary.json"
            )

        self.vocabulary_file = Path(
            vocabulary_file
        )

        self.token_to_id = {}
        self.id_to_token = {}

        self.load()

    # =========================================================
    # NORMALIZE
    # =========================================================

    def normalize(self, text):

        text = text.lower()

        text = re.sub(
            r"[^a-z0-9\s]",
            " ",
            text
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()

    # =========================================================
    # TOKENIZE
    # =========================================================

    def tokenize(self, text):

        normalized = self.normalize(text)

        if not normalized:
            return []

        return normalized.split()

    # =========================================================
    # BUILD VOCABULARY
    # =========================================================

    def build(self, texts):

        tokens = set()

        for text in texts:

            tokens.update(
                self.tokenize(text)
            )

        vocabulary = [
            self.PAD_TOKEN,
            self.UNK_TOKEN
        ]

        vocabulary.extend(
            sorted(tokens)
        )

        self.token_to_id = {
            token: index
            for index, token
            in enumerate(vocabulary)
        }

        self.id_to_token = {
            index: token
            for token, index
            in self.token_to_id.items()
        }

        self.save()

        return self.token_to_id

    # =========================================================
    # ENCODE
    # =========================================================

    def encode(self, text):

        tokens = self.tokenize(text)

        unk_id = self.token_to_id.get(
            self.UNK_TOKEN
        )

        return [
            self.token_to_id.get(
                token,
                unk_id
            )
            for token in tokens
        ]

    # =========================================================
    # DECODE
    # =========================================================

    def decode(self, token_ids):

        return [
            self.id_to_token.get(
                token_id,
                self.UNK_TOKEN
            )
            for token_id in token_ids
        ]

    # =========================================================
    # VOCABULARY SIZE
    # =========================================================

    def __len__(self):

        return len(
            self.token_to_id
        )

    # =========================================================
    # SAVE
    # =========================================================

    def save(self):

        self.vocabulary_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "token_to_id": self.token_to_id,
            "id_to_token": {
                str(key): value
                for key, value
                in self.id_to_token.items()
            }
        }

        with open(
            self.vocabulary_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False
            )

    # =========================================================
    # LOAD
    # =========================================================

    def load(self):

        if not self.vocabulary_file.exists():

            return

        try:

            with open(
                self.vocabulary_file,
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

            self.token_to_id = {
                key: int(value)
                for key, value
                in data.get(
                    "token_to_id",
                    {}
                ).items()
            }

            self.id_to_token = {
                int(key): value
                for key, value
                in data.get(
                    "id_to_token",
                    {}
                ).items()
            }

        except (
            json.JSONDecodeError,
            OSError,
            ValueError
        ):

            self.token_to_id = {}
            self.id_to_token = {}