import json
from pathlib import Path


class SemanticDataset:

    def __init__(self, dataset_file=None):

        if dataset_file is None:
            dataset_file = (
                Path(__file__).parent /
                "semantic_pairs.jsonl"
            )

        self.dataset_file = Path(dataset_file)

    # =========================================================
    # LOAD DATASET
    # =========================================================

    def load(self):

        if not self.dataset_file.exists():
            return []

        pairs = []

        with open(
            self.dataset_file,
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                line = line.strip()

                if not line:
                    continue

                try:

                    item = json.loads(line)

                except json.JSONDecodeError:

                    continue

                if not self.validate(item):
                    continue

                pairs.append(item)

        return pairs

    # =========================================================
    # VALIDATE
    # =========================================================

    def validate(self, item):

        required_fields = {
            "text_a",
            "text_b",
            "label"
        }

        if not required_fields.issubset(
            item.keys()
        ):
            return False

        if not isinstance(
            item["text_a"],
            str
        ):
            return False

        if not isinstance(
            item["text_b"],
            str
        ):
            return False

        if item["label"] not in (0, 1):
            return False

        return True

    # =========================================================
    # GET PAIRS
    # =========================================================

    def get_pairs(self):

        return self.load()

    # =========================================================
    # GET LABEL COUNTS
    # =========================================================

    def get_label_counts(self):

        pairs = self.load()

        same = 0
        different = 0

        for pair in pairs:

            if pair["label"] == 1:
                same += 1

            else:
                different += 1

        return {
            "same": same,
            "different": different,
            "total": len(pairs)
        }

    # =========================================================
    # GET TRAINING DATA
    # =========================================================

    def get_training_data(self):

        pairs = self.load()

        training_data = []

        for pair in pairs:

            training_data.append({
                "text_a": pair["text_a"],
                "text_b": pair["text_b"],
                "label": pair["label"]
            })

        return training_data

    # =========================================================
    # LENGTH
    # =========================================================

    def __len__(self):

        return len(self.load())