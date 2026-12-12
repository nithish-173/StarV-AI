import json
from pathlib import Path


class SemanticDatasetManager:

    def __init__(self, dataset_file=None):

        if dataset_file is None:

            dataset_file = (
                Path(__file__).parent
                / "semantic_pairs.jsonl"
            )

        self.dataset_file = Path(
            dataset_file
        )

        self.dataset_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # =========================================================
    # VALIDATE PAIR
    # =========================================================

    def validate_pair(
        self,
        text_a,
        text_b,
        label
    ):

        if not isinstance(text_a, str):
            return False

        if not isinstance(text_b, str):
            return False

        if not text_a.strip():
            return False

        if not text_b.strip():
            return False

        if label not in (0, 1):
            return False

        return True

    # =========================================================
    # CHECK DUPLICATE
    # =========================================================

    def exists(
        self,
        text_a,
        text_b,
        label=None
    ):

        if not self.dataset_file.exists():
            return False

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

                same_order = (
                    item.get("text_a", "").strip().lower()
                    ==
                    text_a.strip().lower()
                    and
                    item.get("text_b", "").strip().lower()
                    ==
                    text_b.strip().lower()
                )

                reverse_order = (
                    item.get("text_a", "").strip().lower()
                    ==
                    text_b.strip().lower()
                    and
                    item.get("text_b", "").strip().lower()
                    ==
                    text_a.strip().lower()
                )

                if same_order or reverse_order:

                    if label is None:
                        return True

                    if item.get("label") == label:
                        return True

        return False

    # =========================================================
    # ADD PAIR
    # =========================================================

    def add_pair(
        self,
        text_a,
        text_b,
        label
    ):

        if not self.validate_pair(
            text_a,
            text_b,
            label
        ):

            return {
                "success": False,
                "message": "Invalid semantic pair."
            }

        if self.exists(
            text_a,
            text_b
        ):

            return {
                "success": False,
                "message": "Semantic pair already exists."
            }

        item = {
            "text_a": text_a.strip(),
            "text_b": text_b.strip(),
            "label": int(label)
        }

        with open(
            self.dataset_file,
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    item,
                    ensure_ascii=False
                )
                + "\n"
            )

        return {
            "success": True,
            "message": "Semantic pair added.",
            "item": item
        }

    # =========================================================
    # LOAD
    # =========================================================

    def load(self):

        pairs = []

        if not self.dataset_file.exists():
            return pairs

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

                if self.validate_pair(
                    item.get("text_a"),
                    item.get("text_b"),
                    item.get("label")
                ):

                    pairs.append(item)

        return pairs

    # =========================================================
    # STATISTICS
    # =========================================================

    def statistics(self):

        pairs = self.load()

        same = sum(
            1
            for pair in pairs
            if pair["label"] == 1
        )

        different = sum(
            1
            for pair in pairs
            if pair["label"] == 0
        )

        return {
            "total": len(pairs),
            "same": same,
            "different": different
        }


if __name__ == "__main__":

    manager = SemanticDatasetManager()

    print(
        manager.statistics()
    )