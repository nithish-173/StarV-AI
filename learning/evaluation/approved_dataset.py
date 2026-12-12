import json
from pathlib import Path


class ApprovedDataset:

    def __init__(self):
        self.source_file = (
            Path(__file__).resolve().parent.parent
            / "dataset"
            / "improvement_candidates.json"
        )

        self.output_file = (
            Path(__file__).resolve().parent.parent
            / "dataset"
            / "approved_training_data.jsonl"
        )

    def get_approved_candidates(self):
        if not self.source_file.exists():
            return []

        try:
            with open(
                self.source_file,
                "r",
                encoding="utf-8",
            ) as file:
                candidates = json.load(file)

        except (json.JSONDecodeError, OSError):
            return []

        if not isinstance(candidates, list):
            return []

        return [
            candidate
            for candidate in candidates
            if candidate.get("status") == "approved"
        ]

    def export(self):
        approved = self.get_approved_candidates()

        self.output_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(
            self.output_file,
            "w",
            encoding="utf-8",
        ) as file:

            for candidate in approved:
                training_record = {
                    "input": candidate.get("input"),
                    "output": candidate.get(
                        "expected_output"
                    ),
                    "task": candidate.get("task"),
                    "reason": candidate.get("reason"),
                }

                file.write(
                    json.dumps(
                        training_record,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        return {
            "approved_count": len(approved),
            "output_file": str(self.output_file),
        }

    def read_training_data(self):
        if not self.output_file.exists():
            return []

        records = []

        with open(
            self.output_file,
            "r",
            encoding="utf-8",
        ) as file:

            for line in file:
                line = line.strip()

                if not line:
                    continue

                records.append(
                    json.loads(line)
                )

        return records