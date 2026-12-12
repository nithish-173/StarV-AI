import json
from datetime import datetime, timezone
from pathlib import Path


class ImprovementDataset:

    def __init__(self):
        self.dataset_file = (
            Path(__file__).resolve().parent.parent
            / "dataset"
            / "improvement_candidates.json"
        )

        self.dataset_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.candidates = self._load()

    def _load(self):
        if not self.dataset_file.exists():
            return []

        try:
            with open(
                self.dataset_file,
                "r",
                encoding="utf-8",
            ) as file:
                data = json.load(file)

            return data if isinstance(data, list) else []

        except (json.JSONDecodeError, OSError):
            return []

    def _save(self):
        temp_file = self.dataset_file.with_suffix(".tmp")

        with open(
            temp_file,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                self.candidates,
                file,
                indent=4,
                ensure_ascii=False,
            )

        temp_file.replace(self.dataset_file)

    def add_candidate(
        self,
        task,
        input_data,
        expected_output,
        actual_output,
        reason,
        score=None,
    ):
        candidate = {
            "id": len(self.candidates) + 1,
            "task": task,
            "input": input_data,
            "expected_output": expected_output,
            "actual_output": actual_output,
            "reason": reason,
            "score": score,
            "status": "pending_review",
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        self.candidates.append(candidate)
        self._save()

        return candidate

    def get_pending(self):
        return [
            candidate
            for candidate in self.candidates
            if candidate["status"] == "pending_review"
        ]

    def approve(self, candidate_id):
        for candidate in self.candidates:
            if candidate["id"] == candidate_id:
                candidate["status"] = "approved"
                self._save()
                return True

        return False

    def reject(self, candidate_id):
        for candidate in self.candidates:
            if candidate["id"] == candidate_id:
                candidate["status"] = "rejected"
                self._save()
                return True

        return False

    def get_approved(self):
        return [
            candidate
            for candidate in self.candidates
            if candidate["status"] == "approved"
        ]

    def get_all(self):
        return list(self.candidates)