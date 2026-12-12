import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


class TrainingDataset(Dataset):

    def __init__(self, dataset_file=None):

        if dataset_file is None:
            self.dataset_file = (
                Path(__file__).parent.parent
                / "dataset"
                / "tokenized_data.jsonl"
            )
        else:
            self.dataset_file = Path(dataset_file)

        self.records = self._load_data()


    def _load_data(self):

        if not self.dataset_file.exists():

            raise FileNotFoundError(
                f"Tokenized dataset not found: {self.dataset_file}"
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
                "Tokenized dataset is empty."
            )

        return records


    def __len__(self):

        return len(self.records)


    def __getitem__(self, index):

        token_ids = self.records[index]["token_ids"]

        input_ids = torch.tensor(
            token_ids[:-1],
            dtype=torch.long
        )

        target_ids = torch.tensor(
            token_ids[1:],
            dtype=torch.long
        )

        return input_ids, target_ids


if __name__ == "__main__":

    dataset = TrainingDataset()

    print(
        "=== PERSONAL AI TRAINING DATASET ==="
    )

    print(
        f"Number of records: {len(dataset)}"
    )

    input_ids, target_ids = dataset[0]

    print(
        f"Input shape: {input_ids.shape}"
    )

    print(
        f"Target shape: {target_ids.shape}"
    )

    print(
        "TRAINING DATASET: WORKING"
    )