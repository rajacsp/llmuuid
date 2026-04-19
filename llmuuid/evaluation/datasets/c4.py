"""C4 dataset implementation."""

import json

from llmuuid.evaluation.datasets.base import BaseDataset


class C4Dataset(BaseDataset):
    """Dataset class for C4 dataset.

    Loads prompts and natural text from a JSON-lines file.
    """

    def __init__(self, data_source: str, max_samples: int = 200):
        super().__init__(max_samples)
        self.data_source = data_source
        self.load_data()

    def load_data(self) -> None:
        """Load data from the C4 dataset file."""
        with open(self.data_source, "r") as f:
            lines = f.readlines()
        for line in lines[: self.max_samples]:
            item = json.loads(line)
            self.prompts.append(item["prompt"])
            self.natural_texts.append(item["natural_text"])
