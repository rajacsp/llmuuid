"""Base dataset abstraction for evaluation pipelines."""

from abc import ABC, abstractmethod


class BaseDataset(ABC):
    """Abstract base class for evaluation datasets."""

    def __init__(self, max_samples: int = 200):
        self.max_samples = max_samples
        self.prompts: list[str] = []
        self.natural_texts: list[str] = []
        self.references: list = []

    @property
    def prompt_nums(self) -> int:
        """Return the number of prompts."""
        return len(self.prompts)

    @property
    def natural_text_nums(self) -> int:
        """Return the number of natural texts."""
        return len(self.natural_texts)

    def get_prompt(self, index: int) -> str:
        """Return the prompt at the specified index.

        Raises:
            IndexError: If index is out of range.
        """
        if index < 0 or index >= len(self.prompts):
            raise IndexError(
                f"Prompt index {index} out of range for dataset with {len(self.prompts)} prompts"
            )
        return self.prompts[index]

    def get_natural_text(self, index: int) -> str:
        """Return the natural text at the specified index.

        Raises:
            IndexError: If index is out of range.
        """
        if index < 0 or index >= len(self.natural_texts):
            raise IndexError(
                f"Natural text index {index} out of range for dataset with {len(self.natural_texts)} entries"
            )
        return self.natural_texts[index]

    @abstractmethod
    def load_data(self) -> None:
        """Load and process data to populate prompts and natural_texts."""
        ...
