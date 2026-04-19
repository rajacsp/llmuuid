"""Base class for text editors used in robustness testing."""

from abc import ABC, abstractmethod


class BaseTextEditor(ABC):
    """Abstract base class for text editing operations.

    All text editors must implement the `edit` method to apply
    transformations to input text for robustness evaluation.
    """

    @abstractmethod
    def edit(self, text: str, reference: str | None = None) -> str:
        """Apply an editing transformation to the input text.

        Args:
            text: The input text to edit.
            reference: Optional reference text (e.g., original prompt).

        Returns:
            The edited text.
        """
        ...
