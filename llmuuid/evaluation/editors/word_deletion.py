"""Word deletion text editor for robustness testing."""

import random

from llmuuid.evaluation.editors.base import BaseTextEditor


class WordDeletion(BaseTextEditor):
    """Randomly delete a fraction of words from the input text.

    Args:
        ratio: Fraction of words to delete (0.0 to 1.0).
    """

    def __init__(self, ratio: float) -> None:
        self.ratio = ratio

    def edit(self, text: str, reference: str | None = None) -> str:
        """Delete words randomly from the text.

        Returns unchanged text when ratio=0.0, empty string when ratio=1.0.
        """
        if not text:
            return text

        word_list = text.split()
        edited_words = [word for word in word_list if random.random() >= self.ratio]
        return " ".join(edited_words)
