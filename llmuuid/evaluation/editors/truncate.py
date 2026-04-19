"""Truncate prompt text editor for robustness testing."""

from llmuuid.evaluation.editors.base import BaseTextEditor


class TruncatePrompt(BaseTextEditor):
    """Remove the original prompt prefix from generated text.

    Uses the reference parameter as the prompt to strip from the beginning
    of the text, returning only the generated continuation.
    """

    def edit(self, text: str, reference: str | None = None) -> str:
        """Truncate the prompt from the text.

        Args:
            text: The full generated text (prompt + continuation).
            reference: The original prompt to remove.

        Returns:
            Text with the prompt prefix removed, or unchanged if no reference.
        """
        if reference is not None:
            prompt_word_count = len(reference.split())
            return " ".join(text.split()[prompt_word_count:])
        return text
