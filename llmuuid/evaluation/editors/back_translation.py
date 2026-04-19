"""Back translation text editor for robustness testing."""

from typing import Callable

from translate import Translator

from llmuuid.evaluation.editors.base import BaseTextEditor


def _default_to_intermediary() -> Callable[[str], str]:
    return Translator(from_lang="en", to_lang="zh").translate


def _default_to_source() -> Callable[[str], str]:
    return Translator(from_lang="zh", to_lang="en").translate


class BackTranslation(BaseTextEditor):
    """Translate text to an intermediary language and back.

    This simulates a paraphrasing attack by round-tripping through
    machine translation.

    Args:
        translate_to_intermediary: Function to translate to intermediary language.
        translate_to_source: Function to translate back to source language.
    """

    def __init__(
        self,
        translate_to_intermediary: Callable[[str], str] | None = None,
        translate_to_source: Callable[[str], str] | None = None,
    ) -> None:
        self.translate_to_intermediary = (
            translate_to_intermediary or _default_to_intermediary()
        )
        self.translate_to_source = translate_to_source or _default_to_source()

    def edit(self, text: str, reference: str | None = None) -> str:
        """Translate text to intermediary language and back."""
        intermediary_text = self.translate_to_intermediary(text)
        return self.translate_to_source(intermediary_text)
