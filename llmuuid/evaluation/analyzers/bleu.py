"""BLEU score calculator for text quality analysis."""

import sacrebleu

from llmuuid.evaluation.analyzers.base import BaseQualityAnalyzer


class BLEUCalculator(BaseQualityAnalyzer):
    """Compute BLEU score between generated text and a reference.

    Uses sacrebleu for standardized BLEU computation.
    """

    def analyze(self, text: str, **kwargs) -> float:
        """Calculate the BLEU score of the given text against a reference.

        Args:
            text: The generated text to evaluate.
            **kwargs: Must include 'reference' (str) for comparison.

        Returns:
            The BLEU score as a float.
        """
        reference = kwargs.get("reference", "")
        return sacrebleu.corpus_bleu([text], [[reference]]).score
