"""Log diversity analyzer for text quality analysis."""

import math

from llmuuid.evaluation.analyzers.base import BaseQualityAnalyzer


class LogDiversityAnalyzer(BaseQualityAnalyzer):
    """Compute log-diversity scores across configurable n-gram sizes.

    Measures lexical diversity by computing the ratio of unique n-grams
    to total n-grams, then combining into a single log-diversity score.
    Higher scores indicate more repetitive text.
    """

    def __init__(self, ngram_sizes: list[int] | None = None) -> None:
        """Initialize the log diversity analyzer.

        Args:
            ngram_sizes: List of n-gram sizes to evaluate. Defaults to [2, 3, 4].
        """
        self.ngram_sizes = ngram_sizes if ngram_sizes is not None else [2, 3, 4]

    def _eval_text(self, text: str, ngram: int) -> tuple[int, int]:
        """Count unique and total n-grams in the text.

        Args:
            text: The input text.
            ngram: The n-gram size.

        Returns:
            Tuple of (unique n-gram count, total n-gram count).
        """
        tokens = text.split()
        ngram_set: set[str] = set()
        total_ngrams = 0

        for i in range(len(tokens) - ngram + 1):
            ngram_set.add(" ".join(tokens[i : i + ngram]))
            total_ngrams += 1

        return len(ngram_set), total_ngrams

    def analyze(self, text: str, **kwargs) -> float:
        """Compute log-diversity score for the input text.

        Args:
            text: The input text to analyze.

        Returns:
            The log-diversity score as a float.
        """
        stripped_text = text.strip()
        diversity_scores: list[float] = []

        for n in self.ngram_sizes:
            unique, total = self._eval_text(stripped_text, n)
            if total > 0:
                diversity_scores.append(1 - (unique / total))
            else:
                diversity_scores.append(0.0)

        overall_diversity = 1.0
        for score in diversity_scores:
            overall_diversity *= 1 - score / 100

        log_diversity = -math.log(max(1 - overall_diversity, math.exp(-20)))
        return log_diversity
