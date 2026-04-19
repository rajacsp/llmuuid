"""Base class for text quality analyzers."""

from abc import ABC, abstractmethod


class BaseQualityAnalyzer(ABC):
    """Abstract base class for text quality analysis.

    All quality analyzers must implement the `analyze` method to compute
    a numeric quality score for the given text.
    """

    @abstractmethod
    def analyze(self, text: str, **kwargs) -> float:
        """Compute a quality score for the input text.

        Args:
            text: The input text to analyze.
            **kwargs: Additional arguments (e.g., reference text).

        Returns:
            A numeric quality score.
        """
        ...
