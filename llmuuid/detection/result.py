"""Structured result model for watermark detection."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DetectionResult:
    """Result of a watermark detection operation.

    Attributes:
        is_watermarked: Whether the text was classified as watermarked.
        score: Algorithm-specific detection score (z-score, p-value, etc.).
        threshold: Threshold used for the watermark decision.
    """

    is_watermarked: bool
    score: float
    threshold: float

    def to_dict(self) -> dict:
        """Serialize to a plain dictionary."""
        return {
            "is_watermarked": self.is_watermarked,
            "score": self.score,
            "threshold": self.threshold,
        }

    @classmethod
    def from_dict(cls, data: dict) -> DetectionResult:
        """Deserialize from a dictionary."""
        return cls(
            is_watermarked=data["is_watermarked"],
            score=data["score"],
            threshold=data["threshold"],
        )
