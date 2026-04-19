"""Dynamic threshold success rate calculator for watermark detection evaluation."""

from __future__ import annotations

from llmuuid.exceptions import ConfigurationError


class _DetectionResult:
    """Internal helper pairing a gold label with a detection score."""

    __slots__ = ("gold_label", "score")

    def __init__(self, gold_label: bool, score: float) -> None:
        self.gold_label = gold_label
        self.score = score


class DynamicThresholdSuccessRateCalculator:
    """Compute TPR, FPR, F1, accuracy at an optimal or FPR-constrained threshold.

    Args:
        rule: Threshold selection strategy — ``'best'`` maximises F1,
              ``'target_fpr'`` finds the threshold achieving the target FPR.
        target_fpr: Required when *rule* is ``'target_fpr'``.
        reverse: If ``False`` (default), higher scores indicate watermarked.
                 If ``True``, lower scores indicate watermarked.
        labels: Metric keys to include in the output dict.
    """

    def __init__(
        self,
        rule: str = "best",
        target_fpr: float | None = None,
        reverse: bool = False,
        labels: list[str] | None = None,
    ) -> None:
        if rule not in ("best", "target_fpr"):
            raise ConfigurationError(f"Invalid rule: '{rule}'. Choose 'best' or 'target_fpr'.")
        if rule == "target_fpr":
            if target_fpr is None:
                raise ConfigurationError("target_fpr must be set when rule is 'target_fpr'.")
            if not isinstance(target_fpr, (float, int)) or not (0 <= target_fpr <= 1):
                raise ConfigurationError("target_fpr must be a number in [0, 1].")

        self.rule = rule
        self.target_fpr = target_fpr
        self.reverse = reverse
        self.labels = labels or ["TPR", "FPR", "F1", "ACC"]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_metrics(self, inputs: list[_DetectionResult], threshold: float) -> dict[str, float]:
        """Compute classification metrics at a given threshold."""
        if not self.reverse:
            TP = sum(1 for x in inputs if x.score >= threshold and x.gold_label)
            FP = sum(1 for x in inputs if x.score >= threshold and not x.gold_label)
            TN = sum(1 for x in inputs if x.score < threshold and not x.gold_label)
            FN = sum(1 for x in inputs if x.score < threshold and x.gold_label)
        else:
            TP = sum(1 for x in inputs if x.score <= threshold and x.gold_label)
            FP = sum(1 for x in inputs if x.score <= threshold and not x.gold_label)
            TN = sum(1 for x in inputs if x.score > threshold and not x.gold_label)
            FN = sum(1 for x in inputs if x.score > threshold and x.gold_label)

        tpr = TP / (TP + FN) if (TP + FN) else 0.0
        fpr = FP / (FP + TN) if (FP + TN) else 0.0
        tnr = TN / (TN + FP) if (TN + FP) else 0.0
        fnr = FN / (FN + TP) if (FN + TP) else 0.0
        precision = TP / (TP + FP) if (TP + FP) else 0.0
        recall = tpr
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        acc = (TP + TN) / len(inputs) if inputs else 0.0

        return {
            "TPR": tpr, "FPR": fpr, "TNR": tnr, "FNR": fnr,
            "P": precision, "R": recall, "F1": f1, "ACC": acc,
        }

    def _find_best_threshold(self, sorted_inputs: list[_DetectionResult]) -> float:
        """Find threshold that maximises F1."""
        best_threshold = 0.0
        best_f1 = -1.0
        for i in range(len(sorted_inputs) - 1):
            threshold = (sorted_inputs[i].score + sorted_inputs[i + 1].score) / 2
            metrics = self._compute_metrics(sorted_inputs, threshold)
            if metrics["F1"] > best_f1:
                best_f1 = metrics["F1"]
                best_threshold = threshold
        return best_threshold

    def _find_threshold_by_fpr(self, sorted_inputs: list[_DetectionResult]) -> float:
        """Find threshold achieving the target FPR."""
        threshold = 0.0
        for i in range(len(sorted_inputs) - 1):
            threshold = (sorted_inputs[i].score + sorted_inputs[i + 1].score) / 2
            metrics = self._compute_metrics(sorted_inputs, threshold)
            if metrics["FPR"] <= self.target_fpr:
                break
        return threshold

    def _find_threshold(self, inputs: list[_DetectionResult]) -> float:
        """Select threshold based on the configured rule."""
        sorted_inputs = sorted(inputs, key=lambda x: x.score, reverse=self.reverse)
        if self.rule == "best":
            return self._find_best_threshold(sorted_inputs)
        return self._find_threshold_by_fpr(sorted_inputs)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def calculate(
        self,
        watermarked_scores: list[float],
        non_watermarked_scores: list[float],
    ) -> dict[str, float]:
        """Compute success-rate metrics.

        Args:
            watermarked_scores: Detection scores for watermarked text.
            non_watermarked_scores: Detection scores for non-watermarked text.

        Returns:
            Dict of metric name → value, filtered by *labels*.
        """
        inputs = [_DetectionResult(True, s) for s in watermarked_scores] + \
                 [_DetectionResult(False, s) for s in non_watermarked_scores]
        threshold = self._find_threshold(inputs)
        metrics = self._compute_metrics(inputs, threshold)
        return {k: v for k, v in metrics.items() if k in self.labels}
