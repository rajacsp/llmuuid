"""Pipeline for text quality analysis evaluation."""

from __future__ import annotations

from enum import Enum, auto

from llmuuid.algorithms.base import BaseAlgorithm
from llmuuid.evaluation.analyzers.base import BaseQualityAnalyzer
from llmuuid.evaluation.datasets.base import BaseDataset
from llmuuid.evaluation.editors.base import BaseTextEditor
from llmuuid.exceptions import InvalidTextSourceModeError


class QualityPipelineReturnType(Enum):
    """Return type of the quality analysis pipeline."""
    FULL = auto()
    SCORES = auto()
    MEAN_SCORES = auto()


class TextQualityComparisonResult:
    """Result of a single quality comparison entry."""

    def __init__(
        self,
        watermarked_text: str,
        unwatermarked_text: str,
        watermarked_quality_scores: dict[str, float],
        unwatermarked_quality_scores: dict[str, float],
    ) -> None:
        self.watermarked_text = watermarked_text
        self.unwatermarked_text = unwatermarked_text
        self.watermarked_quality_scores = watermarked_quality_scores
        self.unwatermarked_quality_scores = unwatermarked_quality_scores


class QualityPipeline:
    """Pipeline for comparing text quality between watermarked and unwatermarked text."""

    def __init__(
        self,
        dataset: BaseDataset,
        analyzers: list[BaseQualityAnalyzer] | None = None,
        watermarked_text_editor_list: list[BaseTextEditor] | None = None,
        unwatermarked_text_editor_list: list[BaseTextEditor] | None = None,
        unwatermarked_text_source: str = "natural",
        show_progress: bool = True,
        return_type: QualityPipelineReturnType = QualityPipelineReturnType.MEAN_SCORES,
    ) -> None:
        if unwatermarked_text_source not in ("natural", "generated"):
            raise InvalidTextSourceModeError(unwatermarked_text_source, ["natural", "generated"])

        self.dataset = dataset
        self.analyzers = analyzers or []
        self.watermarked_text_editor_list = watermarked_text_editor_list or []
        self.unwatermarked_text_editor_list = unwatermarked_text_editor_list or []
        self.unwatermarked_text_source = unwatermarked_text_source
        self.show_progress = show_progress
        self.return_type = return_type

    def _get_progress_bar(self, iterable):
        """Wrap iterable with a progress bar if enabled."""
        if self.show_progress:
            try:
                from tqdm import tqdm
                return tqdm(iterable, desc="Quality", leave=True)
            except ImportError:
                pass
        return iterable

    def _edit_text(self, text: str, editors: list[BaseTextEditor], prompt: str | None = None) -> str:
        """Apply editors in sequence."""
        for editor in editors:
            text = editor.edit(text, prompt)
        return text

    def _get_unwatermarked_text(self, algorithm: BaseAlgorithm, index: int) -> str:
        """Retrieve or generate unwatermarked text."""
        if self.unwatermarked_text_source == "natural":
            return self.dataset.get_natural_text(index)
        prompt = self.dataset.get_prompt(index)
        return algorithm.generate_unwatermarked_text(prompt)

    def evaluate(self, algorithm: BaseAlgorithm) -> list | dict:
        """Run quality evaluation across the dataset.

        Args:
            algorithm: The watermark algorithm instance.

        Returns:
            Results based on the configured return_type.
        """
        results: list[TextQualityComparisonResult] = []
        bar = self._get_progress_bar(range(self.dataset.prompt_nums))

        for index in bar:
            prompt = self.dataset.get_prompt(index)

            watermarked_text = algorithm.generate_watermarked_text(prompt)
            unwatermarked_text = self._get_unwatermarked_text(algorithm, index)

            edited_wm = self._edit_text(watermarked_text, self.watermarked_text_editor_list, prompt)
            edited_uwm = self._edit_text(unwatermarked_text, self.unwatermarked_text_editor_list, prompt)

            wm_scores: dict[str, float] = {}
            uwm_scores: dict[str, float] = {}

            for analyzer in self.analyzers:
                name = analyzer.__class__.__name__
                wm_scores[name] = analyzer.analyze(edited_wm)
                uwm_scores[name] = analyzer.analyze(edited_uwm)

            results.append(TextQualityComparisonResult(edited_wm, edited_uwm, wm_scores, uwm_scores))

        if self.return_type == QualityPipelineReturnType.FULL:
            return results
        elif self.return_type == QualityPipelineReturnType.SCORES:
            return [
                {"watermarked": r.watermarked_quality_scores, "unwatermarked": r.unwatermarked_quality_scores}
                for r in results
            ]
        elif self.return_type == QualityPipelineReturnType.MEAN_SCORES:
            mean_wm: dict[str, float] = {}
            mean_uwm: dict[str, float] = {}
            if results:
                analyzer_names = results[0].watermarked_quality_scores.keys()
                n = len(results)
                for name in analyzer_names:
                    mean_wm[name] = sum(r.watermarked_quality_scores[name] for r in results) / n
                    mean_uwm[name] = sum(r.unwatermarked_quality_scores[name] for r in results) / n
            return {"watermarked": mean_wm, "unwatermarked": mean_uwm}
        return results
