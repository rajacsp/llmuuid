"""Pipeline for watermark detection evaluation."""

from __future__ import annotations

from enum import Enum, auto

from llmuuid.algorithms.base import BaseAlgorithm
from llmuuid.evaluation.datasets.base import BaseDataset
from llmuuid.evaluation.editors.base import BaseTextEditor
from llmuuid.exceptions import InvalidTextSourceModeError


class DetectionPipelineReturnType(Enum):
    """Return type of the watermark detection pipeline."""
    FULL = auto()
    SCORES = auto()
    IS_WATERMARKED = auto()


class WatermarkDetectionResult:
    """Result of a single watermark detection evaluation entry."""

    def __init__(self, generated_or_retrieved_text: str, edited_text: str, detect_result: dict) -> None:
        self.generated_or_retrieved_text = generated_or_retrieved_text
        self.edited_text = edited_text
        self.detect_result = detect_result


class WatermarkDetectionPipeline:
    """Base pipeline for watermark detection across a dataset."""

    def __init__(
        self,
        dataset: BaseDataset,
        text_editor_list: list[BaseTextEditor] | None = None,
        show_progress: bool = True,
        return_type: DetectionPipelineReturnType = DetectionPipelineReturnType.SCORES,
    ) -> None:
        self.dataset = dataset
        self.text_editor_list = text_editor_list or []
        self.show_progress = show_progress
        self.return_type = return_type

    def _edit_text(self, text: str, prompt: str | None = None) -> str:
        """Apply all text editors in sequence."""
        for editor in self.text_editor_list:
            text = editor.edit(text, prompt)
        return text

    def _generate_or_retrieve_text(self, dataset_index: int, algorithm: BaseAlgorithm) -> str:
        """Generate or retrieve text for the given index. Override in subclasses."""
        raise NotImplementedError

    def _get_iterable(self) -> range:
        """Return an iterable over dataset indices. Override in subclasses."""
        raise NotImplementedError

    def _get_progress_bar(self, iterable):
        """Wrap iterable with a progress bar if enabled."""
        if self.show_progress:
            try:
                from tqdm import tqdm
                return tqdm(iterable, desc="Detection", leave=True)
            except ImportError:
                pass
        return iterable

    def evaluate(self, algorithm: BaseAlgorithm) -> list:
        """Run detection evaluation across the dataset.

        Args:
            algorithm: The watermark algorithm instance.

        Returns:
            Results based on the configured return_type.
        """
        results: list[WatermarkDetectionResult] = []
        bar = self._get_progress_bar(self._get_iterable())

        for index in bar:
            text = self._generate_or_retrieve_text(index, algorithm)
            edited = self._edit_text(text, self.dataset.get_prompt(index))
            detect_result = algorithm.detect_watermark(edited, return_dict=True)
            results.append(WatermarkDetectionResult(text, edited, detect_result))

        if self.return_type == DetectionPipelineReturnType.FULL:
            return results
        elif self.return_type == DetectionPipelineReturnType.SCORES:
            return [r.detect_result["score"] for r in results]
        elif self.return_type == DetectionPipelineReturnType.IS_WATERMARKED:
            return [r.detect_result["is_watermarked"] for r in results]
        return results


class WatermarkedTextDetectionPipeline(WatermarkDetectionPipeline):
    """Pipeline that generates watermarked text and runs detection."""

    def _get_iterable(self) -> range:
        return range(self.dataset.prompt_nums)

    def _generate_or_retrieve_text(self, dataset_index: int, algorithm: BaseAlgorithm) -> str:
        prompt = self.dataset.get_prompt(dataset_index)
        return algorithm.generate_watermarked_text(prompt)


class UnWatermarkedTextDetectionPipeline(WatermarkDetectionPipeline):
    """Pipeline that retrieves or generates unwatermarked text and runs detection."""

    def __init__(
        self,
        dataset: BaseDataset,
        text_editor_list: list[BaseTextEditor] | None = None,
        text_source_mode: str = "natural",
        show_progress: bool = True,
        return_type: DetectionPipelineReturnType = DetectionPipelineReturnType.SCORES,
    ) -> None:
        if text_source_mode not in ("natural", "generated"):
            raise InvalidTextSourceModeError(text_source_mode, ["natural", "generated"])
        super().__init__(dataset, text_editor_list, show_progress, return_type)
        self.text_source_mode = text_source_mode

    def _get_iterable(self) -> range:
        if self.text_source_mode == "natural":
            return range(self.dataset.natural_text_nums)
        return range(self.dataset.prompt_nums)

    def _generate_or_retrieve_text(self, dataset_index: int, algorithm: BaseAlgorithm) -> str:
        if self.text_source_mode == "natural":
            return self.dataset.get_natural_text(dataset_index)
        prompt = self.dataset.get_prompt(dataset_index)
        return algorithm.generate_unwatermarked_text(prompt)
