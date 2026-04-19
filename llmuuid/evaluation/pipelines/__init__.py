"""Evaluation pipelines for detection and quality analysis."""

from llmuuid.evaluation.pipelines.detection import (
    DetectionPipelineReturnType,
    UnWatermarkedTextDetectionPipeline,
    WatermarkDetectionPipeline,
    WatermarkDetectionResult,
    WatermarkedTextDetectionPipeline,
)
from llmuuid.evaluation.pipelines.quality import (
    QualityPipeline,
    QualityPipelineReturnType,
    TextQualityComparisonResult,
)

__all__ = [
    "DetectionPipelineReturnType",
    "WatermarkDetectionPipeline",
    "WatermarkDetectionResult",
    "WatermarkedTextDetectionPipeline",
    "UnWatermarkedTextDetectionPipeline",
    "QualityPipeline",
    "QualityPipelineReturnType",
    "TextQualityComparisonResult",
]
