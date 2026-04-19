"""Evaluation module for watermark detection and text quality analysis."""

from llmuuid.evaluation.metrics.success_rate import DynamicThresholdSuccessRateCalculator
from llmuuid.evaluation.pipelines.detection import (
    DetectionPipelineReturnType,
    UnWatermarkedTextDetectionPipeline,
    WatermarkDetectionPipeline,
    WatermarkedTextDetectionPipeline,
)
from llmuuid.evaluation.pipelines.quality import (
    QualityPipeline,
    QualityPipelineReturnType,
)

__all__ = [
    "WatermarkDetectionPipeline",
    "WatermarkedTextDetectionPipeline",
    "UnWatermarkedTextDetectionPipeline",
    "DetectionPipelineReturnType",
    "QualityPipeline",
    "QualityPipelineReturnType",
    "DynamicThresholdSuccessRateCalculator",
]
