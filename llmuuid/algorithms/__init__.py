"""Watermark algorithm implementations and registry."""

from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig, BaseLogitsProcessor
from llmuuid.algorithms.registry import AlgorithmRegistry, WatermarkEngine

# Import algorithm submodules to trigger auto-registration.
import llmuuid.algorithms.kgw  # noqa: F401
import llmuuid.algorithms.unigram  # noqa: F401
import llmuuid.algorithms.exp  # noqa: F401
import llmuuid.algorithms.dip  # noqa: F401
import llmuuid.algorithms.synthid  # noqa: F401
import llmuuid.algorithms.sweet  # noqa: F401
import llmuuid.algorithms.upv  # noqa: F401
import llmuuid.algorithms.ewd  # noqa: F401
import llmuuid.algorithms.unbiased  # noqa: F401
import llmuuid.algorithms.exp_edit  # noqa: F401
import llmuuid.algorithms.its_edit  # noqa: F401
import llmuuid.algorithms.exp_gumbel  # noqa: F401

__all__ = [
    "BaseAlgorithm",
    "BaseAlgorithmConfig",
    "BaseLogitsProcessor",
    "AlgorithmRegistry",
    "WatermarkEngine",
]
