"""Unbiased algorithm — distribution-preserving watermark."""

from llmuuid.algorithms.unbiased.unbiased import Unbiased, UnbiasedConfig
from llmuuid.algorithms.registry import AlgorithmRegistry

AlgorithmRegistry.register("Unbiased", Unbiased, UnbiasedConfig)

__all__ = ["Unbiased", "UnbiasedConfig"]
