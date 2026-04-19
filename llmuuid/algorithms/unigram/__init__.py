"""Unigram watermark algorithm."""

from llmuuid.algorithms.unigram.unigram import Unigram, UnigramConfig, UnigramLogitsProcessor, UnigramUtils
from llmuuid.algorithms.registry import AlgorithmRegistry

AlgorithmRegistry.register("Unigram", Unigram, UnigramConfig)

__all__ = ["Unigram", "UnigramConfig", "UnigramLogitsProcessor", "UnigramUtils"]
