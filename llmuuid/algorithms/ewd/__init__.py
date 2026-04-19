"""EWD algorithm — entropy-weighted detection watermark."""

from llmuuid.algorithms.ewd.ewd import EWD, EWDConfig
from llmuuid.algorithms.registry import AlgorithmRegistry

AlgorithmRegistry.register("EWD", EWD, EWDConfig)

__all__ = ["EWD", "EWDConfig"]
