"""SWEET algorithm — semantic-aware entropy-based watermark."""

from llmuuid.algorithms.sweet.sweet import SWEET, SWEETConfig
from llmuuid.algorithms.registry import AlgorithmRegistry

AlgorithmRegistry.register("SWEET", SWEET, SWEETConfig)

__all__ = ["SWEET", "SWEETConfig"]
