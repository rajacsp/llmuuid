"""DIP (Distribution-Preserving) watermark algorithm."""

from llmuuid.algorithms.dip.dip import DIP, DIPConfig, DIPLogitsProcessor, DIPUtils
from llmuuid.algorithms.registry import AlgorithmRegistry

AlgorithmRegistry.register("DIP", DIP, DIPConfig)

__all__ = ["DIP", "DIPConfig", "DIPLogitsProcessor", "DIPUtils"]
