"""KGW (Kirchenbauer Green-list Watermark) algorithm."""

from llmuuid.algorithms.kgw.kgw import KGW, KGWConfig, KGWLogitsProcessor, KGWUtils
from llmuuid.algorithms.registry import AlgorithmRegistry

AlgorithmRegistry.register("KGW", KGW, KGWConfig)

__all__ = ["KGW", "KGWConfig", "KGWLogitsProcessor", "KGWUtils"]
