"""UPV algorithm — unforgeable publicly verifiable watermark."""

from llmuuid.algorithms.upv.upv import UPV, UPVConfig
from llmuuid.algorithms.registry import AlgorithmRegistry

AlgorithmRegistry.register("UPV", UPV, UPVConfig)

__all__ = ["UPV", "UPVConfig"]
