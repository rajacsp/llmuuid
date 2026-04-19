"""SynthID tournament-based watermarking algorithm."""

from llmuuid.algorithms.synthid.synthid import SynthID, SynthIDConfig, SynthIDLogitsProcessor, SynthIDUtils
from llmuuid.algorithms.registry import AlgorithmRegistry

AlgorithmRegistry.register("SynthID", SynthID, SynthIDConfig)

__all__ = ["SynthID", "SynthIDConfig", "SynthIDLogitsProcessor", "SynthIDUtils"]
