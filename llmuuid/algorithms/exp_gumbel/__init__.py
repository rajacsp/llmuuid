"""EXPGumbel algorithm — Gumbel noise watermark with adjustable temperature."""

from llmuuid.algorithms.exp_gumbel.exp_gumbel import EXPGumbel, EXPGumbelConfig
from llmuuid.algorithms.registry import AlgorithmRegistry

AlgorithmRegistry.register("EXPGumbel", EXPGumbel, EXPGumbelConfig)

__all__ = ["EXPGumbel", "EXPGumbelConfig"]
