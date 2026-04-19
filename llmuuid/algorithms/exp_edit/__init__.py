"""EXPEdit algorithm — exponential watermark with edit-distance detection."""

from llmuuid.algorithms.exp_edit.exp_edit import EXPEdit, EXPEditConfig
from llmuuid.algorithms.registry import AlgorithmRegistry

AlgorithmRegistry.register("EXPEdit", EXPEdit, EXPEditConfig)

__all__ = ["EXPEdit", "EXPEditConfig"]
