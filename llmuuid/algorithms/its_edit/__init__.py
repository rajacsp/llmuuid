"""ITSEdit algorithm — inverse-transform-sampling watermark with edit-distance detection."""

from llmuuid.algorithms.its_edit.its_edit import ITSEdit, ITSEditConfig
from llmuuid.algorithms.registry import AlgorithmRegistry

AlgorithmRegistry.register("ITSEdit", ITSEdit, ITSEditConfig)

__all__ = ["ITSEdit", "ITSEditConfig"]
