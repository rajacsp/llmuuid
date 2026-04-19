"""Algorithm registry and WatermarkEngine facade."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig
    from llmuuid.config.model_config import ModelConfig


class AlgorithmRegistry:
    """Central registry mapping algorithm names to (algorithm_class, config_class) tuples.

    Algorithms self-register at import time. Third-party algorithms can register
    via ``AlgorithmRegistry.register()`` without modifying library source.
    """

    _registry: dict[str, tuple[type, type]] = {}

    @classmethod
    def register(cls, name: str, algorithm_class: type, config_class: type) -> None:
        """Register a new algorithm.

        Validates that *algorithm_class* exposes the required interface methods.

        Args:
            name: Canonical algorithm name (e.g. ``"KGW"``).
            algorithm_class: Class implementing :class:`BaseAlgorithm`.
            config_class: Corresponding config class.

        Raises:
            TypeError: If *algorithm_class* is missing required methods.
        """
        required = {
            "generate_watermarked_text",
            "generate_unwatermarked_text",
            "detect_watermark",
        }
        missing = required - set(dir(algorithm_class))
        if missing:
            raise TypeError(
                f"Algorithm class {algorithm_class.__name__} missing required "
                f"methods: {', '.join(sorted(missing))}"
            )
        cls._registry[name] = (algorithm_class, config_class)

    @classmethod
    def get(cls, name: str) -> tuple[type, type]:
        """Return ``(algorithm_class, config_class)`` for *name*.

        Raises:
            ValueError: If *name* is not registered, listing available algorithms.
        """
        if name not in cls._registry:
            available = ", ".join(sorted(cls._registry)) or "(none)"
            raise ValueError(
                f"Unknown algorithm '{name}'. Available algorithms: {available}"
            )
        return cls._registry[name]

    @classmethod
    def available(cls) -> list[str]:
        """Return a sorted list of registered algorithm names."""
        return sorted(cls._registry)


class WatermarkEngine:
    """Facade for loading watermark algorithms by name.

    Example::

        algo = WatermarkEngine.load("KGW", model_config, gamma=0.5, delta=2.0)
        text = algo.generate_watermarked_text("Hello world")
    """

    @staticmethod
    def load(
        algorithm_name: str,
        model_config: "ModelConfig",
        config_path: str | None = None,
        **kwargs,
    ) -> "BaseAlgorithm":
        """Load an algorithm by name from the registry.

        Args:
            algorithm_name: Registered algorithm name.
            model_config: A :class:`ModelConfig` instance.
            config_path: Optional path to a JSON config file.
            **kwargs: Override values merged on top of file-based config.

        Returns:
            An initialized algorithm instance.

        Raises:
            ValueError: If *algorithm_name* is not registered.
        """
        algo_cls, config_cls = AlgorithmRegistry.get(algorithm_name)
        config = config_cls(config_path, model_config, **kwargs)
        return algo_cls(config)
