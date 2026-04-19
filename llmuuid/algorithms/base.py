"""Base classes for watermark algorithms, configs, and logits processors."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Union

from llmuuid.config.loader import ConfigLoader
from llmuuid.config.model_config import ModelConfig


class BaseAlgorithmConfig:
    """Base configuration class for all watermark algorithms.

    Handles JSON config loading, kwarg merging, and serialization.

    Args:
        config_path: Path to a JSON config file, or None.
        model_config: A ModelConfig instance.
        **kwargs: Override values merged on top of file-based config.
    """

    def __init__(
        self,
        config_path: str | None,
        model_config: ModelConfig,
        **kwargs,
    ):
        self.config_dict: dict = (
            ConfigLoader.load(config_path) if config_path else {}
        )
        self.config_dict.update(kwargs)

        self.model_config = model_config
        self.generation_model = model_config.model
        self.generation_tokenizer = model_config.tokenizer
        self.vocab_size = model_config.vocab_size
        self.device = model_config.device
        self.gen_kwargs = model_config.gen_kwargs

        self.initialize_parameters()

    @abstractmethod
    def initialize_parameters(self) -> None:
        """Extract algorithm-specific parameters from config_dict."""

    @property
    @abstractmethod
    def algorithm_name(self) -> str:
        """Return the canonical algorithm name."""
        ...

    def to_json(self, path: str) -> None:
        """Serialize configuration to a JSON file.

        Includes algorithm_name in the output.

        Args:
            path: File path to write the JSON config.
        """
        data = {"algorithm_name": self.algorithm_name}
        data.update(self.config_dict)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def from_json(cls, path: str, model_config: ModelConfig) -> "BaseAlgorithmConfig":
        """Deserialize configuration from a JSON file.

        Args:
            path: File path to read the JSON config from.
            model_config: A ModelConfig instance.

        Returns:
            An instance of the config subclass.
        """
        return cls(config_path=path, model_config=model_config)


class BaseAlgorithm(ABC):
    """Abstract base class defining the uniform interface for all watermark algorithms."""

    config: BaseAlgorithmConfig

    @abstractmethod
    def generate_watermarked_text(self, prompt: str, **kwargs) -> str:
        """Generate text with the watermark signal embedded."""
        ...

    def generate_unwatermarked_text(self, prompt: str, **kwargs) -> str:
        """Generate text without any watermark signal."""
        encoded = self.config.generation_tokenizer(
            prompt, return_tensors="pt", add_special_tokens=True
        ).to(self.config.device)
        output = self.config.generation_model.generate(
            **encoded, **self.config.gen_kwargs
        )
        return self.config.generation_tokenizer.batch_decode(
            output, skip_special_tokens=True
        )[0]

    @abstractmethod
    def detect_watermark(
        self, text: str, return_dict: bool = True, **kwargs
    ) -> Union[dict, tuple]:
        """Detect watermark in the given text.

        Args:
            text: The text to analyze.
            return_dict: If True return a dict, otherwise a tuple.

        Returns:
            Detection result as dict or tuple.
        """
        ...


class BaseLogitsProcessor:
    """Base class for logits-modifying watermark processors."""

    def __call__(self, input_ids, scores):
        """Modify logits during generation. Override in subclasses."""
        raise NotImplementedError
