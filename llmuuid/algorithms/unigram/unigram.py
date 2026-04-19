"""Unigram watermark algorithm implementation.

Context-independent green-list watermark that uses only the hash_key
(no prefix tokens), making it robust to text reordering.

Adapted from the MarkLLM reference (THU-BPM) into the llmuuid package structure.
"""

from __future__ import annotations

import hashlib
from functools import partial
from math import sqrt

import numpy as np
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig
from llmuuid.config.model_config import ModelConfig
from llmuuid.exceptions import EmptyTextError


class UnigramConfig(BaseAlgorithmConfig):
    """Configuration for the Unigram algorithm.

    Parameters (via config_dict):
        gamma: Green-list fraction (0–1).
        delta: Logit bias added to green-list tokens.
        hash_key: Integer seed for the fixed green-list permutation.
        z_threshold: Z-score threshold for watermark detection.
    """

    def initialize_parameters(self) -> None:
        self.gamma: float = self.config_dict.get("gamma", 0.5)
        self.delta: float = self.config_dict.get("delta", 2.0)
        self.hash_key: int = self.config_dict.get("hash_key", 15485863)
        self.z_threshold: float = self.config_dict.get("z_threshold", 4.0)

    @property
    def algorithm_name(self) -> str:
        return "Unigram"


class UnigramUtils:
    """Utility helpers for Unigram green-list computation and z-score scoring."""

    def __init__(self, config: UnigramConfig) -> None:
        self.config = config
        # Build a fixed boolean mask: True = green-list token
        greenlist_size = int(config.gamma * config.vocab_size)
        self.mask = np.array(
            [True] * greenlist_size
            + [False] * (config.vocab_size - greenlist_size)
        )
        self.rng = np.random.default_rng(self._hash_fn(config.hash_key))
        self.rng.shuffle(self.mask)

    @staticmethod
    def _hash_fn(x: int) -> int:
        """Deterministic hash producing a 32-bit seed from an integer."""
        x = np.int64(x)
        return int.from_bytes(hashlib.sha256(x).digest()[:4], "little")

    def _compute_z_score(self, observed_count: int, T: int) -> float:
        expected = self.config.gamma
        numer = observed_count - expected * T
        denom = sqrt(T * expected * (1 - expected))
        return numer / denom

    def score_sequence(self, input_ids: torch.Tensor) -> tuple[float, list[int]]:
        """Return (z_score, green_token_flags) for *input_ids*."""
        num_scored = len(input_ids)
        if num_scored < 1:
            raise ValueError("Need at least 1 token to score.")

        green_count = 0
        flags: list[int] = []
        for idx in range(num_scored):
            token = input_ids[idx].item()
            if self.mask[token]:
                green_count += 1
                flags.append(1)
            else:
                flags.append(0)

        z_score = self._compute_z_score(green_count, num_scored)
        return z_score, flags


class UnigramLogitsProcessor(LogitsProcessor):
    """Logits processor that applies a fixed green-list bias independent of context."""

    def __init__(self, config: UnigramConfig, utils: UnigramUtils) -> None:
        self.config = config
        self.utils = utils
        self.green_list_mask = torch.tensor(utils.mask, dtype=torch.float32)

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        mask = torch.zeros_like(scores)
        for i in range(input_ids.shape[0]):
            mask[i] = self.green_list_mask.to(scores.device)
        scores[mask.bool()] = scores[mask.bool()] + self.config.delta
        return scores


class Unigram(BaseAlgorithm):
    """Unigram watermark algorithm.

    Uses a context-independent (fixed) green-list derived solely from hash_key,
    making the watermark robust to text reordering.
    """

    def __init__(self, config: UnigramConfig) -> None:
        self.config = config
        self.utils = UnigramUtils(config)
        self.logits_processor = UnigramLogitsProcessor(config, self.utils)

    def generate_watermarked_text(self, prompt: str, **kwargs) -> str:
        generate_fn = partial(
            self.config.generation_model.generate,
            logits_processor=LogitsProcessorList([self.logits_processor]),
            **self.config.gen_kwargs,
        )
        encoded = self.config.generation_tokenizer(
            prompt, return_tensors="pt", add_special_tokens=True
        ).to(self.config.device)
        output = generate_fn(**encoded)
        return self.config.generation_tokenizer.batch_decode(
            output, skip_special_tokens=True
        )[0]

    def detect_watermark(self, text: str, return_dict: bool = True, **kwargs):
        if not text or not text.strip():
            raise EmptyTextError("watermark detection")

        encoded = self.config.generation_tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )["input_ids"][0].to(self.config.device)

        z_score, _ = self.utils.score_sequence(encoded)
        is_watermarked = bool(z_score > self.config.z_threshold)

        if return_dict:
            return {
                "is_watermarked": is_watermarked,
                "score": z_score,
                "threshold": self.config.z_threshold,
            }
        return (is_watermarked, z_score)
