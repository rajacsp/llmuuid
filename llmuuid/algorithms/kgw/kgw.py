"""KGW (Kirchenbauer Green-list Watermark) algorithm implementation.

Adapted from the MarkLLM reference (THU-BPM) into the llmuuid package structure.
"""

from __future__ import annotations

from functools import partial
from math import sqrt

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig, BaseLogitsProcessor
from llmuuid.config.model_config import ModelConfig
from llmuuid.exceptions import EmptyTextError


class KGWConfig(BaseAlgorithmConfig):
    """Configuration for the KGW algorithm.

    Parameters (via config_dict):
        gamma: Green-list fraction (0–1).
        delta: Logit bias added to green-list tokens.
        hash_key: Integer seed for the PRF permutation.
        prefix_length: Number of preceding tokens used for seeding.
        z_threshold: Z-score threshold for watermark detection.
        f_scheme: Hash-function variant — "time", "additive", "skip", or "min".
        window_scheme: Green-list scheme — "left" or "self".
    """

    def initialize_parameters(self) -> None:
        self.gamma: float = self.config_dict.get("gamma", 0.5)
        self.delta: float = self.config_dict.get("delta", 2.0)
        self.hash_key: int = self.config_dict.get("hash_key", 15485863)
        self.prefix_length: int = self.config_dict.get("prefix_length", 1)
        self.z_threshold: float = self.config_dict.get("z_threshold", 4.0)
        self.f_scheme: str = self.config_dict.get("f_scheme", "time")
        self.window_scheme: str = self.config_dict.get("window_scheme", "left")

    @property
    def algorithm_name(self) -> str:
        return "KGW"


class KGWUtils:
    """Utility helpers for KGW green-list computation and z-score scoring."""

    def __init__(self, config: KGWConfig) -> None:
        self.config = config
        self.rng = torch.Generator(device=config.device)
        self.rng.manual_seed(config.hash_key)
        self.prf = torch.randperm(
            config.vocab_size, device=config.device, generator=self.rng
        )
        self._f_scheme_map = {
            "time": self._f_time,
            "additive": self._f_additive,
            "skip": self._f_skip,
            "min": self._f_min,
        }
        self._window_scheme_map = {
            "left": self._get_greenlist_ids_left,
            "self": self._get_greenlist_ids_self,
        }

    # ---- f-scheme variants ----

    def _f(self, input_ids: torch.LongTensor) -> int:
        return int(self._f_scheme_map[self.config.f_scheme](input_ids))

    def _f_time(self, input_ids: torch.LongTensor):
        result = 1
        for i in range(self.config.prefix_length):
            result *= input_ids[-1 - i].item()
        return self.prf[result % self.config.vocab_size]

    def _f_additive(self, input_ids: torch.LongTensor):
        result = 0
        for i in range(self.config.prefix_length):
            result += input_ids[-1 - i].item()
        return self.prf[result % self.config.vocab_size]

    def _f_skip(self, input_ids: torch.LongTensor):
        return self.prf[input_ids[-self.config.prefix_length].item()]

    def _f_min(self, input_ids: torch.LongTensor):
        return min(
            self.prf[input_ids[-1 - i].item()]
            for i in range(self.config.prefix_length)
        )

    # ---- window-scheme variants ----

    def get_greenlist_ids(self, input_ids: torch.LongTensor) -> torch.LongTensor:
        return self._window_scheme_map[self.config.window_scheme](input_ids)

    def _get_greenlist_ids_left(self, input_ids: torch.LongTensor) -> torch.LongTensor:
        self.rng.manual_seed(
            (self.config.hash_key * self._f(input_ids)) % self.config.vocab_size
        )
        greenlist_size = int(self.config.vocab_size * self.config.gamma)
        vocab_permutation = torch.randperm(
            self.config.vocab_size, device=input_ids.device, generator=self.rng
        )
        return vocab_permutation[:greenlist_size]

    def _get_greenlist_ids_self(self, input_ids: torch.LongTensor) -> list[int]:
        greenlist_size = int(self.config.vocab_size * self.config.gamma)
        greenlist_ids: list[int] = []
        f_x = self._f(input_ids)
        for k in range(self.config.vocab_size):
            h_k = f_x * int(self.prf[k])
            self.rng.manual_seed(h_k % self.config.vocab_size)
            vocab_permutation = torch.randperm(
                self.config.vocab_size, device=input_ids.device, generator=self.rng
            )
            if k in vocab_permutation[:greenlist_size]:
                greenlist_ids.append(k)
        return greenlist_ids

    # ---- scoring ----

    def _compute_z_score(self, observed_count: int, T: int) -> float:
        expected = self.config.gamma
        numer = observed_count - expected * T
        denom = sqrt(T * expected * (1 - expected))
        return numer / denom

    def score_sequence(self, input_ids: torch.Tensor) -> tuple[float, list[int]]:
        """Return (z_score, green_token_flags) for *input_ids*."""
        num_scored = len(input_ids) - self.config.prefix_length
        if num_scored < 1:
            raise ValueError(
                f"Need at least {self.config.prefix_length + 1} tokens to score "
                f"(prefix_length={self.config.prefix_length})."
            )

        green_count = 0
        flags: list[int] = [-1] * self.config.prefix_length

        for idx in range(self.config.prefix_length, len(input_ids)):
            greenlist_ids = self.get_greenlist_ids(input_ids[:idx])
            if input_ids[idx] in greenlist_ids:
                green_count += 1
                flags.append(1)
            else:
                flags.append(0)

        z_score = self._compute_z_score(green_count, num_scored)
        return z_score, flags


class KGWLogitsProcessor(LogitsProcessor):
    """Logits processor that biases green-list token logits by delta."""

    def __init__(self, config: KGWConfig, utils: KGWUtils) -> None:
        self.config = config
        self.utils = utils

    def _calc_greenlist_mask(
        self, scores: torch.FloatTensor, greenlist_token_ids: list
    ) -> torch.BoolTensor:
        mask = torch.zeros_like(scores)
        for b_idx in range(len(greenlist_token_ids)):
            mask[b_idx][greenlist_token_ids[b_idx]] = 1
        return mask.bool()

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if input_ids.shape[-1] < self.config.prefix_length:
            return scores

        batched_greenlist_ids = []
        for b_idx in range(input_ids.shape[0]):
            batched_greenlist_ids.append(
                self.utils.get_greenlist_ids(input_ids[b_idx])
            )

        green_mask = self._calc_greenlist_mask(scores, batched_greenlist_ids)
        scores[green_mask] = scores[green_mask] + self.config.delta
        return scores


class KGW(BaseAlgorithm):
    """KGW (Kirchenbauer Green-list Watermark) algorithm.

    Embeds a watermark by biasing green-list token logits during generation
    and detects it via z-score analysis of green-list token counts.
    """

    def __init__(self, config: KGWConfig) -> None:
        self.config = config
        self.utils = KGWUtils(config)
        self.logits_processor = KGWLogitsProcessor(config, self.utils)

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
