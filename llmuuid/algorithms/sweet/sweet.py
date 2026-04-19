"""SWEET (Semantic-aware Entropy-based Watermark) algorithm implementation.

Adapted from the MarkLLM reference (THU-BPM) into the llmuuid package structure.
SWEET extends KGW by only applying the green-list bias to high-entropy tokens,
preserving quality on low-entropy (predictable) tokens.
"""

from __future__ import annotations

from functools import partial
from math import sqrt

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig
from llmuuid.config.model_config import ModelConfig
from llmuuid.exceptions import EmptyTextError


class SWEETConfig(BaseAlgorithmConfig):
    """Configuration for the SWEET algorithm.

    Parameters (via config_dict):
        gamma: Green-list fraction (0–1).
        delta: Logit bias added to green-list tokens.
        hash_key: Integer seed for the PRF permutation.
        prefix_length: Number of preceding tokens used for seeding.
        z_threshold: Z-score threshold for watermark detection.
        entropy_threshold: Minimum entropy for a token position to receive bias.
    """

    def initialize_parameters(self) -> None:
        self.gamma: float = self.config_dict.get("gamma", 0.5)
        self.delta: float = self.config_dict.get("delta", 2.0)
        self.hash_key: int = self.config_dict.get("hash_key", 15485863)
        self.prefix_length: int = self.config_dict.get("prefix_length", 1)
        self.z_threshold: float = self.config_dict.get("z_threshold", 4.0)
        self.entropy_threshold: float = self.config_dict.get("entropy_threshold", 0.9)

    @property
    def algorithm_name(self) -> str:
        return "SWEET"


class SWEETUtils:
    """Utility helpers for SWEET green-list computation and entropy-weighted scoring."""

    def __init__(self, config: SWEETConfig) -> None:
        self.config = config
        self.rng = torch.Generator(device=config.device)

    def _seed_rng(self, input_ids: torch.LongTensor) -> None:
        """Seed RNG using the product of the last prefix_length token IDs."""
        time_result = 1
        for i in range(self.config.prefix_length):
            time_result *= input_ids[-1 - i].item()
        prev_token = time_result % self.config.vocab_size
        self.rng.manual_seed(self.config.hash_key * prev_token)

    def get_greenlist_ids(self, input_ids: torch.LongTensor) -> torch.LongTensor:
        """Compute green-list token IDs for the given context."""
        self._seed_rng(input_ids)
        greenlist_size = int(self.config.vocab_size * self.config.gamma)
        vocab_permutation = torch.randperm(
            self.config.vocab_size, device=input_ids.device, generator=self.rng
        )
        return vocab_permutation[:greenlist_size]

    def calculate_entropy(self, model, tokenized_text: torch.Tensor) -> list[float]:
        """Calculate per-token entropy from the model's output distribution."""
        with torch.no_grad():
            output = model(torch.unsqueeze(tokenized_text, 0), return_dict=True)
            probs = torch.softmax(output.logits, dim=-1)
            entropy = -torch.where(
                probs > 0, probs * probs.log(), probs.new([0.0])
            ).sum(dim=-1)
            entropy = entropy[0].cpu().tolist()
            # Shift: entropy[i] corresponds to the prediction *before* token i.
            entropy.insert(0, -10000.0)
            return entropy[:-1]

    def _compute_z_score(self, observed_count: int, T: int) -> float:
        """Compute z-score for the observed count of green tokens."""
        expected = self.config.gamma
        numer = observed_count - expected * T
        denom = sqrt(T * expected * (1 - expected))
        return numer / denom

    def score_sequence(
        self, input_ids: torch.Tensor, entropy_list: list[float]
    ) -> tuple[float, list[int], list[int]]:
        """Score the sequence, only counting high-entropy positions."""
        num_tokens_scored = (
            len(input_ids)
            - self.config.prefix_length
            - len(
                [
                    e
                    for e in entropy_list[self.config.prefix_length :]
                    if e <= self.config.entropy_threshold
                ]
            )
        )
        if num_tokens_scored < 1:
            raise ValueError("Must have at least 1 high-entropy token to score.")

        green_token_flags: list[int] = [-1] * self.config.prefix_length
        weights: list[int] = [-1] * self.config.prefix_length

        for idx in range(self.config.prefix_length, len(input_ids)):
            greenlist_ids = self.get_greenlist_ids(input_ids[:idx])
            green_token_flags.append(1 if input_ids[idx] in greenlist_ids else 0)
            weights.append(1 if entropy_list[idx] > self.config.entropy_threshold else 0)

        green_token_count = sum(
            1
            for i in range(len(green_token_flags))
            if green_token_flags[i] == 1 and weights[i] == 1
        )
        z_score = self._compute_z_score(green_token_count, num_tokens_scored)
        return z_score, green_token_flags, weights


class SWEETLogitsProcessor(LogitsProcessor):
    """Logits processor that biases green-list tokens only at high-entropy positions."""

    def __init__(self, config: SWEETConfig, utils: SWEETUtils) -> None:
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

        green_tokens_mask = self._calc_greenlist_mask(scores, batched_greenlist_ids)

        # Only bias high-entropy positions.
        raw_probs = torch.softmax(scores, dim=-1)
        ent = -torch.where(
            raw_probs > 0, raw_probs * raw_probs.log(), raw_probs.new([0.0])
        ).sum(dim=-1)
        entropy_mask = (ent > self.config.entropy_threshold).view(-1, 1)
        green_tokens_mask = green_tokens_mask * entropy_mask

        scores[green_tokens_mask] = scores[green_tokens_mask] + self.config.delta
        return scores


class SWEET(BaseAlgorithm):
    """SWEET algorithm: semantic-aware green-list watermark.

    Only biases green-list tokens at high-entropy positions, preserving
    text quality on predictable tokens.
    """

    def __init__(self, config: SWEETConfig) -> None:
        self.config = config
        self.utils = SWEETUtils(config)
        self.logits_processor = SWEETLogitsProcessor(config, self.utils)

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

        entropy_list = self.utils.calculate_entropy(
            self.config.generation_model, encoded
        )
        z_score, _, _ = self.utils.score_sequence(encoded, entropy_list)
        is_watermarked = bool(z_score > self.config.z_threshold)

        if return_dict:
            return {
                "is_watermarked": is_watermarked,
                "score": z_score,
                "threshold": self.config.z_threshold,
            }
        return (is_watermarked, z_score)
