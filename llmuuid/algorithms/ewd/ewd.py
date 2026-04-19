"""EWD (Entropy-Weighted Detection) watermark algorithm implementation.

Adapted from the MarkLLM reference (THU-BPM) into the llmuuid package structure.
EWD extends KGW by weighting each token's contribution to the detection score
by its entropy, making detection more sensitive on high-entropy tokens.
"""

from __future__ import annotations

from functools import partial
from math import exp

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig
from llmuuid.config.model_config import ModelConfig
from llmuuid.exceptions import EmptyTextError


class EWDConfig(BaseAlgorithmConfig):
    """Configuration for the EWD algorithm.

    Parameters (via config_dict):
        gamma: Green-list fraction (0–1).
        delta: Logit bias added to green-list tokens.
        hash_key: Integer seed for the PRF permutation.
        prefix_length: Number of preceding tokens used for seeding.
        z_threshold: Z-score threshold for watermark detection.
    """

    def initialize_parameters(self) -> None:
        self.gamma: float = self.config_dict.get("gamma", 0.5)
        self.delta: float = self.config_dict.get("delta", 2.0)
        self.hash_key: int = self.config_dict.get("hash_key", 15485863)
        self.prefix_length: int = self.config_dict.get("prefix_length", 1)
        self.z_threshold: float = self.config_dict.get("z_threshold", 4.0)

    @property
    def algorithm_name(self) -> str:
        return "EWD"


class EWDUtils:
    """Utility helpers for EWD entropy-weighted green-list scoring."""

    def __init__(self, config: EWDConfig) -> None:
        self.config = config
        self.rng = torch.Generator(device=config.device)
        alpha = exp(config.delta)
        self.z_value = ((1 - config.gamma) * (alpha - 1)) / (
            1 - config.gamma + (alpha * config.gamma)
        )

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
        """Calculate per-token renormalized entropy for EWD weighting."""
        with torch.no_grad():
            output = model(torch.unsqueeze(tokenized_text, 0), return_dict=True)
            probs = torch.softmax(output.logits, dim=-1)
            denoms = 1 + (self.z_value * probs)
            renormed_probs = probs / denoms
            sum_renormed = renormed_probs.sum(dim=-1)
            entropy = sum_renormed[0].cpu().tolist()
            entropy.insert(0, -10000.0)
            return entropy[:-1]

    def _get_weight_from_entropy(self, entropy_list: list[float]) -> list[float]:
        """Compute per-token weights from the entropy list."""
        entropy_tensor = torch.tensor(entropy_list)
        min_entropy = torch.min(entropy_tensor[self.config.prefix_length :])
        adjusted = entropy_tensor - min_entropy
        weights: list[float] = [-1.0] * self.config.prefix_length + adjusted[
            self.config.prefix_length :
        ].tolist()
        return weights

    def _compute_z_score(self, observed_count: float, weight: list[float]) -> float:
        """Compute entropy-weighted z-score."""
        weight_tensor = torch.tensor(weight, dtype=torch.float)
        expected = self.config.gamma
        numer = observed_count - expected * torch.sum(weight_tensor)
        denom = torch.sqrt(
            torch.sum(torch.square(weight_tensor)) * expected * (1 - expected)
        )
        return (numer / denom).item()

    def score_sequence(
        self, input_ids: torch.Tensor, entropy_list: list[float]
    ) -> tuple[float, list[int], list[float]]:
        """Score the sequence using entropy-weighted green-token counting."""
        num_scored = len(input_ids) - self.config.prefix_length
        if num_scored < 1:
            raise ValueError("Must have at least 1 token to score.")

        green_token_flags: list[int] = [-1] * self.config.prefix_length

        for idx in range(self.config.prefix_length, len(input_ids)):
            greenlist_ids = self.get_greenlist_ids(input_ids[:idx])
            green_token_flags.append(1 if input_ids[idx] in greenlist_ids else 0)

        weights = self._get_weight_from_entropy(entropy_list)

        # Weighted green token count.
        green_token_count = sum(
            weights[i]
            for i in range(len(green_token_flags))
            if green_token_flags[i] == 1
        )

        z_score = self._compute_z_score(
            green_token_count, weights[self.config.prefix_length :]
        )
        return z_score, green_token_flags, weights


class EWDLogitsProcessor(LogitsProcessor):
    """Logits processor that biases green-list token logits by delta."""

    def __init__(self, config: EWDConfig, utils: EWDUtils) -> None:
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


class EWD(BaseAlgorithm):
    """EWD (Entropy-Weighted Detection) watermark algorithm.

    Uses the same green-list biasing as KGW during generation, but weights
    each token's contribution to the detection z-score by its entropy,
    improving detection sensitivity.
    """

    def __init__(self, config: EWDConfig) -> None:
        self.config = config
        self.utils = EWDUtils(config)
        self.logits_processor = EWDLogitsProcessor(config, self.utils)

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
