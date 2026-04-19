"""EXP (Exponential Sampling) algorithm implementation.

Embeds distortion-free watermarks using exponential minimum sampling
and detects them via p-value computation using the gamma survival function.

Adapted from the MarkLLM reference (THU-BPM) into the llmuuid package structure.
"""

from __future__ import annotations

from math import log

import scipy.stats
import torch

from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig
from llmuuid.exceptions import EmptyTextError


class EXPConfig(BaseAlgorithmConfig):
    """Configuration for the EXP algorithm.

    Parameters (via config_dict):
        prefix_length: Number of preceding tokens used for seeding the RNG.
        hash_key: Integer seed for the PRF.
        threshold: P-value threshold for watermark detection.
        sequence_length: Number of tokens to generate.
        top_k: If >0, restrict sampling to top-k tokens.
        temperature: Softmax temperature for generation.
    """

    def initialize_parameters(self) -> None:
        self.prefix_length: int = self.config_dict.get("prefix_length", 4)
        self.hash_key: int = self.config_dict.get("hash_key", 15485863)
        self.threshold: float = self.config_dict.get("threshold", 1e-4)
        self.sequence_length: int = self.config_dict.get("sequence_length", 200)
        self.top_k: int = self.config_dict.get("top_k", -1)
        self.temperature: float = self.config_dict.get("temperature", 0.7)

    @property
    def algorithm_name(self) -> str:
        return "EXP"


class EXPUtils:
    """Utility helpers for EXP seed generation, exponential sampling, and scoring."""

    def __init__(self, config: EXPConfig) -> None:
        self.config = config
        self.rng = torch.Generator()

    def seed_rng(self, input_ids: torch.LongTensor) -> None:
        """Seed the RNG using the product of the last prefix_length token IDs."""
        time_result = 1
        for i in range(self.config.prefix_length):
            time_result *= input_ids[-1 - i].item()
        prev_token = time_result % self.config.vocab_size
        self.rng.manual_seed(self.config.hash_key * prev_token)

    def exp_sampling(self, probs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Sample a token using exponential sampling: argmax of u^(1/p).

        Args:
            probs: Token probability distribution (batch_size, vocab_size).
            u: Uniform random numbers (vocab_size,).

        Returns:
            Selected token indices (batch_size, 1).
        """
        if self.config.top_k <= 0:
            return torch.argmax(u ** (1 / probs), axis=1).unsqueeze(-1)

        top_k = min(self.config.top_k, probs.size(-1))
        top_probs, top_indices = torch.topk(probs, top_k, dim=-1)
        sampled_indices = torch.argmax(
            u.gather(-1, top_indices) ** (1 / top_probs), dim=-1
        )
        return top_indices.gather(-1, sampled_indices.unsqueeze(-1))

    def value_transformation(self, value: float) -> float:
        """Transform a score value to the range [0, 1]."""
        return value / (value + 1)


class EXP(BaseAlgorithm):
    """EXP (Exponential Sampling) watermark algorithm.

    Embeds a distortion-free watermark by seeding a per-token RNG from
    prefix tokens and selecting tokens via exponential minimum sampling.
    Detection uses the gamma distribution survival function to compute
    a p-value.
    """

    def __init__(self, config: EXPConfig) -> None:
        self.config = config
        self.utils = EXPUtils(config)

    def generate_watermarked_text(self, prompt: str, **kwargs) -> str:
        """Generate watermarked text using token-by-token exponential sampling."""
        encoded_prompt = self.config.generation_tokenizer.encode(
            prompt, return_tensors="pt", add_special_tokens=True
        ).to(self.config.device)

        inputs = encoded_prompt
        attn = torch.ones_like(encoded_prompt)
        past = None

        for _ in range(self.config.sequence_length):
            with torch.no_grad():
                if past:
                    output = self.config.generation_model(
                        inputs[:, -1:],
                        past_key_values=past,
                        attention_mask=attn,
                    )
                else:
                    output = self.config.generation_model(inputs)

            probs = torch.nn.functional.softmax(
                output.logits[:, -1, : self.config.vocab_size] / self.config.temperature,
                dim=-1,
            ).cpu()

            self.utils.seed_rng(inputs[0])
            random_numbers = torch.rand(
                self.config.vocab_size, generator=self.utils.rng
            )

            token = self.utils.exp_sampling(probs, random_numbers).to(
                self.config.device
            )

            inputs = torch.cat([inputs, token], dim=-1)
            past = output.past_key_values
            attn = torch.cat(
                [attn, attn.new_ones((attn.shape[0], 1))], dim=-1
            )

        watermarked_tokens = inputs[0].detach().cpu()
        return self.config.generation_tokenizer.decode(
            watermarked_tokens, skip_special_tokens=True
        )

    def detect_watermark(self, text: str, return_dict: bool = True, **kwargs):
        """Detect watermark via cumulative log-score and gamma survival p-value."""
        if not text or not text.strip():
            raise EmptyTextError("watermark detection")

        encoded_text = (
            self.config.generation_tokenizer.encode(
                text, return_tensors="pt", add_special_tokens=False
            )
            .numpy()[0]
        )

        num_scored = len(encoded_text) - self.config.prefix_length
        total_score = 0.0

        for i in range(self.config.prefix_length, len(encoded_text)):
            self.utils.seed_rng(encoded_text[:i])
            random_numbers = torch.rand(
                self.config.vocab_size, generator=self.utils.rng
            )
            r = random_numbers[encoded_text[i]]
            total_score += log(1 / (1 - r))

        p_value = float(
            scipy.stats.gamma.sf(total_score, num_scored, loc=0, scale=1)
        )
        is_watermarked = bool(p_value < self.config.threshold)

        if return_dict:
            return {
                "is_watermarked": is_watermarked,
                "score": p_value,
                "threshold": self.config.threshold,
            }
        return (is_watermarked, p_value)
