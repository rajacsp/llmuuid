"""EXPGumbel algorithm implementation.

Exponential watermarking using Gumbel noise for adjustable watermark strength
via temperature. Uses a pre-computed Gumbel noise table indexed by prefix
token sums and applies it as a logits bias during generation.

Adapted from the MarkLLM reference (THU-BPM) into the llmuuid package structure.
"""

from __future__ import annotations

from math import log

import scipy.stats
import torch

from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig, BaseLogitsProcessor
from llmuuid.exceptions import EmptyTextError


class EXPGumbelConfig(BaseAlgorithmConfig):
    """Configuration for the EXPGumbel algorithm.

    Parameters (via config_dict):
        prefix_length: Number of preceding tokens used for indexing the Gumbel table.
        eps: Clamping epsilon to avoid log(0).
        threshold: P-value threshold for watermark detection.
        sequence_length: Number of tokens to generate.
        temperature: Softmax temperature controlling watermark strength.
        seed: Integer seed for generating the Gumbel noise table.
    """

    def initialize_parameters(self) -> None:
        self.prefix_length: int = self.config_dict.get("prefix_length", 2)
        self.eps: float = self.config_dict.get("eps", 1e-20)
        self.threshold: float = self.config_dict.get("threshold", 1e-4)
        self.sequence_length: int = self.config_dict.get("sequence_length", 200)
        self.temperature: float = self.config_dict.get("temperature", 0.7)
        self.seed: int = self.config_dict.get("seed", 42)

    @property
    def algorithm_name(self) -> str:
        return "EXPGumbel"


class EXPGumbelUtils:
    """Utility helpers for EXPGumbel algorithm."""

    def __init__(self, config: EXPGumbelConfig) -> None:
        self.config = config
        generator = torch.Generator().manual_seed(config.seed)
        # Pre-compute uniform random table and Gumbel noise
        self.uniform = torch.clamp(
            torch.rand(
                (config.vocab_size * config.prefix_length, config.vocab_size),
                generator=generator,
                dtype=torch.float32,
            ),
            min=config.eps,
        )
        self.gumbel = (
            -torch.log(torch.clamp(-torch.log(self.uniform), min=config.eps))
        ).to(config.device)

    def value_transformation(self, value: float) -> float:
        """Transform a score value to the range [0, 1]."""
        return value / (value + 1)


class EXPGumbelLogitsProcessor(BaseLogitsProcessor):
    """Logits processor that adds Gumbel noise scaled by temperature."""

    def __init__(self, config: EXPGumbelConfig, utils: EXPGumbelUtils) -> None:
        self.config = config
        self.utils = utils

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        """Add Gumbel noise to logits based on prefix token sum."""
        if input_ids.shape[-1] < self.config.prefix_length:
            return scores
        prev_token = torch.sum(
            input_ids[:, -self.config.prefix_length :], dim=-1
        )  # (batch_size,)
        gumbel = self.utils.gumbel[prev_token]  # (batch_size, vocab_size)
        return scores[..., : gumbel.shape[-1]] / self.config.temperature + gumbel


class EXPGumbel(BaseAlgorithm):
    """EXPGumbel watermark algorithm.

    Embeds a watermark by adding pre-computed Gumbel noise to logits during
    generation, with adjustable strength via temperature. Detection uses the
    gamma distribution survival function to compute a p-value from the
    cumulative log-score of the uniform random values at each token position.
    """

    def __init__(self, config: EXPGumbelConfig) -> None:
        self.config = config
        self.utils = EXPGumbelUtils(config)
        self.logits_processor = EXPGumbelLogitsProcessor(config, self.utils)

    def generate_watermarked_text(self, prompt: str, **kwargs) -> str:
        """Generate watermarked text using Gumbel-noise logits processing."""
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
                        inputs[:, -1:], past_key_values=past, attention_mask=attn
                    )
                else:
                    output = self.config.generation_model(inputs)

                output_gumbel = self.logits_processor(
                    input_ids=inputs, scores=output.logits[:, -1, :]
                )

            # Argmax selection (deterministic given Gumbel noise)
            token = torch.argmax(output_gumbel, dim=-1).unsqueeze(-1)

            past = output.past_key_values
            inputs = torch.cat([inputs, token], dim=-1)
            attn = torch.cat([attn, attn.new_ones((attn.shape[0], 1))], dim=-1)

        watermarked_tokens = inputs[0].detach().cpu()
        return self.config.generation_tokenizer.decode(
            watermarked_tokens, skip_special_tokens=True
        )

    def detect_watermark(self, text: str, return_dict: bool = True, **kwargs):
        """Detect watermark via cumulative log-score and gamma survival p-value."""
        if not text or not text.strip():
            raise EmptyTextError("watermark detection")

        encoded_text = self.config.generation_tokenizer.encode(
            text, return_tensors="pt", add_special_tokens=False
        )[0]

        seq_len = len(encoded_text)
        score = 0.0
        for i in range(self.config.prefix_length, seq_len):
            prev_tokens_sum = torch.sum(
                encoded_text[i - self.config.prefix_length : i], dim=-1
            )
            token = encoded_text[i]
            u = self.utils.uniform[prev_tokens_sum, token]
            score += log(1 / (1 - u))

        p_value = float(
            scipy.stats.gamma.sf(
                score, seq_len - self.config.prefix_length, loc=0, scale=1
            )
        )
        is_watermarked = bool(p_value < self.config.threshold)

        if return_dict:
            return {
                "is_watermarked": is_watermarked,
                "score": p_value,
                "threshold": self.config.threshold,
            }
        return (is_watermarked, p_value)
