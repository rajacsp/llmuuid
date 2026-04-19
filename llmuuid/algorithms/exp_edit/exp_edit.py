"""EXPEdit algorithm implementation.

Exponential watermarking with Levenshtein edit-distance-based detection.
Uses a pseudo-random sequence (xi) generated via Mersenne Twister and
detects watermarks by comparing edit distance against random baselines.

Adapted from the MarkLLM reference (THU-BPM) into the llmuuid package structure.
"""

from __future__ import annotations

from math import log

import numpy as np
import torch

from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig
from llmuuid.algorithms.exp_edit.mersenne import MersenneRNG
from llmuuid.exceptions import EmptyTextError


def _levenshtein(a: np.ndarray, b: np.ndarray, gamma: float = 0.0) -> float:
    """Compute weighted Levenshtein distance between two 1-D arrays.

    Substitution cost is ``|a[i] - b[j]|`` (or 1.0 for exact mismatch when
    gamma is 0). Insertion/deletion cost is 1.0.

    Args:
        a: First sequence.
        b: Second sequence.
        gamma: Interpolation weight. 0 = standard Levenshtein, 1 = continuous.

    Returns:
        Edit distance as a float.
    """
    m, n = len(a), len(b)
    dp = np.zeros((m + 1, n + 1), dtype=np.float64)
    for i in range(m + 1):
        dp[i][0] = float(i)
    for j in range(n + 1):
        dp[0][j] = float(j)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                sub_cost = 0.0
            else:
                sub_cost = 1.0 - gamma + gamma * abs(float(a[i - 1]) - float(b[j - 1]))
            dp[i][j] = min(
                dp[i - 1][j] + 1.0,
                dp[i][j - 1] + 1.0,
                dp[i - 1][j - 1] + sub_cost,
            )
    return dp[m][n]


class EXPEditConfig(BaseAlgorithmConfig):
    """Configuration for the EXPEdit algorithm.

    Parameters (via config_dict):
        pseudo_length: Length of the pseudo-random watermark sequence.
        sequence_length: Number of tokens to generate.
        n_runs: Number of permutation test runs for detection.
        p_threshold: P-value threshold for watermark detection.
        key: Integer seed for the Mersenne Twister RNG.
        top_k: If >0, restrict sampling to top-k tokens.
    """

    def initialize_parameters(self) -> None:
        self.pseudo_length: int = self.config_dict.get("pseudo_length", 256)
        self.sequence_length: int = self.config_dict.get("sequence_length", 200)
        self.n_runs: int = self.config_dict.get("n_runs", 100)
        self.p_threshold: float = self.config_dict.get("p_threshold", 0.2)
        self.key: int = self.config_dict.get("key", 42)
        self.top_k: int = self.config_dict.get("top_k", 0)

    @property
    def algorithm_name(self) -> str:
        return "EXPEdit"


class EXPEditUtils:
    """Utility helpers for EXPEdit algorithm."""

    def __init__(self, config: EXPEditConfig) -> None:
        self.config = config
        self.rng = MersenneRNG(config.key)
        # Pre-generate the pseudo-random watermark table xi
        self.xi = torch.tensor(
            [self.rng.rand() for _ in range(config.pseudo_length * config.vocab_size)]
        ).view(config.pseudo_length, config.vocab_size)

    def exp_sampling(self, probs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Sample a token using exponential sampling: argmax of u^(1/p)."""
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

    def one_run(self, tokens: np.ndarray, xi: np.ndarray) -> tuple[float, int]:
        """Run one edit-distance test across all shifts.

        Returns:
            Tuple of (min_distance, argmin_shift).
        """
        k = len(tokens)
        n = len(xi)
        best_dist = float("inf")
        best_idx = 0
        for j in range(n):
            indices = (j + np.arange(k)) % n
            dist = _levenshtein(tokens, xi[indices], 0.0)
            if dist < best_dist:
                best_dist = dist
                best_idx = j
        return best_dist, best_idx


class EXPEdit(BaseAlgorithm):
    """EXPEdit watermark algorithm.

    Embeds a watermark using exponential sampling with a pre-generated
    pseudo-random sequence. Detection uses Levenshtein edit distance
    with a permutation test to compute a p-value.
    """

    def __init__(self, config: EXPEditConfig) -> None:
        self.config = config
        self.utils = EXPEditUtils(config)

    def generate_watermarked_text(self, prompt: str, **kwargs) -> str:
        """Generate watermarked text using exponential sampling with xi table."""
        encoded_prompt = self.config.generation_tokenizer.encode(
            prompt, return_tensors="pt", add_special_tokens=True
        ).to(self.config.device)

        shift = torch.randint(self.config.pseudo_length, (1,))
        inputs = encoded_prompt
        attn = torch.ones_like(encoded_prompt)
        past = None

        for i in range(self.config.sequence_length):
            with torch.no_grad():
                if past:
                    output = self.config.generation_model(
                        inputs[:, -1:], past_key_values=past, attention_mask=attn
                    )
                else:
                    output = self.config.generation_model(inputs)

            probs = torch.nn.functional.softmax(
                output.logits[:, -1, : self.config.vocab_size], dim=-1
            ).cpu()

            token = self.utils.exp_sampling(
                probs,
                self.utils.xi[(shift + i) % self.config.pseudo_length, :],
            ).to(self.config.device)

            inputs = torch.cat([inputs, token], dim=-1)
            past = output.past_key_values
            attn = torch.cat([attn, attn.new_ones((attn.shape[0], 1))], dim=-1)

        watermarked_tokens = inputs[0].detach().cpu()
        return self.config.generation_tokenizer.decode(
            watermarked_tokens, skip_special_tokens=True
        )

    def detect_watermark(self, text: str, return_dict: bool = True, **kwargs):
        """Detect watermark via edit-distance permutation test."""
        if not text or not text.strip():
            raise EmptyTextError("watermark detection")

        encoded_text = (
            self.config.generation_tokenizer.encode(
                text, return_tensors="pt", add_special_tokens=False
            )
            .numpy()[0]
        )

        xi_np = self.utils.xi.numpy()
        test_result, _ = self.utils.one_run(encoded_text, xi_np)

        p_val = 0
        for _ in range(self.config.n_runs):
            xi_alt = np.random.rand(
                self.config.pseudo_length, self.config.vocab_size
            ).astype(np.float32)
            null_result, _ = self.utils.one_run(encoded_text, xi_alt)
            p_val += null_result <= test_result

        p_val = (p_val + 1.0) / (self.config.n_runs + 1.0)
        is_watermarked = bool(p_val < self.config.p_threshold)

        if return_dict:
            return {
                "is_watermarked": is_watermarked,
                "score": p_val,
                "threshold": self.config.p_threshold,
            }
        return (is_watermarked, p_val)
