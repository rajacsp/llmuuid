"""ITSEdit algorithm implementation.

Inverse-transform-sampling watermark with Levenshtein edit-distance detection.
Uses a permutation-based sampling scheme and detects watermarks via a
permutation test comparing edit distances.

Adapted from the MarkLLM reference (THU-BPM) into the llmuuid package structure.
"""

from __future__ import annotations

import numpy as np
import torch

from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig
from llmuuid.algorithms.its_edit.mersenne import MersenneRNG
from llmuuid.exceptions import EmptyTextError


def _levenshtein(a: np.ndarray, b: np.ndarray, gamma: float = 0.0) -> float:
    """Compute weighted Levenshtein distance between two 1-D arrays.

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


class ITSEditConfig(BaseAlgorithmConfig):
    """Configuration for the ITSEdit algorithm.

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
        self.n_runs: int = self.config_dict.get("n_runs", 500)
        self.p_threshold: float = self.config_dict.get("p_threshold", 0.1)
        self.key: int = self.config_dict.get("key", 42)
        self.top_k: int = self.config_dict.get("top_k", 0)

    @property
    def algorithm_name(self) -> str:
        return "ITSEdit"


class ITSEditUtils:
    """Utility helpers for ITSEdit algorithm."""

    def __init__(self, config: ITSEditConfig) -> None:
        self.config = config
        torch.manual_seed(config.key)
        self.rng = MersenneRNG(config.key)

    def transform_key_func(
        self, generator: torch.Generator, n: int, vocab_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate a (xi, pi) key pair for watermark embedding/detection.

        Args:
            generator: Seeded torch Generator.
            n: Pseudo-random sequence length.
            vocab_size: Vocabulary size.

        Returns:
            Tuple of (xi, pi) where xi has shape (n, 1) and pi has shape (vocab_size,).
        """
        pi = torch.randperm(vocab_size, generator=generator)
        xi = torch.rand((n, 1), generator=generator)
        return xi, pi

    def transform_sampling(
        self, probs: torch.Tensor, pi: torch.Tensor, xi: torch.Tensor
    ) -> torch.Tensor:
        """Sample token using inverse-transform method.

        Args:
            probs: Token probability distribution (batch_size, vocab_size).
            pi: Permutation of vocabulary indices.
            xi: Random threshold values.

        Returns:
            Selected token indices (batch_size, 1).
        """
        cdf = torch.cumsum(torch.gather(probs, 1, pi.unsqueeze(0).expand(probs.size(0), -1)), 1)
        return torch.gather(
            pi.unsqueeze(0).expand(probs.size(0), -1),
            1,
            torch.searchsorted(cdf, xi.expand(probs.size(0), -1)),
        )

    def value_transformation(self, value: float) -> float:
        """Transform a score value to the range [0, 1]."""
        return value / (value + 1)

    def phi(
        self,
        tokens: torch.Tensor,
        n: int,
        k: int,
        generator: torch.Generator,
        vocab_size: int,
        null: bool = False,
        normalize: bool = False,
    ) -> tuple[float, int]:
        """Compute the test statistic for watermark detection.

        Args:
            tokens: Encoded token IDs.
            n: Pseudo-random sequence length.
            k: Length of token sequence.
            generator: Seeded torch Generator.
            vocab_size: Vocabulary size.
            null: Whether this is a null hypothesis run.
            normalize: Whether to normalize token values.

        Returns:
            Tuple of (min_distance, argmin_index).
        """
        xi, pi = self.transform_key_func(generator, n, vocab_size)
        tokens = torch.argsort(pi)[tokens]
        if normalize:
            tokens = tokens.float() / vocab_size

        m = len(tokens)
        best_dist = float("inf")
        best_idx = 0
        for i in range(m - (k - 1)):
            for j in range(n):
                indices = (j + torch.arange(k)) % n
                dist = _levenshtein(
                    tokens[i : i + k].numpy(),
                    xi[indices].squeeze().numpy(),
                    1.0,
                )
                if dist < best_dist:
                    best_dist = dist
                    best_idx = j
        return best_dist, best_idx


class ITSEdit(BaseAlgorithm):
    """ITSEdit watermark algorithm.

    Embeds a watermark using inverse-transform sampling with a permutation-based
    scheme. Detection uses Levenshtein edit distance with a permutation test.
    """

    def __init__(self, config: ITSEditConfig) -> None:
        self.config = config
        self.utils = ITSEditUtils(config)

    def generate_watermarked_text(self, prompt: str, **kwargs) -> str:
        """Generate watermarked text using inverse-transform sampling."""
        seeds = torch.randint(2**32, (self.config.sequence_length,))
        encoded_prompt = self.config.generation_tokenizer.encode(
            prompt, return_tensors="pt", truncation=True, max_length=2048
        )[0].to(self.config.device)
        prompt_tokens = len(encoded_prompt)

        generator = torch.Generator()
        batch_size = 1
        n = self.config.pseudo_length
        vocab_size = self.config.vocab_size

        # Generate keys from seed
        generator.manual_seed(int(seeds[0]))
        xi, pi = self.utils.transform_key_func(generator, n, vocab_size)
        xi = xi.unsqueeze(0)
        pi = pi.unsqueeze(0)

        offset = torch.zeros(size=(batch_size,), dtype=torch.int64)
        inputs = encoded_prompt.unsqueeze(0)
        attn = torch.ones_like(inputs)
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
                output.logits[:, -1], dim=-1
            ).cpu()

            token = self.utils.transform_sampling(
                probs,
                pi[0],
                xi[torch.arange(batch_size), (offset.squeeze() + i) % n],
            ).to(self.config.device)

            inputs = torch.cat([inputs, token], dim=-1)
            past = output.past_key_values
            attn = torch.cat([attn, attn.new_ones((attn.shape[0], 1))], dim=-1)

        watermarked_tokens = inputs[0, prompt_tokens:].detach().cpu()
        # Clip at EOS token if present
        eos_positions = torch.where(watermarked_tokens == 2)[0]
        if len(eos_positions) > 0:
            watermarked_tokens = watermarked_tokens[: eos_positions[0]]

        return self.config.generation_tokenizer.decode(
            watermarked_tokens, skip_special_tokens=True
        )

    def detect_watermark(self, text: str, return_dict: bool = True, **kwargs):
        """Detect watermark via permutation test with edit-distance statistic."""
        if not text or not text.strip():
            raise EmptyTextError("watermark detection")

        torch.manual_seed(self.config.key)
        seeds = torch.randint(2**32, (self.config.sequence_length,))
        encoded_text = self.config.generation_tokenizer.encode(
            text, return_tensors="pt", truncation=True, max_length=2048
        )[0]

        generator = torch.Generator()

        def test_stat(
            tokens, n, k, generator, vocab_size, null=False
        ):
            return self.utils.phi(
                tokens=tokens,
                n=n,
                k=k,
                generator=generator,
                vocab_size=self.config.vocab_size,
                null=False,
                normalize=True,
            )

        # Permutation test
        torch.manual_seed(self.config.key)
        generator.manual_seed(int(seeds[0]))

        test_result, _ = test_stat(
            tokens=encoded_text,
            n=self.config.pseudo_length,
            k=len(encoded_text),
            generator=generator,
            vocab_size=self.config.vocab_size,
        )

        p_val = 0.0
        for _ in range(self.config.n_runs):
            pi = torch.randperm(self.config.vocab_size)
            permuted_tokens = torch.argsort(pi)[encoded_text]

            seed = torch.randint(high=100000, size=(1,)).item()
            generator.manual_seed(int(seed))
            null_result, _ = test_stat(
                tokens=permuted_tokens,
                n=self.config.pseudo_length,
                k=len(permuted_tokens),
                generator=generator,
                vocab_size=self.config.vocab_size,
                null=True,
            )
            p_val += float(null_result <= test_result) / self.config.n_runs

        is_watermarked = bool(p_val <= self.config.p_threshold)

        if return_dict:
            return {
                "is_watermarked": is_watermarked,
                "score": p_val,
                "threshold": self.config.p_threshold,
            }
        return (is_watermarked, p_val)
