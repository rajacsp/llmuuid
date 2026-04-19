"""DIP (Distribution-Preserving) watermark algorithm implementation.

Embeds watermarks that preserve the original token distribution using
seeded permutations and logit reweighting. Detection uses green-token
quantile scoring.

Adapted from the MarkLLM reference (THU-BPM) into the llmuuid package structure.
"""

from __future__ import annotations

import hashlib
from functools import partial
from math import sqrt
from typing import Union

import torch
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList

from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig
from llmuuid.exceptions import EmptyTextError


class DIPConfig(BaseAlgorithmConfig):
    """Configuration for the DIP algorithm.

    Parameters (via config_dict):
        gamma: Green-list fraction (0–1).
        alpha: Reweighting parameter controlling distribution shift.
        hash_key: Integer key for seeding the permutation RNG.
        prefix_length: Number of preceding tokens used for context code.
        z_threshold: Z-score threshold for watermark detection.
        ignore_history_generation: If True, ignore context history during generation.
        ignore_history_detection: If True, ignore context history during detection.
    """

    def initialize_parameters(self) -> None:
        self.gamma: float = self.config_dict.get("gamma", 0.5)
        self.alpha: float = self.config_dict.get("alpha", 0.45)
        self.hash_key: bytes = str(
            self.config_dict.get("hash_key", self.config_dict.get("key", 42))
        ).encode("utf-8")
        self.prefix_length: int = self.config_dict.get("prefix_length", 5)
        self.z_threshold: float = self.config_dict.get("z_threshold", 1.513)
        self.ignore_history_generation: bool = bool(
            self.config_dict.get("ignore_history_generation", False)
        )
        self.ignore_history_detection: bool = bool(
            self.config_dict.get("ignore_history_detection", False)
        )

    @property
    def algorithm_name(self) -> str:
        return "DIP"


class DIPUtils:
    """Utility helpers for DIP seeded permutation, logit reweighting, and scoring."""

    def __init__(self, config: DIPConfig) -> None:
        self.config = config
        self.rng = torch.Generator(device=config.device)
        self.cc_history: set[bytes] = set()
        # 0 = generation, 1 = detection
        self.state_indicator: int = 0

    def _get_rng_seed(self, context_code: bytes) -> int:
        """Derive a deterministic seed from context code and hash key."""
        if (
            (not self.config.ignore_history_generation and self.state_indicator == 0)
            or (not self.config.ignore_history_detection and self.state_indicator == 1)
        ):
            self.cc_history.add(context_code)

        m = hashlib.sha256()
        m.update(context_code)
        m.update(self.config.hash_key)
        full_hash = m.digest()
        return int.from_bytes(full_hash, "big") % (2**32 - 1)

    def _extract_context_code(self, context: torch.LongTensor) -> bytes:
        """Extract context code bytes from the token context."""
        if self.config.prefix_length == 0:
            return context.detach().cpu().numpy().tobytes()
        return context[-self.config.prefix_length:].detach().cpu().numpy().tobytes()

    def from_random(
        self,
        rng: Union[torch.Generator, list[torch.Generator]],
        vocab_size: int,
    ) -> torch.LongTensor:
        """Generate a permutation from the random number generator(s)."""
        if isinstance(rng, list):
            return torch.stack(
                [
                    torch.randperm(vocab_size, generator=g, device=g.device)
                    for g in rng
                ]
            )
        return torch.randperm(vocab_size, generator=rng, device=rng.device)

    def reweight_logits(
        self, shuffle: torch.LongTensor, p_logits: torch.FloatTensor
    ) -> torch.FloatTensor:
        """Reweight logits using the permutation and alpha parameter."""
        unshuffle = torch.argsort(shuffle, dim=-1)

        s_p_logits = torch.gather(p_logits, -1, shuffle)
        s_log_cumsum = torch.logcumsumexp(s_p_logits, dim=-1)
        s_log_cumsum = s_log_cumsum - s_log_cumsum[..., -1:]
        s_cumsum = torch.exp(s_log_cumsum)
        s_p = F.softmax(s_p_logits, dim=-1)

        # Boundary 1: alpha
        boundary_1 = torch.argmax(
            (s_cumsum > self.config.alpha).to(torch.int), dim=-1, keepdim=True
        )
        p_boundary_1 = torch.gather(s_p, -1, boundary_1)
        portion_in_right_1 = (
            torch.gather(s_cumsum, -1, boundary_1) - self.config.alpha
        ) / p_boundary_1
        portion_in_right_1 = torch.clamp(portion_in_right_1, 0, 1)
        s_all_portion_in_right_1 = (s_cumsum > self.config.alpha).type_as(p_logits)
        s_all_portion_in_right_1.scatter_(-1, boundary_1, portion_in_right_1)

        # Boundary 2: 1 - alpha
        boundary_2 = torch.argmax(
            (s_cumsum > (1 - self.config.alpha)).to(torch.int), dim=-1, keepdim=True
        )
        p_boundary_2 = torch.gather(s_p, -1, boundary_2)
        portion_in_right_2 = (
            torch.gather(s_cumsum, -1, boundary_2) - (1 - self.config.alpha)
        ) / p_boundary_2
        portion_in_right_2 = torch.clamp(portion_in_right_2, 0, 1)
        s_all_portion_in_right_2 = (s_cumsum > (1 - self.config.alpha)).type_as(
            p_logits
        )
        s_all_portion_in_right_2.scatter_(-1, boundary_2, portion_in_right_2)

        s_all_portion_in_right = (
            s_all_portion_in_right_2 / 2 + s_all_portion_in_right_1 / 2
        )
        s_shift_logits = torch.log(s_all_portion_in_right)
        shift_logits = torch.gather(s_shift_logits, -1, unshuffle)

        return p_logits + shift_logits

    def get_seed_for_cipher(
        self, input_ids: torch.LongTensor
    ) -> tuple[tuple, tuple]:
        """Get mask and seeds for the cipher from input_ids."""
        batch_size = input_ids.size(0)
        context_codes = [
            self._extract_context_code(input_ids[i]) for i in range(batch_size)
        ]
        mask, seeds = zip(
            *[
                (cc in self.cc_history, self._get_rng_seed(cc))
                for cc in context_codes
            ]
        )
        return mask, seeds

    def _get_green_token_quantile(
        self,
        input_ids: torch.LongTensor,
        vocab_size: int,
        current_token: int,
    ) -> tuple[list[float], torch.Tensor]:
        """Get the vocab quantile of the current token under the seeded permutation."""
        mask, seeds = self.get_seed_for_cipher(input_ids.unsqueeze(0))
        rng = [
            torch.Generator(device=input_ids.device).manual_seed(seed)
            for seed in seeds
        ]
        mask = torch.tensor(mask, device=input_ids.device)
        shuffle = self.from_random(rng, vocab_size)
        token_quantile = [
            (torch.where(shuffle[0] == current_token)[0] + 1) / vocab_size
        ]
        return token_quantile, mask

    def _get_dip_score(
        self, input_ids: torch.LongTensor, vocab_size: int
    ) -> torch.Tensor:
        """Compute per-token DIP scores."""
        scores = torch.zeros(input_ids.shape, device=input_ids.device)
        for i in range(input_ids.shape[-1] - 1):
            pre = input_ids[: i + 1]
            cur = input_ids[i + 1]
            token_quantile, mask = self._get_green_token_quantile(
                pre, vocab_size, cur
            )
            if not self.config.ignore_history_detection and mask[0]:
                scores[i + 1] = -1
            else:
                scores[i + 1] = torch.stack(token_quantile).reshape(-1)
        return scores

    def score_sequence(
        self, input_ids: torch.LongTensor
    ) -> tuple[float, list[int]]:
        """Return (z_score, green_token_flags) for input_ids."""
        score = self._get_dip_score(input_ids, self.config.vocab_size)

        green_tokens = torch.sum(score >= self.config.gamma, dim=-1, keepdim=False)
        green_token_flags = torch.zeros_like(score)
        condition_indices = torch.nonzero(
            score >= self.config.gamma, as_tuple=False
        ).reshape(-1)
        green_token_flags[condition_indices] = 1
        green_token_flags[: self.config.prefix_length] = -1

        if not self.config.ignore_history_detection:
            ignored_indices = torch.nonzero(
                score == -1, as_tuple=False
            ).reshape(-1)
            green_token_flags[ignored_indices] = -1
            seq_len = input_ids.size(-1) - ignored_indices.size(0)
            z_score = (green_tokens - (1 - self.config.gamma) * seq_len) / sqrt(
                seq_len
            )
        else:
            z_score = (
                green_tokens - (1 - self.config.gamma) * input_ids.size(-1)
            ) / sqrt(input_ids.size(-1))

        return z_score.item(), green_token_flags.tolist()


class DIPLogitsProcessor(LogitsProcessor):
    """Logits processor that reweights logits using seeded permutations."""

    def __init__(self, config: DIPConfig, utils: DIPUtils) -> None:
        self.config = config
        self.utils = utils

    def _apply_watermark(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> tuple[torch.Tensor, torch.FloatTensor]:
        """Apply watermark reweighting to scores."""
        mask, seeds = self.utils.get_seed_for_cipher(input_ids)
        rng = [
            torch.Generator(device=scores.device).manual_seed(seed)
            for seed in seeds
        ]
        mask = torch.tensor(mask, device=scores.device)
        shuffle = self.utils.from_random(rng, scores.size(1))
        reweighted_scores = self.utils.reweight_logits(shuffle, scores)
        return mask, reweighted_scores

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if input_ids.shape[-1] < self.config.prefix_length:
            return scores

        mask, reweighted_scores = self._apply_watermark(input_ids, scores)

        if self.config.ignore_history_generation:
            return reweighted_scores
        return torch.where(mask[:, None], scores, reweighted_scores)


class DIP(BaseAlgorithm):
    """DIP (Distribution-Preserving) watermark algorithm.

    Embeds a watermark by reweighting token logits using seeded random
    permutations. Detection computes green-token quantile positions
    under the seeded permutation and derives a z-score.
    """

    def __init__(self, config: DIPConfig) -> None:
        self.config = config
        self.utils = DIPUtils(config)
        self.logits_processor = DIPLogitsProcessor(config, self.utils)

    def generate_watermarked_text(self, prompt: str, **kwargs) -> str:
        self.utils.state_indicator = 0

        generate_fn = partial(
            self.config.generation_model.generate,
            logits_processor=LogitsProcessorList([self.logits_processor]),
            **self.config.gen_kwargs,
        )
        encoded = self.config.generation_tokenizer(
            prompt, return_tensors="pt", add_special_tokens=True
        ).to(self.config.device)
        output = generate_fn(**encoded)
        text = self.config.generation_tokenizer.batch_decode(
            output, skip_special_tokens=True
        )[0]

        self.utils.cc_history.clear()
        return text

    def detect_watermark(self, text: str, return_dict: bool = True, **kwargs):
        if not text or not text.strip():
            raise EmptyTextError("watermark detection")

        self.utils.state_indicator = 1

        encoded = self.config.generation_tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )["input_ids"][0].to(self.config.device)

        z_score, _ = self.utils.score_sequence(encoded)
        is_watermarked = bool(z_score > self.config.z_threshold)

        self.utils.cc_history.clear()

        if return_dict:
            return {
                "is_watermarked": is_watermarked,
                "score": z_score,
                "threshold": self.config.z_threshold,
            }
        return (is_watermarked, z_score)
