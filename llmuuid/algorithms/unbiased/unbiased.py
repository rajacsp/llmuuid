"""Unbiased watermark algorithm implementation.

Adapted from the MarkLLM reference (THU-BPM) into the llmuuid package structure.
The Unbiased watermark preserves the original output distribution in expectation
using either delta-reweight (inverse-CDF) or gamma-reweight (permutation-based)
strategies, with log-likelihood-ratio detection.
"""

from __future__ import annotations

import hashlib
import random
from functools import partial
from typing import Tuple

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList

from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig
from llmuuid.algorithms.unbiased.strategy import DeltaStrategy, GammaStrategy
from llmuuid.config.model_config import ModelConfig
from llmuuid.exceptions import EmptyTextError


class UnbiasedConfig(BaseAlgorithmConfig):
    """Configuration for the Unbiased watermark algorithm.

    Parameters (via config_dict):
        type: Reweight strategy — "delta" or "gamma".
        n_grid: Grid size for detection score search.
        prefix_length: Number of preceding tokens used for context.
        p_threshold: P-value threshold for watermark detection.
        ignore_history_generation: Whether to ignore context history during generation.
        ignore_history_detection: Whether to ignore context history during detection.
    """

    def initialize_parameters(self) -> None:
        self.alpha: float = 0.5
        self.ignore_history_generation: bool = bool(
            self.config_dict.get("ignore_history_generation", True)
        )
        self.ignore_history_detection: bool = bool(
            self.config_dict.get("ignore_history_detection", True)
        )
        self.p_threshold: float = self.config_dict.get("p_threshold", 0.0005)
        self.prefix_length: int = self.config_dict.get("prefix_length", 5)
        self.type: str = self.config_dict.get("type", "gamma")
        self.hash_key: bytes = random.getrandbits(1024).to_bytes(128, "big")
        self.n_grid: int = self.config_dict.get("n_grid", 10)

    @property
    def algorithm_name(self) -> str:
        return "Unbiased"


class UnbiasedUtils:
    """Utility helpers for the Unbiased watermark algorithm."""

    def __init__(self, config: UnbiasedConfig) -> None:
        self.config = config
        self.rng = torch.Generator(device=config.device)
        self.cc_history: set = set()
        self.state_indicator: int = 0  # 0 = generation, 1 = detection
        self.strategy = {"delta": DeltaStrategy(), "gamma": GammaStrategy()}[
            config.type
        ]

    def _get_rng_seed(self, context_code: bytes) -> int:
        """Derive a deterministic seed from context code and private key."""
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
        return context[-self.config.prefix_length :].detach().cpu().numpy().tobytes()

    def get_seed_for_cipher(
        self, input_ids: torch.LongTensor
    ) -> Tuple[tuple, tuple]:
        """Get mask and seeds for the cipher from batched input_ids."""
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

    def _apply_watermark(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> Tuple[torch.Tensor, torch.FloatTensor]:
        """Apply watermark reweighting to scores."""
        mask, seeds = self.get_seed_for_cipher(input_ids)
        rng = [
            torch.Generator(device=scores.device).manual_seed(seed)
            for seed in seeds
        ]
        mask = torch.tensor(mask, device=scores.device)
        shuffle = self.strategy.from_random(rng, scores.size(1))
        reweighted = self.strategy.reweight_logits(shuffle, scores)
        return mask, reweighted

    def _safe_minus(
        self, q_logits: torch.FloatTensor, p_logits: torch.FloatTensor
    ) -> torch.FloatTensor:
        llr = q_logits - p_logits
        llr.nan_to_num_(nan=0.0)
        return llr

    def _from_grid(
        self, dist_ps: npt.ArrayLike, dist_qs: npt.ArrayLike
    ) -> list[tuple[float, float]]:
        dist_ps = np.array(dist_ps)
        dist_qs = np.array(dist_qs)
        with np.errstate(divide="ignore"):
            dist_p_logs = np.log(dist_ps)
            dist_q_logs = np.log(dist_qs)
        dist_p_logs.sort()
        dist_q_logs.sort()
        return [(dp, dq) for dp in dist_p_logs for dq in dist_q_logs]

    def _get_max_llr(
        self,
        p_logits: torch.FloatTensor,
        q_logits: torch.FloatTensor,
        batch_query: list[tuple[float, float]],
    ) -> torch.FloatTensor:
        llr = self._safe_minus(q_logits, p_logits)
        sort_index = torch.argsort(llr, dim=-1, descending=True)
        del llr

        p_logits = p_logits.gather(-1, sort_index)
        q_logits = q_logits.gather(-1, sort_index)
        del sort_index

        llr = self._safe_minus(q_logits, p_logits)
        sum_q_logits = torch.logcumsumexp(q_logits, dim=-1)
        sum_p_logits = torch.logcumsumexp(p_logits, dim=-1)
        del q_logits, p_logits

        max_llrs = []
        for dist_p_log, dist_q_log in batch_query:
            modified_q = torch.where(
                sum_q_logits <= dist_q_log,
                torch.tensor(float("-inf"), device=sum_q_logits.device, dtype=sum_q_logits.dtype),
                sum_q_logits + torch.log(-torch.expm1(dist_q_log - sum_q_logits)),
            )
            modified_p = torch.logaddexp(
                sum_p_logits,
                torch.tensor(dist_p_log, device=sum_p_logits.device, dtype=sum_p_logits.dtype),
            )
            modified_llr = self._safe_minus(modified_q, modified_p)
            del modified_p, modified_q

            modified_llr = F.pad(modified_llr, (1, 0), value=float("-inf"))
            cut_index = torch.where(
                torch.any(llr < modified_llr[..., :-1], dim=-1),
                torch.argmax((llr < modified_llr[..., :-1]).to(torch.int), dim=-1),
                torch.tensor(modified_llr.shape[-1] - 1, device=modified_llr.device),
            )
            max_llrs.append(modified_llr.gather(-1, cut_index.unsqueeze(-1)))

        return torch.cat(max_llrs, dim=-1)

    @torch.no_grad()
    def _score_llr(
        self,
        p_logits: torch.FloatTensor,
        q_logits: torch.FloatTensor,
        batch_query: list[tuple[float, float]],
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        q_logits = F.log_softmax(q_logits, dim=-1)
        p_logits = F.log_softmax(p_logits, dim=-1)

        max_llr = self._get_max_llr(p_logits, q_logits, batch_query)
        min_llr = -self._get_max_llr(
            q_logits, p_logits, [(q, p) for p, q in batch_query]
        )
        trivial_pos = max_llr < min_llr
        max_llr = torch.where(trivial_pos, torch.tensor(0.0, device=max_llr.device), max_llr)
        min_llr = torch.where(trivial_pos, torch.tensor(0.0, device=min_llr.device), min_llr)

        llr = self._safe_minus(q_logits, p_logits)
        return llr, max_llr, min_llr

    def value_transformation(self, value: float) -> float:
        return value / (value + 1)

    def score_sequence(self, text: str) -> tuple[float, list]:
        """Score the text and return (p_value, highlight_values)."""
        n = self.config.n_grid
        dist = [float(i) / n for i in range(n + 1)]
        batch_query = self._from_grid([0.0], dist)

        inputs = self.config.generation_tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        ).to(self.config.device)
        full_input_ids = inputs["input_ids"]
        input_ids = inputs["input_ids"][..., :-1].to(self.config.generation_model.device)
        attention_mask = inputs["attention_mask"][..., :-1].to(
            self.config.generation_model.device
        )
        labels = inputs["input_ids"][..., self.config.prefix_length :].to(
            self.config.generation_model.device
        )

        outputs = self.config.generation_model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        )
        logits = outputs.logits
        old_logits = torch.clone(logits)
        new_logits = torch.clone(logits)

        for i in range(self.config.prefix_length - 1, logits.size(1) - 1):
            pre_input_ids = input_ids[:, : i + 1]
            t = logits[:, i]
            mask, reweighted = self._apply_watermark(pre_input_ids, t)
            old_logits[:, i] = t
            if self.config.ignore_history_detection:
                new_logits[:, i] = reweighted
            else:
                new_logits[:, i] = torch.where(mask[:, None], t, reweighted)

        old_logits = old_logits[:, self.config.prefix_length - 1 :]
        new_logits = new_logits[:, self.config.prefix_length - 1 :]

        llr, max_llr, min_llr = self._score_llr(old_logits, new_logits, batch_query)

        unclipped = torch.gather(llr, -1, labels.unsqueeze(-1)).squeeze(-1)
        scores = torch.clamp(unclipped.unsqueeze(-1), min_llr, max_llr)
        scores_np = np.array(scores[0].cpu())

        sum_scores = np.sum(scores_np, axis=0)
        best_index = np.argmax(sum_scores)
        final_score = sum_scores[best_index]

        best_scores = scores_np[:, best_index]
        highlight_values: list = [None] * len(full_input_ids[0])
        for i, score in enumerate(best_scores):
            position = i + self.config.prefix_length
            if position < len(highlight_values):
                highlight_values[position] = self.value_transformation(score)

        p_val = n * np.exp(-final_score)
        return float(p_val), highlight_values


class UnbiasedLogitsProcessor(LogitsProcessor):
    """Logits processor for the Unbiased watermark algorithm."""

    def __init__(self, config: UnbiasedConfig, utils: UnbiasedUtils) -> None:
        self.config = config
        self.utils = utils

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if input_ids.shape[-1] < self.config.prefix_length:
            return scores

        mask, reweighted = self.utils._apply_watermark(input_ids, scores)
        if self.config.ignore_history_generation:
            return reweighted
        return torch.where(mask[:, None], scores, reweighted)


class Unbiased(BaseAlgorithm):
    """Unbiased watermark algorithm.

    Preserves the original output distribution in expectation using either
    delta-reweight or gamma-reweight strategies, with log-likelihood-ratio
    based detection.
    """

    def __init__(self, config: UnbiasedConfig) -> None:
        self.config = config
        self.utils = UnbiasedUtils(config)
        self.logits_processor = UnbiasedLogitsProcessor(config, self.utils)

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
        self.utils.cc_history.clear()
        return self.config.generation_tokenizer.batch_decode(
            output, skip_special_tokens=True
        )[0]

    def detect_watermark(self, text: str, return_dict: bool = True, **kwargs):
        if not text or not text.strip():
            raise EmptyTextError("watermark detection")

        self.utils.state_indicator = 1
        p_val, _ = self.utils.score_sequence(text)
        is_watermarked = bool(p_val < self.config.p_threshold)
        self.utils.cc_history.clear()

        if return_dict:
            return {
                "is_watermarked": is_watermarked,
                "score": p_val,
                "threshold": self.config.p_threshold,
            }
        return (is_watermarked, p_val)
