"""SynthID tournament-based watermarking algorithm.

Implements Google's SynthID approach using tournament-style g-value functions
for both distortionary and non-distortionary watermark embedding, with
mean, weighted-mean, and Bayesian detection strategies.

Adapted from the MarkLLM reference (THU-BPM) into the llmuuid package structure.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig
from llmuuid.algorithms.synthid.detector import get_detector
from llmuuid.config.model_config import ModelConfig
from llmuuid.exceptions import EmptyTextError


class SynthIDConfig(BaseAlgorithmConfig):
    """Configuration for the SynthID algorithm.

    Parameters (via config_dict):
        ngram_len: Length of n-grams for context hashing.
        keys: List of integer keys defining watermark depth.
        sampling_table_size: Size of the pre-computed g-value sampling table.
        sampling_table_seed: Seed for sampling table generation.
        watermark_mode: ``"distortionary"`` or ``"non-distortionary"``.
        num_leaves: Leaves per node in the tournament tree (distortionary mode).
        context_history_size: Size of context-repetition history buffer.
        detector_type: ``"mean"``, ``"weighted_mean"``, or ``"bayesian"``.
        threshold: Score threshold for watermark detection.
    """

    def initialize_parameters(self) -> None:
        self.ngram_len: int = self.config_dict.get("ngram_len", 5)
        self.keys: list[int] = self.config_dict.get("keys", [654, 400, 836, 123, 340])
        self.sampling_table_size: int = self.config_dict.get("sampling_table_size", 65536)
        self.sampling_table_seed: int = self.config_dict.get("sampling_table_seed", 0)
        self.watermark_mode: str = self.config_dict.get("watermark_mode", "non-distortionary")
        self.num_leaves: int = self.config_dict.get("num_leaves", 2)
        self.context_history_size: int = self.config_dict.get("context_history_size", 1024)
        self.detector_type: str = self.config_dict.get("detector_type", "mean")
        self.threshold: float = self.config_dict.get("threshold", 0.52)

        if self.watermark_mode not in ("distortionary", "non-distortionary"):
            raise ValueError(
                f"Invalid watermark_mode '{self.watermark_mode}'. "
                "Must be 'distortionary' or 'non-distortionary'."
            )

        self.top_k: int = int(getattr(self.model_config, "top_k", -1))
        self.temperature: float = float(
            self.gen_kwargs.get("temperature", 0.7)
        )

    @property
    def algorithm_name(self) -> str:
        return "SynthID"


class SynthIDUtils:
    """Utility helpers for SynthID hash accumulation and score updates."""

    def __init__(self, config: SynthIDConfig) -> None:
        self.config = config
        self.rng = torch.Generator(device=config.device)
        self.rng.manual_seed(config.sampling_table_seed)

    @staticmethod
    def accumulate_hash(
        current_hash: torch.LongTensor,
        data: torch.LongTensor,
        multiplier: int = 6364136223846793005,
        increment: int = 1,
    ) -> torch.LongTensor:
        """Accumulate hash using an adapted linear congruential generator.

        Satisfies ``f(x, data[T]) == f(f(x, data[:T-1]), data[T])``.
        """
        for i in range(data.shape[-1]):
            current_hash = torch.add(current_hash, data[..., i])
            current_hash = torch.mul(current_hash, multiplier)
            current_hash = torch.add(current_hash, increment)
        return current_hash

    @staticmethod
    def update_scores(
        scores: torch.FloatTensor,
        g_values: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """Non-distortionary score update (log-space)."""
        device = scores.device
        probs = torch.softmax(scores, dim=1)
        for i in range(g_values.shape[-1]):
            gv = g_values[:, :, i]
            g_mass = (gv * probs).sum(axis=1, keepdims=True)
            probs = probs * (1 + gv - g_mass)
        log_probs = torch.log(probs)
        return torch.where(
            torch.isfinite(log_probs), log_probs,
            torch.tensor(-1e12, device=device),
        )

    @staticmethod
    def update_scores_distortionary(
        scores: torch.FloatTensor,
        g_values: torch.FloatTensor,
        num_leaves: int,
    ) -> torch.FloatTensor:
        """Distortionary tournament score update (log-space)."""
        device = scores.device
        probs = torch.softmax(scores, dim=1)
        for i in range(g_values.shape[-1]):
            gv = g_values[:, :, i]
            g_mass = (gv * probs).sum(axis=1, keepdims=True)
            coeff_not_in_g = (1 - g_mass) ** (num_leaves - 1)
            coeff_in_g = (1 - (1 - g_mass) ** num_leaves) / g_mass
            coeffs = torch.where(
                torch.logical_and(gv == 1, probs > 0),
                coeff_in_g, coeff_not_in_g,
            )
            probs = probs * coeffs
        log_probs = torch.log(probs)
        return torch.where(
            torch.isfinite(log_probs), log_probs,
            torch.tensor(-1e12, device=device),
        )


class SynthIDLogitsProcessor(LogitsProcessor):
    """Logits processor embedding the SynthID watermark during generation."""

    def __init__(self, config: SynthIDConfig, utils: SynthIDUtils) -> None:
        self.config = config
        self.utils = utils
        self.ngram_len = config.ngram_len
        self.keys = torch.tensor(config.keys, device=config.device)
        self.sampling_table_size = config.sampling_table_size
        self.context_history_size = config.context_history_size
        self.device = config.device
        self.state: dict | None = None

        # Pre-compute sampling table.
        self.sampling_table = torch.randint(
            low=0, high=2, size=(self.sampling_table_size,),
            generator=utils.rng, device=self.device,
        )

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        scores_processed = scores / self.config.temperature
        batch_size, vocab_size = scores.shape

        if self.config.top_k > 0:
            top_k_result = torch.topk(scores_processed, k=self.config.top_k, dim=1)
            scores_top_k = top_k_result.values
            top_k_indices = top_k_result.indices
        else:
            scores_top_k = scores_processed
            top_k_indices = torch.stack([
                torch.arange(vocab_size, device=self.device)
                for _ in range(batch_size)
            ])

        if self.state is None:
            self.state = {
                "context": torch.zeros(
                    (batch_size, self.ngram_len - 1),
                    dtype=torch.int64, device=self.device,
                ),
                "context_history": torch.zeros(
                    (batch_size, self.context_history_size),
                    dtype=torch.int64, device=self.device,
                ),
                "num_calls": 0,
            }

        if self.state["num_calls"] > 0:
            self.state["context"] = torch.cat(
                (self.state["context"], input_ids[:, -1:]), dim=1
            )[:, 1:]
        self.state["num_calls"] += 1

        ngram_keys, hash_context = self._compute_keys(
            self.state["context"], top_k_indices,
        )
        g_values = self._sample_g_values(ngram_keys)

        if self.config.watermark_mode == "non-distortionary":
            updated = self.utils.update_scores(scores_top_k, g_values)
            hc = hash_context[:, None]
            is_repeated = (self.state["context_history"] == hc).any(dim=1, keepdim=True)
            self.state["context_history"] = torch.cat(
                (hc, self.state["context_history"]), dim=1,
            )[:, :-1]
        else:
            updated = self.utils.update_scores_distortionary(
                scores_top_k, g_values, self.config.num_leaves,
            )
            is_repeated = torch.tensor(
                [False] * batch_size, device=self.device,
            )

        return torch.where(is_repeated, scores, updated)

    # -- internal helpers --

    def _compute_keys(
        self,
        context: torch.LongTensor,
        top_k_indices: torch.LongTensor,
    ) -> tuple[torch.LongTensor, torch.LongTensor]:
        batch_size = context.shape[0]
        h = torch.ones(batch_size, device=self.device, dtype=torch.long)
        hash_context = self.utils.accumulate_hash(h, context)
        h2 = torch.vmap(self.utils.accumulate_hash, in_dims=(None, 1), out_dims=1)(
            hash_context, top_k_indices[:, :, None],
        )
        keys = self.keys[None, None, :, None]
        h3 = torch.vmap(self.utils.accumulate_hash, in_dims=(None, 2), out_dims=2)(
            h2, keys,
        )
        return h3, hash_context

    def _sample_g_values(self, ngram_keys: torch.LongTensor) -> torch.LongTensor:
        ngram_keys = ngram_keys % self.sampling_table_size
        table = self.sampling_table.reshape((1, 1, self.sampling_table_size))
        return torch.take_along_dim(table, indices=ngram_keys, dim=2)

    # -- detection-time helpers (operate on full sequences) --

    def compute_g_values(self, input_ids: torch.LongTensor) -> torch.LongTensor:
        """Compute g-values for each n-gram in *input_ids*."""
        ngrams = input_ids.unfold(dimension=1, size=self.ngram_len, step=1)
        ngram_keys = self._compute_ngram_keys(ngrams)
        return self._sample_g_values(ngram_keys)

    def _compute_ngram_keys(self, ngrams: torch.LongTensor) -> torch.LongTensor:
        if ngrams.ndim != 3 or ngrams.shape[2] != self.ngram_len:
            raise ValueError(
                f"Expected ngrams shape (batch, num_ngrams, {self.ngram_len}), "
                f"got {ngrams.shape}"
            )
        batch_size = ngrams.shape[0]
        h = torch.ones(batch_size, device=self.device, dtype=torch.long)
        h = torch.vmap(self.utils.accumulate_hash, in_dims=(None, 1), out_dims=1)(
            h, ngrams,
        )
        keys = self.keys[None, None, :, None]
        h = torch.vmap(self.utils.accumulate_hash, in_dims=(None, 2), out_dims=2)(
            h, keys,
        )
        return h

    def compute_eos_token_mask(
        self, input_ids: torch.LongTensor, eos_token_id: int,
    ) -> torch.LongTensor:
        """Return a mask that is 1 before the first EOS token, 0 after."""
        masks = []
        for row in (input_ids == eos_token_id):
            mask = torch.ones_like(row)
            nz = torch.nonzero(row)
            if nz.shape[0] != 0:
                mask[nz[0][0]:] = 0
            masks.append(mask)
        return torch.stack(masks, dim=0)

    def compute_context_repetition_mask(
        self, input_ids: torch.LongTensor,
    ) -> torch.LongTensor:
        """Return mask where 1 = first occurrence of context, 0 = repeated."""
        batch_size = input_ids.shape[0]
        contexts = input_ids[:, :-1].unfold(
            dimension=1, size=self.ngram_len - 1, step=1,
        )
        _, num_ctx, _ = contexts.shape
        history = torch.zeros(
            (batch_size, self.context_history_size),
            dtype=torch.int64, device=self.device,
        )
        repeated = []
        for i in range(num_ctx):
            ctx = contexts[:, i, :]
            h = torch.ones(batch_size, device=self.device, dtype=torch.long)
            ch = self.utils.accumulate_hash(h, ctx)[:, None]
            is_rep = (history == ch).any(dim=1, keepdim=True)
            repeated.append(is_rep)
            history = torch.cat((ch, history), dim=1)[:, :-1]
        return torch.logical_not(torch.cat(repeated, dim=1))


class SynthID(BaseAlgorithm):
    """SynthID tournament-based watermarking algorithm.

    Embeds a watermark via tournament-style g-value functions during
    generation and detects it using mean, weighted-mean, or Bayesian scoring.
    """

    def __init__(self, config: SynthIDConfig) -> None:
        self.config = config
        self.utils = SynthIDUtils(config)
        self.logits_processor = SynthIDLogitsProcessor(config, self.utils)
        self.detector = get_detector(config.detector_type, self.logits_processor)

    def generate_watermarked_text(self, prompt: str, **kwargs) -> str:
        # Reset processor state for each generation call.
        self.logits_processor.state = None

        generate_fn = partial(
            self.config.generation_model.generate,
            logits_processor=LogitsProcessorList([self.logits_processor]),
            **self.config.gen_kwargs,
        )
        encoded = self.config.generation_tokenizer(
            prompt, return_tensors="pt", add_special_tokens=True,
        ).to(self.config.device)
        output = generate_fn(**encoded)
        return self.config.generation_tokenizer.batch_decode(
            output, skip_special_tokens=True,
        )[0]

    def detect_watermark(self, text: str, return_dict: bool = True, **kwargs):
        if not text or not text.strip():
            raise EmptyTextError("watermark detection")

        encoded = self.config.generation_tokenizer(
            text, return_tensors="pt", add_special_tokens=False,
        )["input_ids"].to(self.config.device)

        g_values = self.logits_processor.compute_g_values(encoded)

        eos_mask = self.logits_processor.compute_eos_token_mask(
            input_ids=encoded,
            eos_token_id=self.config.generation_tokenizer.eos_token_id,
        )[:, self.config.ngram_len - 1:]

        if self.config.watermark_mode == "non-distortionary":
            ctx_mask = self.logits_processor.compute_context_repetition_mask(
                input_ids=encoded,
            )
            combined_mask = ctx_mask * eos_mask
        else:
            combined_mask = eos_mask

        g_np = g_values.cpu().numpy()
        mask_np = combined_mask.cpu().numpy()
        score = float(self.detector.detect(g_np, mask_np)[0])

        is_watermarked = score > self.config.threshold

        if return_dict:
            return {
                "is_watermarked": bool(is_watermarked),
                "score": score,
                "threshold": self.config.threshold,
            }
        return (bool(is_watermarked), score)
