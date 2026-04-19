"""UPV (Unforgeable Publicly Verifiable) watermark algorithm implementation.

Adapted from the MarkLLM reference (THU-BPM) into the llmuuid package structure.
UPV uses trained neural networks to determine green-list membership and detect
watermarks, making the watermark unforgeable without the trained models.
"""

from __future__ import annotations

from functools import partial
from math import sqrt

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from llmuuid.algorithms.base import BaseAlgorithm, BaseAlgorithmConfig
from llmuuid.algorithms.upv.network_model import UPVDetector, UPVGenerator
from llmuuid.config.model_config import ModelConfig
from llmuuid.exceptions import EmptyTextError


class UPVConfig(BaseAlgorithmConfig):
    """Configuration for the UPV algorithm.

    Parameters (via config_dict):
        gamma: Green-list fraction (0–1).
        delta: Logit bias added to green-list tokens.
        z_threshold: Z-score threshold for key-based detection.
        prefix_length: Number of preceding tokens used for context.
        bit_number: Number of bits for binary token representation.
        sigma: Noise parameter for z-score denominator.
        default_top_k: Default top-k for candidate selection.
        generator_model_name: Path to the trained generator model weights.
        detector_model_name: Path to the trained detector model weights.
        detect_mode: Detection mode — "key" (z-score) or "network" (neural).
    """

    def initialize_parameters(self) -> None:
        self.gamma: float = self.config_dict.get("gamma", 0.5)
        self.delta: float = self.config_dict.get("delta", 2.0)
        self.z_threshold: float = self.config_dict.get("z_threshold", 4.0)
        self.prefix_length: int = self.config_dict.get("prefix_length", 1)
        self.bit_number: int = self.config_dict.get("bit_number", 16)
        self.sigma: float = self.config_dict.get("sigma", 0.01)
        self.default_top_k: int = self.config_dict.get("default_top_k", 20)
        self.generator_model_name: str = self.config_dict.get("generator_model_name", "")
        self.detector_model_name: str = self.config_dict.get("detector_model_name", "")
        self.detect_mode: str = self.config_dict.get("detect_mode", "network")

    @property
    def algorithm_name(self) -> str:
        return "UPV"


class UPVUtils:
    """Utility helpers for UPV green-list computation and scoring."""

    def __init__(self, config: UPVConfig) -> None:
        self.config = config
        self.generator_model = self._load_generator().to(config.device)
        self.detector_model = self._load_detector().to(config.device)
        self.cache: dict[tuple, bool] = {}
        self.top_k: int = config.gen_kwargs.get("top_k", config.default_top_k)
        self.num_beams: int | None = config.gen_kwargs.get("num_beams", None)

    def _load_generator(self) -> UPVGenerator:
        model = UPVGenerator(self.config.bit_number, self.config.prefix_length + 1)
        model.load_state_dict(torch.load(self.config.generator_model_name, map_location="cpu"))
        return model

    def _load_detector(self) -> UPVDetector:
        model = UPVDetector(self.config.bit_number)
        model.load_state_dict(torch.load(self.config.detector_model_name, map_location="cpu"))
        return model

    def _get_prediction(self, input_x: torch.Tensor) -> bool:
        with torch.no_grad():
            output = self.generator_model(input_x)
            return bool((output > 0.5).item())

    @staticmethod
    def int_to_bin_list(n: int, length: int = 8) -> list[int]:
        """Convert an integer to a binary list of specified length."""
        return [int(b) for b in format(n, "b")[:length].zfill(length)]

    def _select_candidates(self, scores: torch.Tensor) -> torch.Tensor:
        if self.num_beams is not None:
            threshold = torch.topk(scores, self.num_beams, largest=True, sorted=False)[0][-1]
            return (scores >= (threshold - self.config.delta)).nonzero(as_tuple=True)[0]
        return torch.topk(scores, self.top_k, largest=True, sorted=False).indices

    def get_greenlist_ids(
        self, input_ids: torch.Tensor, scores: torch.Tensor
    ) -> list[int]:
        """Compute green-list IDs using the generator network."""
        greenlist_ids: list[int] = []
        candidates = self._select_candidates(scores)
        input_list = input_ids.tolist() if isinstance(input_ids, torch.Tensor) else input_ids

        for v in candidates:
            pair = (
                input_list[-self.config.prefix_length :] + [v.item()]
                if self.config.prefix_length > 0
                else [v.item()]
            )
            key = tuple(pair)
            if key not in self.cache:
                bin_list = [self.int_to_bin_list(num, self.config.bit_number) for num in pair]
                self.cache[key] = self._get_prediction(
                    torch.tensor(bin_list, device=self.config.device).float().unsqueeze(0)
                )
            if self.cache[key]:
                greenlist_ids.append(int(v))
        return greenlist_ids

    def _judge_green(self, input_ids: torch.Tensor, current_number: int) -> bool:
        """Judge if a token is green based on the generator network."""
        last_nums = input_ids[-self.config.prefix_length :] if self.config.prefix_length > 0 else []
        pair = list(last_nums) + [current_number]
        key = tuple(pair)
        if key not in self.cache:
            bin_list = [self.int_to_bin_list(num, self.config.bit_number) for num in pair]
            self.cache[key] = self._get_prediction(
                torch.tensor(bin_list, device=self.config.device).float().unsqueeze(0)
            )
        return self.cache[key]

    def _compute_z_score(self, observed_count: int, T: int) -> float:
        expected = self.config.gamma
        numer = observed_count - expected * T
        denom = sqrt(T * expected * (1 - expected) + self.config.sigma ** 2 * T)
        return numer / denom

    def green_token_mask_and_stats(
        self, input_ids: torch.Tensor
    ) -> tuple[list[bool | None], int, float]:
        """Return (mask, green_count, z_score) for the token sequence."""
        mask: list[bool | None] = [None] * self.config.prefix_length
        green_count = 0

        for idx in range(self.config.prefix_length, len(input_ids)):
            if self._judge_green(input_ids[:idx], input_ids[idx].item()):
                mask.append(True)
                green_count += 1
            else:
                mask.append(False)

        num_scored = len(input_ids) - self.config.prefix_length
        z_score = self._compute_z_score(green_count, num_scored)
        return mask, green_count, z_score


class UPVLogitsProcessor(LogitsProcessor):
    """Logits processor that biases green-list tokens determined by the generator network."""

    def __init__(self, config: UPVConfig, utils: UPVUtils) -> None:
        self.config = config
        self.utils = utils

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if input_ids.shape[-1] < self.config.prefix_length:
            return scores

        green_mask = torch.zeros_like(scores)
        for b_idx in range(input_ids.shape[0]):
            greenlist_ids = self.utils.get_greenlist_ids(input_ids[b_idx], scores[b_idx])
            green_mask[b_idx][greenlist_ids] = 1
        green_mask = green_mask.bool()
        scores[green_mask] = scores[green_mask] + self.config.delta
        return scores


class UPV(BaseAlgorithm):
    """UPV (Unforgeable Publicly Verifiable) watermark algorithm.

    Uses trained neural networks for green-list prediction (generation)
    and watermark detection, supporting both key-based and network-based
    detection modes.
    """

    def __init__(self, config: UPVConfig) -> None:
        self.config = config
        self.utils = UPVUtils(config)
        self.logits_processor = UPVLogitsProcessor(config, self.utils)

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

    def _detect_network_mode(self, encoded_text: torch.Tensor) -> tuple[bool, float | None]:
        """Detect watermark using the trained detector network."""
        inputs_bin = [
            self.utils.int_to_bin_list(tid.item(), self.config.bit_number)
            for tid in encoded_text
        ]
        inputs_bin = torch.tensor(inputs_bin, device=self.config.device)
        outputs = self.utils.detector_model(inputs_bin.unsqueeze(0).float())
        outputs = outputs.reshape([-1])
        predicted = (outputs.data > 0.5).int()
        is_watermarked = bool((predicted == 1).sum().item() > 0)
        return is_watermarked, None

    def detect_watermark(self, text: str, return_dict: bool = True, **kwargs):
        if not text or not text.strip():
            raise EmptyTextError("watermark detection")

        encoded = self.config.generation_tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )["input_ids"][0].to(self.config.device)

        if self.config.detect_mode == "key":
            _, _, z_score = self.utils.green_token_mask_and_stats(encoded)
            is_watermarked = bool(z_score > self.config.z_threshold)
            score = z_score
        else:
            is_watermarked, score = self._detect_network_mode(encoded)

        if return_dict:
            return {
                "is_watermarked": is_watermarked,
                "score": score,
                "threshold": self.config.z_threshold,
            }
        return (is_watermarked, score)
