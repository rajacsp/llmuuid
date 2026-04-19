"""SynthID watermark detectors.

Provides mean, weighted-mean, and Bayesian detection strategies for the
SynthID tournament-based watermarking algorithm.

Adapted from the MarkLLM reference (THU-BPM) into the llmuuid package structure.
"""

from __future__ import annotations

import abc
import gc
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Base detector
# ---------------------------------------------------------------------------

class SynthIDDetector(abc.ABC):
    """Base class for SynthID watermark detectors."""

    @abc.abstractmethod
    def detect(self, g_values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Compute detection scores.

        Args:
            g_values: Shape ``[batch_size, seq_len, watermarking_depth]``.
            mask: Binary array ``[batch_size, seq_len]``.

        Returns:
            Scores of shape ``[batch_size]``.
        """


# ---------------------------------------------------------------------------
# Mean detector
# ---------------------------------------------------------------------------

class MeanDetector(SynthIDDetector):
    """Simple mean of unmasked g-values across depth and sequence."""

    def detect(self, g_values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        watermarking_depth = g_values.shape[-1]
        num_unmasked = np.sum(mask, axis=1)
        return np.sum(g_values * np.expand_dims(mask, 2), axis=(1, 2)) / (
            watermarking_depth * num_unmasked
        )


# ---------------------------------------------------------------------------
# Weighted-mean detector
# ---------------------------------------------------------------------------

class WeightedMeanDetector(SynthIDDetector):
    """Weighted mean of unmasked g-values with linearly decreasing weights."""

    def detect(
        self,
        g_values: np.ndarray,
        mask: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        watermarking_depth = g_values.shape[-1]

        if weights is None:
            weights = np.linspace(start=10, stop=1, num=watermarking_depth)

        # Normalise so weights sum to watermarking_depth.
        weights = weights * (watermarking_depth / np.sum(weights))
        g_values = g_values * np.expand_dims(weights, axis=(0, 1))

        num_unmasked = np.sum(mask, axis=1)
        return np.sum(g_values * np.expand_dims(mask, 2), axis=(1, 2)) / (
            watermarking_depth * num_unmasked
        )


# ---------------------------------------------------------------------------
# Bayesian detector – neural network components
# ---------------------------------------------------------------------------

class LikelihoodModelWatermarked(nn.Module):
    """Likelihood model P(g_values | watermarked)."""

    def __init__(self, watermarking_depth: int) -> None:
        super().__init__()
        self.watermarking_depth = watermarking_depth
        self.beta = nn.Parameter(
            -2.5 + 0.001 * torch.randn(1, 1, watermarking_depth)
        )
        self.delta = nn.Parameter(
            0.001 * torch.randn(1, 1, watermarking_depth, watermarking_depth)
        )

    def l2_loss(self) -> torch.Tensor:
        return torch.sum(self.delta ** 2)

    def forward(self, g_values: torch.Tensor) -> torch.Tensor:
        x = g_values.unsqueeze(-2).repeat(1, 1, self.watermarking_depth, 1)
        x = torch.tril(x, diagonal=-1)
        logits = torch.sum(self.delta * x, dim=-1) + self.beta
        p_two = torch.sigmoid(logits)
        p_one = 1 - p_two
        return 0.5 * ((g_values + 0.5) * p_two + p_one)


class LikelihoodModelUnwatermarked(nn.Module):
    """Likelihood model P(g_values | unwatermarked)."""

    def forward(self, g_values: torch.Tensor) -> torch.Tensor:
        return 0.5 * torch.ones_like(g_values)


class BayesianDetectorModule(nn.Module):
    """Bayesian detector computing P(watermarked | g_values)."""

    def __init__(self, watermarking_depth: int, baserate: float = 0.5) -> None:
        super().__init__()
        self.watermarking_depth = watermarking_depth
        self.likelihood_wm = LikelihoodModelWatermarked(watermarking_depth)
        self.likelihood_uwm = LikelihoodModelUnwatermarked()
        self.prior = nn.Parameter(torch.tensor([baserate]))

    def l2_loss(self) -> torch.Tensor:
        return self.likelihood_wm.l2_loss()

    def forward(self, g_values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        ll_wm = self.likelihood_wm(g_values)
        ll_uwm = self.likelihood_uwm(g_values)

        mask = mask.unsqueeze(-1)
        prior = torch.clamp(self.prior, 1e-5, 1 - 1e-5)

        log_odds = torch.log(torch.clamp(ll_wm, min=1e-30)) - torch.log(
            torch.clamp(ll_uwm, min=1e-30)
        )
        rel_surprisal = torch.sum(log_odds * mask, dim=(1, 2))
        rel_surprisal += torch.log(prior) - torch.log(1 - prior)
        return torch.sigmoid(rel_surprisal)


# ---------------------------------------------------------------------------
# Bayesian detector training helpers
# ---------------------------------------------------------------------------

def _pad_to_len(
    arr: torch.Tensor,
    target_len: int,
    *,
    left_pad: bool,
    eos_token: int,
    device: torch.device,
) -> torch.Tensor:
    """Pad or truncate tensor along dim-1 to *target_len*."""
    if arr.shape[1] < target_len:
        pad_shape = list(arr.shape)
        pad_shape[1] = target_len - pad_shape[1]
        padded = torch.ones(pad_shape, device=device, dtype=torch.long) * eos_token
        if left_pad:
            return torch.cat((padded, arr), dim=1)
        return torch.cat((arr, padded), dim=1)
    return arr[:, :target_len]


def _filter_and_truncate(
    outputs: torch.Tensor,
    truncation_length: int | None,
    eos_token_mask: torch.Tensor,
) -> torch.Tensor:
    if truncation_length:
        outputs = outputs[:, :truncation_length]
        keep = torch.sum(eos_token_mask, dim=1) >= truncation_length
        return outputs[keep, :]
    return outputs


def _process_outputs_for_training(
    all_outputs,
    logits_processor,
    tokenizer: Any,
    *,
    pos_truncation_length: int,
    neg_truncation_length: int,
    max_length: int,
    is_cv: bool,
    is_pos: bool,
    torch_device: torch.device,
):
    all_masks, all_g_values = [], []
    for outputs in all_outputs:
        eos_mask = logits_processor.compute_eos_token_mask(
            input_ids=outputs, eos_token_id=tokenizer.eos_token_id
        )
        if is_pos or is_cv:
            outputs = _filter_and_truncate(outputs, pos_truncation_length, eos_mask)
        else:
            outputs = _filter_and_truncate(outputs, neg_truncation_length, eos_mask)
        if outputs.shape[0] == 0:
            continue

        outputs = _pad_to_len(
            outputs, max_length, left_pad=False,
            eos_token=tokenizer.eos_token_id, device=torch_device,
        )
        eos_mask = logits_processor.compute_eos_token_mask(
            input_ids=outputs, eos_token_id=tokenizer.eos_token_id
        )
        ctx_mask = logits_processor.compute_context_repetition_mask(input_ids=outputs)
        ctx_mask = _pad_to_len(
            ctx_mask, max_length, left_pad=True, eos_token=0, device=torch_device,
        )
        combined = ctx_mask * eos_mask
        g_vals = logits_processor.compute_g_values(input_ids=outputs)
        g_vals = _pad_to_len(
            g_vals, max_length, left_pad=True, eos_token=0, device=torch_device,
        )
        all_masks.append(combined)
        all_g_values.append(g_vals)
    return all_masks, all_g_values


def _train_model(
    module: BayesianDetectorModule,
    g_values: torch.Tensor,
    mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    epochs: int = 250,
    lr: float = 1e-3,
    batch_size: int = 64,
    l2_weight: float = 0.0,
    g_val: torch.Tensor | None = None,
    m_val: torch.Tensor | None = None,
    l_val: torch.Tensor | None = None,
) -> tuple[dict, float]:
    optimizer = torch.optim.Adam(module.parameters(), lr=lr)
    best_loss = float("inf")
    best_state = None
    history: dict = {}

    for epoch in range(epochs):
        module.train()
        losses = []
        for i in range(0, len(g_values), batch_size):
            bg = g_values[i : i + batch_size]
            bm = mask[i : i + batch_size]
            bl = labels[i : i + batch_size]
            optimizer.zero_grad()
            pred = module(bg, bm)
            loss = F.binary_cross_entropy(pred, bl.float()) + l2_weight * module.l2_loss()
            losses.append(loss.item())
            loss.backward()
            optimizer.step()

        module.eval()
        with torch.no_grad():
            if g_val is not None:
                vp = module(g_val, m_val)
                vl = F.binary_cross_entropy(vp, l_val.float()).item()
                if vl < best_loss:
                    best_loss = vl
                    best_state = module.state_dict()
                history[epoch] = {"train": sum(losses) / len(losses), "val": vl}

    if best_state is not None:
        module.load_state_dict(best_state)
    return history, best_loss


class BayesianDetector(SynthIDDetector):
    """Bayesian detector that requires training on watermarked / unwatermarked data.

    Training is triggered automatically on construction when a *logits_processor*
    is provided.  After training, :meth:`detect` uses the learned module.
    """

    def __init__(self, logits_processor) -> None:
        self.logits_processor = logits_processor
        self.device = torch.device(logits_processor.device)
        self.tokenizer = logits_processor.config.generation_tokenizer
        self.trained_module: BayesianDetectorModule | None = None
        self.pos_truncation_length = 200
        self.neg_truncation_length = 200
        self.max_padded_length = 1000
        self._train()

    # -- public API --

    def detect(self, g_values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if self.trained_module is None:
            raise RuntimeError("Bayesian detector has not been trained.")
        g_t = torch.tensor(g_values, dtype=torch.float32, device=self.device)
        m_t = torch.tensor(mask, device=self.device)
        with torch.no_grad():
            return self.trained_module(g_t, m_t).cpu().numpy()

    # -- training internals --

    def _train(self) -> None:
        from llmuuid.evaluation.datasets import C4Dataset  # lazy to avoid circular

        dataset = C4Dataset("dataset/c4/processed_c4.json", max_samples=1000)
        wm_texts = self._generate_watermarked(dataset)
        uwm_tok = self._tokenize_texts(dataset.natural_texts)
        wm_tok = self._tokenize_texts(wm_texts)

        try:
            from sklearn import model_selection
        except ImportError as exc:
            raise ImportError(
                "scikit-learn is required for Bayesian detector training. "
                "Install it with: pip install scikit-learn"
            ) from exc

        tr_wm, cv_wm = model_selection.train_test_split(wm_tok, test_size=0.3)
        tr_uwm, cv_uwm = model_selection.train_test_split(uwm_tok, test_size=0.3)

        proc = _process_outputs_for_training
        wm_m_tr, wm_g_tr = proc(
            [torch.tensor(o, device=self.device, dtype=torch.long) for o in tr_wm],
            self.logits_processor, self.tokenizer,
            pos_truncation_length=self.pos_truncation_length,
            neg_truncation_length=self.neg_truncation_length,
            max_length=self.max_padded_length, is_pos=True, is_cv=False,
            torch_device=self.device,
        )
        wm_m_cv, wm_g_cv = proc(
            [torch.tensor(o, device=self.device, dtype=torch.long) for o in cv_wm],
            self.logits_processor, self.tokenizer,
            pos_truncation_length=self.pos_truncation_length,
            neg_truncation_length=self.neg_truncation_length,
            max_length=self.max_padded_length, is_pos=True, is_cv=True,
            torch_device=self.device,
        )
        uwm_m_tr, uwm_g_tr = proc(
            [torch.tensor(o, device=self.device, dtype=torch.long) for o in tr_uwm],
            self.logits_processor, self.tokenizer,
            pos_truncation_length=self.pos_truncation_length,
            neg_truncation_length=self.neg_truncation_length,
            max_length=self.max_padded_length, is_pos=False, is_cv=False,
            torch_device=self.device,
        )
        uwm_m_cv, uwm_g_cv = proc(
            [torch.tensor(o, device=self.device, dtype=torch.long) for o in cv_uwm],
            self.logits_processor, self.tokenizer,
            pos_truncation_length=self.pos_truncation_length,
            neg_truncation_length=self.neg_truncation_length,
            max_length=self.max_padded_length, is_pos=False, is_cv=True,
            torch_device=self.device,
        )

        def _cat(lst):
            return torch.cat(lst, dim=0) if lst else torch.empty(0, device=self.device)

        tr_g = torch.cat([_cat(wm_g_tr), _cat(uwm_g_tr)], dim=0)
        tr_m = torch.cat([_cat(wm_m_tr), _cat(uwm_m_tr)], dim=0)
        tr_l = torch.cat([
            torch.ones(_cat(wm_m_tr).shape[0], dtype=torch.bool),
            torch.zeros(_cat(uwm_m_tr).shape[0], dtype=torch.bool),
        ]).to(self.device)

        cv_g = torch.cat([_cat(wm_g_cv), _cat(uwm_g_cv)], dim=0)
        cv_m = torch.cat([_cat(wm_m_cv), _cat(uwm_m_cv)], dim=0)
        cv_l = torch.cat([
            torch.ones(_cat(wm_m_cv).shape[0], dtype=torch.bool),
            torch.zeros(_cat(uwm_m_cv).shape[0], dtype=torch.bool),
        ]).to(self.device)

        # Free intermediates
        del wm_g_tr, wm_m_tr, uwm_g_tr, uwm_m_tr, wm_g_cv, wm_m_cv, uwm_g_cv, uwm_m_cv
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Squeeze and shuffle
        tr_g, tr_m, tr_l = tr_g.squeeze(), tr_m.squeeze(), tr_l.squeeze()
        cv_g, cv_m, cv_l = cv_g.squeeze(), cv_m.squeeze(), cv_l.squeeze()

        idx = torch.randperm(len(tr_l))
        tr_g, tr_m, tr_l = tr_g[idx], tr_m[idx], tr_l[idx]

        depth = len(self.logits_processor.keys)
        best_mod, best_loss = None, float("inf")
        for l2w in np.logspace(-3, -2, num=4):
            mod = BayesianDetectorModule(watermarking_depth=depth).to(self.device)
            _, vl = _train_model(
                mod, tr_g, tr_m, tr_l,
                epochs=50, lr=3e-3, l2_weight=float(l2w),
                g_val=cv_g, m_val=cv_m, l_val=cv_l,
            )
            if vl < best_loss:
                best_loss = vl
                best_mod = mod
        self.trained_module = best_mod

    def _generate_watermarked(self, dataset) -> list[str]:
        """Generate watermarked texts from dataset prompts."""
        import json, os
        cache_dir = "watermark/synthid/generated_texts"
        cache_path = os.path.join(cache_dir, "watermarked_texts.json")
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                return [item["watermarked_text"] for item in json.load(f)]

        texts = []
        for idx in range(dataset.prompt_nums):
            prompt = dataset.get_prompt(idx)
            wm = self.logits_processor.config.generation_model.generate(
                **self.logits_processor.config.generation_tokenizer(
                    prompt, return_tensors="pt", add_special_tokens=True
                ).to(self.device),
                **self.logits_processor.config.gen_kwargs,
            )
            decoded = self.logits_processor.config.generation_tokenizer.batch_decode(
                wm, skip_special_tokens=True
            )[0]
            texts.append(decoded[len(prompt):].strip())
        return texts

    def _tokenize_texts(self, texts, padded_length: int = 2500, batch_size: int = 16):
        batched, result = [], []
        eos = self.tokenizer.eos_token_id
        for text in texts:
            ids = self.tokenizer(
                text, return_tensors="pt", add_special_tokens=False
            )["input_ids"][0].tolist()
            ids = ids[:padded_length] if len(ids) >= padded_length else ids + [eos] * (padded_length - len(ids))
            batched.append(torch.tensor(ids, dtype=torch.long, device=self.device).unsqueeze(0))
            if len(batched) == batch_size:
                result.append(torch.cat(batched, dim=0))
                batched = []
        if batched:
            result.append(torch.cat(batched, dim=0))
        return result


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_detector(detector_name: str, logits_processor=None) -> SynthIDDetector:
    """Return a detector instance by name.

    Args:
        detector_name: One of ``"mean"``, ``"weighted_mean"``, ``"bayesian"``.
        logits_processor: Required for the Bayesian detector.

    Raises:
        ValueError: If *detector_name* is unknown.
    """
    if detector_name == "mean":
        return MeanDetector()
    if detector_name == "weighted_mean":
        return WeightedMeanDetector()
    if detector_name == "bayesian":
        return BayesianDetector(logits_processor)
    raise ValueError(
        f"Unknown detector '{detector_name}'. "
        "Choose from: mean, weighted_mean, bayesian"
    )
