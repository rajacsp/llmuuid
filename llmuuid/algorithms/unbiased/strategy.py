"""Reweighting strategies for the Unbiased watermark algorithm.

Provides DeltaStrategy (inverse-CDF sampling) and GammaStrategy
(permutation-based logit shifting) for distribution-preserving watermarking.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class WatermarkStrategy:
    """Base class for watermark reweighting strategies."""

    def from_random(
        self,
        rng: torch.Generator | list[torch.Generator],
        vocab_size: int,
    ) -> torch.Tensor:
        raise NotImplementedError

    def reweight_logits(
        self,
        shuffle: torch.Tensor,
        p_logits: torch.FloatTensor,
    ) -> torch.FloatTensor:
        raise NotImplementedError


class DeltaStrategy(WatermarkStrategy):
    """Delta-reweight strategy: inverse-CDF deterministic sampling."""

    def from_random(
        self,
        rng: torch.Generator | list[torch.Generator],
        vocab_size: int,
    ) -> torch.Tensor:
        if isinstance(rng, list):
            return torch.stack(
                [torch.rand((), generator=r, device=r.device) for r in rng]
            )
        return torch.rand((), generator=rng, device=rng.device)

    def reweight_logits(
        self,
        u: torch.Tensor,
        p_logits: torch.FloatTensor,
    ) -> torch.FloatTensor:
        cumsum = torch.cumsum(F.softmax(p_logits, dim=-1), dim=-1)
        index = torch.searchsorted(cumsum, u[..., None], right=True)
        index = torch.clamp(index, 0, p_logits.shape[-1] - 1)
        return torch.where(
            torch.arange(p_logits.shape[-1], device=p_logits.device) == index,
            torch.full_like(p_logits, 0),
            torch.full_like(p_logits, float("-inf")),
        )


class GammaStrategy(WatermarkStrategy):
    """Gamma-reweight strategy: permutation-based logit shifting."""

    def from_random(
        self,
        rng: torch.Generator | list[torch.Generator],
        vocab_size: int,
    ) -> torch.Tensor:
        if isinstance(rng, list):
            return torch.stack(
                [
                    torch.randperm(vocab_size, generator=r, device=r.device)
                    for r in rng
                ]
            )
        return torch.randperm(vocab_size, generator=rng, device=rng.device)

    def reweight_logits(
        self,
        shuffle: torch.Tensor,
        p_logits: torch.FloatTensor,
        alpha: float = 0.5,
    ) -> torch.FloatTensor:
        unshuffle = torch.argsort(shuffle, dim=-1)

        s_p_logits = torch.gather(p_logits, -1, shuffle)
        s_log_cumsum = torch.logcumsumexp(s_p_logits, dim=-1)
        s_log_cumsum = s_log_cumsum - s_log_cumsum[..., -1:]
        s_cumsum = torch.exp(s_log_cumsum)
        s_p = F.softmax(s_p_logits, dim=-1)

        # Boundary 1: alpha
        boundary_1 = torch.argmax(
            (s_cumsum > alpha).to(torch.int), dim=-1, keepdim=True
        )
        p_boundary_1 = torch.gather(s_p, -1, boundary_1)
        portion_1 = (torch.gather(s_cumsum, -1, boundary_1) - alpha) / p_boundary_1
        portion_1 = torch.clamp(portion_1, 0, 1)
        s_portion_1 = (s_cumsum > alpha).type_as(p_logits)
        s_portion_1.scatter_(-1, boundary_1, portion_1)

        # Boundary 2: 1 - alpha
        boundary_2 = torch.argmax(
            (s_cumsum > (1 - alpha)).to(torch.int), dim=-1, keepdim=True
        )
        p_boundary_2 = torch.gather(s_p, -1, boundary_2)
        portion_2 = (
            torch.gather(s_cumsum, -1, boundary_2) - (1 - alpha)
        ) / p_boundary_2
        portion_2 = torch.clamp(portion_2, 0, 1)
        s_portion_2 = (s_cumsum > (1 - alpha)).type_as(p_logits)
        s_portion_2.scatter_(-1, boundary_2, portion_2)

        s_combined = s_portion_2 / 2 + s_portion_1 / 2
        s_shift_logits = torch.log(s_combined)
        shift_logits = torch.gather(s_shift_logits, -1, unshuffle)

        return p_logits + shift_logits
