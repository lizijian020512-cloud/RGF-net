"""Segmentation objective: binary cross-entropy plus soft Dice (manuscript §3.5)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn import functional as functional

_EPSILON = 1e-5


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits).flatten(1)
    flat_target = target.flatten(1)
    intersection = (probability * flat_target).sum(1)
    score = (2 * intersection + _EPSILON) / (probability.sum(1) + flat_target.sum(1) + _EPSILON)
    return (1 - score).mean()


def single_scale_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return functional.binary_cross_entropy_with_logits(logits, target) + soft_dice_loss(
        logits, target
    )


def deep_supervision_loss(outputs: Sequence[torch.Tensor], target: torch.Tensor) -> torch.Tensor:
    """nnU-Net weighting: the full resolution counts most, each scale halves it."""
    raw_weights = [0.5**index for index in range(len(outputs))]
    total_weight = sum(raw_weights)

    loss = target.new_zeros(())
    for output, raw_weight in zip(outputs, raw_weights, strict=True):
        scaled = output.squeeze(1) if output.dim() == 5 and output.size(1) == 1 else output
        if scaled.shape != target.shape:
            scale_target = functional.interpolate(
                target.unsqueeze(1), size=scaled.shape[1:], mode="nearest"
            ).squeeze(1)
        else:
            scale_target = target
        loss = loss + (raw_weight / total_weight) * single_scale_loss(scaled, scale_target)
    return loss


def segmentation_loss(
    logits: torch.Tensor | Sequence[torch.Tensor], target: torch.Tensor
) -> torch.Tensor:
    """Dispatch to the deep-supervision or single-scale objective."""
    if isinstance(logits, torch.Tensor):
        return single_scale_loss(logits, target)
    return deep_supervision_loss(logits, target)
