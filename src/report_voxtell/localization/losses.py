"""Objectives for report-conditioned localization (manuscript §3.3).

The localizer must cover the reported lesion without spilling outside the
prostate, so a recall-weighted overlap term is combined with penalties on
response outside the anatomical support and in the zone the report excludes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as functional

_EPSILON = 1e-6


@dataclass(frozen=True)
class LocalizationLossWeights:
    """Relative weights of the localization objective terms."""

    tversky: float = 0.6
    dice: float = 0.3
    cross_entropy: float = 0.1
    outside_support: float = 0.4
    exterior_peak: float = 0.4
    zonal: float = 0.5
    positive_weight: float = 4.0


def focal_tversky_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 0.1,
    beta: float = 0.9,
    gamma: float = 0.75,
) -> torch.Tensor:
    """Tversky overlap with ``beta > alpha`` so missed lesion voxels dominate."""
    probability = torch.sigmoid(logits)
    dims = tuple(range(2, logits.ndim))
    true_positive = (probability * target).sum(dims)
    false_positive = (probability * (1 - target)).sum(dims)
    false_negative = ((1 - probability) * target).sum(dims)
    score = (true_positive + _EPSILON) / (
        true_positive + alpha * false_positive + beta * false_negative + _EPSILON
    )
    return ((1 - score) ** gamma).mean()


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    dims = tuple(range(2, logits.ndim))
    intersection = (probability * target).sum(dims)
    score = (2 * intersection + _EPSILON) / (probability.sum(dims) + target.sum(dims) + _EPSILON)
    return (1 - score).mean()


def region_response(logits: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """Mean predicted probability inside *region*, per sample."""
    dims = tuple(range(2, logits.ndim))
    probability = torch.sigmoid(logits)
    return (probability * region).sum(dims) / region.sum(dims).clamp_min(_EPSILON)


def outside_support_loss(logits: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Penalise probability outside the permitted anatomical support."""
    return region_response(logits, 1 - support.clamp(0, 1)).mean()


def exterior_peak_loss(
    logits: torch.Tensor,
    support: torch.Tensor,
    *,
    fraction: float = 0.01,
) -> torch.Tensor:
    """Penalise the brightest exterior voxels, which a mean would dilute away."""
    probability = torch.sigmoid(logits)
    exterior = support <= 0
    losses = []
    for sample, sample_exterior in zip(probability, exterior, strict=True):
        values = sample[sample_exterior]
        if values.numel() == 0:
            losses.append(sample.new_zeros(()))
            continue
        count = max(1, int(values.numel() * fraction))
        losses.append(values.topk(count).values.mean())
    return torch.stack(losses).mean()


def zonal_alignment_loss(
    logits: torch.Tensor,
    reported_zone: torch.Tensor,
    other_zone: torch.Tensor,
    *,
    margin: float = 0.1,
    other_zone_weight: float = 0.5,
) -> torch.Tensor:
    """Prefer the zone named by the report over the opposite zone."""
    reported = region_response(logits, reported_zone)
    other = region_response(logits, other_zone)
    ranking = functional.relu(margin - reported + other)
    return (ranking + other_zone_weight * other).mean()


def localization_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    support: torch.Tensor,
    *,
    reported_zone: torch.Tensor | None = None,
    other_zone: torch.Tensor | None = None,
    weights: LocalizationLossWeights | None = None,
) -> torch.Tensor:
    """Combine overlap, containment, and zonal-agreement terms into one scalar."""
    weights = weights or LocalizationLossWeights()
    positive_weight = torch.as_tensor(
        weights.positive_weight, device=logits.device, dtype=logits.dtype
    )
    loss = (
        weights.tversky * focal_tversky_loss(logits, target)
        + weights.dice * soft_dice_loss(logits, target)
        + weights.cross_entropy
        * functional.binary_cross_entropy_with_logits(logits, target, pos_weight=positive_weight)
    )
    loss = loss + weights.outside_support * outside_support_loss(logits, target)
    loss = loss + weights.exterior_peak * exterior_peak_loss(logits, support)
    if reported_zone is not None and other_zone is not None:
        loss = loss + weights.zonal * zonal_alignment_loss(logits, reported_zone, other_zone)
    return loss
