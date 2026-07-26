from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from report_voxtell.localization.losses import (  # noqa: E402
    LocalizationLossWeights,
    exterior_peak_loss,
    focal_tversky_loss,
    localization_loss,
    outside_support_loss,
    region_response,
    soft_dice_loss,
    zonal_alignment_loss,
)


def _target() -> torch.Tensor:
    target = torch.zeros(1, 1, 8, 8, 8)
    target[..., 2:5, 2:5, 2:5] = 1.0
    return target


def _logits_from(mask: torch.Tensor, *, confidence: float = 6.0) -> torch.Tensor:
    return (mask * 2 - 1) * confidence


def test_overlap_losses_reward_a_matching_prediction() -> None:
    target = _target()

    matched = focal_tversky_loss(_logits_from(target), target)
    inverted = focal_tversky_loss(_logits_from(1 - target), target)

    assert matched < 0.05
    assert inverted > matched
    assert soft_dice_loss(_logits_from(target), target) < 0.05


def test_tversky_penalises_a_miss_more_than_a_false_positive() -> None:
    target = _target()
    under = target.clone()
    under[..., 2:3, 2:5, 2:5] = 0.0
    over = target.clone()
    over[..., 5:6, 2:5, 2:5] = 1.0

    assert focal_tversky_loss(_logits_from(under), target) > focal_tversky_loss(
        _logits_from(over), target
    )


def test_region_response_averages_probability_inside_the_region() -> None:
    region = _target()
    logits = torch.full((1, 1, 8, 8, 8), -6.0)
    logits[..., 2:5, 2:5, 2:5] = 6.0

    assert float(region_response(logits, region)) == pytest.approx(1.0, abs=1e-2)


def test_outside_support_loss_penalises_leakage() -> None:
    support = _target()
    inside = _logits_from(support)
    outside = _logits_from(1 - support)

    assert float(outside_support_loss(inside, support)) < float(
        outside_support_loss(outside, support)
    )


def test_exterior_peak_loss_reacts_to_a_single_bright_voxel() -> None:
    support = _target()
    quiet = torch.full((1, 1, 8, 8, 8), -6.0)
    loud = quiet.clone()
    loud[..., 7, 7, 7] = 6.0

    assert float(exterior_peak_loss(loud, support)) > float(exterior_peak_loss(quiet, support))


def test_exterior_peak_loss_is_zero_when_support_fills_the_volume() -> None:
    support = torch.ones(1, 1, 8, 8, 8)

    assert float(exterior_peak_loss(torch.zeros(1, 1, 8, 8, 8), support)) == 0.0


def test_zonal_alignment_prefers_the_reported_zone() -> None:
    reported = torch.zeros(1, 1, 8, 8, 8)
    reported[..., :4, :, :] = 1.0
    other = 1 - reported

    agreeing = _logits_from(reported)
    disagreeing = _logits_from(other)

    assert float(zonal_alignment_loss(agreeing, reported, other)) < float(
        zonal_alignment_loss(disagreeing, reported, other)
    )


def test_localization_loss_combines_every_term() -> None:
    target = _target()
    support = torch.ones_like(target)
    reported = torch.zeros_like(target)
    reported[..., :4, :, :] = 1.0

    without_zone = localization_loss(_logits_from(target), target, support)
    with_zone = localization_loss(
        _logits_from(target),
        target,
        support,
        reported_zone=reported,
        other_zone=1 - reported,
    )

    assert float(without_zone) >= 0.0
    assert float(with_zone) != float(without_zone)


def test_zero_weights_reduce_the_loss_to_zero() -> None:
    target = _target()
    weights = LocalizationLossWeights(
        tversky=0.0,
        dice=0.0,
        cross_entropy=0.0,
        outside_support=0.0,
        exterior_peak=0.0,
    )

    loss = localization_loss(_logits_from(target), target, torch.ones_like(target), weights=weights)

    assert float(loss) == pytest.approx(0.0)
