from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from report_voxtell.segmentation.losses import (  # noqa: E402
    deep_supervision_loss,
    segmentation_loss,
    single_scale_loss,
    soft_dice_loss,
)


def _target() -> torch.Tensor:
    target = torch.zeros(2, 8, 8, 8)
    target[:, 2:5, 2:5, 2:5] = 1.0
    return target


def _logits_from(mask: torch.Tensor, *, confidence: float = 8.0) -> torch.Tensor:
    return (mask * 2 - 1) * confidence


def test_dice_loss_vanishes_for_a_matching_prediction() -> None:
    target = _target()

    assert float(soft_dice_loss(_logits_from(target), target)) < 1e-2
    assert float(soft_dice_loss(_logits_from(1 - target), target)) > 0.9


def test_single_scale_loss_is_lower_for_the_better_prediction() -> None:
    target = _target()
    partial = target.clone()
    partial[:, 2:3] = 0.0

    assert float(single_scale_loss(_logits_from(target), target)) < float(
        single_scale_loss(_logits_from(partial), target)
    )


def test_deep_supervision_downsamples_the_target_for_coarser_scales() -> None:
    target = _target()
    outputs = [
        _logits_from(target),
        _logits_from(
            torch.nn.functional.interpolate(
                target.unsqueeze(1), size=(4, 4, 4), mode="nearest"
            ).squeeze(1)
        ),
    ]

    loss = deep_supervision_loss(outputs, target)

    assert float(loss) < 0.1


def test_deep_supervision_weights_sum_to_one() -> None:
    target = _target()
    perfect = _logits_from(target)
    single = float(single_scale_loss(perfect, target))
    multi = float(deep_supervision_loss([perfect, perfect, perfect], target))

    assert multi == pytest.approx(single, abs=1e-5)


def test_deep_supervision_accepts_a_class_axis() -> None:
    target = _target()
    outputs = [_logits_from(target).unsqueeze(1)]

    assert float(deep_supervision_loss(outputs, target)) < 0.1


def test_segmentation_loss_dispatches_on_the_output_type() -> None:
    target = _target()
    logits = _logits_from(target)

    assert float(segmentation_loss(logits, target)) == pytest.approx(
        float(single_scale_loss(logits, target))
    )
    assert float(segmentation_loss([logits], target)) == pytest.approx(
        float(deep_supervision_loss([logits], target))
    )
