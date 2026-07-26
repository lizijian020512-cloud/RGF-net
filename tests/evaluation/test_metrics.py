from __future__ import annotations

import math

import numpy as np
import pytest

from report_voxtell.evaluation.metrics import (
    lesion_metrics,
    localization_rate,
    match_lesions,
    peak_distance_mm,
    summarise,
    surface_distances,
    voxel_metrics,
)


def _volume(*blocks: tuple[slice, slice, slice]) -> np.ndarray:
    volume = np.zeros((20, 20, 20), dtype=np.uint8)
    for block in blocks:
        volume[block] = 1
    return volume


def test_voxel_metrics_of_a_perfect_prediction() -> None:
    reference = _volume((slice(4, 8), slice(4, 8), slice(4, 8)))

    metrics = voxel_metrics(reference.astype(np.float32), reference)

    assert metrics.dice == pytest.approx(1.0, abs=1e-4)
    assert metrics.iou == pytest.approx(1.0, abs=1e-4)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.hausdorff95 == pytest.approx(0.0)
    assert metrics.predicted_voxels == metrics.reference_voxels == 64


def test_voxel_metrics_of_a_disjoint_prediction() -> None:
    reference = _volume((slice(2, 5), slice(2, 5), slice(2, 5)))
    prediction = _volume((slice(12, 15), slice(12, 15), slice(12, 15)))

    metrics = voxel_metrics(prediction.astype(np.float32), reference)

    assert metrics.dice == pytest.approx(0.0, abs=1e-4)
    assert metrics.recall == pytest.approx(0.0)
    assert metrics.hausdorff95 > 0


def test_voxel_metrics_scale_distances_by_spacing() -> None:
    reference = _volume((slice(4, 8), slice(4, 8), slice(4, 8)))
    prediction = _volume((slice(4, 10), slice(4, 8), slice(4, 8)))

    isotropic = voxel_metrics(prediction.astype(np.float32), reference)
    anisotropic = voxel_metrics(
        prediction.astype(np.float32), reference, spacing_mm=(2.0, 1.0, 1.0)
    )

    assert anisotropic.hausdorff == pytest.approx(2 * isotropic.hausdorff)


def test_voxel_metrics_reject_mismatched_shapes() -> None:
    with pytest.raises(ValueError):
        voxel_metrics(np.zeros((4, 4, 4)), np.zeros((4, 4, 5)))


def test_surface_distances_of_two_empty_volumes_is_zero() -> None:
    distances = surface_distances(np.zeros((4, 4, 4)), np.zeros((4, 4, 4)))

    assert distances.tolist() == [0.0]


def test_match_lesions_pairs_each_component_once() -> None:
    reference = _volume(
        (slice(2, 6), slice(2, 6), slice(2, 6)),
        (slice(12, 16), slice(12, 16), slice(12, 16)),
    )
    prediction = _volume(
        (slice(2, 6), slice(2, 6), slice(2, 6)),
        (slice(12, 16), slice(12, 16), slice(12, 16)),
    )

    matches = match_lesions(prediction, reference)

    assert len(matches) == 2
    assert {predicted for predicted, _, _ in matches} == {1, 2}
    assert {referenced for _, referenced, _ in matches} == {1, 2}


def test_lesion_metrics_count_misses_and_false_positives() -> None:
    reference = _volume(
        (slice(2, 6), slice(2, 6), slice(2, 6)),
        (slice(12, 16), slice(12, 16), slice(12, 16)),
    )
    prediction = _volume(
        (slice(2, 6), slice(2, 6), slice(2, 6)),
        (slice(17, 19), slice(17, 19), slice(17, 19)),
    )

    metrics = lesion_metrics(prediction, reference)

    assert metrics.hits == 1
    assert metrics.reference_lesions == 2
    assert metrics.false_positives == 1
    assert metrics.hit_rate == pytest.approx(0.5)


def test_lesion_metrics_ignore_overlap_below_the_iou_threshold() -> None:
    reference = _volume((slice(2, 12), slice(2, 12), slice(2, 12)))
    prediction = _volume((slice(11, 13), slice(11, 13), slice(11, 13)))

    metrics = lesion_metrics(prediction, reference)

    assert metrics.hits == 0
    assert metrics.false_positives == 1


def test_hit_rate_is_undefined_without_reference_lesions() -> None:
    metrics = lesion_metrics(np.zeros((6, 6, 6)), np.zeros((6, 6, 6)))

    assert metrics.reference_lesions == 0
    assert math.isnan(metrics.hit_rate)


def test_peak_distance_uses_the_global_maximum() -> None:
    reference = _volume((slice(2, 5), slice(2, 5), slice(2, 5)))
    similarity = np.zeros_like(reference, dtype=np.float32)
    similarity[3, 3, 3] = 1.0

    assert peak_distance_mm(similarity, reference) == pytest.approx(0.0)

    similarity[3, 3, 3] = 0.0
    similarity[10, 3, 3] = 1.0
    assert peak_distance_mm(similarity, reference) > 5.0


def test_peak_distance_is_undefined_without_a_reference() -> None:
    assert math.isnan(peak_distance_mm(np.ones((4, 4, 4)), np.zeros((4, 4, 4))))


def test_localization_rate_ignores_undefined_distances() -> None:
    assert localization_rate([1.0, 4.0, 9.0, math.nan], 5.0) == pytest.approx(2 / 3)
    assert math.isnan(localization_rate([math.nan], 5.0))


def test_summarise_reports_mean_and_deviation() -> None:
    mean, deviation = summarise([1.0, 3.0, math.nan])

    assert mean == pytest.approx(2.0)
    assert deviation == pytest.approx(1.0)
