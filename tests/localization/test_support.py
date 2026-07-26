from __future__ import annotations

import numpy as np
import pytest

from report_voxtell.localization.support import prostate_support, reported_zone_masks


def _zonal() -> np.ndarray:
    labels = np.zeros((20, 20, 20), dtype=np.uint8)
    labels[5:15, 5:15, 5:15] = 1
    labels[8:12, 8:12, 8:12] = 2
    return labels


def test_support_covers_the_prostate_and_its_margin() -> None:
    labels = _zonal()

    support = prostate_support(labels, (1.0, 1.0, 1.0), margin_mm=2.0)

    assert support.dtype == np.float32
    assert support[labels > 0].all()
    assert support[4, 10, 10] == 1.0
    assert support[2, 10, 10] == 0.0


def test_zero_margin_restricts_support_to_the_prostate() -> None:
    labels = _zonal()

    support = prostate_support(labels, (1.0, 1.0, 1.0), margin_mm=0.0)

    np.testing.assert_array_equal(support > 0, labels > 0)


def test_support_of_an_empty_prostate_is_empty() -> None:
    support = prostate_support(np.zeros((6, 6, 6), dtype=np.uint8), (1.0, 1.0, 1.0))

    assert not support.any()


def test_support_rejects_a_negative_margin() -> None:
    with pytest.raises(ValueError):
        prostate_support(_zonal(), (1.0, 1.0, 1.0), margin_mm=-1.0)


def test_reported_zone_splits_the_prostate_by_the_named_zone() -> None:
    labels = _zonal()

    masks = reported_zone_masks(labels, "Lesion: 8 mm lesion in the left peripheral zone")

    assert masks is not None
    reported, other = masks
    np.testing.assert_array_equal(reported > 0, labels == 1)
    np.testing.assert_array_equal(other > 0, labels == 2)


def test_reported_zone_is_undefined_when_the_report_names_both_zones() -> None:
    labels = _zonal()

    assert reported_zone_masks(labels, "peripheral zone and central gland") is None
    assert reported_zone_masks(labels, "no zone named here") is None


def test_reported_zone_is_undefined_when_a_zone_is_absent_from_the_mask() -> None:
    labels = np.zeros((10, 10, 10), dtype=np.uint8)
    labels[2:8, 2:8, 2:8] = 1

    assert reported_zone_masks(labels, "in the left peripheral zone") is None
