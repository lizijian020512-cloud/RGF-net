"""Anatomical constraints that keep the localizer response inside the prostate."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage

from report_voxtell.constants import CENTRAL_GLAND_LABEL, PERIPHERAL_ZONE_LABEL

_ZONE_LABELS = {
    "peripheral zone": PERIPHERAL_ZONE_LABEL,
    "central gland": CENTRAL_GLAND_LABEL,
}


def prostate_support(
    zonal: np.ndarray,
    spacing_mm: Sequence[float],
    *,
    margin_mm: float = 5.0,
) -> np.ndarray:
    """Allow response inside the prostate and within a physical margin around it."""
    if margin_mm < 0:
        raise ValueError("margin_mm must be nonnegative")
    prostate = np.asarray(zonal) > 0
    if not prostate.any():
        return prostate.astype(np.float32)
    distance = ndimage.distance_transform_edt(~prostate, sampling=tuple(spacing_mm))
    return (distance <= margin_mm).astype(np.float32)


def reported_zone_masks(
    zonal: np.ndarray,
    report_text: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Split the prostate into the zone the report names and the opposite zone.

    Returns ``None`` when the report names both zones or neither, because no
    single zone is then preferred.
    """
    named = [name for name in _ZONE_LABELS if name in report_text]
    if len(named) != 1:
        return None

    labels = np.asarray(zonal)
    reported_label = _ZONE_LABELS[named[0]]
    other_label = (
        CENTRAL_GLAND_LABEL if reported_label == PERIPHERAL_ZONE_LABEL else PERIPHERAL_ZONE_LABEL
    )
    reported = (labels == reported_label).astype(np.float32)
    other = (labels == other_label).astype(np.float32)
    if not reported.any() or not other.any():
        return None
    return reported, other
