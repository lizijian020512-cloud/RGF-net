"""Segmentation and detection metrics (manuscript §4).

Voxel metrics are DSC, IoU, Recall, HD, and HD95. Lesion metrics treat each 3D
26-connected component as the unit: predictions and references are matched
one-to-one by descending IoU, a match at or above the IoU threshold is a hit,
and unmatched predictions are false positives. Loc@ metrics measure the distance
from the single global similarity-map peak to the nearest reference lesion.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

CONNECTIVITY_26 = ndimage.generate_binary_structure(3, 3)
LESION_IOU_THRESHOLD = 0.10
_EPSILON = 1e-5


@dataclass(frozen=True)
class VoxelMetrics:
    """Voxel-level overlap and boundary agreement for one case."""

    dice: float
    iou: float
    recall: float
    hausdorff: float
    hausdorff95: float
    predicted_voxels: int
    reference_voxels: int


@dataclass(frozen=True)
class LesionMetrics:
    """Lesion-level detection counts for one case."""

    hits: int
    reference_lesions: int
    false_positives: int

    @property
    def hit_rate(self) -> float:
        if self.reference_lesions == 0:
            return math.nan
        return self.hits / self.reference_lesions


def surface_distances(
    prediction: np.ndarray,
    reference: np.ndarray,
    spacing_mm: Sequence[float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Symmetric surface-to-surface distances in millimetres."""
    predicted = np.asarray(prediction).astype(bool)
    referenced = np.asarray(reference).astype(bool)
    if not predicted.any() and not referenced.any():
        return np.zeros(1, dtype=np.float32)
    if not predicted.any() or not referenced.any():
        return np.zeros(0, dtype=np.float32)

    structure = ndimage.generate_binary_structure(predicted.ndim, 1)
    predicted_surface = predicted ^ ndimage.binary_erosion(
        predicted, structure=structure, border_value=0
    )
    reference_surface = referenced ^ ndimage.binary_erosion(
        referenced, structure=structure, border_value=0
    )
    spacing = tuple(spacing_mm)
    forward = ndimage.distance_transform_edt(~reference_surface, sampling=spacing)[
        predicted_surface
    ]
    backward = ndimage.distance_transform_edt(~predicted_surface, sampling=spacing)[
        reference_surface
    ]
    return np.concatenate([forward, backward]).astype(np.float32)


def voxel_metrics(
    probability: np.ndarray,
    reference: np.ndarray,
    *,
    threshold: float = 0.5,
    spacing_mm: Sequence[float] = (1.0, 1.0, 1.0),
) -> VoxelMetrics:
    """Voxel metrics of one case at *threshold*."""
    predicted = np.squeeze(np.asarray(probability)) > threshold
    referenced = np.squeeze(np.asarray(reference)).astype(bool)
    if predicted.shape != referenced.shape:
        raise ValueError("probability and reference must have the same shape")

    true_positive = float(np.logical_and(predicted, referenced).sum())
    predicted_total = float(predicted.sum())
    reference_total = float(referenced.sum())

    union = predicted_total + reference_total - true_positive
    distances = surface_distances(predicted, referenced, spacing_mm)
    return VoxelMetrics(
        dice=(
            2.0 * true_positive / (predicted_total + reference_total + _EPSILON)
            if predicted_total + reference_total > 0
            else 1.0
        ),
        iou=true_positive / (union + _EPSILON) if union > 0 else 1.0,
        recall=true_positive / reference_total if reference_total > 0 else math.nan,
        hausdorff=float(distances.max()) if distances.size else math.nan,
        hausdorff95=float(np.percentile(distances, 95)) if distances.size else math.nan,
        predicted_voxels=int(predicted_total),
        reference_voxels=int(reference_total),
    )


def match_lesions(
    prediction: np.ndarray,
    reference: np.ndarray,
    *,
    iou_threshold: float = LESION_IOU_THRESHOLD,
) -> list[tuple[int, int, float]]:
    """Greedily match components one-to-one by descending IoU."""
    predicted = np.asarray(prediction).astype(bool)
    referenced = np.asarray(reference).astype(bool)
    if predicted.shape != referenced.shape:
        raise ValueError("prediction and reference must have the same shape")

    predicted_labels, n_predicted = ndimage.label(predicted, structure=CONNECTIVITY_26)
    reference_labels, n_reference = ndimage.label(referenced, structure=CONNECTIVITY_26)
    if n_predicted == 0 or n_reference == 0:
        return []

    predicted_sizes = np.bincount(predicted_labels.ravel(), minlength=n_predicted + 1)
    reference_sizes = np.bincount(reference_labels.ravel(), minlength=n_reference + 1)

    overlap = (predicted_labels > 0) & (reference_labels > 0)
    if not overlap.any():
        return []
    codes = (
        predicted_labels[overlap].astype(np.int64) * (n_reference + 1) + reference_labels[overlap]
    )
    counts = np.bincount(codes)

    candidates: list[tuple[float, int, int]] = []
    for code in np.flatnonzero(counts):
        predicted_id = int(code) // (n_reference + 1)
        reference_id = int(code) % (n_reference + 1)
        if predicted_id == 0 or reference_id == 0:
            continue
        intersection = int(counts[code])
        union = int(predicted_sizes[predicted_id] + reference_sizes[reference_id] - intersection)
        iou = intersection / union
        if iou >= iou_threshold:
            candidates.append((iou, predicted_id, reference_id))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_predicted: set[int] = set()
    used_reference: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for iou, predicted_id, reference_id in candidates:
        if predicted_id in used_predicted or reference_id in used_reference:
            continue
        used_predicted.add(predicted_id)
        used_reference.add(reference_id)
        matches.append((predicted_id, reference_id, iou))
    return matches


def lesion_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    *,
    iou_threshold: float = LESION_IOU_THRESHOLD,
) -> LesionMetrics:
    """Hit count, reference-lesion count, and false positives for one case."""
    predicted = np.asarray(prediction).astype(bool)
    referenced = np.asarray(reference).astype(bool)
    n_predicted = int(ndimage.label(predicted, structure=CONNECTIVITY_26)[1])
    n_reference = int(ndimage.label(referenced, structure=CONNECTIVITY_26)[1])
    matches = match_lesions(predicted, referenced, iou_threshold=iou_threshold)
    return LesionMetrics(
        hits=len(matches),
        reference_lesions=n_reference,
        false_positives=n_predicted - len(matches),
    )


def peak_distance_mm(
    similarity: np.ndarray,
    reference: np.ndarray,
    *,
    spacing_mm: Sequence[float] = (1.0, 1.0, 1.0),
) -> float:
    """Distance from the global similarity peak to the nearest reference lesion."""
    referenced = np.asarray(reference).astype(bool)
    if not referenced.any():
        return math.nan
    values = np.asarray(similarity)
    if values.shape != referenced.shape:
        raise ValueError("similarity and reference must have the same shape")
    peak = np.unravel_index(int(np.argmax(values)), values.shape)
    distance = ndimage.distance_transform_edt(~referenced, sampling=tuple(spacing_mm))
    return float(distance[peak])


def localization_rate(distances: Sequence[float], tolerance_mm: float) -> float:
    """Fraction of cases whose similarity peak lies within *tolerance_mm*."""
    finite = [value for value in distances if not math.isnan(value)]
    if not finite:
        return math.nan
    return sum(value <= tolerance_mm for value in finite) / len(finite)


def summarise(values: Sequence[float]) -> tuple[float, float]:
    """Mean and standard deviation over the finite entries of *values*."""
    finite = np.array([value for value in values if not math.isnan(value)], dtype=float)
    if finite.size == 0:
        return math.nan, math.nan
    return float(finite.mean()), float(finite.std())
