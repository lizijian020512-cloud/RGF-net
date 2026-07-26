"""Derive concise lesion locations from masks in RAS physical space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class LesionDescriptor:
    """Anatomical description of one connected lesion component."""

    laterality: str
    anteroposterior: str
    level: str
    zone: str
    size_mm: float
    voxel_count: int


def _validated_mask(value: object, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 3:
        raise ValueError(f"{name} must be three-dimensional")
    if not (np.issubdtype(array.dtype, np.number) or array.dtype == np.bool_):
        raise ValueError(f"{name} must be numeric")
    if np.issubdtype(array.dtype, np.complexfloating):
        raise ValueError(f"{name} must be real-valued")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    return array


def _validated_affine(value: object) -> np.ndarray:
    affine = np.asarray(value, dtype=float)
    if affine.shape != (4, 4):
        raise ValueError("affine must have shape (4, 4)")
    if not np.all(np.isfinite(affine)):
        raise ValueError("affine must contain finite values")
    if np.linalg.matrix_rank(affine[:3, :3]) != 3:
        raise ValueError("affine spatial transform must be non-singular")
    return affine


def _ras(points: np.ndarray, affine: np.ndarray) -> np.ndarray:
    return points @ affine[:3, :3].T + affine[:3, 3]


def _three_way_position(value: float, reference: float, low: float, high: float) -> float:
    if value < reference:
        extent = reference - low
    elif value > reference:
        extent = high - reference
    else:
        return 0.0
    if extent <= 0:
        return 0.0
    return (value - reference) / extent


def _laterality(value: float) -> str:
    if value < -1 / 3:
        return "left"
    if value >= 1 / 3:
        return "right"
    return "midline"


def _anteroposterior(value: float) -> str:
    if value < -1 / 3:
        return "posterior"
    if value >= 1 / 3:
        return "anterior"
    return "central"


def _level(value: float, low: float, high: float) -> str:
    extent = high - low
    if extent <= 0:
        raise ValueError("prostate RAS z extent must be positive")
    fraction = (value - low) / extent
    if fraction < 1 / 3:
        return "apex"
    if fraction >= 2 / 3:
        return "base"
    return "mid-gland"


def _zone(
    labels: np.ndarray,
    component_ras: np.ndarray,
    centroid: np.ndarray,
    prostate_labels: np.ndarray,
    prostate_ras: np.ndarray,
) -> str:
    peripheral_count = int(np.count_nonzero(labels == 1))
    central_count = int(np.count_nonzero(labels == 2))
    if peripheral_count == 0 and central_count == 0:
        distances = np.sum((prostate_ras - centroid) ** 2, axis=1)
        nearest = np.isclose(distances, distances.min(), rtol=1e-12, atol=1e-12)
        return "central gland" if np.all(prostate_labels[nearest] == 2) else "peripheral zone"
    if peripheral_count > central_count:
        return "peripheral zone"
    if central_count > peripheral_count:
        return "central gland"

    distances = np.sum((component_ras - centroid) ** 2, axis=1)
    nearest = np.isclose(distances, distances.min(), rtol=1e-12, atol=1e-12)
    nearest_labels = labels[nearest]
    valid_labels = nearest_labels[(nearest_labels == 1) | (nearest_labels == 2)]
    if valid_labels.size and np.all(valid_labels == 2):
        return "central gland"
    return "peripheral zone"


def _size_mm(component_ras: np.ndarray, half_cell_extent: np.ndarray) -> float:
    low = component_ras.min(axis=0) - half_cell_extent
    high = component_ras.max(axis=0) + half_cell_extent
    return float(np.max(high - low))


def describe_lesions(
    lesion: object,
    zonal: object,
    affine: object,
    urethra: object | None = None,
) -> list[LesionDescriptor]:
    """Describe 26-connected lesion components using RAS physical coordinates.

    A zone-overlap tie is resolved by the zone label of the component voxel nearest
    to the RAS centroid; a background label there resolves to peripheral zone.
    """
    lesion_array = _validated_mask(lesion, "lesion")
    zonal_array = _validated_mask(zonal, "zonal")
    if lesion_array.shape != zonal_array.shape:
        raise ValueError("lesion and zonal must have the same shape")
    if not np.all(np.isin(zonal_array, (0, 1, 2))):
        raise ValueError("zonal labels must be 0, 1, or 2")
    urethra_array = None
    if urethra is not None:
        urethra_array = _validated_mask(urethra, "urethra")
        if urethra_array.shape != lesion_array.shape:
            raise ValueError("urethra must have the same shape as lesion")
        if np.any(urethra_array < 0):
            raise ValueError("urethra labels must be nonnegative")
    affine_array = _validated_affine(affine)

    prostate_indices = np.argwhere(zonal_array > 0)
    if prostate_indices.size == 0:
        raise ValueError("empty prostate")
    if np.any(lesion_array < 0):
        raise ValueError("lesion labels must be nonnegative")
    lesion_mask = lesion_array != 0
    if not np.any(lesion_mask):
        return []

    prostate_ras = _ras(prostate_indices, affine_array)
    prostate_labels = zonal_array[tuple(prostate_indices.T)]
    prostate_min = prostate_ras.min(axis=0)
    prostate_max = prostate_ras.max(axis=0)
    prostate_midpoint = (prostate_min + prostate_max) / 2
    labels, component_count = ndimage.label(lesion_mask, structure=np.ones((3, 3, 3)))
    component_slices = ndimage.find_objects(labels)
    half_cell_extent = 0.5 * np.abs(affine_array[:3, :3]).sum(axis=1)
    urethra_ras = None
    if urethra_array is not None:
        urethra_indices = np.argwhere(urethra_array != 0)
        if urethra_indices.size:
            urethra_ras = _ras(urethra_indices, affine_array)

    descriptors: list[tuple[int, LesionDescriptor]] = []
    for component_id in range(1, component_count + 1):
        component_slice = component_slices[component_id - 1]
        if component_slice is None:
            continue
        local_indices = np.argwhere(labels[component_slice] == component_id)
        offset = np.asarray([axis.start for axis in component_slice])
        component_indices = local_indices + offset
        component_ras = _ras(component_indices, affine_array)
        centroid = component_ras.mean(axis=0)

        reference = prostate_midpoint.copy()
        if urethra_ras is not None:
            at_level = urethra_ras[
                (urethra_ras[:, 2] >= component_ras[:, 2].min())
                & (urethra_ras[:, 2] <= component_ras[:, 2].max())
            ]
            if at_level.size:
                reference[:2] = at_level[:, :2].mean(axis=0)

        x_position = _three_way_position(
            centroid[0], reference[0], prostate_min[0], prostate_max[0]
        )
        y_position = _three_way_position(
            centroid[1], reference[1], prostate_min[1], prostate_max[1]
        )
        descriptor = LesionDescriptor(
            laterality=_laterality(x_position),
            anteroposterior=_anteroposterior(y_position),
            level=_level(centroid[2], prostate_min[2], prostate_max[2]),
            zone=_zone(
                zonal_array[tuple(component_indices.T)],
                component_ras,
                centroid,
                prostate_labels,
                prostate_ras,
            ),
            size_mm=_size_mm(component_ras, half_cell_extent),
            voxel_count=int(component_indices.shape[0]),
        )
        descriptors.append((component_id, descriptor))

    descriptors.sort(key=lambda item: (-item[1].voxel_count, item[0]))
    return [descriptor for _, descriptor in descriptors]
