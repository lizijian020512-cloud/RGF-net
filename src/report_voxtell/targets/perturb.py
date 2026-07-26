"""Reproducible, coarse physical-space perturbations for lesion masks."""

from __future__ import annotations

import math
import numbers
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import SupportsIndex, cast

import numpy as np
from scipy import ndimage

_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
_OPERATIONS = ("dilate", "erode", "boundary")
_BOUNDARY_RETRIES = 3
_MAX_PADDED_VOXELS = 4_000_000
_MAX_GAUSSIAN_SIGMA_VOXELS = 32.0
_MAX_GAUSSIAN_WORK = 50_000_000
_BOUNDARY_WORST_CASE_WORK_FACTOR = 8
_MAX_TOTAL_WORK_BUDGET = 100_000_000


@dataclass(frozen=True)
class PerturbationConfig:
    """Permitted physical radius range for lesion perturbations, in millimetres."""

    min_mm: float = 1.0
    max_mm: float = 3.0

    def __post_init__(self) -> None:
        try:
            minimum = _finite_real_scalar(self.min_mm)
            maximum = _finite_real_scalar(self.max_mm)
        except ValueError as error:
            raise ValueError("perturbation radii must be in the range 1 to 3 mm") from error
        if not (1.0 <= minimum <= maximum <= 3.0):
            raise ValueError("perturbation radii must be in the range 1 to 3 mm")
        object.__setattr__(self, "min_mm", minimum)
        object.__setattr__(self, "max_mm", maximum)


@dataclass(frozen=True)
class ComponentPerturbation:
    """The selected operation, radius, and actual outcome for one component."""

    component_index: int
    operation: str
    radius_mm: float
    fallback: str | None = None
    changed: bool = True


@dataclass(frozen=True)
class PerturbationProvenance:
    """The reproducibility information for a complete lesion perturbation."""

    seed: int
    components: tuple[ComponentPerturbation, ...]


class MultiplicityError(ValueError):
    """Raised when perturbation merges, splits, or loses lesion components."""


def _finite_real_scalar(value: object) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, numbers.Real):
        raise ValueError("value must be a finite real scalar")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError("value must be a finite real scalar")
    return result


_DEFAULT_PERTURBATION_CONFIG = PerturbationConfig()


def _validate_mask(mask: object) -> np.ndarray:
    values = np.asarray(mask)
    if values.ndim != 3:
        raise ValueError("mask must be three-dimensional")
    if values.dtype != np.bool_ and not np.issubdtype(values.dtype, np.number):
        raise ValueError("mask must be boolean or numeric")
    if values.dtype != np.bool_ and not np.all(np.isfinite(values)):
        raise ValueError("mask must contain only finite values")
    return values != 0


def _validate_spacing(spacing: Sequence[float]) -> tuple[float, float, float]:
    if isinstance(spacing, str | bytes) or not isinstance(spacing, Sequence | np.ndarray):
        raise ValueError("spacing must contain exactly three finite positive values")
    try:
        raw_values = tuple(spacing)
    except TypeError as error:
        raise ValueError("spacing must contain exactly three finite positive values") from error
    if len(raw_values) != 3:
        raise ValueError("spacing must contain exactly three finite positive values")
    try:
        values = (
            _finite_real_scalar(raw_values[0]),
            _finite_real_scalar(raw_values[1]),
            _finite_real_scalar(raw_values[2]),
        )
    except ValueError as error:
        raise ValueError("spacing must contain exactly three finite positive values") from error
    if any(value <= 0 for value in values):
        raise ValueError("spacing must contain exactly three finite positive values")
    return values


def _validate_seed(seed: object) -> int:
    if isinstance(seed, bool | np.bool_):
        raise ValueError("seed must be an integer in the uint64 range")
    try:
        integer_seed = operator.index(cast(SupportsIndex, seed))
    except TypeError as error:
        raise ValueError("seed must be an integer in the uint64 range") from error
    if integer_seed < 0 or integer_seed > np.iinfo(np.uint64).max:
        raise ValueError("seed must be an integer in the uint64 range")
    return int(integer_seed)


def _safe_sampling(
    spacing: tuple[float, float, float], radius_mm: float
) -> tuple[float, float, float]:
    """Cap distances beyond the comparison radius to prevent EDT overflow."""
    cap = float(np.nextafter(radius_mm, np.inf))
    return (
        min(spacing[0], cap),
        min(spacing[1], cap),
        min(spacing[2], cap),
    )


def _physical_edt(
    values: np.ndarray,
    *,
    spacing: tuple[float, float, float],
    radius_mm: float,
    invert_after_padding: bool = False,
) -> np.ndarray:
    padded_shape = tuple(size + 2 for size in values.shape)
    if math.prod(padded_shape) > _MAX_PADDED_VOXELS:
        raise ValueError("padded EDT workload exceeds the supported voxel limit")
    padded = np.pad(values, ((1, 1), (1, 1), (1, 1)), constant_values=False)
    distances = ndimage.distance_transform_edt(
        ~padded if invert_after_padding else padded,
        sampling=_safe_sampling(spacing, radius_mm),
    )
    return distances[1:-1, 1:-1, 1:-1]


def _component_count(values: np.ndarray) -> int:
    return int(ndimage.label(values, structure=_CONNECTIVITY)[1])


def _validate_total_work_budget(shape: tuple[int, int, int], component_count: int) -> None:
    padded_voxels = math.prod(size + 2 for size in shape)
    work_budget = padded_voxels * component_count * _BOUNDARY_WORST_CASE_WORK_FACTOR
    if work_budget > _MAX_TOTAL_WORK_BUDGET:
        raise ValueError(
            "lesion perturbation resource work budget exceeded: "
            f"estimated {work_budget}, limit {_MAX_TOTAL_WORK_BUDGET}"
        )


def _reachable_offsets(
    spacing: tuple[float, float, float], radius_mm: float
) -> tuple[tuple[int, int, int], ...]:
    offsets: list[tuple[int, int, int]] = []
    for raw_offset in np.ndindex(3, 3, 3):
        offset = (raw_offset[0] - 1, raw_offset[1] - 1, raw_offset[2] - 1)
        if offset == (0, 0, 0):
            continue
        distances = tuple(
            abs(delta) * voxel_size for delta, voxel_size in zip(offset, spacing, strict=False)
        )
        if any(distance > radius_mm for distance in distances):
            continue
        if math.sqrt(sum(distance * distance for distance in distances)) <= radius_mm:
            offsets.append(offset)
    return tuple(offsets)


def _deterministic_boundary_fallback(
    component: np.ndarray,
    *,
    spacing: tuple[float, float, float],
    radius_mm: float,
    inside_distance: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Make a physical-radius-limited boundary edit, or report a truthful no-op."""
    offsets = _reachable_offsets(spacing, radius_mm)
    for coordinate in np.argwhere(component):
        for offset in offsets:
            candidate_coordinate = coordinate + offset
            if np.any(candidate_coordinate < 0) or np.any(candidate_coordinate >= component.shape):
                continue
            index = tuple(int(value) for value in candidate_coordinate)
            if not component[index]:
                fallback = component.copy()
                fallback[index] = True
                return fallback, "boundary_deterministic"

    for coordinate in np.argwhere(component):
        index = tuple(int(value) for value in coordinate)
        if inside_distance[index] > radius_mm:
            continue
        fallback = component.copy()
        fallback[index] = False
        if fallback.any() and _component_count(fallback) == 1:
            return fallback, "boundary_deterministic"
    return component.copy(), "boundary_noop_no_reachable_voxel"


def _gaussian_workload_is_safe(shape: tuple[int, ...], sigma: tuple[float, float, float]) -> bool:
    if not all(np.isfinite(value) and value <= _MAX_GAUSSIAN_SIGMA_VOXELS for value in sigma):
        return False
    kernel_work = sum(2 * math.ceil(4 * value) + 1 for value in sigma)
    return math.prod(shape) * kernel_work <= _MAX_GAUSSIAN_WORK


def _boundary_perturbation(
    component: np.ndarray,
    *,
    spacing: tuple[float, float, float],
    radius_mm: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str | None]:
    inside_distance = _physical_edt(component, spacing=spacing, radius_mm=radius_mm)
    signed_distance = inside_distance - _physical_edt(
        component,
        spacing=spacing,
        radius_mm=radius_mm,
        invert_after_padding=True,
    )
    band = np.abs(signed_distance) <= radius_mm
    sigma = (2.0 / spacing[0], 2.0 / spacing[1], 2.0 / spacing[2])
    if not _gaussian_workload_is_safe(component.shape, sigma):
        fallback, fallback_name = _deterministic_boundary_fallback(
            component,
            spacing=spacing,
            radius_mm=radius_mm,
            inside_distance=inside_distance,
        )
        if fallback_name == "boundary_noop_no_reachable_voxel":
            return fallback, "boundary_resource_no_reachable_voxel"
        return fallback, "boundary_resource_limit"

    for _ in range(_BOUNDARY_RETRIES):
        noise = np.zeros(component.shape, dtype=float)
        noise[band] = rng.normal(size=int(np.count_nonzero(band)))
        smoothed = ndimage.gaussian_filter(noise, sigma=sigma)
        band_noise = smoothed[band]
        maximum = float(np.max(np.abs(band_noise))) if band_noise.size else 0.0
        if maximum == 0:
            continue
        candidate = component.copy()
        candidate[band] = signed_distance[band] + radius_mm * band_noise / maximum >= 0
        if (
            not np.array_equal(candidate, component)
            and _component_count(candidate) == 1
            and np.any(candidate & component)
        ):
            return candidate, None

    return _deterministic_boundary_fallback(
        component,
        spacing=spacing,
        radius_mm=radius_mm,
        inside_distance=inside_distance,
    )


def _apply_details(
    component: np.ndarray,
    *,
    spacing: tuple[float, float, float],
    operation: str,
    radius_mm: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str | None]:
    """Apply a perturbation and report whether an explicit fallback was required."""
    if operation == "dilate":
        result = (
            _physical_edt(
                component,
                spacing=spacing,
                radius_mm=radius_mm,
                invert_after_padding=True,
            )
            <= radius_mm
        )
        if not np.all(result[component]):
            raise RuntimeError("dilation must contain its input component")
        return result, None
    if operation == "erode":
        result = _physical_edt(component, spacing=spacing, radius_mm=radius_mm) > radius_mm
        if not result.any():
            return component.copy(), "empty_erosion"
        if np.any(result & ~component):
            raise RuntimeError("erosion must be a subset of its input component")
        return result, None
    if operation == "boundary":
        return _boundary_perturbation(component, spacing=spacing, radius_mm=radius_mm, rng=rng)
    raise ValueError(f"unsupported perturbation operation: {operation}")


def _apply(
    component: np.ndarray,
    *,
    spacing: tuple[float, float, float],
    operation: str,
    radius_mm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply one requested perturbation while preserving nonempty components."""
    return _apply_details(
        component,
        spacing=spacing,
        operation=operation,
        radius_mm=radius_mm,
        rng=rng,
    )[0]


def _validate_component_result(
    original: np.ndarray, result: np.ndarray, component_index: int
) -> None:
    count = _component_count(result)
    if count != 1:
        raise MultiplicityError(
            f"component {component_index} split or vanished: observed {count} components"
        )
    if not np.any(original & result):
        raise MultiplicityError(f"component {component_index} no longer overlaps its input")


def perturb_lesions(
    mask: object,
    spacing: Sequence[float],
    *,
    seed: int,
    config: PerturbationConfig = _DEFAULT_PERTURBATION_CONFIG,
) -> tuple[np.ndarray, PerturbationProvenance]:
    """Perturb each 26-connected lesion component in physical millimetres.

    Each accepted result remains one overlapping component. Results from distinct
    input labels must stay separate even under 26-connectivity.
    """
    components_mask = _validate_mask(mask)
    spacing_values = _validate_spacing(spacing)
    seed_value = _validate_seed(seed)
    if not isinstance(config, PerturbationConfig):
        raise TypeError("config must be a PerturbationConfig")

    labeled, expected_count = ndimage.label(components_mask, structure=_CONNECTIVITY)
    if expected_count == 0:
        return np.zeros(components_mask.shape, dtype=bool), PerturbationProvenance(
            seed=seed_value, components=()
        )
    _validate_total_work_budget(components_mask.shape, expected_count)

    rng = np.random.default_rng(seed_value)
    accepted_owner = np.zeros(components_mask.shape, dtype=np.int32)
    provenance: list[ComponentPerturbation] = []
    components_touch = False
    for component_index in range(1, expected_count + 1):
        operation = str(rng.choice(_OPERATIONS))
        radius_mm = float(rng.uniform(config.min_mm, config.max_mm))
        component = labeled == component_index
        result, fallback = _apply_details(
            component,
            spacing=spacing_values,
            operation=operation,
            radius_mm=radius_mm,
            rng=rng,
        )
        try:
            _validate_component_result(component, result, component_index)
        except MultiplicityError:
            result = component.copy()
            fallback = "multiplicity_original"
        if component_index > 1:
            touching_owners = accepted_owner[
                ndimage.binary_dilation(result, structure=_CONNECTIVITY) & (accepted_owner != 0)
            ]
            if touching_owners.size:
                components_touch = True
        accepted_owner[result] = component_index
        provenance.append(
            ComponentPerturbation(
                component_index=component_index,
                operation=operation,
                radius_mm=radius_mm,
                fallback=fallback,
                changed=not np.array_equal(result, component),
            )
        )

    if components_touch:
        output = components_mask.copy()
        provenance = [
            ComponentPerturbation(
                component_index=item.component_index,
                operation=item.operation,
                radius_mm=item.radius_mm,
                fallback="multiplicity_original",
                changed=False,
            )
            for item in provenance
        ]
    else:
        output = accepted_owner != 0
    observed_count = _component_count(output)
    if observed_count != expected_count:
        raise MultiplicityError(
            "lesion component multiplicity changed: "
            f"expected {expected_count}, observed {observed_count}"
        )
    return output, PerturbationProvenance(seed=seed_value, components=tuple(provenance))
