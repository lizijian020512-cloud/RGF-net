"""Typed cohort manifest loading and safe case-file validation."""

from __future__ import annotations

import csv
import hashlib
import json
import unicodedata
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from itertools import product
from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np

_MANIFEST_FIELDS = (
    "case_key",
    "cohort",
    "t2w_path",
    "adc_path",
    "dwi_path",
    "zonal_mask_path",
    "lesion_mask_path",
    "additional_lesion_mask_paths",
    "urethra_mask_path",
    "grade_group",
    "psa",
    "psa_density",
    "prostate_volume",
    "age",
)
_REQUIRED_PATH_FIELDS = (
    "t2w_path",
    "adc_path",
    "dwi_path",
    "zonal_mask_path",
    "lesion_mask_path",
)
_MAX_AFFINE_CONDITION = 1e12
_FOV_ROUNDOFF_FACTOR = 128.0


class Cohort(StrEnum):
    """Source cohorts recognized by the study manifest."""

    BIOPSY = "prostate_mri_us_biopsy"
    PICAI = "picai"
    KU = "ku"


class ManifestError(ValueError):
    """Raised when a manifest record or its files are not valid."""


@dataclass(frozen=True)
class CaseRecord:
    """One de-identified case and the files required for validation."""

    case_key: str
    cohort: Cohort
    t2w_path: str
    adc_path: str
    dwi_path: str
    zonal_mask_path: str
    lesion_mask_path: str
    additional_lesion_mask_paths: tuple[str, ...]
    urethra_mask_path: str | None
    grade_group: int
    psa: float | None
    psa_density: float | None
    prostate_volume: float | None
    age: float | None

    @property
    def lesion_mask_paths(self) -> tuple[str, ...]:
        """Return the primary lesion mask followed by any supplementary masks."""
        return (self.lesion_mask_path, *self.additional_lesion_mask_paths)


def case_record_sha256(record: CaseRecord) -> str:
    """Hash the de-identified manifest content that determines one prepared case."""
    if not isinstance(record, CaseRecord):
        raise TypeError("record must be a CaseRecord")
    payload = {
        "case_hash": hashlib.sha256(record.case_key.encode("utf-8")).hexdigest(),
        "cohort": record.cohort.value,
        "t2w_path": record.t2w_path,
        "adc_path": record.adc_path,
        "dwi_path": record.dwi_path,
        "zonal_mask_path": record.zonal_mask_path,
        "lesion_mask_path": record.lesion_mask_path,
        "additional_lesion_mask_paths": list(record.additional_lesion_mask_paths),
        "urethra_mask_path": record.urethra_mask_path,
        "grade_group": record.grade_group,
        "psa": record.psa,
        "psa_density": record.psa_density,
        "prostate_volume": record.prostate_volume,
        "age": record.age,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _row_error(case_key: str, field: str, detail: str) -> ManifestError:
    return ManifestError(f"manifest error: case_key={case_key!r}; field={field!r}; {detail}")


def _value(row: dict[str, str | None], field: str) -> str:
    return (row[field] or "").strip()


def _required_value(row: dict[str, str | None], case_key: str, field: str) -> str:
    value = _value(row, field)
    if not value:
        raise _row_error(case_key, field, "value is empty")
    return value


def _parse_optional_float(row: dict[str, str | None], case_key: str, field: str) -> float | None:
    value = _value(row, field)
    if not value:
        return None
    parsed: float | None = None
    with suppress(ValueError):
        parsed = float(value)
    if parsed is None:
        raise _row_error(case_key, field, "invalid numeric value")
    if not np.isfinite(parsed):
        raise _row_error(case_key, field, "invalid numeric value")
    if field in {"psa", "psa_density"} and parsed < 0:
        raise _row_error(case_key, field, "value is out of range")
    if field in {"prostate_volume", "age"} and parsed <= 0:
        raise _row_error(case_key, field, "value is out of range")
    return parsed


def _parse_grade_group(row: dict[str, str | None], case_key: str) -> int:
    value = _required_value(row, case_key, "grade_group")
    parsed: int | None = None
    with suppress(ValueError):
        parsed = int(value)
    if parsed is None:
        raise _row_error(case_key, "grade_group", "invalid numeric value")
    if not 0 <= parsed <= 5:
        raise _row_error(case_key, "grade_group", "value is out of range")
    return parsed


def load_manifest(path: str | Path) -> list[CaseRecord]:
    """Read a CSV manifest without ever exposing filesystem paths in errors."""
    read_failed = False
    try:
        with Path(path).open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            missing_fields = [field for field in _MANIFEST_FIELDS if field not in fieldnames]
            if missing_fields:
                raise ManifestError(f"manifest error: required column missing: {missing_fields[0]}")
            rows = list(reader)
    except ManifestError:
        raise
    except (OSError, UnicodeError, csv.Error):
        read_failed = True

    # Raise after leaving ``except`` so the original path-bearing exception is not retained.
    if read_failed:
        raise ManifestError("manifest error: unable to read manifest")

    if not rows:
        raise ManifestError("manifest error: manifest is empty")

    records: list[CaseRecord] = []
    seen_case_keys: set[str] = set()
    for row in rows:
        raw_case_key = row["case_key"] or ""
        if any(
            unicodedata.category(character) in {"Cc", "Cf"} for character in raw_case_key
        ) or raw_case_key.lstrip().startswith(("=", "+", "-", "@")):
            raise _row_error("<unsafe>", "case_key", "unsafe for CSV output")
        case_key = _value(row, "case_key")
        if not case_key:
            raise _row_error("<empty>", "case_key", "value is empty")
        if case_key in seen_case_keys:
            raise _row_error(case_key, "case_key", "value is not unique")
        seen_case_keys.add(case_key)

        cohort_value = _required_value(row, case_key, "cohort")
        cohort: Cohort | None = None
        with suppress(ValueError):
            cohort = Cohort(cohort_value)
        if cohort is None:
            raise _row_error(case_key, "cohort", "invalid cohort")

        additional_paths = tuple(
            item.strip()
            for item in _value(row, "additional_lesion_mask_paths").split("|")
            if item.strip()
        )
        records.append(
            CaseRecord(
                case_key=case_key,
                cohort=cohort,
                t2w_path=_required_value(row, case_key, "t2w_path"),
                adc_path=_required_value(row, case_key, "adc_path"),
                dwi_path=_required_value(row, case_key, "dwi_path"),
                zonal_mask_path=_required_value(row, case_key, "zonal_mask_path"),
                lesion_mask_path=_required_value(row, case_key, "lesion_mask_path"),
                additional_lesion_mask_paths=additional_paths,
                urethra_mask_path=_value(row, "urethra_mask_path") or None,
                grade_group=_parse_grade_group(row, case_key),
                psa=_parse_optional_float(row, case_key, "psa"),
                psa_density=_parse_optional_float(row, case_key, "psa_density"),
                prostate_volume=_parse_optional_float(row, case_key, "prostate_volume"),
                age=_parse_optional_float(row, case_key, "age"),
            )
        )
    return records


def _case_file_error(record: CaseRecord, field: str, detail: str) -> ManifestError:
    return ManifestError(
        f"case file error: case_key={record.case_key!r}; field={field!r}; {detail}"
    )


def _load_image(
    record: CaseRecord, field: str, path: str
) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    read_failed = False
    image: nib.spatialimages.SpatialImage | None = None
    data: np.ndarray | None = None
    try:
        loaded = nib.load(path)
        image = cast(nib.spatialimages.SpatialImage, loaded)
        data = np.asanyarray(image.dataobj)
        np.count_nonzero(data)
    except Exception:
        read_failed = True
    # Raise after leaving ``except`` so the original path-bearing exception is not retained.
    if read_failed or image is None or data is None:
        raise _case_file_error(record, field, "file is absent or unreadable")
    return image, data


def _validate_image_metadata(
    record: CaseRecord, field: str, image: nib.spatialimages.SpatialImage
) -> None:
    affine = np.asarray(image.affine)
    zooms = image.header.get_zooms()
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise _case_file_error(record, field, "affine is not finite 4x4")
    linear = affine[:3, :3]
    condition = np.linalg.cond(linear)
    if (
        np.linalg.matrix_rank(linear) != 3
        or not np.isfinite(condition)
        or condition > _MAX_AFFINE_CONDITION
    ):
        raise _case_file_error(
            record,
            field,
            "affine spatial transform must be invertible and well-conditioned",
        )
    if len(image.shape) != 3 or any(size <= 0 for size in image.shape):
        raise _case_file_error(record, field, "image must have three nonempty dimensions")
    if len(zooms) < 3 or not np.isfinite(zooms[:3]).all() or any(zoom <= 0 for zoom in zooms[:3]):
        raise _case_file_error(record, field, "first three zooms must be positive")


def _voxel_edge_parallelepiped(
    image: nib.spatialimages.SpatialImage,
) -> tuple[np.ndarray, np.ndarray]:
    affine = np.asarray(image.affine, dtype=float)
    edge_vectors = affine[:3, :3] * np.asarray(image.shape, dtype=float)[None, :]
    origin = nib.affines.apply_affine(affine, np.full(3, -0.5))
    coefficients = np.asarray(tuple(product((0.0, 1.0), repeat=3)), dtype=float)
    corners = origin + coefficients @ edge_vectors.T
    return corners, edge_vectors


def _unit_separating_axis(first_edge: np.ndarray, second_edge: np.ndarray) -> np.ndarray | None:
    axis = np.cross(first_edge, second_edge)
    norm = float(np.linalg.norm(axis))
    scale = float(np.linalg.norm(first_edge) * np.linalg.norm(second_edge))
    if norm <= _FOV_ROUNDOFF_FACTOR * np.finfo(float).eps * scale:
        return None
    return axis / norm


def _separating_axes(first_edges: np.ndarray, second_edges: np.ndarray) -> tuple[np.ndarray, ...]:
    axes: list[np.ndarray] = []
    for edges in (first_edges, second_edges):
        for first_index, second_index in ((0, 1), (1, 2), (2, 0)):
            axis = _unit_separating_axis(
                edges[:, first_index],
                edges[:, second_index],
            )
            if axis is not None:
                axes.append(axis)
    for first_index in range(3):
        for second_index in range(3):
            axis = _unit_separating_axis(
                first_edges[:, first_index],
                second_edges[:, second_index],
            )
            if axis is not None:
                axes.append(axis)
    return tuple(axes)


def _strictly_overlaps_on_axis(
    first_corners: np.ndarray,
    second_corners: np.ndarray,
    axis: np.ndarray,
) -> bool:
    first_projection = first_corners @ axis
    second_projection = second_corners @ axis
    first_lower, first_upper = float(first_projection.min()), float(first_projection.max())
    second_lower, second_upper = float(second_projection.min()), float(second_projection.max())
    overlap = min(first_upper, second_upper) - max(first_lower, second_lower)
    coordinate_scale = max(
        abs(first_lower),
        abs(first_upper),
        abs(second_lower),
        abs(second_upper),
        first_upper - first_lower,
        second_upper - second_lower,
        1.0,
    )
    tolerance = _FOV_ROUNDOFF_FACTOR * np.finfo(float).eps * coordinate_scale
    return bool(overlap > tolerance)


def _validate_overlapping_fov(
    record: CaseRecord,
    field: str,
    image: nib.spatialimages.SpatialImage,
    reference_geometry: tuple[np.ndarray, np.ndarray],
) -> None:
    reference_corners, reference_edges = reference_geometry
    corners, edges = _voxel_edge_parallelepiped(image)
    axes = _separating_axes(reference_edges, edges)
    if not axes or not all(
        _strictly_overlaps_on_axis(reference_corners, corners, axis) for axis in axes
    ):
        raise _case_file_error(record, field, "physical field of view does not overlap t2w_path")


def _validate_compatible_geometry(
    record: CaseRecord,
    field: str,
    image: nib.spatialimages.SpatialImage,
    reference_shape: tuple[int, ...],
    reference_affine: np.ndarray,
) -> None:
    if image.shape != reference_shape or not np.array_equal(image.affine, reference_affine):
        raise _case_file_error(record, field, "geometry is incompatible with t2w_path")


def _validate_lesion_mask(record: CaseRecord, field: str, data: np.ndarray) -> bool:
    if not np.isfinite(data).all() or (data < 0).any():
        raise _case_file_error(record, field, "labels must be finite and nonnegative")
    return bool(np.any(data != 0))


def validate_case_files(record: CaseRecord) -> None:
    """Validate readable, compatible image files for one case without leaking paths."""
    field_paths: list[tuple[str, str]] = [
        (field, getattr(record, field)) for field in _REQUIRED_PATH_FIELDS
    ]
    field_paths.extend(
        ("additional_lesion_mask_paths", path) for path in record.additional_lesion_mask_paths
    )
    if record.urethra_mask_path is not None:
        field_paths.append(("urethra_mask_path", record.urethra_mask_path))

    reference_shape: tuple[int, ...] | None = None
    reference_affine: np.ndarray | None = None
    reference_geometry: tuple[np.ndarray, np.ndarray] | None = None
    has_lesion = False
    for field, path in field_paths:
        image, data = _load_image(record, field, path)
        _validate_image_metadata(record, field, image)
        if reference_shape is None or reference_affine is None:
            reference_shape = image.shape
            reference_affine = np.asarray(image.affine).copy()
            reference_geometry = _voxel_edge_parallelepiped(image)
        elif field in {"adc_path", "dwi_path"}:
            if reference_geometry is None:
                raise RuntimeError("t2w physical geometry was not initialized")
            _validate_overlapping_fov(record, field, image, reference_geometry)
        elif field not in {"adc_path", "dwi_path"}:
            _validate_compatible_geometry(record, field, image, reference_shape, reference_affine)

        if field in {"t2w_path", "adc_path", "dwi_path"}:
            if not np.isfinite(data).all():
                raise _case_file_error(record, field, "MRI voxels must be finite")
        elif field == "zonal_mask_path":
            if not np.isin(np.unique(data), (0, 1, 2)).all():
                raise _case_file_error(record, field, "labels must be a subset of {0, 1, 2}")
        elif field in {"lesion_mask_path", "additional_lesion_mask_paths"}:
            has_lesion = _validate_lesion_mask(record, field, data) or has_lesion
        elif field == "urethra_mask_path" and (not np.isfinite(data).all() or (data < 0).any()):
            raise _case_file_error(record, field, "labels must be nonnegative")

        del data
        del image

    if not has_lesion:
        raise _case_file_error(record, "lesion_mask_path", "merged lesion masks are empty")
