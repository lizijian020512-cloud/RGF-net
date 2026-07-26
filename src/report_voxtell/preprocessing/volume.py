"""Physical-space preprocessing for prostate MRI volumes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output


@dataclass(frozen=True)
class PreprocessedCase:
    """Volumes aligned in 1 mm physical space and cropped around the prostate."""

    mri: np.ndarray
    zonal: np.ndarray
    lesion: np.ndarray
    affine: np.ndarray
    urethra: np.ndarray | None = None


def _values_fit_intp(values: np.ndarray) -> bool:
    intp_limits = np.iinfo(np.intp)
    if np.issubdtype(values.dtype, np.unsignedinteger):
        return not np.any(values > np.uint64(intp_limits.max))
    if np.issubdtype(values.dtype, np.signedinteger):
        return not (np.any(values < intp_limits.min) or np.any(values > intp_limits.max))

    upper_bound = float(2 ** (np.dtype(np.intp).itemsize * 8 - 1))
    return not (np.any(values < -upper_bound) or np.any(values >= upper_bound))


def crop_and_pad(
    data: np.ndarray,
    affine: np.ndarray,
    center: Sequence[float],
    size: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Crop the final three dimensions around ``center``, zero-padding as needed."""
    array = np.asarray(data)
    if array.ndim < 3:
        raise ValueError("data must have at least three dimensions")

    raw_size = np.asarray(size)
    if raw_size.shape != (3,):
        raise ValueError("size must contain exactly three spatial dimensions")
    if not (
        np.issubdtype(raw_size.dtype, np.integer) or np.issubdtype(raw_size.dtype, np.floating)
    ) or not np.all(np.isfinite(raw_size)):
        raise ValueError("size must contain finite integers")
    if not np.all(raw_size == np.trunc(raw_size)):
        raise ValueError("size must contain integers")
    if not _values_fit_intp(raw_size):
        raise ValueError("size must fit np.intp range")
    size_array = raw_size.astype(np.intp)
    if np.any(size_array <= 0):
        raise ValueError("size must be positive")

    center_array = np.asarray(center, dtype=float)
    if center_array.shape != (3,) or not np.all(np.isfinite(center_array)):
        raise ValueError("center must contain exactly three finite coordinates")
    rounded_center = np.rint(center_array)
    if not _values_fit_intp(rounded_center):
        raise ValueError("center must fit np.intp range")

    affine_array = np.asarray(affine, dtype=float)
    if affine_array.shape != (4, 4):
        raise ValueError("affine must have shape (4, 4)")
    if not np.all(np.isfinite(affine_array)):
        raise ValueError("affine must contain finite values")
    if np.linalg.matrix_rank(affine_array[:3, :3]) != 3:
        raise ValueError("affine spatial transform must be non-singular")

    start = rounded_center.astype(np.intp) - size_array // 2
    stop = start + size_array
    spatial_shape = np.asarray(array.shape[-3:], dtype=int)

    source_start = np.maximum(start, 0)
    source_stop = np.minimum(stop, spatial_shape)
    destination_start = source_start - start
    destination_stop = destination_start + np.maximum(source_stop - source_start, 0)

    result = np.zeros((*array.shape[:-3], *size_array), dtype=array.dtype)
    if np.all(source_stop > source_start):
        leading = (slice(None),) * (array.ndim - 3)
        source_slices = tuple(
            slice(begin, end) for begin, end in zip(source_start, source_stop, strict=False)
        )
        destination_slices = tuple(
            slice(begin, end)
            for begin, end in zip(destination_start, destination_stop, strict=False)
        )
        result[leading + destination_slices] = array[leading + source_slices]

    crop_affine = affine_array @ nib.affines.from_matvec(np.eye(3), start)
    return result, crop_affine


def _require_3d_spatial_image(image: object, name: str) -> nib.spatialimages.SpatialImage:
    if not isinstance(image, nib.spatialimages.SpatialImage):
        raise TypeError(f"{name} must be a nibabel spatial image")
    if image.ndim != 3:
        raise ValueError(f"{name} must be three-dimensional")
    return image


def _normalise_mri(image: nib.spatialimages.SpatialImage) -> np.ndarray:
    values = np.asarray(image.get_fdata(dtype=np.float32), dtype=np.float32)
    foreground = values[np.isfinite(values) & (values != 0)]
    if foreground.size == 0:
        return np.zeros(values.shape, dtype=np.float32)

    low, high = np.percentile(foreground, (1, 99))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.zeros(values.shape, dtype=np.float32)

    scaled = (values - low) / (high - low)
    return np.clip(np.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(
        np.float32
    )


def _smallest_unsigned_dtype(maximum: int) -> np.dtype[np.unsignedinteger]:
    if maximum <= np.iinfo(np.uint8).max:
        return np.dtype(np.uint8)
    if maximum <= np.iinfo(np.uint16).max:
        return np.dtype(np.uint16)
    if maximum <= np.iinfo(np.uint32).max:
        return np.dtype(np.uint32)
    return np.dtype(np.uint64)


def _smallest_label_dtype(labels: np.ndarray) -> np.dtype[np.generic]:
    minimum = int(labels.min())
    maximum = int(labels.max())
    if minimum >= 0:
        return _smallest_unsigned_dtype(maximum)
    if minimum >= np.iinfo(np.int8).min and maximum <= np.iinfo(np.int8).max:
        return np.dtype(np.int8)
    if minimum >= np.iinfo(np.int16).min and maximum <= np.iinfo(np.int16).max:
        return np.dtype(np.int16)
    if minimum >= np.iinfo(np.int32).min and maximum <= np.iinfo(np.int32).max:
        return np.dtype(np.int32)
    return np.dtype(np.int64)


def _mask_label_table(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate all source labels and return source keys with exact int64 values."""
    if not np.issubdtype(values.dtype, np.number) and values.dtype != np.bool_:
        raise ValueError("mask values must be finite and integer-like")

    keys = np.unique(values)
    lower_bound = -(2**63)
    upper_bound = 2**63
    if np.issubdtype(values.dtype, np.unsignedinteger):
        if np.any(keys >= np.uint64(upper_bound)):
            raise ValueError("mask values exceed supported integer range")
        labels = keys.astype(np.int64)
    elif np.issubdtype(values.dtype, np.signedinteger) or values.dtype == np.bool_:
        labels = keys.astype(np.int64)
    else:
        if not np.all(np.isfinite(keys)):
            raise ValueError("mask values must be finite and integer-like")
        rounded = np.rint(keys)
        if not np.allclose(keys, rounded, rtol=0, atol=1e-6):
            raise ValueError("mask values must be finite and integer-like")
        if np.any(rounded < lower_bound) or np.any(rounded >= upper_bound):
            raise ValueError("mask values exceed supported integer range")
        labels = rounded.astype(np.int64)

    if np.any(labels < 0):
        raise ValueError("mask values must be nonnegative")

    zero_key = values.dtype.type(0)
    if keys[0] != zero_key:
        keys = np.insert(keys, 0, zero_key)
        labels = np.insert(labels, 0, 0)
    return keys, labels


def _encode_mask_labels(values: np.ndarray, keys: np.ndarray) -> np.ndarray:
    code_dtype = _smallest_unsigned_dtype(len(keys) - 1)
    codes = np.empty(values.shape, dtype=code_dtype)
    for index in range(values.shape[0]):
        codes[index] = np.searchsorted(keys, values[index]).astype(code_dtype)
    return codes


def _decode_mask_codes(codes: np.ndarray, labels: np.ndarray) -> np.ndarray:
    if not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("resampled mask codes must be integers")
    if np.issubdtype(codes.dtype, np.signedinteger) and np.any(codes < 0):
        raise ValueError("resampled mask codes are out of range")
    if np.any(codes >= len(labels)):
        raise ValueError("resampled mask codes are out of range")

    decoded = np.empty(codes.shape, dtype=_smallest_label_dtype(labels))
    for index in range(codes.shape[0]):
        decoded[index] = labels[codes[index].astype(np.intp, copy=False)]
    return decoded


def _resample_mask(
    image: nib.spatialimages.SpatialImage,
    target: nib.spatialimages.SpatialImage | tuple[tuple[int, ...], np.ndarray],
) -> np.ndarray:
    """Resample masks through compact label codes without floating-point labels."""
    values = np.asanyarray(image.dataobj)
    keys, labels = _mask_label_table(values)
    codes = _encode_mask_labels(values, keys)
    del values
    code_image = nib.Nifti1Image(codes, image.affine)
    del codes
    resampled = resample_from_to(code_image, target, order=0)
    del code_image
    output_codes = np.asanyarray(resampled.dataobj)
    decoded = _decode_mask_codes(output_codes, labels)
    del output_codes, resampled
    return decoded


def preprocess_arrays(
    images: Sequence[nib.spatialimages.SpatialImage],
    zonal_image: nib.spatialimages.SpatialImage,
    lesion_image: nib.spatialimages.SpatialImage,
    urethra_image: nib.spatialimages.SpatialImage | None = None,
    *,
    output_size: Sequence[int] = (96, 96, 96),
) -> PreprocessedCase:
    """Resample MR volumes to 1 mm and crop all arrays around the zonal ROI."""
    mri_images = tuple(images)
    if len(mri_images) != 3:
        raise ValueError("images must contain T2W, ADC, and DWI(HBV) in that order")
    t2w, adc, dwi = (
        _require_3d_spatial_image(image, name)
        for image, name in zip(mri_images, ("T2W", "ADC", "DWI(HBV)"), strict=True)
    )
    zonal_source = _require_3d_spatial_image(zonal_image, "zonal_image")
    lesion_source = _require_3d_spatial_image(lesion_image, "lesion_image")
    urethra_source = (
        None if urethra_image is None else _require_3d_spatial_image(urethra_image, "urethra_image")
    )

    canonical_t2w = nib.as_closest_canonical(t2w)
    target = resample_to_output(canonical_t2w, voxel_sizes=(1, 1, 1), order=1)
    target_shape = tuple(target.shape)
    target_affine = np.array(target.affine, dtype=float, copy=True)
    target_spec = (target_shape, target_affine)
    del canonical_t2w

    zonal_full = _resample_mask(zonal_source, target_spec)
    roi = np.argwhere(zonal_full > 0)
    if roi.size == 0:
        raise ValueError("empty prostate ROI")
    center = roi.mean(axis=0)
    zonal, crop_affine = crop_and_pad(zonal_full, target_affine, center, output_size)
    del zonal_full, roi

    t2w_full = _normalise_mri(target)
    del target
    t2w_crop, _ = crop_and_pad(t2w_full, target_affine, center, output_size)
    del t2w_full
    mri_crops = [t2w_crop]
    for modality in (adc, dwi):
        resampled = resample_from_to(modality, target_spec, order=1)
        modality_full = _normalise_mri(resampled)
        del resampled
        modality_crop, _ = crop_and_pad(modality_full, target_affine, center, output_size)
        del modality_full
        mri_crops.append(modality_crop)
    mri = np.stack(mri_crops)
    del mri_crops

    lesion_full = _resample_mask(lesion_source, target_spec)
    lesion = (crop_and_pad(lesion_full, target_affine, center, output_size)[0] > 0).astype(np.uint8)
    del lesion_full
    urethra = None
    if urethra_source is not None:
        urethra_full = _resample_mask(urethra_source, target_spec)
        if np.any(urethra_full < 0):
            raise ValueError("urethra values must be nonnegative")
        urethra, _ = crop_and_pad(urethra_full, target_affine, center, output_size)
        del urethra_full
    return PreprocessedCase(
        mri=mri,
        zonal=zonal,
        lesion=lesion,
        affine=crop_affine,
        urethra=urethra,
    )
