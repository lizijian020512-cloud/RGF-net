from __future__ import annotations

import gc
import weakref

import nibabel as nib
import numpy as np
import pytest

import report_voxtell.preprocessing as preprocessing
import report_voxtell.preprocessing.volume as volume
from report_voxtell.preprocessing.volume import crop_and_pad


def test_crop_and_pad_zero_pads_and_updates_affine_for_negative_start() -> None:
    data = np.ones((20, 20, 20), dtype=np.float32)
    cropped, cropped_affine = crop_and_pad(data, np.eye(4), center=(2, 2, 2), size=(8, 8, 8))

    assert cropped.shape == (8, 8, 8)
    assert cropped.dtype == np.float32
    assert np.all(cropped[:2] == 0)
    np.testing.assert_array_equal(cropped_affine[:3, 3], [-2, -2, -2])


def test_preprocess_arrays_resamples_and_crops_all_required_volumes() -> None:
    shape = (120, 110, 100)
    affine = np.diag((1.2, 1.1, 1.5, 1.0))
    grid = np.indices(shape).sum(axis=0).astype(np.float32) + 1
    images = tuple(nib.Nifti1Image(grid * factor, affine) for factor in (1, 2, 3))
    zonal = np.zeros(shape, dtype=np.uint8)
    zonal[30:90, 25:85, 20:80] = 1
    lesion = np.zeros(shape, dtype=np.uint8)
    lesion[50:55, 45:50, 40:45] = 1

    result = volume.preprocess_arrays(
        images,
        nib.Nifti1Image(zonal, affine),
        nib.Nifti1Image(lesion, affine),
    )

    assert result.mri.shape == (3, 96, 96, 96)
    assert result.zonal.shape == (96, 96, 96)
    assert result.lesion.shape == (96, 96, 96)
    np.testing.assert_allclose(nib.affines.voxel_sizes(result.affine), [1, 1, 1])


def test_preprocessing_package_exports_the_public_api() -> None:
    assert preprocessing.PreprocessedCase is volume.PreprocessedCase
    assert preprocessing.crop_and_pad is crop_and_pad
    assert preprocessing.preprocess_arrays is volume.preprocess_arrays


def test_crop_and_pad_supports_leading_channel_dimensions() -> None:
    data = np.ones((3, 20, 20, 20), dtype=np.int16)

    cropped, _ = crop_and_pad(data, np.eye(4), center=(2, 2, 2), size=(8, 8, 8))

    assert cropped.shape == (3, 8, 8, 8)
    assert cropped.dtype == np.int16
    assert np.all(cropped[:, :2] == 0)


def test_crop_and_pad_rejects_nonpositive_spatial_size() -> None:
    with pytest.raises(ValueError, match="size must be positive"):
        crop_and_pad(np.ones((4, 4, 4)), np.eye(4), center=(2, 2, 2), size=(4, 0, 4))


def test_crop_and_pad_rejects_noninteger_spatial_size() -> None:
    with pytest.raises(ValueError, match="size must contain integers"):
        crop_and_pad(np.ones((4, 4, 4)), np.eye(4), center=(2, 2, 2), size=(4.9, 4, 4))


@pytest.mark.parametrize("size", [(1e30, 4, 4), (np.uint64(2**63), 4, 4)])
def test_crop_and_pad_rejects_sizes_outside_the_intp_range(size: tuple[object, ...]) -> None:
    with pytest.raises(ValueError, match="size must fit np.intp range"):
        crop_and_pad(np.ones((4, 4, 4)), np.eye(4), center=(2, 2, 2), size=size)


def test_crop_and_pad_rejects_centers_outside_the_intp_range() -> None:
    with pytest.raises(ValueError, match="center must fit np.intp range"):
        crop_and_pad(np.ones((4, 4, 4)), np.eye(4), center=(1e30, 2, 2), size=(4, 4, 4))


@pytest.mark.parametrize(
    ("affine", "message"),
    [
        (np.array([[np.nan, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]), "finite"),
        (np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]), "non-singular"),
    ],
)
def test_crop_and_pad_rejects_invalid_spatial_affine(affine: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        crop_and_pad(np.ones((4, 4, 4)), affine, center=(2, 2, 2), size=(4, 4, 4))


def test_crop_and_pad_rejects_an_invalid_center() -> None:
    with pytest.raises(ValueError, match="three finite coordinates"):
        crop_and_pad(np.ones((4, 4, 4)), np.eye(4), center=(2, 2), size=(4, 4, 4))


def test_preprocess_arrays_rejects_an_empty_prostate_roi() -> None:
    affine = np.eye(4)
    image = nib.Nifti1Image(np.ones((10, 10, 10), dtype=np.float32), affine)
    empty_mask = nib.Nifti1Image(np.zeros((10, 10, 10), dtype=np.uint8), affine)

    with pytest.raises(ValueError, match="^empty prostate ROI$"):
        volume.preprocess_arrays((image, image, image), empty_mask, empty_mask)


def test_preprocess_arrays_rejects_a_nonpositive_output_size() -> None:
    affine = np.eye(4)
    image = nib.Nifti1Image(np.ones((10, 10, 10), dtype=np.float32), affine)
    zonal = np.zeros((10, 10, 10), dtype=np.uint8)
    zonal[2:8, 2:8, 2:8] = 1

    with pytest.raises(ValueError, match="size must be positive"):
        volume.preprocess_arrays(
            (image, image, image),
            nib.Nifti1Image(zonal, affine),
            nib.Nifti1Image(zonal, affine),
            output_size=(8, 0, 8),
        )


def test_preprocess_arrays_preserves_unexpected_discrete_zonal_labels() -> None:
    shape = (12, 12, 12)
    affine = np.eye(4)
    image = nib.Nifti1Image(np.ones(shape, dtype=np.float32), affine)
    zonal = np.zeros(shape, dtype=np.uint8)
    zonal[2:10, 2:10, 2:10] = 3
    lesion = nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), affine)

    result = volume.preprocess_arrays(
        (image, image, image),
        nib.Nifti1Image(zonal, affine),
        lesion,
        output_size=(8, 8, 8),
    )

    assert 3 in np.unique(result.zonal)
    assert 2 not in np.unique(result.zonal)


def test_resample_mask_rejects_values_outside_the_int64_range() -> None:
    affine = np.eye(4)
    overflowing_label = np.full((4, 4, 4), 2**63, dtype=np.uint64)
    image = nib.Nifti1Image(overflowing_label, affine, dtype=np.uint64)

    with pytest.raises(ValueError, match="mask values exceed supported integer range"):
        volume._resample_mask(image, image)


def test_resample_mask_uses_zero_for_out_of_bounds_background() -> None:
    source = nib.Nifti1Image(np.full((2, 2, 2), 3, dtype=np.uint8), np.eye(4))
    target = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.uint8), np.eye(4))

    resampled = volume._resample_mask(source, target)

    assert np.all(resampled[:2, :2, :2] == 3)
    assert np.all(resampled[2:, :, :] == 0)
    assert np.all(resampled[:, 2:, :] == 0)
    assert np.all(resampled[:, :, 2:] == 0)


def test_preprocess_arrays_rejects_negative_zonal_source_labels() -> None:
    affine = np.eye(4)
    image = nib.Nifti1Image(np.ones((6, 6, 6), dtype=np.float32), affine)
    zonal = np.zeros((6, 6, 6), dtype=np.int16)
    zonal[1, 1, 1] = -1

    with pytest.raises(ValueError, match="mask values must be nonnegative"):
        volume.preprocess_arrays(
            (image, image, image),
            nib.Nifti1Image(zonal, affine),
            nib.Nifti1Image(np.zeros((6, 6, 6), dtype=np.uint8), affine),
        )


@pytest.mark.parametrize("label", [2**53 + 1, 2**63 - 1])
def test_resample_mask_preserves_large_int64_labels_exactly(label: int) -> None:
    affine = np.eye(4)
    values = np.full((4, 4, 4), label, dtype=np.int64)
    image = nib.Nifti1Image(values, affine, dtype=np.int64)

    resampled = volume._resample_mask(image, image)

    assert resampled.dtype == np.uint64
    assert np.all(resampled == label)


@pytest.mark.parametrize("invalid_label", [0.5, np.nan])
def test_resample_mask_rejects_unsampled_invalid_source_label(invalid_label: float) -> None:
    source_values = np.zeros((6, 6, 6), dtype=np.float32)
    source_values[1, 1, 1] = invalid_label
    source = nib.Nifti1Image(source_values, np.eye(4))
    target = nib.Nifti1Image(np.zeros((3, 3, 3), dtype=np.uint8), np.diag((2, 2, 2, 1)))

    with pytest.raises(ValueError, match="mask values must be finite and integer-like"):
        volume._resample_mask(source, target)


def test_preprocess_arrays_normalises_safely_and_crops_optional_urethra() -> None:
    shape = (12, 12, 12)
    affine = np.eye(4)
    dynamic = np.indices(shape).sum(axis=0).astype(np.float32)
    dynamic[0, 0, 0] = np.nan
    dynamic[0, 0, 1] = np.inf
    images = (
        nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine),
        nib.Nifti1Image(np.full(shape, 5, dtype=np.float32), affine),
        nib.Nifti1Image(dynamic, affine),
    )
    zonal = np.zeros(shape, dtype=np.uint8)
    zonal[3:7, 3:11, 3:11] = 1
    zonal[7:11, 3:11, 3:11] = 2
    lesion = np.zeros(shape, dtype=np.uint8)
    lesion[6, 6, 6] = 1
    urethra = np.zeros(shape, dtype=np.int16)
    urethra[6, 6, 6] = 3

    result = volume.preprocess_arrays(
        images,
        nib.Nifti1Image(zonal, affine),
        nib.Nifti1Image(lesion, affine),
        nib.Nifti1Image(urethra, affine),
        output_size=(8, 8, 8),
    )

    assert result.urethra is not None
    assert result.urethra.shape == (8, 8, 8)
    assert result.urethra[4, 4, 4] == 3
    assert set(np.unique(result.zonal)) <= {0, 1, 2}
    assert result.zonal.dtype == np.uint8
    assert set(np.unique(result.lesion)) <= {0, 1}
    assert result.urethra.dtype == np.uint8
    assert np.isfinite(result.mri).all()
    assert result.mri.min() >= 0
    assert result.mri.max() <= 1


def test_preprocess_arrays_keeps_landmarks_aligned_in_physical_space() -> None:
    t2_affine = np.array([[-2, 0, 0, 18], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    t2 = nib.Nifti1Image(np.indices((10, 10, 10))[0].astype(np.float32) + 1, t2_affine)
    grid = np.indices((19, 10, 10))[0].astype(np.float32) + 1
    adc = nib.Nifti1Image(grid, np.eye(4))
    dwi = nib.Nifti1Image(grid * 2, np.eye(4))
    zonal = np.zeros((19, 10, 10), dtype=np.uint8)
    zonal[8:13, 4:6, 4:6] = 1
    lesion = np.zeros((19, 10, 10), dtype=np.uint8)
    lesion[8, 4, 4] = 1
    lesion_affine = np.array([[-1, 0, 0, 18], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

    result = volume.preprocess_arrays(
        (t2, adc, dwi),
        nib.Nifti1Image(zonal, np.eye(4)),
        nib.Nifti1Image(lesion, lesion_affine),
        output_size=(8, 8, 8),
    )

    expected_affine = np.eye(4)
    expected_affine[:3, 3] = (6, 0, 0)
    np.testing.assert_array_equal(result.affine, expected_affine)
    assert result.lesion[4, 4, 4] == 1
    assert result.mri[1, 4, 4, 4] > result.mri[1, 0, 4, 4]


def test_preprocess_arrays_releases_full_volumes_before_the_next_resample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shape = (12, 12, 12)
    affine = np.eye(4)
    image = nib.Nifti1Image(np.indices(shape).sum(axis=0).astype(np.float32) + 1, affine)
    zonal = np.zeros(shape, dtype=np.uint8)
    zonal[3:9, 3:9, 3:9] = 1
    lesion = np.zeros(shape, dtype=np.uint8)
    urethra = np.zeros(shape, dtype=np.uint8)
    full_volume_refs: list[weakref.ReferenceType[np.ndarray]] = []
    original_crop_and_pad = volume.crop_and_pad
    original_resample_from_to = volume.resample_from_to

    def track_crop_and_pad(
        data: np.ndarray, crop_affine: np.ndarray, center: tuple[float, ...], size: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        if data.ndim == 3 and data.shape == shape:
            full_volume_refs.append(weakref.ref(data))
        return original_crop_and_pad(data, crop_affine, center, size)

    def assert_released_then_resample(
        *args: object, **kwargs: object
    ) -> nib.spatialimages.SpatialImage:
        gc.collect()
        assert all(reference() is None for reference in full_volume_refs)
        return original_resample_from_to(*args, **kwargs)

    monkeypatch.setattr(volume, "crop_and_pad", track_crop_and_pad)
    monkeypatch.setattr(volume, "resample_from_to", assert_released_then_resample)

    result = volume.preprocess_arrays(
        (image, image, image),
        nib.Nifti1Image(zonal, affine),
        nib.Nifti1Image(lesion, affine),
        nib.Nifti1Image(urethra, affine),
        output_size=(8, 8, 8),
    )

    assert result.mri.shape == (3, 8, 8, 8)
    assert len(full_volume_refs) == 6
