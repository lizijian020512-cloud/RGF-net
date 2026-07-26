from __future__ import annotations

import numpy as np
import pytest

import report_voxtell.reports as reports
import report_voxtell.reports.lesions as lesions
from report_voxtell.reports.lesions import LesionDescriptor, describe_lesions


def _arrays(shape: tuple[int, int, int] = (30, 30, 30)) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros(shape, dtype=np.uint8), np.ones(shape, dtype=np.uint8)


def test_describes_planned_left_anterior_base_peripheral_lesion() -> None:
    lesion, zonal = _arrays()
    lesion[2:5, 22:25, 22:25] = 1

    [descriptor] = describe_lesions(lesion, zonal, np.eye(4))

    assert descriptor == LesionDescriptor("left", "anterior", "base", "peripheral zone", 3.0, 27)


def test_orders_26_connected_components_by_descending_voxel_count() -> None:
    lesion, zonal = _arrays()
    lesion[1:3, 1:3, 1:3] = 1
    lesion[10:15, 10:15, 10:15] = 1

    descriptors = describe_lesions(lesion, zonal, np.eye(4))

    assert [item.voxel_count for item in descriptors] == [125, 8]


def test_uses_ras_coordinates_not_flipped_voxel_axes_for_laterality_and_level() -> None:
    lesion, zonal = _arrays()
    lesion[2:5, 22:25, 2:5] = 1
    affine = np.array([[-1, 0, 0, 29], [0, 1, 0, 0], [0, 0, -1, 29], [0, 0, 0, 1]], dtype=float)

    [descriptor] = describe_lesions(lesion, zonal, affine)

    assert descriptor.laterality == "right"
    assert descriptor.level == "base"


def test_uses_urethra_at_component_level_as_xy_reference() -> None:
    lesion, zonal = _arrays()
    lesion[13:16, 13:16, 13:16] = 1
    urethra = np.zeros_like(zonal)
    urethra[5, 5, 14] = 1

    [descriptor] = describe_lesions(lesion, zonal, np.eye(4), urethra)

    assert (descriptor.laterality, descriptor.anteroposterior) == ("right", "anterior")


def test_falls_back_to_prostate_midpoint_when_urethra_has_no_matching_level() -> None:
    lesion, zonal = _arrays()
    lesion[13:16, 13:16, 13:16] = 1
    urethra = np.zeros_like(zonal)
    urethra[5, 5, 2] = 1

    [descriptor] = describe_lesions(lesion, zonal, np.eye(4), urethra)

    assert (descriptor.laterality, descriptor.anteroposterior) == ("midline", "central")


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        ((14, 2, 14), ("midline", "posterior", "mid-gland")),
        ((14, 27, 2), ("midline", "anterior", "apex")),
        ((14, 14, 27), ("midline", "central", "base")),
    ],
)
def test_classifies_midline_central_and_three_ras_z_levels(
    index: tuple[int, int, int], expected: tuple[str, str, str]
) -> None:
    lesion, zonal = _arrays()
    lesion[index] = 1

    [descriptor] = describe_lesions(lesion, zonal, np.eye(4))

    assert (descriptor.laterality, descriptor.anteroposterior, descriptor.level) == expected


def test_assigns_zone_by_majority_overlap() -> None:
    lesion, zonal = _arrays((8, 8, 8))
    lesion[2:4, 2:4, 2:4] = 1
    zonal[2:4, 2:3, 2:3] = 2

    [descriptor] = describe_lesions(lesion, zonal, np.eye(4))

    assert descriptor.zone == "peripheral zone"


def test_breaks_mixed_zone_overlap_tie_to_peripheral() -> None:
    lesion, zonal = _arrays((8, 8, 8))
    lesion[3, 3, 3] = 1
    lesion[4, 3, 3] = 1
    zonal[3, 3, 3] = 2
    zonal[4, 3, 3] = 1

    [descriptor] = describe_lesions(lesion, zonal, np.eye(4))

    assert descriptor.zone == "peripheral zone"


def test_breaks_equally_near_mixed_zone_ties_independently_of_voxel_axis_direction() -> None:
    lesion, zonal = _arrays((8, 8, 8))
    lesion[2, 3, 3] = 1
    lesion[3, 3, 3] = 1
    zonal[2, 3, 3] = 2
    zonal[3, 3, 3] = 1
    flipped_lesion = lesion[::-1].copy()
    flipped_zonal = zonal[::-1].copy()
    flipped_affine = np.diag((-1.0, 1.0, 1.0, 1.0))
    flipped_affine[0, 3] = 7

    original = describe_lesions(lesion, zonal, np.eye(4))
    flipped = describe_lesions(flipped_lesion, flipped_zonal, flipped_affine)

    assert [item.zone for item in original] == ["peripheral zone"]
    assert [item.zone for item in flipped] == ["peripheral zone"]


def test_breaks_zone_tie_to_peripheral_when_centroid_nearest_label_is_background() -> None:
    lesion, zonal = _arrays((9, 9, 9))
    lesion[3, 3, 3] = 1
    lesion[4, 3, 3] = 1
    lesion[5, 3, 3] = 1
    zonal[3, 3, 3] = 2
    zonal[5, 3, 3] = 1

    [descriptor] = describe_lesions(lesion, zonal, np.eye(4))

    assert descriptor.zone == "peripheral zone"


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        ((4, 4, 4), ("right", "anterior", "base")),
        ((2, 2, 2), ("midline", "central", "mid-gland")),
    ],
)
def test_uses_half_open_thirds_boundaries(
    index: tuple[int, int, int], expected: tuple[str, str, str]
) -> None:
    lesion, zonal = _arrays((7, 7, 7))
    lesion[index] = 1

    [descriptor] = describe_lesions(lesion, zonal, np.eye(4))

    assert (descriptor.laterality, descriptor.anteroposterior, descriptor.level) == expected


def test_assigns_component_without_zone_overlap_to_nearest_valid_zone() -> None:
    lesion, zonal = _arrays((8, 8, 8))
    lesion[1, 1, 1] = 1
    zonal[1, 1, 1] = 0

    [descriptor] = describe_lesions(lesion, zonal, np.eye(4))

    assert descriptor.zone == "peripheral zone"


@pytest.mark.parametrize(
    ("lesion_index", "affine", "expected_size"),
    [
        ((2, 2, 2), np.eye(4), 1.0),
        ((slice(2, 5), 2, 2), np.eye(4), 3.0),
        ((2, 2, 2), np.diag((2.0, 3.0, 4.0, 1.0)), 4.0),
        (
            (slice(2, 5), 2, 2),
            np.array([[0, -2, 0, 0], [2, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float),
            6.0,
        ),
    ],
)
def test_measures_maximum_ras_bounding_box_extent_including_voxel_boundaries(
    lesion_index: tuple[object, object, object], affine: np.ndarray, expected_size: float
) -> None:
    lesion, zonal = _arrays((8, 8, 8))
    lesion[lesion_index] = 1

    [descriptor] = describe_lesions(lesion, zonal, affine)

    assert descriptor.size_mm == expected_size


def test_measures_only_occupied_cells_for_a_rotated_l_shaped_component() -> None:
    lesion, zonal = _arrays((8, 8, 8))
    lesion[2, 2, 2] = 1
    lesion[3, 2, 2] = 1
    lesion[2, 3, 2] = 1
    angle = np.deg2rad(60)
    affine = np.array(
        [
            [2 * np.cos(angle), -np.sin(angle), 0, 0],
            [2 * np.sin(angle), np.cos(angle), 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
    )

    [descriptor] = describe_lesions(lesion, zonal, affine)

    assert descriptor.size_mm == pytest.approx(3.964101615137755)


def test_returns_empty_list_for_empty_lesion() -> None:
    lesion, zonal = _arrays()

    assert describe_lesions(lesion, zonal, np.eye(4)) == []


def test_uses_local_components_and_transforms_urethra_once(monkeypatch: pytest.MonkeyPatch) -> None:
    shape = (20, 20, 20)
    lesion, zonal = _arrays(shape)
    lesion[2, 2, 10] = 1
    lesion[8, 8, 10] = 1
    lesion[14, 14, 10] = 1
    urethra = np.zeros(shape, dtype=np.uint8)
    urethra[3, 3, 10] = 1
    urethra[9, 9, 10] = 1
    urethra[15, 15, 10] = 1
    original_argwhere = np.argwhere
    original_ras = lesions._ras
    full_volume_argwhere_calls: list[tuple[int, ...]] = []
    transformed_shapes: list[tuple[int, ...]] = []

    def tracked_argwhere(values: np.ndarray) -> np.ndarray:
        if values.shape == shape:
            full_volume_argwhere_calls.append(values.shape)
        return original_argwhere(values)

    def tracked_ras(points: np.ndarray, affine: np.ndarray) -> np.ndarray:
        transformed_shapes.append(points.shape)
        return original_ras(points, affine)

    monkeypatch.setattr(lesions.np, "argwhere", tracked_argwhere)
    monkeypatch.setattr(lesions, "_ras", tracked_ras)

    descriptors = describe_lesions(lesion, zonal, np.eye(4), urethra)

    assert len(descriptors) == 3
    assert len(full_volume_argwhere_calls) <= 2
    assert transformed_shapes.count((3, 3)) == 1


@pytest.mark.parametrize(
    ("lesion", "message"),
    [
        (np.full((3, 3, 3), -1, dtype=np.int8), "nonnegative"),
        (np.full((3, 3, 3), 1 + 1j), "real-valued"),
    ],
)
def test_rejects_negative_or_complex_lesion_masks(lesion: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        describe_lesions(lesion, np.ones((3, 3, 3)), np.eye(4))


@pytest.mark.parametrize(
    ("lesion", "zonal", "urethra", "affine", "message"),
    [
        (np.zeros((3, 3, 3)), np.ones((3, 3, 2)), None, np.eye(4), "same shape"),
        (np.zeros((3, 3, 3)), np.ones((3, 3, 3)), np.ones((3, 3, 2)), np.eye(4), "same shape"),
        (np.zeros((3, 3, 3, 1)), np.ones((3, 3, 3)), None, np.eye(4), "three-dimensional"),
        (np.zeros((3, 3, 3)), np.ones((3, 3, 3)), None, np.eye(3), "shape"),
        (np.zeros((3, 3, 3)), np.ones((3, 3, 3)), None, np.diag((1, 1, 0, 1)), "non-singular"),
        (np.zeros((3, 3, 3)), np.ones((3, 3, 3)), None, np.full((4, 4), np.nan), "finite"),
        (np.full((3, 3, 3), np.nan), np.ones((3, 3, 3)), None, np.eye(4), "finite"),
        (np.zeros((3, 3, 3)), np.full((3, 3, 3), np.nan), None, np.eye(4), "finite"),
        (np.zeros((3, 3, 3)), np.ones((3, 3, 3)), np.full((3, 3, 3), np.inf), np.eye(4), "finite"),
        (np.zeros((3, 3, 3)), np.full((3, 3, 3), 3), None, np.eye(4), "0, 1, or 2"),
        (np.zeros((3, 3, 3)), np.ones((3, 3, 3)), -np.ones((3, 3, 3)), np.eye(4), "nonnegative"),
        (np.zeros((3, 3, 3)), np.zeros((3, 3, 3)), None, np.eye(4), "empty prostate"),
    ],
)
def test_rejects_invalid_inputs(
    lesion: np.ndarray,
    zonal: np.ndarray,
    urethra: np.ndarray | None,
    affine: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        describe_lesions(lesion, zonal, affine, urethra)


def test_reports_package_exports_public_api() -> None:
    assert reports.LesionDescriptor is LesionDescriptor
    assert reports.describe_lesions is describe_lesions
