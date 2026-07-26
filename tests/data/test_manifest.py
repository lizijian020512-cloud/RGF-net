from __future__ import annotations

import csv
import gc
import traceback
import weakref
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import report_voxtell.data.manifest as manifest_module
from report_voxtell.data.manifest import (
    CaseRecord,
    Cohort,
    ManifestError,
    load_manifest,
    validate_case_files,
)

FIELDNAMES = [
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
]


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "case_key": "example-biopsy-001",
        "cohort": Cohort.BIOPSY.value,
        "t2w_path": "images/t2w.nii.gz",
        "adc_path": "images/adc.nii.gz",
        "dwi_path": "images/dwi.nii.gz",
        "zonal_mask_path": "masks/zones.nii.gz",
        "lesion_mask_path": "masks/lesion.nii.gz",
        "additional_lesion_mask_paths": "",
        "urethra_mask_path": "",
        "grade_group": "2",
        "psa": "",
        "psa_density": "",
        "prostate_volume": "",
        "age": "",
    }
    row.update(overrides)
    return row


def _write_manifest(
    path: Path, rows: list[dict[str, str]], fieldnames: list[str] = FIELDNAMES
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{field: row.get(field, "") for field in fieldnames} for row in rows])


def _record(case_key: str, cohort: Cohort = Cohort.BIOPSY, **paths: str | None) -> CaseRecord:
    return CaseRecord(
        case_key=case_key,
        cohort=cohort,
        t2w_path=paths.get("t2w_path") or "t2w.nii.gz",
        adc_path=paths.get("adc_path") or "adc.nii.gz",
        dwi_path=paths.get("dwi_path") or "dwi.nii.gz",
        zonal_mask_path=paths.get("zonal_mask_path") or "zones.nii.gz",
        lesion_mask_path=paths.get("lesion_mask_path") or "lesion.nii.gz",
        additional_lesion_mask_paths=tuple(paths.get("additional_lesion_mask_paths", "").split("|"))
        if paths.get("additional_lesion_mask_paths")
        else (),
        urethra_mask_path=paths.get("urethra_mask_path"),
        grade_group=2,
        psa=None,
        psa_density=None,
        prostate_volume=None,
        age=None,
    )


def test_case_record_sha256_binds_deidentified_content_without_raw_case_key() -> None:
    record = replace(_record("secret-case", t2w_path="a.nii.gz"), psa=7.5)
    changed_path = replace(record, t2w_path="b.nii.gz")
    changed_clinical = replace(record, psa=8.0)

    digest = manifest_module.case_record_sha256(record)

    assert len(digest) == 64
    assert digest == digest.lower()
    assert digest != manifest_module.case_record_sha256(changed_path)
    assert digest != manifest_module.case_record_sha256(changed_clinical)
    assert "secret-case" not in digest


def _write_nifti(path: Path, data: np.ndarray, affine: np.ndarray | None = None) -> None:
    image = nib.Nifti1Image(data.astype(np.float32), affine if affine is not None else np.eye(4))
    nib.save(image, path)


def _valid_case_files(tmp_path: Path) -> CaseRecord:
    shape = (4, 4, 4)
    t2w = tmp_path / "t2w.nii.gz"
    adc = tmp_path / "adc.nii.gz"
    dwi = tmp_path / "dwi.nii.gz"
    zones = tmp_path / "zones.nii.gz"
    lesion = tmp_path / "lesion.nii.gz"
    extra = tmp_path / "lesion-extra.nii.gz"
    urethra = tmp_path / "urethra.nii.gz"
    for path in (t2w, adc, dwi):
        _write_nifti(path, np.ones(shape))
    _write_nifti(zones, np.array([[[0, 1, 2, 0]] * 4] * 4))
    _write_nifti(lesion, np.pad(np.ones((1, 1, 1)), ((1, 2), (1, 2), (1, 2))))
    _write_nifti(extra, np.zeros(shape))
    _write_nifti(urethra, np.ones(shape) * 3)
    return _record(
        "synthetic-case",
        t2w_path=str(t2w),
        adc_path=str(adc),
        dwi_path=str(dwi),
        zonal_mask_path=str(zones),
        lesion_mask_path=str(lesion),
        additional_lesion_mask_paths=str(extra),
        urethra_mask_path=str(urethra),
    )


def test_load_manifest_round_trip_with_optional_fields_and_multiple_masks(tmp_path: Path) -> None:
    path = tmp_path / "manifest.csv"
    _write_manifest(
        path,
        [
            _row(
                additional_lesion_mask_paths="masks/lesion-a.nii.gz|masks/lesion-b.nii.gz",
                urethra_mask_path="masks/urethra.nii.gz",
                psa="7.5",
                psa_density="0.12",
                prostate_volume="45.0",
                age="63",
            )
        ],
    )

    record = load_manifest(path)[0]

    assert record.cohort is Cohort.BIOPSY
    assert record.additional_lesion_mask_paths == ("masks/lesion-a.nii.gz", "masks/lesion-b.nii.gz")
    assert record.lesion_mask_paths == (
        "masks/lesion.nii.gz",
        "masks/lesion-a.nii.gz",
        "masks/lesion-b.nii.gz",
    )
    assert record.urethra_mask_path == "masks/urethra.nii.gz"
    assert (record.psa, record.psa_density, record.prostate_volume, record.age) == (
        7.5,
        0.12,
        45.0,
        63.0,
    )


@pytest.mark.parametrize(
    ("rows", "fieldnames", "message"),
    [
        ([_row()], [name for name in FIELDNAMES if name != "age"], "age"),
        ([_row(), _row()], FIELDNAMES, "case_key"),
        ([_row(case_key="")], FIELDNAMES, "case_key"),
        ([_row(cohort="other")], FIELDNAMES, "example-biopsy-001.*cohort"),
        ([_row(psa="not-a-number")], FIELDNAMES, "example-biopsy-001.*psa"),
    ],
)
def test_load_manifest_rejects_invalid_rows(
    tmp_path: Path, rows: list[dict[str, str]], fieldnames: list[str], message: str
) -> None:
    path = tmp_path / "manifest.csv"
    _write_manifest(path, rows, fieldnames)

    with pytest.raises(ManifestError, match=message) as error:
        load_manifest(path)

    assert str(tmp_path) not in str(error.value)


def test_load_manifest_rejects_empty_manifest(tmp_path: Path) -> None:
    path = tmp_path / "manifest.csv"
    _write_manifest(path, [])

    with pytest.raises(ManifestError, match="empty") as error:
        load_manifest(path)

    assert str(tmp_path) not in str(error.value)


def test_load_manifest_hides_path_from_exception_chain(tmp_path: Path) -> None:
    missing = tmp_path / "missing-manifest.csv"

    with pytest.raises(ManifestError) as error:
        load_manifest(missing)

    formatted = "".join(traceback.format_exception(error.value))
    assert str(tmp_path) not in formatted
    assert error.value.__cause__ is None
    assert error.value.__context__ is None


def test_load_manifest_hides_invalid_field_value_from_exception_chain(tmp_path: Path) -> None:
    path = tmp_path / "manifest.csv"
    _write_manifest(path, [_row(psa=str(tmp_path / "not-a-number"))])

    with pytest.raises(ManifestError) as error:
        load_manifest(path)

    formatted = "".join(traceback.format_exception(error.value))
    assert str(tmp_path) not in formatted
    assert error.value.__cause__ is None
    assert error.value.__context__ is None


def test_load_manifest_accepts_clinical_range_boundaries(tmp_path: Path) -> None:
    path = tmp_path / "manifest.csv"
    _write_manifest(
        path,
        [
            _row(
                grade_group="0",
                psa="0",
                psa_density="0",
                prostate_volume="0.1",
                age="0.1",
            ),
            _row(
                case_key="example-biopsy-002",
                grade_group="5",
                psa="1.0",
                psa_density="1.0",
                prostate_volume="1.0",
                age="1.0",
            ),
        ],
    )

    records = load_manifest(path)

    assert [record.grade_group for record in records] == [0, 5]


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"grade_group": "-1"}, "grade_group"),
        ({"grade_group": "6"}, "grade_group"),
        ({"psa": "-0.1"}, "psa"),
        ({"psa_density": "-0.1"}, "psa_density"),
        ({"prostate_volume": "0"}, "prostate_volume"),
        ({"prostate_volume": "-0.1"}, "prostate_volume"),
        ({"age": "0"}, "age"),
        ({"age": "-0.1"}, "age"),
    ],
)
def test_load_manifest_rejects_out_of_range_clinical_values(
    tmp_path: Path, overrides: dict[str, str], field: str
) -> None:
    path = tmp_path / "manifest.csv"
    _write_manifest(path, [_row(**overrides)])

    with pytest.raises(ManifestError, match=rf"example-biopsy-001.*{field}") as error:
        load_manifest(path)

    formatted = "".join(traceback.format_exception(error.value))
    assert str(tmp_path) not in formatted
    assert error.value.__cause__ is None
    assert error.value.__context__ is None


def test_validate_case_files_accepts_compatible_synthetic_niftis(tmp_path: Path) -> None:
    validate_case_files(_valid_case_files(tmp_path))


@pytest.mark.parametrize("field", ["adc_path", "dwi_path"])
def test_validate_case_files_accepts_resampleable_mri_geometry(tmp_path: Path, field: str) -> None:
    record = _valid_case_files(tmp_path)
    _write_nifti(
        Path(getattr(record, field)),
        np.ones((2, 2, 2)),
        np.diag((2.0, 2.0, 2.0, 1.0)),
    )

    validate_case_files(record)


@pytest.mark.parametrize("field", ["adc_path", "dwi_path"])
def test_validate_case_files_accepts_mri_with_small_physical_fov_overlap(
    tmp_path: Path, field: str
) -> None:
    record = _valid_case_files(tmp_path)
    affine = np.diag((2.0, 2.0, 2.0, 1.0))
    affine[:3, 3] = 3.25
    _write_nifti(Path(getattr(record, field)), np.ones((2, 2, 2)), affine)

    validate_case_files(record)


@pytest.mark.parametrize("field", ["adc_path", "dwi_path"])
def test_validate_case_files_accepts_oblique_mri_with_different_grid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str
) -> None:
    record = _valid_case_files(tmp_path)
    original_load = manifest_module.nib.load
    target = getattr(record, field)
    angle = np.deg2rad(30.0)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    affine = np.eye(4)
    affine[:3, :3] = rotation * 2.0
    affine[:3, 3] = np.full(3, 1.5) - affine[:3, :3] @ np.full(3, 0.5)

    def load_with_oblique_affine(path: str) -> nib.spatialimages.SpatialImage:
        image = original_load(path)
        if str(path) == target:
            image = nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.float32), affine)
        return image

    monkeypatch.setattr(manifest_module.nib, "load", load_with_oblique_affine)

    validate_case_files(record)


@pytest.mark.parametrize("field", ["adc_path", "dwi_path"])
def test_validate_case_files_rejects_mri_with_disjoint_physical_fov(
    tmp_path: Path, field: str
) -> None:
    record = _valid_case_files(tmp_path)
    affine = np.eye(4)
    affine[:3, 3] = 10.0
    _write_nifti(Path(getattr(record, field)), np.ones((4, 4, 4)), affine)

    with pytest.raises(ManifestError, match=rf"synthetic-case.*{field}.*field of view"):
        validate_case_files(record)


@pytest.mark.parametrize("field", ["adc_path", "dwi_path"])
def test_validate_case_files_rejects_oblique_fov_with_overlapping_world_aabb(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str
) -> None:
    record = _valid_case_files(tmp_path)
    original_load = manifest_module.nib.load
    target = getattr(record, field)
    angle = np.deg2rad(45.0)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    separating_normal = rotation[:, 0]
    half_extent_t2 = 2.0 * (abs(separating_normal[0]) + abs(separating_normal[1]))
    centre = np.full(3, 1.5) + separating_normal * (half_extent_t2 + 2.0 + 1.0)
    affine = np.eye(4)
    affine[:3, :3] = rotation
    affine[:3, 3] = centre - rotation @ np.full(3, 1.5)
    reference_corners, _ = manifest_module._voxel_edge_parallelepiped(
        original_load(record.t2w_path)
    )
    candidate = original_load(target)
    candidate._affine = affine
    candidate_corners, _ = manifest_module._voxel_edge_parallelepiped(candidate)
    aabb_overlap = np.minimum(
        reference_corners.max(axis=0),
        candidate_corners.max(axis=0),
    ) - np.maximum(
        reference_corners.min(axis=0),
        candidate_corners.min(axis=0),
    )
    assert np.all(aabb_overlap > 0)

    def load_with_separated_oblique_affine(path: str) -> nib.spatialimages.SpatialImage:
        image = original_load(path)
        if str(path) == target:
            image._affine = affine
        return image

    monkeypatch.setattr(manifest_module.nib, "load", load_with_separated_oblique_affine)

    with pytest.raises(ManifestError, match=rf"synthetic-case.*{field}.*field of view"):
        validate_case_files(record)


@pytest.mark.parametrize("field", ["adc_path", "dwi_path"])
def test_validate_case_files_rejects_numerical_noise_at_touching_fov_boundary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str
) -> None:
    record = _valid_case_files(tmp_path)
    original_load = manifest_module.nib.load
    target = getattr(record, field)
    affine = np.eye(4)
    affine[:3, 3] = 4.0 - 1e-14

    def load_with_near_touching_affine(path: str) -> nib.spatialimages.SpatialImage:
        image = original_load(path)
        if str(path) == target:
            image._affine = affine
        return image

    monkeypatch.setattr(manifest_module.nib, "load", load_with_near_touching_affine)

    with pytest.raises(ManifestError, match=rf"synthetic-case.*{field}.*field of view"):
        validate_case_files(record)


@pytest.mark.parametrize("field", ["t2w_path", "adc_path", "dwi_path"])
def test_validate_case_files_rejects_nonfinite_mri_voxels(tmp_path: Path, field: str) -> None:
    record = _valid_case_files(tmp_path)
    data = np.ones((4, 4, 4))
    data[0, 0, 0] = np.nan
    _write_nifti(Path(getattr(record, field)), data)

    with pytest.raises(ManifestError, match=rf"synthetic-case.*{field}.*finite"):
        validate_case_files(record)


@pytest.mark.parametrize("field", ["t2w_path", "adc_path", "dwi_path"])
def test_validate_case_files_rejects_singular_mri_affine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str
) -> None:
    record = _valid_case_files(tmp_path)
    original_load = manifest_module.nib.load
    target = getattr(record, field)

    def load_with_singular_affine(path: str) -> nib.spatialimages.SpatialImage:
        image = original_load(path)
        if str(path) == target:
            image._affine = np.diag((1.0, 1.0, 0.0, 1.0))
        return image

    monkeypatch.setattr(manifest_module.nib, "load", load_with_singular_affine)

    with pytest.raises(ManifestError, match=rf"synthetic-case.*{field}.*invertible"):
        validate_case_files(record)


@pytest.mark.parametrize("field", ["t2w_path", "adc_path", "dwi_path"])
def test_validate_case_files_rejects_extremely_ill_conditioned_mri_affine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str
) -> None:
    record = _valid_case_files(tmp_path)
    original_load = manifest_module.nib.load
    target = getattr(record, field)

    def load_with_ill_conditioned_affine(path: str) -> nib.spatialimages.SpatialImage:
        image = original_load(path)
        if str(path) == target:
            image._affine = np.diag((1.0, 1.0, 1e-13, 1.0))
        return image

    monkeypatch.setattr(manifest_module.nib, "load", load_with_ill_conditioned_affine)

    with pytest.raises(ManifestError, match=rf"synthetic-case.*{field}.*well-conditioned"):
        validate_case_files(record)


@pytest.mark.parametrize(
    "field",
    [
        "zonal_mask_path",
        "lesion_mask_path",
        "additional_lesion_mask_paths",
        "urethra_mask_path",
    ],
)
def test_validate_case_files_rejects_any_mask_affine_difference(tmp_path: Path, field: str) -> None:
    record = _valid_case_files(tmp_path)
    path = (
        Path(record.additional_lesion_mask_paths[0])
        if field == "additional_lesion_mask_paths"
        else Path(getattr(record, field))
    )
    affine = np.eye(4)
    affine[0, 3] = 5e-6
    values = np.ones((4, 4, 4), dtype=np.float32)
    _write_nifti(path, values, affine)

    with pytest.raises(ManifestError, match=rf"synthetic-case.*{field}.*geometry"):
        validate_case_files(record)


def test_validate_case_files_rejects_invalid_zonal_labels(tmp_path: Path) -> None:
    record = _valid_case_files(tmp_path)
    _write_nifti(Path(record.zonal_mask_path), np.ones((4, 4, 4)) * 3)

    with pytest.raises(ManifestError, match=r"synthetic-case.*zonal_mask_path"):
        validate_case_files(record)


def test_validate_case_files_rejects_empty_merged_lesions(tmp_path: Path) -> None:
    record = _valid_case_files(tmp_path)
    _write_nifti(Path(record.lesion_mask_path), np.zeros((4, 4, 4)))

    with pytest.raises(ManifestError, match=r"synthetic-case.*lesion_mask_path"):
        validate_case_files(record)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("lesion_mask_path", np.nan),
        ("lesion_mask_path", np.inf),
        ("lesion_mask_path", -1.0),
        ("additional_lesion_mask_paths", np.nan),
        ("additional_lesion_mask_paths", np.inf),
        ("additional_lesion_mask_paths", -1.0),
    ],
)
def test_validate_case_files_rejects_nonfinite_or_negative_lesion_labels(
    tmp_path: Path, field: str, value: float
) -> None:
    record = _valid_case_files(tmp_path)
    path = (
        Path(record.lesion_mask_path)
        if field == "lesion_mask_path"
        else Path(record.additional_lesion_mask_paths[0])
    )
    data = np.zeros((4, 4, 4))
    data[0, 0, 0] = value
    _write_nifti(path, data)

    with pytest.raises(ManifestError, match=rf"synthetic-case.*{field}") as error:
        validate_case_files(record)

    formatted = "".join(traceback.format_exception(error.value))
    assert str(tmp_path) not in formatted
    assert error.value.__cause__ is None
    assert error.value.__context__ is None


def test_validate_case_files_accepts_nonempty_later_lesion_mask(tmp_path: Path) -> None:
    record = _valid_case_files(tmp_path)
    _write_nifti(Path(record.lesion_mask_path), np.zeros((4, 4, 4)))
    later_lesion = np.zeros((4, 4, 4))
    later_lesion[0, 0, 0] = 1
    _write_nifti(Path(record.additional_lesion_mask_paths[0]), later_lesion)

    validate_case_files(record)


def test_validate_case_files_releases_voxels_before_loading_next_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Header:
        def get_zooms(self) -> tuple[float, float, float]:
            return (1.0, 1.0, 1.0)

    class Image:
        def __init__(self, data: np.ndarray) -> None:
            self.dataobj = data
            self.shape = data.shape
            self.affine = np.eye(4)
            self.header = Header()

    references: list[weakref.ReferenceType[np.ndarray]] = []
    released_before_next_load: list[bool] = []

    def fake_load(path: str) -> Image:
        if references:
            gc.collect()
            released_before_next_load.append(references[-1]() is None)
        data = np.ones((4, 4, 4))
        if path == "zones":
            data.fill(0)
        references.append(weakref.ref(data))
        return Image(data)

    monkeypatch.setattr(manifest_module.nib, "load", fake_load)
    record = _record(
        "streaming-case",
        t2w_path="t2w",
        adc_path="adc",
        dwi_path="dwi",
        zonal_mask_path="zones",
        lesion_mask_path="lesion",
    )

    validate_case_files(record)

    assert released_before_next_load and all(released_before_next_load)


def test_validate_case_files_hides_absolute_path_for_unreadable_file(tmp_path: Path) -> None:
    record = _valid_case_files(tmp_path)
    missing = tmp_path / "missing.nii.gz"
    record = _record(
        record.case_key,
        t2w_path=str(missing),
        adc_path=record.adc_path,
        dwi_path=record.dwi_path,
        zonal_mask_path=record.zonal_mask_path,
        lesion_mask_path=record.lesion_mask_path,
        additional_lesion_mask_paths="|".join(record.additional_lesion_mask_paths),
        urethra_mask_path=record.urethra_mask_path,
    )

    with pytest.raises(ManifestError, match=r"synthetic-case.*t2w_path") as error:
        validate_case_files(record)

    formatted = "".join(traceback.format_exception(error.value))
    assert str(tmp_path) not in formatted
    assert error.value.__cause__ is None
    assert error.value.__context__ is None
