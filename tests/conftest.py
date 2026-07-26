from __future__ import annotations

import csv
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from report_voxtell.data.manifest import Cohort
from report_voxtell.generation import PreparedGeneration, open_generation
from report_voxtell.reports.prepare import prepare_manifest

_FIELDS = [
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
_SHAPE = (20, 20, 16)


def _save(path: Path, values: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(values.astype(np.float32), np.diag((1.5, 1.25, 2.0, 1.0))), path)


def _write_case_images(directory: Path, index: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    grid = np.indices(_SHAPE).sum(axis=0).astype(np.float32)
    for name, multiplier in (("t2", 1), ("adc", 2), ("dwi", 3)):
        _save(directory / f"{name}.nii.gz", grid * multiplier + 1 + index)

    zonal = np.zeros(_SHAPE, dtype=np.uint8)
    zonal[4:16, 4:16, 3:13] = 1
    zonal[8:13, 8:13, 5:11] = 2
    _save(directory / "zonal.nii.gz", zonal)

    offset = index % 3
    lesion = np.zeros(_SHAPE, dtype=np.uint8)
    lesion[5 + offset : 8 + offset, 5:8, 5:8] = 1
    _save(directory / "lesion.nii.gz", lesion)


def build_prepared_generation(
    tmp_path: Path,
    *,
    picai_cases: int = 6,
    biopsy_cases: int = 2,
    ku_cases: int = 2,
) -> PreparedGeneration:
    """Prepare a small synthetic generation covering every cohort."""
    root = tmp_path / "source"
    rows = []
    counts = {
        Cohort.PICAI: picai_cases,
        Cohort.BIOPSY: biopsy_cases,
        Cohort.KU: ku_cases,
    }
    index = 0
    for cohort, count in counts.items():
        for position in range(count):
            case_key = f"{cohort.value}-{position:02d}"
            directory = root / case_key
            _write_case_images(directory, index)
            rows.append(
                {
                    "case_key": case_key,
                    "cohort": cohort.value,
                    "t2w_path": f"{case_key}/t2.nii.gz",
                    "adc_path": f"{case_key}/adc.nii.gz",
                    "dwi_path": f"{case_key}/dwi.nii.gz",
                    "zonal_mask_path": f"{case_key}/zonal.nii.gz",
                    "lesion_mask_path": f"{case_key}/lesion.nii.gz",
                    "additional_lesion_mask_paths": "",
                    "urethra_mask_path": "",
                    "grade_group": "2",
                    "psa": "7.5",
                    "psa_density": "0.1",
                    "prostate_volume": "45",
                    "age": "63",
                }
            )
            index += 1

    manifest = root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    output = tmp_path / "prepared"
    prepare_manifest(manifest, output, seed=17)
    return open_generation(output)


@pytest.fixture
def prepared_generation(tmp_path: Path) -> PreparedGeneration:
    return build_prepared_generation(tmp_path)


@pytest.fixture
def similarity_dir(tmp_path: Path, prepared_generation: PreparedGeneration) -> Path:
    """Stand-in similarity maps so the segmentation stage is testable offline."""
    root = tmp_path / "similarity"
    for entry in prepared_generation:
        case = prepared_generation.load(entry.case_hash)
        case_dir = root / entry.case_hash
        case_dir.mkdir(parents=True)
        np.save(case_dir / "similarity_map.npy", case.coarse_target.astype(np.float32))
    return root
