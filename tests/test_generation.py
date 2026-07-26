from __future__ import annotations

import numpy as np
import pytest

from report_voxtell.generation import GenerationError, PreparedGeneration, zonal_channel


def test_open_generation_indexes_every_cohort(prepared_generation: PreparedGeneration) -> None:
    assert len(prepared_generation) == 10
    assert len(prepared_generation.cohort_hashes("picai")) == 6
    assert len(prepared_generation.cohort_hashes("prostate_mri_us_biopsy")) == 2
    assert len(prepared_generation.cohort_hashes("ku")) == 2
    assert prepared_generation.cohort_hashes("absent") == ()


def test_load_returns_aligned_arrays(prepared_generation: PreparedGeneration) -> None:
    case = prepared_generation.load(prepared_generation.case_hashes[0])

    assert case.mri.shape == (3, 96, 96, 96)
    assert case.zonal.shape == (96, 96, 96)
    assert case.lesion.shape == (96, 96, 96)
    assert case.coarse_target.shape == (96, 96, 96)
    assert case.affine.shape == (4, 4)
    assert set(np.unique(case.lesion)) <= {0.0, 1.0}
    assert case.lesion.any()
    assert case.report_text


def test_reference_lesion_is_not_the_perturbed_target(
    prepared_generation: PreparedGeneration,
) -> None:
    case = prepared_generation.load(prepared_generation.case_hashes[0])

    assert not np.array_equal(case.lesion, case.coarse_target)
    assert case.coarse_target.sum() > 0


def test_unknown_case_hash_is_rejected(prepared_generation: PreparedGeneration) -> None:
    with pytest.raises(GenerationError):
        prepared_generation.load("0" * 64)


def test_zonal_channel_maps_labels_to_fixed_levels() -> None:
    labels = np.array([[[0, 1, 2, 3]]], dtype=np.uint8)

    channel = zonal_channel(labels)

    assert channel.dtype == np.float32
    assert channel.ravel().tolist() == [0.0, 0.5, 1.0, 0.0]
