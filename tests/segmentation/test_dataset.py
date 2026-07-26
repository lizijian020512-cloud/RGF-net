from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from report_voxtell.generation import PreparedGeneration  # noqa: E402
from report_voxtell.segmentation.dataset import (  # noqa: E402
    SIMILARITY_CHANNEL,
    Augmentation,
    SegmentationDataset,
)


def test_dataset_stacks_five_aligned_channels(
    prepared_generation: PreparedGeneration, similarity_dir: Path
) -> None:
    dataset = SegmentationDataset(
        prepared_generation,
        prepared_generation.cohort_hashes("picai"),
        str(similarity_dir),
    )

    image, mask, case_hash = dataset[0]

    assert image.shape == (5, 96, 96, 96)
    assert mask.shape == (96, 96, 96)
    assert image.dtype == torch.float32
    assert case_hash == dataset.case_hashes[0]
    assert mask.max() == 1.0


def test_zonal_channel_uses_the_two_fixed_levels(
    prepared_generation: PreparedGeneration, similarity_dir: Path
) -> None:
    dataset = SegmentationDataset(
        prepared_generation, prepared_generation.case_hashes[:1], str(similarity_dir)
    )

    image, _, _ = dataset[0]

    assert set(np.unique(image[3].numpy())) <= {0.0, 0.5, 1.0}


def test_ablation_zeroes_the_similarity_channel_without_changing_the_shape(
    prepared_generation: PreparedGeneration, similarity_dir: Path
) -> None:
    hashes = prepared_generation.cohort_hashes("picai")[:1]
    with_report = SegmentationDataset(prepared_generation, hashes, str(similarity_dir))[0][0]
    without_report = SegmentationDataset(
        prepared_generation, hashes, str(similarity_dir), use_report=False
    )[0][0]

    assert with_report.shape == without_report.shape
    assert with_report[SIMILARITY_CHANNEL].max() > 0
    assert without_report[SIMILARITY_CHANNEL].abs().max() == 0
    torch.testing.assert_close(with_report[:4], without_report[:4])


def test_report_variant_requires_similarity_maps(
    prepared_generation: PreparedGeneration,
) -> None:
    with pytest.raises(ValueError):
        SegmentationDataset(prepared_generation, prepared_generation.case_hashes[:1], None)


def test_ablation_needs_no_similarity_maps(prepared_generation: PreparedGeneration) -> None:
    dataset = SegmentationDataset(
        prepared_generation, prepared_generation.case_hashes[:1], None, use_report=False
    )

    assert dataset[0][0].shape == (5, 96, 96, 96)


def test_augmentation_leaves_the_cached_arrays_untouched(
    prepared_generation: PreparedGeneration, similarity_dir: Path
) -> None:
    hashes = prepared_generation.case_hashes[:1]
    dataset = SegmentationDataset(
        prepared_generation, hashes, str(similarity_dir), augment=True, cache=True
    )

    first, first_mask, _ = dataset[0]
    second, second_mask, _ = dataset[0]

    assert first.shape == second.shape
    assert float(first_mask.sum()) == pytest.approx(float(second_mask.sum()))


def test_geometric_augmentation_moves_image_and_mask_together() -> None:
    image = np.zeros((5, 6, 6, 6), dtype=np.float32)
    image[:, 0, 0, 0] = 1.0
    mask = np.zeros((6, 6, 6), dtype=np.float32)
    mask[0, 0, 0] = 1.0
    augmentation = Augmentation(brightness=0.0, contrast=0.0, noise_probability=0.0)

    augmented_image, augmented_mask = augmentation(
        image.copy(), mask.copy(), np.random.default_rng(0)
    )

    assert augmented_mask.sum() == 1.0
    position = np.argwhere(augmented_mask > 0)[0]
    assert augmented_image[4][tuple(position)] == pytest.approx(1.0)


def test_intensity_augmentation_spares_the_prior_channels() -> None:
    image = np.full((5, 4, 4, 4), 0.5, dtype=np.float32)
    mask = np.zeros((4, 4, 4), dtype=np.float32)
    augmentation = Augmentation(flip_probability=0.0, rotation_probability=0.0)

    augmented, _ = augmentation(image.copy(), mask, np.random.default_rng(1))

    assert not np.allclose(augmented[:3], 0.5)
    np.testing.assert_array_equal(augmented[3:], image[3:])
