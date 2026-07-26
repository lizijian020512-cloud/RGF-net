"""Five-channel segmentation dataset (manuscript §3.5).

Channels are ``[T2W, ADC, DWI, zonal, similarity]`` on the shared 1 mm, 96³
crop. Geometric augmentation moves every channel and the reference mask
together; intensity augmentation touches only the three scalar MR sequences, so
the priors are never brightened or noised out of alignment.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from report_voxtell.constants import MRI_CHANNELS
from report_voxtell.generation import PreparedGeneration, zonal_channel
from report_voxtell.localization.export import load_similarity_map

SIMILARITY_CHANNEL = 4


class Augmentation:
    """Random flips, axis-aligned rotations, intensity jitter, and Gaussian noise."""

    def __init__(
        self,
        *,
        flip_probability: float = 0.5,
        rotation_probability: float = 0.3,
        brightness: float = 0.15,
        contrast: float = 0.15,
        noise_probability: float = 0.5,
        noise_sigma: float = 0.05,
    ) -> None:
        self.flip_probability = flip_probability
        self.rotation_probability = rotation_probability
        self.brightness = brightness
        self.contrast = contrast
        self.noise_probability = noise_probability
        self.noise_sigma = noise_sigma

    def __call__(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        for axis in (1, 2, 3):
            if rng.random() < self.flip_probability:
                image = np.flip(image, axis=axis)
                mask = np.flip(mask, axis=axis - 1)
        for axes in ((1, 2), (1, 3), (2, 3)):
            if rng.random() < self.rotation_probability:
                turns = int(rng.integers(1, 4))
                image = np.rot90(image, k=turns, axes=axes)
                mask = np.rot90(mask, k=turns, axes=(axes[0] - 1, axes[1] - 1))
        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)

        sequences = image[:MRI_CHANNELS]
        gain = 1.0 + rng.uniform(-self.contrast, self.contrast)
        offset = rng.uniform(-self.brightness, self.brightness)
        sequences = np.clip(gain * sequences + offset, 0.0, 1.0)
        if rng.random() < self.noise_probability:
            sigma = rng.uniform(0.0, self.noise_sigma)
            noise = rng.normal(0.0, sigma, sequences.shape).astype(np.float32)
            sequences = np.clip(sequences + noise, 0.0, 1.0)
        image[:MRI_CHANNELS] = sequences.astype(np.float32)
        return image, mask


class SegmentationDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """Prepared cases stacked into the five-channel RGF-Net input.

    Args:
        generation: The resolved preparation generation.
        case_hashes: Cases to serve, in a fixed order.
        similarity_dir: Directory of exported similarity maps.
        use_report: When false, the similarity channel is zeroed for ablation.
        augment: Whether to apply training-time augmentation.
        cache: Whether to hold the prepared arrays in RAM.
    """

    def __init__(
        self,
        generation: PreparedGeneration,
        case_hashes: tuple[str, ...],
        similarity_dir: str | None,
        *,
        use_report: bool = True,
        augment: bool = False,
        cache: bool = True,
        seed: int = 42,
        augmentation: Augmentation | None = None,
    ) -> None:
        if use_report and similarity_dir is None:
            raise ValueError("similarity_dir is required when use_report is true")
        self.generation = generation
        self.case_hashes = case_hashes
        self.similarity_dir = similarity_dir
        self.use_report = use_report
        self.augment = augment
        self.seed = seed
        self.augmentation = augmentation or Augmentation()
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = {} if cache else None

    def __len__(self) -> int:
        return len(self.case_hashes)

    def _build(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        case = self.generation.load(self.case_hashes[index])
        if self.use_report and self.similarity_dir is not None:
            similarity = load_similarity_map(self.similarity_dir, case.case_hash)
        else:
            similarity = np.zeros(case.lesion.shape, dtype=np.float32)
        image = np.concatenate(
            [case.mri, zonal_channel(case.zonal)[None], similarity[None]], axis=0
        ).astype(np.float32)
        return image, case.lesion.astype(np.float32)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        if self._cache is not None:
            if index not in self._cache:
                self._cache[index] = self._build(index)
            image, mask = (array.copy() for array in self._cache[index])
        else:
            image, mask = self._build(index)

        if self.augment:
            rng = np.random.default_rng((self.seed, index, int(torch.randint(0, 2**31, ()))))
            image, mask = self.augmentation(image, mask, rng)
        return torch.from_numpy(image), torch.from_numpy(mask), self.case_hashes[index]
