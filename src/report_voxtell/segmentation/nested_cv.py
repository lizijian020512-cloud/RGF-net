"""Nested five-fold cross-validation and ensembling (manuscript §3.5).

Each of the five outer folds holds out one fifth of the cohort as its test set.
The remaining pool is split into five inner folds used only for checkpoint
selection. The five inner checkpoints of an outer fold are ensembled by
averaging voxel probabilities, then thresholded at 0.5.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from report_voxtell.generation import PreparedGeneration
from report_voxtell.segmentation.network import RGFNet
from report_voxtell.segmentation.training import SegmentationConfig, build_dataloader

N_FOLDS = 5
ENSEMBLE_THRESHOLD = 0.5


@dataclass(frozen=True)
class Fold:
    """One train/held-out split, given as ordered case hashes."""

    train: tuple[str, ...]
    held_out: tuple[str, ...]


def make_folds(
    case_hashes: tuple[str, ...], *, n_folds: int = N_FOLDS, seed: int = 42
) -> list[Fold]:
    """Partition cases into *n_folds* disjoint held-out sets."""
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    if len(case_hashes) < n_folds:
        raise ValueError("fewer cases than folds")
    ordered = sorted(case_hashes)
    permutation = np.random.default_rng(seed).permutation(len(ordered))
    chunks = np.array_split(permutation, n_folds)

    folds = []
    for chunk in chunks:
        held_out = {ordered[index] for index in chunk}
        folds.append(
            Fold(
                train=tuple(name for name in ordered if name not in held_out),
                held_out=tuple(name for name in ordered if name in held_out),
            )
        )
    return folds


def nested_folds(
    case_hashes: tuple[str, ...], *, n_folds: int = N_FOLDS, seed: int = 42
) -> list[tuple[Fold, list[Fold]]]:
    """Build the outer folds and, for each, the inner folds over its train pool."""
    outer_folds = make_folds(case_hashes, n_folds=n_folds, seed=seed)
    return [(outer, make_folds(outer.train, n_folds=n_folds, seed=seed)) for outer in outer_folds]


def fold_seed(base_seed: int, outer_fold: int, inner_fold: int) -> int:
    """Derive a distinct seed per inner model so the ensemble members differ."""
    return base_seed + outer_fold * 10 + inner_fold


@torch.inference_mode()
def ensemble_predict(
    models: list[RGFNet],
    generation: PreparedGeneration,
    case_hashes: tuple[str, ...],
    config: SegmentationConfig,
    device: torch.device,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Average voxel probabilities over *models* and return them with references."""
    if not models:
        raise ValueError("at least one model is required")
    loader = build_dataloader(generation, case_hashes, config, train=False)
    amp_dtype = getattr(torch, config.amp_dtype)
    amp_enabled = config.amp and device.type == "cuda"

    totals: dict[str, np.ndarray] = {}
    references: dict[str, np.ndarray] = {}
    for model in models:
        model.eval()
        for images, masks, case_hashes_batch in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(images)
            full_scale = logits[0] if isinstance(logits, list | tuple) else logits
            probabilities = torch.sigmoid(full_scale).float().cpu().numpy()
            batch_references = masks.numpy()
            for index, case_hash in enumerate(case_hashes_batch):
                if case_hash in totals:
                    totals[case_hash] += probabilities[index]
                else:
                    totals[case_hash] = probabilities[index].copy()
                    references[case_hash] = batch_references[index]

    return {
        case_hash: (total / len(models), references[case_hash])
        for case_hash, total in totals.items()
    }


def save_predictions(
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    output_dir: str | Path,
    *,
    threshold: float = ENSEMBLE_THRESHOLD,
) -> None:
    """Write the averaged probability map and its binary segmentation per case."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for case_hash, (probability, reference) in predictions.items():
        case_dir = root / case_hash
        case_dir.mkdir(exist_ok=True)
        np.save(case_dir / "probability.npy", probability.astype(np.float32))
        np.save(case_dir / "segmentation.npy", (probability > threshold).astype(np.uint8))
        np.save(case_dir / "reference.npy", (reference > 0).astype(np.uint8))
