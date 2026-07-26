"""Inference with trained RGF-Net models.

A single model, or several averaged into an ensemble, produces one voxel
probability map per case; thresholding it at 0.5 gives the final binary
segmentation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from report_voxtell.generation import PreparedGeneration
from report_voxtell.segmentation.network import RGFNet
from report_voxtell.segmentation.training import SegmentationConfig, build_dataloader

SEGMENTATION_THRESHOLD = 0.5


@torch.inference_mode()
def predict(
    models: list[RGFNet],
    generation: PreparedGeneration,
    case_hashes: tuple[str, ...],
    config: SegmentationConfig,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Average voxel probabilities over *models* and return one map per case."""
    if not models:
        raise ValueError("at least one model is required")
    loader = build_dataloader(generation, case_hashes, config, train=False)
    amp_dtype = getattr(torch, config.amp_dtype)
    amp_enabled = config.amp and device.type == "cuda"

    totals: dict[str, np.ndarray] = {}
    for model in models:
        model.eval()
        for images, _, batch_hashes in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(images)
            full_scale = logits[0] if isinstance(logits, list | tuple) else logits
            probabilities = torch.sigmoid(full_scale).float().cpu().numpy()
            for index, case_hash in enumerate(batch_hashes):
                if case_hash in totals:
                    totals[case_hash] += probabilities[index]
                else:
                    totals[case_hash] = probabilities[index].copy()

    return {case_hash: total / len(models) for case_hash, total in totals.items()}


def save_predictions(
    predictions: dict[str, np.ndarray],
    output_dir: str | Path,
    *,
    threshold: float = SEGMENTATION_THRESHOLD,
) -> None:
    """Write the probability map and its binary segmentation per case."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for case_hash, probability in predictions.items():
        case_dir = root / case_hash
        case_dir.mkdir(exist_ok=True)
        np.save(case_dir / "probability.npy", probability.astype(np.float32))
        np.save(case_dir / "segmentation.npy", (probability > threshold).astype(np.uint8))
