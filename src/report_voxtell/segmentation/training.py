"""Training loop for RGF-Net and its ablations (manuscript §3.5).

AdamW with a linear warm-up into cosine decay, combined BCE and soft Dice, and
bfloat16 automatic mixed precision. Checkpoints are selected on the inner
validation Dice; the held-out outer fold is never seen during training.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from report_voxtell.constants import SEGMENTATION_VERSION
from report_voxtell.generation import PreparedGeneration
from report_voxtell.segmentation.dataset import SegmentationDataset
from report_voxtell.segmentation.losses import segmentation_loss
from report_voxtell.segmentation.network import RGFNet, build_network, variant_settings


@dataclass(frozen=True)
class SegmentationConfig:
    """Data, model, and optimisation settings for one segmentation run."""

    prepared_dir: str
    output_dir: str
    similarity_dir: str | None = None
    variant: str = "rgfnet"
    cohort: str = "picai"
    external_cohort: str = "ku"
    epochs: int = 200
    batch_size: int = 12
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    grad_clip: float = 1.0
    amp: bool = True
    amp_dtype: str = "bfloat16"
    seed: int = 42
    num_workers: int = 4
    cache: bool = True
    embed_dim: int = 64
    embed_depth: int = 2
    gate_kernel: int = 3
    reduction: int = 4
    use_spatial_attention: bool = True
    dropout: float = 0.0
    deep_supervision: bool = True

    def __post_init__(self) -> None:
        settings = variant_settings(self.variant)
        if settings["use_report"] and self.similarity_dir is None:
            raise ValueError(f"variant {self.variant!r} requires similarity_dir")

    @classmethod
    def from_mapping(cls, config: dict[str, Any]) -> SegmentationConfig:
        known = {item.name for item in cls.__dataclass_fields__.values()}
        unknown = set(config) - known
        if unknown:
            raise ValueError(f"unknown segmentation settings: {', '.join(sorted(unknown))}")
        return cls(**config)

    @property
    def use_report(self) -> bool:
        return variant_settings(self.variant)["use_report"]

    def build_model(self) -> RGFNet:
        return build_network(
            self.variant,
            embed_dim=self.embed_dim,
            embed_depth=self.embed_depth,
            gate_kernel=self.gate_kernel,
            reduction=self.reduction,
            use_spatial_attention=self.use_spatial_attention,
            dropout=self.dropout,
            deep_supervision=self.deep_supervision,
        )


def build_dataloader(
    generation: PreparedGeneration,
    case_hashes: tuple[str, ...],
    config: SegmentationConfig,
    *,
    train: bool,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor, str]]:
    """Build a loader; only the training loader shuffles and drops the last batch."""
    dataset = SegmentationDataset(
        generation,
        case_hashes,
        config.similarity_dir,
        use_report=config.use_report,
        augment=train,
        cache=config.cache,
        seed=config.seed,
    )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=config.num_workers,
        pin_memory=True,
        persistent_workers=config.num_workers > 0,
    )


def dice_score(probability: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> float:
    """Voxel Dice of one case; ``nan`` when both prediction and reference are empty."""
    prediction = (probability > threshold).astype(np.float32).ravel()
    reference = np.asarray(target, dtype=np.float32).ravel()
    denominator = prediction.sum() + reference.sum()
    if denominator == 0:
        return float("nan")
    return float(2.0 * (prediction * reference).sum() / denominator)


def run_epoch(
    model: RGFNet,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, str]],
    device: torch.device,
    config: SegmentationConfig,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> dict[str, float]:
    """Run one epoch and return the mean loss and mean per-case Dice."""
    train = optimizer is not None
    model.train(train)
    amp_dtype = getattr(torch, config.amp_dtype)
    amp_enabled = config.amp and device.type == "cuda"

    losses: list[float] = []
    dice_scores: list[float] = []
    with torch.set_grad_enabled(train):
        for images, masks, _ in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(images)
                loss = segmentation_loss(logits, masks)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            losses.append(float(loss.detach().cpu()))
            full_scale = logits[0] if isinstance(logits, list | tuple) else logits
            probabilities = torch.sigmoid(full_scale).float().detach().cpu().numpy()
            references = masks.float().detach().cpu().numpy()
            for index in range(probabilities.shape[0]):
                score = dice_score(probabilities[index], references[index])
                if not np.isnan(score):
                    dice_scores.append(score)

    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "dice": float(np.mean(dice_scores)) if dice_scores else float("nan"),
    }


def build_scheduler(
    optimizer: torch.optim.Optimizer, config: SegmentationConfig, steps_per_epoch: int
) -> torch.optim.lr_scheduler.LRScheduler:
    """Linear warm-up for ``warmup_epochs`` followed by cosine decay."""
    warmup_steps = max(config.warmup_epochs * steps_per_epoch, 1)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max((config.epochs - config.warmup_epochs) * steps_per_epoch, 1)
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, [warmup, cosine], milestones=[warmup_steps]
    )


def train_fold(
    generation: PreparedGeneration,
    train_hashes: tuple[str, ...],
    validation_hashes: tuple[str, ...],
    config: SegmentationConfig,
    device: torch.device,
    checkpoint_path: Path,
) -> dict[str, Any]:
    """Train one inner fold and save the checkpoint with the best validation Dice."""
    train_loader = build_dataloader(generation, train_hashes, config, train=True)
    validation_loader = build_dataloader(generation, validation_hashes, config, train=False)

    model = config.build_model().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = build_scheduler(optimizer, config, len(train_loader))

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    best_dice = -1.0
    for epoch in range(config.epochs):
        started = time.time()
        train_metrics = run_epoch(
            model, train_loader, device, config, optimizer=optimizer, scheduler=scheduler
        )
        validation_metrics = run_epoch(model, validation_loader, device, config)
        record = {
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "train_dice": train_metrics["dice"],
            "validation_loss": validation_metrics["loss"],
            "validation_dice": validation_metrics["dice"],
            "seconds": time.time() - started,
        }
        history.append(record)
        print(json.dumps(record), flush=True)

        if validation_metrics["dice"] > best_dice:
            best_dice = validation_metrics["dice"]
            torch.save(
                {
                    "model": {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    },
                    "segmentation_version": SEGMENTATION_VERSION,
                    "variant": config.variant,
                    "epoch": epoch + 1,
                    "validation_dice": best_dice,
                    "train_case_hashes": list(train_hashes),
                    "validation_case_hashes": list(validation_hashes),
                },
                checkpoint_path,
            )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"best_validation_dice": best_dice, "history": history}


def load_model(
    checkpoint_path: str | Path, config: SegmentationConfig, device: torch.device
) -> RGFNet:
    """Rebuild a trained network from a checkpoint of the same variant."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("segmentation_version") != SEGMENTATION_VERSION:
        raise ValueError("checkpoint was not produced by this segmentation version")
    if checkpoint.get("variant") != config.variant:
        raise ValueError(
            f"checkpoint variant {checkpoint.get('variant')!r} does not match {config.variant!r}"
        )
    model = config.build_model().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model
