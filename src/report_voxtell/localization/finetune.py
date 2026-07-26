"""Fine-tune VoxTell as a report-conditioned localizer (manuscript §3.3).

Supervision is the perturbed coarse target written by report preparation, so the
localizer learns the approximate location and multiplicity a report can express
rather than the exact lesion boundary.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from report_voxtell.constants import LOCALIZER_VERSION
from report_voxtell.generation import PreparedGeneration, open_generation, zonal_channel
from report_voxtell.localization.adapter import (
    ReportLocalizer,
    resize_positional_embedding,
    unfreeze_text_conditioning,
)
from report_voxtell.localization.losses import LocalizationLossWeights, localization_loss
from report_voxtell.localization.support import prostate_support, reported_zone_masks
from report_voxtell.localization.text import embed_reports, load_backbone

_TEXT_CONDITIONING_KEYWORDS = ("text", "film", "cross_attn", "fusion")


@dataclass(frozen=True)
class LocalizerConfig:
    """Fine-tuning settings for the report-conditioned localizer."""

    prepared_dir: str
    voxtell_weights: str
    text_model: str
    output_dir: str
    training_cohort: str = "prostate_mri_us_biopsy"
    validation_fraction: float = 0.1
    epochs: int = 4
    learning_rate: float = 5e-6
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    support_margin_mm: float = 5.0
    positional_embedding_size: tuple[int, int, int] = (6, 6, 6)
    amp_dtype: str = "bfloat16"
    num_workers: int = 4
    seed: int = 17
    loss_weights: LocalizationLossWeights = field(default_factory=LocalizationLossWeights)

    @classmethod
    def from_mapping(cls, config: dict[str, Any]) -> LocalizerConfig:
        known = {item.name for item in cls.__dataclass_fields__.values()}
        unknown = set(config) - known
        if unknown:
            raise ValueError(f"unknown localizer settings: {', '.join(sorted(unknown))}")
        settings = dict(config)
        if "positional_embedding_size" in settings:
            settings["positional_embedding_size"] = tuple(settings["positional_embedding_size"])
        if "loss_weights" in settings:
            settings["loss_weights"] = LocalizationLossWeights(**settings["loss_weights"])
        return cls(**settings)


class LocalizationDataset(Dataset[dict[str, torch.Tensor]]):
    """Yield the four-channel volume, coarse target, support, and zone masks."""

    def __init__(
        self,
        generation: PreparedGeneration,
        case_hashes: tuple[str, ...],
        embeddings: torch.Tensor,
        *,
        support_margin_mm: float,
    ) -> None:
        if len(case_hashes) != len(embeddings):
            raise ValueError("case_hashes and embeddings must have the same length")
        self.generation = generation
        self.case_hashes = case_hashes
        self.embeddings = embeddings
        self.support_margin_mm = support_margin_mm

    def __len__(self) -> int:
        return len(self.case_hashes)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        case = self.generation.load(self.case_hashes[index])
        image = np.concatenate([case.mri, zonal_channel(case.zonal)[None]], axis=0)
        spacing = nib.affines.voxel_sizes(case.affine)
        support = prostate_support(case.zonal, spacing, margin_mm=self.support_margin_mm)
        zones = reported_zone_masks(case.zonal, case.report_text)
        reported, other = zones if zones is not None else (np.zeros(()), np.zeros(()))
        return {
            "image": torch.from_numpy(image),
            "embedding": self.embeddings[index],
            "target": torch.from_numpy(case.coarse_target)[None],
            "support": torch.from_numpy(support)[None],
            "reported_zone": torch.from_numpy(np.ascontiguousarray(reported)),
            "other_zone": torch.from_numpy(np.ascontiguousarray(other)),
            "has_zone": torch.tensor(zones is not None),
        }


def split_case_hashes(
    case_hashes: tuple[str, ...], validation_fraction: float, seed: int
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split localizer cases into a training and a validation subset."""
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")
    order = np.random.default_rng(seed).permutation(len(case_hashes))
    validation_size = int(round(len(case_hashes) * validation_fraction))
    validation = tuple(sorted(case_hashes[index] for index in order[:validation_size]))
    training = tuple(sorted(case_hashes[index] for index in order[validation_size:]))
    if not training:
        raise ValueError("validation_fraction leaves no training cases")
    return training, validation


def _batch_loss(
    model: ReportLocalizer,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    weights: LocalizationLossWeights,
) -> torch.Tensor:
    has_zone = bool(batch["has_zone"].all())
    logits = model(batch["image"].to(device), batch["embedding"].to(device))
    return localization_loss(
        logits,
        batch["target"].to(device),
        batch["support"].to(device),
        reported_zone=batch["reported_zone"].to(device)[:, None] if has_zone else None,
        other_zone=batch["other_zone"].to(device)[:, None] if has_zone else None,
        weights=weights,
    )


def _run_epoch(
    model: ReportLocalizer,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    config: LocalizerConfig,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    train = optimizer is not None
    model.train(train)
    amp_dtype = getattr(torch, config.amp_dtype)
    losses: list[float] = []
    with torch.set_grad_enabled(train):
        for batch in loader:
            with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                loss = _batch_loss(model, batch, device, config.loss_weights)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), config.grad_clip)
                optimizer.step()
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def finetune(config: LocalizerConfig, device: torch.device) -> list[dict[str, float]]:
    """Fine-tune the localizer and write the best and last checkpoints."""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    generation = open_generation(config.prepared_dir)
    cohort_hashes = generation.cohort_hashes(config.training_cohort)
    if not cohort_hashes:
        raise ValueError(f"prepared generation has no {config.training_cohort} cases")
    train_hashes, validation_hashes = split_case_hashes(
        cohort_hashes, config.validation_fraction, config.seed
    )

    embeddings = embed_reports(
        [generation.entry(case_hash).report_text for case_hash in cohort_hashes],
        text_model=config.text_model,
        device=device,
    )
    by_hash = dict(zip(cohort_hashes, embeddings, strict=True))

    def build_loader(hashes: tuple[str, ...], shuffle: bool) -> DataLoader[dict[str, torch.Tensor]]:
        dataset = LocalizationDataset(
            generation,
            hashes,
            torch.stack([by_hash[case_hash] for case_hash in hashes]),
            support_margin_mm=config.support_margin_mm,
        )
        return DataLoader(
            dataset,
            batch_size=1,
            shuffle=shuffle,
            num_workers=config.num_workers,
            persistent_workers=config.num_workers > 0,
        )

    backbone = load_backbone(config.voxtell_weights, device)
    resize_positional_embedding(backbone, config.positional_embedding_size)
    model = ReportLocalizer(backbone, freeze_backbone=True).to(device)
    unfreeze_text_conditioning(model, _TEXT_CONDITIONING_KEYWORDS)
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    train_loader = build_loader(train_hashes, shuffle=True)
    validation_loader = (
        build_loader(validation_hashes, shuffle=False) if validation_hashes else None
    )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    best_validation = float("inf")
    for epoch in range(config.epochs):
        train_loss = _run_epoch(model, train_loader, device, config, optimizer)
        validation_loss = (
            _run_epoch(model, validation_loader, device, config, None)
            if validation_loader is not None
            else float("nan")
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        }
        history.append(record)
        print(json.dumps(record), flush=True)

        checkpoint = {
            "model": model.state_dict(),
            "localizer_version": LOCALIZER_VERSION,
            "epoch": epoch + 1,
            "training_case_hashes": list(train_hashes),
            "validation_case_hashes": list(validation_hashes),
            "history": history,
        }
        torch.save(checkpoint, output_dir / "localizer_last.pt")
        if validation_loss < best_validation:
            best_validation = validation_loss
            torch.save(checkpoint, output_dir / "localizer_best.pt")

    (output_dir / "localizer_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    return history
