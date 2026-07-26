"""Export report-derived lesion similarity maps for the segmentation stage.

Each map is the localizer's sigmoid response on the same 1 mm, 96³ crop as the
prepared arrays, so RGFM can consume it as a voxel-aligned prior without any
further resampling.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from report_voxtell.constants import LOCALIZER_VERSION
from report_voxtell.generation import open_generation, zonal_channel
from report_voxtell.localization.adapter import ReportLocalizer, resize_positional_embedding
from report_voxtell.localization.text import embed_reports, load_backbone

SIMILARITY_MAP_FILENAME = "similarity_map.npy"


def load_localizer(
    checkpoint_path: str | Path,
    voxtell_weights: str,
    device: torch.device,
    *,
    positional_embedding_size: tuple[int, int, int] = (6, 6, 6),
) -> ReportLocalizer:
    """Rebuild the fine-tuned localizer from a checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("localizer_version") != LOCALIZER_VERSION:
        raise ValueError("checkpoint was not produced by this localizer version")
    backbone = load_backbone(voxtell_weights, device)
    resize_positional_embedding(backbone, positional_embedding_size)
    model = ReportLocalizer(backbone, freeze_backbone=True).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


@torch.inference_mode()
def export_similarity_maps(
    prepared_dir: str | Path,
    output_dir: str | Path,
    model: ReportLocalizer,
    *,
    text_model: str,
    device: torch.device,
    cohorts: tuple[str, ...] = ("picai", "ku"),
    amp_dtype: str = "bfloat16",
) -> tuple[str, ...]:
    """Write one similarity map per case and return the exported case hashes."""
    generation = open_generation(prepared_dir)
    case_hashes = tuple(
        case_hash for cohort in cohorts for case_hash in generation.cohort_hashes(cohort)
    )
    if not case_hashes:
        raise ValueError(f"prepared generation has no cases in cohorts {cohorts}")

    embeddings = embed_reports(
        [generation.entry(case_hash).report_text for case_hash in case_hashes],
        text_model=text_model,
        device=device,
    )

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    dtype = getattr(torch, amp_dtype)
    for case_hash, embedding in zip(case_hashes, embeddings, strict=True):
        case = generation.load(case_hash)
        image = np.concatenate([case.mri, zonal_channel(case.zonal)[None]], axis=0)
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            logits = model(
                torch.from_numpy(image)[None].to(device),
                embedding[None].to(device),
            )
        similarity = torch.sigmoid(logits.float())[0, 0].cpu().numpy().astype(np.float32)
        case_dir = root / case_hash
        case_dir.mkdir(exist_ok=True)
        np.save(case_dir / SIMILARITY_MAP_FILENAME, similarity)

    (root / "export.json").write_text(
        json.dumps(
            {
                "localizer_version": LOCALIZER_VERSION,
                "cohorts": list(cohorts),
                "case_hashes": list(case_hashes),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return case_hashes


def load_similarity_map(similarity_dir: str | Path, case_hash: str) -> np.ndarray:
    """Load one exported similarity map, clipped to the unit interval."""
    path = Path(similarity_dir) / case_hash / SIMILARITY_MAP_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"no similarity map for case {case_hash}")
    return np.clip(np.load(path).astype(np.float32), 0.0, 1.0)
