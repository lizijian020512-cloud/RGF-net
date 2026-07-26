"""Aggregate per-case metrics into the cohort summaries of manuscript Table 2."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from report_voxtell.evaluation.metrics import (
    lesion_metrics,
    summarise,
    voxel_metrics,
)


@dataclass(frozen=True)
class CaseResult:
    """Voxel and lesion metrics of one evaluated case."""

    case_hash: str
    dice: float
    iou: float
    recall: float
    hausdorff: float
    hausdorff95: float
    hits: int
    reference_lesions: int
    false_positives: int


def evaluate_case(
    case_hash: str,
    probability: np.ndarray,
    reference: np.ndarray,
    *,
    threshold: float = 0.5,
    spacing_mm: Sequence[float] = (1.0, 1.0, 1.0),
) -> CaseResult:
    """Evaluate one case at the ensemble threshold."""
    voxel = voxel_metrics(probability, reference, threshold=threshold, spacing_mm=spacing_mm)
    lesion = lesion_metrics(np.asarray(probability) > threshold, reference)
    return CaseResult(
        case_hash=case_hash,
        dice=voxel.dice,
        iou=voxel.iou,
        recall=voxel.recall,
        hausdorff=voxel.hausdorff,
        hausdorff95=voxel.hausdorff95,
        hits=lesion.hits,
        reference_lesions=lesion.reference_lesions,
        false_positives=lesion.false_positives,
    )


def summarise_results(results: Sequence[CaseResult]) -> dict[str, float]:
    """Cohort summary: mean ± SD voxel metrics with pooled lesion rates."""
    if not results:
        raise ValueError("no case results to summarise")
    summary: dict[str, float] = {"cases": float(len(results))}
    for name in ("dice", "iou", "recall", "hausdorff", "hausdorff95"):
        mean, deviation = summarise([getattr(result, name) for result in results])
        summary[f"{name}_mean"] = mean
        summary[f"{name}_sd"] = deviation

    total_reference = sum(result.reference_lesions for result in results)
    summary["hit_rate"] = (
        sum(result.hits for result in results) / total_reference
        if total_reference
        else float("nan")
    )
    summary["false_positives_per_case"] = sum(result.false_positives for result in results) / len(
        results
    )
    return summary


def write_results(
    results: Sequence[CaseResult], output_dir: str | Path, *, name: str
) -> dict[str, float]:
    """Write per-case results and the cohort summary; return the summary."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    summary = summarise_results(results)
    (root / f"{name}_cases.json").write_text(
        json.dumps([asdict(result) for result in results], indent=2), encoding="utf-8"
    )
    (root / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
