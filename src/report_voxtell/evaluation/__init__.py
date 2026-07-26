"""Segmentation, detection, and localization metrics."""

from report_voxtell.evaluation.metrics import (
    LesionMetrics,
    VoxelMetrics,
    lesion_metrics,
    localization_rate,
    match_lesions,
    peak_distance_mm,
    summarise,
    surface_distances,
    voxel_metrics,
)
from report_voxtell.evaluation.report import (
    CaseResult,
    evaluate_case,
    summarise_results,
    write_results,
)

__all__ = [
    "CaseResult",
    "LesionMetrics",
    "VoxelMetrics",
    "evaluate_case",
    "lesion_metrics",
    "localization_rate",
    "match_lesions",
    "peak_distance_mm",
    "summarise",
    "summarise_results",
    "surface_distances",
    "voxel_metrics",
    "write_results",
]
