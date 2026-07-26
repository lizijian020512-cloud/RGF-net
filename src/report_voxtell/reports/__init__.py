"""Structured lesion-report descriptors."""

from report_voxtell.reports.lesions import LesionDescriptor, describe_lesions
from report_voxtell.reports.prepare import (
    PreparationResult,
    prepare_manifest,
    resolve_current_generation,
)
from report_voxtell.reports.template import ClinicalFields, build_report

__all__ = [
    "ClinicalFields",
    "LesionDescriptor",
    "PreparationResult",
    "build_report",
    "describe_lesions",
    "prepare_manifest",
    "resolve_current_generation",
]
